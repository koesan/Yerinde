"""Product-from-link jobs.

Fast stage (seconds): page -> info + real dimensions -> best photo cut-out -> stand-in model at the real size.
The product is usable in the room right away. Model stage (background, one at a time): retailer GLB / API /
free shape + photo texture -> oriented, true-to-scale model.glb; the app swaps it in when it is ready.

data/products/<id>/
    product.json   what the web app reads (name, size_m, model URL, stage, ...)
    info.json      everything read from the shop page
    images/        gallery, cutout.png (+ input.png sent to the 3D services), thumb.jpg
    proxy.glb      stand-in        base.glb  oriented model (unscaled)        model.glb  final model
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import numpy as np
from PIL import Image

from . import dims as dimsmod

KEY_NAMES = ("HF_TOKEN", "TRIPO_API_KEY", "MESHY_API_KEY", "FAL_KEY", "FAL_MODEL", "ODA3D_COLAB_URL")


def product_id(url: str) -> str:
    u = urlparse(url)
    host = (u.hostname or "").replace("www.", "")
    site = host.split(".")[0] or "urun"
    path = u.path
    for pat in (r"-p-(\d{5,})", r"-p-(HB[A-Z0-9]+)", r"/dp/([A-Z0-9]{10})", r"/gp/product/([A-Z0-9]{10})",
                r"-(s?\d{8})/?$", r"/p/[^/]*?(\d{6,})"):
        m = re.search(pat, path)
        if m:
            return f"{site}-{m.group(1).lower()}"
    return f"{site}-{hashlib.sha1((host + path).encode()).hexdigest()[:10]}"


def canonical_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"https?://", url):
        url = "https://" + url
    u = urlparse(url)
    keep_query = "ikea." not in (u.hostname or "") and not re.search(r"-p-\d|/dp/|-p-HB", u.path)
    return urlunparse((u.scheme, u.netloc, u.path, "", u.query if keep_query else "", ""))


def load_keys(data: Path) -> None:
    """API keys saved from the app (data/keys.json) -> environment, unless already set there."""
    p = data / "keys.json"
    if p.exists():
        try:
            for k, v in json.loads(p.read_text()).items():
                if k in KEY_NAMES and v and not os.environ.get(k):
                    os.environ[k] = v
        except Exception:
            pass


def save_keys(data: Path, values: dict) -> None:
    p = data / "keys.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    for k, v in values.items():
        if k not in KEY_NAMES:
            continue
        v = (v or "").strip()
        if v:
            cur[k] = v
            os.environ[k] = v
        else:
            cur.pop(k, None)
            os.environ.pop(k, None)
    p.write_text(json.dumps(cur, indent=2))
    os.chmod(p, 0o600)


class ProductService:
    def __init__(self, root: Path, data: Path, gpu_lock=None):
        self.root = root
        self.data = data
        self.gpu_lock = gpu_lock
        from . import images

        images.GPU_LOCK = gpu_lock
        root.mkdir(parents=True, exist_ok=True)
        load_keys(data)
        self.jobs: dict[str, dict] = {}
        self._fast = ThreadPoolExecutor(2, thread_name_prefix="product-fast")
        self._model = ThreadPoolExecutor(1, thread_name_prefix="product-model")  # one 3D job at a time
        self._locks: dict[str, threading.Lock] = {}

    # -------------------------------------------------------------- catalog

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*/product.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                continue
        return out

    def get(self, pid: str) -> dict | None:
        p = self.root / pid / "product.json"
        return json.loads(p.read_text()) if p.exists() else None

    def _dir(self, pid: str) -> Path:
        d = (self.root / re.sub(r"[^a-z0-9-]", "", pid.lower())).resolve()
        if d.parent != self.root.resolve():
            raise ValueError("bad id")
        return d

    def _write(self, pid: str, prod: dict) -> dict:
        d = self._dir(pid)
        tmp = d / "product.json.tmp"
        tmp.write_text(json.dumps(prod, ensure_ascii=False, indent=1))
        tmp.replace(d / "product.json")
        return prod

    def delete(self, pid: str) -> bool:
        d = self._dir(pid)
        if not d.exists():
            return False
        trash = self.data / "trash"
        trash.mkdir(exist_ok=True)
        shutil.move(str(d), str(trash / f"product-{d.name}-{int(time.time())}"))
        return True

    # -------------------------------------------------------------- jobs

    def _job(self, url: str) -> dict:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "url": url, "status": "queued", "stage": "Sırada", "log": [], "product": None,
               "error": None, "model_status": None, "created": time.time(), "steps": []}
        self.jobs[jid] = job
        return job

    def submit_url(self, url: str, size_cm: list | None = None, force: bool = False) -> dict:
        url = canonical_url(url)
        job = self._job(url)
        self._fast.submit(self._run, job, None, size_cm, force)
        return job

    def submit_page(self, url: str, html: str) -> dict:
        url = canonical_url(url)
        job = self._job(url)
        self._fast.submit(self._run, job, html, None, True)
        return job

    def status(self, jid: str) -> dict | None:
        job = self.jobs.get(jid)
        if not job:
            return None
        out = {k: job[k] for k in ("id", "url", "status", "stage", "error", "model_status", "steps")}
        out["log"] = job["log"][-14:]
        if job.get("pid"):
            out["product"] = self.get(job["pid"])
        return out

    def _log(self, job, msg):
        job["log"].append(msg)
        print(f"[product {job['id']}] {msg}")

    def _stage(self, job, name):
        job["stage"] = name
        job["steps"].append({"name": name, "t": round(time.time() - job["created"], 1)})
        self._log(job, name)

    # -------------------------------------------------------------- fast stage

    def _run(self, job: dict, html: str | None, size_cm: list | None, force: bool):
        from .extract import extract
        from .fetch import FetchBlocked, Page, fetch

        log = lambda m: self._log(job, m)  # noqa: E731
        try:
            job["status"] = "running"
            pid = product_id(job["url"])
            job["pid"] = pid
            old = self.get(pid)
            if old and not force and not size_cm and old.get("stage") in ("3d", "retailer"):
                self._stage(job, "Bu ürün daha önce eklenmiş: hazır")
                job["status"], job["model_status"] = "done", "done"
                return
            d = self._dir(pid)
            lk = self._locks.setdefault(pid, threading.Lock())
            with lk:
                d.mkdir(parents=True, exist_ok=True)
                self._stage(job, "Ürün sayfası okunuyor")
                page = Page(job["url"], html, "client") if html else fetch(job["url"], log=log)
                info = extract(page.url or job["url"], page.html)
                info.url = job["url"]
                (d / "info.json").write_text(json.dumps(info.to_json(), ensure_ascii=False, indent=1))
                log(f"  {info.title[:80]} · {len(info.images)} görsel · {info.dims.known()}/3 ölçü")
                self._stage(job, "Ürün görselleri inceleniyor")
                prod = self._fast_model(job, pid, d, info, size_cm, log)
                job["status"] = "ready"
            self._model.submit(self._model_stage, job, pid, info, prod)
        except FetchBlocked as exc:
            job["status"], job["error"] = "error", f"{exc} Ürün sayfasını kendi tarayıcından «Oda3D'ye ekle» yer imiyle gönderebilirsin."
            job["blocked"] = True
            log(job["error"])
        except Exception as exc:
            job["status"], job["error"] = "error", str(exc)
            log(traceback.format_exc(limit=4))

    def _fast_model(self, job, pid, d: Path, info, size_cm, log) -> dict:
        from . import images, proxy
        from .generators import thumb_png

        gallery = images.download_gallery(info.images, d / "images", info.url, log=log)
        if not gallery:
            raise RuntimeError("Ürün görseli indirilemedi")
        shots = images.rank_shots(gallery)
        self._stage(job, "Arka plan siliniyor")
        cut = images.best_cutout(shots, log=log)
        if cut is None:
            raise RuntimeError("Görsellerde ürün arka plandan ayrılamadı")
        Image.fromarray(cut.rgba).save(d / "images" / "cutout.png")
        thumb_png(cut.rgba, d / "images" / "input.png")
        th = Image.fromarray(cut.rgba).convert("RGBA")
        bg = Image.new("RGBA", th.size, (255, 255, 255, 255))
        bg.alpha_composite(th)
        bg.convert("RGB").resize((256, 256), Image.LANCZOS).save(d / "images" / "thumb.jpg", quality=86)
        known = self._known(info, size_cm)
        default = dimsmod.category_default(f"{info.category} {info.title}")
        x0, y0, x1, y1 = cut.bbox_px
        bw, bh = x1 - x0, y1 - y0
        dep = bw * (default[0][2] / default[0][0]) if default else bw * 0.8
        from .normalize import complete_dims

        size, est = complete_dims(known, [bw, bh, dep], default[0] if default else None)
        self._stage(job, "Önizleme modeli hazırlanıyor")
        proxy.build_proxy(cut.rgba, tuple(size), d / "proxy.glb")
        prod = {
            "id": pid, "name": info.title[:90], "category": "Linkten", "subcategory": (info.category.split(">")[-1].strip() if info.category else ""),
            "brand": info.brand, "price_try": round(info.price) if info.price and info.currency in ("TRY", "TL", "") else None,
            "price": info.price, "currency": info.currency,
            "model": f"/userproducts/{pid}/proxy.glb?v={int(time.time())}", "size_m": [round(s, 4) for s in size],
            "placement": default[1] if default else ("surface" if max(size[0], size[2]) < 0.6 and size[1] < 0.8 else "floor"),
            "source": "url", "source_url": info.url, "site": info.site, "thumb": f"/userproducts/{pid}/images/thumb.jpg",
            "stage": "proxy", "model_status": "queued", "model_note": "", "provider": None,
            "dims": {"known": {k: v for k, v in known.items()}, "estimated": est, "raw": info.dims.raw[:6],
                     "source": dict(info.dims.source)},
            "image": cut.shot.url, "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        job["model_status"] = "queued"
        return self._write(pid, prod)

    @staticmethod
    def _known(info, size_cm) -> dict:
        if size_cm and all(isinstance(v, (int, float)) and v > 0 for v in size_cm[:3]):
            return {"width": size_cm[0] / 100, "height": size_cm[1] / 100, "depth": size_cm[2] / 100}
        if info.model_dims:
            return dict(zip(("width", "height", "depth"), info.model_dims))
        return {k: getattr(info.dims, k) for k in ("width", "height", "depth") if getattr(info.dims, k)}

    # -------------------------------------------------------------- model stage

    def _model_stage(self, job, pid, info, prod):
        from . import bake, normalize
        from .generators import GenInput, QuotaError, generate

        log = lambda m: self._log(job, m)  # noqa: E731
        d = self._dir(pid)
        try:
            job["model_status"] = "running"
            self._update(pid, model_status="running", model_note="")
            self._stage(job, "3D model oluşturuluyor")
            work = d / "work"
            work.mkdir(exist_ok=True)
            inp = GenInput(d / "images" / "input.png", work, model_url=info.model_url, referer=info.url,
                           gpu_lock=self.gpu_lock)
            try:  # the object-selection model (same process) leaves the GPU for the 3D model
                import sys

                if "oda3d.edit" in sys.modules:
                    sys.modules["oda3d.edit"].unload()
            except Exception:
                pass
            res = generate(inp, log=log)
            src = res.glb
            if not res.textured:
                self._stage(job, "Fotoğraftan doku giydiriliyor")
                rgba = np.array(Image.open(d / "images" / "cutout.png").convert("RGBA"))
                from . import images

                extra = images.other_views(d / "images", rgba, log=log)
                bake.bake_from_photo(res.glb, rgba, work / "textured.glb", log=log, extra=extra)
                src = work / "textured.glb"
            self._stage(job, "Gerçek ölçüye getiriliyor")
            prod = self.get(pid) or prod
            known = {k: v for k, v in prod["dims"]["known"].items() if v}
            wd = known["width"] / known["depth"] if "width" in known and "depth" in known else None
            o = normalize.orient(src, d / "base.glb", wd_ratio=wd, free_yaw=res.provider != "Satıcının 3D modeli")
            default = dimsmod.category_default(f"{info.category} {info.title}")
            size, est = normalize.complete_dims(known, o["extents"], default[0] if default else None)
            sc = normalize.scale_to(d / "base.glb", d / "model.glb", size)
            if sc["anisotropy"] > 1.35:
                log(f"  uyarı: model oranları ölçülerden farklı (x{sc['anisotropy']}), ölçülere uyduruldu")
            stage = "retailer" if res.provider == "Satıcının 3D modeli" else "3d"
            self._update(pid, model=f"/userproducts/{pid}/model.glb?v={int(time.time())}", size_m=[round(s, 4) for s in size],
                         stage=stage, model_status="done", provider=res.provider,
                         model_note=f"{res.provider} · {round(res.seconds)} sn",
                         dims={**prod["dims"], "estimated": est}, fit={"yaw": o["yaw_deg"], "anisotropy": sc["anisotropy"]})
            shutil.rmtree(work / "dl", ignore_errors=True)
            job["model_status"] = "done"
            job["status"] = "done"
            self._stage(job, "3D model hazır")
        except QuotaError as exc:
            note = ("Ücretsiz 3D servislerinin günlük GPU kotası doldu. Önizleme modeli kullanılabilir; "
                    "ücretsiz bir Hugging Face token'ı ekleyerek ya da daha sonra «3D'yi yeniden dene» ile tekrar deneyebilirsin.")
            self._update(pid, model_status="quota", model_note=note)
            job["model_status"], job["status"] = "quota", "done"
            log(note + f" ({str(exc)[:160]})")
        except Exception as exc:
            self._update(pid, model_status="failed", model_note=f"3D model üretilemedi: {str(exc)[:200]}")
            job["model_status"], job["status"] = "failed", "done"
            log(traceback.format_exc(limit=4))

    def _update(self, pid, **kw) -> dict | None:
        p = self.get(pid)
        if p is None:
            return None
        p.update(kw)
        return self._write(pid, p)

    def regenerate(self, pid: str) -> dict:
        from .extract import ProductInfo

        prod = self.get(pid)
        if not prod:
            raise KeyError(pid)
        d = self._dir(pid)
        raw = json.loads((d / "info.json").read_text())
        info = ProductInfo(url=raw["url"], site=raw["site"], title=raw["title"], category=raw.get("category", ""),
                           model_url=raw.get("model_url"), model_dims=raw.get("model_dims"))
        job = self._job(prod["source_url"])
        job["pid"], job["status"] = pid, "ready"
        self._update(pid, model_status="queued", model_note="")
        self._model.submit(self._model_stage, job, pid, info, prod)
        return job

    def resize(self, pid: str, size_cm: list[float]) -> dict:
        """The user corrected the size: stand-in and model follow in well under a second."""
        from . import normalize, proxy

        prod = self.get(pid)
        if not prod:
            raise KeyError(pid)
        if len(size_cm) != 3 or not all(1 <= float(v) <= 800 for v in size_cm):
            raise ValueError("ölçüler 1-800 cm arası olmalı")
        size = [float(v) / 100 for v in size_cm]
        d = self._dir(pid)
        v = int(time.time())
        cut = d / "images" / "cutout.png"
        if cut.exists():
            proxy.build_proxy(np.array(Image.open(cut).convert("RGBA")), tuple(size), d / "proxy.glb")
        model = f"/userproducts/{pid}/proxy.glb?v={v}"
        if (d / "base.glb").exists() and prod.get("stage") in ("3d", "retailer"):
            normalize.scale_to(d / "base.glb", d / "model.glb", size)
            model = f"/userproducts/{pid}/model.glb?v={v}"
        dims = {**prod.get("dims", {}), "known": dict(zip(("width", "height", "depth"), size)), "estimated": {}}
        return self._update(pid, size_m=[round(s, 4) for s in size], model=model, dims=dims)

    def rename(self, pid: str, name: str) -> dict:
        return self._update(pid, name=name.strip()[:90])
