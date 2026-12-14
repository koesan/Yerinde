"""Product-from-link jobs.

The fast stage reads the product and imports its retailer GLB when available. Otherwise it publishes a
category preview, without extruding a photo. Photo preparation, generation and texture baking follow.

data/products/<id>/
    product.json   what the web app reads (name, size_m, model URL, stage, ...)
    info.json      everything read from the shop page
    images/        gallery, cutout.png (+ input.png sent to the 3D services), thumb.jpg
    preview.glb    stand-in        base.glb  oriented model (unscaled)        model.glb  final model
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
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode, urlparse

import numpy as np
from PIL import Image

from . import dims as dimsmod, preview
from .variants import amazon_asin, ikea_sku, product_query, same_link

KEY_NAMES = ("HF_TOKEN", "TRIPO_API_KEY", "MESHY_API_KEY", "FAL_KEY", "FAL_MODEL", "ODA3D_COLAB_URL")
PHOTO_TEXTURE_RECIPE = 2
REFINED_STAGES = {"3d", "retailer"}


def product_id(url: str) -> str:
    u = urlparse(canonical_url(url))
    host = (u.hostname or "").removeprefix("www.")
    site = host.split(".")[0] or "urun"
    path = u.path
    if not u.query and (sku := _ikea_sku(u)):
        return f"ikea-{sku}"
    # A storefront seller selector does not change Trendyol's product number.
    seller_only = host == "trendyol.com" and all(key.lower() == "merchantid" for key, _ in product_query(u.query))
    if (not u.query or seller_only) and host in {"trendyol.com", "hepsiburada.com"}:
        if match := re.search(r"-p-(\d{5,}|HB[A-Z0-9]+)(?:/|$)", path, re.I):
            return f"{site}-{match[1].lower()}"
    if not u.query and host.startswith("amazon.") and (asin := amazon_asin(path)):
        return f"amazon-{asin}"
    identity = host + path + (f"?{u.query}" if u.query else "")
    return f"{site}-{hashlib.sha1(identity.encode()).hexdigest()[:10]}"


def _ikea_sku(url) -> str | None:
    if url.hostname != "ikea.com" and not (url.hostname or "").endswith(".ikea.com"):
        return None
    return ikea_sku(url.path)


def _amazon_asin(url) -> str | None:
    host = (url.hostname or "").removeprefix("www.")
    if not host.startswith("amazon."):
        return None
    return amazon_asin(url.path)


def canonical_url(url: str) -> str:
    """Canonical product links keep meaningful shop queries, strip Amazon /ref= tails, and drop anchors."""
    url = url.strip()
    if not re.match(r"https?://", url, re.I):
        url = "https://" + url
    u = urlparse(url)
    path = u.path
    host = (u.hostname or "").removeprefix("www.")
    if host.startswith("amazon."):
        path = re.sub(r"/ref=[^/]*", "", path)
    return u._replace(path=path, query=urlencode(product_query(u.query)), fragment="").geturl()


def _check_redirect(requested: str, final: str) -> None:
    """Do not cache a sibling finish under the requested product's identity."""
    origin, target = map(urlparse, (requested, canonical_url(final)))
    origin_asin, target_asin = _amazon_asin(origin), _amazon_asin(target)
    if origin_asin:
        if target_asin and origin_asin != target_asin:
            raise ValueError("The retailer redirected this link to a different product or finish.")
        return
    if (_ikea_sku(origin) and _ikea_sku(origin) != _ikea_sku(target)) or (
        origin.query and not same_link(requested, final)
    ):
        raise ValueError("The retailer redirected this link to a different product or finish.")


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
        self._active_imports: dict[str, dict] = {}
        self._model_jobs: dict[str, str] = {}
        self._submit_lock = threading.Lock()
        self._fast = ThreadPoolExecutor(2, thread_name_prefix="product-fast")
        self._model = ThreadPoolExecutor(1, thread_name_prefix="product-model")
        self._texture = ThreadPoolExecutor(1, thread_name_prefix="product-texture")
        self._locks: dict[str, threading.Lock] = {}
        self._catalog_locks: dict[str, threading.RLock] = {}
        self._recover_catalog()

    # -------------------------------------------------------------- catalog

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*/product.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def get(self, pid: str) -> dict | None:
        p = self.root / pid / "product.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _dir(self, pid: str) -> Path:
        d = (self.root / re.sub(r"[^a-z0-9-]", "", pid.lower())).resolve()
        if d.parent != self.root.resolve():
            raise ValueError("bad id")
        return d

    def _write(self, pid: str, prod: dict) -> dict:
        d = self._dir(pid)
        with self._catalog_lock(pid):
            tmp = d / "product.json.tmp"
            tmp.write_text(json.dumps(prod, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(d / "product.json")
        return prod

    def _catalog_lock(self, pid: str):
        return self._catalog_locks.setdefault(pid, threading.RLock())

    @staticmethod
    def _preview_metadata(prod: dict, specs: list | None = None, description: str = "") -> tuple[dict, tuple]:
        kind, typical = preview.classify(prod.get("name", ""), prod.get("subcategory", ""),
                                         prod.get("source_url", ""))
        color = preview.finish_color(prod.get("variants") or [], prod.get("name", ""), specs=specs, description=description)
        material = preview.finish_material(prod.get("variants") or [], prod.get("name", ""), specs=specs, description=description)
        return {"preview_kind": kind, "preview_color": color, "preview_material": material}, typical

    def _recover_catalog(self) -> None:
        """Upgrade old previews and end interrupted in-memory jobs after restart."""
        for path in self.root.glob("*/product.json"):
            try:
                prod = self.get(path.parent.name)
                if prod is None:
                    continue
                changes = {}
                if "preview_kind" not in prod:
                    changes, _ = self._preview_metadata(prod)
                if prod.get("stage") == "proxy" or "/proxy.glb" in (prod.get("model") or ""):
                    meta, typical = self._preview_metadata(prod)
                    size = prod.get("size_m")
                    if not size:
                        size = typical
                    preview.build(meta["preview_kind"], meta["preview_color"], size, path.parent / "preview.glb")
                    changes.update(meta, stage="preview", model=self._model_url(path.parent.name, "preview"),
                                   provider=None)
                    if prod.get("model_status") not in {"failed", "quota"}:
                        changes.update(model_status="failed", model_note="Only the category preview is available.")
                elif prod.get("model_status") in {"queued", "running"}:
                    refined = prod.get("stage") in REFINED_STAGES and (path.parent / "model.glb").is_file()
                    changes.update(model_status="done" if refined else "failed",
                                   model_note="Using the saved 3D model." if refined else
                                   "3D generation was interrupted. Try again when ready.")
                if changes:
                    self._write(path.parent.name, {**prod, **changes})
            except Exception as exc:
                print(f"[product catalog] Could not update {path.parent.name}: {exc}")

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
        job = {"id": jid, "url": url, "status": "queued", "stage": "Import queued", "stage_code": "queued", "log": [],
               "error": None, "model_status": None, "created": time.time(), "steps": []}
        self.jobs[jid] = job
        return job

    def submit_url(self, url: str, size_cm: list | None = None, force: bool = False) -> dict:
        url = canonical_url(url)
        with self._submit_lock:
            active = self._active_imports.get(url)
            if not force and not size_cm and active and active["status"] in ("queued", "running", "ready"):
                return active
            job = self._job(url)
            if not force and not size_cm:
                self._active_imports[url] = job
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
        out = {k: job[k] for k in ("id", "url", "status", "stage", "stage_code", "error", "model_status", "steps")}
        out["log"] = job["log"][-14:]
        if out["status"] in ("ready", "done") and job.get("pid"):
            out["product"] = self.get(job["pid"])
        return out

    def _log(self, job, msg):
        job["log"].append(msg)
        print(f"[product {job['id']}] {msg}")

    def _stage(self, job, code, name):
        job["stage"] = name
        job["stage_code"] = code
        job["steps"].append({"name": name, "t": round(time.time() - job["created"], 1)})
        self._log(job, name)

    # -------------------------------------------------------------- fast stage

    def _run(self, job: dict, html: str | None, size_cm: list | None, force: bool):
        from .extract import extract
        from .fetch import FetchBlocked, Page, fetch
        from .generators import provider_order

        log = lambda m: self._log(job, m)  # noqa: E731
        try:
            job["status"] = "running"
            pid = product_id(job["url"])
            job["pid"] = pid
            d = self._dir(pid)
            lk = self._locks.setdefault(pid, threading.Lock())
            with lk:
                old = self.get(pid)
                if (old and not force and not size_cm and old.get("stage") in REFINED_STAGES
                        and (d / "model.glb").is_file()):
                    if "variants" not in old:
                        self._refresh_cached_variants(pid, old, log)
                    current = self.jobs.get(self._model_jobs.get(pid))
                    if old.get("model_status") in ("queued", "running") and not current:
                        self._update(pid, model_status="done", model_note="Using the saved 3D model.")
                    self._stage(job, "complete", "3D model ready from cache.")
                    job["model_status"], job["status"] = "done", "done"
                    return
                d.mkdir(parents=True, exist_ok=True)
                self._stage(job, "extracting", "Extracting product info…")
                page = Page(job["url"], html, "client") if html else fetch(job["url"], log=log)
                _check_redirect(job["url"], page.url or job["url"])
                info = extract(page.url or job["url"], page.html, log=log)
                info.url = job["url"]
                (d / "info.json").write_text(json.dumps(info.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
                log(f"{info.title[:80]}: {len(info.images)} photos, {info.dims.known()}/3 dimensions.")
                if info.model_url and provider_order()[:1] == ["retailer"]:
                    if self._import_retailer(job, pid, d, info, size_cm, log):
                        self._model_jobs.pop(pid, None)
                        return
                    info.model_url = None  # The background job should not retry the same failed download.
                self._model_jobs[pid] = job["id"]
                prod = self._fast_model(job, pid, d, info, size_cm, log)
                if prod is None:
                    return
                self._stage(job, "model_queue", "Preview ready. Waiting for 3D generation…")
                job["status"] = "ready"
                self._model.submit(self._model_stage, job, pid, info, prod)
        except FetchBlocked as exc:
            job["error"] = "The retailer blocked access. Open the link in your browser and check that the product is available."
            job["blocked"] = True
            job["status"] = "error"
            log(f"{job['error']} ({exc})")
        except Exception as exc:
            job["error"] = str(exc)
            job["status"] = "error"
            log(traceback.format_exc(limit=4))

    def _refresh_cached_variants(self, pid, product, log):
        """Upgrade older cached imports without replacing or downloading their GLB."""
        from bs4 import BeautifulSoup

        from .extract import extract_variants
        from .fetch import fetch

        url = product.get("source_url")
        if not url:
            return
        try:
            page = fetch(url, log=log)
            _check_redirect(url, page.url or url)
            options = extract_variants(page.url or url, BeautifulSoup(page.html, "lxml"))
            options = [asdict(option) for option in options]
            meta, _ = self._preview_metadata({**product, "variants": options})
            self._update(pid, variants=options, **meta)
        except Exception as exc:
            log(f"Could not refresh finish options; using the saved model: {exc}")

    def _import_retailer(self, job, pid, d, info, size_cm, log) -> bool:
        from .generators import GenInput, RetailerGLB

        self._stage(job, "retailer_download", "Downloading retailer 3D model…")
        work = self._work_dir(d, job)
        try:
            res = RetailerGLB().generate(GenInput(d / "images" / "input.png", work, info.model_url, info.url))
            prod = self._metadata(pid, info, self._known(info, size_cm))
            if info.images:
                prod.update(thumb=info.images[0], image=info.images[0])
            self._finish_model(job, pid, d, info, prod, res, res.glb, log, retailer=True)
            return True
        except Exception as exc:
            log(f"Retailer GLB could not be imported; preparing a category preview instead: {exc}")
            return False
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _fast_model(self, job, pid, d: Path, info, size_cm, log) -> dict | None:
        from .normalize import complete_dims

        known = self._known(info, size_cm)
        prod = self._metadata(pid, info, known)
        _, typical = self._preview_metadata(prod)
        default = dimsmod.category_default(f"{info.title} {info.category}")
        if prod["preview_kind"] == "generic" and default:
            typical = default[0]
        size, est = complete_dims(known, None, typical)
        if info.images:
            prod.update(thumb=info.images[0], image=info.images[0])
        prod.update(model=self._model_url(pid, "preview"), size_m=[round(s, 4) for s in size],
                    placement=self._placement(prod, size, default), stage="preview",
                    model_status="queued", model_note="Category preview. 3D generation is pending.", provider=None)
        prod["dims"]["estimated"] = est
        self._stage(job, "preview", "Preparing a category preview…")
        preview.build(prod["preview_kind"], prod["preview_color"], size, d / "preview.glb",
                      material=prod.get("preview_material"))
        self._write(pid, prod)
        job["model_status"], job["status"] = "queued", "ready"

        try:
            details = self._prepare_photos(job, d, info, log)
            with self._catalog_lock(pid):
                current = self.get(pid)
                if current is None:
                    return None
                color = details.pop("preview_color")
                if current["preview_color"] is None:
                    preview.build(current["preview_kind"], color, current["size_m"], d / "preview.glb",
                                  material=current.get("preview_material"))
                    details.update(preview_color=color, model=self._model_url(pid, "preview"))
                return self._write(pid, {**current, **details})
        except Exception as exc:
            log(f"Could not prepare product photos: {exc}")
            if info.model_url:  # A non-default provider order may still include the retailer.
                return prod
            self._finish_preview(job, pid, "failed", "3D generation needs a usable photo. The category preview is still available.")
            return None

    def _prepare_photos(self, job, d: Path, info, log) -> dict:
        from . import images
        from .generators import thumb_png

        (d / "images" / "input.png").unlink(missing_ok=True)
        self._stage(job, "photos", "Downloading product photos…")
        gallery = images.download_gallery(info.images, d / "images", info.url, log=log)
        if not gallery:
            raise RuntimeError("Product photos could not be downloaded.")
        shots = images.rank_shots(gallery)
        self._stage(job, "cutout", "Removing the photo background…")
        cut = images.best_cutout(shots, log=log)
        if cut is None:
            raise RuntimeError("The product could not be separated from its photo background.")
        Image.fromarray(cut.rgba).save(d / "images" / "cutout.png")
        th = Image.fromarray(cut.rgba).convert("RGBA")
        bg = Image.new("RGBA", th.size, (255, 255, 255, 255))
        bg.alpha_composite(th)
        bg.convert("RGB").resize((256, 256), Image.LANCZOS).save(d / "images" / "thumb.jpg", quality=86)
        # Publish the generator input last so a partial photo preparation can be retried.
        thumb_png(cut.rgba, d / "images" / "input.png")
        color = "#" + "".join(f"{int(round(c)):02X}" for c in images.median_color(cut.rgba))
        return {"thumb": f"/userproducts/{d.name}/images/thumb.jpg", "image": cut.shot.url,
                "preview_color": color}

    @classmethod
    def _metadata(cls, pid, info, known) -> dict:
        prod = {
            "id": pid, "name": info.title[:90], "category": "Imported", "subcategory": info.category.split(">")[-1].strip(),
            "brand": info.brand, "price_try": round(info.price) if info.price and info.currency in ("TRY", "TL", "") else None,
            "price": info.price, "currency": info.currency, "source": "url", "source_url": info.url, "site": info.site,
            "variants": [asdict(option) for option in info.variants],
            "dims": {"known": known, "estimated": {}, "raw": info.dims.raw[:6], "source": dict(info.dims.source)},
            "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        meta, _ = cls._preview_metadata(prod, specs=info.specs, description=info.description)
        return {**prod, **meta}

    @staticmethod
    def _placement(prod, size, default) -> str:
        if prod["preview_kind"] in {"lamp", "vase"}:
            return "surface"
        if prod["preview_kind"] != "generic":
            return "floor"
        if default:
            return default[1]
        return "surface" if max(size[0], size[2]) < 0.6 and size[1] < 0.8 else "floor"

    @staticmethod
    def _model_url(pid: str, file: str) -> str:
        return f"/userproducts/{pid}/{file}.glb?v={time.time_ns()}"

    @staticmethod
    def _work_dir(d: Path, job: dict) -> Path:
        work = d / "work" / job["id"]
        work.mkdir(parents=True, exist_ok=True)
        return work

    @staticmethod
    def _known(info, size_cm) -> dict:
        if size_cm and len(size_cm) == 3 and all(isinstance(v, (int, float)) and v > 0 for v in size_cm):
            return {"width": size_cm[0] / 100, "height": size_cm[1] / 100, "depth": size_cm[2] / 100}
        if info.model_dims:
            return dict(zip(("width", "height", "depth"), info.model_dims))
        return {k: getattr(info.dims, k) for k in ("width", "height", "depth") if getattr(info.dims, k)}

    # -------------------------------------------------------------- model stage

    def _model_stage(self, job, pid, info, prod):
        lock = self._locks.setdefault(pid, threading.Lock())
        with lock:
            if self._owns_model(job, pid):
                self._generate_model(job, pid, info, prod)

    def _owns_model(self, job, pid: str) -> bool:
        if self._model_jobs.get(pid) == job["id"]:
            return True
        current = self.get(pid) or {}
        self._stage(job, "superseded", "A newer import replaced this job.")
        job["model_status"], job["status"] = current.get("model_status"), "done"
        return False

    def _generate_model(self, job, pid, info, prod):
        from .generators import GenInput, QuotaError, RetailerGLB, generate

        log = lambda m: self._log(job, m)  # noqa: E731
        d = self._dir(pid)
        work = self._work_dir(d, job)
        queued_for_texture = False
        try:
            job["model_status"] = "running"
            self._update(pid, model_status="running", model_note="")
            inp = GenInput(d / "images" / "input.png", work, model_url=info.model_url, referer=info.url,
                           gpu_lock=self.gpu_lock)
            def on_provider(provider):
                if provider.kind == "retailer":
                    self._stage(job, "retailer_download", "Downloading retailer 3D model…")
                else:
                    self._stage(job, "generating", f"Generating 3D with {provider.name}…")
                if provider.kind == "local":
                    import sys

                    if edit := sys.modules.get("oda3d.edit"):
                        try:
                            edit.unload()
                        except Exception as exc:
                            log(f"Could not release the room model from the GPU: {exc}")

            def validate(result):
                from . import normalize

                normalize.validate_geometry(
                    result.glb, seating=prod.get("preview_kind") in preview.SEATING,
                    generated=result.provider != RetailerGLB.name)

            res = generate(inp, log=log, on_provider=on_provider, validate=validate)
            if not res.textured:
                self._stage(job, "texture_queue", "3D shape ready. Waiting for photo textures…")
                self._texture.submit(self._texture_model, job, pid, d, info, prod, res, work, log)
                queued_for_texture = True
                return
            self._finish_model(job, pid, d, info, prod, res, res.glb, log,
                               retailer=res.provider == RetailerGLB.name, background=True)
        except QuotaError as exc:
            note = "Free 3D generation reached its GPU quota. The preview is available; try full 3D again later."
            self._finish_preview(job, pid, "quota", note)
            log(note + f" ({str(exc)[:160]})")
        except Exception:
            self._finish_preview(job, pid, "failed", "Full 3D is unavailable. The preview is still available.")
            log(traceback.format_exc(limit=4))
        finally:
            if not queued_for_texture:
                shutil.rmtree(work, ignore_errors=True)

    def _texture_model(self, job, pid, d, info, prod, res, work, log):
        with self._locks[pid]:
            try:
                if not self._owns_model(job, pid):
                    return
                from . import bake, images

                self._stage(job, "texturing", "Applying photo textures…")
                with Image.open(d / "images" / "cutout.png") as cutout:
                    rgba = np.array(cutout.convert("RGBA"))
                extra = images.other_views(d / "images", rgba, log=log)
                src = work / "textured.glb"
                bake.bake_from_photo(res.glb, rgba, src, log=log, extra=extra)
                self._finish_model(job, pid, d, info, prod, res, src, log,
                                   retailer=False, photo_baked=True, background=True)
            except Exception:
                self._finish_preview(job, pid, "failed", "Photo textures could not be applied. The preview is still available.")
                log(traceback.format_exc(limit=4))
            finally:
                shutil.rmtree(work, ignore_errors=True)

    def _finish_preview(self, job, pid, model_status, note):
        prod = self.get(pid) or {}
        saved = prod.get("stage") in REFINED_STAGES and (self._dir(pid) / "model.glb").is_file()
        if saved:
            note = "A replacement 3D model was not available. The saved model is still available."
        self._update(pid, model_status="done" if saved else model_status, model_note=note)
        self._stage(job, "complete" if saved else "preview_only", note)
        job["model_status"], job["status"] = model_status, "done"

    def _finish_model(self, job, pid, d, info, prod, res, src, log, *, retailer, photo_baked=False, background=False):
        with self._catalog_lock(pid):
            if background:
                prod = self.get(pid)
                if prod is None:
                    self._stage(job, "superseded", "The product was removed before 3D was ready.")
                    job["model_status"], job["status"] = None, "done"
                    return
            self._publish_model(job, pid, d, info, prod, res, src, log, retailer, photo_baked)

    def _publish_model(self, job, pid, d, info, prod, res, src, log, retailer, photo_baked):
        self._stage(job, "sizing", "Scaling 3D model to product dimensions…")
        from . import normalize

        base, model = src.parent / "base.glb", src.parent / "model.glb"
        normalize.validate_geometry(src, seating=prod.get("preview_kind") in preview.SEATING,
                                    generated=not retailer)
        known = {k: v for k, v in prod["dims"]["known"].items() if v}
        wd = known["width"] / known["depth"] if "width" in known and "depth" in known else None
        o = normalize.orient(src, base, wd_ratio=wd, free_yaw=not retailer)
        default = dimsmod.category_default(f"{info.category} {info.title}")
        size, est = normalize.complete_dims(known, o["extents"], default[0] if default else None)
        sc = normalize.scale_to(base, model, size)
        if sc["anisotropy"] > 1.35:
            log(f"Model proportions differed from the product dimensions (×{sc['anisotropy']}); adjusted the scale.")
        base.replace(d / "base.glb")
        model.replace(d / "model.glb")
        inferred_placement = self._placement(prod, size, default)
        self._write(pid, {**prod, "model": self._model_url(pid, "model"), "size_m": [round(s, 4) for s in size],
                          "placement": prod.get("placement", inferred_placement), "stage": "retailer" if retailer else "3d",
                          "model_status": "done", "provider": res.provider, "model_note": f"{res.provider} · {res.seconds:.1f}s",
                          "photo_texture_recipe": PHOTO_TEXTURE_RECIPE if photo_baked else None,
                          "dims": {**prod["dims"], "estimated": est},
                          "fit": {"yaw": o["yaw_deg"], "anisotropy": sc["anisotropy"]}})
        self._stage(job, "complete", "3D model ready.")
        job["model_status"], job["status"] = "done", "done"

    def _update(self, pid, **kw) -> dict | None:
        with self._catalog_lock(pid):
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
        if not (d / "images" / "input.png").is_file():
            return self.submit_url(prod["source_url"], [value * 100 for value in prod["size_m"]], force=True)
        raw = json.loads((d / "info.json").read_text(encoding="utf-8"))
        info = ProductInfo(url=raw["url"], site=raw["site"], title=raw["title"], category=raw.get("category", ""),
                           model_url=raw.get("model_url"), model_dims=raw.get("model_dims"))
        job = self._job(prod["source_url"])
        job["pid"], job["status"] = pid, "ready"
        job["model_status"] = "queued"
        self._stage(job, "model_queue", "Waiting for 3D generation…")
        with self._locks.setdefault(pid, threading.Lock()):
            self._update(pid, model_status="queued", model_note="")
            self._model_jobs[pid] = job["id"]
            self._model.submit(self._model_stage, job, pid, info, prod)
        return job

    def resize(self, pid: str, size_cm: list[float]) -> dict:
        """The user corrected the size: stand-in and model follow in well under a second."""
        with self._catalog_lock(pid):
            return self._resize(pid, size_cm)

    def _resize(self, pid: str, size_cm: list[float]) -> dict:
        from . import normalize

        prod = self.get(pid)
        if not prod:
            raise KeyError(pid)
        if len(size_cm) != 3 or not all(1 <= float(v) <= 800 for v in size_cm):
            raise ValueError("Dimensions must be between 1 and 800 cm.")
        size = [float(v) / 100 for v in size_cm]
        d = self._dir(pid)
        stage = prod.get("stage")
        changes = {}
        if (d / "base.glb").is_file() and stage in REFINED_STAGES:
            tmp = d / "resized.glb"
            normalize.scale_to(d / "base.glb", tmp, size)
            tmp.replace(d / "model.glb")
            model = self._model_url(pid, "model")
        else:
            meta = {key: prod[key] for key in ("preview_kind", "preview_color") if key in prod}
            if "preview_kind" not in meta:
                meta, _ = self._preview_metadata(prod)
            preview.build(meta["preview_kind"], meta["preview_color"], size, d / "preview.glb")
            model = self._model_url(pid, "preview")
            changes = {**meta, "stage": "preview", "provider": None}
            if stage in REFINED_STAGES:
                changes.update(model_status="failed", model_note="The 3D model is unavailable. The category preview is still available.")
        dims = {**prod.get("dims", {}), "known": dict(zip(("width", "height", "depth"), size)), "estimated": {}}
        return self._update(pid, size_m=[round(s, 4) for s in size], model=model, dims=dims, **changes)

    def rename(self, pid: str, name: str) -> dict:
        return self._update(pid, name=name.strip()[:90])
