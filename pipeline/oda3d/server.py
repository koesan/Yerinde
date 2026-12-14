"""HTTP service: upload photos/video of a room -> photo-room package (+ serves the web app).

    python -m oda3d.server                      # http://0.0.0.0:8000
    python -m oda3d.server --https              # self-signed HTTPS (phone camera / WebXR)

Endpoints
    GET  /api/health              device, queue length
    GET  /api/rooms               list of finished rooms
    POST /api/rooms               multipart: name, files[] (jpg/png/heic/mp4/mov) -> {job}
    POST /api/rooms/{slug}/photos multipart: files[] -> {job}; rebuilds the room with its photos + these
                                  (fills blind spots; the old version goes to the trash)
    GET  /api/jobs/{id}           status: queued | running | done | error, log, room
    DELETE /api/rooms/{slug}      moves the room to the trash folder
    /photorooms/<slug>/...        room files (room.json, photos, depth, room.glb)

  Products from a shop link (oda3d/product):
    POST /api/products/from-url   {url, size_cm?} -> {job}; a category preview is usable while 3D runs,
                                  the true-to-scale 3D model follows in the background
    POST /api/products/from-page  {url, html} -> {job} (the "Oda3D'ye ekle" bookmark: page sent by the browser)
    GET  /api/products            products made from links
    GET  /api/products/jobs/{id}  job status (stage, log, product)
    PATCH /api/products/{id}      {size_cm: [w, h, d]} and/or {name}: corrected size -> rescaled models
    POST /api/products/{id}/regenerate   try the 3D model again
    DELETE /api/products/{id}
    GET/POST /api/products/providers     3D providers status / save API keys (HF_TOKEN, TRIPO_API_KEY, ...)
    /userproducts/<id>/...        product files (model.glb, preview.glb, images/thumb.jpg)
    /                             built web app (web/dist), if present
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import unicodedata
import uuid
from pathlib import Path

# FastAPI resolves (string) annotations from module globals, so import these here
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ODA3D_DATA", ROOT / "data"))
ROOMS = DATA / "photorooms"
UPLOADS = DATA / "uploads"
TRASH = DATA / "trash"
PRODUCTS = DATA / "products"
WEB_DIST = ROOT / "web" / "dist"
MAX_FILES = 40
MAX_BYTES = 1_500_000_000  # per request
ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".mp4", ".mov", ".m4v", ".webm"}


def slugify(name: str) -> str:
    tr = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    s = unicodedata.normalize("NFKD", name.translate(tr)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s or "oda"


class Worker:
    """One GPU/CPU job at a time; the models stay loaded between jobs."""

    def __init__(self, gpu_lock=None, build_waiting=None):
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue = queue.Queue()
        self._gpu_lock = gpu_lock
        self._build_waiting = build_waiting
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, name: str, files: list[Path], res: int, quality: str = "auto",
               target: str | None = None, difix: bool = False, build_3d: bool = True) -> dict:
        jid = uuid.uuid4().hex[:12]
        build_3d = bool(build_3d)
        difix = bool(difix) and build_3d
        job = {"id": jid, "name": name, "status": "queued", "log": [], "room": None,
               "error": None, "created": time.time(), "files": [str(f) for f in files], "res": res,
               "quality": quality, "target": target, "difix": difix, "build_3d": build_3d}
        self.jobs[jid] = job
        if self._build_waiting is not None:
            self._build_waiting.set()
        self.q.put(jid)
        return job

    def _loop(self):
        from contextlib import nullcontext

        while True:
            jid = self.q.get()
            job = self.jobs[jid]
            job["status"] = "running"
            job["started"] = time.time()
            try:
                _release_sam()
                with (self._gpu_lock if self._gpu_lock is not None else nullcontext()):
                    try:
                        from .photoroom import PhotoRoomConfig, build_photo_room

                        build_3d = job.get("build_3d", True)
                        cfg = PhotoRoomConfig(name=job["name"], process_res=job["res"], quality=job["quality"],
                                              difix=job.get("difix", False) and build_3d, build_3d=build_3d)
                        job["tracker"] = tracker = _tracker(job)

                        def log(m):
                            job["log"].append(m)
                            tracker.log(m)
                        if job["target"]:  # rebuild in a temp folder; the old room survives a failure
                            slug = job["target"]
                            tmp = ROOMS / f".rebuild-{slug}-{jid}"
                            try:
                                build_photo_room(job["files"], tmp, cfg, log=log)
                            except Exception:
                                shutil.rmtree(tmp, ignore_errors=True)
                                raise
                            old = ROOMS / slug
                            if old.exists():
                                shutil.move(str(old), str(TRASH / f"{slug}-{int(time.time())}"))
                            tmp.rename(old)
                        else:
                            slug = slugify(job["name"])
                            base, k = slug, 2
                            while (ROOMS / slug).exists():
                                slug, k = f"{base}-{k}", k + 1
                            out_dir = ROOMS / slug
                            try:
                                build_photo_room(job["files"], out_dir, cfg, log=log)
                            except Exception:
                                shutil.rmtree(out_dir, ignore_errors=True)
                                raise
                        job["room"] = slug
                        job["status"] = "done"
                    finally:
                        _free_gpu()  # an idle server holds no GPU memory (other apps, Difix, the next build)
            except Exception as exc:  # report to the client, keep the worker alive
                job["status"] = "error"
                job["error"] = str(exc)
                job["log"].append(traceback.format_exc(limit=3))
            finally:
                job["seconds"] = round(time.time() - job["started"], 1)
                if job["files"]:  # uploads are only needed while processing
                    shutil.rmtree(Path(job["files"][0]).parent, ignore_errors=True)
                if self._build_waiting is not None and self.q.empty():
                    self._build_waiting.clear()


def _release_sam() -> None:
    """The object-selection model leaves the GPU before a big GPU job (it reloads on the next click)."""
    try:
        import sys

        if "oda3d.edit" in sys.modules:
            sys.modules["oda3d.edit"].unload()
    except Exception:
        pass


def _free_gpu() -> None:
    try:
        from . import completion, da3, difix

        da3.unload()
        completion.unload()
        difix.stop()
    except Exception:
        pass


def _gpu() -> bool:
    import torch

    return torch.cuda.is_available()


def _tracker(job: dict):
    """Stage plan for the progress bar: photo count (a video gives ~24 frames), quality, GPU."""
    import torch

    from . import da3
    from .progress import Tracker, plan

    vids = sum(Path(f).suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v") for f in job["files"])
    n = len(job["files"]) - vids + 24 * vids
    gpu = torch.cuda.is_available()
    q = job["quality"] if job["quality"] != "auto" else da3.auto_quality("cuda" if gpu else "cpu")
    build_3d = job.get("build_3d", True)
    return Tracker(plan(max(n, 2), q, gpu, splats=build_3d and gpu and q == "best",
                        difix=build_3d and job.get("difix", False),
                        small_gpu=gpu and torch.cuda.get_device_properties(0).total_memory < 8e9,
                        build_3d=build_3d))


def list_rooms() -> list[dict]:
    out = []
    for p in sorted(ROOMS.glob("*/room.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        out.append({"slug": p.parent.name, "name": m.get("name"), "created": m.get("created"),
                    "photos": len(m.get("photos", [])), "size_m": m.get("room", {}).get("size_m"),
                    "build_3d": m.get("build_3d", True),
                    "thumb": f"/photorooms/{p.parent.name}/{(m.get('photos') or [{}])[0].get('file', 'photos/00.jpg')}",
                    "edits": len(m.get("edits") or [])})
    return out


def _upgrade_rooms(gpu_lock=None, build_waiting=None):
    """Rooms made by older versions get the solid-space map (seconds), the 3D photo texture
    (about a minute each) and the completion of unseen floor/walls/object faces (about a minute);
    runs in a background process, serialized with user builds so CUDA never contends on 4 GB GPUs."""
    from .occupancy import build_occupancy

    def _run_step(fn):
        while build_waiting is not None and build_waiting.is_set():
            time.sleep(1.0)
        if gpu_lock is None:
            return fn()
        with gpu_lock:
            try:
                return fn()
            finally:
                _free_gpu()

    for p in ROOMS.glob("*/room.json"):
        try:
            meta = json.loads(p.read_text())
            if "floor_seen" not in meta.get("occupancy", {}):  # (also: blind-spot floor map, added later)
                meta = _run_step(lambda: build_occupancy(p.parent))
            if "pose_refinement" not in meta.get("quality", {}) and len(meta.get("photos", [])) > 1:
                # older rooms: refine the cameras (color map optimization), then texture + completion again
                from .colormap import refine_room

                meta = _run_step(lambda: refine_room(p.parent))
                meta.pop("texture", None)
                meta.get("completion", {}).pop("version", None)
                p.write_text(json.dumps(meta, indent=2))
            if not meta.get("build_3d", True):
                continue
            from .surface import VERSION as SURFACE_VERSION

            if meta.get("surface", {}).get("version", 0) < SURFACE_VERSION \
                    and not (p.parent / ".surface-failed").exists():
                # closed view surface + texture with AI-completed unseen surfaces
                from .surface import build_surface

                try:
                    meta = _run_step(lambda: build_surface(p.parent))
                except Exception:
                    (p.parent / ".surface-failed").touch()
                    raise
                meta.pop("texture", None)
                p.write_text(json.dumps(meta, indent=2))
            from .texture import VERSION as TEXTURE_VERSION

            if meta.get("texture", {}).get("version", 1) < TEXTURE_VERSION \
                    and not (p.parent / ".texture-failed").exists():
                from .texture import bake_texture

                try:
                    _run_step(lambda: bake_texture(p.parent))
                except Exception:
                    (p.parent / ".texture-failed").touch()  # don't retry on every start
                    raise
            meta = json.loads(p.read_text())
            comp = meta.get("completion", {})
            # (later additions: closing the furniture, the ceiling)
            from .completion import VERSION

            done = comp.get("version", 1) >= VERSION
            if not done and not (p.parent / ".completion-failed").exists():
                from .completion import build_completion

                try:
                    _run_step(lambda: build_completion(p.parent))
                except Exception:
                    (p.parent / ".completion-failed").touch()
                    raise
        except Exception as exc:  # a broken room must not stop the server
            print(f"[server] could not upgrade {p.parent.name}: {exc}")


def create_app():
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.staticfiles import StaticFiles

    for d in (ROOMS, UPLOADS, TRASH, PRODUCTS):
        d.mkdir(parents=True, exist_ok=True)
    # a separate process: the heavy numpy work must not starve the request handling (GIL) - a busy
    # server answered /api/health too late and the app showed "server is off"
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    gpu_lock = ctx.Lock()
    build_waiting = ctx.Event()
    ctx.Process(target=_upgrade_rooms, args=(gpu_lock, build_waiting), daemon=True).start()
    worker = Worker(gpu_lock=gpu_lock, build_waiting=build_waiting)
    app = FastAPI(title="oda3d")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=5)  # depth maps shrink ~2x

    @app.middleware("http")
    async def private_network(request: Request, call_next):
        """The bookmark posts from a shop page (https) to this local server: Chrome asks first."""
        resp = await call_next(request)
        if request.headers.get("access-control-request-private-network"):
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    from .product.service import KEY_NAMES, ProductService, save_keys

    products = ProductService(PRODUCTS, DATA, gpu_lock=gpu_lock)

    @app.get("/api/health")
    def health():
        import torch

        from . import difix

        return {"ok": True, "device": "cuda" if torch.cuda.is_available() else "cpu", "difix": difix.available(),
                "queue": worker.q.qsize(),
                "running": sum(j["status"] == "running" for j in worker.jobs.values())}

    @app.get("/api/rooms")
    def rooms():
        return {"rooms": list_rooms()}

    @app.post("/api/rooms")
    async def create_room(name: str = Form("Oda"), res: int = Form(0), quality: str = Form("auto"),
                          difix: bool = Form(False), build_3d: bool = Form(True),
                          files: list[UploadFile] = File(...)):
        if quality not in ("auto", "fast", "balanced", "best"):
            raise HTTPException(400, "quality must be auto, fast, balanced or best")
        if not files:
            raise HTTPException(400, "No files")
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"At most {MAX_FILES} files")
        if res and (res % 14 or not 280 <= res <= 1008):
            raise HTTPException(400, "res must be 0 (auto) or a multiple of 14 between 280 and 1008")
        up, saved = await _save_uploads(files)
        job = worker.submit(name.strip()[:60] or "Oda", saved, res, quality,
                            difix=difix and build_3d, build_3d=build_3d)
        return {"job": job["id"]}

    @app.post("/api/rooms/{slug}/photos")
    async def add_photos(slug: str, build_3d: bool | None = Form(None), files: list[UploadFile] = File(...)):
        room = ROOMS / slugify(slug)
        if not (room / "room.json").exists() or room.parent != ROOMS:
            raise HTTPException(404, "Unknown room")
        meta = json.loads((room / "room.json").read_text())
        old = sorted((room / "photos_hd").glob("*.jpg")) or sorted((room / "photos").glob("*.jpg"))
        if len(old) + len(files) > MAX_FILES:
            raise HTTPException(400, f"At most {MAX_FILES} photos per room")
        up, saved = await _save_uploads(files, start=len(old))
        for i, src in enumerate(old):  # the room's own photos are processed again with the new ones
            dst = up / f"{i:03d}.jpg"
            shutil.copy(src, dst)
            saved.insert(i, dst)
        q = "best" if "GIANT" in str(meta.get("model", {}).get("anyview", "")) else "auto"
        effective_build_3d = meta.get("build_3d", True) if build_3d is None else bool(build_3d)
        job = worker.submit(meta.get("name") or slug, saved, 0, q, target=room.name, build_3d=effective_build_3d)
        return {"job": job["id"]}

    async def _save_uploads(files: list[UploadFile], start: int = 0) -> tuple[Path, list[Path]]:
        if not files:
            raise HTTPException(400, "No files")
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"At most {MAX_FILES} files")
        up = UPLOADS / uuid.uuid4().hex
        up.mkdir(parents=True)
        total, saved = 0, []
        try:
            for i, f in enumerate(files, start):
                ext = Path(f.filename or "").suffix.lower()
                if ext not in ALLOWED:
                    raise HTTPException(400, f"Unsupported file type: {f.filename}")
                dst = up / f"{i:03d}{ext}"  # never trust the client's file name
                with dst.open("wb") as fh:
                    while chunk := await f.read(1 << 20):
                        total += len(chunk)
                        if total > MAX_BYTES:
                            raise HTTPException(413, "Upload too large")
                        fh.write(chunk)
                saved.append(dst)
        except Exception:
            shutil.rmtree(up, ignore_errors=True)
            raise
        return up, saved

    @app.get("/api/estimate")
    def estimate(photos: int = 8, quality: str = "auto", difix: bool = False, build_3d: bool = True):
        """Expected build time for the upload dialog (before anything is uploaded)."""
        tr = _tracker({"files": ["x.jpg"] * max(2, min(photos, 400)), "quality": quality,
                       "difix": difix and build_3d, "build_3d": build_3d})
        return {"total_s": round(sum(s for _, s in tr.stages)), "gpu": _gpu()}

    @app.get("/api/jobs/{jid}")
    def job_status(jid: str):
        job = worker.jobs.get(jid)
        if not job:
            raise HTTPException(404, "Unknown job")
        pos = list(worker.q.queue).index(jid) + 1 if jid in worker.q.queue else 0
        st = {k: job.get(k) for k in ("id", "name", "status", "log", "room", "error", "seconds")} | {"queue_position": pos}
        if job["status"] == "running" and job.get("tracker"):
            st |= job["tracker"].status()
        return st

    @app.delete("/api/rooms/{slug}")
    def delete_room(slug: str):
        src = ROOMS / slugify(slug)
        if not src.is_dir() or src.parent != ROOMS:
            raise HTTPException(404, "Unknown room")
        shutil.move(str(src), str(TRASH / f"{src.name}-{int(time.time())}"))  # recoverable
        return {"ok": True}

    # ---------------------------------------------------------------- removing real objects from a room

    edit_jobs: dict[str, dict] = {}
    edit_lock = threading.Lock()  # one removal at a time (GPU, room files)

    def _room_dir(slug: str) -> Path:
        room = ROOMS / slugify(slug)
        if not (room / "room.json").exists() or room.parent != ROOMS:
            raise HTTPException(404, "Unknown room")
        return room

    def _points(payload: dict) -> tuple[int, list, list, list | None]:
        """view, click points + labels (1 object / 0 not), optional pen stroke [[x, y], ...] (photo pixels)."""
        try:
            view = int(payload.get("view", 0))
            pts = [[float(x), float(y)] for x, y in payload.get("points", [])][:12]
            labels = [int(bool(v)) for v in payload.get("labels", [1] * len(pts))][:len(pts)]
            stroke = [[float(x), float(y)] for x, y in payload.get("stroke") or []][:2000] or None
        except (TypeError, ValueError):
            raise HTTPException(400, "points/stroke must be [[x, y], ...]")
        if stroke is None and (not pts or not any(labels)):
            raise HTTPException(400, "Kaldırılacak eşyaya tıkla ya da etrafını çiz")
        return view, pts, labels, stroke

    def _overlay_png(mask, max_side: int = 900) -> str:
        """Selection preview: tinted fill + white outline, transparent elsewhere (data URL)."""
        import base64

        import cv2
        import numpy as np

        h, w = mask.shape
        s = min(1.0, max_side / max(h, w))
        m = cv2.resize(mask.astype(np.uint8), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)
        rgba = np.zeros(m.shape + (4,), np.uint8)
        rgba[m > 0] = (255, 107, 47, 110)  # BGRA: accent blue, see-through
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgba, cnt, -1, (255, 255, 255, 255), 2)
        ok, buf = cv2.imencode(".png", rgba)
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()

    @app.post("/api/rooms/{slug}/segment")
    def segment_object(slug: str, payload: dict = Body(...)):
        """Click(s) in a photo -> the object it most likely means + finer/coarser alternatives."""
        from . import edit

        room = _room_dir(slug)
        view, pts, labels, stroke = _points(payload)
        meta = json.loads((room / "room.json").read_text())
        if not 0 <= view < len(meta["photos"]):
            raise HTTPException(400, "Unknown photo")
        dev = "cpu"
        got = gpu_lock.acquire(timeout=0.2)  # a room build owns the GPU: SAM runs on the CPU meanwhile
        try:
            import torch

            if got and torch.cuda.is_available():
                dev = "cuda"
            try:
                seg = edit.segment(room, view, pts, labels, stroke=stroke, device=dev)
            except ValueError as exc:
                raise HTTPException(400, str(exc))
        finally:
            if got:
                gpu_lock.release()
        return {"best": seg["best"], "mode": seg["mode"], "options": [
            {"overlay": _overlay_png(o["mask"]), "score": round(o["score"], 3), "size_cm": o["size_cm"],
             "floor": round(o["floor"], 2), "wall": round(o["wall"], 2)} for o in seg["options"]]}

    @app.post("/api/rooms/{slug}/remove")
    def remove_object(slug: str, payload: dict = Body(...)):
        """Start removing the selected object from every photo of the room (background job)."""
        room = _room_dir(slug)
        view, pts, labels, stroke = _points(payload)
        option = payload.get("option")
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "room": room.name, "status": "queued", "log": [], "error": None, "result": None,
               "created": time.time()}
        edit_jobs[jid] = job

        def run():
            from . import edit

            with edit_lock:
                job["status"] = "running"
                try:
                    with gpu_lock:
                        job["result"] = edit.remove_object(room, view, pts, labels,
                                                           None if option is None else int(option),
                                                           log=lambda m: job["log"].append(m), stroke=stroke)
                    job["status"] = "done"
                except Exception as exc:
                    job["status"] = "error"
                    job["error"] = str(exc) if isinstance(exc, ValueError) else f"Kaldırılamadı: {exc}"
                    job["log"].append(traceback.format_exc(limit=4))
                finally:
                    _free_gpu()
                    edit.unload()

        threading.Thread(target=run, daemon=True).start()
        return {"job": jid}

    @app.get("/api/edits/{jid}")
    def edit_status(jid: str):
        job = edit_jobs.get(jid)
        if not job:
            raise HTTPException(404, "Unknown job")
        return {k: job[k] for k in ("id", "room", "status", "error", "result")} | {"log": job["log"][-6:]}

    @app.post("/api/rooms/{slug}/edits/undo")
    def undo_edit(slug: str, payload: dict = Body(default={})):
        """Bring the last removed object back (or the given one and everything removed after it)."""
        from . import edit

        room = _room_dir(slug)
        with edit_lock:
            try:
                return edit.undo(room, payload.get("id"))
            except ValueError as exc:
                raise HTTPException(400, str(exc))

    # ---------------------------------------------------------------- products from shop links

    def _valid_url(url: str) -> str:
        url = (url or "").strip()
        if not re.match(r"^(https?://)?[\w.-]+\.[a-z]{2,}(/|$)", url, re.I) or len(url) > 2000:
            raise HTTPException(400, "Enter a valid product link beginning with https://.")
        return url

    @app.post("/api/products/from-url")
    def product_from_url(payload: dict = Body(...)):
        url = _valid_url(payload.get("url", ""))
        size = payload.get("size_cm")
        job = products.submit_url(url, size_cm=size if isinstance(size, list) else None, force=bool(payload.get("force")))
        return {"job": job["id"]}

    @app.post("/api/products/from-page")
    def product_from_page(payload: dict = Body(...)):
        url = _valid_url(payload.get("url", ""))
        html = payload.get("html") or ""
        if len(html) < 1000 or len(html) > 30_000_000:
            raise HTTPException(400, "Product page content is missing or too large.")
        job = products.submit_page(url, html)
        return {"job": job["id"], "app": "/?product_job=" + job["id"]}

    @app.get("/api/products")
    def product_list():
        return {"products": products.list()}

    @app.get("/api/products/jobs/{jid}")
    def product_job(jid: str):
        st = products.status(jid)
        if st is None:
            raise HTTPException(404, "Unknown job")
        return st

    @app.get("/api/products/providers")
    def product_providers():
        from .product.generators import status

        return status() | {"keys": {k: bool(os.environ.get(k)) for k in KEY_NAMES}}

    @app.post("/api/products/providers")
    def product_keys(payload: dict = Body(...)):
        from .product.generators import status

        save_keys(DATA, {k: v for k, v in payload.items() if k in KEY_NAMES and isinstance(v, str)})
        return status() | {"keys": {k: bool(os.environ.get(k)) for k in KEY_NAMES}}

    @app.patch("/api/products/{pid}")
    def product_patch(pid: str, payload: dict = Body(...)):
        try:
            prod = products.get(pid)
            if prod is None:
                raise KeyError(pid)
            if "size_cm" in payload:
                prod = products.resize(pid, [float(v) for v in payload["size_cm"]])
            if payload.get("name"):
                prod = products.rename(pid, str(payload["name"]))
            return prod
        except KeyError:
            raise HTTPException(404, "Unknown product") from None
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/products/{pid}/regenerate")
    def product_regenerate(pid: str):
        try:
            return {"job": products.regenerate(pid)["id"]}
        except KeyError:
            raise HTTPException(404, "Unknown product") from None

    @app.delete("/api/products/{pid}")
    def product_delete(pid: str):
        try:
            ok = products.delete(pid)
        except ValueError:
            ok = False
        if not ok:
            raise HTTPException(404, "Unknown product")
        return {"ok": True}

    class RoomFiles(StaticFiles):
        """Room files change in place (rebuild, added photos, upgrades): the browser must revalidate
        (cheap 304 via ETag) instead of guessing a cache lifetime and showing an old 3D room."""

        def file_response(self, *args, **kwargs):
            resp = super().file_response(*args, **kwargs)
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    app.mount("/photorooms", RoomFiles(directory=ROOMS), name="photorooms")
    app.mount("/userproducts", RoomFiles(directory=PRODUCTS), name="userproducts")
    if WEB_DIST.exists():
        app.mount("/", RoomFiles(directory=WEB_DIST, html=True), name="web")  # index.html revalidated after a rebuild
    else:
        @app.get("/")
        def root():
            return {"hint": "web/dist not built; run `npm run build` in web/ or use `npm run dev`"}

    return app


def _self_signed(cert_dir: Path) -> tuple[str, str]:
    import subprocess

    cert_dir.mkdir(parents=True, exist_ok=True)
    key, crt = cert_dir / "key.pem", cert_dir / "cert.pem"
    if not crt.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-subj", "/CN=oda3d.local", "-keyout", str(key), "-out", str(crt)],
                       check=True, capture_output=True)
    return str(key), str(crt)


def main(argv=None) -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https", action="store_true", help="self-signed certificate (for phones on the LAN)")
    a = ap.parse_args(argv)
    kw = {}
    if a.https:
        kw["ssl_keyfile"], kw["ssl_certfile"] = _self_signed(DATA / "cert")
    uvicorn.run(create_app(), host=a.host, port=a.port, **kw)


if __name__ == "__main__":
    main()
