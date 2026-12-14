"""Image -> 3D shape providers, tried in order until one succeeds.

    retailer   the shop's own 3D model (IKEA): exact, instant, textured
    api        paid services, used automatically when their key is set (best quality, ~30-90 s, textured):
                 TRIPO_API_KEY  (Tripo, tripo3d.ai)      MESHY_API_KEY (Meshy, meshy.ai)
                 FAL_KEY        (fal.ai: Hunyuan3D / TRELLIS hosted)
    colab      our Colab notebook (free T4, no quota): ODA3D_COLAB_URL = its Gradio share link
    free       Hugging Face ZeroGPU Spaces:
                 microsoft/TRELLIS.2     (shape + PBR texture, the best free result)
               then shape only (the texture is projected from the photos in bake.py):
                 tencent/Hunyuan3D-2.1   (best free shape, ~20 s GPU)
                 tencent/Hunyuan3D-2mv   (turbo, ~3 s GPU; front view)
               Anonymous calls share a small daily GPU quota per IP; a free HF account (HF_TOKEN) has more.

    local      Hunyuan3D-2mini turbo on this computer's GPU (no quota, a few GB of weights, ~1 min on 4 GB)

Order: ODA3D_GEN_ORDER="retailer,api,colab,free,local" (default). Each provider returns a GLB path and whether it is
textured; the frame is glTF (+Y up) with the input photo seen from +Z.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


class QuotaError(RuntimeError):
    """The free GPU quota is used up (try later, or set HF_TOKEN / an API key)."""


@dataclass
class GenResult:
    glb: Path
    textured: bool
    provider: str
    seconds: float


@dataclass
class GenInput:
    cutout_png: Path            # square RGBA product cut-out
    work: Path                  # folder for downloads / temp files
    model_url: str | None = None  # retailer GLB
    referer: str | None = None
    gpu_lock: object = None       # shared with room builds (local GPU generation)


class Generator:
    name = "base"
    kind = "free"
    timeout_s: float | None = None  # Whole-call deadline for remote Gradio providers.

    def available(self, inp: GenInput) -> bool:
        return True

    def generate(self, inp: GenInput, log=print) -> GenResult:
        raise NotImplementedError


# ------------------------------------------------------------------ retailer

class RetailerGLB(Generator):
    name, kind = "Retailer GLB", "retailer"

    def available(self, inp):
        return bool(inp.model_url)

    def generate(self, inp, log=print):
        from .fetch import get_bytes

        t = time.time()
        data = get_bytes(inp.model_url, referer=inp.referer, timeout=12)
        if len(data) < 20 or data[:4] != b"glTF":
            raise ValueError("The retailer did not return a valid GLB.")
        out = inp.work / "raw.glb"
        out.write_bytes(data)
        return GenResult(out, True, self.name, time.time() - t)


# ------------------------------------------------------------------ free: Hugging Face Spaces

def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _quota_msg(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(k in s for k in ("quota", "gpu duration", "too many requests", "429"))


class HFSpaceShape(Generator):
    kind = "free"

    def __init__(self, space: str, label: str, timeout_s: float, mv: bool = False, steps: int = 30):
        self.space, self.name, self.mv, self.steps = space, label, mv, steps
        self.timeout_s = timeout_s

    def generate(self, inp, log=print):
        from gradio_client import Client, handle_file

        t = time.time()
        try:
            client = Client(self.space, token=_hf_token(), verbose=False, download_files=str(inp.work / "dl"))
            kw = dict(steps=self.steps, guidance_scale=5.0, seed=1234, octree_resolution=256,
                      check_box_rembg=False, num_chunks=8000, randomize_seed=False, api_name="/shape_generation")
            img = handle_file(str(inp.cutout_png))
            if self.mv:  # the multi-view model takes the photo as its front view
                res = client.predict(caption=None, image=None, mv_image_front=img, **kw)
            else:
                res = client.predict(image=img, **kw)
        except Exception as exc:
            if _quota_msg(exc):
                raise QuotaError(str(exc)) from exc
            raise
        f = res[0]
        path = f.get("value") if isinstance(f, dict) else f
        if not path or not Path(path).exists():
            raise RuntimeError(f"{self.space} returned no model file.")
        out = inp.work / "raw.glb"
        shutil.copy(path, out)
        return GenResult(out, False, self.name, time.time() - t)


def glb_webp_to_png(path: Path) -> int:
    """Re-encode EXT_texture_webp textures of a GLB as PNG in place (every glTF reader understands PNG).
    -> number of images converted."""
    import io
    import json as _json
    import struct

    from PIL import Image

    data = path.read_bytes()
    if data[:4] != b"glTF":
        return 0
    jlen = struct.unpack_from("<I", data, 12)[0]
    js = _json.loads(data[20:20 + jlen])
    off = 20 + jlen
    bin_ = b""
    if off < len(data):
        blen = struct.unpack_from("<I", data, off)[0]
        bin_ = data[off + 8:off + 8 + blen]
    n = 0
    images = js.get("images", [])
    views = js.setdefault("bufferViews", [])
    for im in images:
        if im.get("mimeType") != "image/webp" or "bufferView" not in im:
            continue
        bv = views[im["bufferView"]]
        raw = bin_[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        buf = io.BytesIO()
        Image.open(io.BytesIO(raw)).save(buf, "PNG")
        png = buf.getvalue()
        pad = (-len(bin_)) % 4
        bin_ += b"\0" * pad
        views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(png)})
        bin_ += png
        im["bufferView"], im["mimeType"] = len(views) - 1, "image/png"
        n += 1
    if not n:
        return 0
    for tex in js.get("textures", []):
        ext = tex.get("extensions", {}).pop("EXT_texture_webp", None)
        if ext is not None and "source" not in tex:
            tex["source"] = ext["source"]
        if not tex.get("extensions"):
            tex.pop("extensions", None)
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in js:
            js[key] = [e for e in js[key] if e != "EXT_texture_webp"]
            if not js[key]:
                js.pop(key)
    bin_ += b"\0" * ((-len(bin_)) % 4)
    js.setdefault("buffers", [{}])[0]["byteLength"] = len(bin_)
    jb = _json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * ((-len(jb)) % 4)
    out = b"glTF" + struct.pack("<II", 2, 12 + 8 + len(jb) + 8 + len(bin_))
    out += struct.pack("<I", len(jb)) + b"JSON" + jb + struct.pack("<I", len(bin_)) + b"BIN\0" + bin_
    path.write_bytes(out)
    return n


class TrellisSpace(Generator):
    """Microsoft TRELLIS.2 (MIT) on its official ZeroGPU Space: shape AND PBR texture from one photo, the best
    free option (a ZeroGPU quota per IP / HF account applies; a free HF_TOKEN raises it)."""
    name, kind, timeout_s = "TRELLIS.2", "free", 40
    space = "microsoft/TRELLIS.2"

    def generate(self, inp, log=print):
        import numpy as np
        from gradio_client import Client, handle_file
        from PIL import Image

        t = time.time()
        # the Space's own preprocessing, done here: square crop around the object, colour premultiplied by alpha
        im = np.array(Image.open(inp.cutout_png).convert("RGBA")).astype(np.float32) / 255
        ys, xs = np.nonzero(im[..., 3] > 0.8)
        if not len(xs):
            raise RuntimeError("The product cutout is empty.")
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        r = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 2
        pad = int(r) + 4
        im = np.pad(im, ((pad, pad), (pad, pad), (0, 0)))
        cx, cy = cx + pad, cy + pad
        crop = im[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
        rgb = (crop[..., :3] * crop[..., 3:4] * 255).astype(np.uint8)
        src = inp.work / "trellis_in.png"
        Image.fromarray(rgb).resize((min(1024, rgb.shape[1]),) * 2, Image.LANCZOS).save(src)
        try:
            client = Client(self.space, token=_hf_token(), verbose=False, download_files=str(inp.work / "dl"))
            res = client.predict(handle_file(str(src)), 1234, "1024",
                                 7.5, 0.7, 12, 5.0,      # sparse structure
                                 7.5, 0.5, 12, 3.0,      # shape
                                 1.0, 0.0, 12, 3.0,      # texture
                                 300000, 2048, api_name="/generate_glb")
        except Exception as exc:
            if _quota_msg(exc):
                raise QuotaError(str(exc)) from exc
            raise
        path = res.get("value") if isinstance(res, dict) else res
        if not path or not Path(path).exists():
            raise RuntimeError("TRELLIS.2 returned no model file.")
        out = inp.work / "raw.glb"
        shutil.copy(path, out)
        if glb_webp_to_png(out):
            log("Converted model textures to PNG.")
        # glTF is +Y up (the Space shows the model upright in a glTF viewer); which way it faces is found in
        # normalize.orient (free yaw), as for every generated shape
        return GenResult(out, True, self.name, time.time() - t)


class ColabWorker(Generator):
    """Our own Colab notebook (notebooks/oda3d_product_colab.ipynb): Hunyuan3D-2.1 shape on a free T4,
    reachable through the Gradio share link it prints. Set ODA3D_COLAB_URL to that link."""
    name, kind, timeout_s = "Colab GPU", "colab", 45

    def available(self, inp):
        return bool(os.environ.get("ODA3D_COLAB_URL"))

    def generate(self, inp, log=print):
        from gradio_client import Client, handle_file

        t = time.time()
        client = Client(os.environ["ODA3D_COLAB_URL"].strip(), verbose=False, download_files=str(inp.work / "dl"))
        path = client.predict(handle_file(str(inp.cutout_png)), api_name="/shape")
        path = path.get("value") if isinstance(path, dict) else path
        out = inp.work / "raw.glb"
        shutil.copy(path, out)
        return GenResult(out, False, self.name, time.time() - t)


def local_weights_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache("tencent/Hunyuan3D-2mini",
                                                 "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors"), str)
    except Exception:
        return False


def local_available() -> bool:
    """hy3dgen installed and a CUDA GPU present. The Hunyuan3D-2mini turbo weights (~2.9 GB) are downloaded
    by the worker on first use (ODA3D_LOCAL_3D=0 turns local generation off)."""
    try:
        import importlib.util

        if importlib.util.find_spec("hy3dgen") is None:
            return False
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


class LocalHunyuan(Generator):
    """Hunyuan3D-2mini turbo on this computer's GPU (no quota). Runs in a child process under the GPU lock
    (shared with room builds), so its GPU memory is returned completely afterwards."""
    name, kind = "Hunyuan3D-2mini (local GPU)", "local"

    def available(self, inp):
        return os.environ.get("ODA3D_LOCAL_3D", "1") != "0" and local_available()

    def generate(self, inp, log=print):
        from contextlib import nullcontext

        t = time.time()
        out = inp.work / "raw.glb"
        with (inp.gpu_lock if inp.gpu_lock is not None else nullcontext()):
            if not local_weights_cached():
                log("Downloading the local 3D model for the first time (about 2.9 GB).")
            log("Generating a shape with Hunyuan3D-2mini on the local GPU.")
            r = subprocess.run([sys.executable, "-m", "oda3d.product.local_gen", str(inp.cutout_png), str(out)],
                               capture_output=True, text=True, timeout=1800,
                               cwd=str(Path(__file__).resolve().parents[2]))
        if r.returncode != 0 or not out.exists():
            raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout) else "Local generation failed.")
        return GenResult(out, False, self.name, time.time() - t)


# ------------------------------------------------------------------ paid APIs (active when a key is set)

def _http():
    import requests

    return requests


def _png_data_uri(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def _download(url: str, out: Path) -> Path:
    r = _http().get(url, timeout=120)
    r.raise_for_status()
    out.write_bytes(r.content)
    return out


def _poll(fn, timeout_s=600, every=3.0, log=print, label=""):
    t_end = time.time() + timeout_s
    last = None
    while time.time() < t_end:
        state, value = fn()
        if state == "done":
            return value
        if state == "error":
            raise RuntimeError(f"{label}: {value}")
        if value != last and value is not None:
            log(f"  {label}: {value}")
            last = value
        time.sleep(every)
    raise TimeoutError(f"{label} timed out.")


class TripoAPI(Generator):
    """https://platform.tripo3d.ai - upload -> image_to_model task -> poll -> GLB (textured, PBR)."""
    name, kind = "Tripo API", "api"
    base = "https://api.tripo3d.ai/v2/openapi"

    def available(self, inp):
        return bool(os.environ.get("TRIPO_API_KEY"))

    def generate(self, inp, log=print):
        rq, t = _http(), time.time()
        h = {"Authorization": f"Bearer {os.environ['TRIPO_API_KEY']}"}
        with open(inp.cutout_png, "rb") as fh:
            up = rq.post(f"{self.base}/upload", headers=h, files={"file": ("product.png", fh, "image/png")}, timeout=60)
        up.raise_for_status()
        token = up.json()["data"]["image_token"]
        task = rq.post(f"{self.base}/task", headers=h, timeout=60, json={
            "type": "image_to_model", "file": {"type": "png", "file_token": token},
            "texture": True, "pbr": True, "face_limit": 60000})
        task.raise_for_status()
        tid = task.json()["data"]["task_id"]

        def check():
            d = rq.get(f"{self.base}/task/{tid}", headers=h, timeout=30).json()["data"]
            st = d.get("status")
            if st == "success":
                o = d.get("output") or {}
                return "done", o.get("pbr_model") or o.get("model") or o.get("base_model")
            if st in ("failed", "cancelled", "banned", "expired"):
                return "error", st
            return "wait", f"{st} %{d.get('progress', 0)}"
        url = _poll(check, log=log, label="Tripo")
        return GenResult(_download(url, inp.work / "raw.glb"), True, self.name, time.time() - t)


class MeshyAPI(Generator):
    """https://docs.meshy.ai - image-to-3d (data URI) -> poll -> GLB (textured)."""
    name, kind = "Meshy API", "api"
    base = "https://api.meshy.ai/openapi/v1/image-to-3d"

    def available(self, inp):
        return bool(os.environ.get("MESHY_API_KEY"))

    def generate(self, inp, log=print):
        rq, t = _http(), time.time()
        h = {"Authorization": f"Bearer {os.environ['MESHY_API_KEY']}"}
        r = rq.post(self.base, headers=h, timeout=60, json={
            "image_url": _png_data_uri(inp.cutout_png), "should_texture": True, "enable_pbr": True,
            "should_remesh": True, "target_polycount": 60000})
        r.raise_for_status()
        tid = r.json()["result"]

        def check():
            d = rq.get(f"{self.base}/{tid}", headers=h, timeout=30).json()
            st = d.get("status")
            if st == "SUCCEEDED":
                return "done", (d.get("model_urls") or {}).get("glb")
            if st in ("FAILED", "CANCELED", "EXPIRED"):
                return "error", (d.get("task_error") or {}).get("message", st)
            return "wait", f"{st} %{d.get('progress', 0)}"
        url = _poll(check, log=log, label="Meshy")
        return GenResult(_download(url, inp.work / "raw.glb"), True, self.name, time.time() - t)


class FalAPI(Generator):
    """https://fal.ai queue API with a hosted image-to-3D model (default Hunyuan3D v2.1, textured).
    FAL_MODEL overrides the model path (e.g. fal-ai/trellis)."""
    name, kind = "fal.ai API", "api"

    def available(self, inp):
        return bool(os.environ.get("FAL_KEY"))

    def generate(self, inp, log=print):
        rq, t = _http(), time.time()
        model = os.environ.get("FAL_MODEL", "fal-ai/hunyuan3d-v21")
        h = {"Authorization": f"Key {os.environ['FAL_KEY']}"}
        r = rq.post(f"https://queue.fal.run/{model}", headers=h, timeout=60,
                    json={"input_image_url": _png_data_uri(inp.cutout_png), "image_url": _png_data_uri(inp.cutout_png),
                          "textured_mesh": True})
        r.raise_for_status()
        q = r.json()
        status_url, result_url = q["status_url"], q["response_url"]

        def check():
            s = rq.get(status_url, headers=h, timeout=30).json()
            st = s.get("status")
            if st == "COMPLETED":
                return "done", None
            if st in ("FAILED", "ERROR"):
                return "error", st
            return "wait", st
        _poll(check, log=log, label="fal.ai")
        res = rq.get(result_url, headers=h, timeout=60).json()
        mesh = res.get("model_mesh") or res.get("model_glb") or res.get("glb") or {}
        url = mesh.get("url") if isinstance(mesh, dict) else mesh
        if not url:
            raise RuntimeError(f"fal.ai returned no GLB ({list(res)[:6]}).")
        return GenResult(_download(url, inp.work / "raw.glb"), True, self.name, time.time() - t)


# ------------------------------------------------------------------ registry

PROVIDERS: list[Generator] = [
    RetailerGLB(),
    TripoAPI(), MeshyAPI(), FalAPI(),
    ColabWorker(),
    TrellisSpace(),
    HFSpaceShape("tencent/Hunyuan3D-2.1", "Hunyuan3D-2.1", timeout_s=40, steps=30),
    HFSpaceShape("tencent/Hunyuan3D-2mv", "Hunyuan3D-2mv turbo", timeout_s=18, mv=True, steps=5),
    LocalHunyuan(),
]


def provider_order() -> list[str]:
    return [k.strip() for k in os.environ.get("ODA3D_GEN_ORDER", "retailer,api,colab,free,local").split(",")
            if k.strip()]


def ordered(inp: GenInput) -> list[Generator]:
    out = []
    for kind in provider_order():
        out += [g for g in PROVIDERS if g.kind == kind and g.available(inp)]
    return out


def status() -> dict:
    """For the UI: which providers are usable right now (no secrets)."""
    dummy = GenInput(Path("x.png"), Path("."))
    return {"api": [g.name for g in PROVIDERS if g.kind == "api" and g.available(dummy)],
            "free": [g.name for g in PROVIDERS if g.kind == "free"],
            "colab": bool(os.environ.get("ODA3D_COLAB_URL")),
            "local": LocalHunyuan().available(dummy),
            "hf_token": bool(_hf_token()),
            "order": [g.name for g in ordered(dummy) if g.kind != "retailer"]}


def _run_bounded(g: Generator, inp: GenInput, log) -> GenResult:
    """Bound Gradio setup, queue, inference and download, even if its client threads stall."""
    timeout = g.timeout_s
    if timeout is None:
        return g.generate(inp, log=log)
    with tempfile.TemporaryDirectory(prefix="provider-", dir=inp.work.resolve()) as temp:
        work = Path(temp)
        cmd = [sys.executable, "-m", "oda3d.product.gradio_worker", g.name, str(inp.cutout_png.resolve()), temp]
        try:
            proc = subprocess.run(cmd, timeout=timeout, capture_output=True, encoding="utf-8", errors="replace",
                                  cwd=Path(__file__).resolve().parents[2])
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{g.name} timed out after {timeout:g}s.") from exc
        result_file = work / "result.json"
        if not result_file.exists():
            raise RuntimeError(f"{g.name} worker exited with code {proc.returncode}.")
        result = json.loads(result_file.read_text(encoding="utf-8"))
        for line in result["log"]:
            log(line)
        if result.get("quota"):
            raise QuotaError(result["error"])
        if result.get("error"):
            raise RuntimeError(result["error"])
        out = inp.work / "raw.glb"
        shutil.move(work / "raw.glb", out)
        return GenResult(out, result["textured"], g.name, result["seconds"])


def generate(inp: GenInput, log=print, on_provider=None, validate=None) -> GenResult:
    errors = []
    quota = False
    for g in ordered(inp):
        if g.kind != "retailer" and inp.model_url and not inp.cutout_png.is_file():
            continue
        if on_provider:
            on_provider(g)
        log(f"Trying 3D provider: {g.name}.")
        try:
            result = _run_bounded(g, inp, log)
            if validate is not None:
                validate(result)
            return result
        except QuotaError as exc:
            quota = True
            errors.append(f"{g.name}: GPU quota reached")
            log(f"{g.name} reached its GPU quota ({str(exc)[:120]}).")
        except Exception as exc:
            errors.append(f"{g.name}: {str(exc)[:160]}")
            log(f"{g.name} failed: {str(exc)[:200]}")
    if quota:
        raise QuotaError("; ".join(errors))
    raise RuntimeError("; ".join(errors) or "No 3D providers are available.")


def thumb_png(rgba: np.ndarray, out: Path, size: int = 768) -> Path:
    """The cut-out the services get: square RGBA, object centered with a margin (what they are trained on)."""
    im = Image.fromarray(rgba).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    out.write_bytes(buf.getvalue())
    return out
