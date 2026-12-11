"""Image -> 3D shape providers, tried in order until one succeeds.

    retailer   the shop's own 3D model (IKEA): exact, instant, textured
    api        paid services, used automatically when their key is set (best quality, ~30-90 s, textured):
                 TRIPO_API_KEY  (Tripo, tripo3d.ai)      MESHY_API_KEY (Meshy, meshy.ai)
                 FAL_KEY        (fal.ai: Hunyuan3D / TRELLIS hosted)
    colab      our Colab notebook (free T4, no quota): ODA3D_COLAB_URL = its Gradio share link
    free       Hugging Face ZeroGPU Spaces (shape only; the texture is projected from the photo in bake.py):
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
import os
import shutil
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
    kind = "free"   # retailer | api | free

    def available(self, inp: GenInput) -> bool:
        return True

    def generate(self, inp: GenInput, log=print) -> GenResult:
        raise NotImplementedError


# ------------------------------------------------------------------ retailer

class RetailerGLB(Generator):
    name, kind = "Satıcının 3D modeli", "retailer"

    def available(self, inp):
        return bool(inp.model_url)

    def generate(self, inp, log=print):
        from .fetch import get_bytes

        t = time.time()
        data = get_bytes(inp.model_url, referer=inp.referer)
        out = inp.work / "raw.glb"
        out.write_bytes(data)
        return GenResult(out, True, self.name, time.time() - t)


# ------------------------------------------------------------------ free: Hugging Face Spaces

def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _quota_msg(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(k in s for k in ("quota", "zerogpu", "gpu duration", "exceeded", "too many requests", "429"))


class HFSpaceShape(Generator):
    kind = "free"

    def __init__(self, space: str, label: str, mv: bool = False, steps: int = 30):
        self.space, self.name, self.mv, self.steps = space, label, mv, steps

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
            raise RuntimeError(f"{self.space}: model dosyası dönmedi")
        out = inp.work / "raw.glb"
        shutil.copy(path, out)
        return GenResult(out, False, self.name, time.time() - t)


class ColabWorker(Generator):
    """Our own Colab notebook (notebooks/oda3d_product_colab.ipynb): Hunyuan3D-2.1 shape on a free T4,
    reachable through the Gradio share link it prints. Set ODA3D_COLAB_URL to that link."""
    name, kind = "Colab GPU (ücretsiz)", "colab"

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


def local_available() -> bool:
    """hy3dgen installed, the Hunyuan3D-2mini turbo weights downloaded and a CUDA GPU present."""
    try:
        import importlib.util

        if importlib.util.find_spec("hy3dgen") is None:
            return False
        from huggingface_hub import try_to_load_from_cache

        ok = try_to_load_from_cache("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors")
        if not isinstance(ok, str):
            return False
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


class LocalHunyuan(Generator):
    """Hunyuan3D-2mini turbo on this computer's GPU (no quota). Runs in a child process under the GPU lock
    (shared with room builds), so its GPU memory is returned completely afterwards."""
    name, kind = "Yerel GPU: Hunyuan3D-2mini (ücretsiz)", "local"

    def available(self, inp):
        return os.environ.get("ODA3D_LOCAL_3D", "1") != "0" and local_available()

    def generate(self, inp, log=print):
        import subprocess
        import sys
        from contextlib import nullcontext

        t = time.time()
        out = inp.work / "raw.glb"
        with (inp.gpu_lock if inp.gpu_lock is not None else nullcontext()):
            log("  yerel GPU'da şekil üretiliyor (Hunyuan3D-2mini turbo)")
            r = subprocess.run([sys.executable, "-m", "oda3d.product.local_gen", str(inp.cutout_png), str(out)],
                               capture_output=True, text=True, timeout=1800,
                               cwd=str(Path(__file__).resolve().parents[2]))
        if r.returncode != 0 or not out.exists():
            raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout) else "yerel üretim başarısız")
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
    raise TimeoutError(f"{label}: zaman aşımı")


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
            raise RuntimeError(f"fal.ai: GLB yok ({list(res)[:6]})")
        return GenResult(_download(url, inp.work / "raw.glb"), True, self.name, time.time() - t)


# ------------------------------------------------------------------ registry

PROVIDERS: list[Generator] = [
    RetailerGLB(),
    TripoAPI(), MeshyAPI(), FalAPI(),
    ColabWorker(),
    HFSpaceShape("tencent/Hunyuan3D-2.1", "Hunyuan3D-2.1 (ücretsiz)", steps=30),
    HFSpaceShape("tencent/Hunyuan3D-2mv", "Hunyuan3D-2mv turbo (ücretsiz)", mv=True, steps=5),
    LocalHunyuan(),
]


def ordered(inp: GenInput) -> list[Generator]:
    order = [k.strip() for k in os.environ.get("ODA3D_GEN_ORDER", "retailer,api,colab,free,local").split(",") if k.strip()]
    out = []
    for kind in order:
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


def generate(inp: GenInput, log=print) -> GenResult:
    errors = []
    quota = False
    for g in ordered(inp):
        log(f"  3D: {g.name} deneniyor")
        try:
            return g.generate(inp, log=log)
        except QuotaError as exc:
            quota = True
            errors.append(f"{g.name}: GPU kotası doldu")
            log(f"  {g.name}: ücretsiz GPU kotası doldu ({str(exc)[:120]})")
        except Exception as exc:
            errors.append(f"{g.name}: {str(exc)[:160]}")
            log(f"  {g.name} başarısız: {str(exc)[:200]}")
    if quota:
        raise QuotaError("; ".join(errors))
    raise RuntimeError("3D model üretilemedi: " + "; ".join(errors))


def thumb_png(rgba: np.ndarray, out: Path, size: int = 768) -> Path:
    """The cut-out the services get: square RGBA, object centered with a margin (what they are trained on)."""
    im = Image.fromarray(rgba).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    out.write_bytes(buf.getvalue())
    return out
