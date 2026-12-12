"""Object-removal inpainting with Moebius (hustvl, ECCV 2026, https://github.com/hustvl/Moebius, HUSTVL License 1.0).

Moebius is a 0.22B latent-diffusion inpainter distilled for removal: it continues the surroundings instead of
painting a new object. On this project's rooms (hidden real wall/floor/door patches) it is ~7 dB closer to the truth
than LaMa (33.3 vs 25.7, 28.7 vs 22.6, 30.0 vs 23.6 dB) and keeps texture where LaMa smears.

Used for the photo pixels a removal leaves behind (`edit._photo_fill`); LaMa stays the fallback and keeps the plane
mosaics (5 mm texture grids, far from the photos Moebius was trained on).

Settings (from the official infer/utils.py, measured here):
- DDIM, cfg 2.0, noise offset 0.0357, 512 px, the official `pretrained` weight (general; beats `ft_places2` by
  ~0.5 dB here).
- strength 1.0: the official 0.99 starts from the noised photo, so the removed object (or a black hole) leaks into
  the fill as a ghost. Starting from pure noise removes that.
- 10 steps: same quality as 20 (within 0.06 dB), ~7 s instead of ~14 s on a GTX 1650; 2.1 GB peak, fp32 (fp16
  breaks on GTX 16xx).

The code is fetched once from a pinned commit (sha256-checked), the weights from the Hugging Face Hub.
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
import tarfile
import threading
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

COMMIT = "f1e3c91a83f8f7adcb8402d0b86a56c22f58c06e"
TAR_SHA256 = "ca831d9724798e2f40e51530d5002ee61f10232f3b85c8830f4aac5b124ae775"
WEIGHT = ("hustvl/Moebius", "pretrained/diffusion_pytorch_model.bin")
VAE = ("hustvl/PixelHacker", "vae/config.json", "vae/diffusion_pytorch_model.bin")
STEPS, CFG, NOISE_OFFSET, SIZE = 10, 2.0, 0.0357, 512
_KEEP = ("removal/", "model_lib/", "utils.py", "utils_infer.py", "config/model_cfg/moebius.yaml", "LICENSE")

_lock = threading.Lock()
_pipe = None
_device = None


def cache_dir() -> Path:
    return Path(os.environ.get("ODA3D_MODELS", Path.home() / ".cache" / "oda3d")) / f"moebius-{COMMIT[:12]}"


def _code(log=print) -> Path:
    """The Moebius source at the pinned commit (only the inference parts), downloaded once."""
    d = cache_dir()
    if (d / "removal" / "v1_2" / "pipeline.py").exists():
        return d
    log("[moebius] kod indiriliyor (bir kere)")
    url = f"https://github.com/hustvl/Moebius/archive/{COMMIT}.tar.gz"
    data = urllib.request.urlopen(url, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != TAR_SHA256:
        raise RuntimeError("Moebius kodu doğrulanamadı (sha256 farklı)")
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    root = f"Moebius-{COMMIT}/"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.startswith(root):
                continue
            rel = m.name[len(root):]
            if not rel or not any(rel == k or rel.startswith(k) for k in _KEEP):
                continue
            if not (m.isfile() or m.isdir()) or ".." in Path(rel).parts or rel.startswith("/"):
                continue
            m.name = rel
            tf.extract(m, tmp, filter="data")
    tmp.rename(d)
    return d


def _load(device: str, log=print):
    global _pipe, _device
    import torch
    from huggingface_hub import hf_hub_download

    repo = _code(log)
    # only the distillation teacher (PixelHacker's GLA UNet) imports flash-linear-attention
    for name in ("fla", "fla.ops", "fla.ops.gla", "fla.models", "fla.models.gla", "fla.models.gla.modeling_gla",
                 "fla.modules"):
        sys.modules.setdefault(name, mock.MagicMock())
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from diffusers import AutoencoderKL, DDIMScheduler
    from removal.v1_2 import build_removal_model, load_cfg, load_removal_model
    from removal.v1_2.pipeline import RemovalSDXLPipeline_BatchMode

    log("[moebius] model yükleniyor (ilk kullanımda ağırlıklar iner, ~1.2 GB)")
    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):  # the model code prints every block it builds
        model = build_removal_model(load_cfg(str(repo / "config/model_cfg/moebius.yaml")), 20).to(device)
        load_removal_model(model, hf_hub_download(*WEIGHT), device)
    vae = AutoencoderKL.from_config(AutoencoderKL.load_config(hf_hub_download(VAE[0], VAE[1])))
    vae.load_state_dict(torch.load(hf_hub_download(VAE[0], VAE[2]), map_location="cpu", weights_only=True))
    vae.to(device)
    sch = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000,
                        clip_sample=False)
    pipe = RemovalSDXLPipeline_BatchMode(removal_model=model, vae=vae, scheduler=sch, device=device, dtype=torch.float)
    # strength 1.0 indexes the schedule with a timestep on `device`
    pipe.noise_scheduler.alphas_cumprod = pipe.noise_scheduler.alphas_cumprod.to(device)
    _pipe, _device = pipe, device
    return pipe


def unload():
    global _pipe, _device
    with _lock:
        if _pipe is None:
            return
        _pipe, _device = None, None
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def inpaint(img: np.ndarray, hole: np.ndarray, steps: int = STEPS, log=print, strength: float = 1.0) -> np.ndarray:
    """img HxWx3 uint8, hole HxW bool -> img with the hole filled (outside unchanged but for a 3 px feather).
    Raises when Moebius cannot run (no network on first use, out of memory); the caller falls back to LaMa."""
    import torch
    from PIL import Image

    if not hole.any():
        return img
    H, W = hole.shape
    if H != W:  # the network infers its token grid as a square: pad the short side by mirroring the picture
        import cv2

        s = max(H, W)
        py, px = s - H, s - W
        pad = (py // 2, py - py // 2, px // 2, px - px // 2)
        sq = cv2.copyMakeBorder(img, *pad, cv2.BORDER_REFLECT_101)
        hq = cv2.copyMakeBorder(hole.astype(np.uint8), *pad, cv2.BORDER_CONSTANT, value=0) > 0
        res = inpaint(sq, hq, steps, log, strength)
        return res[pad[0]:pad[0] + H, pad[2]:pad[2] + W]
    with _lock:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipe = _pipe if _pipe is not None and _device == device else _load(device, log)
        try:
            # exactly SIZE x SIZE in: the pipeline's own resize can round one side down (511 -> 448) and the
            # network needs a square token grid
            im_in = Image.fromarray(img).resize((SIZE, SIZE), Image.LANCZOS)
            hm_in = Image.fromarray(hole.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.BILINEAR)
            hm_in = hm_in.point(lambda x: 255 if x > 0 else 0)  # any covered pixel is hole: nothing of the object stays
            out = pipe([im_in], [hm_in], image_size=SIZE,
                       num_steps=steps, guidance_scale=CFG, paste=True, compensate=False, noise_offset=NOISE_OFFSET,
                       strength=strength)[0]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise
    # the pipeline returns the whole picture at its working size (long side 512): only the hole is taken from it,
    # the real pixels around stay at full resolution
    import cv2

    gen = np.asarray(out.convert("RGB").resize((img.shape[1], img.shape[0]), Image.LANCZOS)).astype(np.float32)
    w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)
    w = np.maximum(w, hole.astype(np.float32))[..., None]
    return np.clip(gen * w + img.astype(np.float32) * (1 - w) + 0.5, 0, 255).astype(np.uint8)
