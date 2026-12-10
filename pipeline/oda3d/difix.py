"""Optional Difix3D+ refinement of the AI-filled views (NVIDIA, CVPR 2025; github.com/nv-tlabs/Difix3D).

Difix is a single-step diffusion model (SD-Turbo) that cleans up renders of a 3D reconstruction
("remove degradation"), guided by a nearby real photo. Here it refines each AI fill view (texture.py:
the rendered view + LaMa's completion of the unseen texels) before the result is written back into
the texture; seen texels are never changed.

Difix pins old library versions (diffusers 0.25, transformers 4.38, huggingface-hub 0.25) that clash
with Depth Anything 3, so it runs in its OWN Python environment as a worker process:

    DIFIX_PYTHON=/path/to/difix-env/bin/python  DIFIX_SRC=/path/to/Difix3D/src

(defaults: ~/difix/.venv/bin/python and ~/difix/repo/src). The model (nvidia/difix_ref, ~4 GB fp32)
is loaded once per build. GPUs with < 8 GB run it at 576 px with CPU offload; GTX 16xx cards give NaN in
fp16 (black images) and run it in fp32 streamed layer by layer (~5-10 s/view on a 4 GB GTX 1650); bigger
GPUs at up to 1024 px in fp16.

Measured on held-out photos (8-photo kitchen, 4 GB GPU, as a filter on the rendered views): +0.05 dB.
Off by default; enable with PhotoRoomConfig(difix=True) / `--difix`.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

MODEL = "nvidia/difix_ref"

WORKER = r'''
import sys, json, torch, cv2, numpy as np
sys.path.insert(0, sys.argv[1])
from pipeline_difix import DifixPipeline
from PIL import Image
cuda = torch.cuda.is_available()
big = cuda and torch.cuda.get_device_properties(0).total_memory > 8e9
# GTX 16xx / pre-Turing: the fp16 UNet gives NaN (black images) -> fp32, streamed layer by layer (fits 4 GB)
fp32 = cuda and ("GTX 16" in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) < (7, 0))
dt = torch.float32 if (fp32 or not cuda) else torch.float16
pipe = DifixPipeline.from_pretrained(sys.argv[2], trust_remote_code=True, torch_dtype=dt)
pipe.vae.to(torch.float32)  # the SD-Turbo VAE overflows in fp16 (black output)
_enc, _dec, _uf = pipe.vae.encode, pipe.vae.decode, pipe.unet.forward
pipe.vae.encode = lambda x, *a, **k: _enc(x.float(), *a, **k)
def _decode(z, *a, **k):
    out = _dec(z.float(), *a, **k)
    return (out[0].to(dt),) + tuple(out[1:]) if isinstance(out, tuple) else out
pipe.vae.decode = _decode
pipe.unet.forward = lambda x, *a, **k: _uf(x.to(dt), *a, **k)
if big:
    pipe.to("cuda")
elif fp32:
    pipe.enable_sequential_cpu_offload()
elif cuda:
    pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=True)
side = 1024 if big else 576
print("ready", flush=True)
for line in sys.stdin:
    job = json.loads(line)
    img = cv2.cvtColor(cv2.imread(job["in"]), cv2.COLOR_BGR2RGB)
    ref = cv2.cvtColor(cv2.imread(job["ref"]), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    out = None
    for sd in (side, side * 3 // 4, side // 2):  # smaller on out-of-memory
        s = min(1.0, sd / max(H, W))
        H8, W8 = max(8, int(H * s) // 8 * 8), max(8, int(W * s) // 8 * 8)
        inp = Image.fromarray(cv2.resize(img, (W8, H8), interpolation=cv2.INTER_AREA))
        rf = Image.fromarray(cv2.resize(ref, (W8, H8), interpolation=cv2.INTER_AREA))
        try:
            with torch.inference_mode():
                out = pipe("remove degradation", image=inp, ref_image=rf, num_inference_steps=1, timesteps=[199],
                           guidance_scale=0.0).images[0]
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    if out is None:
        print("oom", flush=True)
        continue
    out = cv2.resize(np.asarray(out), (W, H), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(job["out"], cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print("ok", flush=True)
'''

_proc: subprocess.Popen | None = None
_tmp: Path | None = None


def _paths() -> tuple[str, str]:
    py = os.environ.get("DIFIX_PYTHON", str(Path.home() / "difix/.venv/bin/python"))
    src = os.environ.get("DIFIX_SRC", str(Path.home() / "difix/repo/src"))
    return py, src


def available() -> bool:
    py, src = _paths()
    return Path(py).exists() and (Path(src) / "pipeline_difix.py").exists()


def _start() -> subprocess.Popen:
    global _proc, _tmp
    if _proc is not None and _proc.poll() is None:
        return _proc
    if not available():
        py, src = _paths()
        raise RuntimeError(f"Difix not installed (DIFIX_PYTHON={py}, DIFIX_SRC={src})")
    py, src = _paths()
    _tmp = Path(tempfile.mkdtemp(prefix="difix-"))
    (_tmp / "worker.py").write_text(WORKER)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",  # 740 MB lost to fragmentation otherwise
               # PyTorch only: the old transformers would import Colab's TensorFlow / JAX (Keras 3 breaks it)
               USE_TF="0", USE_TORCH="1", USE_FLAX="0", USE_JAX="0", TRANSFORMERS_NO_TF="1")
    _free_gpu()
    # the worker's errors go to a log (Colab does not show a subprocess' stderr in the cell)
    _log = open(_tmp / "worker.log", "w")
    _proc = subprocess.Popen([py, "-u", str(_tmp / "worker.py"), src, MODEL], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=_log, text=True, bufsize=1, env=env)
    line = _proc.stdout.readline().strip()
    if line != "ready":
        stop()
        raise RuntimeError(f"Difix worker failed to start: {_log_tail()}")
    atexit.register(stop)
    return _proc


def _free_gpu() -> None:
    """Difix needs a few GB: drop DA3 / LaMa from this process' GPU memory first (they reload if needed)."""
    try:
        import torch

        from . import completion, da3

        da3.unload()
        completion.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _log_tail(n: int = 12) -> str:
    try:
        lines = [x for x in (_tmp / "worker.log").read_text().splitlines()
                 if x.strip() and "warn" not in x.lower() and "pytree" not in x]
        return "\n".join(lines[-n:]) or "(no error output)"
    except Exception:
        return "(no log)"


def refine(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """img, ref: uint8 RGB. Returns the Difix-refined img (same size)."""
    p = _start()
    i, r, o = _tmp / "in.png", _tmp / "ref.jpg", _tmp / "out.png"
    cv2.imwrite(str(i), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(r), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    p.stdin.write(json.dumps({"in": str(i), "ref": str(r), "out": str(o)}) + "\n")
    p.stdin.flush()
    ans = p.stdout.readline().strip()
    if ans == "oom":
        raise RuntimeError("Difix: GPU out of memory for this view")
    if ans != "ok":
        stop()
        raise RuntimeError(f"Difix worker stopped: {_log_tail()}")
    return cv2.cvtColor(cv2.imread(str(o)), cv2.COLOR_BGR2RGB)


def stop() -> None:
    global _proc
    if _proc is not None:
        try:
            _proc.stdin.close()
            _proc.wait(timeout=20)
        except Exception:
            _proc.kill()
        _proc = None


if __name__ == "__main__":  # quick check: python -m oda3d.difix in.jpg ref.jpg out.jpg
    a = [cv2.cvtColor(cv2.imread(x), cv2.COLOR_BGR2RGB) for x in sys.argv[1:3]]
    cv2.imwrite(sys.argv[3], cv2.cvtColor(refine(*a), cv2.COLOR_RGB2BGR))
    stop()
