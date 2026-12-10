"""Depth Anything 3 wrapper: camera poses + consistent depth + metric scale in one pass.

Two checkpoints are combined (the same idea as DA3's "nested" model):
- an any-view model (cameras + depth that are consistent across all photos, up to scale);
  quality presets: fast = DA3-BASE, balanced = DA3-LARGE-1.1, best = DA3-GIANT-1.1 (CC BY-NC,
  fine for this non-commercial project; needs a GPU with >= 12 GB or a lot of patience on CPU)
- DA3METRIC-LARGE (mono): metric depth per photo -> one global scale factor (meters)

The upstream `depth_anything_3.api` module imports video/export dependencies
(moviepy, gsplat, ...); this wrapper builds the networks directly so only torch,
einops, addict, omegaconf, safetensors and huggingface_hub are needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import os

# small GPUs: fewer "out of memory" from fragmentation (read when CUDA first allocates)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

ANYVIEW = {"fast": "depth-anything/DA3-BASE",
           "balanced": "depth-anything/DA3-LARGE-1.1",
           "best": "depth-anything/DA3-GIANT-1.1"}
ANYVIEW_REPO = ANYVIEW["balanced"]  # default
METRIC_REPO = "depth-anything/DA3METRIC-LARGE"
_PRESETS = {"depth-anything/DA3-BASE": "da3-base", "depth-anything/DA3-SMALL": "da3-small",
            "depth-anything/DA3-LARGE": "da3-large", "depth-anything/DA3-LARGE-1.1": "da3-large",
            "depth-anything/DA3-GIANT": "da3-giant", "depth-anything/DA3-GIANT-1.1": "da3-giant",
            METRIC_REPO: "da3metric-large"}


def auto_quality(device: str) -> str:
    """best on big GPUs, balanced otherwise."""
    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory > 11e9:
        return "best"
    return "balanced"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


@dataclass
class DA3Result:
    images: np.ndarray       # [N,H,W,3] uint8 at processing resolution
    depth: np.ndarray        # [N,H,W] float32, meters (z-depth)
    conf: np.ndarray         # [N,H,W] float32, higher = more reliable
    w2c: np.ndarray          # [N,4,4] OpenCV world->camera, meters
    K: np.ndarray            # [N,3,3] intrinsics at processing resolution
    metric_scale: float      # factor applied to the any-view output
    scale_spread: float      # per-photo disagreement of that factor (0.1 = 10 %)
    per_scale: np.ndarray    # [N] metric factor estimated from each photo alone (nan = unknown)
    seconds: dict
    model: str = ""          # any-view checkpoint that was used
    gaussians: dict | None = None  # DA3-Giant GS head (DA3 world units, before metric scale):
                                   # means/scales/rotations(wxyz)/rgb/opacity, view = source photo


_cache: dict = {}


_stubbed = False


def _stub_evo() -> None:
    """The GS head imports DA3's pose-alignment helpers, which import `evo` (a trajectory-evaluation
    package) at module level, only for aligning to *given* camera poses, which we never pass."""
    import importlib.util
    import sys
    import types

    global _stubbed
    if _stubbed:
        return
    _stubbed = True

    def missing(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is None
        except ValueError:  # already stubbed
            return False

    if missing("evo"):
        for name in ("evo", "evo.core", "evo.core.trajectory"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["evo.core.trajectory"].PosePath3D = None
    if missing("e3nn"):
        # rotating spherical harmonics to world space needs e3nn; only the DC (view-independent) color
        # is exported and it is rotation invariant, so the rotation can be skipped
        from depth_anything_3.model import gs_adapter

        gs_adapter.rotate_sh = lambda sh, rotations: sh


HEAD_CHUNK = 2


def _tensor_cores() -> bool:
    """GTX 16xx (Turing without tensor cores, e.g. GTX 1650): fp16 matrix math is ~5x SLOWER than fp32 there
    (measured 0.34 vs 1.62 TFLOPS) - run in fp32."""
    if not torch.cuda.is_available():
        return False
    return "GTX 16" not in torch.cuda.get_device_name(0) and torch.cuda.get_device_capability()[0] >= 7


def _small_gpu() -> bool:
    """< 8 GB (GTX 1650 / laptop GPUs): fp16 backbone weights, one model on the GPU at a time."""
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 8e9


def _load(repo: str, device: str, half: bool = False):
    use_half = device == "cuda" and (half or (_small_gpu() and _tensor_cores()))
    key = (repo, device, use_half)
    if key in _cache:
        return _cache[key]
    _stub_evo()
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY

    net = create_object(load_config(MODEL_REGISTRY[_PRESETS[repo]]))
    sd = load_file(hf_hub_download(repo, "model.safetensors"))
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "_aux" not in k]  # auxiliary ray head, unused with cam_dec
    if missing:
        raise RuntimeError(f"{repo}: {len(missing)} missing weights, e.g. {missing[:3]}")
    net = net.eval().to(device)
    head = getattr(net, "head", None)
    if device == "cuda" and head is not None:
        # the depth head runs in fp32 over all views at once (default chunk 8): on a small GPU (4 GB) decode
        # two views at a time - same result, a fraction of the memory
        import functools
        import inspect

        if "chunk_size" in inspect.signature(head.forward).parameters:
            head.forward = functools.partial(head.forward, chunk_size=HEAD_CHUNK)
    if use_half and getattr(net, "backbone", None) is not None:
        net.backbone.half()  # fp16 weights halve backbone VRAM (works on CC 7.5 GTX 1650 as well)
        bb_forward = net.backbone.forward

        def _f32(o):  # the heads run in fp32 (autocast off): hand them fp32 features
            if torch.is_tensor(o):
                return o.float() if o.dtype == torch.float16 else o
            if isinstance(o, (list, tuple)):
                return type(o)(_f32(e) for e in o)
            return o

        net.backbone.forward = lambda *a, **k: _f32(bb_forward(*a, **k))
    _cache[key] = net
    return net


def _preprocess(images: list[np.ndarray], res: int) -> torch.Tensor:
    from depth_anything_3.utils.io.input_processor import InputProcessor

    t, _, _ = InputProcessor()(images, None, None, res, "upper_bound_resize",
                               num_workers=1, sequential=True, desc=None)
    return t  # [N,3,H,W] normalized


def _autocast(device: str, force_fp16: bool = False):
    if device == "cuda":
        if force_fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        # bf16 only on Ampere+ (sm_80): Turing (GTX 16xx / RTX 20xx) "supports" it by emulation, and then the
        # attention falls back to the full-matrix math kernel (GBs); fp16 gets the memory-efficient kernel
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        if not _tensor_cores():
            return torch.autocast("cuda", enabled=False)
        return torch.autocast("cuda", dtype=dtype)
    return torch.autocast("cpu", enabled=False)


def run(images: list[np.ndarray], device: str | None = None, res: int = 504,
        metric: bool = True, quality: str = "auto", gaussians: bool = False) -> DA3Result:
    """images: RGB uint8 arrays (any size; all are resized to the same processing size).
    On a small GPU (e.g. 4 GB GTX 1650): tries fp32 first when it fits (faster without tensor cores),
    then gracefully backs off to fp16 weights/autocast and lower resolution (392 px) before falling
    back to CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        # keep the resolution as long as possible (depth detail): fp16 weights first, then one step
        # down (588), 392 only as the last GPU try. A T4 with 17 photos went straight to 392 before.
        attempts = [(False, res), (True, res)]
        if res > 588:
            attempts.append((True, 588))
        if res > 392:
            attempts.append((True, 392))
        for force_fp16, try_res in attempts:
            try:
                return _run(images, device, try_res, metric, quality, gaussians, force_fp16=force_fp16)
            except torch.OutOfMemoryError:
                unload()
                print(f"[da3] CUDA OOM ({len(images)} photos, res={try_res}, fp16={force_fp16}); backing off")
        print(f"[da3] {len(images)} photos do not fit in GPU memory even in fp16: running on the CPU")
        device = "cpu"
    return _run(images, device, res, metric, quality, gaussians, force_fp16=False)


@torch.inference_mode()
def _run(images, device, res, metric, quality, gaussians, force_fp16: bool = False) -> DA3Result:
    secs = {}
    t0 = time.time()
    x = _preprocess(images, res)
    if x.dim() == 5:
        x = x[0]
    x = x.to(device)[None].float()  # [1,N,3,H,W]
    secs["preprocess"] = time.time() - t0

    t0 = time.time()
    if quality == "auto":
        quality = auto_quality(device)
    repo = ANYVIEW.get(quality, quality)  # a preset name or a repo id
    if device == "cuda" and len(_cache) and not any(k[0] == repo and k[2] == force_fp16 for k in _cache):
        unload()  # switching models or precision: free VRAM first
    net = _load(repo, device, half=force_fp16)
    secs["load_anyview"] = time.time() - t0
    t0 = time.time()
    want_gs = gaussians and getattr(net, "gs_head", None) is not None  # only the Giant model has it
    with _autocast(device, force_fp16=force_fp16):
        out = net(x, None, None, [], want_gs, False, "saddle_balanced")
    gs = _gaussians_np(out, x.shape[1]) if want_gs else None
    depth = out["depth"].float().reshape(x.shape[1], x.shape[-2], x.shape[-1])
    conf = out["depth_conf"].float().reshape(depth.shape)
    ext = out["extrinsics"].float()[0]  # [N,3,4] or [N,4,4] world->camera
    K = out["intrinsics"].float()[0]
    secs["anyview"] = time.time() - t0

    scale, spread = 1.0, float("nan")
    per = np.full(x.shape[1], np.nan)
    if metric:
        t0 = time.time()
        if device == "cuda" and _small_gpu():
            del net, out
            unload()  # the metric model needs the room
        mnet = _load(METRIC_REPO, device, half=force_fp16)
        secs["load_metric"] = time.time() - t0
        t0 = time.time()
        # DA3METRIC-LARGE is monocular: chunking views on small GPUs avoids OOM with identical results
        chunk = 4 if (device == "cuda" and _small_gpu()) else x.shape[1]
        mdepths, skies = [], []
        for s0 in range(0, x.shape[1], chunk):
            xc = x[:, s0:s0 + chunk]
            with _autocast(device, force_fp16=force_fp16):
                mout = mnet(xc, None, None, [], False, False, "first")
            mdepths.append(mout["depth"].float().reshape(xc.shape[1], x.shape[-2], x.shape[-1]))
            if "sky" in mout and mout["sky"] is not None:
                skies.append(mout["sky"].float().reshape(xc.shape[1], x.shape[-2], x.shape[-1]))
        mdepth = torch.cat(mdepths, dim=0)
        focal = (K[:, 0, 0] + K[:, 1, 1]) / 2
        mdepth = mdepth * (focal[:, None, None] / 300.0)  # DA3-metric convention
        valid = (conf >= conf.flatten().median()) & (depth > 1e-3) & (mdepth > 1e-2)
        if len(skies) == len(mdepths):
            valid &= torch.cat(skies, dim=0) < 0.3
        a, b = mdepth[valid], depth[valid]
        scale = float((a * b).sum() / (b * b).sum().clamp_min(1e-12))
        for i in range(len(depth)):
            if valid[i].sum() > 100:
                per[i] = float((mdepth[i][valid[i]] * depth[i][valid[i]]).sum()
                               / (depth[i][valid[i]] ** 2).sum().clamp_min(1e-12))
        ok = per[np.isfinite(per)]
        spread = float(np.std(ok) / max(np.mean(ok), 1e-9)) if len(ok) else float("nan")
        secs["metric"] = time.time() - t0

    w2c = torch.eye(4, device=ext.device).repeat(len(ext), 1, 1)
    w2c[:, :3, :4] = ext[:, :3, :4]
    w2c[:, :3, 3] *= scale
    imgs = x[0].permute(0, 2, 3, 1).cpu().numpy() * IMAGENET_STD + IMAGENET_MEAN
    return DA3Result(
        images=(np.clip(imgs, 0, 1) * 255).astype(np.uint8),
        depth=(depth * scale).cpu().numpy().astype(np.float32),
        conf=conf.cpu().numpy().astype(np.float32),
        w2c=w2c.cpu().numpy().astype(np.float64),
        K=K.cpu().numpy().astype(np.float64),
        metric_scale=scale, scale_spread=spread, per_scale=per * 1.0, seconds=secs, model=repo,
        gaussians=gs,
    )


def _gaussians_np(out, n_views: int) -> dict | None:
    g = out.get("gaussians") if hasattr(out, "get") else getattr(out, "gaussians", None)
    if g is None:
        return None
    means = g.means.float()[0]
    count = means.shape[0]
    sh = g.harmonics.float()[0]  # [G,3,d_sh]
    op = g.opacities.float()[0]
    if op.dim() > 1:  # opacity SH: keep the DC term
        op = op.reshape(count, -1)[:, 0]
    C0 = 0.28209479177387814
    return {
        "means": means.cpu().numpy(),
        "scales": g.scales.float()[0].cpu().numpy(),
        "rotations": g.rotations.float()[0].cpu().numpy(),  # wxyz, world
        "rgb": np.clip(0.5 + C0 * sh[..., 0].cpu().numpy(), 0, 1),
        "opacity": op.cpu().numpy(),
        "view": np.repeat(np.arange(n_views), count // n_views),
    }


def unload() -> None:
    _cache.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
