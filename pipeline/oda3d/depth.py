"""Monocular depth prior (Depth Anything V2) aligned to the sparse COLMAP depth.

Indoors, plain walls and floors leave too few sparse points; without a prior,
Gaussian splatting produces wavy walls and floaters. For each frame the network's
relative disparity is fitted to the sparse points with a scale/shift (a*d + b)
and saved as metric (COLMAP-unit) depth. Frames that disagree with the sparse
points are skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import DepthConfig
from .scene import Scene


def fit_scale_shift(pred_disp: np.ndarray, target_disp: np.ndarray, iters: int = 3) -> tuple[float, float, float]:
    """Robust least squares for target ≈ a*pred + b. Returns (a, b, corr)."""
    x, y = pred_disp.astype(np.float64), target_disp.astype(np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 20:
        return 0.0, 0.0, 0.0
    keep = np.ones(len(x), bool)
    a = b = 0.0
    for _ in range(iters):
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(a * x + b - y)
        keep = res <= np.quantile(res, 0.8)  # drop the worst 20% (outliers)
        if keep.sum() < 20:
            break
    corr = float(np.corrcoef(x[keep], y[keep])[0, 1]) if keep.sum() > 2 else 0.0
    return float(a), float(b), corr


def compute_depth_priors(scene: Scene, out_dir: Path, cfg: DepthConfig, device: str = "cuda") -> dict:
    import torch
    from PIL import Image
    from transformers import pipeline

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = pipeline("depth-estimation", model=cfg.model, device=0 if device == "cuda" else -1)

    report = {"model": cfg.model, "frames": {}}
    used = 0
    for f in scene.frames:
        img = Image.open(f.path).convert("RGB")
        w, h = f.width // cfg.resolution_div, f.height // cfg.resolution_div
        with torch.no_grad():
            pred = pipe(img)["predicted_depth"]
        pred = pred.squeeze().float().cpu().numpy()
        # DA-V2 outputs relative disparity; bring it to the target size
        disp = np.asarray(
            Image.fromarray(pred).resize((w, h), Image.BILINEAR), np.float32
        )
        uv = f.sparse_uv / cfg.resolution_div
        ix = np.clip(uv[:, 0].astype(int), 0, w - 1)
        iy = np.clip(uv[:, 1].astype(int), 0, h - 1)
        a, b, corr = fit_scale_shift(disp[iy, ix], 1.0 / f.sparse_z)
        ok = corr >= cfg.min_corr and a > 0
        entry = {"corr": round(corr, 3), "used": bool(ok), "n_sparse": int(len(uv))}
        if ok:
            metric_disp = a * disp + b
            depth = np.where(metric_disp > 1e-6, 1.0 / np.maximum(metric_disp, 1e-6), 0.0)
            # values far outside the sparse-point range are unreliable
            zmax = np.quantile(f.sparse_z, 0.98) * 3.0
            depth[(depth > zmax) | (depth <= 0)] = 0.0
            np.save(out_dir / (Path(f.name).stem + ".npy"), depth.astype(np.float16))
            used += 1
        report["frames"][f.name] = entry
    report["used"] = used
    report["total"] = len(scene.frames)
    (out_dir / "depth.json").write_text(json.dumps(report, indent=2))
    del pipe
    if device == "cuda":
        torch.cuda.empty_cache()
    return report
