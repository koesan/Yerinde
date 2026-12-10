"""Gaussian splat model: parameters, rendering, saving/loading, PLY export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814  # SH degree-0 constant


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / C0


def knn_mean_dist(points: np.ndarray, k: int = 3) -> np.ndarray:
    from scipy.spatial import cKDTree

    d, _ = cKDTree(points).query(points, k=k + 1)
    return np.sqrt((d[:, 1:] ** 2).mean(1))


def init_params(points: np.ndarray, colors: np.ndarray, sh_degree: int,
                init_opacity: float, init_scale: float, device: str) -> torch.nn.ParameterDict:
    pts = torch.from_numpy(points).float()
    rgb = torch.from_numpy(colors.astype(np.float32) / 255.0)
    dist = torch.from_numpy(knn_mean_dist(points)).float().clamp_min(1e-7)
    n = len(pts)
    scales = torch.log(dist * init_scale)[:, None].repeat(1, 3)
    quats = torch.rand(n, 4)
    opac = torch.logit(torch.full((n,), init_opacity))
    sh = torch.zeros(n, (sh_degree + 1) ** 2, 3)
    sh[:, 0] = rgb_to_sh(rgb)
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opac),
        "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
        "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
    }).to(device)


def make_optimizers(splats: torch.nn.ParameterDict, scene_scale: float) -> dict:
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    return {
        name: torch.optim.Adam([{"params": splats[name], "lr": lr, "name": name}], eps=1e-15)
        for name, lr in lrs.items()
    }


def render(splats, viewmats: torch.Tensor, Ks: torch.Tensor, width: int, height: int,
           sh_degree: int, mode: str = "RGB", camera_model: str = "pinhole",
           backgrounds: torch.Tensor | None = None, mask: torch.Tensor | None = None):
    """viewmats: [C,4,4] world->camera, Ks: [C,3,3]. Returns (colors [C,H,W,D], alphas, info)."""
    from gsplat import rasterization

    means, quats = splats["means"], splats["quats"]
    scales = torch.exp(splats["scales"])
    opac = torch.sigmoid(splats["opacities"])
    colors = torch.cat([splats["sh0"], splats["shN"]], 1)
    if mask is not None:
        means, quats, scales, opac, colors = means[mask], quats[mask], scales[mask], opac[mask], colors[mask]
    return rasterization(
        means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
        viewmats=viewmats, Ks=Ks, width=width, height=height,
        sh_degree=sh_degree, packed=False, render_mode=mode,
        camera_model=camera_model, backgrounds=backgrounds,
    )


def save_checkpoint(path: Path, splats, step: int, extra: dict | None = None) -> None:
    data = {"step": step, "splats": {k: v.detach().cpu() for k, v in splats.items()}}
    if extra:
        data.update(extra)
    tmp = Path(str(path) + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_splats(path: Path, device: str = "cuda") -> tuple[torch.nn.ParameterDict, dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    splats = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v) for k, v in data["splats"].items()}
    ).to(device)
    return splats, data


from .plyio import write_ply  # noqa: E402,F401  (backward compatibility)


def splats_to_numpy(splats, keep: np.ndarray | None = None) -> dict:
    out = {k: v.detach().float().cpu().numpy() for k, v in splats.items()}
    if keep is not None:
        out = {k: v[keep] for k, v in out.items()}
    return out


def ssim_fn():
    """fused-ssim if available (fast), otherwise a pure PyTorch SSIM."""
    try:
        from fused_ssim import fused_ssim

        return lambda a, b: fused_ssim(a, b, padding="valid")
    except Exception:
        pass

    def gaussian_window(size=11, sigma=1.5, device="cuda"):
        g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma**2))
        g = (g / g.sum())[:, None]
        return (g @ g.T)[None, None].repeat(3, 1, 1, 1)

    cache = {}

    def ssim(a, b):
        key = a.device
        if key not in cache:
            cache[key] = gaussian_window(device=a.device)
        w = cache[key]
        mu_a = F.conv2d(a, w, groups=3)
        mu_b = F.conv2d(b, w, groups=3)
        saa = F.conv2d(a * a, w, groups=3) - mu_a**2
        sbb = F.conv2d(b * b, w, groups=3) - mu_b**2
        sab = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
        c1, c2 = 0.01**2, 0.03**2
        m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (saa + sbb + c2))
        return m.mean()

    return ssim


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))
