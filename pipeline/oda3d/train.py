"""Gaussian splatting training (gsplat + MCMC densification).

Additions for indoor scenes:
- dense monocular depth prior (flat walls, fewer floaters)
- per-frame color correction (phone auto exposure / white balance)
- checkpoints every N steps; training resumes if Colab disconnects
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import gs
from .config import TrainConfig
from .scene import Scene


class Views:
    """Frames as tensors (images stay uint8 on the CPU and are moved to the GPU on demand)."""

    def __init__(self, scene: Scene, depth_dir: Path | None, device: str):
        self.device = device
        self.names = [f.name for f in scene.frames]
        self.images = []
        self.depths = []
        for f in scene.frames:
            img = np.array(Image.open(f.path).convert("RGB"))
            assert img.shape[:2] == (f.height, f.width), f"size mismatch: {f.name}"
            self.images.append(torch.from_numpy(img))
            d = None
            if depth_dir is not None:
                p = Path(depth_dir) / (Path(f.name).stem + ".npy")
                if p.exists():
                    d = torch.from_numpy(np.load(p).astype(np.float32))
            self.depths.append(d)
        self.Ks = torch.from_numpy(np.stack([f.K for f in scene.frames])).float()
        self.viewmats = torch.from_numpy(np.stack([f.w2c for f in scene.frames])).float()
        self.sizes = [(f.width, f.height) for f in scene.frames]

    def __len__(self):
        return len(self.names)

    def get(self, i: int):
        img = self.images[i].to(self.device, non_blocking=True).float() / 255.0
        d = self.depths[i]
        return (
            img[None],
            self.viewmats[i : i + 1].to(self.device),
            self.Ks[i : i + 1].to(self.device),
            None if d is None else d.to(self.device),
        )


def split_indices(n: int, holdout_every: int) -> tuple[list[int], list[int]]:
    if holdout_every <= 0:
        return list(range(n)), []
    test = list(range(holdout_every // 2, n, holdout_every))
    train = [i for i in range(n) if i not in set(test)]
    return train, test


def depth_lambda(step: int, cfg: TrainConfig) -> float:
    t = step / max(cfg.max_steps - 1, 1)
    return cfg.depth_lambda_start * (cfg.depth_lambda_end / cfg.depth_lambda_start) ** t


def apply_color_correction(colors: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """colors [1,H,W,3], M [3,4] (identity + shift)."""
    return colors @ M[:, :3].T + M[:, 3]


def train(scene: Scene, work: Path, cfg: TrainConfig, depth_dir: Path | None = None,
          device: str = "cuda", log_every: int = 200) -> dict:
    from gsplat.strategy import MCMCStrategy

    work = Path(work)
    ckpt_dir = work / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    views = Views(scene, depth_dir if depth_dir and Path(depth_dir).exists() else None, device)
    train_ids, test_ids = split_indices(len(views), cfg.holdout_every)
    scene_scale = scene.scene_scale()

    # initialize from sparse points; points with very high error are noise
    keep = scene.point_err <= np.quantile(scene.point_err, 0.97)
    splats = gs.init_params(scene.points[keep], scene.colors[keep], cfg.sh_degree,
                            cfg.init_opacity, cfg.init_scale, device)
    optimizers = gs.make_optimizers(splats, scene_scale)
    color_M = torch.nn.Parameter(
        torch.eye(3, 4, device=device)[None].repeat(len(views), 1, 1)
    )
    color_opt = torch.optim.Adam([color_M], lr=5e-4)

    start = 0
    latest = ckpt_dir / "latest.pt"
    if latest.exists():  # resume
        loaded, data = gs.load_splats(latest, device)
        splats = loaded
        optimizers = gs.make_optimizers(splats, scene_scale)
        for k, opt in optimizers.items():
            if "opt" in data and k in data["opt"]:
                opt.load_state_dict(data["opt"][k])
        if "color_M" in data:
            color_M.data.copy_(data["color_M"].to(device))
        start = int(data["step"]) + 1
        print(f"[train] resuming from step {start}")

    strategy = MCMCStrategy(cap_max=cfg.cap_max, verbose=False)
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state()
    # position learning rate decays exponentially to 1/100 (set by hand so it stays correct on resume)
    means_lr0 = 1.6e-4 * scene_scale
    gamma = 0.01 ** (1.0 / cfg.max_steps)

    ssim = gs.ssim_fn()
    order = []
    t0 = time.time()
    history = []
    for step in range(start, cfg.max_steps):
        if not order:
            order = list(np.random.permutation(train_ids))
        i = order.pop()
        means_lr = means_lr0 * gamma**step
        optimizers["means"].param_groups[0]["lr"] = means_lr
        pixels, viewmat, K, prior = views.get(i)
        W, H = views.sizes[i]
        sh_deg = min(step // cfg.sh_degree_interval, cfg.sh_degree)
        use_depth = prior is not None and cfg.depth_lambda_start > 0
        out, alphas, info = gs.render(
            splats, viewmat, K, W, H, sh_deg, mode="RGB+ED" if use_depth else "RGB"
        )
        colors = out[..., :3]
        if cfg.color_correction:
            colors = apply_color_correction(colors, color_M[i])

        l1 = F.l1_loss(colors, pixels)
        ss = 1.0 - ssim(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))
        loss = (1 - cfg.ssim_lambda) * l1 + cfg.ssim_lambda * ss

        if use_depth:
            d = out[..., 3:4].permute(0, 3, 1, 2)
            a = alphas.permute(0, 3, 1, 2)
            hp, wp = prior.shape
            d = F.interpolate(d, size=(hp, wp), mode="bilinear", align_corners=False)[0, 0]
            a = F.interpolate(a, size=(hp, wp), mode="bilinear", align_corners=False)[0, 0]
            valid = (prior > 0) & (a > 0.5) & (d > 1e-6)
            if valid.any():
                disp_r = 1.0 / d[valid]
                disp_p = 1.0 / prior[valid]
                loss = loss + depth_lambda(step, cfg) * F.l1_loss(disp_r, disp_p) * scene_scale

        loss = loss + cfg.opacity_reg * torch.sigmoid(splats["opacities"]).mean()
        loss = loss + cfg.scale_reg * torch.exp(splats["scales"]).mean()
        if cfg.color_correction:
            eye = torch.eye(3, 4, device=device)
            loss = loss + 1e-2 * (color_M[i] - eye).pow(2).mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        color_opt.step()
        color_opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(
            params=splats, optimizers=optimizers, state=state, step=step,
            info=info, lr=means_lr,
        )

        if step % log_every == 0 or step == cfg.max_steps - 1:
            el = time.time() - t0
            done = step - start + 1
            eta = el / done * (cfg.max_steps - step - 1)
            rec = {"step": step, "loss": round(loss.item(), 4), "psnr": round(gs.psnr(colors.clamp(0, 1), pixels), 2),
                   "gaussians": len(splats["means"]), "eta_min": round(eta / 60, 1)}
            history.append(rec)
            print(f"[train] {step:>6}/{cfg.max_steps}  loss {rec['loss']:.4f}  psnr {rec['psnr']:.2f}  "
                  f"GS {rec['gaussians']:,}  remaining ~{rec['eta_min']} min")

        if (step + 1) % cfg.checkpoint_every == 0 or step == cfg.max_steps - 1:
            gs.save_checkpoint(
                latest, splats, step,
                {"opt": {k: o.state_dict() for k, o in optimizers.items()},
                 "color_M": color_M.detach().cpu()},
            )

    gs.save_checkpoint(ckpt_dir / "final.pt", splats, cfg.max_steps - 1)
    metrics = evaluate(splats, views, test_ids, work / "previews" / "eval", cfg.sh_degree)
    metrics["train_minutes"] = round((time.time() - t0) / 60, 1)
    metrics["gaussians"] = len(splats["means"])
    metrics["history"] = history
    (work / "train.json").write_text(json.dumps(metrics, indent=2))
    return metrics


@torch.no_grad()
def evaluate(splats, views: Views, test_ids: list[int], out_dir: Path, sh_degree: int) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ssim = gs.ssim_fn()
    rows = []
    for i in test_ids:
        pixels, viewmat, K, _ = views.get(i)
        W, H = views.sizes[i]
        out, _, _ = gs.render(splats, viewmat, K, W, H, sh_degree)
        pred = out[..., :3].clamp(0, 1)
        p = gs.psnr(pred, pixels)
        s = float(ssim(pred.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)))
        rows.append({"frame": views.names[i], "psnr": round(p, 2), "ssim": round(s, 4)})
        pair = torch.cat([pixels[0], pred[0]], 1).cpu().numpy()
        Image.fromarray((pair * 255).astype(np.uint8)).save(out_dir / f"{Path(views.names[i]).stem}.jpg", quality=90)
    res = {"test_views": rows}
    if rows:
        res["psnr"] = round(float(np.mean([r["psnr"] for r in rows])), 2)
        res["ssim"] = round(float(np.mean([r["ssim"] for r in rows])), 4)
    return res


def quality_label(psnr: float | None) -> str:
    if psnr is None or math.isnan(psnr):
        return "unmeasured"
    if psnr >= 28:
        return "very good"
    if psnr >= 25:
        return "good"
    if psnr >= 22:
        return "fair; the video could be filmed again"
    return "weak; film again (slower, brighter, more overlap)"
