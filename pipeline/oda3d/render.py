"""Render from the trained splats: TSDF depths, flythrough video, reference images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import gs
from .geometry import Alignment
from .scene import Scene


def _t(x, device):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


@torch.no_grad()
def render_np(splats, w2c: np.ndarray, K: np.ndarray, W: int, H: int, sh_degree: int = 3,
              mode: str = "RGB", camera_model: str = "pinhole", mask=None, bg=(0.08, 0.08, 0.09),
              device: str = "cuda"):
    bgs = _t([bg], device) if mode == "RGB" else None
    out, alpha, _ = gs.render(splats, _t(w2c, device)[None], _t(K, device)[None], W, H, sh_degree,
                              mode=mode, camera_model=camera_model, backgrounds=bgs, mask=mask)
    return out[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()


@torch.no_grad()
def depth_maps(splats, scene: Scene, div: int = 2, alpha_min: float = 0.7, device: str = "cuda"):
    """Yields (rgb uint8, depth float32, K, w2c) for every frame; for TSDF fusion."""
    for f in scene.frames:
        W, H = f.width // div, f.height // div
        K = f.K.copy()
        K[:2] /= div
        out, alpha = render_np(splats, f.w2c, K, W, H, mode="RGB+ED", device=device)
        rgb = (np.clip(out[..., :3], 0, 1) * 255).astype(np.uint8)
        depth = out[..., 3].astype(np.float32)
        depth[alpha < alpha_min] = 0.0
        yield rgb, depth, K, f.w2c


def look_at_w2c(eye: np.ndarray, target: np.ndarray, up=np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    """OpenCV-convention world->camera in room coordinates (z forward, y down)."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return np.linalg.inv(c2w)


def intrinsics(W: int, H: int, fov_deg: float) -> np.ndarray:
    f = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def room_mask(splats, al: Alignment, y_max: float | None) -> torch.Tensor | None:
    """Mask for the dollhouse view: drop splats above the ceiling cut."""
    if y_max is None:
        return None
    A = torch.as_tensor(al.A, dtype=torch.float32, device=splats["means"].device)
    y = splats["means"] @ A[1, :3] + A[1, 3]
    return y < y_max


@torch.no_grad()
def reference_images(splats, scene: Scene, al: Alignment, out_dir: Path, device: str = "cuda") -> dict:
    """Images showing what the result looks like before downloading it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi = al.bounds_min, al.bounds_max
    size = hi - lo
    ceil = al.ceiling_height or float(hi[1])
    cut = room_mask(splats, al, ceil - 0.25)  # ceiling removed
    center = np.array([0.0, 0.0, 0.0])
    files = {}

    # 1) dollhouse: from 4 upper corners, ceiling removed
    W, H = 1280, 800
    K = intrinsics(W, H, 60)
    tiles = []
    r = 0.75 * max(size[0], size[2])
    for k, (sx, sz) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        eye = np.array([sx * r, ceil + 0.9 * max(size[0], size[2]), sz * r])
        w2c_room = look_at_w2c(eye, center + np.array([0, 0.3, 0]))
        rgb, _ = render_np(splats, w2c_room @ al.A, K, W, H, mask=cut, device=device)
        tiles.append(_to_img(rgb))
    files["dollhouse"] = _save_grid(tiles, out_dir / "dollhouse.jpg", cols=2,
                                    labels=["corner 1", "corner 2", "corner 3", "corner 4"])

    # 2) top-down orthographic (plan view), ceiling removed
    long_px = 1400
    px = long_px / (max(size[0], size[2]) * 1.1)  # pixels per meter
    Wt = int(np.ceil(size[0] * 1.1 * px / 2) * 2)
    Ht = int(np.ceil(size[2] * 1.1 * px / 2) * 2)
    Kt = np.array([[px, 0, Wt / 2], [0, px, Ht / 2], [0, 0, 1.0]])
    eye = np.array([0.0, ceil + 5.0, 0.0])
    # looking down: z forward = -Y, image up = -Z (north)
    c2w = np.eye(4)
    c2w[:3, 0] = [1, 0, 0]
    c2w[:3, 1] = [0, 0, 1]
    c2w[:3, 2] = [0, -1, 0]
    c2w[:3, 3] = eye
    rgb, _ = render_np(splats, np.linalg.inv(c2w) @ al.A, Kt, Wt, Ht, camera_model="ortho",
                       mask=cut, device=device)
    img = _to_img(rgb)
    _scale_bar(img, px)
    img.save(out_dir / "top_view.jpg", quality=92)
    files["top_view"] = str(out_dir / "top_view.jpg")

    # 3) from the middle of the room at eye height, 4 directions
    K = intrinsics(960, 720, 80)
    tiles = []
    for yaw in (0, 90, 180, 270):
        d = np.array([np.sin(np.radians(yaw)), 0, -np.cos(np.radians(yaw))])
        eye = np.array([0.0, 1.5, 0.0])
        rgb, _ = render_np(splats, look_at_w2c(eye, eye + d) @ al.A, K, 960, 720, device=device)
        tiles.append(_to_img(rgb))
    files["inside"] = _save_grid(tiles, out_dir / "inside_4_directions.jpg", cols=4,
                                 labels=["north", "east", "south", "west"])
    return files


@torch.no_grad()
def flythrough_video(splats, scene: Scene, out_path: Path, seconds: float = 12, fps: int = 30,
                     width: int = 960, device: str = "cuda") -> Path:
    """Smoothed version of the filming path (shows how stable the result looks)."""
    import imageio.v2 as imageio
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation, Slerp

    c2ws = np.stack([f.c2w for f in scene.frames])
    n = len(c2ws)
    key_t = np.arange(n)
    pos = gaussian_filter1d(c2ws[:, :3, 3], sigma=2, axis=0)
    rots = Rotation.from_matrix(c2ws[:, :3, :3])
    slerp = Slerp(key_t, rots)
    T = int(seconds * fps)
    ts = np.linspace(0, n - 1, T)
    f0 = scene.frames[0]
    H = int(round(width * f0.height / f0.width / 2) * 2)
    K = f0.K.copy()
    K[:2] *= width / f0.width
    writer = imageio.get_writer(out_path, fps=fps, quality=8, macro_block_size=2)
    for t in ts:
        c2w = np.eye(4)
        c2w[:3, :3] = slerp([t]).as_matrix()[0]
        c2w[:3, 3] = [np.interp(t, key_t, pos[:, k]) for k in range(3)]
        rgb, _ = render_np(splats, np.linalg.inv(c2w), K, width, H, device=device)
        writer.append_data((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    writer.close()
    return Path(out_path)


def _to_img(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(rgb[..., :3], 0, 1) * 255).astype(np.uint8))


def _save_grid(tiles, path: Path, cols: int, labels=None) -> str:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h), (20, 20, 22))
    draw = ImageDraw.Draw(grid)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        grid.paste(t, (c * w, r * h))
        if labels:
            draw.rectangle([c * w + 10, r * h + 10, c * w + 150, r * h + 40], fill=(0, 0, 0))
            draw.text((c * w + 18, r * h + 18), labels[k], fill=(255, 255, 255))
    grid.save(path, quality=92)
    return str(path)


def _scale_bar(img: Image.Image, px_per_m: float) -> None:
    d = ImageDraw.Draw(img)
    x0, y0 = 30, img.size[1] - 40
    d.rectangle([x0 - 8, y0 - 26, x0 + px_per_m + 60, y0 + 14], fill=(0, 0, 0))
    d.line([x0, y0, x0 + px_per_m, y0], fill=(255, 255, 255), width=4)
    d.text((x0 + px_per_m + 8, y0 - 8), "1 m*", fill=(255, 255, 255))
    d.text((x0, y0 - 22), "*estimated scale", fill=(200, 200, 200))
