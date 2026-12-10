"""Synthetic test room: a textured box (4.0 x 2.6 x 3.2 m) plus a table, rendered with numpy ray casting.

Ground truth is known: floor y=0, ceiling y=2.6, walls x=±2.0 and z=±1.6.
The camera walks a circle at 1.5 m height while looking around.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

ROOM = np.array([[-2.0, 0.0, -1.6], [2.0, 2.6, 1.6]])
TABLE = np.array([[0.3, 0.0, -0.5], [1.2, 0.75, 0.3]])


def _texture(seed: int, n: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.random((n // 16, n // 16, 3))
    tex = np.kron(base, np.ones((16, 16, 1)))
    noise = rng.random((n, n, 1)) * 0.35
    return np.clip(tex * 0.65 + noise, 0, 1)


TEX = [_texture(s) for s in range(8)]


def _box_hits(o, d, lo, hi, inside: bool):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    tmin = np.minimum(t1, t2).max(-1)
    tmax = np.maximum(t1, t2).min(-1)
    if inside:
        t = tmax
        valid = np.isfinite(t) & (t > 0)
    else:
        t = tmin
        valid = (tmax >= tmin) & (tmin > 1e-4)
    return np.where(valid, t, np.inf)


def render(c2w: np.ndarray, K: np.ndarray, W: int, H: int):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = dirs_c @ c2w[:3, :3].T
    o = np.broadcast_to(c2w[:3, 3], d.shape)
    t_room = _box_hits(o, d, ROOM[0], ROOM[1], inside=True)
    t_tab = _box_hits(o, d, TABLE[0], TABLE[1], inside=False)
    t = np.minimum(t_room, t_tab)
    p = o + d * t[..., None]
    img = np.zeros((H, W, 3))
    on_table = t_tab < t_room
    eps = 1e-3
    for axis in range(3):
        for side, bound in enumerate((0, 1)):
            for obj, box, mask_obj in ((0, ROOM, ~on_table), (1, TABLE, on_table)):
                m = mask_obj & (np.abs(p[..., axis] - box[bound, axis]) < eps * 10)
                if not m.any():
                    continue
                a, b = [k for k in range(3) if k != axis]
                tex = TEX[(axis * 2 + side + obj * 3) % len(TEX)]
                n = tex.shape[0]
                iu = (np.mod(p[m][:, a] * 100, n)).astype(int) % n
                iv = (np.mod(p[m][:, b] * 100, n)).astype(int) % n
                img[m] = tex[iu, iv]
    depth = (t[..., None] * dirs_c[..., 2:3])[..., 0]  # z-depth
    return (img * 255).astype(np.uint8), depth.astype(np.float32)


def camera_path(n: int) -> list[np.ndarray]:
    poses = []
    for i in range(n):
        s = i / n
        ang = 2 * np.pi * s
        pos = np.array([0.9 * np.cos(ang), 1.5 + 0.05 * np.sin(5 * ang), 0.7 * np.sin(ang)])
        yaw = -ang * 1.0 + np.pi / 2 + 0.6 * np.sin(3 * ang)
        fwd = np.array([np.sin(yaw), -0.12, -np.cos(yaw)])
        fwd /= np.linalg.norm(fwd)
        up = np.array([0, 1.0, 0])
        x = np.cross(fwd, up); x /= np.linalg.norm(x)
        y = np.cross(fwd, x)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, fwd, pos
        poses.append(c2w)
    return poses


def intrinsics(W: int, H: int, fov: float = 65) -> np.ndarray:
    f = 0.5 * W / np.tan(np.radians(fov) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def make_video(path: Path, n: int = 240, W: int = 640, H: int = 480, fps: int = 24) -> Path:
    path = Path(path)
    K = intrinsics(W, H)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
         "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE,
    )
    for c2w in camera_path(n):
        img, _ = render(c2w, K, W, H)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    return path
