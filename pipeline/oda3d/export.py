"""Web output: room.spz (+ room.ply), collider.glb, scene.json, previews -> a single zip."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from .plyio import write_ply
from .geometry import Alignment, opencv_to_three_quat, room_c2w
from .scene import Scene


def crop_mask(s: dict, al: Alignment, margin: float, min_opacity: float) -> np.ndarray:
    p = al.apply(s["means"])
    lo = al.bounds_min - margin
    hi = al.bounds_max + margin
    lo[1] = -margin
    inside = np.all((p >= lo) & (p <= hi), axis=1)
    opac = 1 / (1 + np.exp(-s["opacities"].reshape(-1)))
    sane = np.isfinite(s["means"]).all(1) & np.isfinite(s["scales"]).all(1)
    return inside & (opac >= min_opacity) & sane


def to_spz(ply: Path, spz: Path) -> bool:
    """Compress with PlayCanvas splat-transform (Node >= 22)."""
    cmd = ["npx", "-y", "@playcanvas/splat-transform@3.13.1", "-w", str(ply), str(spz)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)
        return spz.exists()
    except Exception as exc:
        print(f"[export] SPZ conversion failed, using PLY instead: {exc}")
        return False


def camera_path(scene: Scene, al: Alignment, every: int = 4) -> list[dict]:
    path = []
    for f in scene.frames[::every]:
        m = room_c2w(al, f.c2w)
        path.append({"p": [round(float(v), 4) for v in m[:3, 3]],
                     "q": [round(float(v), 5) for v in opencv_to_three_quat(m[:3, :3])]})
    return path


def export_room(splats, scene: Scene, al: Alignment, out_dir: Path, *, room_name: str,
                margin: float, min_opacity: float, make_spz: bool, keep_ply: bool,
                collider_info: dict, metrics: dict, sfm: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(splats, dict) and isinstance(next(iter(splats.values())), np.ndarray):
        s = splats
    else:
        from .gs import splats_to_numpy

        s = splats_to_numpy(splats)
    keep = crop_mask(s, al, margin, min_opacity)
    s = {k: v[keep] for k, v in s.items()}
    ply = out_dir / "room.ply"
    n = write_ply(ply, s)

    splat_file = "room.ply"
    if make_spz and to_spz(ply, out_dir / "room.spz"):
        splat_file = "room.spz"
        if not keep_ply:
            ply.unlink()

    size = (al.bounds_max - al.bounds_min).tolist()
    meta = {
        "format": "oda3d-room",
        "version": 1,
        "name": room_name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "splat": {
            "file": splat_file,
            "count": int(n),
            # splats are stored in COLMAP coordinates; this matrix moves them into room coordinates
            "matrix_rowmajor": al.A.tolist(),
        },
        "collider": {"file": "collider.glb", **collider_info},
        "units": "meter",
        "scale_source": "camera_height_estimate",  # changes to "user" after calibration in the web viewer
        "room": {
            "size_m": [round(v, 3) for v in size],
            "bounds_min": [round(float(v), 3) for v in al.bounds_min],
            "bounds_max": [round(float(v), 3) for v in al.bounds_max],
            "ceiling_height_m": al.ceiling_height,
            "floor_found": al.floor_found,
            "walls_found": al.walls_found,
        },
        "camera_path": camera_path(scene, al),
        "quality": {k: metrics.get(k) for k in ("psnr", "ssim", "gaussians", "train_minutes")},
        "sfm": {k: sfm.get(k) for k in ("registered", "total", "mean_reprojection_error_px", "mapper")},
    }
    (out_dir / "scene.json").write_text(json.dumps(meta, indent=2))
    return meta


def make_zip(room_dir: Path, previews: Path | None, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # spz is already compressed
        has_spz = (Path(room_dir) / "room.spz").exists()
        for p in sorted(Path(room_dir).iterdir()):
            if has_spz and p.name == "room.ply":
                continue  # the large PLY stays out of the zip (it is in the Drive folder)
            z.write(p, p.name)
        if previews and Path(previews).exists():
            for p in sorted(Path(previews).rglob("*")):
                if p.is_file():
                    z.write(p, "previews/" + str(p.relative_to(previews)))
    return zip_path


def copy_tree(src: Path, dst: Path) -> None:
    if Path(dst).exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
