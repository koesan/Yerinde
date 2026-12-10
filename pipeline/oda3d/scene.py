"""Load the undistorted COLMAP output as plain numpy data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap


@dataclass
class Frame:
    name: str
    path: Path
    K: np.ndarray          # 3x3 (pinhole, undistorted)
    w2c: np.ndarray        # 4x4 world -> camera (OpenCV: x right, y down, z forward)
    width: int
    height: int
    sparse_uv: np.ndarray  # [M,2] pixel coords of the sparse points seen in this frame
    sparse_z: np.ndarray   # [M] camera-space depth of those points

    @property
    def c2w(self) -> np.ndarray:
        return np.linalg.inv(self.w2c)

    @property
    def center(self) -> np.ndarray:
        return self.c2w[:3, 3]


@dataclass
class Scene:
    frames: list[Frame]
    points: np.ndarray      # [P,3]
    colors: np.ndarray      # [P,3] uint8
    point_err: np.ndarray   # [P]

    @property
    def centers(self) -> np.ndarray:
        return np.stack([f.center for f in self.frames])

    def scene_scale(self) -> float:
        c = self.centers
        return float(np.linalg.norm(c - c.mean(0), axis=1).max() * 1.1 + 1e-6)


def _rigid_to_mat(r) -> np.ndarray:
    r = r() if callable(r) else r
    m = np.eye(4)
    m[:3, :4] = np.asarray(r.matrix())
    return m


def load_scene(undistorted_dir: Path) -> Scene:
    undistorted_dir = Path(undistorted_dir)
    sparse = undistorted_dir / "sparse"
    if (sparse / "0").exists():
        sparse = sparse / "0"
    rec = pycolmap.Reconstruction(str(sparse))

    pid_list = sorted(rec.points3D.keys())
    pid_index = {pid: i for i, pid in enumerate(pid_list)}
    points = np.array([rec.points3D[p].xyz for p in pid_list], np.float64).reshape(-1, 3)
    colors = np.array([rec.points3D[p].color for p in pid_list], np.uint8).reshape(-1, 3)
    errors = np.array([rec.points3D[p].error for p in pid_list], np.float64)

    frames = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        has_pose = getattr(img, "has_pose", True)
        if not (has_pose() if callable(has_pose) else has_pose):
            continue
        cam = rec.cameras[img.camera_id]
        w2c = _rigid_to_mat(img.cam_from_world)
        uv, ids = [], []
        for p2d in img.points2D:
            if p2d.has_point3D():
                uv.append(p2d.xy)
                ids.append(pid_index[p2d.point3D_id])
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        ids = np.asarray(ids, np.int64)
        pc = points[ids] @ w2c[:3, :3].T + w2c[:3, 3]
        keep = pc[:, 2] > 1e-6
        frames.append(
            Frame(
                name=img.name,
                path=undistorted_dir / "images" / img.name,
                K=np.asarray(cam.calibration_matrix(), np.float64),
                w2c=w2c,
                width=int(cam.width),
                height=int(cam.height),
                sparse_uv=uv[keep],
                sparse_z=pc[keep, 2],
            )
        )
    return Scene(frames=frames, points=points, colors=colors, point_err=errors)
