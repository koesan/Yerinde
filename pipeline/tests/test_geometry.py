"""Fuse ground-truth depth of the synthetic room into a TSDF mesh, then check the alignment recovers the room.

The room is placed into a random rotation + scale (like a COLMAP world); after alignment
the dimensions must come back as 4.0 x 2.6 x 3.2 m (walls in either X/Z order).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import synthetic_room as s  # noqa: E402
from oda3d.geometry import clean_mesh, compute_alignment, export_collider_glb, tsdf_fuse  # noqa: E402


def test_tsdf_alignment(tmp_path):
    W, H = 320, 240
    K = s.intrinsics(W, H)
    poses = s.camera_path(60)
    R = Rotation.from_euler("xyz", [30, -50, 110], degrees=True).as_matrix()
    sc = 0.37
    T = np.eye(4)
    T[:3, :3] = sc * R
    T[:3, 3] = [1, 2, 3]
    rgbs, ds, Ks, w2cs, c2ws = [], [], [], [], []
    for c2w in poses:
        img, d = s.render(c2w, K, W, H)
        c = T @ c2w
        c[:3, :3] /= sc
        rgbs.append(img); ds.append(d * sc); Ks.append(K); w2cs.append(np.linalg.inv(c)); c2ws.append(c)
    voxel = 4.0 * sc / 256
    mesh = clean_mesh(tsdf_fuse(rgbs, ds, Ks, w2cs, voxel=voxel, depth_trunc=10), 200_000)
    assert len(mesh.triangles) > 10_000
    al, _ = compute_alignment(np.asarray(mesh.vertices), np.stack(c2ws), voxel * 2, eye_height_m=1.5)
    assert al.floor_found and al.walls_found >= 3
    size = al.bounds_max - al.bounds_min
    horiz = sorted([size[0], size[2]])
    assert abs(horiz[0] - 3.2) < 0.15 and abs(horiz[1] - 4.0) < 0.15, size
    # camera height is assumed 1.5 m: scale must be exact (the synthetic camera is at 1.5 m)
    assert abs(al.scale * sc - 1.0) < 0.03
    info = export_collider_glb(mesh, al, tmp_path / "c.glb")
    assert info["triangles"] > 0 and (tmp_path / "c.glb").stat().st_size > 1000
