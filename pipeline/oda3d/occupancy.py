"""Solid-space map of a photo room (for "realistic placement": products can't enter walls/cabinets).

The reconstructed mesh is only a shell: a kitchen cabinet is its front + top surface, empty inside.
Here every photo's depth map votes per 5 cm voxel (room coordinates, meters, floor y = 0):

- free:     the camera saw *through* it (between the camera and the surface, minus a margin)
- surface:  a depth sample landed in it
- behind:   up to BEHIND_M behind a seen surface (inside a cabinet, a wall, a sofa)

solid = (surface seen consistently) or (behind a surface and never seen through).
Space no photo saw and that is not behind anything stays free (unknown, but not blocking).

Output: occupancy.u8 (uint8 0/1, C-order [nx, ny, nz]) + an "occupancy" entry in room.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

VOXEL = 0.05
BEHIND_M = 0.25     # realistic wall/cabinet thickness behind a seen surface (covers oblique wall bands without inflating interiors)
CARVE_MARGIN = 0.08  # free space stops this far in front of the surface (depth noise)
FLOOR_EPS = 0.05    # samples this close to the floor plane are the floor, not obstacles


def _rays(p: dict, room_dir: Path, step: int):
    from .photoroom import depth_edges

    w, h = p["depth_width"], p["depth_height"]
    d = np.fromfile(room_dir / p["depth"], dtype="<u2").reshape(h, w).astype(np.float32) * p["depth_unit"]
    edge = depth_edges(d, 0.04)
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = d[v, u].ravel()
    e = edge[v, u].ravel()
    sx, sy = w / p["width"], h / p["height"]
    K = np.array(p["K"])
    fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
    dirs = np.stack([(u.ravel() + 0.5 - cx) / fx, (v.ravel() + 0.5 - cy) / fy, np.ones(z.size)], 1)  # z = 1
    c2w = np.array(p["c2w"])
    ok = (z > 0.1) & ~e
    return c2w[:3, 3], dirs[ok] @ c2w[:3, :3].T, z[ok]


def build_occupancy(room_dir: str | Path, step: int = 4, log=print) -> dict:
    t0 = time.time()
    room_dir = Path(room_dir)
    meta = json.loads((room_dir / "room.json").read_text())
    lo = np.array(meta["room"]["bounds_min"], float) - 0.3
    hi = np.array(meta["room"]["bounds_max"], float) + 0.3
    lo[1], hi[1] = -0.1, max(hi[1], 2.0) + 0.1
    dims = np.ceil((hi - lo) / VOXEL).astype(int)
    n = int(np.prod(dims))
    surf = np.zeros(n, np.uint16)
    free = np.zeros(n, np.uint16)
    behind = np.zeros(n, np.uint8)
    floor_seen = np.zeros(dims[0] * dims[2], np.uint16)  # floor cells (x, z) a photo actually saw

    def vidx(pts: np.ndarray) -> np.ndarray:
        ijk = np.floor((pts - lo) / VOXEL).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < dims), axis=1)
        ijk = ijk[ok]
        return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]

    ts_free = np.arange(0.15, 12.0, VOXEL * 0.5, dtype=np.float32)  # z-depth samples along a ray
    ts_behind = np.arange(0.025, BEHIND_M + 1e-4, VOXEL * 0.5, dtype=np.float32)
    for p in meta["photos"]:
        o, dirs, z = _rays(p, room_dir, step)
        # accumulate per-photo boolean masks so each photo casts at most ONE vote per voxel across chunks
        p_surf = np.zeros(n, dtype=bool)
        p_free = np.zeros(n, dtype=bool)
        p_behind = np.zeros(n, dtype=bool)
        p_floor = np.zeros(dims[0] * dims[2], dtype=bool)
        for a in range(0, len(z), 3000):  # chunks keep memory small
            dd, zz = dirs[a:a + 3000], z[a:a + 3000]
            # surface samples (not the floor plane)
            pts = o + dd * zz[:, None]
            keep = pts[:, 1] > FLOOR_EPS
            p_surf[vidx(pts[keep])] = True
            fl = pts[np.abs(pts[:, 1]) <= 0.08]
            fij = np.floor((fl[:, [0, 2]] - lo[[0, 2]]) / VOXEL).astype(np.int64)
            fok = np.all((fij >= 0) & (fij < dims[[0, 2]]), axis=1)
            p_floor[fij[fok, 0] * dims[2] + fij[fok, 1]] = True
            # free space: camera -> surface - margin
            m = ts_free[None, :] < (zz[:, None] - CARVE_MARGIN)
            ri, ti = np.nonzero(m)
            fp = o + dd[ri] * ts_free[ti][:, None]
            p_free[vidx(fp)] = True
            # behind the surface (but never below the floor)
            bp = o + dd[:, None, :] * (zz[:, None] + ts_behind[None, :])[..., None]
            bp = bp.reshape(-1, 3)
            bp = bp[bp[:, 1] > FLOOR_EPS]
            p_behind[vidx(bp)] = True
        surf += p_surf
        free += p_free
        behind |= p_behind
        floor_seen += p_floor
    solid = ((surf >= 1) & (free == 0)) | ((surf >= 2) & (surf >= free)) | ((behind > 0) & (free == 0))
    solid = solid.reshape(dims)
    solid[:, : int(np.ceil((FLOOR_EPS - lo[1]) / VOXEL)), :] = False  # the floor itself is not an obstacle
    solid.astype(np.uint8).tofile(room_dir / "occupancy.u8")
    import cv2

    fs = (floor_seen.reshape(dims[0], dims[2]) > 0).astype(np.uint8)
    fs = cv2.morphologyEx(fs, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # sampling gaps are not blind spots
    # floor under furniture/cabinets is not a blind spot worth photographing: solid above it counts as seen
    fs |= solid[:, : int(np.ceil((0.5 - lo[1]) / VOXEL)), :].any(1)
    fs.tofile(room_dir / "floor_seen.u8")
    meta["occupancy"] = {"file": "occupancy.u8", "voxel": VOXEL, "origin": np.round(lo, 4).tolist(),
                         "dims": dims.tolist(), "order": "xyz", "solid_fraction": round(float(solid.mean()), 4),
                         "floor_seen": "floor_seen.u8"}
    (room_dir / "room.json").write_text(json.dumps(meta, indent=2))
    log(f"[photoroom] solid-space map: {dims.tolist()} voxels, {solid.mean():.1%} solid ({time.time() - t0:.1f}s)")
    return meta


if __name__ == "__main__":
    import sys

    for d in sys.argv[1:]:
        build_occupancy(d)
