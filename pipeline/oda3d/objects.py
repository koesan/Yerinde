"""Closing the furniture: the unseen sides of objects, made from the photos (no free invention).

The reconstruction is a shell of what the photos saw: a fridge is its front, a cabinet its door, a table
a thin sheet; walk around it in 3D and you look into a hollow object. But the photos say more than
their surfaces. Every depth pixel also tells that the space in front of it is *empty* (space carving):

- free:    some photo looked *through* this point (it lies in front of what that photo saw)
- surface: a photo saw a surface here
- behind:  it lies behind a seen surface (up to BEHIND m), hidden from that photo

solid = (behind or surface) and no photo ever looked through it. A fridge becomes a box exactly as deep
as the photos allow: its sides are where other photos looked past it. A table stays a slab with legs,
because the photos saw the floor under it.

The surface of the solid space (marching cubes, 2.5 cm) minus everything the real mesh already covers
gives the missing faces: sides, backs, tops, holes. They are textured like the room: wherever a photo
sees them (holes the depth fusion lost), with that photo's pixels; faces no photo saw take the color of
the nearest real surface of the same object, i.e. from the photos too, and are marked as guessed.
The faces sit 1 cm inside the solid, so the real surfaces always win.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

VOXEL = 0.025
BEHIND = 0.6        # m: how deep the hidden space behind a seen surface may be solid
WALL_GAP = 0.05     # m: the walls/floor are the room shell (completion.py), not objects
COVERED = 0.08      # m: hull faces this close to the real mesh duplicate it (depth noise: a few cm)
INSET = 0.01        # m: hull pushed inside the solid
MAX_GAP = 0.3       # m: hull faces farther than this from the real mesh are not object sides
MAX_FACES = 80000


def _depth_views(room_dir: Path, meta: dict):
    out = []
    for p in meta["photos"]:
        dw, dh = p["depth_width"], p["depth_height"]
        d = np.fromfile(room_dir / p["depth"], dtype="<u2").reshape(dh, dw).astype(np.float32) * p["depth_unit"]
        d[d <= 0.05] = np.nan
        valid = np.isfinite(d)
        dz = np.where(valid, d, 0).astype(np.float32)  # no depth: nothing is known to be free
        # flying pixels on depth edges would carve object borders: "free" uses the nearest depth around,
        # "behind" the farthest one
        near = cv2.erode(dz, np.ones((5, 5), np.uint8))
        far = cv2.dilate(np.where(valid, d, 0).astype(np.float32), np.ones((5, 5), np.uint8))
        K = np.array(p["K"], float)
        K[0] *= dw / p["width"]
        K[1] *= dh / p["height"]
        c2w = np.array(p["c2w"], float)
        out.append({"d": np.where(valid, d, np.nan), "near": near, "far": far, "K": K,
                    "w2c": np.linalg.inv(c2w), "w": dw, "h": dh})
    return out


def carve(room_dir: Path, meta: dict, walls: dict):
    """Solid-space grid [nx, ny, nz] (bool) inside the room shell + its origin."""
    H = float(meta["room"].get("ceiling_height_m") or meta["room"]["bounds_max"][1])
    lo = np.array([walls["x-"] + WALL_GAP, 0.02, walls["z-"] + WALL_GAP])
    hi = np.array([walls["x+"] - WALL_GAP, H - WALL_GAP, walls["z+"] - WALL_GAP])
    dims = np.maximum(np.ceil((hi - lo) / VOXEL).astype(int), 1)
    xs, ys, zs = (lo[k] + (np.arange(dims[k]) + 0.5) * VOXEL for k in range(3))
    views = _depth_views(room_dir, meta)
    free = np.zeros(dims, np.uint8)
    surf = np.zeros(dims, np.uint8)
    behind = np.zeros(dims, np.uint8)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    for j, y in enumerate(ys):  # one horizontal slab at a time
        P = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
        fr = np.zeros(X.size, np.uint8)
        su = np.zeros(X.size, np.uint8)
        be = np.zeros(X.size, np.uint8)
        for vw in views:
            c = P @ vw["w2c"][:3, :3].T + vw["w2c"][:3, 3]
            z = c[:, 2]
            ok = z > 0.15
            zs_ = np.where(ok, z, 1.0)
            u = (vw["K"][0, 0] * c[:, 0] / zs_ + vw["K"][0, 2]).astype(np.int64)
            v = (vw["K"][1, 1] * c[:, 1] / zs_ + vw["K"][1, 2]).astype(np.int64)
            ok &= (u >= 0) & (v >= 0) & (u < vw["w"]) & (v < vw["h"])
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            uu, vv, zz = u[idx], v[idx], z[idx]
            d, near, far = vw["d"][vv, uu], vw["near"][vv, uu], vw["far"][vv, uu]
            tol = 0.03 + 0.015 * zz
            fr[idx] |= (zz < near - tol)
            su[idx] = np.minimum(su[idx] + (np.abs(zz - d) < tol), 250)
            be[idx] |= (zz > far + tol) & (zz < d + BEHIND) & (far > 0)
        free[:, j, :] = fr.reshape(X.shape)
        surf[:, j, :] = su.reshape(X.shape)
        behind[:, j, :] = be.reshape(X.shape)
    solid = (free == 0) & ((behind > 0) | (surf > 0))
    # tiny specks (noise) are no objects
    from scipy import ndimage

    solid = ndimage.binary_opening(solid, np.ones((2, 2, 2), bool))
    return solid, lo


def hull_mesh(solid: np.ndarray, lo: np.ndarray):
    """Closed, outward-facing surface of the solid space (smoothed marching cubes)."""
    import open3d as o3d
    from scipy import ndimage
    from skimage.measure import marching_cubes

    vol = ndimage.gaussian_filter(np.pad(solid.astype(np.float32), 2), 0.8)
    if vol.max() < 0.5:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    v, f, _n, _ = marching_cubes(vol, 0.5, spacing=(VOXEL,) * 3)
    v = v - 2 * VOXEL + lo + VOXEL / 2
    lm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f.astype(np.int32)))
    lm.remove_degenerate_triangles()
    lm.remove_unreferenced_vertices()
    if len(lm.triangles) > MAX_FACES * 2:
        lm = lm.simplify_quadric_decimation(MAX_FACES * 2)
    v = np.asarray(lm.vertices)
    f = np.asarray(lm.triangles).astype(np.int64)
    # marching cubes (skimage) winds faces so the normal points to lower values = out of the solid;
    # make sure: the point a bit along the normal must be outside
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    probe = ((t.mean(1) + n * VOXEL - lo) / VOXEL).astype(int) + 2
    probe = np.clip(probe, 0, np.array(vol.shape) - 1)
    inside = vol[probe[:, 0], probe[:, 1], probe[:, 2]] > 0.5
    if inside.mean() > 0.5:
        f = f[:, ::-1]
    return v, f


def build_objects(room_dir: Path, meta: dict, walls: dict, log=print):
    """Missing object faces as glb primitives (+ info)."""
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree

    from .texture import _drop_bad_faces, _photos, bake_mesh

    t0 = time.time()
    solid, lo = carve(room_dir, meta, walls)
    t_carve = time.time() - t0
    v, f = hull_mesh(solid, lo)
    if len(f) == 0:
        return [], {"faces": 0}
    # "real" = the surface the 3D view shows: the closed Poisson surface when there is one (its holes are
    # already closed - a hull sheet there would be a second layer), else the TSDF mesh
    src = room_dir / "room_surface.glb"
    real = trimesh.load(src if src.exists() else room_dir / "room.glb", force="mesh", process=False)
    rv, rf = np.asarray(real.vertices, np.float64), np.asarray(real.faces, np.int64)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(rv.astype(np.float32)), o3d.core.Tensor(rf.astype(np.uint32)))

    t = v[f]
    cen = t.mean(1)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    dist = scene.compute_distance(o3d.core.Tensor(cen.astype(np.float32))).numpy()
    # missing sides of an object start at its seen surfaces; a hull face far from every real surface is
    # the edge of space no photo looked into (few photos: the visual hull is too big) - a floating sheet
    keep = (dist > COVERED) & (dist < MAX_GAP)
    keep &= ~((cen[:, 1] < 0.08) & (n[:, 1] < -0.5))  # undersides on the floor: never visible
    for key, ax, sgn in (("x-", 0, -1), ("x+", 0, 1), ("z-", 2, -1), ("z+", 2, 1)):  # backs against a wall
        keep &= ~((np.abs(cen[:, ax] - walls[key]) < WALL_GAP + 0.06) & (n[:, ax] * sgn > 0.7))
    f = f[keep]
    if len(f) == 0:
        return [], {"faces": 0}
    # drop specks: connected pieces under 0.01 m²
    hm = trimesh.Trimesh(v, f, process=False)
    parts = hm.split(only_watertight=False)
    parts = [p for p in parts if p.area > 0.01]
    if not parts:
        return [], {"faces": 0}
    hm = trimesh.util.concatenate(parts)
    v, f = np.asarray(hm.vertices, np.float64), np.asarray(hm.faces, np.int64)
    # inset along the vertex normals (outward) -> real surfaces win the depth test
    vn = np.asarray(hm.vertex_normals)
    v = v - vn * INSET

    # colors for faces no photo sees: the nearest real surface (the same object, seen by a photo)
    rc = None
    if real.visual is not None and getattr(real.visual, "kind", None) == "vertex":
        rc = np.asarray(real.visual.vertex_colors)[:, :3].astype(np.float64) / 255
    if rc is not None:
        _d, near = cKDTree(rv).query(v, k=1)
        vcol = rc[near]
    else:
        vcol = np.full((len(v), 3), 0.6)
    v, f, vcol = _drop_bad_faces(v, f, vcol)
    views = _photos(room_dir, meta)
    g = (meta.get("texture") or {}).get("photo_gains")
    gains = np.log(np.maximum(np.array(g, float), 1e-3)) if g and len(g) == len(views) else None
    prims, st = bake_mesh(v, f, vcol, views, texels_per_m=500, page=2048, max_pages=2,
                          occluder=(rv, rf), gains=gains)
    tri = v[f]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    info = {"faces": int(len(f)), "area_m2": round(area, 2), "seen_fraction": st["seen_fraction"],
            "solid_m3": round(float(solid.sum()) * VOXEL ** 3, 3), "voxel": VOXEL,
            "seconds": round(time.time() - t0, 1), "carve_s": round(t_carve, 1)}
    log(f"[photoroom] objects closed: {len(f):,} faces, {area:.1f} m², {st['seen_fraction']:.0%} seen by a photo "
        f"({time.time() - t0:.1f}s)")
    return prims, info
