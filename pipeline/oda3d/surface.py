"""The view surface: one closed, single-layer surface of the room for the 3D view (room_surface.glb).

The TSDF mesh (room.glb) is a shell of what the depth maps agreed on: wherever the photos only grazed a
surface (sofa sides, cabinet edges, the floor under a table, a wall behind a plant) it has holes, and where
two photos put the same surface a few cm apart it has two interleaved layers (shards). Both show in the
3D view as broken, fragmented surfaces - on every object, not only floor and walls.

Here every photo's depth (cleaned like the fusion: no depth-edge 'flying pixels', no depth that other photos
look through) becomes an oriented point cloud - the normals point to the camera that saw the point - and a
screened Poisson reconstruction (Kazhdan & Hoppe 2013) fits ONE smooth surface through all of it: holes
are closed the way the surrounding surface continues (a table top continues as a table top, a sofa back
as a sofa back), double layers become one. Poisson also invents surface far from any data; that is cut:
- low Poisson density (no points nearby),
- free space: a vertex that photos looked *through* (it lies in front of what they saw) is not a surface.

Measured on held-out photos (24-photo room, whole image incl. holes): coverage 0.908 -> 0.988, baked
texture 18.41 -> 20.63 dB (SSIM .554 -> .598), photo layers 21.51 -> 21.77 dB (.635 -> .642). TSDF +
Poisson only in the holes was in between (21.70 dB): the single Poisson surface wins.

room.glb stays the TSDF mesh: measuring, collisions and the solid-space map only use observed surfaces.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

DEPTH = 10            # Poisson octree depth (~6 mm cells for a 5 m room)
TRIM_QUANTILE = 0.04  # lowest-density vertices dropped (surface invented far from the points)
# low Poisson density alone also cut thin, directly observed parts (chair seats, shelf boards): a low-density
# vertex is only trimmed this far from the observed points. Measured on held-out photos (24-photo room):
# 0 -> 0.05 m: baked 20.49 -> 20.72 dB, photo layers 21.66 -> 21.87 dB, coverage 0.987 -> 0.991
LOWDENS_MIN_DRIFT_M = 0.05
MAX_DRIFT_M = 0.30    # m: trim only extreme Poisson ballooning spikes while keeping valid wall/furniture bridges
POINT_VOXEL = 0.008   # m, point cloud thinning
MAX_TRIANGLES = 400_000
FREE_VOTES = 2        # photos that must look through a vertex before it is cut as free space
VERSION = 3


def _views(room_dir: Path, meta: dict, half: bool = True):
    deps, Ks, w2cs, imgs = [], [], [], []
    for p in meta["photos"]:
        dw, dh = p["depth_width"], p["depth_height"]
        d = np.fromfile(room_dir / p["depth"], dtype="<u2").reshape(dh, dw).astype(np.float32) * p["depth_unit"]
        tw, th = (dw // 2, dh // 2) if half else (dw, dh)
        d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(cv2.imread(str(room_dir / p["file"])), cv2.COLOR_BGR2RGB)
        imgs.append(cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))
        K = np.array(p["K"], np.float64)
        K[0] *= tw / p["width"]
        K[1] *= th / p["height"]
        deps.append(d)
        Ks.append(K)
        w2cs.append(np.linalg.inv(np.array(p["c2w"], np.float64)))
    return np.stack(deps), np.stack(Ks), np.stack(w2cs), imgs


def poisson_surface(room_dir: Path, meta: dict, log=print):
    """-> legacy o3d TriangleMesh (room coordinates, vertex colors) or None."""
    import open3d as o3d

    from .photoroom import consistent_masks, depth_edges

    deps, Ks, w2cs, imgs = _views(room_dir, meta)
    masks = (deps > 0.1) & (deps < 15) & ~np.stack([depth_edges(d, 0.04) for d in deps])
    if len(deps) > 1:
        masks, _ = consistent_masks(deps, Ks, w2cs, masks)
    P, N, C = [], [], []
    for d, K, w2c, m, img in zip(deps, Ks, w2cs, masks, imgs):
        v, u = np.nonzero(m)
        if len(v) < 100:
            continue
        z = d[v, u]
        pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        c2w = np.linalg.inv(w2c)
        X = pc @ c2w[:3, :3].T + c2w[:3, 3]
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))
        pcd.orient_normals_towards_camera_location(c2w[:3, 3])  # exact: we know who saw the point
        P.append(X)
        N.append(np.asarray(pcd.normals))
        C.append(img[v, u] / 255.0)
    if not P:
        return None
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(P)))
    pcd.normals = o3d.utility.Vector3dVector(np.concatenate(N))
    pcd.colors = o3d.utility.Vector3dVector(np.concatenate(C))
    pcd = pcd.voxel_down_sample(POINT_VOXEL)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=DEPTH, linear_fit=True)
    dens = np.asarray(dens)
    V = np.asarray(mesh.vertices)
    # trim low-density vertices + extreme Poisson ballooning spikes outside observed points or room envelope
    from scipy.spatial import cKDTree

    obs_pts = np.asarray(pcd.points)
    drift, _ = cKDTree(obs_pts).query(V, k=1)
    lo = np.array(meta["room"]["bounds_min"], np.float64) - 0.15
    hi = np.array(meta["room"]["bounds_max"], np.float64) + 0.15
    lo[1] = -0.08
    outside = np.any((V < lo) | (V > hi), axis=1)
    mesh.remove_vertices_by_mask(((dens < np.quantile(dens, TRIM_QUANTILE)) & (drift > LOWDENS_MIN_DRIFT_M)) | (drift > MAX_DRIFT_M) | outside)
    # free space: photos looked through it -> no surface there (Poisson balloons into the empty room)
    V = np.asarray(mesh.vertices)
    free = np.zeros(len(V), np.int32)
    k5 = np.ones((5, 5), np.uint8)
    for d, K, w2c in zip(deps, Ks, w2cs):
        c = V @ w2c[:3, :3].T + w2c[:3, 3]
        z = c[:, 2]
        ok = z > 0.1
        zs = np.where(ok, z, 1.0)
        u = (K[0, 0] * c[:, 0] / zs + K[0, 2]).astype(np.int64)
        v = (K[1, 1] * c[:, 1] / zs + K[1, 2]).astype(np.int64)
        h, w = d.shape
        ok &= (u >= 0) & (v >= 0) & (u < w) & (v < h)
        k = np.nonzero(ok)[0]
        near = cv2.erode(np.where(d > 0, d, 1e4).astype(np.float32), k5)[v[k], u[k]]
        free[k] += (z[k] < near - 0.05 - 0.03 * z[k]) & (near < 1e3)
    mesh.remove_vertices_by_mask(free >= FREE_VOTES)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        return None
    lab, cnt, _ = mesh.cluster_connected_triangles()
    lab, cnt = np.asarray(lab), np.asarray(cnt)
    mesh.remove_triangles_by_mask(cnt[lab] < cnt.max() * 0.01)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > MAX_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(MAX_TRIANGLES)
    return mesh


def build_surface(room_dir: str | Path, log=print) -> dict:
    """room_surface.glb + meta["surface"]; the texture bake uses it instead of room.glb when present."""
    import trimesh

    t0 = time.time()
    room_dir = Path(room_dir)
    meta = json.loads((room_dir / "room.json").read_text())
    mesh = poisson_surface(room_dir, meta, log=log)
    if mesh is None:
        return meta
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    c = (np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8)
    trimesh.Trimesh(v, f, vertex_colors=c, process=False).export(room_dir / "room_surface.glb")
    meta["surface"] = {"file": "room_surface.glb", "triangles": int(len(f)), "method": "screened Poisson",
                       "seconds": round(time.time() - t0, 1), "version": VERSION}
    (room_dir / "room.json").write_text(json.dumps(meta, indent=2))
    log(f"[photoroom] view surface (Poisson, holes closed): {len(f):,} triangles ({time.time() - t0:.1f}s)")
    return meta
