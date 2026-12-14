"""Bring any product model into the app's convention, at the real size.

    orient():   +Y up, front towards +Z, standing on y = 0, footprint centered on x = z = 0.
                Generated shapes face the camera of the photo (often a 3/4 view): the footprint's tightest
                rectangle gives the object's own axes; of its four 90° turns the one that matches the shop's
                width/depth ratio (if known) and needs the least rotation wins.
    complete_dims(): missing sizes from the model's proportions (one known size is enough), else typical sizes.
    scale_to(): exact W x H x D (per-axis scale), so fit checks in the room use the real size.

The oriented, unscaled model is kept (base.glb), so a corrected size is applied in a fraction of a second.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import trimesh


def _load(path: Path) -> trimesh.Scene:
    s = trimesh.load(path, force="scene")
    # e.g. a Draco-compressed retailer GLB without the decoder: placeholder zeros instead of a shape
    if not s.geometry or float(np.max(s.extents)) < 1e-6:
        raise ValueError(f"3D model has no readable geometry: {Path(path).name}")
    return s


def _verts(scene: trimesh.Scene) -> np.ndarray:
    g = scene.to_geometry()
    return np.asarray(g.vertices)


def validate_geometry(path: Path, *, seating: bool, generated: bool) -> None:
    """Reject unreadable assets and obvious slabs before publishing generated seating."""
    scene = _load(path)
    if not np.all(np.isfinite(scene.bounds)) or min(scene.extents) <= 1e-6:
        raise ValueError("The 3D model has invalid or flat geometry.")
    if not generated or not seating:
        return
    mesh = scene.to_geometry()
    vertices = np.asarray(mesh.vertices)
    lo, hi = mesh.bounds
    ext = hi - lo
    normalized = (vertices - lo) / ext
    end_planes = (normalized[:, [0, 2]] < .008) | (normalized[:, [0, 2]] > .992)
    if np.any(end_planes.mean(axis=0) > .98):
        raise ValueError("The generated seating looks like an extruded silhouette, not a 3D model.")
    # A rectilinear blob occupies almost the entire footprint even high above the seat.
    # Use two sections so an individual arm, rail or cushion cannot veto a model.
    for level in (.60, .78):
        lines = trimesh.intersections.mesh_plane(mesh, [0, 1, 0], [0, lo[1] + level * ext[1], 0])
        points = lines.reshape(-1, 3)[:, [0, 2]].astype(np.float32)
        if len(points) < 3 or cv2.contourArea(cv2.convexHull(points)) / (ext[0] * ext[2]) < .90:
            return
    raise ValueError("The generated seating looks solid above the seat and was not promoted.")


def _rot_y(deg: float) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(math.radians(deg), [0, 1, 0])


def choose_yaw(verts: np.ndarray, wd_ratio: float | None, free: bool = True) -> tuple[float, dict]:
    """Yaw (degrees about +Y) that lines the footprint up with x/z.
    free=False: only 0/90 (retailer models are already upright and facing +Z)."""
    pts = verts[:, [0, 2]].astype(np.float32)
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    cands = []
    if free:
        (cx, cz), (rw, rh), ang = cv2.minAreaRect(pts)
        hull = cv2.convexHull(pts)
        fill = cv2.contourArea(hull) / max(rw * rh, 1e-9)
        roundish = fill < 0.82 and abs(rw - rh) / max(rw, rh) < 0.12  # disc/round table: any yaw is fine
        if roundish:
            bases = [0.0]
        else:
            # the rect angle's sign vs. a rotation about +Y depends on the axis order: keep the tighter one
            def area(y):
                q = pts @ _rot_y(y)[:3, :3][[0, 2]][:, [0, 2]].T
                return float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
            bases = [min((ang, -ang), key=area)]
        for base in bases:
            for k in range(4):
                cands.append(((base + 90 * k + 180) % 360) - 180)
    else:
        fill, roundish = 1.0, False
        cands = [0.0, 90.0]
    best, best_cost, info = 0.0, 1e9, {}
    for yaw in cands:
        r = _rot_y(yaw)[:3, :3]
        q = verts @ r.T
        ex, ez = np.ptp(q[:, 0]), np.ptp(q[:, 2])
        cost = abs(yaw) / 90.0
        if wd_ratio and abs(math.log(max(wd_ratio, 1e-6))) > 0.12 and ez > 0 and ex > 0:
            want, have = math.log(wd_ratio), math.log(ex / ez)
            if want * have < 0:  # long side on the wrong axis
                cost += 3.0
        if cost < best_cost:
            best, best_cost, info = yaw, cost, {"extents_xz": [float(ex), float(ez)]}
    info.update({"fill": round(float(fill), 3), "round": bool(roundish)})
    return float(best), info


def orient(src: Path, dst: Path, wd_ratio: float | None = None, free_yaw: bool = True) -> dict:
    scene = _load(src)
    v = _verts(scene)
    yaw, info = choose_yaw(v, wd_ratio, free=free_yaw)
    if abs(yaw) > 0.5:
        scene.apply_transform(_rot_y(yaw))
    v = _verts(scene)
    lo, hi = v.min(0), v.max(0)
    scene.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    scene.export(dst)
    ext = (hi - lo).tolist()
    return {"yaw_deg": round(yaw, 1), "extents": [round(e, 5) for e in ext], **info}


def complete_dims(known: dict, extents: list[float] | None, default: tuple | None) -> tuple[list[float], dict]:
    """known: {'width': m, 'height': m, 'depth': m} (any subset). extents: model [x, y, z] (any unit).
    Returns [w, h, d] and which values were estimated."""
    axes = ("width", "height", "depth")
    est = {}
    out = [known.get(a) for a in axes]
    if extents and all(e > 1e-6 for e in extents):
        ratios = [out[i] / extents[i] for i in range(3) if out[i]]
        if ratios:
            s = float(np.median(ratios))
            for i in range(3):
                if out[i] is None:
                    out[i] = round(extents[i] * s, 4)
                    est[axes[i]] = "oran"
                    # a photo from above / a stretched shape: far from typical -> the typical size
                    if default and not (0.5 * default[i] <= out[i] <= 2.0 * default[i]):
                        out[i] = float(default[i])
                        est[axes[i]] = "tipik"
            return out, est
        if default:  # nothing known: typical height for this kind of product, proportions from the model
            s = default[1] / extents[1]
            out = [round(e * s, 4) for e in extents]
            return out, {a: "tipik" for a in axes}
        s = 1.0 / max(extents)
        return [round(e * s, 4) for e in extents], {a: "tahmin" for a in axes}
    for i in range(3):
        if out[i] is None:
            out[i] = default[i] if default else 0.6
            est[axes[i]] = "tipik" if default else "tahmin"
    return out, est


def scale_to(base: Path, dst: Path, size_m: list[float]) -> dict:
    """Exact real size: per-axis scale of the oriented model (anisotropy is reported)."""
    scene = _load(base)
    v = _verts(scene)
    ext = np.ptp(v, axis=0)
    s = np.array(size_m, float) / np.maximum(ext, 1e-9)
    M = np.diag([s[0], s[1], s[2], 1.0])
    scene.apply_transform(M)
    dst.parent.mkdir(parents=True, exist_ok=True)
    scene.export(dst)
    aniso = float(s.max() / s.min())
    return {"scale": s.round(5).tolist(), "anisotropy": round(aniso, 3)}
