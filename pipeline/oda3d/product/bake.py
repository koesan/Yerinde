"""Texture for a generated (untextured) shape from the product photo it was made from.

The image-to-3D model sees the photo from +Z, so the photo is projected along -Z onto the shape:
    1. clean + simplify the shape (largest pieces, ~60k triangles), UV atlas (xatlas)
    2. register the photo to the shape: the silhouette of the shape seen from +Z is fitted to the cut-out mask
       (scale/offset search maximizing overlap)
    3. every texel: 3D point + normal; visible from the front (ray cast) -> photo color, weighted by how much
       it faces the camera; hidden / side / back -> the photo "through" the object (blurred) blended with the
       product's main color (fabric, wood, ...), so the back reads as the same material
    4. islands are bled outward (no dark seams with mip-mapping)
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

from .images import bleed_rgb, median_color


def load_mesh(path: Path) -> trimesh.Trimesh:
    s = trimesh.load(path, force="scene")
    m = s.to_geometry() if isinstance(s, trimesh.Scene) else s
    return trimesh.Trimesh(m.vertices, m.faces, process=True)


def clean_simplify(m: trimesh.Trimesh, target_faces: int = 60000) -> trimesh.Trimesh:
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    o.remove_duplicated_vertices()
    o.remove_degenerate_triangles()
    if len(o.triangles) > target_faces:
        o = o.simplify_quadric_decimation(target_number_of_triangles=target_faces)
    # drop floaters: clusters much smaller than the main piece
    cl, n, _ = o.cluster_connected_triangles()
    cl, n = np.asarray(cl), np.asarray(n)
    if len(n) > 1:
        keep = n >= max(200, 0.03 * n.max())
        o.remove_triangles_by_mask(~keep[cl])
    o.remove_unreferenced_vertices()
    return trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles), process=True)


def _scene(m: trimesh.Trimesh):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(m.vertices.astype(np.float32)), o3d.core.Tensor(m.faces.astype(np.uint32)))
    return sc


def front_silhouette(m: trimesh.Trimesh, sc, res: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, y) of the shape's silhouette seen from +Z (orthographic)."""
    lo, hi = m.bounds[0], m.bounds[1]
    xs = np.linspace(lo[0], hi[0], res)
    ys = np.linspace(lo[1], hi[1], res)
    X, Y = np.meshgrid(xs, ys)
    o = np.stack([X, Y, np.full_like(X, hi[2] + 1.0)], -1).reshape(-1, 3)
    rays = np.concatenate([o, np.tile([0, 0, -1.0], (len(o), 1))], 1).astype(np.float32)
    hit = np.isfinite(sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    return o[hit, :2], np.array([xs[1] - xs[0], ys[1] - ys[0]])


def fit_projection(pts: np.ndarray, cell: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float]:
    """x_px = a0*x + b0, y_px = -a1*y + b1 so that the shape's silhouette covers the photo mask best."""
    H, W = alpha.shape
    mask = (alpha > 127).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    mx0, mx1, my0, my1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px0, px1 = pts[:, 0].min(), pts[:, 0].max()
    py0, py1 = pts[:, 1].min(), pts[:, 1].max()
    a0 = (mx1 - mx0) / max(px1 - px0, 1e-6)
    a1 = (my1 - my0) / max(py1 - py0, 1e-6)
    b0 = mx0 - a0 * px0
    b1 = my0 + a1 * py1
    g = 128
    small = cv2.resize(mask, (g, g), interpolation=cv2.INTER_AREA) > 0
    rad = max(1, int(np.ceil(max(cell[0] * a0, cell[1] * a1) * g / W)))

    def iou(p):
        a0_, b0_, a1_, b1_ = p
        u = ((a0_ * pts[:, 0] + b0_) * g / W).astype(int)
        v = ((-a1_ * pts[:, 1] + b1_) * g / H).astype(int)
        ok = (u >= 0) & (u < g) & (v >= 0) & (v < g)
        sil = np.zeros((g, g), np.uint8)
        sil[v[ok], u[ok]] = 1
        sil = cv2.dilate(sil, np.ones((2 * rad + 1, 2 * rad + 1), np.uint8)) > 0
        inter = (sil & small).sum()
        return inter / max((sil | small).sum(), 1)

    best = np.array([a0, b0, a1, b1])
    best_iou = iou(best)
    cx, cy = (mx0 + mx1) / 2, (my0 + my1) / 2
    for step in (0.06, 0.03, 0.015):  # coarse-to-fine over scale (about the mask center) and shift
        improved = True
        while improved:
            improved = False
            for ds0, ds1, dx, dy in [(1 + step, 1, 0, 0), (1 - step, 1, 0, 0), (1, 1 + step, 0, 0), (1, 1 - step, 0, 0),
                                     (1, 1, step * 0.5, 0), (1, 1, -step * 0.5, 0), (1, 1, 0, step * 0.5), (1, 1, 0, -step * 0.5)]:
                a0_, b0_, a1_, b1_ = best
                na0, na1 = a0_ * ds0, a1_ * ds1
                nb0 = cx - (cx - b0_) * ds0 + dx * W
                nb1 = cy - (cy - b1_) * ds1 + dy * H
                cand = np.array([na0, nb0, na1, nb1])
                s = iou(cand)
                if s > best_iou + 1e-4:
                    best, best_iou, improved = cand, s, True
    return best, best_iou


def _view(yaw: float, pitch: float) -> np.ndarray:
    """Rotation that brings a camera at (yaw about +Y, pitch above the horizon) onto the +Z axis."""
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def find_view(m: trimesh.Trimesh, alpha: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray, float, tuple]:
    """Generators return the object facing +Z; shop photos are often 3/4 views from a little above.
    Search the camera direction whose silhouette covers the photo mask best (a small bias keeps frontal)."""
    def score(yaw, pitch):
        R = _view(yaw, pitch)
        mr = m.copy()
        mr.vertices = m.vertices @ R.T
        pts, cell = front_silhouette(mr, _scene(mr), res=160)
        if len(pts) < 50:
            return None
        proj, iou = fit_projection(pts, cell, alpha)
        return iou, R, proj

    best = None
    for yaw in range(-60, 61, 15):
        for pitch in (0, 15, 30):
            r = score(yaw, pitch)
            if r and (best is None or r[0] - 0.004 * (abs(yaw) / 15 + pitch / 15) > best[0][0] - 0.004 * (abs(best[1][0]) / 15 + best[1][1] / 15)):
                best = (r, (yaw, pitch))
    (iou, R, proj), (yaw, pitch) = best
    for dy, dp in [(d, e) for d in (-7.5, 0, 7.5) for e in (-7.5, 0, 7.5) if d or e]:  # refine
        y2, p2 = yaw + dy, min(max(pitch + dp, 0), 40)
        r = score(y2, p2)
        if r and r[0] > iou + 0.003:
            (iou, R, proj), (yaw, pitch) = r, (y2, p2)
    log(f"  fotoğraf açısı: yatay {yaw:+.0f}°, yukarıdan {pitch:.0f}°")
    return R, proj, iou, (yaw, pitch)


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear lookups at many points (cv2.remap wants maps < 32767 rows: use a 1024-wide block)."""
    n = len(x)
    rows = (n + 1023) // 1024
    pad = rows * 1024 - n
    mx = np.pad(x, (0, pad)).reshape(rows, 1024)
    my = np.pad(y, (0, pad)).reshape(rows, 1024)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, img.shape[2])[:n]


def _rasterize_faces(uv_px: np.ndarray, faces: np.ndarray, T: int) -> np.ndarray:
    fid = np.zeros((T, T), np.int32)
    tri = np.round(uv_px[faces] * 16).astype(np.int32)  # sub-pixel precision (shift=4)
    for i, t in enumerate(tri):
        cv2.fillConvexPoly(fid, t, i + 1, lineType=cv2.LINE_8, shift=4)
    return fid


def bake_from_photo(raw_glb: Path, rgba: np.ndarray, out_glb: Path, faces: int = 60000, tex: int = 1024,
                    log=print) -> dict:
    import xatlas

    t0 = time.time()
    m = clean_simplify(load_mesh(raw_glb), faces)
    R, _, _, view = find_view(m, rgba[..., 3], log)
    mr = m.copy()
    mr.vertices = m.vertices @ R.T  # camera frame: the photo was taken from +Z
    sc = _scene(mr)
    pts, cell = front_silhouette(mr, sc)
    if len(pts) < 50:
        raise RuntimeError("şekil önden görünmüyor")
    proj, iou = fit_projection(pts, cell, rgba[..., 3])
    log(f"  fotoğraf şekle oturtuldu (örtüşme %{iou * 100:.0f})")
    vmap, idx, uvs = xatlas.parametrize(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
    V = m.vertices[vmap]
    VN = m.vertex_normals[vmap]
    F = idx.astype(np.int64)
    uv_px = np.stack([uvs[:, 0] * tex, (1 - uvs[:, 1]) * tex], 1)  # image rows go down
    fid = _rasterize_faces(uv_px, F, tex)
    ty, tx = np.nonzero(fid)
    f = fid[ty, tx] - 1
    # barycentric coordinates of the texel centers in their triangle
    a, b, c = uv_px[F[f, 0]], uv_px[F[f, 1]], uv_px[F[f, 2]]
    p = np.stack([tx + 0.5, ty + 0.5], 1)
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    w1 = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    w2 = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    s = w1 + w2
    over = s > 1
    w1[over] /= s[over]
    w2[over] /= s[over]
    w0 = 1 - w1 - w2
    P = w0[:, None] * V[F[f, 0]] + w1[:, None] * V[F[f, 1]] + w2[:, None] * V[F[f, 2]]
    N = w0[:, None] * VN[F[f, 0]] + w1[:, None] * VN[F[f, 1]] + w2[:, None] * VN[F[f, 2]]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    P, N = P @ R.T, N @ R.T  # into the camera frame
    # visible from the camera (+Z)?
    eps = 2e-3 * float(np.linalg.norm(m.extents))
    rays = np.concatenate([P + N * eps, np.tile([0, 0, 1.0], (len(P), 1))], 1).astype(np.float32)
    vis = ~np.isfinite(sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
    # photo lookups
    img = bleed_rgb(rgba).astype(np.float32)
    blur = cv2.GaussianBlur(img, (0, 0), 14)  # hidden sides: the colors, not the details
    a0, b0, a1, b1 = proj
    mx = (a0 * P[:, 0] + b0).astype(np.float32)
    my = (-a1 * P[:, 1] + b1).astype(np.float32)
    col, colb = _sample(img, mx, my), _sample(blur, mx, my)
    base = median_color(rgba)
    facing = np.clip((N[:, 2] - 0.05) / 0.35, 0, 1)
    w = (vis * facing)[:, None]
    hidden = 0.55 * colb + 0.45 * base
    color = w * col + (1 - w) * hidden
    atlas = np.zeros((tex, tex, 4), np.uint8)
    atlas[ty, tx, :3] = np.clip(color, 0, 255).astype(np.uint8)
    atlas[ty, tx, 3] = 255
    atlas_rgb = bleed_rgb(atlas)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(atlas_rgb), metallicFactor=0.0,
                                              roughnessFactor=0.82, doubleSided=False)
    tm = trimesh.Trimesh(V, F, vertex_normals=VN, process=False)
    tm.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Scene(tm).export(out_glb)
    info = {"faces": int(len(F)), "texture": tex, "photo_fit_iou": round(float(iou), 3), "view_deg": list(view),
            "seen_fraction": round(float(w.mean()), 3), "seconds": round(time.time() - t0, 1)}
    log(f"  doku hazır: {len(F)} üçgen, {tex}px, {info['seconds']} sn")
    return info
