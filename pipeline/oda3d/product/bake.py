"""Texture for a generated (untextured) shape from the product photos.

The image-to-3D model sees the main photo from +Z; the photos are projected onto the shape:
    1. clean + simplify the shape (largest pieces, ~60k triangles), UV atlas (xatlas)
    2. register each photo to the shape: the camera direction and the scale/offset whose silhouette covers the
       photo's cut-out mask best
    3. every texel (3D point + normal) takes its colour from, best first:
         a. the main photo, where it is visible and faces the camera
         b. other gallery photos of the same product (side / back shots), only when their silhouette fits the
            shape well and their colours agree with the main photo (no colour variants, no other furniture)
         c. its mirror image: furniture is left-right symmetric (generated shapes are, around x = 0 to ~0.3 %),
            so the side hidden in a 3/4 photo gets the real detail of the visible side
         d. still unseen (the back, mostly): the colour of the nearest seen surface (local material: fabric
            stays fabric, wooden legs stay wood) plus its fine grain - not a blurred "ghost" of the front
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


def find_view(m: trimesh.Trimesh, alpha: np.ndarray, log=print, yaws=range(-60, 61, 15), bias: float = 0.004,
              top: int = 1):
    """Generators return the object facing +Z; shop photos are often 3/4 views from a little above.
    Search the camera direction whose silhouette covers the photo mask best (a small bias keeps frontal).
    top > 1: the best few distinct directions as a list (other gallery photos may show the back)."""
    def score(yaw, pitch):
        R = _view(yaw, pitch)
        mr = m.copy()
        mr.vertices = m.vertices @ R.T
        pts, cell = front_silhouette(mr, _scene(mr), res=160)
        if len(pts) < 50:
            return None
        proj, iou = fit_projection(pts, cell, alpha)
        return iou, R, proj

    def key(r, yaw, pitch):
        return r[0] - bias * (abs(yaw) / 15 + pitch / 15)

    cands = []
    for yaw in yaws:
        for pitch in (0, 15, 30):
            r = score(yaw, pitch)
            if r:
                cands.append((key(r, yaw, pitch), r, (yaw, pitch)))
    if not cands:
        raise RuntimeError("şekil fotoğrafa oturtulamadı")
    cands.sort(key=lambda c: -c[0])
    if top > 1:
        out = []
        for _, r, (yaw, pitch) in cands:
            if all(abs(((yaw - o[3][0]) + 180) % 360 - 180) > 40 for o in out):
                out.append((r[1], r[2], r[0], (yaw, pitch)))
            if len(out) == top:
                break
        return out
    best = (cands[0][1], cands[0][2])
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


def _texels(m: trimesh.Trimesh, tex: int):
    """UV atlas + every texel's 3D point and normal (mesh frame)."""
    import xatlas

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
    bary = np.stack([w0, w1, w2], 1)
    return V, VN, F, uvs, ty, tx, P, N, vmap, f, bary


class _View:
    """One photo registered to the shape: colour and confidence for any surface point."""

    def __init__(self, m: trimesh.Trimesh, rgba: np.ndarray, R: np.ndarray, proj: np.ndarray, iou: float, deg):
        self.R, self.proj, self.iou, self.deg = R, proj, iou, deg
        mr = m.copy()
        mr.vertices = m.vertices @ R.T  # camera frame: the photo was taken from +Z
        self.sc = _scene(mr)
        self.eps = 2e-3 * float(np.linalg.norm(m.extents))
        self.img = bleed_rgb(rgba).astype(np.float32)
        self.alpha = cv2.erode(rgba[..., 3], np.ones((5, 5), np.uint8)).astype(np.float32)[..., None] / 255.0
        self.gain = np.ones(3, np.float32)

    def look(self, P: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pc, Nc = P @ self.R.T, N @ self.R.T
        rays = np.concatenate([Pc + Nc * self.eps, np.tile([0, 0, 1.0], (len(Pc), 1))], 1).astype(np.float32)
        vis = ~np.isfinite(self.sc.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
        a0, b0, a1, b1 = self.proj
        mx = (a0 * Pc[:, 0] + b0).astype(np.float32)
        my = (-a1 * Pc[:, 1] + b1).astype(np.float32)
        col = _sample(self.img, mx, my) * self.gain
        inside = _sample(self.alpha, mx, my)[:, 0]  # off the cut-out (background) -> no colour from here
        facing = np.clip((Nc[:, 2] - 0.05) / 0.35, 0, 1)
        return col, vis * facing * np.clip(inside * 1.5 - 0.5, 0, 1)


def mirror_plane(m: trimesh.Trimesh) -> float | None:
    """x of the left-right symmetry plane of the shape, or None if it is not symmetric (< 1 % of its size)."""
    from scipy.spatial import cKDTree

    v = m.vertices if len(m.vertices) <= 20000 else m.vertices[np.random.default_rng(0).choice(len(m.vertices), 20000, False)]
    tree, size = cKDTree(m.vertices), float(np.linalg.norm(m.extents))
    best = None
    c0 = float(m.bounds.mean(0)[0])
    for dx in np.linspace(-0.02, 0.02, 9) * size:
        r = v.copy()
        r[:, 0] = 2 * (c0 + dx) - r[:, 0]
        err = float(np.median(tree.query(r)[0])) / size
        if best is None or err < best[0]:
            best = (err, c0 + dx)
    return best[1] if best[0] < 0.01 else None


def _lab(c: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def _extra_view(m, rgba, P, N, color, conf, main: _View, log, k: int):
    """Another gallery photo as a view, or None when it does not show this product from a new side."""
    cands = find_view(m, rgba[..., 3], log=lambda *_: None, yaws=range(-180, 180, 15), bias=0.0, top=3)
    best = None
    seen = conf > 0.6
    for R, proj, iou, deg in cands:
        if iou < 0.70 or iou < main.iou - 0.15:
            continue
        v = _View(m, rgba, R, proj, iou, deg)
        col, w = v.look(P, N)
        both = seen & (w > 0.6)
        if both.sum() > 0.03 * len(P):
            # shared surface: the colours there confirm the camera direction, so a looser silhouette fit is fine
            # exposure: per-channel gain on the overlap, then the colour difference that is left
            g = np.clip(np.median(color[both], 0) / np.maximum(np.median(col[both], 0), 1), 0.7, 1.4)
            d = float(np.median(np.abs(_lab(col[both] * g) - _lab(color[both]))[:, 1:].sum(1)))
            ok = d < 14
        elif iou < 0.80 or iou < main.iou - 0.08:
            continue  # nothing shared to confirm the direction with: only a tight silhouette fit counts
        else:  # a side the main photo does not show: the product's overall colour must agree
            g = np.clip(np.median(color[seen], 0) / np.maximum(np.median(col[w > 0.6], 0), 1), 0.7, 1.4) \
                if (w > 0.6).sum() > 100 else np.ones(3)
            d = float(np.abs(_lab(np.median(col[w > 0.6], 0, keepdims=True) * g) - _lab(np.median(color[seen], 0, keepdims=True)))[0, 1:].sum()) \
                if (w > 0.6).sum() > 100 else 99.0
            ok = d < 10
        new = float((w > 0.6)[~seen].mean()) if (~seen).any() else 0.0
        if ok and new > 0.02 and (best is None or iou > best[0].iou):
            v.gain = g.astype(np.float32)
            best = (v, d, new)
    if best is None:
        log(f"  görsel {k}: başka bir açı olarak kullanılmadı (uymadı ya da yeni bir yüz göstermiyor)")
        return None
    v, d, new = best
    log(f"  görsel {k}: {v.deg[0]:+.0f}° açıdan ek görüntü (örtüşme %{v.iou * 100:.0f}, yüzeyin %{new * 100:.0f}'i yeni)")
    return v


def _harmonic(m: trimesh.Trimesh, col: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Smooth colours over the mesh: vertices seen well keep theirs, the rest are the harmonic interpolation
    (each vertex the mean of its neighbours), i.e. the smoothest blend of the colours around the unseen part."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    n = len(m.vertices)
    e = m.edges_unique
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    fixed = conf > 0.5
    if fixed.sum() < 10 or fixed.all():
        return col
    free = np.nonzero(~fixed)[0]
    L = (sp.diags(deg) - A).tocsr()
    Lff = L[free][:, free]
    Lfx = L[free][:, np.nonzero(fixed)[0]]
    Lff = Lff + sp.diags(np.where(deg[free] == 0, 1.0, 0.0))  # isolated vertices
    out = col.copy()
    rhs = -Lfx @ col[fixed]
    out[free] = np.column_stack([spsolve(Lff.tocsc(), rhs[:, k]) for k in range(3)])
    return out


def bake_from_photo(raw_glb: Path, rgba: np.ndarray, out_glb: Path, faces: int = 60000, tex: int = 1024,
                    log=print, extra: list[np.ndarray] | None = None, mirror: bool = True) -> dict:
    """extra: other gallery cut-outs (RGBA) of the same product, used when they show it from another side."""
    t0 = time.time()
    m = clean_simplify(load_mesh(raw_glb), faces)
    R, proj, iou, view = find_view(m, rgba[..., 3], log)
    main = _View(m, rgba, R, proj, iou, view)
    log(f"  fotoğraf şekle oturtuldu (örtüşme %{iou * 100:.0f})")
    V, VN, F, uvs, ty, tx, P, N, vmap, fidx, bary = _texels(m, tex)
    views, used = [(main, 1.0)], []
    col0, w0 = main.look(P, N)
    for k, e in enumerate(extra or [], 1):
        try:
            v = _extra_view(m, e, P, N, col0, w0, main, log, k)
        except Exception as exc:  # one bad gallery photo never spoils the texture
            log(f"  görsel {k}: atlandı ({exc})")
            continue
        if v is not None:
            views.append((v, 0.9))
            used.append(list(v.deg))
    cx = mirror_plane(m) if mirror else None

    def paint(P_, N_):
        """Colour + confidence (0..1) from the photos, then from the mirror image where the photos are weak."""
        acc = np.zeros((len(P_), 3), np.float64)
        ws = np.zeros(len(P_))
        conf = np.zeros(len(P_))
        for v, k in views:
            c, w = v.look(P_, N_)
            w = w * k
            acc += c * (w ** 2)[:, None]
            ws += w ** 2
            conf = np.maximum(conf, w)
        mir = np.zeros(len(P_))
        if cx is not None:
            Pm, Nm = P_.copy(), N_.copy()
            Pm[:, 0] = 2 * cx - Pm[:, 0]
            Nm[:, 0] = -Nm[:, 0]
            for v, k in views:
                c, w = v.look(Pm, Nm)
                w = w * k * 0.85 * (1 - np.clip(conf / 0.6, 0, 1))  # only where the real photos are weak
                acc += c * (w ** 2)[:, None]
                ws += w ** 2
                mir = np.maximum(mir, w)
        col = np.where(ws[:, None] > 1e-8, acc / np.maximum(ws[:, None], 1e-8), 0)
        return col, np.clip(np.maximum(conf, mir) / 0.6, 0, 1), mir

    color, conf, mir = paint(P, N)
    mirrored = float((mir > 0.3).mean())
    if cx is not None:
        log(f"  simetri: yüzeyin %{mirrored * 100:.0f}'i görünen yandan aynalandı")
    # unseen parts: the smooth blend of the colours around them (on the mesh), plus a little fine grain
    vcol, vconf, _ = paint(m.vertices, m.vertex_normals)
    vfill = _harmonic(m, vcol, vconf)
    tri = vmap[F[fidx]]  # texel -> original mesh vertices
    smooth = (vfill[tri] * bary[..., None]).sum(1)
    seen = conf > 0.5
    if seen.sum() > 100 and (~seen).any():
        from scipy.spatial import cKDTree

        grain = np.clip(color[seen] - smooth[seen], -10, 10)
        _, j = cKDTree(P[seen]).query(P[~seen])
        fill = smooth.copy()
        fill[~seen] += 0.5 * grain[j]
    else:
        fill = smooth
    color = conf[:, None] * color + (1 - conf[:, None]) * fill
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
            "extra_views": used, "mirrored": round(mirrored, 3),
            "seen_fraction": round(float((w0 > 0.3).mean()), 3), "covered_fraction": round(float((conf > 0.5).mean()), 3),
            "seconds": round(time.time() - t0, 1)}
    log(f"  doku hazır: {len(F)} üçgen, {tex}px, gerçek görüntüden %{info['covered_fraction'] * 100:.0f}, {info['seconds']} sn")
    return info
