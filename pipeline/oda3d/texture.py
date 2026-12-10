"""Photo-quality texture for the room mesh (3D view), in the spirit of
"Let There Be Color!" (Waechter, Moehrle, Goesele, ECCV 2014, github.com/nmoehrle/mvs-texturing):

1. the TSDF room mesh is hole-filled and simplified, then UV-unwrapped with xatlas (several 4K pages)
2. view selection: every face gets ONE photo (no blending -> no ghosting/blur), chosen by the
   projected size in full-resolution pixels x viewing angle; visibility is exact (ray casting
   against the mesh), photo-inconsistent views (a person, a chair missing from the mesh) are
   dropped, and a Potts smoothness term (ICM) keeps neighbouring faces on the same photo
3. global color adjustment: one gain per photo (exposure / white balance differences)
4. local seam leveling: color offsets at seam vertices, interpolated harmonically over each
   photo's patch (the classic "global seam leveling", solved as a sparse Laplace problem)
5. texels are sampled from the full-resolution photos (photos_hd/ when present); texels a photo
   can't see fall back to the next best photo, unseen ones to the fused vertex colors

Output: room_tex.glb (one mesh per texture page, JPEG textures, a `_COVERAGE` vertex attribute =
how many photos saw that spot; 0 = filled/guessed) and a "texture" entry in room.json.
"""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np

PAGE = 4096
TEXELS_PER_M = 800       # ~1.25 mm per texel (a 12 MP phone photo at 2.5 m is ~1 mm per pixel)
MAX_PAGES = 4
FACES = 200_000  # measured on held-out photos: 90k -> 200k = sharper objects
RAY_LONG_SIDE = 1024     # visibility / view-selection raster
SMOOTH = 0.6             # Potts weight per differing neighbour (data cost is in [0, 1])
BLEND_K = 3              # texels blend the face's K best photos (smooth vertex weights); 0 = one photo per face
MIN_COS = 0.08           # a photo seeing a face more grazing than this does not count (stretched streaks)
OUTLIER = 0.16           # photo-consistency: max color distance (0..1) from the median view
GAIN_REG = 0.05
# 2: occlusion-aware AI-fill cameras, seam-free fill context
# 3: true-hole-only LaMa mask + per-face UV push-pull fallback
VERSION = 3


# ------------------------------------------------------------------ inputs

def _load_mesh(room_dir: Path):
    """The view surface (Poisson, holes closed: surface.py) when there is one, else the TSDF mesh."""
    import trimesh

    src = room_dir / "room_surface.glb"
    m = trimesh.load(src if src.exists() else room_dir / "room.glb", force="mesh", process=False)
    v = np.asarray(m.vertices, np.float64)
    f = np.asarray(m.faces, np.int64)
    c = None
    if m.visual is not None and getattr(m.visual, "kind", None) == "vertex":
        c = np.asarray(m.visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
    return v, f, c


def _prepare_mesh(v, f, c, faces: int):
    """Fill small holes, simplify; returns vertices, faces, vertex colors (nan = unknown)."""
    import open3d as o3d

    n0 = len(v)
    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(v.astype(np.float32))
    tm.triangle.indices = o3d.core.Tensor(f.astype(np.int64))
    try:
        tm = tm.fill_holes(hole_size=0.3)
    except Exception:  # older Open3D / degenerate input: keep holes
        pass
    v2 = tm.vertex.positions.numpy().astype(np.float64)
    f2 = tm.triangle.indices.numpy().astype(np.int64)
    col = np.full((len(v2), 3), np.nan, np.float64)
    if c is not None:
        col[:n0] = c[: min(n0, len(v2))]
    lm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v2), o3d.utility.Vector3iVector(f2.astype(np.int32)))
    lm.vertex_colors = o3d.utility.Vector3dVector(np.nan_to_num(col, nan=-1.0))
    if len(f2) > faces:
        lm = lm.simplify_quadric_decimation(faces)
    lm.remove_degenerate_triangles()
    lm.remove_unreferenced_vertices()
    vv = np.asarray(lm.vertices)
    ff = np.asarray(lm.triangles).astype(np.int64)
    cc = np.asarray(lm.vertex_colors).copy()
    cc[(cc < -0.01).any(1)] = np.nan  # averaged with an unknown color -> unknown
    if not _sane(vv, ff, _area(v2, f2)):  # quadric decimation can (rarely) blow up: use the full mesh
        vv, ff, cc = v2, f2, col
    return _drop_bad_faces(vv, ff, cc)


def _area(v, f) -> float:
    t = v[f]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def _sane(v, f, ref_area: float) -> bool:
    if len(f) == 0 or not np.isfinite(v).all():
        return False
    a = _area(v, f)
    return np.isfinite(a) and 0.7 * ref_area < a < 1.4 * ref_area


def _drop_bad_faces(v, f, c):
    """No degenerate / non-finite / huge triangles (xatlas asserts on zero-area faces)."""
    t = v[f]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(cr, axis=1) / 2
    e = np.max(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2), axis=1)
    ok = np.isfinite(a) & (a > 1e-10) & (e < 1.0)
    f = f[ok]
    used = np.unique(f)
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f], c[used]


def _photos(room_dir: Path, meta: dict):
    out = []
    for i, p in enumerate(meta["photos"]):
        hd = room_dir / "photos_hd" / f"{i:02d}.jpg"
        path = hd if hd.exists() else room_dir / p["file"]
        img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        K = np.array(p["K"], np.float64)
        K[0] *= w / p["width"]
        K[1] *= h / p["height"]
        c2w = np.array(p["c2w"], np.float64)
        vw = {"img": img, "K": K, "c2w": c2w, "w2c": np.linalg.inv(c2w), "w": w, "h": h}
        dp = room_dir / p.get("depth", "")
        if p.get("depth") and dp.exists():
            dw, dh = p["depth_width"], p["depth_height"]
            d = np.fromfile(dp, dtype="<u2").reshape(dh, dw).astype(np.float32) * p["depth_unit"]
            k = np.ones((3, 3), np.uint8)
            dd = np.where(d > 0, d, 0).astype(np.float32)
            vw.update(dmin=cv2.erode(np.where(d > 0, d, 1e4).astype(np.float32), k), dmax=cv2.dilate(dd, k),
                      dsx=dw / w, dsy=dh / h)
        out.append(vw)
    return out


DEPTH_CHECK = True  # texels must agree with the photo's own depth map (objects missing from the mesh)


def _depth_ok(u, w, z, vw):
    """Does the photo's own depth map agree that it saw a surface at this point? (The mesh is not
    complete: an object missing from it - a towel, a chair - would otherwise paint its colors onto the
    surface behind it.) Photos without a depth map: yes."""
    if "dmin" not in vw or not DEPTH_CHECK:
        return np.ones(len(u), bool)
    du = np.clip((u * vw["dsx"]).astype(np.int64), 0, vw["dmin"].shape[1] - 1)
    dv = np.clip((w * vw["dsy"]).astype(np.int64), 0, vw["dmin"].shape[0] - 1)
    tol = 0.04 + 0.03 * z
    lo, hi = vw["dmin"][dv, du], vw["dmax"][dv, du]
    return (hi > 0) & (z > lo - tol) & (z < hi + tol)


# ------------------------------------------------------------------ visibility + view statistics

def _raycast(v, f, views, long_side: int):
    """Per view: z-buffer and face ids at a reduced resolution (exact visibility vs the mesh)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    for vw in views:
        s = long_side / max(vw["w"], vw["h"])
        w, h = int(round(vw["w"] * s)), int(round(vw["h"] * s))
        K = vw["K"].copy()
        K[0] *= w / vw["w"]
        K[1] *= h / vw["h"]
        rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(vw["w2c"]), w, h)
        ans = scene.cast_rays(rays)
        t = ans["t_hit"].numpy()
        r = rays.numpy()
        with np.errstate(invalid="ignore"):
            pts = r[..., :3] + r[..., 3:] * np.where(np.isfinite(t), t, 0)[..., None]
            z = (pts @ vw["w2c"][:3, :3].T + vw["w2c"][:3, 3])[..., 2]
        z[~np.isfinite(t)] = np.inf
        prim = ans["primitive_ids"].numpy().astype(np.int64)
        prim[~np.isfinite(t)] = -1
        vw.update(zbuf=z.astype(np.float32), prim=prim, rw=w, rh=h)


def _view_stats(v, f, views):
    """Per face x view: visible pixels (full-res units), angle term, mean color."""
    nf, nv = len(f), len(views)
    tri = v[f]
    cen = tri.mean(1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    area = np.zeros((nf, nv))
    cosv = np.zeros((nf, nv))
    mean = np.zeros((nf, nv, 3))
    for i, vw in enumerate(views):
        small = cv2.resize(vw["img"], (vw["rw"], vw["rh"]), interpolation=cv2.INTER_AREA).astype(np.float64) / 255
        p = vw["prim"].ravel()
        ok = p >= 0
        cnt = np.bincount(p[ok], minlength=nf).astype(np.float64)
        for ch in range(3):
            mean[:, i, ch] = np.bincount(p[ok], weights=small[..., ch].ravel()[ok], minlength=nf) / np.maximum(cnt, 1)
        area[:, i] = cnt * (vw["w"] / vw["rw"]) ** 2
        seen = area[:, i] > 0
        if seen.any() and "dmin" in vw and DEPTH_CHECK:
            # the face centre and its corners must agree with what the photo's depth saw (majority)
            fi = np.nonzero(seen)[0]
            votes = np.zeros(len(fi))
            for P in (cen[fi], tri[fi, 0], tri[fi, 1], tri[fi, 2]):
                u, w_, z = _project(P, vw)
                votes += _depth_ok(u, w_, z, vw)
            area[fi[votes < 2.5], i] = 0
        cam = vw["c2w"][:3, 3]
        d = cam - cen
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        cosv[:, i] = np.abs((d * nrm).sum(1))
    return area, cosv, mean


def _color_gains(mean, valid, area):
    """log-gain per photo and channel so that the same surface has the same color in every photo."""
    nv = mean.shape[1]
    lg = np.log(np.clip(mean, 0.02, 1.0))
    g = np.zeros((nv, 3))
    for ch in range(3):
        A = np.eye(nv) * GAIN_REG
        b = np.zeros(nv)
        for i in range(nv):
            for j in range(i + 1, nv):
                m = valid[:, i] & valid[:, j]
                if m.sum() < 20:
                    continue
                w = np.minimum(area[m, i], area[m, j])
                w = w / w.sum() * min(m.sum(), 2000)  # pair weight grows with overlap, capped
                d = lg[m, i, ch] - lg[m, j, ch]
                med = np.median(d)
                keep = np.abs(d - med) < 0.3  # robust: other objects / misregistration
                W, D = w[keep].sum(), (w[keep] * d[keep]).sum()
                # (d + g_i - g_j)^2
                A[i, i] += W
                A[j, j] += W
                A[i, j] -= W
                A[j, i] -= W
                b[i] -= D
                b[j] += D
        A += 1.0 / nv  # fixes the mean gain to 0
        g[:, ch] = np.linalg.solve(A, b)
    return g


def _select_views(f, area, cosv, mean, adjacency, min_px: float):
    nf, nv = area.shape
    valid = (area >= min_px) & (cosv > MIN_COS)
    # photo-consistency: drop views whose color disagrees with the others (occluders missing from the mesh)
    nvalid = valid.sum(1)
    multi = nvalid >= 3
    if multi.any():
        mm = np.where(valid[multi][..., None], mean[multi], np.nan)
        med = np.nanmedian(mm, axis=1)
        dist = np.linalg.norm(mean[multi] - med[:, None, :], axis=2)
        bad = valid[multi] & (dist > OUTLIER)
        keep_any = (valid[multi] & ~bad).any(1)
        vm = valid[multi]
        vm[keep_any] &= ~bad[keep_any]
        valid[multi] = vm
    q = np.where(valid, area * cosv ** 2, 0.0)
    qmax = q.max(1, keepdims=True)
    data = np.where(valid, 1.0 - q / np.maximum(qmax, 1e-9), np.inf)
    label = np.where(valid.any(1), np.argmin(data, 1), -1)
    # Potts smoothness via ICM (randomized half-sweeps avoid oscillation)
    a, b = adjacency[:, 0], adjacency[:, 1]
    rng = np.random.default_rng(0)
    for _ in range(12):
        cnt = np.zeros((nf, nv))
        la, lb = label[a], label[b]
        ok = lb >= 0
        np.add.at(cnt, (a[ok], lb[ok]), 1)
        ok = la >= 0
        np.add.at(cnt, (b[ok], la[ok]), 1)
        deg = cnt.sum(1, keepdims=True)
        cost = data + SMOOTH * (deg - cnt)
        new = np.where(valid.any(1), np.argmin(cost, 1), -1)
        upd = rng.random(nf) < 0.5
        label = np.where(upd, new, label)
    order = np.argsort(data, axis=1)  # fallback order per face
    return label, valid, order


# ------------------------------------------------------------------ seam leveling

def _seam_offsets(v, f, label, views, gains):
    """Per (vertex, label) color offset: seam vertices meet at the mean color, the rest is
    interpolated harmonically within each label's patch."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    lab = label[label >= 0]
    fl = f[label >= 0]
    keys = (fl * (len(views) + 1) + lab[:, None]).ravel()  # (vertex, label) pairs
    uniq, inv = np.unique(keys, return_inverse=True)
    inv = inv.reshape(-1, 3)
    pv, pl = uniq // (len(views) + 1), uniq % (len(views) + 1)
    n = len(uniq)
    # seam vertices: used by more than one label
    nlab = np.bincount(pv, minlength=len(v))
    seam = nlab[pv] > 1
    off = np.zeros((n, 3))
    if seam.any():
        cols = np.full((n, 3), np.nan)
        for i, vw in enumerate(views):
            m = seam & (pl == i)
            if not m.any():
                continue
            P = v[pv[m]]
            c = P @ vw["w2c"][:3, :3].T + vw["w2c"][:3, 3]
            z = np.maximum(c[:, 2], 1e-6)
            u = vw["K"][0, 0] * c[:, 0] / z + vw["K"][0, 2] - 0.5
            w_ = vw["K"][1, 1] * c[:, 1] / z + vw["K"][1, 2] - 0.5
            s = _sample(vw["blur"], u + 0.5, w_ + 0.5).astype(np.float64) / 255
            cols[m] = s * np.exp(gains[i])
        # mean over the labels of each seam vertex
        sums = np.zeros((len(v), 3))
        cnts = np.zeros(len(v))
        ok = seam & np.isfinite(cols).all(1)
        np.add.at(sums, pv[ok], cols[ok])
        np.add.at(cnts, pv[ok], 1)
        target = sums / np.maximum(cnts, 1)[:, None]
        fixed = ok & (cnts[pv] > 1)
        off[fixed] = target[pv[fixed]] - cols[fixed]
        # harmonic interpolation of the offsets inside each patch (edges of same-label faces)
        e = np.concatenate([inv[:, [0, 1]], inv[:, [1, 2]], inv[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        W = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        W = (W + W.T).tocsr()
        L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
        free = ~fixed
        if free.any() and fixed.any():
            Lff = L[free][:, free] + sp.eye(int(free.sum())) * 1e-4
            Lfx = L[free][:, fixed]
            solve = spl.factorized(Lff.tocsc())
            for ch in range(3):
                off[free, ch] = solve(-(Lfx @ off[fixed, ch]))
    face_off = np.zeros((len(f), 3, 3))
    face_off[label >= 0] = off[inv]
    return np.clip(face_off, -0.25, 0.25)


# ------------------------------------------------------------------ rasterization + sampling

def _sample(img: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Bilinear lookup at pixel coordinates (centers at .5); cv2.remap maps must be < 32767 per side."""
    n = len(u)
    cols = 4096
    rows = (n + cols - 1) // cols
    mu = np.zeros(rows * cols, np.float32)
    mv = np.zeros(rows * cols, np.float32)
    mu[:n] = u - 0.5
    mv[:n] = w - 0.5
    out = cv2.remap(img, mu.reshape(rows, cols), mv.reshape(rows, cols), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(rows * cols, -1)[:n]


def _rasterize(uv_px: np.ndarray, faces_on_page: np.ndarray, size: int) -> np.ndarray:
    """Face id per texel (-1 = empty). uv_px: [F,3,2] texel coordinates."""
    fid = np.full((size, size), -1, np.int32)
    pts = np.round(uv_px * 16).astype(np.int32)  # 4 bits subpixel
    for k in faces_on_page:
        cv2.fillConvexPoly(fid, pts[k], int(k), lineType=cv2.LINE_8, shift=4)
    return fid


def _bary_inverse(uv_px: np.ndarray) -> np.ndarray:
    """Per face: inverse of [b-a, c-a] (2x2), so barycentrics are one small matrix product per texel."""
    a = uv_px[:, 0]
    m = np.stack([uv_px[:, 1] - a, uv_px[:, 2] - a], axis=2)  # [F,2,2] columns = edges
    det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    inv = np.empty_like(m)
    inv[:, 0, 0] = m[:, 1, 1] / det
    inv[:, 0, 1] = -m[:, 0, 1] / det
    inv[:, 1, 0] = -m[:, 1, 0] / det
    inv[:, 1, 1] = m[:, 0, 0] / det
    return inv.astype(np.float32)


def _barycentric(p, a, inv):
    d = (p - a).astype(np.float32)
    y = inv[:, 0, 0] * d[:, 0] + inv[:, 0, 1] * d[:, 1]
    z = inv[:, 1, 0] * d[:, 0] + inv[:, 1, 1] * d[:, 1]
    bc = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1)
    return bc / np.maximum(bc.sum(1, keepdims=True), 1e-6)


def _project(P, vw):
    c = P @ vw["w2c"][:3, :3].T + vw["w2c"][:3, 3]
    z = c[:, 2]
    zs = np.maximum(z, 1e-6)
    u = vw["K"][0, 0] * c[:, 0] / zs + vw["K"][0, 2]
    w = vw["K"][1, 1] * c[:, 1] / zs + vw["K"][1, 2]
    return u, w, z


def _visible(u, w, z, vw):
    ok = (z > 0.05) & (u >= 0) & (w >= 0) & (u < vw["w"] - 1) & (w < vw["h"] - 1)
    ru = np.clip((u * vw["rw"] / vw["w"]).astype(np.int64), 0, vw["rw"] - 1)
    rv = np.clip((w * vw["rh"] / vw["h"]).astype(np.int64), 0, vw["rh"] - 1)
    zb = vw["zbuf"][rv, ru]
    # the nearest surface in that pixel (3x3 max of the z-buffer tolerates raster aliasing)
    zb = np.maximum(zb, vw["zmax"][rv, ru])
    return ok & (z <= zb * 1.02 + 0.03)


def _fill_gutter(img: np.ndarray, mask: np.ndarray, iters: int = 8) -> np.ndarray:
    """Grow chart borders into empty texels (no dark seams with bilinear filtering / mipmaps)."""
    m = mask.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        grown = cv2.dilate(m, k)
        ring = (grown > 0) & (m == 0)
        if not ring.any():
            break
        # average of the valid neighbours (8-bit box sums are exact enough here)
        s = cv2.boxFilter(img * m[..., None], -1, (3, 3), normalize=False)
        c = cv2.boxFilter(m, cv2.CV_32F, (3, 3), normalize=False)
        img[ring] = s[ring] / c[ring][:, None]
        m = grown
    return img


def _vertex_fallback_colors(v, f, col):
    """Unknown vertex colors (hole fill) diffused from the neighbours."""
    col = col.copy()
    unknown = ~np.isfinite(col).all(1)
    if not unknown.any():
        return col
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    col[unknown] = 0
    known = ~unknown
    for _ in range(60):
        s = np.zeros_like(col)
        c = np.zeros(len(col))
        m = known[e[:, 1]]
        np.add.at(s, e[m, 0], col[e[m, 1]])
        np.add.at(c, e[m, 0], 1)
        new = unknown & ~known & (c > 0)
        if not new.any():
            break
        col[new] = s[new] / c[new][:, None]
        known = known | new
    col[~known] = 0.6
    return col


# ------------------------------------------------------------------ main

def bake_texture(room_dir: str | Path, texels_per_m: float | None = None, page: int | None = None,
                 max_pages: int | None = None, faces: int | None = None, difix: bool = False,
                 log=print) -> dict:
    texels_per_m = texels_per_m or TEXELS_PER_M  # module settings read at call time (tests shrink them)
    page, max_pages, faces = page or PAGE, max_pages or MAX_PAGES, faces or FACES
    t0 = time.time()
    room_dir = Path(room_dir)
    meta = json.loads((room_dir / "room.json").read_text())
    v, f, c = _load_mesh(room_dir)
    if len(f) == 0:
        return meta
    v, f, vcol = _prepare_mesh(v, f, c, faces)
    views = _photos(room_dir, meta)
    t_prep = time.time() - t0
    prims, st = bake_mesh(v, f, vcol, views, texels_per_m, page, max_pages, inpaint=INPAINT_UNSEEN,
                          difix=difix, log=log)
    _write_glb(room_dir / "room_tex.glb", prims)
    size_mb = (room_dir / "room_tex.glb").stat().st_size / 1e6
    meta["texture"] = {
        "file": "room_tex.glb", "pages": len(prims), "page_size": page, "texels_per_m": st["texels_per_m"],
        "triangles": int(len(f)), "seen_fraction": st["seen_fraction"],
        "texel_sources": st["texel_sources"], "photo_gains": st["photo_gains"], "ai_fill": st["ai_fill"],
        "seconds": {"prepare": round(t_prep, 1), **st["seconds"]}, "version": VERSION,
    }
    (room_dir / "room.json").write_text(json.dumps(meta, indent=2))
    log(f"[photoroom] texture: {len(prims)} × {page}² pages at {st['texels_per_m']} texels/m, {len(f):,} triangles, "
        f"{st['seen_fraction']:.0%} of the surface seen, {size_mb:.1f} MB ({time.time() - t0:.1f}s)")
    return meta


ATLAS_CHUNK_FACES = 15_000


def _split_for_atlas(v, f):
    """Faces reordered into spatial chunks (grid over x/z quantiles) -> (faces, [(vertex ids, local faces)])."""
    k = max(1, int(np.ceil(len(f) / ATLAS_CHUNK_FACES)))
    if k == 1:
        u, inv = np.unique(f, return_inverse=True)
        return f, [(u, inv.reshape(-1, 3))]
    nx = max(1, int(np.sqrt(k)))
    nz = max(1, int(np.ceil(k / nx)))
    cen = v[f].mean(1)
    gx = np.searchsorted(np.quantile(cen[:, 0], np.linspace(0, 1, nx + 1)[1:-1]), cen[:, 0])
    gz = np.searchsorted(np.quantile(cen[:, 2], np.linspace(0, 1, nz + 1)[1:-1]), cen[:, 2])
    grp = gx * nz + gz
    order = np.argsort(grp, kind="stable")
    f = f[order]
    grp = grp[order]
    chunks = []
    for g in np.unique(grp):
        ff = f[grp == g]
        u, inv = np.unique(ff, return_inverse=True)
        chunks.append((u, inv.reshape(-1, 3)))
    return f, chunks


def bake_mesh(v, f, vcol, views, texels_per_m: float = TEXELS_PER_M, page: int = PAGE, max_pages: int = MAX_PAGES,
              occluder: tuple[np.ndarray, np.ndarray] | None = None, gains: np.ndarray | None = None,
              inpaint: bool = False, difix: bool = False, log=print):
    """Texture atlas for the mesh (v, f) from the photos. occluder: more geometry that hides parts of the
    mesh from the photos but is not textured itself. gains: per-photo log color gains (else estimated).
    Returns (glb primitives, stats)."""
    import xatlas

    # --- UV atlas (texel density is lowered if the mesh would need more than max_pages pages)
    t1 = time.time()
    tri = v[f]
    area_m2 = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    tpm = min(texels_per_m, np.sqrt(max_pages * page * page * 0.55 / max(area_m2, 1e-3)))
    # xatlas charts every added mesh in parallel but packs them into one atlas: a spatial split into
    # chunks takes the charting from minutes to seconds on a big smooth surface (same page use)
    f, chunk_v = _split_for_atlas(v, f)
    atlas = xatlas.Atlas()
    for cv_, cf_ in chunk_v:
        atlas.add_mesh(v[cv_].astype(np.float32), cf_.astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution = page
    po.texels_per_unit = float(tpm)
    po.padding = 4
    po.bilinear = True
    po.bruteForce = False
    # a chart wider than a page is silently left out by xatlas (an 8 m floor at 800 texels/m = 6400 px):
    # split big charts (keeps the texel density) and scale down whatever still would not fit
    po.max_chart_size = page - 2 * po.padding - 8
    co = xatlas.ChartOptions()
    side = 0.7 * page / tpm  # m
    co.max_chart_area = float(side * side)
    atlas.generate(co, po)
    vm_, in_, uv_, vi_ = [], [], [], []
    nv_ = 0
    for k, (cv_, _cf) in enumerate(chunk_v):
        vmap_k, ind_k, uvs_k = atlas[k]
        vidx_k, _chart = atlas.get_mesh_vertex_assignment(k)
        vm_.append(cv_[vmap_k])
        in_.append(ind_k.astype(np.int64) + nv_)
        uv_.append(uvs_k)
        vi_.append(vidx_k)
        nv_ += len(vmap_k)
    vmap, ind, uvs, vidx = np.concatenate(vm_), np.concatenate(in_), np.concatenate(uv_), np.concatenate(vi_)
    npages = int(atlas.atlas_count)
    face_page = vidx[ind[:, 0]].astype(np.int64)
    lost = int((face_page < 0).sum())
    if lost:  # must never happen: those faces would vanish from the 3D view
        raise RuntimeError(f"texture atlas: {lost} faces not packed")
    t_uv = time.time() - t1

    # --- view selection
    t1 = time.time()
    if occluder is not None and len(occluder[1]):
        nf = len(f)
        _raycast(np.vstack([v, occluder[0]]), np.vstack([f, occluder[1] + len(v)]), views, RAY_LONG_SIDE)
        for vw in views:
            vw["prim"][vw["prim"] >= nf] = -1  # seen pixels of the occluder are not this mesh's
    else:
        _raycast(v, f, views, RAY_LONG_SIDE)
    for vw in views:
        vw["zmax"] = cv2.dilate(np.where(np.isfinite(vw["zbuf"]), vw["zbuf"], 1e6).astype(np.float32),
                                np.ones((3, 3), np.uint8))
        vw.setdefault("blur", cv2.GaussianBlur(vw["img"], (0, 0), 2.0))
    import trimesh

    adjacency = trimesh.Trimesh(vertices=v, faces=f, process=False).face_adjacency.astype(np.int64)
    area, cosv, mean = _view_stats(v, f, views)
    min_px = 4.0 * (views[0]["w"] / views[0]["rw"]) ** 2  # ~4 raster pixels
    valid0 = (area >= min_px) & (cosv > MIN_COS)
    if gains is None:
        gains = _color_gains(mean, valid0, area)
    mean_g = np.clip(mean * np.exp(gains)[None], 0, 1)
    label, valid, order = _select_views(f, area, cosv, mean_g, adjacency, min_px)
    face_off = _seam_offsets(v, f, label, views, gains) if BLEND_K == 0 else None  # blend mode: unused
    # blend mode: per vertex and photo a quality weight (mean of the faces around it, relative to the
    # face's best photo), interpolated per texel -> neighbouring faces fade between photos instead of
    # switching (no shards where the geometry is a few cm off)
    qf = np.where(valid, area * cosv ** 2, 0.0)
    qf = qf / np.maximum(qf.max(1, keepdims=True), 1e-12)
    vq = np.zeros((len(v), len(views)))
    vn = np.zeros(len(v))
    for j in range(3):
        np.add.at(vq, f[:, j], qf)
        np.add.at(vn, f[:, j], 1)
    vq = (vq / np.maximum(vn, 1)[:, None]) ** 2
    t_sel = time.time() - t1

    # --- bake pages
    t1 = time.time()
    fallback = _vertex_fallback_colors(v, f, vcol)
    texel_views = np.zeros(len(views) + 1)
    pages_jpg = []
    pages_img: list[np.ndarray] = []
    page_used: list[np.ndarray] = []
    unk: list[tuple] = []  # texels no photo saw: (page, row, col, face, world position)
    uv_px = (uvs[ind] * page).astype(np.float64)  # [F,3,2] texel coordinates (row = v * page)
    binv = _bary_inverse(uv_px)
    for pg in range(npages):
        on = np.nonzero(face_page == pg)[0]
        fid = _rasterize(uv_px, on, page)
        ys, xs = np.nonzero(fid >= 0)
        fk = fid[ys, xs].astype(np.int64)
        p = np.stack([xs + 0.5, ys + 0.5], 1)
        bc = _barycentric(p, uv_px[fk, 0], binv[fk])
        P = (bc[:, :, None] * v[f[fk]]).sum(1)
        out = np.full((len(fk), 3), np.nan, np.float32)
        used = np.full(len(fk), -1, np.int64)
        if BLEND_K > 0:
            acc = np.zeros((len(fk), 3), np.float32)
            wsum = np.zeros(len(fk), np.float32)
            fv = f[fk]
            for rank in range(min(BLEND_K, len(views))):
                cand = order[fk, rank]
                okc = valid[fk, cand]
                wt = (bc[:, 0] * vq[fv[:, 0], cand] + bc[:, 1] * vq[fv[:, 1], cand]
                      + bc[:, 2] * vq[fv[:, 2], cand]).astype(np.float32) * okc
                for i, vw in enumerate(views):
                    m = (cand == i) & (wt > 0)
                    if not m.any():
                        continue
                    u, w, z = _project(P[m], vw)
                    vis = _visible(u, w, z, vw) & _depth_ok(u, w, z, vw)
                    idx = np.nonzero(m)[0][vis]
                    if not len(idx):
                        continue
                    s_ = _sample(vw["img"], u[vis], w[vis]).astype(np.float32) / 255
                    s_ = s_ * np.exp(gains[i]).astype(np.float32)
                    acc[idx] += s_ * wt[idx, None]
                    wsum[idx] += wt[idx]
                    if rank == 0:
                        used[idx] = i
            hitw = wsum > 0
            out[hitw] = acc[hitw] / wsum[hitw, None]
            used[hitw & (used < 0)] = 0
        for rank in range(min(5, len(views) + 1) if BLEND_K == 0 else 0):
            todo = np.isnan(out[:, 0])
            if not todo.any():
                break
            cand = np.where(rank == 0, label[fk], order[fk, min(rank - 1, order.shape[1] - 1)])
            if rank > 0:  # only views that saw this face at all
                cand = np.where(valid[fk, cand], cand, -1)
            for i, vw in enumerate(views):
                m = todo & (cand == i)
                if not m.any():
                    continue
                u, w, z = _project(P[m], vw)
                vis = _visible(u, w, z, vw) & _depth_ok(u, w, z, vw)
                idx = np.nonzero(m)[0][vis]
                if not len(idx):
                    continue
                s_ = _sample(vw["img"], u[vis], w[vis]).astype(np.float32) / 255
                s_ = s_ * np.exp(gains[i]).astype(np.float32)
                if rank == 0:  # seam leveling offsets belong to the face's own label
                    s_ += (bc[idx, :, None] * face_off[fk[idx]]).sum(1).astype(np.float32)
                out[idx] = s_
                used[idx] = i
        miss = np.isnan(out[:, 0])
        if miss.any():
            out[miss] = (bc[miss, :, None] * fallback[f[fk[miss]]]).sum(1)
            if inpaint:
                unk.append((np.full(int(miss.sum()), pg, np.int32), ys[miss].astype(np.int32),
                            xs[miss].astype(np.int32), fk[miss], P[miss].astype(np.float32)))
        texel_views += np.bincount(used + 1, minlength=len(views) + 1)
        img = np.zeros((page, page, 3), np.float32)
        img[ys, xs] = np.clip(out, 0, 1)
        pages_img.append((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
        page_used.append(fid >= 0)
        del fid, ys, xs, fk, p, bc, P, out, used
    t_bake = time.time() - t1

    # --- surfaces no photo saw (any object: sofa, cabinet, table, corners): completed in view space
    t1 = time.time()
    filled_faces = np.zeros(len(f), bool)
    fill_stats = {"cameras": 0, "texels": 0}
    if inpaint and unk:
        # chart borders grown first: the rendered context views sample the pages bilinearly, and the empty
        # texels between charts (black) would show as dark seams that LaMa then continues
        for pg in range(npages):
            pages_img[pg] = (np.clip(_fill_gutter(pages_img[pg].astype(np.float32) / 255, page_used[pg].copy(), 2),
                                     0, 1) * 255 + 0.5).astype(np.uint8)
        filled_faces, fill_stats = _inpaint_unseen(v, f, uvs, ind, face_page, pages_img, page_used, unk, views,
                                                   difix=difix, log=log)
    t_fill = time.time() - t1
    for pg in range(npages):
        img = _fill_gutter(pages_img[pg].astype(np.float32) / 255, page_used[pg])
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8),
                                                    cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        pages_jpg.append(jpg.tobytes())
    del pages_img, page_used

    # --- coverage per vertex (how many photos saw the faces around it)
    nviews = valid.sum(1)
    _t = np.asarray(v, np.float64)[np.asarray(f)]
    _fa = np.linalg.norm(np.cross(_t[:, 1] - _t[:, 0], _t[:, 2] - _t[:, 0]), axis=1)
    cov = np.zeros(len(v))
    np.maximum.at(cov, f.ravel(), np.repeat(nviews, 3))
    # completed by the AI (no photo saw it): -1 = violet in the blind-spot view
    if filled_faces.any():
        fv = np.zeros(len(v), bool)
        fv[f[filled_faces].ravel()] = True
        cov[(cov == 0) & fv] = -1

    # --- export: one primitive per page
    prims = []
    for pg in range(npages):
        on = np.nonzero(face_page == pg)[0]
        if not len(on):
            continue
        ix = ind[on]
        used_v, remap = np.unique(ix.ravel(), return_inverse=True)
        prims.append({
            "pos": v[vmap[used_v]].astype(np.float32),
            "uv": uvs[used_v].astype(np.float32),
            "cov": cov[vmap[used_v]].astype(np.float32),
            "idx": remap.reshape(-1, 3).astype(np.uint32),
            "image": pages_jpg[pg],
        })
    stats = {
        # share of the surface AREA (not of the faces: many tiny faces in hidden crevices would weigh in)
        "texels_per_m": round(float(tpm)), "seen_fraction": round(float(_fa[nviews > 0].sum() / max(_fa.sum(), 1e-12)), 4),
        "face_seen": nviews > 0,
        "texel_sources": {"photo": int(texel_views[1:].sum()), "guessed": int(texel_views[0])},
        "photo_gains": np.round(np.exp(gains), 3).tolist(),
        "seconds": {"uv": round(t_uv, 1), "views": round(t_sel, 1), "bake": round(t_bake, 1),
                    "ai_fill": round(t_fill, 1)},
        "ai_fill": fill_stats,
    }
    return prims, stats


# ------------------------------------------------------------------ AI completion of unseen surfaces

INPAINT_UNSEEN = True   # texels no photo saw: LaMa in rendered views (wide context), written back
FILL_RES = 640          # rendered view size (long side)
FILL_MAX_CAMS = 48
DIFIX = False           # refine each fill view with Difix3D+ (difix.py; own Python env, off by default)
FILL_CLUSTERS = 40      # clusters (0.6 m cells x facing direction) of unknown surface that get their own candidate cameras
FILL_MIN_TEXELS = 400   # a camera must show at least this many still unknown texels
SCORE_RES = 160         # depth raster for the occlusion-aware camera scoring


def _look_at(pos, target, fov_deg: float, w: int, h: int):
    """OpenCV camera (x right, y down, z forward) at pos looking at target, room +Y up."""
    z = target - pos
    z = z / (np.linalg.norm(z) + 1e-9)
    up = np.array([0.0, 1.0, 0.0])
    if abs(z @ up) > 0.97:
        up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)  # right (OpenCV: x right, y down, z forward); upright views matter: LaMa learned
    x /= np.linalg.norm(x) + 1e-9  # floors below and ceilings above
    y = np.cross(z, x)   # down
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, pos
    fx = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])
    return K, np.linalg.inv(c2w)


def _fill_cameras(v, unkP, unkN, views, scene=None):
    """Candidates: the photo cameras (natural viewpoints) + per cluster of unknown surface: cameras 1-1.6 m
    in front of it, and the interior grid points that see it most frontally with a free line of sight
    (under a table, behind a sofa: only some places in the room look there) - wide views, so LaMa sees
    what is around the gap."""
    cams = []
    for vw in views:
        s = FILL_RES / max(vw["w"], vw["h"])
        w, h = int(round(vw["w"] * s)), int(round(vw["h"] * s))
        K = vw["K"].copy()
        K[:2] *= s
        cams.append((K, vw["w2c"], w, h))
    lo, hi = v.min(0) + 0.25, v.max(0) - 0.25
    lo[1], hi[1] = 0.35, max(0.4, min(hi[1], 2.2))
    # cells of 0.6 m x facing direction (6 axis directions): a cell of clutter has surfaces facing every
    # way, its mean normal is ~0 and no camera can face it - split it by where the surfaces look
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
    cell = np.floor(unkP / 0.6).astype(np.int64)
    cell -= cell.min(0)
    span = cell.max(0) + 1
    key = ((cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2]) * 6 + np.argmax(unkN @ dirs.T.astype(np.float32), 1)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)  # one int key: fast
    inv = inv.ravel()
    grid = np.stack(np.meshgrid(*(np.linspace(lo[a], hi[a], k) for a, k in ((0, 6), (1, 3), (2, 6))),
                                indexing="ij"), -1).reshape(-1, 3)
    for k in np.argsort(-cnt)[:FILL_CLUSTERS]:
        if cnt[k] < FILL_MIN_TEXELS:
            break
        m = inv == k
        c = unkP[m].mean(0)
        n = unkN[m].mean(0)
        if np.linalg.norm(n) < 0.5:
            continue
        n /= np.linalg.norm(n)
        mid = (lo + hi) / 2
        to_mid = mid - c
        to_mid /= np.linalg.norm(to_mid) + 1e-9
        for dirn, dist in ((n, 1.6), (n, 1.0), (n + to_mid, 1.6)):
            dirn = dirn / (np.linalg.norm(dirn) + 1e-9)
            if dirn @ n < 0.3:  # must still face the surface
                continue
            pos = np.clip(c + dirn * dist, lo, hi)
            if np.linalg.norm(pos - c) < 0.5:
                continue
            w, h = FILL_RES, FILL_RES * 3 // 4
            K, w2c = _look_at(pos, c, 70.0, w, h)
            cams.append((K, w2c, w, h))
        if scene is not None:  # interior points with a free view of the cluster, most frontal first
            import open3d as o3d

            d = c - grid
            L = np.linalg.norm(d, axis=1)
            d /= L[:, None] + 1e-9
            fr = -(d @ n)
            okg = (fr > 0.35) & (L > 0.8) & (L < 3.5)
            if okg.any():
                gi = np.nonzero(okg)[0]
                rays = np.concatenate([grid[gi], d[gi]], 1).astype(np.float32)
                th = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
                gi = gi[th > L[gi] - 0.12]  # nothing in between
                for g in gi[np.argsort(-fr[gi])][:2]:
                    w, h = FILL_RES, FILL_RES * 3 // 4
                    K, w2c = _look_at(grid[g], c, 70.0, w, h)
                    cams.append((K, w2c, w, h))
    return cams


def _inpaint_unseen(v, f, uvs, ind, face_page, pages, page_used, unk, views, difix: bool = False, log=print):
    """Surfaces no photo saw get colors that continue their surroundings.

    Greedy over candidate cameras (the one showing most still-unknown texels first): the textured mesh is
    rendered from it, ONLY true unknown mesh pixels are filled by LaMa with the whole view as context,
    and the filled colors are written back into the texels this camera sees. Filled texels count as known
    for the next cameras (progressive scheme). Any remaining unseen chart texels get a smooth 2D UV
    push-pull fill from their surrounding known texels so zero grey/black holes remain."""
    import open3d as o3d

    from .completion import _pushpull, inpaint

    use_difix = bool(difix)
    pg_, ys_, xs_, fk_, P_ = (np.concatenate([u[i] for u in unk]) for i in range(5))
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    N_ = fn[fk_].astype(np.float32)  # float32 throughout: the per-view projections run over millions of texels
    done = np.zeros(len(P_), bool)
    page = pages[0].shape[0]
    unknown_px = [np.zeros((page, page), bool) for _ in pages]
    for g in range(len(pages)):
        sel = pg_ == g
        unknown_px[g][ys_[sel], xs_[sel]] = True
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    cams = _fill_cameras(v, P_, N_, views, scene)
    uvf = uvs[ind]  # [F,3,2]
    used = np.zeros(len(cams), bool)
    ncam = difix_views = 0
    # a texel only counts for a camera if nothing is in front of it (else a camera that looks at the back of
    # a wall with unknown texels behind it would win, render, and fill nothing)
    zlow = []
    for K, w2c, w, h in cams:
        s_ = SCORE_RES / max(w, h)
        Kl = K.copy()
        Kl[:2] *= s_
        wl, hl = max(1, int(round(w * s_))), max(1, int(round(h * s_)))
        rl = scene.create_rays_pinhole(o3d.core.Tensor(Kl), o3d.core.Tensor(w2c), wl, hl)
        tl = scene.cast_rays(rl)["t_hit"].numpy()
        rn = rl.numpy()
        with np.errstate(invalid="ignore"):
            zl = (rn[..., 3:] @ w2c[:3, :3].T)[..., 2] * tl  # camera z of the hit
        zl = np.where(np.isfinite(zl), zl, np.inf).astype(np.float32)
        zlow.append((cv2.dilate(zl, np.ones((3, 3), np.uint8)), s_))

    def visible(cam, idx):
        K, w2c, w, h = cam
        Pi = P_[idx]
        c = Pi @ w2c[:3, :3].T.astype(np.float32) + w2c[:3, 3].astype(np.float32)
        z = c[:, 2]
        zs = np.maximum(z, 1e-6)
        u = np.float32(K[0, 0]) * c[:, 0] / zs + np.float32(K[0, 2])
        vv = np.float32(K[1, 1]) * c[:, 1] / zs + np.float32(K[1, 2])
        ray = np.linalg.inv(w2c)[:3, 3].astype(np.float32) - Pi
        dist = np.sqrt(np.einsum("ij,ij->i", ray, ray))
        cos = np.einsum("ij,ij->i", N_[idx], ray) / np.maximum(dist, 1e-9)
        ok = (z > 0.2) & (z < 6.0) & (u >= 2) & (vv >= 2) & (u < w - 2) & (vv < h - 2) & (cos > 0.2)
        return ok, u, vv, z, dist

    # scoring sample: which candidate sees which sampled unknown texel is fixed (the mesh does not change),
    # computed once; each round only counts the still-unknown ones
    sub = np.arange(0, len(P_), max(1, len(P_) // 30000))
    seesub = np.zeros((len(cams), len(sub)), bool)
    for ci, cam in enumerate(cams):
        ok, u, vv, z, _d = visible(cam, sub)
        zl, s_ = zlow[ci]
        ui = np.clip((u * s_).astype(np.int64), 0, zl.shape[1] - 1)
        vi = np.clip((vv * s_).astype(np.int64), 0, zl.shape[0] - 1)
        seesub[ci] = ok & (z <= zl[vi, ui] * 1.03 + 0.03)  # not hidden (3x3 max: raster aliasing)
    while ncam < FILL_MAX_CAMS:
        todo = np.nonzero(~done)[0]
        if len(todo) < FILL_MIN_TEXELS:
            break
        scores = (seesub & ~done[sub]).sum(1) * (len(P_) / len(sub))
        scores[used] = 0
        best = int(np.argmax(scores))
        if scores[best] < FILL_MIN_TEXELS:
            break
        used[best] = True
        K, w2c, w, h = cams[best]
        rays = scene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(w2c), w, h)
        ans = scene.cast_rays(rays)
        tt = ans["t_hit"].numpy()
        hit = np.isfinite(tt)
        prim = ans["primitive_ids"].numpy()
        buv = ans["primitive_uvs"].numpy()
        img = np.zeros((h, w, 3), np.uint8)
        hole = np.zeros((h, w), bool)
        hy, hx = np.nonzero(hit)
        fid = prim[hy, hx].astype(np.int64)
        b1, b2 = buv[hy, hx, 0], buv[hy, hx, 1]
        tuv = uvf[fid, 0] * (1 - b1 - b2)[:, None] + uvf[fid, 1] * b1[:, None] + uvf[fid, 2] * b2[:, None]
        pgs = face_page[fid]
        for g in range(len(pages)):
            m = pgs == g
            if not m.any():
                continue
            tx = np.clip(tuv[m, 0] * page, 0, page - 1)
            ty = np.clip(tuv[m, 1] * page, 0, page - 1)
            img[hy[m], hx[m]] = _sample(pages[g], tx, ty)
            hole[hy[m], hx[m]] = unknown_px[g][ty.astype(int), tx.astype(int)]
        # depth of the rendered surface along the camera axis (for the write-back visibility test)
        zr = np.full((h, w), np.inf, np.float32)
        r = rays.numpy()
        pts = r[hy, hx, :3] + r[hy, hx, 3:] * tt[hy, hx, None]
        zr[hy, hx] = (pts @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
        if hole.sum() < 50:
            continue
        # Mask ONLY true unseen mesh texels (`hole`), NOT empty background (`~hit`): fill `~hit` with the
        # median known color so LaMa never hallucinates across empty background silhouettes
        known_px = hit & ~hole
        if (~hit).any() and known_px.any():
            img[~hit] = np.median(img[known_px], axis=0).astype(np.uint8)
        filled = inpaint(img, hole, tiles=False)
        if use_difix:  # optional Difix3D+ clean-up of the view, guided by the nearest real photo
            from . import difix

            c2w_ = np.linalg.inv(w2c)
            near = min(views, key=lambda q: np.linalg.norm(q["c2w"][:3, 3] - c2w_[:3, 3])
                       + 1.0 * (1 - float(q["c2w"][:3, 2] @ c2w_[:3, 2])))
            ref = cv2.resize(near["img"], (w, h), interpolation=cv2.INTER_AREA)
            try:
                filled = np.where(hole[..., None], difix.refine(filled, ref), filled)
                difix_views += 1
            except Exception as exc:  # e.g. not installed: keep the LaMa fill, stop asking Difix
                log(f"⚠️  Difix off: {exc}")
                use_difix = False
        ok, u, vv, z, dist = visible(cams[best], todo)
        ui, vi = u.astype(int), vv.astype(int)
        ok &= np.abs(z - zr[np.clip(vi, 0, h - 1), np.clip(ui, 0, w - 1)]) < 0.02 + 0.01 * z
        idx = todo[ok]
        if not len(idx):
            continue
        col = _sample(filled, u[ok], vv[ok])
        for g in range(len(pages)):
            m = pg_[idx] == g
            pages[g][ys_[idx[m]], xs_[idx[m]]] = col[m]
            unknown_px[g][ys_[idx[m]], xs_[idx[m]]] = False
        done[idx] = True
        ncam += 1
    # Any remaining unseen chart texels (unreachable from interior cameras): smooth 2D UV push-pull
    # from surrounding known chart texels so 100% of chart texels have clean colors (no grey/black holes)
    uv_filled = 0
    uv_done = np.zeros(len(done), dtype=bool)
    for g in range(len(pages)):
        rem = unknown_px[g] & page_used[g]
        if not rem.any():
            continue
        known = page_used[g] & ~unknown_px[g]
        if known.any():
            pp = np.clip(_pushpull(pages[g], known), 0, 255).astype(np.uint8)
            pages[g][rem] = pp[rem]
            uv_filled += int(rem.sum())
            mg = (pg_ == g) & ~done
            if mg.any():
                idx_g = np.nonzero(mg)[0]
                uv_done[idx_g[rem[ys_[idx_g], xs_[idx_g]]]] = True
    filled_faces = np.zeros(len(f), bool)
    any_done = done | uv_done
    if any_done.any():
        cnt_all = np.bincount(fk_, minlength=len(f))
        cnt_done = np.bincount(fk_[any_done], minlength=len(f))
        filled_faces = (cnt_all > 0) & (cnt_done >= 0.5 * cnt_all)
    stats = {"cameras": int(ncam), "texels": int(done.sum()), "uv_fallback_texels": int(uv_filled),
             "unseen_texels": int(len(done)),
             "share_filled": round(float(done.mean()), 3) if len(done) else 0.0}
    if difix_views:
        from . import difix

        difix.stop()  # free its GPU memory for the next steps
        stats["difix_views"] = difix_views
    log(f"[photoroom] AI completion of unseen surfaces: {stats['share_filled']:.0%} of {len(done):,} unseen texels"
        f" from {ncam} views")
    return filled_faces, stats


# ------------------------------------------------------------------ minimal GLB writer

def _write_glb(path: Path, prims: list[dict]) -> None:
    """glTF 2.0 binary with embedded JPEG textures, unlit (KHR_materials_unlit)."""
    bin_ = bytearray()
    views, accessors, meshes, nodes, images, textures, materials = [], [], [], [], [], [], []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(bin_) % 4:
            bin_.append(0)
        views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data),
                      **({"target": target} if target else {})})
        bin_.extend(data)
        return len(views) - 1

    def add_acc(arr: np.ndarray, typ: str, ctype: int, target: int, minmax: bool = False) -> int:
        bv = add_view(arr.tobytes(), target)
        acc = {"bufferView": bv, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for k, p in enumerate(prims):
        a_pos = add_acc(p["pos"], "VEC3", 5126, 34962, True)
        a_uv = add_acc(p["uv"], "VEC2", 5126, 34962)
        a_cov = add_acc(p["cov"], "SCALAR", 5126, 34962)
        a_idx = add_acc(p["idx"].ravel(), "SCALAR", 5125, 34963)
        images.append({"bufferView": add_view(p["image"]), "mimeType": "image/jpeg"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        materials.append({"pbrMetallicRoughness": {"baseColorTexture": {"index": len(textures) - 1},
                                                   "metallicFactor": 0.0, "roughnessFactor": 1.0},
                          "extensions": {"KHR_materials_unlit": {}}})
        meshes.append({"primitives": [{"attributes": {"POSITION": a_pos, "TEXCOORD_0": a_uv, "_COVERAGE": a_cov},
                                       "indices": a_idx, "material": len(materials) - 1}]})
        nodes.append({"mesh": len(meshes) - 1, "name": f"room_page{k}"})
    gltf = {
        "asset": {"version": "2.0", "generator": "oda3d texture"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
        "materials": materials, "textures": textures, "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(bin_)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(bin_) % 4:
        bin_.append(0)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_))


if __name__ == "__main__":
    import sys

    for d in sys.argv[1:]:
        bake_texture(d)
