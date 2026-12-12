"""Remove a real object from a photo room ("this armchair goes, my new one comes").

The user clicks the object in one photo. Everything after that is geometry, not guessing:

1. select:   SAM 2.1 (hiera-large on the GPU, hiera-small on the CPU; Apache-2.0) turns the click(s) or a
             pen stroke (drawn around the object, or scribbled over it) into a mask in that photo.
2. volume:   the mask's depth pixels give the object's front surface in room coordinates; the room's
             solid-space voxels around it that project into the mask (and lie behind that surface) are
             the candidate volume.
3. views:    the candidate volume is projected into every other photo; where its voxels are actually
             visible (depth test) SAM is prompted there with that box + points -> a mask per photo
             (or the projected silhouette when SAM disagrees with the geometry).
4. carve:    a voxel stays part of the object only if every photo that looks at (or through) it sees it
             inside the object's mask (visual hull) -> the object's real 3D volume, nothing next to it.
5. erase:    per photo, the object's pixels + its contact shadow on the floor are erased:
             - depth: rays are marched through the solid-space map without the object -> what really
               stands behind it (wall, floor, the next piece of furniture), so occlusion stays right;
             - colour: those background points are looked up in the other photos that saw them (real
               pixels, exposure-matched); only what no photo ever saw is painted by LaMa.
6. room:     the object's voxels leave the solid-space map (products can stand there now), its triangles
             leave the room meshes (no support surface, no shadow catcher), the floor under it counts
             as seen.

Every removal is a layer (edits/<id>/): photos and depth maps are written as new files and room.json
points at them; undo restores the previous files and rebuilds the solid space / meshes from the
originals kept in edits/orig/.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

SAM_IDS = {"large": "facebook/sam2.1-hiera-large", "small": "facebook/sam2.1-hiera-small"}
# hiera-large finds whole objects from one click far more often (an armchair rather than its cushion, a TV with its
# frame) at ~1.4 GB and ~1.5 s for a new photo; later clicks on the same photo reuse its image embedding (cached).
SAM_GPU = os.environ.get("ODA3D_SAM", "large")
SAM_CPU = "small"   # the CPU fallback (a room build owns the GPU) stays quick
FLOOR_Y = 0.05          # m: points below are the floor (as in occupancy.py)
WALL_KEEP = 0.10        # m: voxels this close to a wall plane are the wall, never the object
VIS_TOL = 0.07          # m: depth agreement for "this photo sees that point"
CARVE_MARGIN = 0.08     # m: a photo carves a voxel only if it sees at least this far behind it
SHADOW_M = 0.12         # m: contact shadow / dust ring around the footprint that is erased too
MAX_THICK = 1.4         # m: deepest an object may reach behind its visible surface

_sam: dict = {}           # name -> [processor, model, device]
_emb: OrderedDict = OrderedDict()  # (name, device, image key) -> image embeddings (a few photos)
_sam_lock = threading.Lock()


# ------------------------------------------------------------------ SAM

def _sam_model(name: str, device: str):
    from transformers import Sam2Model, Sam2Processor

    if name not in _sam:
        sid = SAM_IDS.get(name, SAM_IDS["small"])
        _sam[name] = [Sam2Processor.from_pretrained(sid), Sam2Model.from_pretrained(sid).eval(), "cpu"]
    if _sam[name][2] != device:
        _sam[name][1].to(device)
        _sam[name][2] = device
        for k in [k for k in _emb if k[0] == name]:
            del _emb[k]
    return _sam[name]


_last_use = [0.0]
SAM_IDLE_S = 60.0    # a 4 GB GPU is shared with room builds and local 3D generation: give it back when idle


def _idle_watch() -> None:
    while True:
        time.sleep(10)
        if _sam and time.time() - _last_use[0] > SAM_IDLE_S:
            with _sam_lock:
                if time.time() - _last_use[0] > SAM_IDLE_S:
                    _unload_locked()


threading.Thread(target=_idle_watch, daemon=True, name="sam-idle").start()


def unload() -> None:
    with _sam_lock:
        _unload_locked()


def _unload_locked() -> None:
    _sam.clear()
    _emb.clear()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def sam_masks(img: np.ndarray, points: list, labels: list, box: list | None = None,
              device: str | None = None, key=None) -> tuple[np.ndarray, np.ndarray]:
    """img RGB uint8; points [[x, y], ...] (photo pixels); labels 1 = object, 0 = not; box [x0, y0, x1, y1].
    key: identifies the image (e.g. its path + mtime) so its embedding is computed once for many prompts.
    -> masks bool [3, H, W] (fine -> coarse), predicted IoU scores [3]."""
    import torch
    from PIL import Image

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    name = SAM_GPU if device == "cuda" else SAM_CPU
    with _sam_lock:
        _last_use[0] = time.time()
        proc, model, dev = _sam_model(name, device)
        kw = {}
        if points:
            kw["input_points"] = [[[[float(x), float(y)] for x, y in points]]]
            kw["input_labels"] = [[[int(v) for v in labels]]]
        if box is not None:
            kw["input_boxes"] = [[[float(v) for v in box]]]
        inp = proc(images=Image.fromarray(img), return_tensors="pt", **kw).to(dev)
        ek = (name, dev, key) if key is not None else None

        def run(dev_):
            with torch.inference_mode():
                emb = _emb.get(ek) if ek else None
                if emb is None:
                    emb = model.get_image_embeddings(inp["pixel_values"])
                    if ek:
                        _emb[ek] = emb
                        while len(_emb) > 4:
                            _emb.popitem(last=False)
                else:
                    _emb.move_to_end(ek)
                args = {k: v for k, v in inp.items() if k in ("input_points", "input_labels", "input_boxes")}
                return model(image_embeddings=emb, multimask_output=True, **args)

        try:
            out = run(dev)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            for k in [k for k in _emb if k[1] != "cpu"]:
                del _emb[k]
            model.to("cpu")
            _sam[name][2] = dev = "cpu"
            inp = inp.to("cpu")
            ek = (name, "cpu", key) if key is not None else None
            out = run("cpu")
        masks = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0][0].numpy() > 0
        scores = out.iou_scores[0, 0].float().cpu().numpy()
        _last_use[0] = time.time()
    order = np.argsort([m.sum() for m in masks])  # fine -> coarse
    return masks[order], scores[order]


def clean_mask(m: np.ndarray, keep_pts: list | None = None) -> np.ndarray:
    """Close small gaps, fill enclosed holes (a cushion on the armchair goes with it), drop specks."""
    m = m.astype(np.uint8)
    k = max(3, int(round(min(m.shape) / 200)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 2:
        keep = np.zeros(n, bool)
        big = st[1:, cv2.CC_STAT_AREA].max()
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 0.08 * big
        for x, y in keep_pts or []:
            yy, xx = int(np.clip(y, 0, m.shape[0] - 1)), int(np.clip(x, 0, m.shape[1] - 1))
            keep[lab[yy, xx]] = lab[yy, xx] > 0 or keep[lab[yy, xx]]
        m = keep[lab].astype(np.uint8)
    # holes = background regions not connected to the image border
    inv = 1 - m
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    hole = ~np.isin(lab, border) & (inv > 0)
    return (m > 0) | hole


# ------------------------------------------------------------------ room geometry

class RoomData:
    def __init__(self, room_dir: Path):
        self.dir = Path(room_dir)
        self.meta = json.loads((self.dir / "room.json").read_text())
        self.photos = self.meta["photos"]
        o = self.meta["occupancy"]
        self.vox = float(o["voxel"])
        self.origin = np.array(o["origin"], float)
        self.dims = np.array(o["dims"], int)
        self._img: dict[int, np.ndarray] = {}
        self._dep: dict[int, np.ndarray] = {}
        w = (self.meta.get("completion") or {}).get("walls") or {}
        lo, hi = self.meta["room"]["bounds_min"], self.meta["room"]["bounds_max"]
        self.walls = {"x-": w.get("x-", lo[0]), "x+": w.get("x+", hi[0]), "z-": w.get("z-", lo[2]), "z+": w.get("z+", hi[2])}
        self._floor_y = None

    @property
    def floor_y(self) -> float:
        """The floor's real height (the reconstruction puts it near y = 0, rugs and noise lift it a
        little): median height of the up-facing samples near y = 0 in a few photos."""
        if self._floor_y is None:
            ys = []
            for i in range(0, len(self.photos), max(1, len(self.photos) // 6)):
                d = self.depth(i)[::4, ::4]
                H, W = d.shape
                v, u = np.mgrid[0:H, 0:W]
                o, dirs = self.rays(i, u.ravel() * 4, v.ravel() * 4)
                y = o[1] + dirs[:, 1] * d.ravel()
                y = y[(d.ravel() > 0.05) & (np.abs(y) < 0.06)]
                if len(y):
                    ys.append(np.median(y))
            self._floor_y = float(np.median(ys)) if ys else 0.0
        return self._floor_y

    def img(self, i: int) -> np.ndarray:
        if i not in self._img:
            self._img[i] = cv2.cvtColor(cv2.imread(str(self.dir / self.photos[i]["file"])), cv2.COLOR_BGR2RGB)
        return self._img[i]

    def img_key(self, i: int) -> tuple:
        """Identifies photo i's current pixels (cache key for its SAM embedding)."""
        f = self.dir / self.photos[i]["file"]
        return str(f), f.stat().st_mtime_ns

    def depth(self, i: int) -> np.ndarray:
        if i not in self._dep:
            p = self.photos[i]
            d = np.fromfile(self.dir / p["depth"], "<u2").reshape(p["depth_height"], p["depth_width"])
            self._dep[i] = d.astype(np.float32) * p["depth_unit"]
        return self._dep[i]

    def normals(self, i: int) -> np.ndarray:
        """Unit surface normals [H, W, 3] (world) at depth resolution, from the depth map."""
        if not hasattr(self, "_nrm"):
            self._nrm = {}
        if i not in self._nrm:
            d = self.depth(i)
            H, W = d.shape
            v, u = np.mgrid[0:H, 0:W]
            o, dirs = self.rays(i, u.ravel(), v.ravel())
            X = (o + dirs * d.ravel()[:, None]).reshape(H, W, 3).astype(np.float32)
            X = cv2.GaussianBlur(X, (0, 0), 1.0)
            k = 3
            dx = np.zeros_like(X)
            dy = np.zeros_like(X)
            dx[:, k:-k] = X[:, 2 * k:] - X[:, :-2 * k]
            dy[k:-k] = X[2 * k:] - X[:-2 * k]
            n = np.cross(dx, dy)
            self._nrm[i] = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
        return self._nrm[i]

    def intr(self, i: int, res: str = "depth"):
        p = self.photos[i]
        K = np.array(p["K"], float)
        s = p["depth_width"] / p["width"] if res == "depth" else 1.0
        return K[0, 0] * s, K[1, 1] * s, K[0, 2] * s, K[1, 2] * s

    def size(self, i: int, res: str = "depth") -> tuple[int, int]:
        p = self.photos[i]
        return (p["depth_width"], p["depth_height"]) if res == "depth" else (p["width"], p["height"])

    def c2w(self, i: int) -> np.ndarray:
        return np.array(self.photos[i]["c2w"], float)

    def rays(self, i: int, us: np.ndarray, vs: np.ndarray, res: str = "depth"):
        """Pixel indices -> camera origin, world directions with camera z = 1."""
        fx, fy, cx, cy = self.intr(i, res)
        d = np.stack([(us + 0.5 - cx) / fx, (vs + 0.5 - cy) / fy, np.ones(us.shape)], 1)
        c2w = self.c2w(i)
        return c2w[:3, 3], d @ c2w[:3, :3].T

    def backproject(self, i: int, mask: np.ndarray | None = None):
        """Depth pixels (all, or where mask) -> world points [N,3], pixel (v, u)."""
        d = self.depth(i)
        ok = d > 0.05 if mask is None else (d > 0.05) & mask
        v, u = np.nonzero(ok)
        o, dirs = self.rays(i, u, v)
        return o + dirs * d[v, u][:, None], v, u

    def project(self, i: int, X: np.ndarray, res: str = "depth"):
        """World points -> pixel indices (u, v), camera z, in-frame flag."""
        c2w = self.c2w(i)
        Pc = (X - c2w[:3, 3]) @ c2w[:3, :3]
        z = Pc[:, 2]
        fx, fy, cx, cy = self.intr(i, res)
        zs = np.where(z > 1e-3, z, 1e-3)
        u = np.floor(Pc[:, 0] / zs * fx + cx).astype(np.int64)
        v = np.floor(Pc[:, 1] / zs * fy + cy).astype(np.int64)
        W, H = self.size(i, res)
        ok = (z > 0.1) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
        return u, v, z, ok

    # voxels
    def vidx(self, X: np.ndarray):
        ijk = np.floor((X - self.origin) / self.vox).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.dims), 1)
        return ijk, ok

    def centers(self, ijk: np.ndarray) -> np.ndarray:
        return self.origin + (ijk + 0.5) * self.vox

    def near_wall(self, X: np.ndarray, m: float = WALL_KEEP) -> np.ndarray:
        w = self.walls
        return (X[:, 0] < w["x-"] + m) | (X[:, 0] > w["x+"] - m) | (X[:, 2] < w["z-"] + m) | (X[:, 2] > w["z+"] - m)


def _floorish(r: RoomData, i: int) -> np.ndarray:
    """Depth-resolution map of the floor itself: near the floor height and facing up (not the base of
    a cabinet, not a curtain touching the floor)."""
    d = r.depth(i)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    o, dirs = r.rays(i, u.ravel(), v.ravel())
    y = (o[1] + dirs[:, 1] * d.ravel()).reshape(H, W)
    tol = np.maximum(0.04, 0.015 * d)  # depth noise grows with distance
    return (d > 0.05) & (np.abs(y - r.floor_y) < tol) & (np.abs(r.normals(i)[..., 1]) > 0.8)


def _occ_path(r: RoomData, orig: bool = False) -> Path:
    o = r.dir / "edits" / "orig" / "occupancy.u8"
    return o if orig and o.exists() else r.dir / r.meta["occupancy"]["file"]


def _load_occ(r: RoomData, orig: bool = False) -> np.ndarray:
    return np.fromfile(_occ_path(r, orig), np.uint8).reshape(tuple(r.dims)).astype(bool)


# ------------------------------------------------------------------ selection

def stroke_prompt(stroke: list, shape: tuple) -> dict | None:
    """A pen stroke on the photo -> SAM prompt.
    Closed (drawn around the object: the ends meet, or it encloses a real area): its box, and the selection is
    kept inside the drawn region. Open (scribbled over the object): points along it, all "object"."""
    if not stroke or len(stroke) < 3:
        return None
    H, W = shape[:2]
    P = np.clip(np.asarray(stroke, np.float32), [0, 0], [W - 1, H - 1]).astype(np.float32)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    length = float(seg.sum())
    if length < 8:
        return None
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    span = float(max(x1 - x0, y1 - y0, 1.0))
    gap = float(np.linalg.norm(P[0] - P[-1]))
    area = abs(cv2.contourArea(P.reshape(-1, 1, 2)))
    closed = gap < 0.35 * span or (gap < 0.6 * span and area > 0.25 * (x1 - x0) * (y1 - y0))
    if closed:
        region = np.zeros((H, W), np.uint8)
        cv2.fillPoly(region, [np.round(P).astype(np.int32)], 1)
        return {"mode": "lasso", "box": [float(x0), float(y0), float(x1), float(y1)], "region": region > 0,
                "points": [], "labels": []}
    # open: evenly spaced points along the scribble (SAM wants a handful, not hundreds)
    cum = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, length, min(8, max(2, int(length / 40) + 1)))
    pts = np.stack([np.interp(t, cum, P[:, 0]), np.interp(t, cum, P[:, 1])], 1)
    return {"mode": "scribble", "box": None, "region": None, "points": pts.round().tolist(), "labels": [1] * len(pts)}


def _lasso_cues(r: "RoomData", view: int, region: np.ndarray) -> tuple[list, list]:
    """Inside a drawn ring, what stands in front (nearer than the far surfaces, not the floor) is the object;
    the far surfaces (wall, curtain behind it) and the floor are not. -> SAM points, labels."""
    W, H = r.size(view)
    Wp, Hp = r.size(view, "photo")
    reg = cv2.resize(region.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    d = r.depth(view)
    ok = reg & (d > 0.05)
    if ok.sum() < 50:
        return [], []
    floor = _floorish(r, view)
    far = float(np.percentile(d[ok & ~floor], 85)) if (ok & ~floor).sum() > 50 else float(np.percentile(d[ok], 85))
    near = ok & ~floor & (d < far - np.maximum(0.15, 0.08 * far))
    bg = ok & ~near
    sx, sy = Wp / W, Hp / H
    pts, lab = [], []
    nu = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(nu, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_AREA] > 0.02 * ok.sum():
            comp = (cc == k).astype(np.uint8)
            dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
            for _ in range(3):  # well inside the object, spread out
                y, x = np.unravel_index(np.argmax(dist), dist.shape)
                if dist[y, x] < 2:
                    break
                pts.append([(x + 0.5) * sx, (y + 0.5) * sy])
                lab.append(1)
                cv2.circle(dist, (int(x), int(y)), int(max(6, dist[y, x] * 2.5)), 0, -1)
    if pts:
        bdist = cv2.distanceTransform(bg.astype(np.uint8), cv2.DIST_L2, 5)
        for _ in range(2):
            y, x = np.unravel_index(np.argmax(bdist), bdist.shape)
            if bdist[y, x] < 3:
                break
            pts.append([(x + 0.5) * sx, (y + 0.5) * sy])
            lab.append(0)
            cv2.circle(bdist, (int(x), int(y)), int(max(8, bdist[y, x] * 2)), 0, -1)
    return pts, lab


def segment(room_dir: Path, view: int, points: list, labels: list, stroke: list | None = None,
            device: str | None = None) -> dict:
    """Interactive step: click(s) and/or a pen stroke -> up to 3 nested masks (fine -> coarse) with a 3D size each,
    and which one is the most likely "whole object"."""
    r = RoomData(room_dir)
    img = r.img(view)
    sp = stroke_prompt(stroke, img.shape) if stroke else None
    pts, lab = list(points or []), list(labels or [])
    box, region = None, None
    if sp:
        pts, lab = sp["points"] + pts, sp["labels"] + lab
        box, region = sp["box"], sp["region"]
    if not pts and box is None:
        raise ValueError("Eşyaya tıkla ya da etrafını çiz")
    key = r.img_key(view)
    masks, scores = sam_masks(img, pts, lab, box=box, device=device, key=key)
    masks, scores = list(masks), list(scores)
    if region is not None:
        # a loose ring makes a loose box, and SAM may answer with the wall behind: ask again with the depth's
        # cues (what stands in front = object, far surfaces / floor = not), with and without the box
        cp, cl = _lasso_cues(r, view, region)
        if cp:
            for bx in (box, None):
                mm, ss = sam_masks(img, cp + pts, cl + lab, box=bx, device=device, key=key)
                masks += list(mm)
                scores += list(ss)
    keep_pts = [p for p, l in zip(pts, lab) if l]
    if region is not None:
        # only what was circled (plus a small margin for a hand-drawn line that cuts the object's edge)
        pad = max(5, int(0.012 * max(img.shape[:2])))
        allowed = cv2.dilate(region.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0
        masks = [m & allowed for m in masks]
        ru = region.astype(np.uint8)
        line = (ru > 0) & (cv2.erode(ru, np.ones((3, 3), np.uint8)) == 0)
        line_band = cv2.dilate(line.astype(np.uint8), np.ones((4 * pad + 1, 4 * pad + 1), np.uint8)) > 0
        cy, cx = np.nonzero(region)
        keep_pts += [[float(np.median(cx)), float(np.median(cy))]] if len(cx) else []
    out = []
    for m, s in zip(masks, scores):
        m = clean_mask(m, keep_pts)
        if region is not None:
            m &= allowed
        info = _mask_info(r, view, m)
        o = {"mask": m, "score": float(s), "outline": _outline_score(r, view, m), **info}
        if region is not None:  # drawn around it: the object fills a good part of the circled area
            o["fill"] = float(m.sum()) / max(int(region.sum()), 1)
            # ... and lies inside the line: a background piece (wall, curtain, floor) runs up to the line and is
            # cut there, so a large share of its outline follows the drawn line
            mu = m.astype(np.uint8)
            edge = (mu > 0) & (cv2.erode(mu, np.ones((3, 3), np.uint8)) == 0)
            o["cut"] = float(line_band[edge].mean()) if edge.any() else 1.0
        out.append(o)
    # the whole object: a real object's outline is where the depth jumps to what is behind it (or where it
    # stands on the floor); a part's outline (a cushion) runs over a continuous surface. SAM's own
    # confidence breaks ties. Floor- or wall-like options are never the default.
    def rank(o):
        if o["floor"] >= 0.25 or o["wall"] >= 0.35 or not o["mask"].any():
            return -1.0
        sc = o["outline"] ** 2 * (0.35 + o["score"])
        if "fill" in o:
            sc *= min(1.0, o["fill"] / 0.15) ** 0.5 * (1.0 - o["cut"]) ** 2
        return sc

    if len(out) > 3:  # several prompt sets: the best candidate and its nearest finer / coarser alternatives
        uniq = []
        for o in sorted(out, key=rank, reverse=True):
            if all(_iou(o["mask"], u["mask"]) < 0.92 for u in uniq):
                uniq.append(o)
        top = uniq[0]
        area = lambda o: int(o["mask"].sum())  # noqa: E731
        finer = [o for o in uniq[1:] if area(o) < area(top)]
        coarser = [o for o in uniq[1:] if area(o) >= area(top)]
        out = sorted(([max(finer, key=rank)] if finer else []) + [top] + ([max(coarser, key=rank)] if coarser else []), key=area)
        scores = [o["score"] for o in out]
    best, bs = int(np.argmax(scores)), -1.0
    for k, o in enumerate(out):
        sc = rank(o)
        if sc > bs:
            best, bs = k, sc
    return {"options": out, "best": best, "mode": sp["mode"] if sp else "click"}


def _outline_score(r: RoomData, i: int, m: np.ndarray) -> float:
    """Share of the mask's outline that is a real object border: depth jumps behind it, floor contact,
    or the photo's edge."""
    W, H = r.size(i)
    md = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    if not md.any():
        return 0.0
    d = r.depth(i)
    edge = (md > 0) & (cv2.erode(md, np.ones((3, 3), np.uint8)) == 0)
    outside = cv2.dilate(md, np.ones((9, 9), np.uint8)) - md
    dmax = cv2.dilate(np.where(outside > 0, d, 0).astype(np.float32), np.ones((9, 9), np.uint8))
    v, u = np.nonzero(edge)
    z = d[v, u]
    good = (dmax[v, u] > z * 1.08) & (z > 0)
    X, vv, uu = r.backproject(i, edge)
    fl = np.zeros(edge.shape, bool)
    fl[vv, uu] = X[:, 1] < 0.10
    good |= fl[v, u] | (v <= 1) | (u <= 1) | (v >= H - 2) | (u >= W - 2)
    return float(good.mean())


def _mask_info(r: RoomData, view: int, m: np.ndarray) -> dict:
    W, H = r.size(view)
    md = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    md = cv2.erode(md.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    X, _, _ = r.backproject(view, md)
    if len(X) < 10:
        return {"size_cm": None, "floor": 1.0, "wall": 0.0, "points": len(X)}
    floor = float((X[:, 1] < FLOOR_Y).mean())
    wall = float(r.near_wall(X, 0.06).mean())
    Y = X[X[:, 1] >= FLOOR_Y]
    if len(Y) < 10:
        return {"size_cm": None, "floor": floor, "wall": wall, "points": len(X)}
    lo, hi = np.percentile(Y, 2, 0), np.percentile(Y, 98, 0)
    size = [round(float(hi[0] - lo[0]) * 100), round(float(hi[1]) * 100), round(float(hi[2] - lo[2]) * 100)]
    return {"size_cm": size, "floor": floor, "wall": wall, "points": len(X)}


# ------------------------------------------------------------------ removal

def _seeds(r: RoomData, view: int, mask: np.ndarray) -> np.ndarray:
    W, H = r.size(view)
    md = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
    md = cv2.erode(md.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # no edge pixels (flying depth)
    from .photoroom import depth_edges

    md &= ~depth_edges(r.depth(view), 0.04, 2)
    X, _, _ = r.backproject(view, md)
    return X[(X[:, 1] > FLOOR_Y) & ~r.near_wall(X, 0.04)]


def _candidates(r: RoomData, view: int, mask: np.ndarray, seeds: np.ndarray, occ: np.ndarray):
    """Solid voxels around the seeds that project into the mask and lie behind its visible surface."""
    lo = seeds.min(0) - [0.5, 0, 0.5]
    hi = seeds.max(0) + [0.5, 0.15, 0.5]
    a = np.clip(np.floor((lo - r.origin) / r.vox).astype(int), 0, r.dims - 1)
    b = np.clip(np.floor((hi - r.origin) / r.vox).astype(int), 0, r.dims - 1)
    a[1] = max(a[1], int(np.ceil((FLOOR_Y - r.origin[1]) / r.vox)))
    sub = occ[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1]
    ijk = np.argwhere(sub) + a
    C = r.centers(ijk)
    keep = ~r.near_wall(C)
    ijk, C = ijk[keep], C[keep]
    # thickness: an object is about as deep as it is wide (seen from the front), never deeper than MAX_THICK
    ext = np.percentile(seeds[:, [0, 2]], 98, 0) - np.percentile(seeds[:, [0, 2]], 2, 0)
    thick = float(np.clip(np.hypot(*ext), 0.35, MAX_THICK))
    W, H = r.size(view)
    md = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    md = cv2.dilate(md, np.ones((5, 5), np.uint8)) > 0
    u, v, z, ok = r.project(view, C)
    d = r.depth(view)
    inm = np.zeros(len(C), bool)
    inm[ok] = md[v[ok], u[ok]]
    dd = np.zeros(len(C), np.float32)
    dd[ok] = d[v[ok], u[ok]]
    behind = (dd <= 0.05) | ((z >= dd - 0.1) & (z <= dd + thick))
    sel = inm & behind
    # voxels touching the visible surface: certainly the object (prompts for the other photos)
    from scipy.spatial import cKDTree

    near = np.zeros(len(C), bool)
    if sel.any():
        dist, _ = cKDTree(seeds).query(C[sel], k=1, distance_upper_bound=r.vox * 1.5)
        near[np.nonzero(sel)[0]] = np.isfinite(dist)
    return ijk[sel], C[sel], near[sel]


def _disc_mask(r: RoomData, i: int, C: np.ndarray, res: str = "photo") -> np.ndarray:
    """Silhouette of voxel centres in photo i (each voxel a disc of its projected size)."""
    W, H = r.size(i, res)
    u, v, z, ok = r.project(i, C, res)
    fx = r.intr(i, res)[0]
    m = np.zeros((H, W), np.uint8)
    for uu, vv, zz in zip(u[ok], v[ok], z[ok]):
        cv2.circle(m, (int(uu), int(vv)), max(1, int(fx * r.vox * 0.62 / zz)), 1, -1)
    return m > 0


def _visible(r: RoomData, i: int, C: np.ndarray) -> np.ndarray:
    u, v, z, ok = r.project(i, C)
    d = r.depth(i)
    vis = np.zeros(len(C), bool)
    dd = d[v[ok], u[ok]]
    vis[ok] = (dd > 0.05) & (np.abs(dd - z[ok]) < np.maximum(VIS_TOL, 0.03 * z[ok]))
    return vis


def _fps(P: np.ndarray, k: int) -> np.ndarray:
    """k far-apart points of P (farthest point sampling)."""
    if len(P) <= k:
        return P
    c = P.mean(0)
    idx = [int(np.argmin(((P - c) ** 2).sum(1)))]
    dist = ((P - P[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(dist)))
        dist = np.minimum(dist, ((P - P[idx[-1]]) ** 2).sum(1))
    return P[idx]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _ring(r: RoomData, view: int, mask: np.ndarray) -> np.ndarray:
    """3D points just outside the selection in the clicked photo: surfaces that are certainly NOT the
    object (the wall behind it, the speaker stand next to it, the floor) -> negative prompts elsewhere."""
    W, H = r.size(view)
    md = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    outer = cv2.dilate(md, np.ones((25, 25), np.uint8)) > 0
    inner = cv2.dilate(md, np.ones((9, 9), np.uint8)) > 0
    from .photoroom import depth_edges

    ring = outer & ~inner & ~depth_edges(r.depth(view), 0.04, 2)
    X, _, _ = r.backproject(view, ring)
    return X


def _surface_visible(r: RoomData, i: int, X: np.ndarray):
    """Which 3D surface points photo i sees (depth agreement) -> mask, photo pixel coords."""
    u, v, z, ok = r.project(i, X)
    d = r.depth(i)
    vis = np.zeros(len(X), bool)
    dd = d[v[ok], u[ok]]
    vis[ok] = (dd > 0.05) & (np.abs(dd - z[ok]) < np.maximum(0.05, 0.02 * z[ok]))
    up, vp, _, okp = r.project(i, X, "photo")
    vis &= okp
    return vis, np.stack([up, vp], 1)


def _view_mask(r: RoomData, i: int, seeds: np.ndarray, ring: np.ndarray, log) -> np.ndarray | None:
    """The object's mask in another photo (None when that photo does not see it).

    Positive prompts: the object's own surface points that this photo sees; negative prompts: the
    surfaces around it (from the clicked photo) that this photo sees. Of SAM's three masks the one that
    holds the object's points and none of the neighbours wins."""
    vis, P = _surface_visible(r, i, seeds)
    nvis = int(vis.sum())
    if nvis < max(25, 0.05 * len(seeds)):
        return None
    pos = P[vis]
    nvis_r, PN = _surface_visible(r, i, ring) if len(ring) else (np.zeros(0, bool), np.zeros((0, 2), int))
    neg = PN[nvis_r]
    H, W = r.size(i, "photo")[::-1]
    # a negative point that lands on the object's own visible pixels would be a contradiction: drop it
    if len(neg):
        objpix = np.zeros((H, W), np.uint8)
        objpix[pos[:, 1], pos[:, 0]] = 1
        objpix = cv2.dilate(objpix, np.ones((15, 15), np.uint8)) > 0
        neg = neg[~objpix[neg[:, 1], neg[:, 0]]]
    pp = _fps(pos.astype(float), 5)
    nn = _fps(neg.astype(float), 8) if len(neg) else np.zeros((0, 2))
    masks, scores = sam_masks(r.img(i), pp.tolist() + nn.tolist(), [1] * len(pp) + [0] * len(nn))
    best, bk = None, -1.0
    for m, sc in zip(masks, scores):
        rec = m[pos[:, 1], pos[:, 0]].mean()
        negin = m[neg[:, 1], neg[:, 0]].mean() if len(neg) else 0.0
        if rec >= 0.7 and negin <= 0.08 and sc > bk:
            best, bk = m, float(sc)
    if best is None:
        log(f"[edit]   photo {i}: no clean mask (object seen by {nvis} points), geometry only")
        return None
    # whatever SAM calls a separate thing (the teddy on the armchair) but is the selected surface seen
    # again from here belongs to the removal too
    surf = np.zeros((H, W), np.uint8)
    surf[pos[:, 1], pos[:, 0]] = 1
    surf = cv2.morphologyEx(cv2.dilate(surf, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    log(f"[edit]   photo {i}: object seen ({nvis} points), mask score {bk:.2f}")
    return clean_mask(best | surf)


def _carve(r: RoomData, C: np.ndarray, masks: dict[int, np.ndarray]) -> np.ndarray:
    """Visual hull with evidence.

    - a photo that sees a voxel's spot (or through it) outside the object's mask removes it outright;
    - a voxel hidden behind something else counts *against* (the inside of the subwoofer standing next to
      the PC case), one inside the object's mask counts *for*; it stays only with more for than against."""
    keep = np.ones(len(C), bool)
    pro = np.zeros(len(C), np.int32)
    con = np.zeros(len(C), np.int32)
    for i, m in masks.items():
        W, H = r.size(i)
        md0 = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        md = cv2.dilate(md0, np.ones((5, 5), np.uint8)) > 0
        core = cv2.erode(md0, np.ones((3, 3), np.uint8)) > 0
        u, v, z, ok = r.project(i, C)
        d = r.depth(i)
        dd = np.zeros(len(C), np.float32)
        dd[ok] = d[v[ok], u[ok]]
        inside = np.zeros(len(C), bool)
        inside[ok] = md[v[ok], u[ok]]
        incore = np.zeros(len(C), bool)
        incore[ok] = core[v[ok], u[ok]]
        valid = ok & (dd > 0.05)
        sees = valid & (dd >= z - CARVE_MARGIN)
        keep &= ~(sees & ~inside)
        pro += valid & incore
        con += valid & ~inside & (dd < z - CARVE_MARGIN)
    return keep & (pro > con)


def _components(ijk: np.ndarray, near: np.ndarray, dims) -> np.ndarray:
    """Keep the 26-connected parts that touch the visible surface."""
    from scipy import ndimage

    if not len(ijk):
        return np.zeros(0, bool)
    lo = ijk.min(0)
    g = np.zeros(tuple(ijk.max(0) - lo + 1), bool)
    g[tuple((ijk - lo).T)] = True
    lab, n = ndimage.label(g, np.ones((3, 3, 3)))
    l = lab[tuple((ijk - lo).T)]
    good = np.unique(l[near])
    return np.isin(l, good[good > 0])


def _prune(V: np.ndarray, min_nb: int = 4, it: int = 2) -> np.ndarray:
    """Drop stray voxels (few neighbours) that hang on the object by a thread."""
    from scipy import ndimage

    for _ in range(it):
        if len(V) < 8:
            return V
        lo = V.min(0) - 1
        g = np.zeros(tuple(V.max(0) - lo + 2), np.int32)
        g[tuple((V - lo).T)] = 1
        nb = ndimage.convolve(g, np.ones((3, 3, 3), np.int32), mode="constant") - 1
        good = nb[tuple((V - lo).T)] >= min_nb
        if good.all():
            break
        V = V[good]
    return V


def _dilate_vox(ijk: np.ndarray, dims, it: int = 1) -> np.ndarray:
    from scipy import ndimage

    if not len(ijk):
        return ijk
    lo = np.maximum(ijk.min(0) - it, 0)
    hi = np.minimum(ijk.max(0) + it, np.array(dims) - 1)
    g = np.zeros(tuple(hi - lo + 1), bool)
    g[tuple((ijk - lo).T)] = True
    g = ndimage.binary_dilation(g, np.ones((3, 3, 3)), it)
    return np.argwhere(g) + lo


def _vset(ijk: np.ndarray, dims) -> np.ndarray:
    return (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]


def _removal_masks(r: RoomData, obj_masks: dict[int, np.ndarray], V: np.ndarray, view: int, log) -> dict[int, np.ndarray]:
    """Per photo (photo resolution): the object + whatever of it the masks missed (pixels whose 3D point
    is inside its volume) + its contact shadow on the floor around the footprint."""
    dims = r.dims
    vset = np.unique(_vset(V, dims))
    fp = np.zeros((dims[0], dims[2]), np.uint8)
    fp[V[:, 0], V[:, 2]] = 1
    n = max(1, int(round(SHADOW_M / r.vox)))
    fp = cv2.dilate(fp, np.ones((2 * n + 1, 2 * n + 1), np.uint8)) > 0
    out = {}
    for i in range(len(r.photos)):
        X, vv, uu = r.backproject(i)
        ijk, ok = r.vidx(X)
        geo = np.zeros(len(X), bool)
        if ok.any():
            ids = _vset(ijk[ok], dims)
            geo[np.nonzero(ok)[0]] = np.isin(ids, vset)
        shadow = np.zeros(len(X), bool)
        fl = ok & _floorish(r, i)[vv, uu]
        shadow[fl] = fp[ijk[fl, 0], ijk[fl, 2]]
        W, H = r.size(i)
        g = np.zeros((H, W), np.uint8)
        g[vv[geo], uu[geo]] = 1
        s = np.zeros((H, W), np.uint8)
        s[vv[shadow], uu[shadow]] = 1
        Wp, Hp = r.size(i, "photo")
        m = obj_masks.get(i)
        geo_area = int(g.sum())
        if m is None and geo_area < 40:  # this photo does not see the object
            continue
        full = cv2.resize(np.maximum(g, s), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
        if m is not None:
            if i != view:  # SAM may grab a neighbour: only where the object's volume can be
                sil = _disc_mask(r, i, r.centers(V))
                pad = max(9, int(0.04 * max(Wp, Hp))) | 1
                m = m & (cv2.dilate(sil.astype(np.uint8), np.ones((pad, pad), np.uint8)) > 0)
            full |= m
        k = max(5, int(round(Wp / 260)) | 1)
        full = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        full = cv2.dilate(full, np.ones((k, k), np.uint8)) > 0
        out[i] = full
    log(f"[edit] the object is seen in {len(out)} of {len(r.photos)} photos")
    return out


PLANES = ("floor", "x-", "x+", "z-", "z+")  # kind 1..5; 6 = something else (solid space); 0 = untouched


def _new_depth(r: RoomData, i: int, R: np.ndarray, occ: np.ndarray, Vset: np.ndarray):
    """Depth behind the removed object: march each ray through the solid space without the object;
    the floor and the walls are planes (the floor is not in the solid space; a wall's voxels snap to
    its plane). -> depth map, kind map (what the ray hit, see PLANES)."""
    d = r.depth(i).copy()
    W, H = r.size(i)
    kind = np.zeros((H, W), np.uint8)
    Rd = cv2.resize(R.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    v, u = np.nonzero(Rd)
    if not len(v):
        return d, kind
    o, dirs = r.rays(i, u, v)
    z0 = d[v, u]
    # floor pixels outside the object (the shadow ring) keep their real depth
    P0 = o + dirs * z0[:, None]
    ijk0, ok0 = r.vidx(P0)
    in_obj = np.zeros(len(v), bool)
    if ok0.any():
        ids = _vset(ijk0[ok0], r.dims)
        in_obj[np.nonzero(ok0)[0]] = np.isin(ids, Vset)
    redo = (z0 <= 0.05) | in_obj | ~_floorish(r, i)[v, u]
    idx = np.nonzero(redo)[0]
    # planes: floor y = 0 and the four walls
    w = r.walls
    zp = np.full(len(idx), 15.0)
    kp = np.zeros(len(idx), np.uint8)
    dd = dirs[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        cand = [(r.floor_y - o[1]) / dd[:, 1], (w["x-"] - o[0]) / dd[:, 0], (w["x+"] - o[0]) / dd[:, 0],
                (w["z-"] - o[2]) / dd[:, 2], (w["z+"] - o[2]) / dd[:, 2]]
    for j, c in enumerate(cand):
        c = np.where(np.isfinite(c) & (c > 0.2), c, 15.0)
        kp = np.where(c < zp, j + 1, kp).astype(np.uint8)
        zp = np.minimum(zp, c)
    start = np.where(z0[idx] > 0.05, np.maximum(0.2, z0[idx] - 0.1), 0.2)
    zs = np.arange(0.0, 12.0, r.vox * 0.4, dtype=np.float32)
    hit = zp.copy()
    occ2 = occ  # object voxels are already cleared by the caller
    for a in range(0, len(idx), 4000):
        sl = slice(a, a + 4000)
        Z = start[sl, None] + zs[None, :]
        P = o + dd[sl, None, :] * Z[..., None]
        ijk = np.floor((P - r.origin) / r.vox).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < r.dims), -1)
        ijk = np.where(ok[..., None], ijk, 0)
        solid = ok & occ2[ijk[..., 0], ijk[..., 1], ijk[..., 2]] & (Z < zp[sl, None])
        first = np.where(solid.any(1), solid.argmax(1), -1)
        zz = np.where(first >= 0, Z[np.arange(len(first)), np.maximum(first, 0)], hit[sl])
        hit[sl] = np.minimum(hit[sl], zz)
    # a solid voxel within a few cm of the plane behind it is that wall: take the exact plane
    obj = hit < zp - 0.12 * np.linalg.norm(dd, axis=1)
    hit = np.where(obj, hit, zp)
    kk = np.where(obj, 6, kp).astype(np.uint8)
    nd = np.zeros_like(z0)
    nd[idx] = hit
    keep = ~redo
    nd[keep] = z0[keep]
    d[v, u] = np.where(nd < 14.0, nd, 0.0)
    kind[v[idx], u[idx]] = kk
    kind[v[keep], u[keep]] = 1  # the real floor of the shadow ring
    # smooth the object parts a little (voxel steps); planes are exact
    sm = cv2.medianBlur(d.astype(np.float32), 5)
    o6 = kind[v, u] == 6
    d[v[o6], u[o6]] = sm[v[o6], u[o6]]
    return d, kind


def _plane_axes(r: RoomData, k: int):
    """Plane kind -> (point on it, in-plane axis a, in-plane axis b, normal)."""
    w = r.walls
    if k == 1:
        return np.array([0.0, r.floor_y, 0.0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    # walls: grid rows run downwards (b = -y) so LaMa sees them upright, as in a photo
    if k in (2, 3):
        x = w["x-"] if k == 2 else w["x+"]
        return np.array([x, 0.0, 0.0]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), np.array([1.0, 0, 0])
    z = w["z-"] if k == 4 else w["z+"]
    return np.array([0.0, 0.0, z]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])


def _sample(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _sample_pts(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Bilinear colours at N arbitrary points (remap needs < 32767 rows: lay the points out in rows)."""
    n = len(mx)
    w = 1024
    pad = (-n) % w
    X = np.concatenate([mx, np.zeros(pad)]).astype(np.float32).reshape(-1, w)
    Y = np.concatenate([my, np.zeros(pad)]).astype(np.float32).reshape(-1, w)
    return cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).reshape(-1, img.shape[2])[:n]


class PlaneMosaic:
    """One rectified image per plane (floor / wall) for one removal, shared by every photo: real pixels
    from all photos (exposure-matched) where any photo saw that spot, one fill where none did. Every
    photo then samples the same mosaic -> the floor under the removed armchair looks the same from
    every side, and LaMa only paints what was truly never seen."""

    def __init__(self, r: RoomData, k: int, holes: dict[int, np.ndarray], removal: dict[int, np.ndarray],
                 ref: int, log):
        self.r, self.k = r, k
        self.P0, self.ea, self.eb, self.n = _plane_axes(r, k)
        self.ok = False
        A, B = [], []
        self.pix = {}
        for i, h in holes.items():
            v, u, Ai, Bi = self._coords(i, h)
            if len(v):
                self.pix[i] = (v, u, Ai, Bi)
                A.append(Ai)
                B.append(Bi)
        if not A:
            return
        A, B = np.concatenate(A), np.concatenate(B)
        ext = max(np.ptp(A), np.ptp(B), 0.2)
        m = max(0.4, 0.5 * ext)
        a0, a1, b0, b1 = A.min() - m, A.max() + m, B.min() - m, B.max() + m
        w = r.walls
        top = r.meta["room"]["bounds_max"][1] + 0.1
        if k == 1:
            a0, a1, b0, b1 = max(a0, w["x-"]), min(a1, w["x+"]), max(b0, w["z-"]), min(b1, w["z+"])
        elif k in (2, 3):
            a0, a1, b0, b1 = max(a0, w["z-"]), min(a1, w["z+"]), max(b0, -top), min(b1, -r.floor_y)
        else:
            a0, a1, b0, b1 = max(a0, w["x-"]), min(a1, w["x+"]), max(b0, -top), min(b1, -r.floor_y)
        if a1 - a0 < 0.05 or b1 - b0 < 0.05:
            return
        res = float(np.clip(max(a1 - a0, b1 - b0) / 1100, 0.003, 0.012))
        self.a0, self.b0, self.res = a0, b0, res
        Wg, Hg = int(np.ceil((a1 - a0) / res)), int(np.ceil((b1 - b0) / res))
        self.shape = (Hg, Wg)
        ga, gb = np.meshgrid(a0 + (np.arange(Wg) + 0.5) * res, b0 + (np.arange(Hg) + 0.5) * res)
        self.G = (self.P0 + ga[..., None] * self.ea + gb[..., None] * self.eb).reshape(-1, 3)
        hole = np.zeros(self.shape, np.uint8)
        for v, u, Ai, Bi in self.pix.values():
            gi = np.clip(((Bi - b0) / res).astype(int), 0, Hg - 1)
            gj = np.clip(((Ai - a0) / res).astype(int), 0, Wg - 1)
            hole[gi, gj] = 1
        hole = cv2.morphologyEx(hole, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        # mosaic: the clicked photo sets the exposure, the others are matched to what is already there
        grid = np.zeros(self.shape + (3,), np.float32)
        have = np.zeros(self.shape, bool)
        best = np.zeros(self.shape, np.float32)
        real = np.zeros(self.shape, bool)
        order = [ref] + sorted((j for j in range(len(r.photos)) if j != ref),
                               key=lambda j: np.linalg.norm(r.c2w(j)[:3, 3] - r.c2w(ref)[:3, 3]))
        used = 0
        for j in order:
            col, vis, cos = self._look(j, removal.get(j))
            if vis.sum() < 50:
                continue
            both = have & vis
            g = np.ones(3, np.float32)
            if have.any():
                if both.sum() < 150:
                    continue  # nothing to match colours with: a seam would be worse than a fill
                g = np.clip(np.median(grid[both] + 4, 0) / np.median(col[both].astype(np.float32) + 4, 0), 0.6, 1.6)
            take = vis & (cos > best + 0.05)
            grid[take] = np.clip(col[take].astype(np.float32) * g, 0, 255)
            best[take] = cos[take]
            real |= take & hole
            have |= take
            used += 1
        grid = grid.astype(np.uint8)
        unknown = ~have
        need = unknown & (cv2.dilate(hole.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
        if unknown.any():
            from .completion import _pushpull

            far = unknown & ~need
            if far.any() and have.any():
                # context LaMa reads but does not paint: the colour of the nearest real cell (local wood
                # stays wood; an average over the room would pull the rug's grey under the armchair)
                _, lab = cv2.distanceTransformWithLabels((~have).astype(np.uint8), cv2.DIST_L2, 5,
                                                         labelType=cv2.DIST_LABEL_PIXEL)
                ky, kx = np.nonzero(have & (lab > 0))
                lut = np.zeros((lab.max() + 1, 3), np.uint8)
                lut[lab[ky, kx]] = grid[ky, kx]
                near = cv2.GaussianBlur(lut[lab], (0, 0), 3)
                grid[far] = near[far]
            if need.any():
                dbg0 = __import__("os").environ.get("ODA3D_EDIT_DEBUG")
                if dbg0:
                    cv2.imwrite(f"{dbg0}/pre_{k}.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
                    np.save(f"{dbg0}/need_{k}.npy", need)
                real_have, painted = have, need
                if os.environ.get("ODA3D_FILL", "moebius") != "lama":
                    grid, have, need = self._view_fill(grid, have, need, holes, removal, log)
                if need.any():
                    grid = _photo_fill(grid, need, log, big=True)
                # the photo fill takes its colours from whatever surrounds the hole in that view (a curtain
                # greys the floor): give every painted cell the colour statistics of the real plane around it
                grid = self._color_match(grid, painted, real_have)
        self.grid, self.have = grid, have
        self.ok = True
        log(f"[edit] {PLANES[k - 1]}: {hole.sum()} cells under the object, {real.sum() / max(1, hole.sum()):.0%} seen "
            f"by some photo ({used} photos), the rest painted")
        dbg = __import__("os").environ.get("ODA3D_EDIT_DEBUG")
        if dbg:
            g2 = grid.copy()
            g2[need] = (g2[need] * 0.6 + np.array([90, 0, 90])).clip(0, 255).astype(np.uint8)
            cv2.imwrite(f"{dbg}/mosaic_{k}.jpg", cv2.cvtColor(g2, cv2.COLOR_RGB2BGR))

    def _view_fill(self, grid, have, need, holes, removal, log, max_views: int = 3):
        """Never-seen cells painted in a real photo, then written back onto the plane.

        A diffusion inpainter given the rectified plane (a top-down floor) invents windows and rooms: it was
        trained on perspective photos. So the photo that sees most of the unseen area (frontally enough) is
        filled instead: its hole pixels first get the mosaic's real cells, Moebius paints the rest in the
        photo's own perspective, and those pixels go back into the mosaic, which every photo then samples
        (one consistent fill for all views). Up to max_views photos for parts one view cannot see; LaMa
        keeps what is left (a sliver no photo frames)."""
        r = self.r
        Hg, Wg = self.shape
        flat = np.nonzero(need.ravel())[0]
        G = self.G[flat]
        todo = np.ones(len(flat), bool)
        tried = set()
        for _ in range(max_views):
            best, bj = 0.0, None
            for j, h in holes.items():
                if j in tried:
                    continue
                u, v, z, ok = r.project(j, G, "photo")
                ok &= todo
                ok[ok] = h[v[ok], u[ok]]
                ray = G[ok] - r.c2w(j)[:3, 3]
                cos = np.abs(ray @ self.n) / (np.linalg.norm(ray, axis=1) + 1e-9)
                sc = float((cos > 0.3).sum() * np.clip(cos, 0, 1).mean()) if len(cos) else 0.0
                if sc > best:
                    best, bj = sc, j
            if bj is None or best < max(200, 0.05 * todo.sum()):
                break
            tried.add(bj)
            self.grid, self.have, self.ok = grid, have, True  # paint() reads them
            img = r.img(bj)
            R = removal.get(bj, holes[bj])
            painted, known = self._paint_known(bj, img, R)
            hole = R & ~known
            if hole.sum() < 30:
                continue
            filled = _photo_fill(painted, hole, log)
            dbg = os.environ.get("ODA3D_EDIT_DEBUG")
            if dbg:
                hv = painted.copy()
                hv[hole] = (255, 0, 255)
                cv2.imwrite(f"{dbg}/vf_{self.k}_{bj}.jpg", cv2.cvtColor(np.hstack([hv, filled]), cv2.COLOR_RGB2BGR))
            u, v, z, ok = r.project(bj, G, "photo")
            ok &= todo
            ok[ok] = holes[bj][v[ok], u[ok]]
            idx = np.nonzero(ok)[0]
            col = _sample_pts(filled, u[idx].astype(np.float32), v[idx].astype(np.float32)).astype(np.float32)
            c, vis, _ = self._look(bj, R)  # photo bj -> mosaic exposure
            both = vis & have
            if both.sum() > 150:
                col *= np.clip(np.median(grid[both].astype(np.float32) + 4, 0)
                               / np.median(c[both].astype(np.float32) + 4, 0), 0.6, 1.6)
            gy, gx = np.unravel_index(flat[idx], (Hg, Wg))
            grid = grid.copy()
            grid[gy, gx] = np.clip(col, 0, 255).astype(np.uint8)
            got = np.zeros((Hg, Wg), bool)
            got[gy, gx] = True
            got = cv2.morphologyEx(got.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            # closing fills single-cell gaps between projected pixels (photo coarser than the grid)
            gap = got & need & ~np.isin(np.arange(Hg * Wg), flat[idx]).reshape(Hg, Wg)
            if gap.any():
                grid[gap] = cv2.medianBlur(grid, 3)[gap]
            have = have | got
            todo[idx] = False
            need = need & ~got
            log(f"[edit] {PLANES[self.k - 1]}: {len(idx)} never-seen cells painted in photo {bj} (Moebius)")
        return grid, have, need

    def _paint_known(self, i: int, img: np.ndarray, R: np.ndarray):
        """Photo i with its hole pixels on this plane taken from the mosaic's known cells."""
        known = np.zeros(img.shape[:2], bool)
        if i not in self.pix:
            return img.copy(), known
        v, u, A, B = self.pix[i]
        gx = np.clip(((A - self.a0) / self.res).astype(int), 0, self.shape[1] - 1)
        gy = np.clip(((B - self.b0) / self.res).astype(int), 0, self.shape[0] - 1)
        k = self.have[gy, gx]
        out, _ = self.paint(i, img, R)
        res = img.copy()
        res[v[k], u[k]] = out[v[k], u[k]]
        known[v[k], u[k]] = True
        return res, known

    @staticmethod
    def _color_match(grid: np.ndarray, need: np.ndarray, have: np.ndarray) -> np.ndarray:
        """LaMa drains colour and contrast from big holes: give the painted cells the colour statistics
        (Lab mean / spread) of the real surface right around them (Reinhard et al. colour transfer)."""
        ring = have & ~need & (cv2.dilate(need.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0)
        if ring.sum() < 300 or need.sum() < 300:
            return grid
        lab = cv2.cvtColor(grid, cv2.COLOR_RGB2LAB).astype(np.float32)
        src, ref = lab[need], lab[ring]
        mu_s, sd_s = src.mean(0), src.std(0) + 1e-3
        mu_r, sd_r = ref.mean(0), ref.std(0) + 1e-3
        k = np.clip(sd_r / sd_s, 0.6, 1.8)
        out = lab.copy()
        out[need] = (src - mu_s) * k + mu_r
        rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        a = cv2.GaussianBlur(need.astype(np.float32), (0, 0), 4)[..., None]
        return np.clip(rgb * a + grid * (1 - a), 0, 255).astype(np.uint8)

    def _coords(self, i: int, h: np.ndarray):
        v, u = np.nonzero(h)
        if not len(v):
            return v, u, np.zeros(0), np.zeros(0)
        o, dirs = self.r.rays(i, u, v, "photo")
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((self.P0 - o) @ self.n) / (dirs @ self.n)
        ok = np.isfinite(t) & (t > 0.2)
        P = o + dirs[ok] * t[ok, None]
        return v[ok], u[ok], (P - self.P0) @ self.ea, (P - self.P0) @ self.eb

    def _look(self, j: int, rem):
        """Cells photo j sees on this plane (outside its own removal) -> colours, mask, cos(view angle)."""
        r, G = self.r, self.G
        Hg, Wg = self.shape
        uu, vv, zz, okk = r.project(j, G, "photo")
        Wd, Hd = r.size(j)
        Wpj, Hpj = r.size(j, "photo")
        ds = np.zeros(len(G), np.float32)
        dv, du = np.minimum(vv[okk] * Hd // Hpj, Hd - 1), np.minimum(uu[okk] * Wd // Wpj, Wd - 1)
        ds[okk] = r.depth(j)[dv, du]
        facing = np.zeros(len(G), bool)
        facing[okk] = np.abs(r.normals(j)[dv, du] @ self.n) > 0.75  # a curtain hem is not floor
        vis = okk & facing & (ds > 0.05) & (np.abs(ds - zz) < np.maximum(0.05, 0.03 * zz))
        if rem is not None:
            vis[okk] &= ~rem[vv[okk], uu[okk]]
        ray = G - r.c2w(j)[:3, 3]
        cos = np.abs(ray @ self.n) / (np.linalg.norm(ray, axis=1) + 1e-9)
        vis &= cos > 0.2  # grazing views smear a plane
        c2w = r.c2w(j)
        Pc = (G - c2w[:3, 3]) @ c2w[:3, :3]
        fx, fy, cx, cy = r.intr(j, "photo")
        zc = np.where(Pc[:, 2] > 1e-3, Pc[:, 2], 1e-3)
        mx = (Pc[:, 0] / zc * fx + cx - 0.5).reshape(Hg, Wg)
        my = (Pc[:, 1] / zc * fy + cy - 0.5).reshape(Hg, Wg)
        col = _sample(r.img(j), mx, my)
        return col, vis.reshape(Hg, Wg), cos.reshape(Hg, Wg)

    def paint(self, i: int, img: np.ndarray, removal_i: np.ndarray):
        """Photo i's hole pixels on this plane from the mosaic, in photo i's own exposure."""
        filled = np.zeros(img.shape[:2], bool)
        if not self.ok or i not in self.pix:
            return img, filled
        v, u, A, B = self.pix[i]
        mx = (A - self.a0) / self.res - 0.5
        my = (B - self.b0) / self.res - 0.5
        col = _sample_pts(self.grid, mx, my).astype(np.float32)
        c, vis, _ = self._look(i, removal_i)
        both = vis & self.have
        if both.sum() > 150:
            g = np.clip(np.median(c[both].astype(np.float32) + 4, 0) / np.median(self.grid[both].astype(np.float32) + 4, 0), 0.6, 1.6)
            col *= g
        out = img.copy()
        out[v, u] = np.clip(col, 0, 255).astype(np.uint8)
        filled[v, u] = True
        return out, filled


def _fill(r: RoomData, i: int, R: np.ndarray, kind: np.ndarray, mosaics: dict) -> np.ndarray:
    """Planes from their shared mosaics, everything else by LaMa in the photo."""
    img = r.img(i).copy()
    done = np.zeros_like(R)
    for k, mo in mosaics.items():
        img, f = mo.paint(i, img, R)
        done |= f
    # safety net: pixels the mosaics left (near) black or far brighter than the photo around the hole
    # (a glossy floor's reflection carried over from another view) are painted in this photo instead
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ring = (cv2.dilate(R.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~R
    if ring.sum() > 100:
        lo, hi = np.percentile(lum[ring], 2), np.percentile(lum[ring], 99.5)
        bad = done & ((lum < min(14.0, lo * 0.6)) | (lum > max(hi * 1.15, hi + 25)))
        bad = cv2.morphologyEx(bad.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        done &= ~bad
    rest = R & ~done
    if rest.any():
        img = _photo_fill(img, rest)
    return img


def _photo_fill(img: np.ndarray, hole: np.ndarray, log=print, big: bool | None = None) -> np.ndarray:
    """What the plane mosaics did not cover: Moebius (removal-trained diffusion, ~7 dB closer to hidden real
    surfaces than LaMa here, see moebius.py), LaMa when it cannot run. ODA3D_FILL=lama keeps LaMa only."""
    if os.environ.get("ODA3D_FILL", "moebius") != "lama":
        try:
            return _moebius_fill(img, hole, log, big)
        except Exception as exc:  # no network on first use, out of GPU memory, ...
            log(f"[edit] Moebius kullanılamadı ({str(exc)[:120]}), LaMa ile dolduruluyor")
    return _lama_fill(img, hole)


BIG_HOLE = 0.015   # share of the photo above which a hole is "big" (an armchair, not a slipper)
REFINE = 0.65      # Moebius strength over a LaMa base for big holes


def _moebius_fill(img: np.ndarray, hole: np.ndarray, log=print, big: bool | None = None) -> np.ndarray:
    """Moebius on a crop around the hole: it works at 512 px, so the crop keeps half the hole size as context
    on each side (the hole stays large in its view) instead of LaMa's wide window.

    Small holes: Moebius from pure noise (strength 1), the sharpest and closest to the hidden real surface.
    Big holes (> BIG_HOLE of the photo, or big=True): from pure noise it invents things to put there (clothes,
    a cabinet, debris where an armchair stood); LaMa first lays down the calm continuation of floor and wall,
    then Moebius re-draws it at strength 0.65 (SDEdit, Meng et al. 2022): real texture and light, the LaMa
    layout kept. Measured on hidden real patches: LaMa 25.7/22.6/23.6 dB, this 31.9/27.8/29.7 dB, pure
    Moebius 33.2/28.7/30.0 dB, but no invented objects on big holes or on rectified plane textures."""
    from . import moebius

    if not hole.any():
        return img
    if big is None:
        big = hole.sum() > BIG_HOLE * hole.size
    ys, xs = np.nonzero(hole)
    H, W = hole.shape
    m = int(max(64, 0.5 * max(np.ptp(ys) + 1, np.ptp(xs) + 1)))
    y0, y1 = max(0, ys.min() - m), min(H, ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(W, xs.max() + m + 1)
    crop, hc = img[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    if big:
        base = _lama_fill(crop, hc)
        res = moebius.inpaint(base, hc, steps=20, strength=REFINE, log=log)  # 20 x 0.65 = 13 denoising steps
    else:
        res = moebius.inpaint(crop, hc, log=log)
    out = img.copy()
    out[y0:y1, x0:x1] = res
    return out


def _lama_fill(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """LaMa on a crop around the hole (enough context, native resolution)."""
    from .completion import inpaint

    if not hole.any():
        return img
    ys, xs = np.nonzero(hole)
    H, W = hole.shape
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    m = int(max(96, 0.8 * max(h, w)))
    y0, y1 = max(0, ys.min() - m), min(H, ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(W, xs.max() + m + 1)
    out = img.copy()
    out[y0:y1, x0:x1] = inpaint(img[y0:y1, x0:x1], hole[y0:y1, x0:x1], tiles=True)
    return out


def _blend_edges(new: np.ndarray, old: np.ndarray, R: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Seams: multi-view pixels get a soft low-frequency correction towards their surroundings and the
    whole region is feathered into the original over a few pixels."""
    from .completion import _harmonize

    f = new.copy()
    if real.any():
        h = _harmonize(new, old, R, sigma=18)
        a = cv2.GaussianBlur(real.astype(np.float32), (0, 0), 3)[..., None] * 0.5  # half: keep the real look
        f = np.clip(new * (1 - a) + h * a, 0, 255).astype(np.uint8)
    e = cv2.GaussianBlur(R.astype(np.float32), (0, 0), 2.5)
    e = np.maximum(e, cv2.erode(R.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32))[..., None]
    return np.clip(f * e + old * (1 - e) + 0.5, 0, 255).astype(np.uint8)


def remove_object(room_dir: Path, view: int, points: list, labels: list, option: int | None = None,
                  log=print, stroke: list | None = None) -> dict:
    t0 = time.time()
    r = RoomData(room_dir)
    if "occupancy" not in r.meta:
        raise ValueError("Bu odada katı alan haritası yok; oda yeniden işlenmeli")
    occ = _load_occ(r)
    # 1. the mask in the clicked photo
    seg = segment(room_dir, view, points, labels, stroke=stroke)
    k = seg["best"] if option is None else int(np.clip(option, 0, len(seg["options"]) - 1))
    m0 = seg["options"][k]["mask"]
    log(f"[edit] selection in photo {view}: {m0.mean():.1%} of the photo, about {seg['options'][k]['size_cm']} cm")
    seeds = _seeds(r, view, m0)
    if len(seeds) < 20:
        raise ValueError("Seçilen yer zemin ya da duvar gibi görünüyor; kaldırılacak eşyaya tıkla")
    # 2. candidate volume, 3. masks in the other photos, 4. visual hull
    ijk, C, near = _candidates(r, view, m0, seeds, occ)
    log(f"[edit] candidate volume: {len(C)} voxels ({len(C) * r.vox ** 3 * 1000:.0f} L)")
    masks = {view: m0}
    ring = _ring(r, view, m0)
    for i in range(len(r.photos)):
        if i != view and len(C):
            m = _view_mask(r, i, seeds, ring, log)
            if m is not None:
                masks[i] = m
    if len(C):
        keep = _carve(r, C, masks)
        keep &= _components(ijk, near & keep, r.dims)
        V = _prune(ijk[keep])
    else:
        V = ijk
    log(f"[edit] object volume: {len(V)} voxels ({len(V) * r.vox ** 3 * 1000:.0f} L)")
    # 5. erase per photo
    removal = _removal_masks(r, masks, V, view, log) if len(V) else {i: cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 for i, m in masks.items()}
    dbg = __import__("os").environ.get("ODA3D_EDIT_DEBUG")
    if dbg:
        Path(dbg).mkdir(parents=True, exist_ok=True)
        for i, R in removal.items():
            vis = r.img(i).copy()
            if i in masks:
                vis[masks[i]] = (vis[masks[i]] * 0.5 + np.array([0, 0, 255]) * 0.5).astype(np.uint8)
            cnt, _ = cv2.findContours(R.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (255, 255, 0), 2)
            u, v, z, ok = r.project(i, r.centers(V), "photo")
            for uu, vv in zip(u[ok], v[ok]):
                cv2.circle(vis, (int(uu), int(vv)), 2, (255, 0, 0), -1)
            cv2.imwrite(f"{dbg}/v{i:02d}.jpg", cv2.cvtColor(cv2.resize(vis, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
    Vd = _dilate_vox(V, r.dims, 1) if len(V) else V
    # the object's voxels (and 1 voxel around, never walls) leave the solid space
    occ_new = occ.copy()
    if len(Vd):
        Cd = r.centers(Vd)
        Vd = Vd[~r.near_wall(Cd)]
        occ_new[Vd[:, 0], Vd[:, 1], Vd[:, 2]] = False
    Vset = np.unique(_vset(Vd, r.dims)) if len(Vd) else np.zeros(0, np.int64)
    eid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    ed = r.dir / "edits" / eid
    (ed / "photos").mkdir(parents=True)
    (ed / "depth").mkdir()
    prev = {}
    depths, kinds = {}, {}
    for i, R in sorted(removal.items()):
        depths[i], kinds[i] = _new_depth(r, i, R, occ_new, Vset)
    unload()  # SAM is done; the fills (LaMa, Moebius ~2 GB) need the GPU memory
    mosaics = {}
    for k in range(1, 6):
        holes = {}
        for i, R in removal.items():
            Hp, Wp = R.shape
            h = R & (cv2.resize(kinds[i], (Wp, Hp), interpolation=cv2.INTER_NEAREST) == k)
            if h.sum() >= 30:
                holes[i] = h
        if holes:
            mo = PlaneMosaic(r, k, holes, removal, view, log)
            if mo.ok:
                mosaics[k] = mo
    for i, R in sorted(removal.items()):
        dn, kind = depths[i], kinds[i]
        filled = _fill(r, i, R, kind, mosaics)
        unknown = np.zeros_like(R)
        if dbg:
            dv = filled.copy(); dv[unknown] = (255, 0, 255)
            cv2.imwrite(f"{dbg}/mv{i:02d}.jpg", cv2.cvtColor(cv2.resize(dv, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
            dz = np.clip(dn / 6 * 255, 0, 255).astype(np.uint8); d0 = np.clip(r.depth(i) / 6 * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(f"{dbg}/dz{i:02d}.png", np.hstack([d0, dz]))
            np.save(f"{dbg}/R{i:02d}.npy", R); np.save(f"{dbg}/U{i:02d}.npy", unknown); np.save(f"{dbg}/K{i:02d}.npy", kind)
            cv2.imwrite(f"{dbg}/F{i:02d}.png", cv2.cvtColor(filled, cv2.COLOR_RGB2BGR))
        out = _blend_edges(filled, r.img(i), R, np.zeros_like(R))
        p = r.photos[i]
        name = Path(p["file"]).name
        cv2.imwrite(str(ed / "photos" / name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
        np.round(np.clip(dn / p["depth_unit"], 0, 65535)).astype("<u2").tofile(ed / "depth" / Path(p["depth"]).name)
        prev[str(i)] = {"file": p["file"], "depth": p["depth"]}
    np.save(ed / "voxels.npy", V.astype(np.int16))
    np.save(ed / "mask.npy", np.packbits(m0))
    # 6. room: commit (originals kept once)
    _backup_originals(r)
    for i in removal:
        p = r.photos[i]
        p["file"] = f"edits/{eid}/photos/{Path(p['file']).name}"
        p["depth"] = f"edits/{eid}/depth/{Path(p['depth']).name}"
    size = None
    if len(V):
        Cv = r.centers(V)
        (_, _), (a, b), _ = cv2.minAreaRect(Cv[:, [0, 2]].astype(np.float32))
        w, dd = sorted([a + r.vox, b + r.vox], reverse=True)
        size = [round(w * 100), round(float(Cv[:, 1].max() + r.vox / 2) * 100), round(dd * 100)]
    rec = {"id": eid, "view": view, "points": points, "labels": labels, "stroke": stroke, "option": k, "created": time.time(),
           "voxels": int(len(V)), "size_cm": size, "photos": prev,
           "center": [round(float(x), 3) for x in r.centers(V).mean(0)] if len(V) else None}
    r.meta.setdefault("edits", []).append(rec)
    _apply_room(r)
    if "oda3d.moebius" in sys.modules:
        sys.modules["oda3d.moebius"].unload()
    log(f"[edit] removed in {time.time() - t0:.0f}s")
    return rec


# ------------------------------------------------------------------ room files

MESHES = ("mesh", "surface", "texture", "completion")


def _mesh_files(r: RoomData) -> list[str]:
    out = []
    for key in MESHES:
        e = r.meta.get(key)
        f = e.get("file") if isinstance(e, dict) else None
        if f and f.endswith(".glb") and (r.dir / f).exists():
            out.append(f)
    return out


def _backup_originals(r: RoomData) -> None:
    o = r.dir / "edits" / "orig"
    o.mkdir(parents=True, exist_ok=True)
    files = [r.meta["occupancy"]["file"], r.meta["occupancy"].get("floor_seen") or "", "preview.jpg"] + _mesh_files(r)
    for f in files:
        if f and (r.dir / f).exists() and not (o / f).exists():
            shutil.copy2(r.dir / f, o / f)


def _apply_room(r: RoomData) -> None:
    """Rebuild solid space, floor-seen map and meshes from the originals minus every active removal."""
    o = r.dir / "edits" / "orig"
    dims = r.dims
    occ = _load_occ(r, orig=True)
    fs_name = r.meta["occupancy"].get("floor_seen")
    fs = None
    if fs_name and ((o / fs_name).exists() or (r.dir / fs_name).exists()):
        src = o / fs_name if (o / fs_name).exists() else r.dir / fs_name
        fs = np.fromfile(src, np.uint8).reshape(dims[0], dims[2]).copy()
    allv = []
    for e in r.meta.get("edits", []):
        f = r.dir / "edits" / e["id"] / "voxels.npy"
        if f.exists():
            V = np.load(f).astype(np.int64)
            if len(V):
                allv.append(V)
    if allv:
        V = np.concatenate(allv)
        Vd = _dilate_vox(V, dims, 1)
        Vd = Vd[~r.near_wall(r.centers(Vd))]
        occ[Vd[:, 0], Vd[:, 1], Vd[:, 2]] = False
        if fs is not None:
            fs[V[:, 0], V[:, 2]] = 1
    occ.astype(np.uint8).tofile(r.dir / r.meta["occupancy"]["file"])
    if fs is not None:
        fs.tofile(r.dir / fs_name)
    r.meta["occupancy"]["solid_fraction"] = round(float(occ.mean()), 4)
    for f in _mesh_files(r):
        src = o / f if (o / f).exists() else None
        if src is None:
            continue
        if allv:
            _cut_mesh(src, r.dir / f, r, Vd)
        else:
            shutil.copy2(src, r.dir / f)
    _write_preview(r)
    tmp = r.dir / "room.json.tmp"
    tmp.write_text(json.dumps(r.meta, indent=2))
    tmp.replace(r.dir / "room.json")


def _cut_mesh(src: Path, dst: Path, r: RoomData, Vd: np.ndarray) -> None:
    """Drop the triangles whose centre lies in the removed volume."""
    import trimesh

    scene = trimesh.load(src, force="scene")
    vset = np.unique(_vset(Vd, r.dims))
    for name, g in list(scene.geometry.items()):
        if not isinstance(g, trimesh.Trimesh) or not len(g.faces):
            continue
        # scene graph transform of this geometry (room meshes are stored in room coordinates)
        nodes = scene.graph.geometry_nodes.get(name, [])
        T = scene.graph[nodes[0]][0] if nodes else np.eye(4)
        cen = trimesh.transform_points(g.triangles_center, T)
        ijk, ok = r.vidx(cen)
        drop = np.zeros(len(cen), bool)
        if ok.any():
            ids = _vset(ijk[ok], r.dims)
            drop[np.nonzero(ok)[0]] = np.isin(ids, vset)
        if drop.any():
            g.update_faces(~drop)
            g.remove_unreferenced_vertices()
    scene.export(dst)


def _write_preview(r: RoomData) -> None:
    """The room card shows photo 0 (the landing page); keep it in step with the edits."""
    try:
        p = r.photos[0]
        img = cv2.imread(str(r.dir / p["file"]))
        if img is None:
            return
        o = r.dir / "edits" / "orig" / "preview.jpg"
        if not r.meta.get("edits") and o.exists():
            shutil.copy2(o, r.dir / "preview.jpg")
            return
        if r.meta.get("edits"):
            h, w = img.shape[:2]
            s = 640 / max(h, w)
            cv2.imwrite(str(r.dir / "preview.jpg"), cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA))
    except Exception:
        pass


def undo(room_dir: Path, eid: str | None = None) -> dict:
    """Bring back the last removed object (or the given one, together with everything removed after it:
    later removals were painted over its photos)."""
    r = RoomData(room_dir)
    edits = r.meta.get("edits") or []
    if not edits:
        raise ValueError("Geri alınacak kaldırma yok")
    k = len(edits) - 1 if eid is None else next((j for j, e in enumerate(edits) if e["id"] == eid), None)
    if k is None:
        raise ValueError("Bilinmeyen kaldırma")
    undone = []
    for e in reversed(edits[k:]):
        for i, prev in e["photos"].items():
            r.photos[int(i)]["file"] = prev["file"]
            r.photos[int(i)]["depth"] = prev["depth"]
        undone.append(e["id"])
    r.meta["edits"] = edits[:k]
    _apply_room(r)
    trash = r.dir / "edits" / ".undone"
    trash.mkdir(parents=True, exist_ok=True)
    for i in undone:
        src = r.dir / "edits" / i
        if src.exists():
            shutil.move(str(src), str(trash / i))
    return {"undone": undone, "remaining": len(r.meta["edits"])}
