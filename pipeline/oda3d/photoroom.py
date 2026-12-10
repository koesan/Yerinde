"""Photo room: a few photos (or a short video) of a room -> package for the web viewer.

The viewer shows the *real photos* and places 3D products into them with correct
perspective, scale (meters) and occlusion. A coarse colored mesh of the room is
also produced for the overview / top view.

    from oda3d.photoroom import PhotoRoomConfig, build_photo_room
    info = build_photo_room(["a.jpg", "b.jpg", ...], "out/salon", PhotoRoomConfig(name="Salon"))

Output folder:
    room.json        cameras (room coordinates, meters), room size, warnings
    photos/NN.jpg    photos (long side cfg.photo_long_side)
    depth/NN.u16     raw little-endian uint16 depth in millimeters (for occlusion)
    room.glb         colored room mesh (overview, collider)
    preview.jpg      contact sheet of the photos with their depth maps
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".3gp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}


@dataclass
class PhotoRoomConfig:
    name: str = "Oda"
    max_photos: int = 30           # more photos -> slower (DA3 sees all views at once), fewer blind spots
    video_frames: int = 16         # candidate frames taken from a video (bad ones are dropped later)
    max_views: int = 30            # at most this many views are kept (viewer + 3D texture)
    max_pitch_deg: float = 45.0    # views looking further up/down are dropped (ceiling / feet shots)
    min_median_depth_m: float = 0.8  # close-ups (table top, a wall at arm's length) are dropped
    max_scale_dev: float = 0.2     # views whose own metric scale disagrees this much are dropped
    quality: str = "auto"          # DA3 any-view model: fast | balanced | best | auto (see da3.ANYVIEW)
    process_res: int = 0           # DA3 resolution (multiple of 14); 0 = auto: 756 on GPU (sharper
                                   # object edges -> better occlusion), 504 on CPU
    photo_long_side: int = 1600    # stored photo size (photo view background)
    hd_long_side: int = 4096       # full-resolution copies for the 3D texture (photos_hd/); 0 = none
    build_3d: bool = True          # False = Photo Mode only (skip splat, surface, texture, AI completion)
    surface: bool = True           # closed Poisson surface for the 3D view (room_surface.glb, surface.py)
    texture: bool = True           # bake a photo texture for the 3D view (room_tex.glb)
    complete: bool = True          # AI-complete unseen floor/walls with LaMa (room_fill.glb; view only)
    difix: bool = False            # Difix3D+ refinement of the AI-filled views (difix.py: own env)
    splat: str = "auto"            # Gaussian splats from the DA3-Giant GS head: auto (GPU with the
                                   # Giant model) | on | off -> room.splat
    depth_long_side: int = 1008    # stored depth size: network depth upsampled with the photo as guide
                                   # (sharper object edges -> crisper occlusion); 0 = network size
    conf_percentile: float = 5.0   # only the least confident pixels are dropped (far walls
                                   # have low confidence but are needed for the room size)
    edge_rel: float = 0.04         # drop 'flying pixels' at depth jumps larger than this (relative)
    edge_radius: int = 0           # >0: also drop soft depth ramps at object borders (measured: costs coverage, no gain)
    voxel_m: float = 0.015         # room mesh resolution (measured: 1.5 cm beats 2 cm)
    align_depth: bool = True       # bend each depth map towards the other photos' consensus before fusing
    multiview_check: bool = True   # drop depth that other photos contradict (looked through it)
    refine_poses: bool = True      # color map optimization of the camera poses (Zhou-Koltun, colormap.py)
    fuse_refined: bool = False     # fuse the photo-guided upsampled depth (measured: more false surfaces)
    mesh_triangles: int = 400_000
    planarize: bool = False        # snap near-planar parts onto their planes (measured: folds at plane borders, worse)
    device: str | None = None      # None = cuda if available
    warnings: list = field(default_factory=list)


# ------------------------------------------------------------------ inputs

def _load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except ImportError as exc:
            raise RuntimeError("HEIC photos need `pip install pillow-heif` (or export as JPG)") from exc
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(img)


def video_keyframes(video: Path, count: int, long_side: int = 1600) -> list[np.ndarray]:
    """Sharpest frame from each of `count` equal time windows of the video."""
    from .frames import select_indices, sharpness

    tmp = Path(tempfile.mkdtemp(prefix="oda3d_vid_"))
    try:
        L = long_side
        scale = f"scale='if(gt(iw,ih),min({L},iw),-2)':'if(gt(iw,ih),-2,min({L},ih))'"
        # ~4 candidates per wanted frame, capped at 4 fps
        dur = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
            check=True, capture_output=True, text=True).stdout.strip() or 0)
        fps = min(4.0, max(0.5, count * 4 / max(dur, 1.0)))
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
                        "-vf", f"fps={fps:.3f},{scale}", "-q:v", "2", str(tmp / "c_%05d.jpg")], check=True)
        cands = sorted(tmp.glob("c_*.jpg"))
        if not cands:
            raise RuntimeError("No frames could be read from the video.")
        picks = select_indices([sharpness(p) for p in cands], count, 0.35)
        return [_load_image(cands[i]) for i in picks]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_inputs(paths: list[str | Path], cfg: PhotoRoomConfig) -> list[np.ndarray]:
    paths = [Path(p) for p in paths]
    videos = [p for p in paths if p.suffix.lower() in VIDEO_EXT]
    images = sorted(p for p in paths if p.suffix.lower() in IMAGE_EXT)
    out = [_load_image(p) for p in images]
    for v in videos:
        out += video_keyframes(v, cfg.video_frames, cfg.photo_long_side)
    if not out:
        raise ValueError("No photos or videos were given (jpg/png/heic/mp4/mov).")
    if len(out) > cfg.max_photos:
        keep = np.linspace(0, len(out) - 1, cfg.max_photos).round().astype(int)
        out = [out[i] for i in keep]
        cfg.warnings.append(f"Only {cfg.max_photos} evenly spaced photos were used.")
    return out


# ------------------------------------------------------------------ geometry helpers

def unproject(depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    v, u = np.nonzero(mask)
    z = depth[v, u]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], 1)
    return pc @ c2w[:3, :3].T + c2w[:3, 3]


def depth_edges(depth: np.ndarray, rel: float, radius: int = 0) -> np.ndarray:
    """True where the depth jumps by more than `rel` (relative) to a 4-neighbour.

    radius > 0: also the soft *ramps* networks put across object borders ("flying pixels" spread over
    a few pixels, which a neighbour test misses): max/min depth in a (2r+1)^2 window differ by more
    than 3 * rel. Meshing those ramps gives the melted sheets between an object and the wall behind it.
    """
    d = np.pad(depth, 1, mode="edge")
    c = d[1:-1, 1:-1]
    jump = np.zeros_like(c, dtype=bool)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        jump |= np.abs(d[dy:dy + c.shape[0], dx:dx + c.shape[1]] - c) > rel * c
    if radius > 0:
        k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        dz = depth.astype(np.float32)
        hi = cv2.dilate(dz, k)
        lo = cv2.erode(np.where(dz > 0, dz, 1e4).astype(np.float32), k)
        jump |= (hi - lo) > 3 * rel * np.maximum(lo, 1e-3)
    return jump


def align_depths(depth: np.ndarray, K: np.ndarray, w2c: np.ndarray, masks: np.ndarray, iters: int = 3,
                 grid: tuple[int, int] = (12, 9), step: int = 3, log=None) -> tuple[np.ndarray, dict]:
    """Bend every depth map towards what the other photos say (all photos judged together).

    Single-image depth networks are right on average but each photo is warped a little differently:
    on the same counter or wall two photos disagree by 2-10 cm locally. Fused, such surfaces come out
    as two interleaved layers - the shredded, zig-zag look. Here each view gets a smooth correction
    field (a coarse grid of depth factors, bilinearly upsampled): the other views' depth points are
    projected into it, and per cell the robust median of predicted/measured depth is the factor. Each
    round moves half way to the consensus (the others move too); 3 rounds. Only points that already
    roughly agree (15 %) count, so occlusions and different surfaces don't pull.
    """
    import cv2

    n, h, w = depth.shape
    gw, gh = grid
    d = depth.astype(np.float32).copy()
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    before = after = None
    for it in range(iters):
        fields = []
        errs = []
        pts = []
        for j in range(n):  # world points of every view (subsampled)
            z = d[j, ys, xs]
            ok = masks[j, ys, xs] & (z > 0)
            x = (xs[ok] + 0.5 - K[j][0, 2]) / K[j][0, 0] * z[ok]  # pixel centres, like unproject()
            y = (ys[ok] + 0.5 - K[j][1, 2]) / K[j][1, 1] * z[ok]
            c2w = np.linalg.inv(w2c[j])
            pts.append(np.stack([x, y, z[ok]], 1) @ c2w[:3, :3].T + c2w[:3, 3])
        for i in range(n):
            num = [[[] for _ in range(gw)] for _ in range(gh)]
            cu, cv_, rr = [], [], []
            for j in range(n):
                if j == i or not len(pts[j]):
                    continue
                c = pts[j] @ w2c[i][:3, :3].T + w2c[i][:3, 3]
                zz = c[:, 2]
                f = zz > 0.05
                u = K[i][0, 0] * c[f, 0] / zz[f] + K[i][0, 2]
                v = K[i][1, 1] * c[f, 1] / zz[f] + K[i][1, 2]
                g = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
                ui, vi = u[g].astype(int), v[g].astype(int)
                meas = d[i, vi, ui]
                pred = zz[f][g]
                ok = masks[i, vi, ui] & (meas > 0) & (np.abs(pred / np.maximum(meas, 1e-6) - 1) < 0.15)
                cu.append(ui[ok]); cv_.append(vi[ok]); rr.append(pred[ok] / meas[ok])
            if not cu:
                fields.append(np.ones((h, w), np.float32))
                continue
            cu, cv_, rr = np.concatenate(cu), np.concatenate(cv_), np.concatenate(rr)
            errs.append(np.abs(rr - 1))
            cell = (cv_ * gh // h) * gw + (cu * gw // w)
            o = np.argsort(cell, kind="stable")
            cell, rr = cell[o], rr[o]
            starts = np.searchsorted(cell, np.arange(gw * gh))
            ends = np.searchsorted(cell, np.arange(gw * gh), side="right")
            fac = np.ones(gw * gh, np.float32)
            cnt = ends - starts
            for k in np.nonzero(cnt >= 40)[0]:
                fac[k] = np.median(rr[starts[k]:ends[k]])
            # cells without evidence: neighbours' value (smooth), else 1
            fg = fac.reshape(gh, gw)
            known = cnt.reshape(gh, gw) >= 40
            if known.any() and not known.all():
                wk = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 1.5)
                vk = cv2.GaussianBlur(np.where(known, fg, 0).astype(np.float32), (0, 0), 1.5)
                fg = np.where(known, fg, np.where(wk > 1e-3, vk / np.maximum(wk, 1e-6), 1.0))
            fg = np.clip(1 + 0.5 * (cv2.GaussianBlur(fg.astype(np.float32), (3, 3), 0) - 1), 0.9, 1.1)
            fields.append(cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))
        e = float(np.median(np.concatenate(errs))) if errs else 0.0
        if it == 0:
            before = e
        after = e
        d = d * np.stack(fields)
    stats = {"disagreement_before": round(before or 0.0, 4), "disagreement_after": round(after or 0.0, 4)}
    if log:
        log(f"[photoroom] depth alignment across photos: median disagreement {stats['disagreement_before']:.1%}"
            f" -> {stats['disagreement_after']:.1%} (last round)")
    return d.astype(depth.dtype), stats


def consistent_masks(depth: np.ndarray, K: np.ndarray, w2c: np.ndarray, masks: np.ndarray,
                     rel: float = 0.03, log=None) -> tuple[np.ndarray, dict]:
    """Multi-view geometric consistency of the depth maps (all photos judged together).

    Every depth pixel of view i is a 3D point; in every other view j it either
    - agrees:   j sees a surface at that depth too,
    - violates: it lies clearly *in front of* what j sees, i.e. j looked right through it
                (free-space violation; the classic sign of a wrong depth: floating sheets, melted edges),
    - or j can't tell (outside j's frame, or hidden behind j's surface).
    A pixel is dropped when the photos that can judge it contradict it more than they confirm it
    (violations > agreements). Pixels only one photo sees stay: nothing contradicts them.
    The check uses each view's 3x3 nearest depth, so thin objects and edges are not wrongly carved.
    """
    n, h, w = depth.shape
    c2w = np.linalg.inv(w2c)
    near = np.stack([cv2.erode(np.where(masks[j], depth[j], 1e4).astype(np.float32), np.ones((3, 3), np.uint8))
                     for j in range(n)])
    agree = np.zeros((n, h, w), np.int16)
    viol = np.zeros((n, h, w), np.int16)
    vv, uu = np.mgrid[0:h, 0:w]
    for i in range(n):
        m = masks[i]
        z = depth[i][m]
        u, v = uu[m], vv[m]
        pc = np.stack([(u + 0.5 - K[i][0, 2]) / K[i][0, 0] * z, (v + 0.5 - K[i][1, 2]) / K[i][1, 1] * z, z], 1)
        P = pc @ c2w[i][:3, :3].T + c2w[i][:3, 3]
        a = np.zeros(len(z), np.int16)
        b = np.zeros(len(z), np.int16)
        for j in range(n):
            if j == i:
                continue
            q = P @ w2c[j][:3, :3].T + w2c[j][:3, 3]
            zj = q[:, 2]
            ok = zj > 0.1
            zs = np.where(ok, zj, 1.0)
            pu = (K[j][0, 0] * q[:, 0] / zs + K[j][0, 2]).astype(np.int64)
            pv = (K[j][1, 1] * q[:, 1] / zs + K[j][1, 2]).astype(np.int64)
            ok &= (pu >= 0) & (pv >= 0) & (pu < w) & (pv < h)
            k = np.nonzero(ok)[0]
            if not len(k):
                continue
            dj = depth[j][pv[k], pu[k]]
            valid = masks[j][pv[k], pu[k]]
            tol = rel * zj[k] + 0.01
            a[k] += valid & (np.abs(zj[k] - dj) < tol)
            b[k] += (zj[k] < near[j][pv[k], pu[k]] - 2 * tol - 0.02) & (near[j][pv[k], pu[k]] < 1e3)
        agree[i][m] = a
        viol[i][m] = b
    bad = masks & (viol > agree)
    out = masks & ~bad
    stats = {"dropped": round(float(bad.sum() / max(1, masks.sum())), 4),
             "confirmed": round(float(((agree > 0) & out).sum() / max(1, out.sum())), 4)}
    if log:
        log(f"[photoroom] multi-view check: {stats['dropped']:.1%} of the depth contradicted by other photos "
            f"(dropped), {stats['confirmed']:.0%} confirmed by another photo")
    return out, stats


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel: float):
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx], colors[idx]


def select_views(r, cfg: PhotoRoomConfig) -> tuple[list[int], dict[int, str]]:
    """Drop views that hurt the room and are useless for trying products on:
    looking at the ceiling/feet, close-ups, and views whose scale disagrees with the rest."""
    from .geometry import estimate_up

    n = len(r.depth)
    c2w = np.linalg.inv(r.w2c)
    up = estimate_up(c2w)
    pitch = np.degrees(np.arcsin(np.clip(c2w[:, :3, 2] @ up, -1, 1)))
    med_depth = np.median(r.depth.reshape(n, -1), axis=1)
    per = r.per_scale / r.metric_scale  # 1.0 = agrees with the global scale
    ref = np.nanmedian(per) if np.isfinite(per).any() else 1.0
    dropped: dict[int, str] = {}
    for i in range(n):
        if abs(pitch[i]) > cfg.max_pitch_deg:
            dropped[i] = "looking up/down"
        elif med_depth[i] < cfg.min_median_depth_m:
            dropped[i] = "too close"
        elif np.isfinite(per[i]) and abs(per[i] / ref - 1) > cfg.max_scale_dev:
            dropped[i] = "inconsistent scale"
    keep = [i for i in range(n) if i not in dropped]
    if len(keep) < 3:  # never go below 3: keep the most level views
        keep = sorted(np.argsort(np.abs(pitch))[: min(3, n)].tolist())
        dropped = {i: v for i, v in dropped.items() if i not in keep}
    if len(keep) > cfg.max_views:
        sel = np.linspace(0, len(keep) - 1, cfg.max_views).round().astype(int)
        for k in set(range(len(keep))) - set(sel.tolist()):
            dropped[keep[k]] = "more views than needed"
        keep = [keep[k] for k in sel]
    return keep, dropped


def subset(r, keep: list[int]):
    """Views `keep` of a DA3Result; the metric scale is re-estimated as the median of their own scales."""
    from dataclasses import replace

    per = r.per_scale[keep]
    new_scale = float(np.nanmedian(per)) if np.isfinite(per).any() else r.metric_scale
    f = new_scale / r.metric_scale
    w2c = r.w2c[keep].copy()
    w2c[:, :3, 3] *= f
    ok = per[np.isfinite(per)]
    spread = float(np.std(ok) / max(np.mean(ok), 1e-9)) if len(ok) else float("nan")
    return replace(r, images=r.images[keep], depth=r.depth[keep] * f, conf=r.conf[keep], w2c=w2c,
                   K=r.K[keep], per_scale=per, metric_scale=new_scale, scale_spread=spread)


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K2 = K.copy()
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. guided filter (gray guide in [0,1]): smooths `src` but keeps the guide's edges."""
    mi, mp = _box(guide, r), _box(src, r)
    a = (_box(guide * src, r) - mi * mp) / (_box(guide * guide, r) - mi * mi + eps)
    b = mp - a * mi
    return _box(a, r) * guide + _box(b, r)


def refine_depth(depth: np.ndarray, photo: np.ndarray, long_side: int) -> np.ndarray:
    """Upsample network depth to `long_side` (photo aspect) and snap its edges to the photo.

    Filtering happens on inverse depth (what the eye sees as edges); invalid (0) pixels are
    temporarily filled from their nearest valid neighbor before guided filtering so 0-depth holes
    never smear into adjacent surfaces, then re-zeroed afterwards.
    """
    from scipy.ndimage import distance_transform_edt

    h, w = photo.shape[:2]
    s = long_side / max(h, w)
    tw, th = int(round(w * s)), int(round(h * s))
    valid_lo = depth > 0
    if not valid_lo.any():
        return np.zeros((th, tw), np.float32)
    inv_lo = np.where(valid_lo, 1.0 / np.maximum(depth, 1e-3), 0.0).astype(np.float32)
    if not valid_lo.all():
        # nearest-neighbor fill prevents 0-depth holes from dragging valid inverse-depth toward 0
        idx = distance_transform_edt(~valid_lo, return_distances=False, return_indices=True)
        inv_lo = inv_lo[tuple(idx)]
    inv = cv2.resize(inv_lo, (tw, th), interpolation=cv2.INTER_LINEAR)
    valid = cv2.resize(valid_lo.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR) > 0.99
    g = cv2.cvtColor(cv2.resize(photo, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32) / 255.0
    r = max(2, int(round(tw / 250)))
    out = guided_filter(g, inv, r, 4e-4)
    out = np.where(valid & (out > 1e-3), 1.0 / np.maximum(out, 1e-3), 0.0)
    return out.astype(np.float32)


def _resize_long(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return np.asarray(Image.fromarray(img).resize((round(w * s), round(h * s)), Image.LANCZOS))


# ------------------------------------------------------------------ main

def build_photo_room(inputs: list[str | Path] | list[np.ndarray], out_dir: str | Path,
                     cfg: PhotoRoomConfig | None = None, log=print,
                     build_3d: bool | None = None) -> dict:
    from . import da3
    from .geometry import clean_mesh, compute_alignment, tsdf_fuse

    cfg = cfg or PhotoRoomConfig()
    if build_3d is not None:
        cfg = replace(cfg, build_3d=bool(build_3d))
    build_3d = bool(cfg.build_3d)
    cfg.warnings = []
    out = Path(out_dir)
    timings = {}

    t0 = time.time()
    imgs = inputs if inputs and isinstance(inputs[0], np.ndarray) else load_inputs(inputs, cfg)
    timings["load"] = time.time() - t0
    n = len(imgs)
    log(f"[photoroom] {n} photos")
    if n < 3:
        cfg.warnings.append("Fewer than 3 photos: the room will be incomplete; 5-10 from different corners is best.")

    t0 = time.time()
    res = cfg.process_res
    if not res:
        import torch

        on_gpu = (cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")) == "cuda"
        from .da3 import _small_gpu

        res = 756 if on_gpu and not _small_gpu() else 504  # 4 GB cards: 756 px does not fit
    import torch

    dev = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    quality = cfg.quality if cfg.quality != "auto" else da3.auto_quality(dev)
    want_splat = build_3d and (cfg.splat == "on" or (cfg.splat == "auto" and dev == "cuda" and quality == "best"))
    if want_splat and quality != "best":
        quality = "best"  # only DA3-Giant has the Gaussian head
    r = da3.run(imgs, device=cfg.device, res=res, quality=quality, gaussians=want_splat)
    timings["da3"] = time.time() - t0
    if dev == "cuda" and da3._small_gpu():
        da3.unload()  # a 4 GB GPU is needed by the later steps (LaMa, Difix) too
    keep, dropped = select_views(r, cfg)
    if dropped:
        cfg.warnings.append(f"{len(dropped)} of {len(imgs)} views were not used ("
                            + ", ".join(sorted(set(dropped.values()))) + ").")
    gauss = r.gaussians
    r, imgs = subset(r, keep), [imgs[i] for i in keep]
    n = len(imgs)
    log(f"[photoroom] depth + cameras: {timings['da3']:.1f}s; {n} views kept "
        f"(metric scale ×{r.metric_scale:.3f}, spread {r.scale_spread:.1%})")
    if not np.isfinite(r.scale_spread) or r.scale_spread > 0.15:
        cfg.warnings.append("Photos disagree about the scale; measurements may be off. Calibrate in the viewer.")

    c2w = np.linalg.inv(r.w2c)
    hp, wp = r.depth.shape[1:]
    thr = np.percentile(r.conf, cfg.conf_percentile)
    masks = (r.conf >= thr) & (r.depth > 0.1) & (r.depth < 15.0)
    masks &= ~np.stack([depth_edges(d, cfg.edge_rel, cfg.edge_radius) for d in r.depth])
    mv_stats = {}
    if cfg.align_depth and n > 1:
        dal, mv_stats["alignment"] = align_depths(r.depth, r.K, r.w2c, masks, log=log)
        r = replace(r, depth=dal)
    if cfg.multiview_check and n > 1:
        masks, mv_ = consistent_masks(r.depth, r.K, r.w2c, masks, log=log)
        mv_stats.update(mv_)

    # --- align: floor -> y=0, walls -> X/Z axes (metric already, so scale = 1)
    t0 = time.time()
    pts, cols = [], []
    for i in range(n):
        pts.append(unproject(r.depth[i], r.K[i], c2w[i], masks[i]))
        cols.append(r.images[i][masks[i]])
    pts, cols = voxel_downsample(np.concatenate(pts), np.concatenate(cols), cfg.voxel_m)
    al, cls = compute_alignment(pts, c2w, dist_thresh=0.03, fixed_scale=1.0)
    if not al.floor_found:
        cfg.warnings.append("Floor not found: include more of the floor in the photos.")
    timings["align"] = time.time() - t0

    # --- create output folder only after DA3 + alignment succeeded (prevents empty orphan folders on error)
    if out.exists():
        shutil.rmtree(out)
    (out / "photos").mkdir(parents=True)
    (out / "depth").mkdir()
    if cfg.hd_long_side:
        (out / "photos_hd").mkdir()

    # --- room mesh (TSDF over the confident masked depth)
    bigs = [_resize_long(img, cfg.photo_long_side) for img in imgs]
    t0 = time.time()
    if cfg.fuse_refined and cfg.depth_long_side:
        # fuse the photo-guided upsampled depth: object edges follow the photo, thin parts survive
        fimgs, depths, fK = [], [], []
        for i in range(n):
            dep = refine_depth(np.where(masks[i], r.depth[i], 0.0).astype(np.float32), bigs[i], cfg.depth_long_side)
            hd, wd = dep.shape
            m = cv2.resize(masks[i].astype(np.uint8), (wd, hd), interpolation=cv2.INTER_NEAREST) > 0
            depths.append(np.where(m, dep, 0.0).astype(np.float32))
            fimgs.append(cv2.resize(bigs[i], (wd, hd), interpolation=cv2.INTER_AREA))
            fK.append(_scale_K(r.K[i], wd / wp, hd / hp))
        mesh = tsdf_fuse(fimgs, depths, fK, list(r.w2c), voxel=cfg.voxel_m, depth_trunc=12.0, weight_threshold=1.0)
    else:
        depths = [np.where(masks[i], r.depth[i], 0.0).astype(np.float32) for i in range(n)]
        mesh = tsdf_fuse(list(r.images), depths, list(r.K), list(r.w2c), voxel=cfg.voxel_m, depth_trunc=12.0,
                         weight_threshold=1.0)
    mesh = clean_mesh(mesh, cfg.mesh_triangles)
    if cfg.planarize:
        from .geometry import planarize

        planarize(mesh, log=log)
    mesh_info = _export_mesh(mesh, al, out / "room.glb")
    timings["mesh"] = time.time() - t0
    log(f"[photoroom] room mesh: {mesh_info['triangles']:,} triangles ({timings['mesh']:.1f}s)")

    # --- photos + unmasked RGB-guided depth + cameras in room coordinates
    photos = []
    for i, img in enumerate(imgs):
        big = bigs[i]
        hf, wf = big.shape[:2]
        Image.fromarray(big).save(out / "photos" / f"{i:02d}.jpg", quality=90)
        if cfg.hd_long_side:
            Image.fromarray(_resize_long(img, cfg.hd_long_side)).save(out / "photos_hd" / f"{i:02d}.jpg", quality=93)
        # raw little-endian uint16 millimeters (unmasked so photo layers / surface / texture have zero artificial holes)
        dep = refine_depth(r.depth[i], big, cfg.depth_long_side) if cfg.depth_long_side else r.depth[i]
        hd, wd = dep.shape
        np.clip(dep * 1000, 0, 65535).astype("<u2").tofile(out / "depth" / f"{i:02d}.u16")
        m = al.A @ c2w[i]
        m[:3, :3] /= al.scale
        d = r.depth[i][masks[i]]
        photos.append({
            "file": f"photos/{i:02d}.jpg", "depth": f"depth/{i:02d}.u16",
            "width": wf, "height": hf, "depth_width": wd, "depth_height": hd, "depth_format": "uint16le", "depth_unit": 0.001,
            "K": np.round(_scale_K(r.K[i], wf / wp, hf / hp), 4).tolist(),
            "c2w": np.round(m, 6).tolist(),  # OpenCV camera (x right, y down, z forward) -> room
            "depth_range": [round(float(np.percentile(d, 1)), 3), round(float(np.percentile(d, 99)), 3)]
            if len(d) else [0.1, 10.0],
        })

    splat_info = None
    if build_3d and gauss is not None:
        t0 = time.time()
        splat_info = export_splat(gauss, keep, r.metric_scale, al, out / "room.splat")
        splat_info["model"] = r.model
        timings["splat"] = time.time() - t0
        log(f"[photoroom] gaussian splats: {splat_info['count']:,} ({timings['splat']:.1f}s)")

    size = al.bounds_max - al.bounds_min
    meta = {
        "format": "oda3d-photoroom",
        "version": 1,
        "name": cfg.name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build_3d": build_3d,
        "units": "meter",
        "up": "+y",
        "photos": photos,
        "mesh": {"file": "room.glb", **mesh_info},
        "room": {
            "size_m": [round(float(v), 3) for v in size],
            "bounds_min": [round(float(v), 3) for v in al.bounds_min],
            "bounds_max": [round(float(v), 3) for v in al.bounds_max],
            "ceiling_height_m": al.ceiling_height,
            "floor_found": al.floor_found,
            "walls_found": al.walls_found,
        },
        "quality": {
            "metric_scale_spread": round(float(r.scale_spread), 4) if np.isfinite(r.scale_spread) else None,
            "photos": n,
            "multiview_check": mv_stats,  # share of depth dropped / confirmed across photos
            "warnings": cfg.warnings,
        },
        "timings_s": {k: round(v, 2) for k, v in {**timings, **r.seconds}.items()},
        "model": {"anyview": r.model, "metric": da3.METRIC_REPO},
    }
    if splat_info:
        meta["splat"] = splat_info
    (out / "room.json").write_text(json.dumps(meta, indent=2))
    if cfg.refine_poses and n > 1:
        # optimize cameras against the full-resolution aligned room mesh (measured better than pre-fusion)
        t0 = time.time()
        try:
            from .colormap import refine_room

            meta = refine_room(out, log=log)
        except Exception as exc:  # optional: the network poses still work
            log(f"⚠️  pose refinement failed: {exc}")
        timings["pose_refine"] = time.time() - t0
        meta["timings_s"]["pose_refine"] = round(timings["pose_refine"], 2)
        (out / "room.json").write_text(json.dumps(meta, indent=2))
    from .occupancy import build_occupancy

    meta = build_occupancy(out, log=log)  # solid space (walls, cabinets) for realistic placement
    if build_3d and cfg.surface:
        t0 = time.time()
        try:
            from .surface import build_surface

            meta = build_surface(out, log=log)  # closed single-layer surface for the 3D view
        except Exception as exc:  # optional: the texture then uses the TSDF mesh
            log(f"⚠️  view surface failed: {exc}")
        meta["timings_s"]["surface"] = round(time.time() - t0, 2)
    if build_3d and cfg.texture:
        t0 = time.time()
        try:
            from .texture import bake_texture

            meta = bake_texture(out, difix=cfg.difix, log=log)
        except Exception as exc:  # the room still works (vertex colors) without the texture
            log(f"⚠️  texture bake failed: {exc}")
        meta["timings_s"]["texture"] = round(time.time() - t0, 2)
        (out / "room.json").write_text(json.dumps(meta, indent=2))
    if build_3d and cfg.complete:
        t0 = time.time()
        try:
            from .completion import build_completion

            meta = build_completion(out, log=log)
        except Exception as exc:  # optional: the room is complete without it
            log(f"⚠️  AI completion failed: {exc}")
        meta["timings_s"]["completion"] = round(time.time() - t0, 2)
        (out / "room.json").write_text(json.dumps(meta, indent=2))
    _preview(r, out / "preview.jpg")
    log(f"[photoroom] room ≈ {size[0]:.2f} × {size[2]:.2f} m, height {size[1]:.2f} m "
        f"(floor {'found' if al.floor_found else 'NOT found'}, {al.walls_found} walls)")
    for w in cfg.warnings:
        log(f"⚠️  {w}")
    return meta


def export_splat(g: dict, keep: list[int], metric_scale: float, al, path: Path,
                 max_count: int = 2_000_000) -> dict:
    """DA3 Gaussians -> room coordinates -> antimatter15 .splat (32 bytes each: position, scale,
    RGBA, rotation), the compact format Spark / most web viewers read."""
    from scipy.spatial.transform import Rotation

    m = np.isin(g["view"], keep)
    means = g["means"][m] * metric_scale
    scales = g["scales"][m] * metric_scale
    q = g["rotations"][m]
    rgb, op = g["rgb"][m], g["opacity"][m]
    R = al.A[:3, :3] / al.scale
    means = al.apply(means)
    scales = scales * al.scale
    q = (Rotation.from_matrix(R) * Rotation.from_quat(q[:, [1, 2, 3, 0]])).as_quat()  # xyzw
    lo, hi = al.bounds_min - 0.5, al.bounds_max + 0.5
    # DA3 splats are many low-opacity layers that add up (median opacity ~0.07): dropping the faint ones
    # makes the room foggy and see-through, so only near-invisible ones go
    ok = (op > 0.01) & np.all((means > lo) & (means < hi), 1) & (scales.max(1) < 0.4)
    ok &= np.isfinite(means).all(1) & np.isfinite(scales).all(1)
    idx = np.nonzero(ok)[0]
    if len(idx) > max_count:  # keep the most opaque ones
        idx = idx[np.argsort(-op[idx])[:max_count]]
    # big and opaque first (viewers that stream show the room early)
    idx = idx[np.argsort(-(op[idx] * scales[idx].prod(1)))]
    n = len(idx)
    buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"] = means[idx]
    buf["s"] = scales[idx]
    buf["c"][:, :3] = np.clip(rgb[idx] * 255 + 0.5, 0, 255)
    buf["c"][:, 3] = np.clip(op[idx] * 255 + 0.5, 0, 255)
    qw = q[idx][:, [3, 0, 1, 2]]  # wxyz
    qw /= np.linalg.norm(qw, axis=1, keepdims=True)
    buf["r"] = np.clip(qw * 128 + 128, 0, 255)
    buf.tofile(path)
    return {"file": path.name, "count": int(n), "format": "splat"}


def _export_mesh(mesh, al, path: Path) -> dict:
    import trimesh

    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    if len(f) == 0:
        trimesh.Trimesh().export(path, file_type="glb")
        return {"vertices": 0, "triangles": 0}
    v = al.apply(v)
    c = (np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8)
    tm = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False)
    tm.export(path, file_type="glb")
    return {"vertices": int(len(v)), "triangles": int(len(f))}


def _preview(r, path: Path, tile_w: int = 360) -> None:
    import cv2

    rows = []
    for img, d in zip(r.images, r.depth):
        h, w = d.shape
        lo, hi = np.percentile(d, [2, 98])
        g = (np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        dv = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)[..., ::-1]
        th = round(tile_w * h / w)
        a = np.asarray(Image.fromarray(img).resize((tile_w, th)))
        b = np.asarray(Image.fromarray(dv).resize((tile_w, th)))
        rows.append(np.concatenate([a, b], 1))
    cols = 2
    while len(rows) % cols:
        rows.append(np.zeros_like(rows[0]))
    grid = np.concatenate([np.concatenate(rows[i:i + cols], 1) for i in range(0, len(rows), cols)], 0)
    Image.fromarray(grid).save(path, quality=88)


def zip_room(room_dir: str | Path, zip_path: str | Path) -> Path:
    import zipfile

    room_dir, zip_path = Path(room_dir), Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(room_dir.rglob("*")):
            if p.is_file() and "photos_hd" not in p.parts:  # full-res copies only matter for re-baking
                z.write(p, str(p.relative_to(room_dir)))
    return zip_path


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Photos/video of a room -> oda3d photo-room package")
    ap.add_argument("inputs", nargs="+", help="photos and/or a video")
    ap.add_argument("-o", "--out", required=True, help="output folder")
    ap.add_argument("--name", default="Oda")
    ap.add_argument("--res", type=int, default=0, help="DA3 processing resolution (multiple of 14; 0 = auto)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quality", default="auto", choices=["auto", "fast", "balanced", "best"],
                    help="any-view model: fast=DA3-BASE, balanced=DA3-LARGE-1.1, best=DA3-GIANT-1.1")
    ap.add_argument("--splat", default="auto", choices=["auto", "on", "off"],
                    help="Gaussian splats (DA3-Giant GS head); auto = on a GPU with the Giant model")
    ap.add_argument("--difix", action="store_true",
                    help="refine the AI-filled views with Difix3D+ (needs DIFIX_PYTHON / DIFIX_SRC, see difix.py)")
    ap.add_argument("--no-3d", action="store_true", help="Photo Mode only (skip splat, surface, texture, AI completion)")
    ap.add_argument("--no-texture", action="store_true", help="skip the 3D photo texture")
    ap.add_argument("--no-complete", action="store_true", help="skip the AI completion of unseen floor/walls")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    a = ap.parse_args(argv)
    cfg = PhotoRoomConfig(name=a.name, process_res=a.res, device=a.device, quality=a.quality,
                          splat=a.splat, build_3d=not a.no_3d, texture=not a.no_texture, difix=a.difix,
                          complete=not a.no_complete)
    build_photo_room(a.inputs, a.out, cfg)
    if a.zip:
        print("zip:", zip_room(a.out, str(Path(a.out)) + ".zip"))


if __name__ == "__main__":
    main()
