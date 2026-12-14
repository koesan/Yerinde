"""Product gallery -> the best single "product shot" as a clean cut-out (RGBA).

Shop galleries mix studio shots (plain background), room scenes, close-ups and size drawings. A cheap score
on small copies picks candidates (plain border, the product fully inside the frame, not a line drawing, the
seller's first image slightly preferred); the cut-out comes from BiRefNet (rembg "birefnet-general-lite",
CPU ~10 s) or, for a perfectly plain studio background, from a flood fill (instant). Only the largest object
is kept (a rug or a side table in a room scene is dropped).
"""

from __future__ import annotations

import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from .fetch import get_bytes

MAX_IMAGES = 6
_rembg_lock = threading.Lock()
_rembg_session = None
GPU_LOCK = None            # set by the service: shared with room builds (4 GB GPUs hold one model at a time)
BIREFNET_REPO = "ZhengPeng7/BiRefNet_lite"
BIREFNET_REV = "aa62cd87eafb9cc43056d08ef3615a14628b831d"  # pinned: the repo ships its own model code
_torch_model = None


@dataclass
class Shot:
    index: int
    url: str
    path: Path
    score: float
    studio: float


def download_gallery(urls: list[str], out_dir: Path, referer: str, log=print) -> list[tuple[int, str, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    def get(iu):
        i, u = iu
        try:
            data = get_bytes(u, referer=referer)
            im = Image.open(io.BytesIO(data))
            im = ImageOps.exif_transpose(im)
            if min(im.size) < 200:
                return None
            p = out_dir / f"{i:02d}.jpg"
            Image.fromarray(trim_frame(np.array(srgb_image(im)))).save(p, quality=94, subsampling=0)
            return i, u, p
        except Exception as exc:
            log(f"Could not download photo {i + 1}: {exc}")
            return None

    with ThreadPoolExecutor(6) as ex:  # a browser loads a gallery in parallel too
        got = [r for r in ex.map(get, list(enumerate(urls[:MAX_IMAGES]))) if r]
    if got:
        current = {p for _, _, p in got}
        for stale in out_dir.glob("[0-9][0-9].jpg"):
            if stale not in current:
                stale.unlink()
    return sorted(got)


def srgb_image(image: Image.Image) -> Image.Image:
    """Convert tagged photos into the sRGB space required by glTF base-color textures."""
    profile = image.info.get("icc_profile")
    if profile:
        try:
            return ImageCms.profileToProfile(
                image, io.BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass
    return image.convert("RGB")


def trim_frame(rgb: np.ndarray, tol: int = 14) -> np.ndarray:
    """Shops pad room photos onto a white square: cut such a plain frame away (a product on a plain studio
    background is left alone - its content does not fill a sharp rectangle)."""
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.int16)
    bg = np.median(border, 0)
    if (np.abs(border - bg).max(1) < tol).mean() < 0.97:
        return rgb
    diff = np.abs(rgb.astype(np.int16) - bg).max(2) > tol
    # dense rows/columns (JPEG ringing around a pasted photo is sparse)
    rows, cols = np.nonzero(diff.mean(1) > 0.25)[0], np.nonzero(diff.mean(0) > 0.25)[0]
    if len(rows) < 50 or len(cols) < 50:
        return rgb
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    if (y1 - y0) * (x1 - x0) > 0.95 * h * w:
        return rgb
    inner = diff[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
    # a pasted photo: its own edges are (almost) completely different from the frame color
    edges = np.concatenate([inner[0], inner[-1], inner[:, 0], inner[:, -1]]).mean()
    if edges > 0.8:
        return rgb[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
    return rgb


def studio_score(rgb: np.ndarray) -> tuple[float, dict]:
    """1 = plain, light, uniform border (studio shot); 0 = busy scene. Also flags line drawings."""
    small = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = 10
    border = np.concatenate([small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
                             small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    med = np.median(border, 0)
    close = (np.linalg.norm(border - med, axis=1) < 22).mean()
    light = float(med.mean() > 200)
    gray = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    white_all = (gray > 235).mean()
    sat = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    edges = cv2.Canny(gray, 60, 160).mean() / 255
    drawing = white_all > 0.78 and edges > 0.03 and sat.mean() < 18   # size diagram / spec sheet
    return float(0.75 * close + 0.25 * light), {"drawing": drawing, "white": float(white_all),
                                                 "uniform": float(close), "bg": med.tolist()}


def rank_shots(gallery: list[tuple[int, str, Path]]) -> list[Shot]:
    shots = []
    for i, u, p in gallery:
        rgb = np.array(Image.open(p).convert("RGB"))
        st, info = studio_score(rgb)
        s = st + (0.15 if i == 0 else 0.0) - 0.03 * i
        if info["drawing"]:
            s -= 1.0
        shots.append(Shot(i, u, p, s, st))
    return sorted(shots, key=lambda s: -s.score)


def _birefnet_gpu(rgb: np.ndarray) -> np.ndarray | None:
    """BiRefNet on the GPU (~0.6 s on a GTX 1650, fp32: GTX 16xx gives NaN in fp16). The model waits in CPU
    memory and visits the GPU only while the GPU lock is free (never while a room is being built)."""
    global _torch_model
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available() or os.environ.get("ODA3D_BIREFNET_GPU", "1") == "0":
        return None
    lock = GPU_LOCK
    if lock is not None and not lock.acquire(False):
        return None
    try:
        with _rembg_lock:
            if _torch_model is None:
                from transformers import AutoModelForImageSegmentation

                _torch_model = AutoModelForImageSegmentation.from_pretrained(
                    BIREFNET_REPO, revision=BIREFNET_REV, trust_remote_code=True).float().eval()
            x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
            try:
                _torch_model.cuda()
                with torch.no_grad():
                    pred = _torch_model(t.cuda())[-1].sigmoid()[0, 0].float().cpu().numpy()
            finally:
                _torch_model.cpu()
                torch.cuda.empty_cache()
        if not np.isfinite(pred).all():
            return None
        return cv2.resize((pred * 255).astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    except Exception as exc:
        print(f"[images] BiRefNet GPU failed, CPU fallback: {exc}")
        return None
    finally:
        if lock is not None:
            lock.release()


def _birefnet(rgb: np.ndarray) -> np.ndarray:
    global _rembg_session
    from rembg import new_session, remove

    m = _birefnet_gpu(rgb)
    if m is not None:
        return m
    with _rembg_lock:
        if _rembg_session is None:
            _rembg_session = new_session("birefnet-general-lite")
        out = remove(Image.fromarray(rgb), session=_rembg_session, only_mask=True)
    return np.array(out)


def _flood_mask(rgb: np.ndarray, tol: int = 12) -> np.ndarray:
    """Plain studio background: flood fill from the border (instant, crisp)."""
    h, w = rgb.shape[:2]
    m = np.zeros((h + 2, w + 2), np.uint8)
    img = rgb.copy()
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
    for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)):
        if m[y + 1, x + 1] == 0:
            cv2.floodFill(img, m, (x, y), 0, (tol,) * 3, (tol,) * 3, flags)
    fg = (m[1:-1, 1:-1] == 0).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return fg


def keep_main_object(alpha: np.ndarray) -> np.ndarray:
    """Largest connected object (+ pieces close to it, e.g. a pillow on a sofa); fills small holes' noise."""
    fg = (alpha > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    keep = np.zeros_like(fg)
    keep[lab == main] = 1
    near = cv2.dilate(keep, np.ones((15, 15), np.uint8))
    for k in range(1, n):
        if k != main and areas[k - 1] > 0.02 * areas.max() and (near[lab == k]).mean() > 0.3:
            keep[lab == k] = 1
    return np.where(keep > 0, alpha, 0).astype(np.uint8)


def mask_quality(alpha: np.ndarray) -> tuple[bool, str]:
    fg = alpha > 127
    area = fg.mean()
    if area < 0.03:
        return False, "the object is too small"
    if area > 0.92:
        return False, "the background could not be separated"
    edge = np.concatenate([fg[0], fg[-1], fg[:, 0], fg[:, -1]]).mean()
    if edge > 0.18:
        return False, "the product touches the edge of the photo"
    return True, ""


@dataclass
class Cutout:
    shot: Shot
    rgba: np.ndarray        # cropped to the object + margin, square, RGBA uint8
    bbox_px: tuple          # object box in the cropped image (x0, y0, x1, y1)
    method: str


def make_cutout(shot: Shot, log=print) -> Cutout | None:
    rgb = np.array(Image.open(shot.path).convert("RGB"))
    method = None
    alpha = None
    if shot.studio >= 0.94:
        # A nearly uniform studio border may still have a few JPEG or shadow pixels.
        alpha = keep_main_object(_flood_mask(rgb))
        if mask_quality(alpha)[0]:
            method = "studio background"
    if method is None:
        alpha = keep_main_object(_birefnet(rgb))
        method = "BiRefNet"
    ok, why = mask_quality(alpha)
    if not ok:
        log(f"Photo {shot.index + 1}: {why}.")
        return None
    ys, xs = np.nonzero(alpha > 127)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) * 1.12)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = np.zeros((side, side, 4), np.uint8)
    sx0, sy0 = cx - side // 2, cy - side // 2
    src = np.dstack([rgb, alpha])
    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(rgb.shape[1], sx0 + side), min(rgb.shape[0], sy0 + side)
    canvas[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = src[iy0:iy1, ix0:ix1]
    if side > 1024:
        # Resize coverage and foreground color separately; never mix the white background into
        # an edge texel on dark material.
        alpha_f = canvas[..., 3].astype(np.float32) / 255
        coverage = cv2.resize(alpha_f, (1024, 1024), interpolation=cv2.INTER_AREA)
        foreground = cv2.resize(canvas[..., :3] * alpha_f[..., None],
                                (1024, 1024), interpolation=cv2.INTER_AREA)
        canvas = np.dstack((foreground / np.maximum(coverage[..., None], 1e-6), coverage * 255))
        canvas = np.rint(canvas).clip(0, 255).astype(np.uint8)
        f = 1024 / side
    else:
        f = 1.0
    canvas[canvas[..., 3] == 0, :3] = 0
    bbox = (int((x0 - sx0) * f), int((y0 - sy0) * f), int((x1 - sx0) * f), int((y1 - sy0) * f))
    return Cutout(shot, canvas, bbox, method)


def best_cutout(shots: list[Shot], log=print, tries: int = 3) -> Cutout | None:
    for s in shots[:tries]:
        c = make_cutout(s, log=log)
        if c is not None:
            log(f"Selected photo {s.index + 1} ({c.method}, studio score {s.studio:.2f}).")
            return c
    return None


def _signature(rgba: np.ndarray) -> np.ndarray:
    """Small, normalized grey copy of a cut-out (on white) to spot the same photo twice in a gallery."""
    a = rgba[..., 3:4].astype(np.float32) / 255
    g = cv2.cvtColor((rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (g - g.mean()) / (g.std() + 1e-6)


def other_views(img_dir: Path, main_rgba: np.ndarray, log=print, limit: int = 4) -> list[np.ndarray]:
    """Cut-outs of the other gallery photos (for texturing the sides the main photo does not show).
    Size drawings, failed cut-outs and copies of the main photo are left out; whether a photo really shows this
    product from another side is decided against the 3D shape (bake.py)."""
    main_sig = _signature(main_rgba)
    out, sigs = [], [main_sig]
    for p in sorted(img_dir.glob("[0-9][0-9].jpg")):
        if len(out) >= limit:
            break
        try:
            rgb = np.array(Image.open(p).convert("RGB"))
            st, info = studio_score(rgb)
            if info["drawing"] or st < 0.94:
                continue
            c = make_cutout(Shot(int(p.stem), "", p, st, st), log=lambda *_: None)
            if c is None:
                continue
            if not matching_finish(main_rgba, c.rgba):
                log(f"Skipped photo {p.name}: its finish differs from the primary product photo.")
                continue
            sig = _signature(c.rgba)
            if any(float(np.dot(sig, s2)) / len(sig) > 0.92 for s2 in sigs):
                continue  # the same picture again (galleries often repeat the first one)
            sigs.append(sig)
            out.append(c.rgba)
        except Exception as exc:
            log(f"Skipped photo {p.name}: {exc}")
    return out


def matching_finish(reference: np.ndarray, candidate: np.ndarray) -> bool:
    """Compare opaque foreground Lab, including lightness, before any exposure correction."""
    def profile(rgba):
        sample = rgba[..., :3][cv2.erode(rgba[..., 3], np.ones((5, 5), np.uint8)) > 224]
        if len(sample) < 64:
            return None
        sample = sample[::max(1, len(sample) // 8192)]
        lab = cv2.cvtColor(sample.astype(np.float32)[None, ...] / 255, cv2.COLOR_RGB2LAB)[0]
        return np.percentile(lab, [25, 50, 75], axis=0)

    left, right = profile(reference), profile(candidate)
    if left is None or right is None:
        return False
    delta = np.abs(left - right)
    return bool(np.median(delta[:, 0]) <= 13 and np.linalg.norm(delta[1, 1:]) <= 9)


def bleed_rgb(rgba: np.ndarray, iterations: int = 40) -> np.ndarray:
    """Push the object's colors outwards over the transparent area (texture lookups at the silhouette edge
    then never pick the black background)."""
    rgb = rgba[..., :3].astype(np.float32)
    a = (rgba[..., 3] > 127).astype(np.float32)
    small_levels = []
    cur_rgb, cur_a = rgb * a[..., None], a
    while min(cur_a.shape) > 4 and len(small_levels) < 9:  # push-pull: average down, fill holes up
        small_levels.append((cur_rgb, cur_a))
        cur_rgb = cv2.resize(cur_rgb, (max(1, cur_rgb.shape[1] // 2), max(1, cur_rgb.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        cur_a = cv2.resize(cur_a, (max(1, cur_a.shape[1] // 2), max(1, cur_a.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    fill = cur_rgb / np.maximum(cur_a, 1e-6)[..., None]
    for lv_rgb, lv_a in reversed(small_levels):
        up = cv2.resize(fill, (lv_rgb.shape[1], lv_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        col = lv_rgb / np.maximum(lv_a, 1e-6)[..., None]
        w = np.clip(lv_a, 0, 1)[..., None]
        fill = col * w + up * (1 - w)
    return np.clip(fill, 0, 255).astype(np.uint8)


def median_color(rgba: np.ndarray) -> np.ndarray:
    m = rgba[..., 3] > 127
    return np.median(rgba[..., :3][m], 0).astype(np.float32) if m.any() else np.array([128, 128, 128], np.float32)
