"""AI completion of the room shell (floor + walls) for the 3D view.

Rooms are mostly planes, and most blind spots are floor/wall parts hidden behind furniture or never in
a photo. For each plane:

1. the plane is found (floor y = 0; each wall = the outermost dense band of inward-facing mesh points
   near the room bound, else the bound itself)
2. a rectified ("orthographic") image of the plane is made from the full-resolution photos: a texel is
   *seen* where a photo's depth map agrees with the plane (nothing in front), and gets the frontal-
   and close-view-weighted mean color of those photos (planes have no parallax, so blending is safe);
   where photos look *through* the plane (doorway, window) the plane is cut open
3. unseen texels are filled by LaMa (big-lama, Apache-2.0; Suvorov et al., WACV 2022) in ONNX on the
   CPU; LaMa's Fourier convolutions continue tiles, grout lines and parquet well
4. the planes are exported as a 5 cm grid placed 1.5 cm *behind* the real surfaces: wherever the
   reconstruction has the surface, it is drawn in front; holes show the completed plane

Everything filled is marked: vertex attribute _COVERAGE = 0 (guessed) / 2 (seen), so the blind-spot view
shows it, and it is never used for measuring or collisions (room.glb / occupancy stay untouched).

Output: room_fill.glb + a "completion" entry in room.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

TEXEL = 0.005          # m per texel of the plane images
CELL = 0.05            # m, grid of the exported planes
BEHIND = 0.015         # m, planes sit this far behind the real surfaces
LAMA_REPO, LAMA_FILE = "Carve/LaMa-ONNX", "lama_fp32.onnx"
LAMA_SIZE = 512
_session = None


# ------------------------------------------------------------------ LaMa

def _lama():
    global _session
    if _session is None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _session = ort.InferenceSession(hf_hub_download(LAMA_REPO, LAMA_FILE), opts,
                                        providers=["CPUExecutionProvider"])
    return _session


LAMA_TS_REPO, LAMA_TS_FILE = "JosephCatrambone/big-lama-torchscript", "lama.pt"  # same big-lama weights
LAMA_MAX = 1024  # native-resolution LaMa: long side cap (CPU time grows with the pixels)
_ts = None


def unload() -> None:
    """Drop the GPU LaMa (the next fill loads it again)."""
    global _ts
    if _ts and getattr(_ts, "_oda_device", "cpu") == "cuda":
        import torch

        _ts = None
        torch.cuda.empty_cache()


def _lama_ts():
    """big-lama as TorchScript: runs at any size (the ONNX export is fixed to 512 x 512). None if unavailable."""
    global _ts
    if _ts is None:
        try:
            import torch
            from huggingface_hub import hf_hub_download

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            path = hf_hub_download(LAMA_TS_REPO, LAMA_TS_FILE)
            try:
                _ts = torch.jit.load(path, map_location=dev).eval()
                _ts._oda_device = dev
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                _ts = torch.jit.load(path, map_location="cpu").eval()
                _ts._oda_device = "cpu"
        except Exception:  # no torch / offline: the ONNX model at 512
            _ts = False
    return _ts or None


def _lama_square(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """LaMa on one crop -> uint8 of the crop's size. LaMa's Fourier convolutions are resolution-robust
    (Suvorov et al.): run at the crop's own resolution (multiple of 8, long side <= LAMA_MAX) instead of
    squeezing it to 512 - measured on hidden real wall/floor patches: same accuracy (21.81 vs 21.80 dB),
    20 % more real-like detail, 37 % faster than 512 + tiles."""
    net = _lama_ts()
    if net is None:
        return _lama_512(img, m)
    import torch

    h, w = m.shape
    s = min(1.0, LAMA_MAX / max(h, w))
    H, W = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
    x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mm = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    mm = (cv2.dilate(mm, np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
    dev = getattr(net, "_oda_device", "cpu")
    xi, mi = torch.from_numpy(x.transpose(2, 0, 1).copy())[None], torch.from_numpy(mm)[None, None]
    with torch.inference_mode():
        try:
            out = net(xi.to(dev), mi.to(dev))[0]
        except torch.OutOfMemoryError:  # a big plane on a small GPU: run on CPU and only return to GPU if it fits
            torch.cuda.empty_cache()
            out = net.cpu()(xi, mi)[0]
            try:
                net.to(dev)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                net._oda_device = "cpu"
    out = out.float().cpu().permute(1, 2, 0).numpy()
    if out.max() <= 1.5:  # some exports return 0..1
        out = out * 255
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC) if (H, W) != (h, w) else out


def _lama_512(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """LaMa ONNX on one crop at its fixed 512 x 512 -> uint8 of the crop's size."""
    h, w = m.shape
    S = LAMA_SIZE
    x = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA if max(h, w) > S else cv2.INTER_CUBIC)
    x = x.astype(np.float32) / 255
    mm = cv2.resize(m.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
    mm = cv2.dilate(mm, np.ones((3, 3), np.uint8)).astype(np.float32)
    x = x * (1 - mm[..., None])
    out = _lama().run(None, {"image": x.transpose(2, 0, 1)[None].copy(), "mask": mm[None, None]})[0][0]
    out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def _square_pad(img: np.ndarray, m: np.ndarray):
    h, w = m.shape
    L = max(h, w)
    return (cv2.copyMakeBorder(img, 0, L - h, 0, L - w, cv2.BORDER_REFLECT),
            np.pad(m, ((0, L - h), (0, L - w)), constant_values=False))


TILE = 384       # texels (~1.9 m): local LaMa passes near the seen parts (sharper, follows tiles/planks)
TILE_MAX_HOLE = 0.7


def inpaint(img: np.ndarray, hole: np.ndarray, tiles: bool = True) -> np.ndarray:
    """img uint8 RGB [H,W,3], hole bool [H,W] -> uint8 RGB with the hole filled (rest unchanged).

    1. the whole plane (padded to a square: the aspect is kept, no stretched tiles) gives the base fill;
    2. overlapping TILE crops that still have enough seen context are filled again at (near) full
       resolution and blended in with smooth windows - measured: 33 % more real-like detail in
       hidden test patches; deep inside huge holes the base fill stays.
    The hole is grown a little (LaMa smears colours that touch the hole edge), the low frequencies are
    harmonized with the surroundings and the result is feathered into the original."""
    h, w = hole.shape
    if not hole.any():
        return img
    grown = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    pi, pm = _square_pad(img, grown)
    base = _lama_square(pi, pm)[:h, :w].astype(np.float32)
    T = min(TILE, h, w)
    acc = np.zeros((h, w, 3), np.float32)
    ws = np.zeros((h, w), np.float32)
    if tiles and T >= 64:
        win = np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32) + 1e-3
        st = T // 2
        ys = sorted(set(list(range(0, h - T + 1, st)) + [h - T]))
        xs = sorted(set(list(range(0, w - T + 1, st)) + [w - T]))
        for y0 in ys:
            for x0 in xs:
                cm = grown[y0:y0 + T, x0:x0 + T]
                f = cm.mean()
                if f == 0 or f > TILE_MAX_HOLE:
                    continue
                r = _lama_square(img[y0:y0 + T, x0:x0 + T], cm).astype(np.float32)
                acc[y0:y0 + T, x0:x0 + T] += r * win[..., None]
                ws[y0:y0 + T, x0:x0 + T] += win
    t = np.clip(ws / (ws.max() + 1e-6) * 4, 0, 1)[..., None]
    fine = np.where(ws[..., None] > 0, acc / np.maximum(ws, 1e-6)[..., None], base)
    out = np.where(grown[..., None], fine * t + base * (1 - t), img).astype(np.uint8)
    out = _harmonize(out, img, grown)
    # feather: inside the hole LaMa, outside the original, a soft band on the edge
    a = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 2.0)
    a = np.maximum(a, hole.astype(np.float32))[..., None]
    return (out * a + img * (1 - a) + 0.5).astype(np.uint8)


def _pushpull(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Smooth interpolation of the known pixels into the unknown ones (push-pull pyramid)."""
    w = known.astype(np.float32)
    x = img.astype(np.float32) * w[..., None]
    pyr = [(x, w)]
    while min(pyr[-1][1].shape) > 4:
        x, w = pyr[-1]
        pyr.append((cv2.pyrDown(x), cv2.pyrDown(w)))
    x, w = pyr[-1]
    mean = img[known].mean(0) if known.any() else np.full(3, 128.0)
    cur = np.where(w[..., None] > 1e-4, x / np.maximum(w, 1e-4)[..., None], mean)
    for x, w in reversed(pyr[:-1]):
        up = cv2.resize(cur, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(w * 2, 0, 1)[..., None]  # trust a level where enough known pixels fell in
        cur = x / np.maximum(w, 1e-4)[..., None] * a + up * (1 - a)
    return cur


def _harmonize(fill: np.ndarray, img: np.ndarray, hole: np.ndarray, sigma: float = 12) -> np.ndarray:
    """LaMa drifts to a flat grey inside large holes: keep its detail (high frequencies) but take the
    low frequencies (shading, tint) from a smooth interpolation of the surrounding real pixels."""
    base = cv2.GaussianBlur(_pushpull(img, ~hole), (0, 0), sigma)
    f = fill.astype(np.float32)
    out = f - cv2.GaussianBlur(f, (0, 0), sigma) + base
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ planes

def _wall_positions(room_dir: Path, lo: np.ndarray, hi: np.ndarray) -> dict:
    """Wall coordinate per side: outermost dense band of inward-facing mesh points near the bound."""
    import trimesh

    m = trimesh.load(room_dir / "room.glb", force="mesh", process=False)
    v, n = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    out = {}
    for ax, name in ((0, "x"), (2, "z")):
        for side, sgn, key in ((lo[ax], 1, f"{name}-"), (hi[ax], -1, f"{name}+")):
            sel = (n[:, ax] * sgn > 0.8) & (v[:, 1] > 0.3)
            pos = side
            if sel.sum() > 50:
                edges = np.arange(lo[ax] - 0.3, hi[ax] + 0.3, 0.02)
                cnt, e = np.histogram(v[sel, ax], bins=edges)
                c = e[:-1] + 0.01
                win = np.where((c - side) * sgn < 0.25, cnt, 0)  # only near the bound: not cabinet fronts
                if win.max() > 30:
                    ok = np.nonzero(win >= 0.2 * win.max())[0]
                    pos = float(c[ok[np.argmin((c[ok] - side) * sgn)]])
            out[key] = pos
    return out


def _planes(meta: dict, walls: dict) -> list[dict]:
    lo, hi = np.array(meta["room"]["bounds_min"]), np.array(meta["room"]["bounds_max"])
    H = float(meta["room"].get("ceiling_height_m") or hi[1])
    x0, x1, z0, z1 = walls["x-"], walls["x+"], walls["z-"], walls["z+"]
    P = []
    # floor: u = +x, v = +z (seen from above)
    P.append(dict(name="floor", o=np.array([x0, 0.0, z0]), u=np.array([1.0, 0, 0]), v=np.array([0, 0, 1.0]),
                  n=np.array([0, 1.0, 0]), W=x1 - x0, H=z1 - z0, shift=np.array([0, -BEHIND, 0])))
    # ceiling, seen from below (inside view; the dollhouse view culls it from above)
    P.append(dict(name="ceiling", o=np.array([x0, H, z0]), u=np.array([1.0, 0, 0]), v=np.array([0, 0, 1.0]),
                  n=np.array([0, -1.0, 0]), W=x1 - x0, H=z1 - z0, shift=np.array([0, BEHIND, 0])))
    # walls, seen from inside the room: u = to the right, v = down (images upright)
    up = np.array([0, 1.0, 0])
    for name, o, u, n in (
        ("wall_z-", [x0, H, z0], [1, 0, 0], [0, 0, 1]),
        ("wall_x+", [x1, H, z0], [0, 0, 1], [-1, 0, 0]),
        ("wall_z+", [x1, H, z1], [-1, 0, 0], [0, 0, -1]),
        ("wall_x-", [x0, H, z1], [0, 0, -1], [1, 0, 0]),
    ):
        u, n = np.array(u, float), np.array(n, float)
        P.append(dict(name=name, o=np.array(o, float), u=u, v=-up, n=n,
                      W=float(abs((x1 - x0) * u[0] + (z1 - z0) * u[2])), H=H, shift=-n * BEHIND))
    return P


# ------------------------------------------------------------------ observation

def _views(room_dir: Path, meta: dict):
    gains = (meta.get("texture") or {}).get("photo_gains")
    out = []
    for i, p in enumerate(meta["photos"]):
        hd = room_dir / "photos_hd" / f"{i:02d}.jpg"
        img = cv2.cvtColor(cv2.imread(str(hd if hd.exists() else room_dir / p["file"])), cv2.COLOR_BGR2RGB)
        dw, dh = p["depth_width"], p["depth_height"]
        depth = np.fromfile(room_dir / p["depth"], dtype="<u2").reshape(dh, dw).astype(np.float32) * p["depth_unit"]
        K = np.array(p["K"], float)
        c2w = np.array(p["c2w"], float)
        out.append({"img": img, "depth": depth, "K": K, "w": p["width"], "h": p["height"], "c2w": c2w,
                    "w2c": np.linalg.inv(c2w), "gain": np.array(gains[i]) if gains else np.ones(3)})
    return out


def _observe(pl: dict, views: list[dict]):
    """Rectified plane image: colour, seen mask, open (photos look through) mask."""
    from .texture import _sample

    nu, nv = max(2, int(round(pl["W"] / TEXEL))), max(2, int(round(pl["H"] / TEXEL)))
    jj, ii = np.meshgrid((np.arange(nu) + 0.5) * TEXEL, (np.arange(nv) + 0.5) * TEXEL)
    P = pl["o"] + jj.reshape(-1, 1) * pl["u"] + ii.reshape(-1, 1) * pl["v"]
    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    seen_n = np.zeros(len(P), np.int32)
    open_n = np.zeros(len(P), np.int32)
    for vw in views:
        c = P @ vw["w2c"][:3, :3].T + vw["w2c"][:3, 3]
        z = c[:, 2]
        zs = np.maximum(z, 1e-6)
        u = vw["K"][0, 0] * c[:, 0] / zs + vw["K"][0, 2]
        v = vw["K"][1, 1] * c[:, 1] / zs + vw["K"][1, 2]
        inside = (z > 0.2) & (u >= 1) & (v >= 1) & (u < vw["w"] - 2) & (v < vw["h"] - 2)
        if not inside.any():
            continue
        dh, dw = vw["depth"].shape
        du = np.clip((u * dw / vw["w"]).astype(int), 0, dw - 1)
        dv = np.clip((v * dh / vw["h"]).astype(int), 0, dh - 1)
        d = vw["depth"][dv, du]
        tol = 0.04 + 0.03 * z
        ray = vw["c2w"][:3, 3] - P
        cos = np.abs(ray @ pl["n"]) / (np.linalg.norm(ray, axis=1) + 1e-9)
        seen = inside & (d > 0) & (np.abs(d - z) < tol) & (cos > 0.12)
        beyond = inside & (d > z + tol) & (cos > 0.12)
        seen_n += seen
        open_n += beyond
        if not seen.any():
            continue
        idx = np.nonzero(seen)[0]
        hh, ww = vw["img"].shape[:2]
        col = _sample(vw["img"], u[idx] * ww / vw["w"], v[idx] * hh / vw["h"]).astype(np.float64) / 255
        col = np.clip(col * vw["gain"], 0, 1)
        w = (cos[idx] ** 2 / z[idx] ** 2) ** 2  # frontal + close views dominate
        acc[idx] += col * w[:, None]
        wsum[idx] += w
    img = np.zeros((len(P), 3))
    ok = wsum > 0
    img[ok] = acc[ok] / wsum[ok, None]
    seen = ok.reshape(nv, nu)
    # open: photos repeatedly look through the plane and never see it (doorway, glass, mis-placed wall)
    opn = ((open_n >= 2) & (seen_n == 0)).reshape(nv, nu)
    opn = cv2.morphologyEx(opn.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0
    seen = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return (img.reshape(nv, nu, 3) * 255 + 0.5).astype(np.uint8), seen, opn


# ------------------------------------------------------------------ main

# 2: ceiling; object sides that only duplicate a real surface (< 8 cm) or float far from it are dropped
# 3: aspect-kept + tiled LaMa (sharper fills)
# 4: object sides measured against the displayed (Poisson) surface; LaMa at native resolution
# 5: no space-carving hull when the closed view surface exists (it only added floating sheets)
# 6: close ALL room walls (no <8% skip that left open wall holes)
VERSION = 6


def build_completion(room_dir: str | Path, close_objects: bool = True, log=print) -> dict:
    t0 = time.time()
    room_dir = Path(room_dir)
    meta = json.loads((room_dir / "room.json").read_text())
    lo, hi = np.array(meta["room"]["bounds_min"]), np.array(meta["room"]["bounds_max"])
    walls = _wall_positions(room_dir, lo, hi)
    views = _views(room_dir, meta)
    prims, info = [], []
    wall_top = np.array([200, 200, 200], np.uint8)
    wall_med = np.array([200, 200, 200], np.uint8)
    planes = _planes(meta, walls)
    tops, all_wall_px = [], []
    for pl in planes:  # walls first: their top band colors an unseen ceiling, median colors unseen walls
        if pl["name"].startswith("wall"):
            pl["_obs"] = _observe(pl, views)
            img, seen, _o = pl["_obs"]
            if seen.any():
                all_wall_px.append(img[seen][:: max(1, int(seen.sum()) // 20_000)])
            band = seen[: max(1, int(0.25 / TEXEL))]
            if band.any():
                tops.append(img[: band.shape[0]][band])
    if tops:
        wall_top = np.median(np.concatenate(tops), 0).astype(np.uint8)
    if all_wall_px:
        wall_med = np.median(np.concatenate(all_wall_px), 0).astype(np.uint8)
    for pl in planes:
        img, seen, opn = pl.pop("_obs", None) or _observe(pl, views)
        frac_seen = float(seen.mean())
        hole = ~seen & ~opn
        if pl["name"] == "ceiling" and frac_seen < 0.02:
            # (almost) never photographed: a plain ceiling in the color of the walls' top edge
            img[:] = wall_top
            filled = img
        elif pl["name"].startswith("wall") and frac_seen < 0.02:
            # almost unseen wall: close the Manhattan envelope cleanly with observed wall color (no open hole)
            img[:] = wall_med
            filled = img
        else:
            filled = inpaint(img, hole, tiles=False) if hole.any() else img  # native-res LaMa: no tiles needed
        prims.append(_grid(pl, filled, seen, opn))
        info.append({"name": pl["name"], "seen": round(frac_seen, 3), "filled": round(float(hole.mean()), 3),
                     "open": round(float(opn.mean()), 3), "size_m": [round(pl["W"], 3), round(pl["H"], 3)]})
    objects = {"faces": 0}
    # with the closed view surface (surface.py) the objects are already closed; the space-carving hull then
    # only adds its over-sized parts: sheets up to 30 cm in front of walls / cabinets around plants, cables,
    # chair legs, textured with smeared object colors (the "translucent films" in front of things)
    if close_objects and (room_dir / "room_surface.glb").exists():
        objects = {"faces": 0, "skipped": "closed view surface"}
        close_objects = False
    if close_objects:
        try:
            from .objects import build_objects

            oprims, objects = build_objects(room_dir, meta, walls, log=log)
            prims += oprims
        except Exception as exc:  # the shell completion still works
            log(f"⚠️  closing the objects failed: {exc}")
    from .texture import _write_glb

    _write_glb(room_dir / "room_fill.glb", prims)
    secs = time.time() - t0
    meta["completion"] = {"file": "room_fill.glb", "planes": info, "walls": {k: round(v, 3) for k, v in walls.items()},
                          "model": "LaMa big-lama (native resolution, Apache-2.0)", "objects": objects,
                          "seconds": round(secs, 1), "version": VERSION}
    (room_dir / "room.json").write_text(json.dumps(meta, indent=2))
    done = [p for p in info if not p.get("skipped")]
    log(f"[photoroom] AI completion: {len(done)} planes, "
        + ", ".join(f"{p['name']} {p['filled']:.0%} filled" for p in done) + f" ({secs:.1f}s)")
    return meta


def _grid(pl: dict, img: np.ndarray, seen: np.ndarray, opn: np.ndarray) -> dict:
    """The plane as a CELL grid (open cells removed), texture = completed plane image."""
    nv_t, nu_t = seen.shape
    # (- 1e-6: a width of exactly k cells must not get a zero-width (k+1)-th cell from float error)
    nu, nv = max(1, int(np.ceil(pl["W"] / CELL - 1e-6))), max(1, int(np.ceil(pl["H"] / CELL - 1e-6)))
    us = np.minimum(np.arange(nu + 1) * CELL, pl["W"])
    vs = np.minimum(np.arange(nv + 1) * CELL, pl["H"])
    U, V = np.meshgrid(us, vs)  # [nv+1, nu+1]
    pos = pl["o"] + pl["shift"] + U.reshape(-1, 1) * pl["u"] + V.reshape(-1, 1) * pl["v"]
    uv = np.stack([U.ravel() / pl["W"], V.ravel() / pl["H"]], 1)
    # coverage at each vertex: seen (2) or guessed (0), from the texels around it
    small_seen = cv2.resize(seen.astype(np.float32), (nu + 1, nv + 1), interpolation=cv2.INTER_AREA)
    cov = np.where(small_seen.ravel() > 0.5, 2.0, 0.0)
    cell_open = cv2.resize(opn.astype(np.float32), (nu, nv), interpolation=cv2.INTER_AREA) > 0.5
    tris = []
    for r in range(nv):
        for c in range(nu):
            if cell_open[r, c]:
                continue
            a, b = r * (nu + 1) + c, r * (nu + 1) + c + 1
            d, e = (r + 1) * (nu + 1) + c, (r + 1) * (nu + 1) + c + 1
            tris += [(a, d, b), (b, d, e)]
    idx = np.array(tris, np.int64).reshape(-1, 3)
    # front faces must point into the room (FrontSide rendering = dollhouse cut-away)
    if len(idx):
        p = pos[idx]
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        flip = nrm @ pl["n"] < 0
        idx[flip] = idx[flip][:, ::-1]
        idx = idx[np.linalg.norm(nrm, axis=1) > 1e-9]  # no degenerate slivers
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"pos": pos.astype(np.float32), "uv": uv.astype(np.float32), "cov": cov.astype(np.float32),
            "idx": idx.astype(np.uint32), "image": jpg.tobytes()}


if __name__ == "__main__":
    import sys

    for d in sys.argv[1:]:
        build_completion(d)
