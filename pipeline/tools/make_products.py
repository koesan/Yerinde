"""Generate photorealistic PBR furniture GLBs (real metric dimensions, glTF 2.0).

Conventions (same as glTF / Three.js / model-viewer / AR):
- meters, +Y up, product front faces +Z
- origin at the center of the footprint, resting cleanly on the floor (y = 0)
- proper vertex normals (NORMAL), UV coordinates (TEXCOORD_0), and embedded
  procedural PBR textures (baseColorTexture, normalTexture, metallicRoughnessTexture).

Usage:
    python tools/make_products.py ../web/public/products
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from trimesh.visual.material import PBRMaterial


# ---------------------------------------------------------------------------
# Procedural Seamless PBR Texture Synthesis
# ---------------------------------------------------------------------------

def _tileable_fbm(
    size: int,
    octaves: list[tuple[float, float]],
    seed: int = 0,
    aniso: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Generate a seamlessly tileable multi-octave 2D noise field in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    weight_sum = 0.0
    for sigma, weight in octaves:
        base = rng.standard_normal((size, size)).astype(np.float32)
        sy = max(0.3, sigma * aniso[0])
        sx = max(0.3, sigma * aniso[1])
        blurred = gaussian_filter(base, sigma=(sy, sx), mode="wrap")
        std = float(blurred.std())
        if std > 1e-6:
            blurred = (blurred - float(blurred.mean())) / std
        acc += blurred * weight
        weight_sum += weight
    acc /= max(weight_sum, 1e-6)
    lo, hi = np.percentile(acc, [1.5, 98.5])
    return np.clip((acc - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _height_to_normal(h: np.ndarray, strength: float = 2.0) -> Image.Image:
    """Convert a seamless [0, 1] heightmap to an OpenGL/glTF tangent-space normal map."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = dy
    nz = np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def _pack_mr(rough: np.ndarray, metal: np.ndarray | float, out_size: int | None = None) -> Image.Image:
    """Pack glTF metallicRoughnessTexture (G=roughness, B=metallic, R=255)."""
    h, w = rough.shape
    r_ch = np.full((h, w), 255, dtype=np.uint8)
    g_ch = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    if np.isscalar(metal):
        b_ch = np.full((h, w), int(np.clip(float(metal) * 255.0, 0, 255)), dtype=np.uint8)
    else:
        b_ch = np.clip(np.asarray(metal) * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1), mode="RGB")
    if out_size is not None and out_size != w:
        img = img.resize((out_size, out_size), Image.Resampling.BILINEAR)
    return img


def _rgb_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def make_fabric_material(
    name: str,
    base_rgb: tuple[float, float, float],
    weave_freq: int = 44,
    rough_range: tuple[float, float] = (0.85, 0.96),
    normal_strength: float = 2.4,
    slub: float = 0.10,
    size: int = 512,
    seed: int = 10,
    emissive: tuple[float, float, float] | None = None,
    double_sided: bool = False,
) -> PBRMaterial:
    """Seamless woven bouclé / linen upholstery PBR material."""
    t = np.linspace(0.0, 2.0 * np.pi * weave_freq, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(t, t)

    # Basket / plain weave pattern with slight natural yarn irregularity
    warp_noise = _tileable_fbm(size, [(1.5, 0.5), (6.0, 0.5)], seed=seed, aniso=(12.0, 0.6))
    weft_noise = _tileable_fbm(size, [(1.5, 0.5), (6.0, 0.5)], seed=seed + 1, aniso=(0.6, 12.0))
    macro = _tileable_fbm(size, [(12.0, 0.6), (32.0, 0.4)], seed=seed + 2)
    micro = _tileable_fbm(size, [(1.0, 1.0)], seed=seed + 3)

    # Over-under alternation for warp and weft threads
    phase = np.sin(u * 0.5) * np.sin(v * 0.5)
    warp = (0.5 + 0.5 * np.cos(u + (warp_noise - 0.5) * 0.8)) * (0.65 + 0.35 * np.clip(phase, -1, 1))
    weft = (0.5 + 0.5 * np.cos(v + (weft_noise - 0.5) * 0.8)) * (0.65 - 0.35 * np.clip(phase, -1, 1))
    height = np.clip(np.maximum(warp, weft) * 0.78 + micro * 0.14 + macro * 0.08, 0.0, 1.0)

    # Subtle fabric tonal depth: crevices darker, thread crowns warmer/lighter
    base = np.array(base_rgb, dtype=np.float32)[None, None, :]
    shade = 0.84 + 0.24 * height + (macro - 0.5) * slub + (warp_noise - weft_noise) * 0.05
    albedo = np.clip(base * shade[..., None], 0.0, 1.0)

    # Roughness: thread troughs are slightly rougher than raised fibers
    r0, r1 = rough_range
    rough = r1 - (r1 - r0) * height

    kwargs = dict(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(height, strength=normal_strength),
        metallicRoughnessTexture=_pack_mr(rough, 0.0, out_size=min(size, 256)),
        roughnessFactor=1.0,
        metallicFactor=0.0,
        doubleSided=double_sided,
    )
    if emissive is not None:
        kwargs["emissiveFactor"] = list(emissive)
    return PBRMaterial(**kwargs)


def make_wood_material(
    name: str,
    light_rgb: tuple[float, float, float],
    dark_rgb: tuple[float, float, float],
    ring_freq: float = 9.0,
    rough_range: tuple[float, float] = (0.38, 0.54),
    normal_strength: float = 1.4,
    size: int = 512,
    seed: int = 20,
) -> PBRMaterial:
    """Seamless longitudinal hardwood grain (oak, walnut, lacquered wood)."""
    y = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    x = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    # Warp field stretched along grain direction (X) for natural cathedral/quarter grain
    warp = _tileable_fbm(size, [(8.0, 0.5), (24.0, 0.5)], seed=seed, aniso=(0.5, 4.5))
    fine_warp = _tileable_fbm(size, [(2.0, 1.0)], seed=seed + 1, aniso=(0.5, 6.0))
    pores = _tileable_fbm(size, [(0.8, 0.6), (2.2, 0.4)], seed=seed + 2, aniso=(0.4, 14.0))
    plank_var = _tileable_fbm(size, [(16.0, 1.0)], seed=seed + 3, aniso=(1.0, 5.0))

    # Periodic growth rings running along X (varying along Y)
    ring_coord = yy * ring_freq + (warp - 0.5) * 2.2 + (fine_warp - 0.5) * 0.25
    rings = 0.5 + 0.5 * np.sin(2.0 * np.pi * ring_coord)
    # Sharpen latewood bands slightly for authentic oak/walnut look
    rings = np.power(rings, 0.72)

    pore_mask = np.clip((pores - 0.62) / 0.38, 0.0, 1.0)
    light = np.array(light_rgb, dtype=np.float32)[None, None, :]
    dark = np.array(dark_rgb, dtype=np.float32)[None, None, :]
    albedo = light * rings[..., None] + dark * (1.0 - rings[..., None])
    albedo = albedo * (0.93 + 0.14 * plank_var[..., None]) * (1.0 - 0.18 * pore_mask[..., None])

    height = np.clip(0.65 * rings + 0.20 * (1.0 - pore_mask) + 0.15 * fine_warp, 0.0, 1.0)
    r0, r1 = rough_range
    rough = r0 + (r1 - r0) * (0.55 * (1.0 - rings) + 0.45 * pore_mask)

    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(height, strength=normal_strength),
        metallicRoughnessTexture=_pack_mr(rough, 0.0, out_size=min(size, 256)),
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )


def make_metal_material(
    name: str,
    base_rgb: tuple[float, float, float],
    metallic: float = 0.92,
    rough_range: tuple[float, float] = (0.24, 0.35),
    brushed: bool = True,
    normal_strength: float = 0.55,
    size: int = 256,
    seed: int = 30,
) -> PBRMaterial:
    """Brushed satin brass or matte powder-coated steel PBR material."""
    if brushed:
        grain = _tileable_fbm(size, [(0.8, 0.6), (2.5, 0.4)], seed=seed, aniso=(0.45, 16.0))
    else:
        grain = _tileable_fbm(size, [(1.0, 0.7), (3.5, 0.3)], seed=seed, aniso=(1.0, 1.0))

    base = np.array(base_rgb, dtype=np.float32)[None, None, :]
    albedo = np.clip(base * (0.94 + 0.12 * grain[..., None]), 0.0, 1.0)
    r0, r1 = rough_range
    rough = r0 + (r1 - r0) * grain

    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(grain, strength=normal_strength),
        metallicRoughnessTexture=_pack_mr(rough, metallic),
        roughnessFactor=1.0,
        metallicFactor=1.0,
    )


def make_ceramic_material(
    name: str,
    bottom_rgb: tuple[float, float, float],
    top_rgb: tuple[float, float, float],
    glossy: bool = True,
    ridges: int = 22,
    size: int = 512,
    seed: int = 40,
) -> PBRMaterial:
    """Artisanal glazed ceramic (with subtle vertical reactive gradient) or matte terracotta."""
    # PIL row 0 is v=1 (top), row size-1 is v=0 (bottom)
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]
    mottle = _tileable_fbm(size, [(6.0, 0.5), (20.0, 0.5)], seed=seed)
    speck = _tileable_fbm(size, [(0.8, 1.0)], seed=seed + 1)
    speck_mask = np.clip((speck - 0.78) / 0.22, 0.0, 1.0)

    # Subtle horizontal wheel-throwing grooves
    throwing = 0.5 + 0.5 * np.sin(2.0 * np.pi * ridges * v + (mottle - 0.5) * 1.4)
    grad = np.clip(v + (mottle - 0.5) * 0.18, 0.0, 1.0)

    bot = np.array(bottom_rgb, dtype=np.float32)[None, None, :]
    top = np.array(top_rgb, dtype=np.float32)[None, None, :]
    albedo = bot * (1.0 - grad[..., None]) + top * grad[..., None]
    albedo = albedo * (0.95 + 0.10 * mottle[..., None]) * (1.0 - 0.18 * speck_mask[..., None])

    if glossy:
        height = np.clip(0.55 * throwing + 0.30 * mottle + 0.15 * speck, 0.0, 1.0)
        rough = 0.14 + 0.11 * (1.0 - mottle) + 0.08 * speck_mask
        n_strength = 0.65
    else:
        height = np.clip(0.35 * throwing + 0.35 * mottle + 0.30 * speck, 0.0, 1.0)
        rough = 0.72 + 0.14 * speck + 0.05 * (1.0 - mottle)
        n_strength = 1.6

    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(height, strength=n_strength),
        metallicRoughnessTexture=_pack_mr(rough, 0.0, out_size=min(size, 256)),
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )


def make_leaf_material(name: str, size: int = 512, seed: int = 50) -> PBRMaterial:
    """Botanical waxy green leaf with central midrib and curved lateral venation."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, size, dtype=np.float32)[:, None]  # top=tip(v=1), bottom=base(v=0)

    du = np.abs(u - 0.5) * 2.0  # 0 at center midrib, 1 at edges
    # Tapered central midrib
    rib_w = 0.032 * (1.0 - 0.65 * v) + 0.006
    midrib = np.exp(-((du / rib_w) ** 2))

    # Lateral veins curving forward from midrib toward margins
    vein_phase = 14.0 * (v - 0.42 * np.power(du, 0.85))
    veins = np.power(0.5 + 0.5 * np.cos(2.0 * np.pi * vein_phase), 8.0) * (1.0 - 0.35 * du) * (1.0 - midrib)

    mottle = _tileable_fbm(size, [(4.0, 0.5), (16.0, 0.5)], seed=seed)
    deep_green = np.array([0.08, 0.26, 0.11], dtype=np.float32)[None, None, :]
    mid_green = np.array([0.14, 0.37, 0.15], dtype=np.float32)[None, None, :]
    vein_green = np.array([0.24, 0.46, 0.19], dtype=np.float32)[None, None, :]

    albedo = deep_green * (1.0 - mottle[..., None]) + mid_green * mottle[..., None]
    vein_mix = np.clip(midrib * 0.85 + veins * 0.40, 0.0, 1.0)[..., None]
    albedo = albedo * (1.0 - vein_mix) + vein_green * vein_mix

    height = np.clip(0.45 + 0.38 * midrib + 0.16 * veins + 0.06 * mottle, 0.0, 1.0)
    rough = 0.34 + 0.14 * (1.0 - mottle) + 0.10 * midrib

    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(height, strength=2.2),
        metallicRoughnessTexture=_pack_mr(rough, 0.0, out_size=256),
        roughnessFactor=1.0,
        metallicFactor=0.0,
        doubleSided=True,
    )


def make_soil_material(name: str, size: int = 256, seed: int = 60) -> PBRMaterial:
    """Granular dark organic potting soil."""
    n1 = _tileable_fbm(size, [(1.0, 0.6), (3.5, 0.4)], seed=seed)
    n2 = _tileable_fbm(size, [(0.6, 1.0)], seed=seed + 1)
    perlite = np.clip((n2 - 0.88) / 0.12, 0.0, 1.0)
    dark = np.array([0.11, 0.08, 0.055], dtype=np.float32)[None, None, :]
    warm = np.array([0.22, 0.15, 0.10], dtype=np.float32)[None, None, :]
    albedo = dark * (1.0 - n1[..., None]) + warm * n1[..., None]
    albedo = albedo * (1.0 - 0.6 * perlite[..., None]) + np.array([0.65, 0.60, 0.52])[None, None, :] * (0.6 * perlite[..., None])
    rough = 0.90 + 0.08 * (1.0 - n1)
    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(0.6 * n1 + 0.4 * n2, strength=3.2),
        metallicRoughnessTexture=_pack_mr(rough, 0.0),
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )


def make_pages_material(name: str, size: int = 256, seed: int = 70) -> PBRMaterial:
    """Stacked cream book pages texture."""
    y = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    lines = 0.5 + 0.5 * np.sin(2.0 * np.pi * 48.0 * y)
    noise = _tileable_fbm(size, [(1.2, 0.5), (6.0, 0.5)], seed=seed, aniso=(0.4, 6.0))
    height = np.clip(0.55 * lines + 0.45 * noise, 0.0, 1.0)
    base = np.array([0.91, 0.88, 0.81], dtype=np.float32)[None, None, :]
    albedo = np.clip(base * (0.88 + 0.16 * height[..., None]), 0.0, 1.0)
    rough = 0.84 + 0.10 * (1.0 - height)
    return PBRMaterial(
        name=name,
        baseColorTexture=_rgb_img(albedo),
        normalTexture=_height_to_normal(height, strength=1.5),
        metallicRoughnessTexture=_pack_mr(rough, 0.0),
        roughnessFactor=1.0,
        metallicFactor=0.0,
    )


def make_bulb_material(name: str = "warm_bulb") -> PBRMaterial:
    """Warm frosted LED bulb material."""
    img = _rgb_img(np.full((32, 32, 3), [1.0, 0.95, 0.84], dtype=np.float32))
    return PBRMaterial(
        name=name,
        baseColorTexture=img,
        emissiveFactor=[0.95, 0.82, 0.56],
        roughnessFactor=0.22,
        metallicFactor=0.0,
    )


# ---------------------------------------------------------------------------
# Parametric Geometry Builders (Clean Normals + Distortion-Free UVs)
# ---------------------------------------------------------------------------

def _build_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    material: PBRMaterial,
    name: str,
) -> trimesh.Trimesh:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    n = np.asarray(normals, dtype=np.float32)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(lens > 1e-8, n / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    uv = np.asarray(uvs, dtype=np.float32)
    m = trimesh.Trimesh(vertices=v, faces=f, vertex_normals=n, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    m.metadata["name"] = name
    return m


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals for a triangulated grid."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(lens, 1e-12)).astype(np.float32)


def _grid_coords_1d(half_len: float, r: float, bevel_segs: int, mid_segs: int = 2) -> np.ndarray:
    """1D coordinates in [-half_len, half_len] clustered smoothly around the bevel zone."""
    inner = max(half_len - r, 0.0)
    if r <= 1e-5 or bevel_segs <= 0:
        return np.linspace(-half_len, half_len, mid_segs + 1, dtype=np.float64)
    # Cosine-spaced points along the bevel on each side
    ang = np.linspace(0.0, np.pi * 0.5, bevel_segs + 1)
    neg = -inner - r * np.cos(ang)  # -half_len .. -inner
    pos = inner + r * np.sin(ang)   # +inner .. +half_len
    if mid_segs > 1 and inner > 1e-5:
        mid = np.linspace(-inner, inner, mid_segs + 1)[1:-1]
        return np.concatenate([neg, mid, pos])
    if inner > 1e-5:
        return np.concatenate([neg, pos])
    return np.concatenate([neg[:-1], pos])


def beveled_box(
    w: float,
    h: float,
    d: float,
    bevel: float = 0.01,
    material: PBRMaterial | None = None,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_segs: int = 3,
    mid_segs: int = 2,
    pillow: float = 0.0,
    uv_scale: float = 1.5,
    name: str = "box",
) -> trimesh.Trimesh:
    """Beveled/rounded box with crisp flat interiors, smooth beveled edges, optional pillowing, and planar UVs."""
    r = min(bevel, w * 0.48, h * 0.48, d * 0.48)
    hx, hy, hz = w * 0.5, h * 0.5, d * 0.5
    cx, cy, cz = max(hx - r, 0.0), max(hy - r, 0.0), max(hz - r, 0.0)

    xs = _grid_coords_1d(hx, r, bevel_segs, mid_segs)
    ys = _grid_coords_1d(hy, r, bevel_segs, mid_segs)
    zs = _grid_coords_1d(hz, r, bevel_segs, mid_segs)

    all_v, all_n, all_uv, all_f = [], [], [], []
    v_off = 0

    # Define 6 faces: (u_vals, v_vals, to_3d(uu, vv), axis_normal)
    # Ordered so (u_dir x v_dir) points strictly OUTWARD
    faces_spec = [
        (xs, ys, lambda uu, vv: np.stack([uu, vv, np.full_like(uu, hz)], -1), (0.0, 0.0, 1.0)),    # +Z
        (xs[::-1], ys, lambda uu, vv: np.stack([uu, vv, np.full_like(uu, -hz)], -1), (0.0, 0.0, -1.0)),  # -Z
        (zs[::-1], ys, lambda uu, vv: np.stack([np.full_like(uu, hx), vv, uu], -1), (1.0, 0.0, 0.0)),   # +X
        (zs, ys, lambda uu, vv: np.stack([np.full_like(uu, -hx), vv, uu], -1), (-1.0, 0.0, 0.0)),  # -X
        (xs, zs[::-1], lambda uu, vv: np.stack([uu, np.full_like(uu, hy), vv], -1), (0.0, 1.0, 0.0)),   # +Y
        (xs, zs, lambda uu, vv: np.stack([uu, np.full_like(uu, -hy), vv], -1), (0.0, -1.0, 0.0)),  # -Y
    ]

    core = np.array([cx, cy, cz], dtype=np.float64)

    for u_arr, v_arr, fn3d, fnorm in faces_spec:
        nu, nv = len(u_arr), len(v_arr)
        uu, vv = np.meshgrid(u_arr, v_arr)  # shape (nv, nu)
        pts = fn3d(uu, vv)  # (nv, nu, 3)

        # Planar UVs in meters
        u_uv = (uu - u_arr.min()) * uv_scale
        v_uv = (vv - v_arr.min()) * uv_scale

        # Project onto rounded box surface & analytical normal
        clamped = np.clip(pts, -core, core)
        diff = pts - clamped
        dist = np.linalg.norm(diff, axis=-1, keepdims=True)
        if r > 1e-5:
            fn_arr = np.broadcast_to(np.array(fnorm, dtype=np.float64), pts.shape)
            nrm = np.where(dist > 1e-8, diff / np.maximum(dist, 1e-8), fn_arr)
            p_out = np.where(dist > 1e-8, clamped + nrm * r, pts)
        else:
            p_out = pts
            nrm = np.broadcast_to(np.array(fnorm, dtype=np.float64), pts.shape).copy()

        # Optional cushion pillowing (smooth gentle crown on broad faces)
        if pillow > 0.0:
            un = np.clip(uu / max(abs(u_arr[0]), 1e-6), -1.0, 1.0)
            vn = np.clip(vv / max(abs(v_arr[0]), 1e-6), -1.0, 1.0)
            dome = np.cos(un * np.pi * 0.5) * np.cos(vn * np.pi * 0.5)
            # Stronger dome on +Y / +Z faces for plush cushions
            p_scale = pillow if fnorm[1] > 0.5 or fnorm[2] > 0.5 else pillow * 0.45
            p_out = p_out + nrm * (dome[..., None] * p_scale)

        # Build triangle indices for this face grid
        idx = np.arange(nu * nv, dtype=np.int64).reshape(nv, nu) + v_off
        i00 = idx[:-1, :-1].ravel()
        i10 = idx[:-1, 1:].ravel()
        i01 = idx[1:, :-1].ravel()
        i11 = idx[1:, 1:].ravel()
        tris = np.concatenate([
            np.stack([i00, i10, i11], axis=-1),
            np.stack([i00, i11, i01], axis=-1),
        ], axis=0)

        p_flat = p_out.reshape(-1, 3)
        n_flat = nrm.reshape(-1, 3)
        if pillow > 0.0:
            # Blend analytical bevel normal with pillowed surface normal so seams stay smooth
            local_tris = tris - v_off
            p_nrm = _compute_smooth_normals(p_flat, local_tris)
            # Keep edge vertices aligned with analytical rounded normal for seamless corners
            edge_mask = (np.abs(un) > 0.92) | (np.abs(vn) > 0.92)
            em = edge_mask.ravel()[:, None]
            n_flat = np.where(em, n_flat, p_nrm)

        all_v.append(p_flat)
        all_n.append(n_flat)
        all_uv.append(np.stack([u_uv.ravel(), v_uv.ravel()], axis=-1))
        all_f.append(tris)
        v_off += nu * nv

    verts = np.concatenate(all_v, axis=0)
    norms = np.concatenate(all_n, axis=0)
    uvs = np.concatenate(all_uv, axis=0)
    faces = np.concatenate(all_f, axis=0)

    # Apply rotation & translation
    if any(abs(a) > 1e-6 for a in rot_xyz):
        R = trimesh.transformations.euler_matrix(*rot_xyz)[:3, :3]
        verts = verts @ R.T
        norms = norms @ R.T
    verts = verts + np.array(pos, dtype=np.float64)

    return _build_mesh(verts, faces, norms, uvs, material, name)


def lathe_mesh(
    profile_ry: list[tuple[float, float]],
    sections: int = 48,
    material: PBRMaterial | None = None,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    uv_scale_u: float = 1.0,
    uv_scale_v: float = 1.0,
    v_normalized: bool = False,
    name: str = "lathe",
) -> trimesh.Trimesh:
    """Revolve a 2D (radius, y) profile around the +Y axis with smooth/creased normals and seamless UVs.

    Duplicate consecutive points in profile_ry to create a sharp normal crease (e.g., cylinder rim).
    Profile ordered from bottom to top gives outward-facing CCW triangles.
    """
    prof = np.asarray(profile_ry, dtype=np.float64)
    n_p = len(prof)
    r = prof[:, 0]
    y = prof[:, 1]

    # Compute arc-length v coordinate
    ds = np.sqrt(np.diff(r) ** 2 + np.diff(y) ** 2)
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    if v_normalized and arc[-1] > 1e-8:
        v_coords = (arc / arc[-1]) * uv_scale_v
    else:
        v_coords = arc * uv_scale_v

    # Compute profile normals (dr, dy) -> outward normal (nr = dy, ny = -dr)
    # Respect sharp creases where consecutive points are identical (ds < 1e-7)
    nr = np.zeros(n_p, dtype=np.float64)
    ny = np.zeros(n_p, dtype=np.float64)
    for i in range(n_p):
        prev_ok = i > 0 and ds[i - 1] > 1e-7
        next_ok = i < n_p - 1 and ds[i] > 1e-7
        tx, ty = 0.0, 0.0
        if prev_ok:
            dr0, dy0 = r[i] - r[i - 1], y[i] - y[i - 1]
            l0 = np.hypot(dr0, dy0)
            tx += dr0 / l0
            ty += dy0 / l0
        if next_ok:
            dr1, dy1 = r[i + 1] - r[i], y[i + 1] - y[i]
            l1 = np.hypot(dr1, dy1)
            tx += dr1 / l1
            ty += dy1 / l1
        ln = np.hypot(tx, ty)
        if ln > 1e-8:
            nr[i] = ty / ln
            ny[i] = -tx / ln
        else:
            nr[i], ny[i] = 1.0, 0.0

    # Revolve around Y with duplicated seam column (sections + 1)
    angles = np.linspace(0.0, 2.0 * np.pi, sections + 1, dtype=np.float64)
    ca = np.cos(angles)[None, :]  # (1, S+1)
    sa = np.sin(angles)[None, :]

    # CCW outward winding when looking from outside: x = r*sin(a), z = r*cos(a)
    vx = r[:, None] * sa
    vy = np.broadcast_to(y[:, None], (n_p, sections + 1))
    vz = r[:, None] * ca

    nx = nr[:, None] * sa
    ny_g = np.broadcast_to(ny[:, None], (n_p, sections + 1))
    nz = nr[:, None] * ca

    mean_circ = 2.0 * np.pi * max(float(np.mean(r)), 0.02)
    u_row = (angles / (2.0 * np.pi)) * (1.0 if v_normalized else mean_circ) * uv_scale_u
    uu = np.broadcast_to(u_row[None, :], (n_p, sections + 1))
    vv = np.broadcast_to(v_coords[:, None], (n_p, sections + 1))

    verts = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)
    norms = np.stack([nx, ny_g, nz], axis=-1).reshape(-1, 3)
    uvs = np.stack([uu, vv], axis=-1).reshape(-1, 2)

    cols = sections + 1
    tris = []
    for i in range(n_p - 1):
        if ds[i] < 1e-7:
            continue  # Skip degenerate crease seam
        row0 = i * cols + np.arange(sections, dtype=np.int64)
        row1 = (i + 1) * cols + np.arange(sections, dtype=np.int64)
        t1 = np.stack([row0, row0 + 1, row1 + 1], axis=-1)
        t2 = np.stack([row0, row1 + 1, row1], axis=-1)
        tris.append(t1)
        tris.append(t2)
    faces = np.concatenate(tris, axis=0)

    if any(abs(a) > 1e-6 for a in rot_xyz):
        R = trimesh.transformations.euler_matrix(*rot_xyz)[:3, :3]
        verts = verts @ R.T
        norms = norms @ R.T
    verts = verts + np.array(pos, dtype=np.float64)

    return _build_mesh(verts, faces, norms, uvs, material, name)


def tapered_cyl(
    r_bot: float,
    r_top: float,
    height: float,
    material: PBRMaterial,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 28,
    bevel: float = 0.002,
    uv_scale: float = 1.5,
    name: str = "cyl",
) -> trimesh.Trimesh:
    """Closed tapered cylinder with crisp beveled top & bottom caps, centered at y=0."""
    b = min(bevel, r_bot * 0.25, r_top * 0.25, height * 0.15)
    h2 = height * 0.5
    prof = [
        (0.0, -h2),
        (max(r_bot - b, 0.0), -h2),
        (r_bot, -h2 + b),
        (r_top, h2 - b),
        (max(r_top - b, 0.0), h2),
        (0.0, h2),
    ]
    return lathe_mesh(prof, sections=sections, material=material, pos=pos, rot_xyz=rot_xyz,
                      uv_scale_u=uv_scale, uv_scale_v=uv_scale, name=name)


def hollow_shade(
    r_bot: float,
    r_top: float,
    height: float,
    thickness: float,
    material: PBRMaterial,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sections: int = 48,
    name: str = "shade",
) -> trimesh.Trimesh:
    """Thin-walled hollow open-ended tapered lampshade (outer + inner walls + rounded rims)."""
    h2 = height * 0.5
    t = thickness
    # Outer wall bottom->top, top rim, inner wall top->bottom, bottom rim
    prof = [
        (r_bot - t, -h2),
        (r_bot, -h2),
        (r_bot, -h2),
        (r_top, h2),
        (r_top, h2),
        (r_top - t, h2),
        (r_top - t, h2),
        (r_bot - t, -h2),
        (r_bot - t, -h2),
    ]
    return lathe_mesh(prof, sections=sections, material=material, pos=pos,
                      uv_scale_u=3.0, uv_scale_v=3.0, name=name)


def curved_slat(
    width: float,
    height: float,
    thickness: float,
    bend_depth: float,
    material: PBRMaterial,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    name: str = "slat",
) -> trimesh.Trimesh:
    """Ergonomically curved wooden backrest slat (bends forward +Z at the edges)."""
    m = beveled_box(width, height, thickness, bevel=0.005, material=material,
                    bevel_segs=2, mid_segs=10, uv_scale=1.8, name=name)
    v = m.vertices.copy().astype(np.float64)
    n = m.vertex_normals.copy().astype(np.float64)
    xn = v[:, 0] / max(width * 0.5, 1e-6)
    dz = bend_depth * (xn ** 2)
    slope = 2.0 * bend_depth * v[:, 0] / max((width * 0.5) ** 2, 1e-6)
    v[:, 2] += dz
    # Rotate normals slightly around Y by atan(slope)
    ang = -np.arctan(slope)
    ca, sa = np.cos(ang), np.sin(ang)
    nx = n[:, 0] * ca + n[:, 2] * sa
    nz = -n[:, 0] * sa + n[:, 2] * ca
    n[:, 0], n[:, 2] = nx, nz
    v += np.array(pos, dtype=np.float64)
    return _build_mesh(v, m.faces, n, m.visual.uv, material, name)


def sweep_tube(
    points: np.ndarray,
    r_start: float,
    r_end: float,
    material: PBRMaterial,
    sections: int = 10,
    closed_loop: bool = False,
    name: str = "tube",
) -> trimesh.Trimesh:
    """Sweep a circular cross-section along a 3D polyline (for plant stems, piping, lamp harp)."""
    pts = np.asarray(points, dtype=np.float64)
    n_p = len(pts)
    radii = np.linspace(r_start, r_end, n_p)

    # Parallel transport frames along curve
    tangents = np.zeros_like(pts)
    for i in range(n_p):
        if closed_loop:
            t = pts[(i + 1) % n_p] - pts[(i - 1) % n_p]
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == n_p - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tangents[i] = t / max(np.linalg.norm(t), 1e-9)

    # Initial frame
    up = np.array([0.0, 1.0, 0.0]) if abs(tangents[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(tangents[0], up)
    n0 /= max(np.linalg.norm(n0), 1e-9)
    b0 = np.cross(tangents[0], n0)

    frames_n = [n0]
    frames_b = [b0]
    for i in range(1, n_p):
        ni = frames_n[-1] - np.dot(frames_n[-1], tangents[i]) * tangents[i]
        ln = np.linalg.norm(ni)
        ni = ni / ln if ln > 1e-8 else frames_n[-1]
        bi = np.cross(tangents[i], ni)
        frames_n.append(ni)
        frames_b.append(bi)

    angles = np.linspace(0.0, 2.0 * np.pi, sections + 1)
    ca, sa = np.cos(angles), np.sin(angles)

    ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(ds)])

    verts = np.zeros((n_p, sections + 1, 3), dtype=np.float64)
    norms = np.zeros((n_p, sections + 1, 3), dtype=np.float64)
    uvs = np.zeros((n_p, sections + 1, 2), dtype=np.float64)
    for i in range(n_p):
        radial = ca[:, None] * frames_n[i][None, :] + sa[:, None] * frames_b[i][None, :]
        verts[i] = pts[i][None, :] + radii[i] * radial
        norms[i] = radial
        uvs[i, :, 0] = angles / (2.0 * np.pi)
        uvs[i, :, 1] = arc[i] * 3.0

    cols = sections + 1
    tris = []
    for i in range(n_p - 1):
        r0 = i * cols + np.arange(sections, dtype=np.int64)
        r1 = (i + 1) * cols + np.arange(sections, dtype=np.int64)
        tris.append(np.stack([r0, r0 + 1, r1 + 1], axis=-1))
        tris.append(np.stack([r0, r1 + 1, r1], axis=-1))

    return _build_mesh(
        verts.reshape(-1, 3),
        np.concatenate(tris, axis=0),
        norms.reshape(-1, 3),
        uvs.reshape(-1, 2),
        material,
        name,
    )


def piping_loop(
    w: float,
    d: float,
    r_corner: float,
    tube_r: float,
    y: float,
    material: PBRMaterial,
    center_xz: tuple[float, float] = (0.0, 0.0),
    name: str = "piping",
) -> trimesh.Trimesh:
    """Rounded-rectangle welted piping cord around a cushion perimeter."""
    hw, hd = w * 0.5 - r_corner, d * 0.5 - r_corner
    corners = [
        (hw, hd, 0.0, np.pi * 0.5),
        (-hw, hd, np.pi * 0.5, np.pi),
        (-hw, -hd, np.pi, np.pi * 1.5),
        (hw, -hd, np.pi * 1.5, 2.0 * np.pi),
    ]
    pts = []
    for cx, cz, a0, a1 in corners:
        for a in np.linspace(a0, a1, 6, endpoint=False):
            pts.append([center_xz[0] + cx + r_corner * np.cos(a), y, center_xz[1] + cz + r_corner * np.sin(a)])
    pts.append(pts[0])
    return sweep_tube(np.array(pts), tube_r, tube_r, material, sections=8, closed_loop=True, name=name)


def botanical_leaf(
    length: float,
    width: float,
    arch: float,
    cup: float,
    material: PBRMaterial,
    segs_l: int = 10,
    segs_w: int = 6,
    name: str = "leaf",
) -> trimesh.Trimesh:
    """Gracefully arched, cupped botanical leaf blade with midrib crease and clean leaf UVs."""
    ts = np.linspace(0.0, 1.0, segs_l + 1)
    ss = np.linspace(-1.0, 1.0, segs_w + 1)
    tt, s_grid = np.meshgrid(ts, ss, indexing="ij")  # (segs_l+1, segs_w+1)

    # Organic leaf silhouette (broad in lower-mid, graceful pointed tip)
    outline = np.sin(np.pi * np.power(tt, 0.82)) * (1.0 - 0.14 * tt)
    x = s_grid * (width * 0.5) * outline
    z = tt * length
    # Downward graceful arch + gentle upward V-cupping from central midrib
    y = -arch * length * np.power(tt, 1.85) + cup * width * np.abs(s_grid) * outline + 0.012 * length * np.sin(np.pi * tt)

    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    uvs = np.stack([0.5 + 0.5 * s_grid, tt], axis=-1).reshape(-1, 2)

    cols = segs_w + 1
    tris = []
    for i in range(segs_l):
        r0 = i * cols + np.arange(segs_w, dtype=np.int64)
        r1 = (i + 1) * cols + np.arange(segs_w, dtype=np.int64)
        # +Y facing upward
        tris.append(np.stack([r0, r1, r1 + 1], axis=-1))
        tris.append(np.stack([r0, r1 + 1, r0 + 1], axis=-1))
    faces = np.concatenate(tris, axis=0)
    norms = _compute_smooth_normals(verts, faces)
    return _build_mesh(verts, faces, norms, uvs, material, name)


# ---------------------------------------------------------------------------
# Product Builders (True-to-Scale Metric Dimensions, Y-up, Bottom at y=0)
# ---------------------------------------------------------------------------

def sofa(W: float = 2.10, D: float = 0.92, H: float = 0.82) -> list[trimesh.Trimesh]:
    """Modern Scandinavian 3-seater sofa: bouclé upholstery, piping, throw pillows, walnut & brass legs."""
    m_fabric = make_fabric_material("sofa_boucle", (0.32, 0.39, 0.45), weave_freq=46,
                                    rough_range=(0.86, 0.96), normal_strength=2.4, size=512, seed=101)
    m_pillow = make_fabric_material("throw_pillow_oat", (0.78, 0.72, 0.63), weave_freq=38,
                                    rough_range=(0.86, 0.96), normal_strength=2.6, size=256, seed=103)
    m_walnut = make_wood_material("sofa_walnut", (0.30, 0.19, 0.12), (0.16, 0.09, 0.055),
                                  ring_freq=8.0, rough_range=(0.38, 0.50), size=256, seed=104)
    m_brass = make_metal_material("sofa_brass", (0.82, 0.68, 0.38), metallic=0.93,
                                  rough_range=(0.24, 0.34), brushed=True, size=256, seed=105)

    leg_h, plinth_h, base_h, arm_w, back_d = 0.12, 0.032, 0.19, 0.17, 0.19
    seat_h = 0.16
    seat_top = leg_h + plinth_h + base_h + seat_h
    parts: list[trimesh.Trimesh] = []

    # Recessed walnut plinth frame under sofa base
    parts.append(beveled_box(W - 0.04, plinth_h, D - 0.04, bevel=0.005, material=m_walnut,
                             pos=(0, leg_h + plinth_h * 0.5, 0), bevel_segs=2, uv_scale=1.5, name="plinth"))

    # Upholstered base deck
    parts.append(beveled_box(W - 0.01, base_h, D - 0.015, bevel=0.028, material=m_fabric,
                             pos=(0, leg_h + plinth_h + base_h * 0.5, 0), bevel_segs=3, uv_scale=2.0, name="base"))

    # Sculpted padded armrests (account for slight pillow so outer width == W, depth == D)
    arm_h = 0.62 - (leg_h + plinth_h)
    for sx in (-1, 1):
        parts.append(beveled_box(arm_w - 0.004, arm_h, D - 0.012, bevel=0.048, material=m_fabric,
                                 pos=(sx * (W * 0.5 - arm_w * 0.5), leg_h + plinth_h + arm_h * 0.5, 0),
                                 bevel_segs=4, pillow=0.005, uv_scale=2.0, name="arm"))

    # Backrest structure
    back_h = H - (leg_h + plinth_h) - 0.015
    parts.append(beveled_box(W - 2 * arm_w + 0.02, back_h, back_d, bevel=0.045, material=m_fabric,
                             pos=(0, leg_h + plinth_h + back_h * 0.5, -D * 0.5 + back_d * 0.5),
                             bevel_segs=4, uv_scale=2.0, name="back"))

    # 3 plush seat cushions (with piping!) + 3 contoured back cushions
    n = 3
    cw = (W - 2 * arm_w) / n
    seat_d = D - back_d - 0.025
    seat_y = leg_h + plinth_h + base_h + seat_h * 0.5
    seat_z = back_d * 0.5 + 0.004
    for i in range(n):
        x = -W * 0.5 + arm_w + cw * (i + 0.5)
        parts.append(beveled_box(cw - 0.012, seat_h, seat_d, bevel=0.046, material=m_fabric,
                                 pos=(x, seat_y, seat_z), bevel_segs=4, mid_segs=4, pillow=0.014,
                                 uv_scale=2.2, name="seat"))
        parts.append(piping_loop(cw - 0.028, seat_d - 0.020, 0.045, 0.0045,
                                 seat_y + seat_h * 0.5 - 0.006, m_fabric, center_xz=(x, seat_z), name="piping"))
        ch = H - seat_top - 0.020
        parts.append(beveled_box(cw - 0.022, ch, 0.16, bevel=0.056, material=m_fabric,
                                 pos=(x, seat_top + ch * 0.5 - 0.012, -D * 0.5 + back_d + 0.072),
                                 rot_xyz=(-0.10, 0.0, 0.0), bevel_segs=4, mid_segs=4, pillow=0.016,
                                 uv_scale=2.2, name="back_cushion"))

    # 2 decorative accent throw pillows nestled against armrests
    for sx in (-1, 1):
        px = sx * (W * 0.5 - arm_w - 0.16)
        parts.append(beveled_box(0.36, 0.34, 0.12, bevel=0.052, material=m_pillow,
                                 pos=(px, seat_top + 0.15, -D * 0.5 + back_d + 0.19),
                                 rot_xyz=(-0.18, -sx * 0.42, sx * 0.08),
                                 bevel_segs=4, mid_segs=4, pillow=0.022, uv_scale=2.5, name="pillow"))

    # Tapered walnut legs with brass ferrule tips (4 corners + center support)
    ferrule_h = 0.030
    wood_leg_h = leg_h - ferrule_h
    leg_positions = [
        (sx * (W * 0.5 - 0.09), sz * (D * 0.5 - 0.09))
        for sx in (-1, 1) for sz in (-1, 1)
    ] + [(0.0, 0.0)]
    for lx, lz in leg_positions:
        parts.append(tapered_cyl(0.016, 0.018, ferrule_h, m_brass,
                                 pos=(lx, ferrule_h * 0.5, lz), sections=20, bevel=0.002, name="ferrule"))
        parts.append(tapered_cyl(0.018, 0.026, wood_leg_h, m_walnut,
                                 pos=(lx, ferrule_h + wood_leg_h * 0.5, lz), sections=20, bevel=0.002, name="leg"))
    return parts


def armchair() -> list[trimesh.Trimesh]:
    """Mid-century luxury lounge armchair: warm caramel bouclé & splayed European oak legs."""
    m_fabric = make_fabric_material("berjer_camel", (0.70, 0.50, 0.33), weave_freq=44,
                                    rough_range=(0.84, 0.95), normal_strength=2.5, size=512, seed=201)
    m_oak = make_wood_material("berjer_oak", (0.68, 0.52, 0.34), (0.48, 0.33, 0.19),
                               ring_freq=9.5, rough_range=(0.40, 0.54), size=512, seed=203)

    W, D, H, leg_h = 0.86, 0.84, 0.86, 0.17
    parts: list[trimesh.Trimesh] = []

    # Oak underframe rail
    parts.append(beveled_box(W - 0.06, 0.032, D - 0.06, bevel=0.005, material=m_oak,
                             pos=(0, leg_h + 0.016, 0), bevel_segs=2, uv_scale=1.5, name="rail"))

    # Upholstered base
    parts.append(beveled_box(W - 0.02, 0.17, D - 0.02, bevel=0.035, material=m_fabric,
                             pos=(0, leg_h + 0.032 + 0.085, 0), bevel_segs=3, uv_scale=2.2, name="base"))

    # Deep crowned seat cushion + piping
    seat_y = leg_h + 0.032 + 0.17 + 0.07
    parts.append(beveled_box(W - 0.30, 0.145, D - 0.22, bevel=0.045, material=m_fabric,
                             pos=(0, seat_y, 0.070), bevel_segs=4, mid_segs=4, pillow=0.015,
                             uv_scale=2.2, name="seat"))
    parts.append(piping_loop(W - 0.32, D - 0.24, 0.042, 0.0045,
                             seat_y + 0.066, m_fabric, center_xz=(0.0, 0.070), name="piping"))

    # Contoured backrest + plump lumbar cushion
    back_h = H - (leg_h + 0.032) - 0.012
    parts.append(beveled_box(W - 0.008, back_h, 0.17, bevel=0.055, material=m_fabric,
                             pos=(0, leg_h + 0.032 + back_h * 0.5, -D * 0.5 + 0.085),
                             bevel_segs=4, mid_segs=3, pillow=0.008, uv_scale=2.2, name="back"))
    parts.append(beveled_box(W - 0.32, 0.32, 0.13, bevel=0.048, material=m_fabric,
                             pos=(0, seat_y + 0.23, -D * 0.5 + 0.22), rot_xyz=(-0.14, 0.0, 0.0),
                             bevel_segs=4, mid_segs=4, pillow=0.018, uv_scale=2.2, name="lumbar"))

    # Sculpted armrests
    arm_h = 0.62 - (leg_h + 0.032)
    for sx in (-1, 1):
        parts.append(beveled_box(0.146, arm_h, D - 0.012, bevel=0.048, material=m_fabric,
                                 pos=(sx * (W * 0.5 - 0.075), leg_h + 0.032 + arm_h * 0.5, 0),
                                 bevel_segs=4, pillow=0.006, uv_scale=2.2, name="arm"))

    # Gently splayed tapered oak legs
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(tapered_cyl(0.016, 0.026, leg_h + 0.008, m_oak,
                                     pos=(sx * (W * 0.5 - 0.09), leg_h * 0.5, sz * (D * 0.5 - 0.09)),
                                     rot_xyz=(sz * 0.06, 0.0, -sx * 0.06),
                                     sections=24, bevel=0.002, name="leg"))
    return parts


def coffee_table(W: float = 1.10, D: float = 0.60, H: float = 0.42) -> list[trimesh.Trimesh]:
    """Architectural solid-oak & matte-black powder-coated steel coffee table."""
    m_oak = make_wood_material("table_oak", (0.68, 0.51, 0.33), (0.46, 0.31, 0.18),
                               ring_freq=8.5, rough_range=(0.36, 0.50), normal_strength=1.5, size=512, seed=301)
    m_steel = make_metal_material("table_steel", (0.075, 0.078, 0.082), metallic=0.80,
                                  rough_range=(0.38, 0.48), brushed=False, normal_strength=0.6, size=256, seed=302)

    top_t = 0.036
    leg_h = H - top_t
    parts: list[trimesh.Trimesh] = []

    # Solid oak tabletop with crisp beveled edge
    parts.append(beveled_box(W, top_t, D, bevel=0.008, material=m_oak,
                             pos=(0, H - top_t * 0.5, 0), bevel_segs=3, mid_segs=2, uv_scale=1.2, name="top"))

    # Lower oak storage shelf
    parts.append(beveled_box(W - 0.11, 0.022, D - 0.11, bevel=0.004, material=m_oak,
                             pos=(0, 0.125, 0), bevel_segs=2, uv_scale=1.2, name="shelf"))

    # Matte-black steel sled-frame legs + crossbars
    lx = W * 0.5 - 0.055
    lz = D * 0.5 - 0.055
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(tapered_cyl(0.015, 0.017, leg_h, m_steel,
                                     pos=(sx * lx, leg_h * 0.5, sz * lz), sections=24, bevel=0.002, name="leg"))
        # Side horizontal bars at shelf height and under top
        parts.append(beveled_box(0.022, 0.020, D - 0.11, bevel=0.003, material=m_steel,
                                 pos=(sx * lx, 0.112, 0), bevel_segs=2, name="side_bar"))
        parts.append(beveled_box(0.022, 0.022, D - 0.11, bevel=0.003, material=m_steel,
                                 pos=(sx * lx, H - top_t - 0.011, 0), bevel_segs=2, name="top_bar"))
    # Longitudinal under-top aprons
    for sz in (-1, 1):
        parts.append(beveled_box(W - 0.11, 0.022, 0.022, bevel=0.003, material=m_steel,
                                 pos=(0, H - top_t - 0.011, sz * lz), bevel_segs=2, name="apron"))
    return parts


def floor_lamp(H: float = 1.62) -> list[trimesh.Trimesh]:
    """Designer floor lamp: stepped matte-black base, brushed brass stem, hollow linen drum shade & warm bulb."""
    m_black = make_metal_material("lamp_black", (0.07, 0.07, 0.075), metallic=0.80,
                                  rough_range=(0.36, 0.46), brushed=False, size=256, seed=401)
    m_brass = make_metal_material("lamp_brass", (0.83, 0.69, 0.39), metallic=0.94,
                                  rough_range=(0.22, 0.32), brushed=True, size=256, seed=402)
    m_linen = make_fabric_material("lamp_linen", (0.94, 0.90, 0.81), weave_freq=52,
                                   rough_range=(0.84, 0.94), normal_strength=2.0, slub=0.08,
                                   size=512, seed=403, emissive=(0.08, 0.065, 0.035))
    m_bulb = make_bulb_material("lamp_bulb")

    shade_h = 0.30
    shade_y = H - shade_h * 0.5
    parts: list[trimesh.Trimesh] = []

    # Stepped chamfered heavy metal base
    base_prof = [
        (0.0, 0.0), (0.148, 0.0), (0.152, 0.004), (0.152, 0.018),
        (0.144, 0.026), (0.042, 0.030), (0.034, 0.034), (0.0, 0.034),
    ]
    parts.append(lathe_mesh(base_prof, sections=48, material=m_black, name="base"))

    # Brass collar + slender vertical pole + upper socket
    collar_prof = [(0.013, 0.032), (0.026, 0.032), (0.022, 0.068), (0.013, 0.074)]
    parts.append(lathe_mesh(collar_prof, sections=32, material=m_brass, name="collar"))

    pole_h = H - shade_h - 0.02
    parts.append(tapered_cyl(0.012, 0.011, pole_h, m_brass,
                             pos=(0, 0.032 + pole_h * 0.5, 0), sections=28, bevel=0.001, name="pole"))

    # Lamp socket + glowing warm frosted bulb inside shade
    parts.append(tapered_cyl(0.018, 0.022, 0.055, m_brass,
                             pos=(0, H - shade_h + 0.055, 0), sections=24, bevel=0.002, name="socket"))
    bulb_t = np.linspace(0.0, np.pi, 18)
    bulb_prof = [(0.032 * np.sin(a), H - shade_h + 0.115 + 0.038 * np.cos(a)) for a in bulb_t[::-1]]
    parts.append(lathe_mesh(bulb_prof, sections=24, material=m_bulb, name="bulb"))

    # Hollow thin-walled linen shade + subtle brass top/bottom trim rings
    parts.append(hollow_shade(0.22, 0.14, shade_h, 0.004, m_linen, pos=(0, shade_y, 0), sections=56, name="shade"))
    for ry, rr in [(H - shade_h + 0.003, 0.220), (H - 0.003, 0.140)]:
        ring_p = [(rr - 0.005, ry - 0.003), (rr + 0.001, ry - 0.003),
                  (rr + 0.001, ry + 0.003), (rr - 0.005, ry + 0.003), (rr - 0.005, ry - 0.003)]
        parts.append(lathe_mesh(ring_p, sections=48, material=m_brass, name="shade_ring"))
    return parts


def bookshelf(W: float = 0.80, D: float = 0.30, H: float = 1.80) -> list[trimesh.Trimesh]:
    """Scandinavian satin-white bookcase with oak back panel, toe-kick plinth & curated books/decor."""
    m_white = make_wood_material("shelf_white", (0.93, 0.92, 0.89), (0.87, 0.86, 0.82),
                                 ring_freq=6.0, rough_range=(0.44, 0.56), normal_strength=0.6, size=256, seed=501)
    m_oak = make_wood_material("shelf_back_oak", (0.72, 0.57, 0.40), (0.56, 0.42, 0.27),
                               ring_freq=10.0, rough_range=(0.45, 0.58), normal_strength=1.1, size=512, seed=502)
    m_pages = make_pages_material("book_pages", size=256, seed=503)
    m_decor = make_ceramic_material("shelf_decor", (0.76, 0.72, 0.66), (0.86, 0.83, 0.78),
                                    glossy=False, ridges=10, size=256, seed=504)

    book_palette = [
        (0.16, 0.24, 0.34),  # deep navy
        (0.32, 0.42, 0.33),  # sage green
        (0.62, 0.31, 0.23),  # terracotta
        (0.24, 0.23, 0.22),  # charcoal
        (0.74, 0.66, 0.54),  # warm sand
        (0.46, 0.20, 0.24),  # burgundy
    ]
    book_mats = [
        make_fabric_material(f"book_{i}", col, weave_freq=64, rough_range=(0.74, 0.88),
                             normal_strength=1.4, slub=0.05, size=128, seed=510 + i)
        for i, col in enumerate(book_palette)
    ]

    t = 0.022
    plinth_h = 0.065
    parts: list[trimesh.Trimesh] = []

    # Side panels
    for sx in (-1, 1):
        parts.append(beveled_box(t, H, D, bevel=0.003, material=m_white,
                                 pos=(sx * (W * 0.5 - t * 0.5), H * 0.5, 0), bevel_segs=2, uv_scale=1.2, name="side"))
    # Recessed oak back panel
    parts.append(beveled_box(W - 2 * t + 0.006, H - plinth_h, 0.008, bevel=0.001, material=m_oak,
                             pos=(0, plinth_h + (H - plinth_h) * 0.5, -D * 0.5 + 0.008), bevel_segs=1, uv_scale=1.2, name="backpanel"))
    # Toe-kick plinth at bottom front
    parts.append(beveled_box(W - 2 * t, plinth_h, 0.020, bevel=0.002, material=m_white,
                             pos=(0, plinth_h * 0.5, D * 0.5 - 0.032), bevel_segs=2, name="toe_kick"))

    # 6 shelves (bottom above toe-kick, top cap flush at H)
    shelf_ys = [plinth_h + t * 0.5 + k * (H - plinth_h - t) / 5.0 for k in range(6)]
    for k, sy in enumerate(shelf_ys):
        sd = D if k == 5 else D - 0.012
        sz = 0.0 if k == 5 else 0.006
        sw = W if k == 5 else W - 2 * t
        parts.append(beveled_box(sw, t, sd, bevel=0.003, material=m_white,
                                 pos=(0, sy, sz), bevel_segs=2, uv_scale=1.2, name="shelf"))

    # Curated books (with separate cover + cream page block!) & minimalist ceramic vessel
    rng = np.random.default_rng(11)
    for k in range(5):
        y0 = shelf_ys[k] + t * 0.5
        x = -W * 0.5 + t + 0.025
        max_x = W * 0.5 - t - (0.24 if k % 2 == 0 else 0.16)
        while x < max_x:
            bw = float(rng.uniform(0.024, 0.044))
            bh = float(rng.uniform(0.20, 0.285))
            bd = float(rng.uniform(0.18, 0.215))
            bm = book_mats[int(rng.integers(0, len(book_mats)))]
            # Book spine & covers
            parts.append(beveled_box(bw, bh, bd, bevel=0.002, material=bm,
                                     pos=(x + bw * 0.5, y0 + bh * 0.5, 0.015), bevel_segs=1, uv_scale=3.0, name="book"))
            # Cream paper page block slightly recessed from cover edges
            parts.append(beveled_box(bw - 0.005, bh - 0.006, bd - 0.008, bevel=0.001, material=m_pages,
                                     pos=(x + bw * 0.5, y0 + bh * 0.5, 0.011), bevel_segs=1, uv_scale=4.0, name="pages"))
            x += bw + 0.0035

        # Add a small horizontal stack or ceramic bowl on alternate shelves
        if k == 2:
            bowl_prof = [(0.0, y0), (0.045, y0), (0.068, y0 + 0.035), (0.072, y0 + 0.072),
                         (0.064, y0 + 0.074), (0.056, y0 + 0.032), (0.0, y0 + 0.015)]
            parts.append(lathe_mesh(bowl_prof, sections=28, material=m_decor, pos=(0.24, 0.0, 0.01), name="decor_bowl"))
        elif k == 0 or k == 4:
            # 2 stacked horizontal art books
            for j in range(2):
                parts.append(beveled_box(0.18, 0.028, 0.21, bevel=0.002,
                                         material=book_mats[(k + j) % len(book_mats)],
                                         pos=(0.24, y0 + 0.014 + j * 0.029, 0.015), bevel_segs=1, name="hbook"))
    return parts


def dining_chair() -> list[trimesh.Trimesh]:
    """Solid oiled-walnut dining chair with ergonomic curved backrest slats & upholstered linen seat pad."""
    m_walnut = make_wood_material("chair_walnut", (0.44, 0.28, 0.16), (0.24, 0.14, 0.075),
                                  ring_freq=9.0, rough_range=(0.38, 0.52), normal_strength=1.5, size=512, seed=601)
    m_pad = make_fabric_material("chair_seat_linen", (0.80, 0.76, 0.69), weave_freq=48,
                                 rough_range=(0.86, 0.96), normal_strength=2.2, size=256, seed=602)

    W, D, H = 0.44, 0.44, 0.94
    seat_h = 0.45
    parts: list[trimesh.Trimesh] = []

    # Solid walnut seat apron frame
    parts.append(beveled_box(W, 0.036, D, bevel=0.008, material=m_walnut,
                             pos=(0, seat_h - 0.018, 0), bevel_segs=3, uv_scale=1.6, name="seat_frame"))
    # Upholstered linen seat pad resting on frame
    parts.append(beveled_box(W - 0.035, 0.032, D - 0.045, bevel=0.014, material=m_pad,
                             pos=(0, seat_h + 0.014, 0.010), bevel_segs=3, mid_segs=3, pillow=0.008,
                             uv_scale=2.5, name="seat_pad"))

    # 4 tapered turned walnut legs + H-stretcher rails
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(tapered_cyl(0.013, 0.019, seat_h - 0.01, m_walnut,
                                     pos=(sx * 0.188, (seat_h - 0.01) * 0.5, sz * 0.188),
                                     sections=20, bevel=0.002, name="leg"))
        # Side stretcher rails
        parts.append(beveled_box(0.018, 0.022, 0.36, bevel=0.003, material=m_walnut,
                                 pos=(sx * 0.188, 0.15, 0), bevel_segs=2, name="side_rail"))
        # Rear backrest stiles rising to H
        stile_h = H - seat_h
        parts.append(beveled_box(0.030, stile_h, 0.032, bevel=0.006, material=m_walnut,
                                 pos=(sx * 0.188, seat_h + stile_h * 0.5, -0.195),
                                 rot_xyz=(-0.06, 0.0, 0.0), bevel_segs=2, uv_scale=1.6, name="post"))

    # Cross stretcher rail connecting side stretchers
    parts.append(beveled_box(0.36, 0.020, 0.020, bevel=0.003, material=m_walnut,
                             pos=(0, 0.15, -0.02), bevel_segs=2, name="cross_rail"))

    # 2 ergonomically curved walnut backrest slats
    parts.append(curved_slat(0.41, 0.145, 0.020, bend_depth=0.028, material=m_walnut,
                             pos=(0, H - 0.085, -0.208), name="back_top"))
    parts.append(curved_slat(0.40, 0.095, 0.018, bend_depth=0.024, material=m_walnut,
                             pos=(0, H - 0.245, -0.198), name="back_mid"))
    return parts


def table_lamp(H: float = 0.48) -> list[trimesh.Trimesh]:
    """Boutique bedside/desk lamp: brushed brass turned base, slender neck, warm bulb & hollow linen shade."""
    m_brass = make_metal_material("tlamp_brass", (0.83, 0.69, 0.39), metallic=0.94,
                                  rough_range=(0.22, 0.32), brushed=True, size=256, seed=701)
    m_linen = make_fabric_material("tlamp_linen", (0.95, 0.92, 0.84), weave_freq=56,
                                   rough_range=(0.84, 0.94), normal_strength=2.0, slub=0.07,
                                   size=512, seed=702, emissive=(0.08, 0.065, 0.035))
    m_bulb = make_bulb_material("tlamp_bulb")

    shade_h = 0.20
    parts: list[trimesh.Trimesh] = []

    # Stepped brass base + sculptural turned lower body
    base_prof = [
        (0.0, 0.0), (0.075, 0.0), (0.078, 0.004), (0.078, 0.016),
        (0.068, 0.024), (0.032, 0.032), (0.044, 0.068), (0.036, 0.110),
        (0.016, 0.132), (0.010, 0.145), (0.010, H - shade_h + 0.025),
        (0.016, H - shade_h + 0.035), (0.016, H - shade_h + 0.062), (0.0, H - shade_h + 0.062),
    ]
    parts.append(lathe_mesh(base_prof, sections=44, material=m_brass, name="base_stem"))

    # Warm frosted bulb
    bulb_t = np.linspace(0.0, np.pi, 16)
    bulb_prof = [(0.024 * np.sin(a), H - shade_h + 0.088 + 0.028 * np.cos(a)) for a in bulb_t[::-1]]
    parts.append(lathe_mesh(bulb_prof, sections=22, material=m_bulb, name="bulb"))

    # Hollow tapered linen shade + brass trim rings
    parts.append(hollow_shade(0.15, 0.10, shade_h, 0.0035, m_linen, pos=(0, H - shade_h * 0.5, 0), sections=48, name="shade"))
    for ry, rr in [(H - shade_h + 0.0025, 0.150), (H - 0.0025, 0.100)]:
        rp = [(rr - 0.004, ry - 0.0025), (rr + 0.001, ry - 0.0025),
              (rr + 0.001, ry + 0.0025), (rr - 0.004, ry + 0.0025), (rr - 0.004, ry - 0.0025)]
        parts.append(lathe_mesh(rp, sections=44, material=m_brass, name="shade_ring"))
    return parts


def potted_plant() -> list[trimesh.Trimesh]:
    """Indoor tropical potted plant: terracotta pot + saucer, organic soil, curved woody stems & veined leaves."""
    m_pot = make_ceramic_material("terracotta", (0.72, 0.40, 0.25), (0.82, 0.49, 0.33),
                                  glossy=False, ridges=14, size=512, seed=801)
    m_soil = make_soil_material("potting_soil", size=256, seed=802)
    m_stem = make_wood_material("plant_stem", (0.28, 0.34, 0.18), (0.18, 0.22, 0.11),
                                ring_freq=6.0, rough_range=(0.72, 0.85), normal_strength=1.4, size=128, seed=803)
    m_leaf = make_leaf_material("botanical_leaf", size=512, seed=804)

    parts: list[trimesh.Trimesh] = []

    # Matching terracotta drainage saucer at y=0
    saucer_prof = [
        (0.0, 0.0), (0.112, 0.0), (0.128, 0.018), (0.128, 0.026),
        (0.120, 0.026), (0.108, 0.010), (0.0, 0.010),
    ]
    parts.append(lathe_mesh(saucer_prof, sections=40, material=m_pot, name="saucer"))

    # Wheel-thrown terracotta planter with rolled lip & recessed interior
    pot_prof = [
        (0.0, 0.010), (0.100, 0.010), (0.104, 0.016), (0.132, 0.212),
        (0.142, 0.220), (0.144, 0.242), (0.134, 0.246), (0.124, 0.242),
        (0.120, 0.205), (0.0, 0.205),
    ]
    parts.append(lathe_mesh(pot_prof, sections=44, material=m_pot, v_normalized=True, name="pot"))

    # Gently mounded organic potting soil
    soil_prof = [
        (0.122, 0.206), (0.115, 0.224), (0.075, 0.236), (0.030, 0.242), (0.0, 0.243),
    ]
    parts.append(lathe_mesh(soil_prof, sections=32, material=m_soil, name="soil"))

    # 3 branching curved woody main stems + 15 organically arranged veined botanical leaves
    rng = np.random.default_rng(17)
    golden_angle = 2.39996323  # ~137.5 deg phyllotaxis spiral
    n_leaves = 15
    for k in range(n_leaves):
        frac = k / (n_leaves - 1)  # 0 bottom .. 1 crown
        ang = k * golden_angle + float(rng.uniform(-0.18, 0.18))
        stem_h = 0.29 + frac * 0.26 + float(rng.uniform(-0.015, 0.015))
        spread = (0.095 - 0.055 * frac) + float(rng.uniform(-0.012, 0.012))

        # Curved petiole/stem from soil to leaf base
        s_pts = np.array([
            [0.012 * np.cos(ang), 0.225, 0.012 * np.sin(ang)],
            [spread * 0.45 * np.cos(ang), 0.225 + (stem_h - 0.225) * 0.55, spread * 0.45 * np.sin(ang)],
            [spread * np.cos(ang), stem_h, spread * np.sin(ang)],
        ])
        parts.append(sweep_tube(s_pts, 0.0055, 0.0028, m_stem, sections=8, name="stem"))

        # Curved pointed botanical leaf growing outward from stem tip
        leaf_len = float(0.175 - 0.045 * frac + rng.uniform(-0.015, 0.015))
        leaf_wid = float(leaf_len * rng.uniform(0.50, 0.60))
        leaf = botanical_leaf(leaf_len, leaf_wid, arch=float(rng.uniform(0.24, 0.36)),
                              cup=float(rng.uniform(0.08, 0.14)), material=m_leaf, name="leaf")
        # Pitch upward more near the crown, droop gracefully near the bottom
        pitch = -0.15 - 0.55 * frac + float(rng.uniform(-0.10, 0.10))
        roll = float(rng.uniform(-0.16, 0.16))
        # Rotate leaf (+Z forward) to point outward along (cos(ang), sin(ang)): apply pitch/roll then yaw around Y
        yaw = np.arctan2(np.cos(ang), np.sin(ang))
        R = trimesh.transformations.euler_matrix(pitch, roll, yaw, axes="sxyz")
        # Re-compose cleanly: first pitch around X, roll around Z, then yaw around Y
        R = (trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
             @ trimesh.transformations.rotation_matrix(pitch, [1, 0, 0])
             @ trimesh.transformations.rotation_matrix(roll, [0, 0, 1]))
        T = trimesh.transformations.translation_matrix(s_pts[-1])
        leaf.apply_transform(T @ R)
        parts.append(leaf)

    return parts


def vase() -> list[trimesh.Trimesh]:
    """Artisanal wheel-thrown glazed ceramic amphora vase with foot ring, swelling belly & hollow throat."""
    m_glaze = make_ceramic_material("cobalt_glaze", (0.11, 0.22, 0.36), (0.28, 0.47, 0.62),
                                    glossy=True, ridges=26, size=512, seed=901)

    # Smooth organic amphora silhouette (height = 0.30m, max radius = 0.07m -> 0.14m diameter)
    t_outer = np.linspace(0.0, 1.0, 42)
    y_outer = 0.008 + t_outer * 0.292
    # Swelling lower-mid belly tapering gracefully to a narrow neck and gently flared lip
    r_outer = (
        0.040
        + 0.031 * np.sin(np.pi * np.power(t_outer, 0.72))
        - 0.019 * np.exp(-(((t_outer - 0.84) / 0.11) ** 2))
        + 0.014 * np.power(np.clip((t_outer - 0.82) / 0.18, 0.0, 1.0), 1.6)
    )
    # Normalize max radius strictly to 0.070m so diameter = 0.140m
    r_outer = r_outer * (0.070 / float(r_outer.max()))

    # Build full profile: foot ring at y=0 -> outer curve -> rounded lip -> hollow inner throat
    profile = [(0.0, 0.004), (0.036, 0.004), (0.042, 0.0), (0.046, 0.0), (0.048, 0.008)]
    profile.extend(zip(r_outer.tolist(), y_outer.tolist()))
    r_lip = float(r_outer[-1])
    profile.extend([
        (r_lip - 0.003, 0.300),
        (r_lip - 0.007, 0.297),
        (r_lip - 0.009, 0.260),
        (0.026, 0.180),
        (0.0, 0.160),
    ])
    body = lathe_mesh(profile, sections=64, material=m_glaze, uv_scale_u=1.0, uv_scale_v=1.0,
                      v_normalized=True, name="vase")
    return [body]


# ---------------------------------------------------------------------------
# Catalog Definition & Build Pipeline
# ---------------------------------------------------------------------------

# placement: floor = stands on the floor; surface = small item that goes onto tables/counters
PRODUCTS = [
    ("koltuk-3lu", "3'lü Koltuk", sofa, "Koltuk", 18999, "floor"),
    ("berjer", "Berjer", armchair, "Koltuk", 7499, "floor"),
    ("orta-sehpa", "Orta Sehpa", coffee_table, "Sehpa", 3299, "floor"),
    ("lambader", "Lambader", floor_lamp, "Aydınlatma", 1899, "floor"),
    ("kitaplik", "Kitaplık", bookshelf, "Depolama", 4599, "floor"),
    ("sandalye", "Ahşap Sandalye", dining_chair, "Sandalye", 1499, "floor"),
    ("masa-lambasi", "Masa Lambası", table_lamp, "Aydınlatma", 899, "surface"),
    ("saksi-bitki", "Saksı Bitki", potted_plant, "Dekorasyon", 649, "surface"),
    ("vazo", "Seramik Vazo", vase, "Dekorasyon", 399, "surface"),
]


def _normalize_ground_and_center(parts: list[trimesh.Trimesh]) -> None:
    """Shift parts in-place so min.y == 0.0 exactly and X/Z bounding box is centered at 0."""
    lo = np.min([p.bounds[0] for p in parts], axis=0)
    hi = np.max([p.bounds[1] for p in parts], axis=0)
    cx = (lo[0] + hi[0]) * 0.5
    cz = (lo[2] + hi[2]) * 0.5
    shift = np.array([-cx, -lo[1], -cz], dtype=np.float64)
    for p in parts:
        p.apply_translation(shift)


def build(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    catalog = []
    for pid, name, fn, cat, price, placement in PRODUCTS:
        parts = fn()
        _normalize_ground_and_center(parts)
        scene = trimesh.Scene()
        for k, part in enumerate(parts):
            scene.add_geometry(part, node_name=f"{part.metadata.get('name', 'part')}_{k}")
        lo, hi = scene.bounds
        path = out / f"{pid}.glb"
        scene.export(path, file_type="glb", include_normals=True, unitize_normals=True)
        size = (hi - lo).tolist()
        catalog.append({
            "id": pid,
            "name": name,
            "category": cat,
            "price_try": price,
            "model": f"{pid}.glb",
            "size_m": [round(s, 3) for s in size],
            "placement": placement,
            "source": "sample",
        })
        kb = path.stat().st_size / 1024.0
        print(f"{pid:12s} {size[0]:.3f} × {size[2]:.3f} × {size[1]:.3f} m  minY={lo[1]:+.4f}  ({kb:.1f} KB)")
    (out / "products.json").write_text(json.dumps({"products": catalog}, ensure_ascii=False, indent=2))
    return catalog


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "../web/public/products"))
