"""Instant stand-in model: the product photo's silhouette extruded to the real depth (< 1 s).

From the front it looks exactly like the product photo; its bounding box is the real W x H x D, so fit checks,
collisions and placement are already correct while the real 3D model is still being made. The texture is the
photo projected straight through (sides and back carry the edge colors, like a solid object).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .images import bleed_rgb


def silhouette_polygon(alpha: np.ndarray, max_pts: int = 400):
    """Largest outline with its holes (gaps between chair legs stay open), simplified."""
    fg = (alpha > 127).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hier = hier[0]
    polys = []
    area_min = fg.sum() * 0.002
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or cv2.contourArea(c) < area_min:
            continue  # holes are handled with their parent
        eps = 0.0025 * cv2.arcLength(c, True)
        outer = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(outer) < 3:
            continue
        holes = []
        k = hier[i][2]
        while k != -1:
            h = cnts[k]
            if cv2.contourArea(h) > area_min * 2:
                hh = cv2.approxPolyDP(h, eps, True)[:, 0, :]
                if len(hh) >= 3:
                    holes.append(hh)
            k = hier[k][0]
        p = Polygon(outer, holes).buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    poly = unary_union(polys)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    tol = 0.5
    while len(poly.exterior.coords) > max_pts and tol < 20:
        poly = poly.simplify(tol, preserve_topology=True)
        tol *= 1.6
    return poly


def build_proxy(rgba: np.ndarray, size_m: tuple[float, float, float], out: Path) -> Path:
    """rgba: square cut-out; size_m: (W, H, D). Writes a GLB (+Y up, front +Z, origin on the floor center)."""
    W, H, D = size_m
    poly_px = silhouette_polygon(rgba[..., 3])
    hgt, wid = rgba.shape[:2]
    if poly_px is None:  # no outline: a plain box with the photo on the front
        poly_px = Polygon([(0, 0), (wid, 0), (wid, hgt), (0, hgt)])
    x0, y0, x1, y1 = poly_px.bounds
    sx, sy = W / max(x1 - x0, 1), H / max(y1 - y0, 1)

    def to_m(p):  # pixels (y down) -> meters (y up, floor at 0, centered in x)
        return Polygon([((x - (x0 + x1) / 2) * sx, (y1 - y) * sy) for x, y in p.exterior.coords],
                       [[((x - (x0 + x1) / 2) * sx, (y1 - y) * sy) for x, y in r.coords] for r in p.interiors])

    poly = to_m(poly_px).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    mesh = trimesh.creation.extrude_polygon(poly, height=D)
    mesh.apply_translation([0, 0, -D / 2])
    v = mesh.vertices
    # straight-through projection of the photo: u from x, v from y
    u = ((v[:, 0] / sx) + (x0 + x1) / 2) / wid
    vv = 1.0 - (y1 - v[:, 1] / sy) / hgt
    tex = bleed_rgb(rgba)
    # sides/back: slightly darker so the stand-in reads as a solid object, not a photo card
    img = Image.fromarray(tex)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.85)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.stack([u, vv], 1), material=mat)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Scene(mesh).export(out)
    return out
