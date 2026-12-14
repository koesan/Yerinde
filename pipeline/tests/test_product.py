"""Product-from-link pipeline: dimension parsing, page extraction, stand-in, photo texture, normalization.
Synthetic inputs only (no network)."""

import json

import numpy as np
import pytest
import trimesh

from oda3d.product import dims as D
from oda3d.product.extract import extract
from oda3d.product.fetch import looks_blocked
from oda3d.product.service import canonical_url, product_id


# ------------------------------------------------------------------ dimensions

@pytest.mark.parametrize("text,expect", [
    ("80 x 40 x 75 cm (G x D x Y)", {"w": 0.8, "d": 0.4, "h": 0.75}),
    ("W 80 x D 40 x H 75 cm", {"w": 0.8, "d": 0.4, "h": 0.75}),
    ("55D x 60G x 84Y santimetre", {"w": 0.6, "d": 0.55, "h": 0.84}),
    ("Genişlik 75 x Derinlik 80 x Yükseklik 105 cm", {"w": 0.75, "d": 0.8, "h": 1.05}),
    ("1200x600x750 mm", {"w": 1.2, "d": 0.6, "h": 0.75}),
])
def test_triples(text, expect):
    t = D.parse_triple(text)
    for k, v in expect.items():
        assert t[k] == pytest.approx(v)


def test_no_size_without_context():
    assert D.parse_triple("3 x 2") is None


def test_outer_size_block_wins_over_seat_and_package():
    text = """Dıştan Dışa Ölçüler
    Yerden Yükseklik: 105 cm
    Genişlik: 72 cm
    Derinlik: 80 cm
    Oturma Alanı Ölçüleri
    Yerden Yükseklik : 46 cm
    Genişlik : 55 cm
    Paket ölçüleri: 95x65x10 cm"""
    d = D.from_text(text)
    assert (d.width, d.height, d.depth) == (0.72, 1.05, 0.8)


def test_inch_fractions_and_seat_fields():
    d = D.extract_dims([("Width", '26 3/4 "'), ("Depth", '32 1/4 "'), ("Height", '39 3/8 "'), ("Seat width", '22 "')])
    assert d.width == pytest.approx(0.6794, abs=1e-3)
    assert d.height == pytest.approx(1.0001, abs=1e-3)
    assert d.depth == pytest.approx(0.8191, abs=1e-3)


def test_spec_noise_is_not_a_size():
    d = D.extract_dims([("En Çok Satanlar Sıralaması", "3.408. sırada"), ("Ürün Boyutları", "80 x 40 x 75 cm; 12 kg"),
                        ("Paket Boyutları", "90 x 50 x 20 cm")])
    assert (d.width, d.height, d.depth) == (0.8, 0.75, 0.4)


def test_diameter_fills_width_and_depth():
    d = D.extract_dims([("Çap", "40 cm"), ("Yükseklik", "160 cm")])
    assert (d.width, d.height, d.depth) == (0.4, 1.6, 0.4)


def test_category_default():
    assert D.category_default("Ev > Mobilya > Köşe Koltuk")[0][1] == pytest.approx(0.85)
    assert D.category_default("Masa Lambası")[1] == "surface"


# ------------------------------------------------------------------ page extraction

def _page(product: dict, body: str = "") -> str:
    return (f'<html><head><title>X</title><script type="application/ld+json">{json.dumps(product)}</script>'
            f'</head><body>{body}</body></html>')


def test_extract_jsonld_product():
    html = _page({"@context": "https://schema.org", "@type": "Product", "name": "Orta Sehpa",
                  "brand": {"@type": "Brand", "name": "Ahşap Co"},
                  "image": ["https://cdn.example.com/a.jpg", "https://cdn.example.com/b.jpg"],
                  "offers": {"@type": "Offer", "price": "3299.90", "priceCurrency": "TRY"},
                  "additionalProperty": [{"@type": "PropertyValue", "name": "Genişlik", "unitText": "90 cm"},
                                         {"@type": "PropertyValue", "name": "Derinlik", "value": "60 cm"}]},
                 body="<div class='product-description'><p>Yükseklik: 45 cm</p></div>")
    info = extract("https://shop.example.com/orta-sehpa-p-123", html)
    assert info.title == "Orta Sehpa" and info.brand == "Ahşap Co"
    assert info.price == pytest.approx(3299.9) and info.currency == "TRY"
    assert info.images[:2] == ["https://cdn.example.com/a.jpg", "https://cdn.example.com/b.jpg"]
    assert (info.dims.width, info.dims.height, info.dims.depth) == (0.9, 0.45, 0.6)


def test_extract_spec_table_and_breadcrumb():
    crumbs = {"@context": "https://schema.org", "@type": "BreadcrumbList", "itemListElement": [
        {"@type": "ListItem", "position": 1, "item": {"@id": "/", "name": "Ana Sayfa"}},
        {"@type": "ListItem", "position": 2, "item": {"@id": "/m", "name": "Mobilya"}},
        {"@type": "ListItem", "position": 3, "item": {"@id": "/k", "name": "Kitaplık"}}]}
    html = (f'<html><head><meta property="og:title" content="Kitaplık 5 Raflı">'
            f'<meta property="og:image" content="https://cdn.example.com/k.jpg">'
            f'<script type="application/ld+json">{json.dumps(crumbs)}</script></head><body>'
            '<table><tr><th>Genişlik</th><td>80 cm</td></tr><tr><th>Yükseklik</th><td>180 cm</td></tr>'
            '<tr><th>Derinlik</th><td>30 cm</td></tr></table></body></html>')
    info = extract("https://shop.example.com/kitaplik", html)
    assert info.category == "Mobilya > Kitaplık"
    assert (info.dims.width, info.dims.height, info.dims.depth) == (0.8, 1.8, 0.3)


def test_block_page_detection():
    assert looks_blocked(503, "<html>Üzgünüz</html>")
    assert looks_blocked(200, "<html><script>bm-verify</script></html>")
    assert not looks_blocked(200, "<html><title>Berjer</title>" + "x" * 50000 + "</html>")


def test_product_ids():
    assert product_id("https://www.trendyol.com/a/b-p-863332062?merchantId=1") == "trendyol-863332062"
    assert product_id("https://www.amazon.com.tr/dp/B0H9M8V21F") == "amazon-b0h9m8v21f"
    assert product_id("https://www.ikea.com/us/en/p/poaeng-armchair-s59305928/") == "ikea-s59305928"
    assert canonical_url("www.trendyol.com/a/b-p-1?x=2&utm_source=share") == "https://www.trendyol.com/a/b-p-1?x=2"


# ------------------------------------------------------------------ stand-in, texture, normalization

def _chair_cutout(size=256):
    """RGBA: a seat + back + four legs (holes between the legs), orange."""
    a = np.zeros((size, size), np.uint8)
    a[60:150, 70:90] = 255      # back
    a[130:160, 70:190] = 255    # seat
    for x in (72, 110, 150, 182):
        a[160:220, x:x + 6] = 255  # legs
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 200, 110, 40
    rgba[..., 3] = a
    return rgba


def test_proxy_has_real_size(tmp_path):
    from oda3d.product.proxy import build_proxy

    out = build_proxy(_chair_cutout(), (0.6, 0.85, 0.55), tmp_path / "proxy.glb")
    m = trimesh.load(out, force="mesh")
    assert np.allclose(m.extents, [0.6, 0.85, 0.55], atol=0.01)
    assert m.bounds[0][1] == pytest.approx(0, abs=1e-6)  # stands on the floor
    assert abs(m.bounds.mean(0)[0]) < 1e-3 and abs(m.bounds.mean(0)[2]) < 1e-3


def test_complete_dims():
    from oda3d.product.normalize import complete_dims

    size, est = complete_dims({"width": 0.75, "height": 1.05}, [1.7, 1.9, 1.9], (0.85, 1.0, 0.9))
    assert size[:2] == [0.75, 1.05] and est == {"depth": "oran"}
    # a photo from above makes a corner sofa 2.4 m tall: the typical height wins
    size, est = complete_dims({"width": 3.0, "depth": 1.0}, [200, 160, 67], (2.8, 0.85, 1.9))
    assert size[1] == pytest.approx(0.85) and est["height"] == "tipik"


def test_orient_and_scale_rotated_box(tmp_path):
    from oda3d.product.normalize import orient, scale_to

    box = trimesh.creation.box([2.0, 0.8, 0.9])   # a sofa, long along x
    box.apply_transform(trimesh.transformations.rotation_matrix(np.radians(30), [0, 1, 0]))
    box.apply_translation([0.3, 0.5, -0.2])
    src = tmp_path / "raw.glb"
    trimesh.Scene(box).export(src)
    o = orient(src, tmp_path / "base.glb", wd_ratio=2.1 / 0.9)
    b = trimesh.load(tmp_path / "base.glb", force="mesh")
    assert b.extents[0] == pytest.approx(2.0, abs=0.02) and b.extents[2] == pytest.approx(0.9, abs=0.02)
    assert b.bounds[0][1] == pytest.approx(0, abs=1e-6)
    assert abs(o["yaw_deg"]) <= 45.5
    scale_to(tmp_path / "base.glb", tmp_path / "model.glb", [2.1, 0.85, 0.95])
    m = trimesh.load(tmp_path / "model.glb", force="mesh")
    assert np.allclose(m.extents, [2.1, 0.85, 0.95], atol=1e-3)


def test_bake_projects_the_photo(tmp_path):
    from oda3d.product.bake import bake_from_photo

    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.9)
    src = tmp_path / "shape.glb"
    trimesh.Scene(sphere).export(src)
    size = 256
    yy, xx = np.mgrid[:size, :size]
    disc = (xx - 128) ** 2 + (yy - 128) ** 2 < 100 ** 2
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., 0] = np.where(xx < 128, 220, 30)   # left half red, right half blue (seen from +Z)
    rgba[..., 2] = np.where(xx < 128, 30, 220)
    rgba[..., 3] = disc * 255
    info = bake_from_photo(src, rgba, tmp_path / "tex.glb", faces=4000, tex=256)
    assert info["photo_fit_iou"] > 0.9
    m = trimesh.load(tmp_path / "tex.glb", force="mesh")
    img = np.array(m.visual.material.baseColorTexture.convert("RGB"))
    uv = m.visual.uv
    front = m.vertex_normals[:, 2] > 0.7
    px = np.clip((uv[:, 0] * 255).astype(int), 0, 255)
    py = np.clip(((1 - uv[:, 1]) * 255).astype(int), 0, 255)
    col = img[py, px].astype(int)
    left = front & (m.vertices[:, 0] < -0.3)
    right = front & (m.vertices[:, 0] > 0.3)
    assert (col[left, 0] > col[left, 2]).mean() > 0.9     # the left of the shape got the photo's red
    assert (col[right, 2] > col[right, 0]).mean() > 0.9


def test_mirror_plane_only_for_symmetric_shapes():
    from oda3d.product.bake import mirror_plane

    box = trimesh.creation.box((0.8, 0.9, 0.6))
    box.apply_translation([0.1, 0.45, 0])
    box = box.subdivide().subdivide()
    x = mirror_plane(box)
    assert x is not None and abs(x - 0.1) < 0.01             # finds the plane, wherever the shape sits
    bump = trimesh.creation.box((0.3, 0.3, 0.3))
    bump.apply_translation([0.65, 0.2, 0])                   # an arm on one side only
    lopsided = trimesh.util.concatenate([box, bump.subdivide().subdivide()])
    assert mirror_plane(lopsided) is None


def test_harmonic_fill_blends_the_seen_colours():
    from oda3d.product.bake import _harmonic

    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    z = m.vertices[:, 2]
    col = np.zeros((len(m.vertices), 3))
    col[z > 0.5] = [200, 40, 40]          # seen front: red
    col[z < -0.5] = [40, 40, 200]         # seen back: blue
    conf = (np.abs(z) > 0.5).astype(float)
    out = _harmonic(m, col, conf, np.array([120, 40, 120]))
    assert np.allclose(out[conf > 0], col[conf > 0])          # seen colours stay
    mid = np.abs(z) < 0.1
    assert np.all((out[mid, 0] > 60) & (out[mid, 0] < 180))   # the unseen band is a smooth blend, no holes
    assert np.all(np.abs(out[mid, 0] + out[mid, 2] - 240) < 20)


def _webp_glb(tmp_path):
    """A textured GLB whose texture is stored as EXT_texture_webp (as the TRELLIS.2 Space exports it)."""
    import io
    import json
    import struct

    from PIL import Image

    box = trimesh.creation.box((1, 1, 1))
    tex = np.zeros((32, 32, 3), np.uint8)
    tex[..., 0] = 200
    box.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(0).random((len(box.vertices), 2)),
                                               image=Image.fromarray(tex))
    p = tmp_path / "png.glb"
    trimesh.Scene(box).export(p)
    data = p.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jlen])
    blen = struct.unpack_from("<I", data, 20 + jlen)[0]
    bin_ = bytearray(data[28 + jlen:28 + jlen + blen])
    im = js["images"][0]
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, "WEBP", lossless=True)
    webp = buf.getvalue()
    bin_ += b"\0" * ((-len(bin_)) % 4)
    js["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(webp)})
    bin_ += webp
    bin_ += b"\0" * ((-len(bin_)) % 4)
    im["bufferView"], im["mimeType"] = len(js["bufferViews"]) - 1, "image/webp"
    for t in js["textures"]:
        t["extensions"] = {"EXT_texture_webp": {"source": t.pop("source")}}
    js["extensionsUsed"] = js.get("extensionsUsed", []) + ["EXT_texture_webp"]
    js["buffers"][0]["byteLength"] = len(bin_)
    jb = json.dumps(js).encode()
    jb += b" " * ((-len(jb)) % 4)
    out = tmp_path / "webp.glb"
    out.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(jb) + len(bin_)) + struct.pack("<I", len(jb)) + b"JSON"
                    + jb + struct.pack("<I", len(bin_)) + b"BIN\0" + bytes(bin_))
    return out


def test_glb_webp_textures_become_png(tmp_path):
    from oda3d.product.generators import glb_webp_to_png

    p = _webp_glb(tmp_path)
    assert glb_webp_to_png(p) == 1
    assert glb_webp_to_png(p) == 0                     # nothing left to convert
    m = trimesh.load(p, force="mesh")
    img = np.array(m.visual.material.baseColorTexture.convert("RGB"))
    assert img.shape[:2] == (32, 32) and np.all(img[..., 0] == 200)


def test_ikea_bed_length_is_depth(monkeypatch):
    """IKEA gives beds width + length (no depth): the length is the depth, not a copy of the width."""
    from bs4 import BeautifulSoup

    from oda3d.product import extract as E, fetch

    def fake(url, **k):
        if "/exists/" in url:
            return {"exists": True}
        return {"modelUrl": "https://example.invalid/m.glb", "measurements": [
            {"measurementType": "length", "value": 2110}, {"measurementType": "height", "value": 1000},
            {"measurementType": "width", "value": 1680}, {"measurementType": "mattress width", "value": 1520}]}

    monkeypatch.setattr(fetch, "get_json", fake)
    info = E.ProductInfo(url="https://www.ikea.com/us/en/p/malm-bed-frame-white-luroey-s29009482/", site="ikea.com")
    E.ikea(info, BeautifulSoup("", "lxml"), "")
    assert info.model_dims == [1.68, 1.0, 2.11]
