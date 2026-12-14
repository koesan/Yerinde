"""Regression coverage for variant identity and photo-derived finish fidelity."""

import json

import numpy as np
import trimesh

from oda3d.product import fetch, images
from oda3d.product.bake import _harmonic
from oda3d.product.extract import extract
from oda3d.product.service import ProductService, product_id


POANG = "https://www.ikea.com/us/en/p/poaeng-armchair-s59305928/"
POANG_BLACK = "/us/en/p/poaeng-armchair-birch-veneer-knisa-black-s79305927/#content"


def ikea_picker():
    def option(title, url, selected=False):
        return {"title": title, "url": url, "isSelected": selected,
                "valueImage": {"url": "/us/en/images/products/swatch.jpg"}}

    state = {"productStylePickerProps": {"variationStyles": [
        {"code": "COVER", "allOptions": [
            option("Knisa light beige", POANG, True), option("Knisa black", POANG_BLACK),
            option("Unrelated", "https://example.com/p/not-a-chair-12345678/"),
        ]},
        {"code": "SIZE", "allOptions": [option("Large", POANG), option("Small", POANG_BLACK)]},
    ]}}
    return (
        '<script type="application/ld+json">{"@type":"Product","name":"POÄNG armchair"}</script>'
        f'<script type="text/hydrate">{json.dumps(state)}</script>'
    )


def test_ikea_exposes_explicit_finish_options(monkeypatch):
    monkeypatch.setattr(fetch, "get_json", lambda *args, **kwargs: None)
    info = extract(POANG, ikea_picker(), log=lambda _: None)
    variants = ProductService._metadata("ikea-s59305928", info, {})["variants"]
    assert [v["sku"] for v in variants] == ["s59305928", "s79305927"]
    assert [v["selected"] for v in variants] == [True, False]
    assert variants[1] == {
        "name": "Knisa black", "url": "https://www.ikea.com" + POANG_BLACK.split("#")[0],
        "group": "Cover", "sku": "s79305927", "color_hex": None, "selected": False,
        "swatch_url": "https://www.ikea.com/us/en/images/products/swatch.jpg",
    }


def test_cached_retailer_models_gain_metadata_without_a_redownload(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    folder = service._dir("ikea-s59305928")
    folder.mkdir()
    (folder / "model.glb").write_bytes(b"already cached")
    service._write(folder.name, {"stage": "retailer", "source_url": POANG, "model": "/saved.glb"})
    monkeypatch.setattr(fetch, "fetch", lambda url, **kw: fetch.Page(url, ikea_picker(), "fixture"))
    job = service.submit_url(POANG)
    service._fast.shutdown(wait=True)
    saved = service.status(job["id"])["product"]
    assert saved["variants"][1]["sku"] == "s79305927"
    assert saved["model"] == "/saved.glb"
    assert (folder / "model.glb").read_bytes() == b"already cached"


def test_schema_variants_use_the_selected_products_gallery_and_distinct_cache_keys():
    root = "https://example.com/chair"
    group = {"@type": "ProductGroup", "name": "Chair", "variesBy": ["https://schema.org/color"],
             "hasVariant": [
                 {"@type": "Product", "color": "White", "url": "?variant=1", "image": "/white.jpg"},
                 {"@type": "Product", "color": "Black", "url": "?variant=2", "image": "/black.jpg",
                  "colorHex": "#101014"},
             ]}
    page = f'<script type="application/ld+json">{json.dumps(group)}</script>'
    info = extract(f"{root}?variant=2", page)
    assert info.images == ["https://example.com/black.jpg"]
    assert info.variants[1].selected and info.variants[1].color_hex == "#101014"
    assert product_id(f"{root}?variant=1") != product_id(f"{root}?variant=2")


def test_finish_match_rejects_light_neutral_and_warm_options():
    def swatch(rgb):
        image = np.full((32, 32, 4), 255, np.uint8)
        image[..., :3] = rgb
        image[:5, :, 3] = 0  # Transparent edge must not influence the reference.
        return image

    black = swatch([39, 38, 43])
    assert images.matching_finish(black, swatch([47, 45, 50]))
    assert not images.matching_finish(black, swatch([115, 115, 115]))
    assert not images.matching_finish(black, swatch([75, 43, 26]))


def test_unseen_components_get_the_photo_color_instead_of_singular_fill():
    a = trimesh.creation.box()
    b = a.copy()
    b.apply_translation([3, 0, 0])
    mesh = trimesh.util.concatenate([a, b])
    color = np.zeros((len(mesh.vertices), 3))
    color[0] = [31, 33, 39]
    confidence = np.zeros(len(mesh.vertices))
    confidence[0] = 1
    result = _harmonic(mesh, color, confidence, np.array([39, 38, 43], np.float32))
    np.testing.assert_allclose(result[:len(a.vertices)], np.tile(color[0], (len(a.vertices), 1)))
    np.testing.assert_array_equal(result[len(a.vertices):], np.tile([39, 38, 43], (len(b.vertices), 1)))
