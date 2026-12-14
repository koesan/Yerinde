"""Regression coverage for category previews and exact-finish model promotion."""

import json
import shutil
import threading

import numpy as np
import pytest
import trimesh
from PIL import Image

from oda3d.product import fetch, generators, images, normalize, preview
from oda3d.product.extract import extract
from oda3d.product.service import ProductService, product_id


BEIGE = "https://www.ikea.com/us/en/p/saltsjoebaden-3-seat-sofa-vittangi-light-beige-white-s99656599/"
RED = "https://www.ikea.com/us/en/p/saltsjoebaden-3-seat-sofa-tonerud-red-brown-s49627533/"
LILLE = "https://www.ikea.com/us/en/p/lillesaeter-sofa-axvall-off-white-40619085/"
WRONG_GLB = "https://www.ikea.com/models/49627533-mini.glb"


def page(url, title, *, model=None):
    sku = url.rstrip("/").rsplit("-", 1)[-1]
    product = {"@type": "Product", "sku": sku, "url": url, "name": title, "category": "Three-seat sofas",
               **{k: {"value": v, "unitCode": "CMT"} for k, v in zip(("width", "height", "depth"), (205, 90, 88))}}
    if model:
        product["model"] = model
    return f'<script type="application/ld+json">{json.dumps(product)}</script>'


def stop(service):
    service._fast.shutdown(wait=True)
    service._model.shutdown(wait=True)
    service._texture.shutdown(wait=True)


@pytest.mark.parametrize(("url", "title", "expected"), [
    (BEIGE, "SALTSJÖBADEN 3-seat sofa - Vittangi light beige/white", "#D7C8B2"),
    (LILLE, "LILLESÄTER Sofa - Axvall off-white", "#E6DFD2"),
])
def test_missing_retailer_and_photos_still_return_a_category_preview(tmp_path, monkeypatch, url, title, expected):
    service = ProductService(tmp_path / "products", tmp_path)
    monkeypatch.setattr(fetch, "fetch", lambda u, **kw: fetch.Page(u, page(u, title), "fixture"))
    monkeypatch.setattr(fetch, "get_json", lambda *args, **kw: None)
    job = service.submit_url(url)
    stop(service)
    state = service.status(job["id"])
    prod = state["product"]
    assert state["status"] == "done" and state["stage_code"] == "preview_only"
    assert prod["stage"] == "preview" and prod["preview_kind"] == "sofa"
    assert prod["model_status"] == "failed" and prod["provider"] is None
    assert prod["preview_color"] == expected
    assert "/preview.glb?" in prod["model"]
    folder = service._dir(prod["id"])
    assert not (folder / "proxy.glb").exists() and not (folder / "model.glb").exists()
    mesh = trimesh.load(folder / "preview.glb", force="scene")
    assert len(mesh.geometry) > 4
    np.testing.assert_allclose(mesh.extents, [2.05, .90, .88], atol=1e-6)
    assert mesh.bounds[0][1] == pytest.approx(0, abs=1e-6)


def test_category_metadata_prioritizes_the_item_over_broad_breadcrumbs():
    assert preview.classify("POÄNG armchair", "Sofas > Chairs")[0] == "armchair"
    assert preview.classify("Köşe Koltuk")[0] == "sectional"
    assert preview.classify("Unspecified", url=LILLE)[0] == "sofa"
    assert preview.classify("Unknown product")[0] == "generic"


def test_sibling_redirect_is_not_cached_as_the_requested_finish(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    monkeypatch.setattr(fetch, "fetch", lambda *args, **kw: fetch.Page(RED, page(RED, "Red sofa"), "fixture"))
    job = service.submit_url(BEIGE)
    stop(service)
    assert "different product or finish" in service.status(job["id"])["error"]
    assert service.get(product_id(BEIGE)) is None


def test_query_finish_is_part_of_recognized_retailer_cache_identity():
    for root in ("https://www.amazon.com/dp/B012345678", "https://www.trendyol.com/chair-p-123456", BEIGE):
        red = product_id(root + "?variant=red")
        assert red == product_id(root + "?utm_source=share&variant=red#content")
        assert red != product_id(root + "?variant=blue")
        assert red != product_id(root)
    assert product_id(RED) != product_id(BEIGE)


def test_sibling_retailer_glb_is_not_used_even_when_rotera_returns_it(monkeypatch):
    monkeypatch.setattr(fetch, "get_json", lambda *args, **kw: {"modelUrl": WRONG_GLB})
    candidate = extract(BEIGE, page(RED, "Sibling sofa", model=WRONG_GLB) +
                        page(BEIGE, "Selected sofa", model=WRONG_GLB))
    assert candidate.title == "Selected sofa"
    assert candidate.model_url is None


def test_valid_background_glb_promotes_the_same_product_after_a_bad_asset(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    enter = threading.Event()
    release = threading.Event()
    attempts = []
    title = "SALTSJÖBADEN 3-seat sofa - Vittangi light beige/white"
    own_glb = "https://www.ikea.com/models/99656599-mini.glb"
    monkeypatch.setattr(fetch, "fetch", lambda url, **kw: fetch.Page(url, page(url, title, model=own_glb), "fixture"))
    monkeypatch.setattr(fetch, "get_bytes", lambda *args, **kw: b"not a GLB from the retailer")
    monkeypatch.setenv("ODA3D_GEN_ORDER", "retailer,fixture")

    def prepare(job, d, info, log):
        (d / "images").mkdir()
        cutout = Image.new("RGBA", (16, 16), (198, 185, 164, 255))
        cutout.save(d / "images" / "input.png")
        cutout.save(d / "images" / "cutout.png")
        return {"preview_color": "#C6B9A4"}

    class Blob(generators.Generator):
        name, kind = "Silhouette extrusion", "fixture"

        def generate(self, inp, log=print):
            attempts.append(self.name)
            enter.set()
            assert release.wait(10)
            raw = inp.work / "blob.glb"
            trimesh.creation.box(extents=[2.05, .9, .88]).export(raw)
            return generators.GenResult(raw, True, self.name, 0)

    class Shape(generators.Generator):
        name, kind = "Usable shape", "fixture"

        def generate(self, inp, log=print):
            attempts.append(self.name)
            raw = inp.work / "shape.glb"
            preview.build("sofa", "#C6B9A4", [2.05, .9, .88], raw)
            return generators.GenResult(raw, False, self.name, 0)

    from oda3d.product import bake

    monkeypatch.setattr(service, "_prepare_photos", prepare)
    monkeypatch.setattr(generators, "PROVIDERS", [generators.RetailerGLB(), Blob(), Shape()])
    monkeypatch.setattr(images, "other_views", lambda *args, **kwargs: [])
    monkeypatch.setattr(bake, "bake_from_photo", lambda src, rgba, dst, **kw: shutil.copyfile(src, dst))
    try:
        job = service.submit_url(BEIGE)
        assert enter.wait(10)
        first = service.status(job["id"])
        assert first["status"] == "ready" and first["product"]["stage"] == "preview"
        assert first["product"]["model_status"] == "running"
        service.resize(first["product"]["id"], [210, 91, 89])
    finally:
        release.set()
        stop(service)
    last = service.status(job["id"])
    assert attempts == ["Silhouette extrusion", "Usable shape"]
    assert last["status"] == "done" and last["product"]["stage"] == "3d"
    assert last["product"]["provider"] == "Usable shape"
    assert last["product"]["id"] == first["product"]["id"]
    assert last["product"]["size_m"] == [2.10, .91, .89]
    assert last["product"]["model"] != first["product"]["model"]
    assert "/model.glb?" in last["product"]["model"]
    assert last["product"]["preview_color"] == first["product"]["preview_color"]


def test_restart_removes_legacy_proxy_reference_and_preserves_a_retailer_model(tmp_path):
    root = tmp_path / "products"
    legacy = root / product_id(BEIGE)
    retailer = root / product_id(LILLE)
    for folder in (legacy, retailer):
        folder.mkdir(parents=True)
    (legacy / "product.json").write_text(json.dumps({
        "id": legacy.name, "name": "SALTSJÖBADEN 3-seat sofa", "source_url": BEIGE,
        "size_m": [2.05, .90, .88], "stage": "proxy", "model": "/userproducts/legacy/proxy.glb?v=1",
        "model_status": "running",
    }), encoding="utf-8")
    (retailer / "product.json").write_text(json.dumps({
        "id": retailer.name, "name": "LILLESÄTER Sofa", "source_url": LILLE, "stage": "retailer",
        "model_status": "done", "model": "/userproducts/exact/model.glb?v=1",
    }), encoding="utf-8")
    (retailer / "model.glb").write_bytes(b"untouched")
    service = ProductService(root, tmp_path)
    stop(service)
    prod = service.get(legacy.name)
    assert prod["stage"] == "preview" and prod["model_status"] == "failed"
    assert prod["preview_kind"] == "sofa" and prod["size_m"] == [2.05, .90, .88]
    assert (legacy / "preview.glb").is_file()
    assert service.get(retailer.name)["model"] == "/userproducts/exact/model.glb?v=1"
    assert (retailer / "model.glb").read_bytes() == b"untouched"


def test_generated_furniture_slab_is_not_refined_but_retailer_geometry_is_trusted(tmp_path):
    glb = tmp_path / "box.glb"
    trimesh.creation.box().export(glb)
    with pytest.raises(ValueError, match="extruded silhouette"):
        normalize.validate_geometry(glb, seating=True, generated=True)
    normalize.validate_geometry(glb, seating=True, generated=False)
