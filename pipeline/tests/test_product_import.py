"""Regression tests for product-link extraction, queue isolation and provider deadlines."""

import json
import subprocess
import sys
import threading

import trimesh

from oda3d.product import fetch, generators, images
from oda3d.product.extract import extract
from oda3d.product.service import ProductService, canonical_url

KIVIK = "https://www.ikea.com/us/en/p/kivik-sofa-grann-bomstad-black-80519531/"
POANG = "https://www.ikea.com/us/en/p/poaeng-armchair-s59305928/"
POANG_GLB = "https://web-api.ikea.com/us/en/rotera/static/models/59305928-mini.glb"


def product_page(sku, name, **extra):
    product = {"@type": "Product", "sku": sku, "name": name, **extra}
    return f'<script type="application/ld+json">{json.dumps(product)}</script>'


def test_normalization_strips_anchors_but_keeps_store_queries():
    assert canonical_url(" HTTPS://www.ikea.com/us/en/p/kivik-80519531/?utm_source=share#content ") == (
        "https://www.ikea.com/us/en/p/kivik-80519531/"
    )
    assert canonical_url("shop.example.com/item?variant=red#description") == "https://shop.example.com/item?variant=red"


def test_rotera_uses_one_locale_lookup_and_handles_no_model(monkeypatch):
    calls = []

    def lookup(url, **kwargs):
        calls.append(url)
        if url.endswith("/80519531/"):
            return None  # HTTP 204 for this exact US KIVIK item.
        return {
            "modelUrl": POANG_GLB,
            "measurements": [{"measurementType": key, "value": v}
                             for key, v in zip(("width", "height", "depth"), (680, 1000, 820))],
        }

    monkeypatch.setattr(fetch, "get_json", lookup)
    assert extract(KIVIK, product_page("805.195.31", "KIVIK")).model_url is None
    chair = extract(POANG, product_page("S59305928", "POÄNG"))
    assert chair.model_url == POANG_GLB
    assert chair.model_dims == [0.68, 1.0, 0.82]
    assert calls == [f"https://web-api.ikea.com/us/en/rotera/data/model/{sku}/" for sku in ("80519531", "59305928")]


def test_embedded_model_belongs_to_the_requested_sku(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("An embedded model should not require an API lookup.")

    monkeypatch.setattr(fetch, "get_json", unexpected)
    html = (
        '<model-viewer src="https://www.ikea.com/models/80519531.glb"></model-viewer>'
        + product_page("593.059.28", "POÄNG", subjectOf={"contentUrl": POANG_GLB + "?v=1#preview"})
    )
    assert extract(POANG, html).model_url == POANG_GLB + "?v=1"


def test_retailer_import_works_while_the_model_queue_is_busy(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    gate = threading.Event()
    busy = service._model.submit(gate.wait)
    monkeypatch.setenv("ODA3D_GEN_ORDER", "retailer,free")
    monkeypatch.setattr(fetch, "fetch", lambda url, **kw: fetch.Page(
        url, product_page("59305928", "POÄNG", model=POANG_GLB), "test"))
    glb = trimesh.creation.box(extents=[0.68, 1.0, 0.82]).export(file_type="glb")
    monkeypatch.setattr(fetch, "get_bytes", lambda *args, **kwargs: glb)

    def reject_gallery(*args, **kwargs):
        raise AssertionError("The retailer path should not wait for photo segmentation.")

    monkeypatch.setattr(images, "download_gallery", reject_gallery)
    try:
        job = service.submit_url(POANG + "#content")
        service._fast.shutdown(wait=True)
        result = service.status(job["id"])
        assert not busy.done()
        assert result["status"] == "done"
        assert result["stage_code"] == "complete"
        assert result["product"]["stage"] == "retailer"
        assert result["product"]["provider"] == "Retailer GLB"
        assert result["product"]["size_m"] == [0.68, 1.0, 0.82]
    finally:
        gate.set()
        service._model.shutdown(wait=True)
        service._texture.shutdown(wait=True)


def test_slow_texture_job_does_not_block_the_next_provider(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    gate = threading.Event()
    busy = service._texture.submit(gate.wait)
    monkeypatch.setattr(fetch, "fetch", lambda url, **kw: fetch.Page(url, product_page("", "Chair"), "test"))
    monkeypatch.setattr(service, "_fast_model", lambda job, pid, *args: service._write(
        pid, {"stage": "proxy", "model": "/preview.glb"}))
    monkeypatch.setattr(service, "_texture_model", lambda *args: None)
    monkeypatch.setattr(generators, "generate", lambda inp, **kw: generators.GenResult(
        inp.work / "raw.glb", False, "Shape provider", 0))
    try:
        jobs = [service.submit_url(f"https://shop.example.com/chair/{i}") for i in range(2)]
        service._fast.shutdown(wait=True)
        service._model.shutdown(wait=True)
        assert not busy.done()
        assert [service.status(job["id"])["stage_code"] for job in jobs] == ["texture_queue", "texture_queue"]
    finally:
        gate.set()
        service._texture.shutdown(wait=True)


def test_stalled_provider_is_killed_and_the_chain_advances(tmp_path, monkeypatch):
    slow = generators.HFSpaceShape("example/stalled", "Stalled", timeout_s=0.25)

    class NextProvider(generators.Generator):
        name = "Next"

        def generate(self, inp, log=print):
            return generators.GenResult(inp.work / "next.glb", True, self.name, 0)

    run = subprocess.run
    attempts = []

    def simulate_stalled_client(cmd, **kwargs):
        attempts.append(cmd)
        return run([sys.executable, "-c", "import time; time.sleep(20)"], **kwargs)

    monkeypatch.setattr(generators.subprocess, "run", simulate_stalled_client)
    monkeypatch.setattr(generators, "ordered", lambda _: [slow, NextProvider()])
    messages = []
    result = generators.generate(generators.GenInput(tmp_path / "cutout.png", tmp_path), log=messages.append)
    assert result.provider == "Next"
    assert len(attempts) == 1
    assert any("Stalled timed out after 0.25s" in message for message in messages)
    assert not list(tmp_path.glob("provider-*"))


def test_amazon_url_normalization_and_extraction():
    from oda3d.product import preview
    from oda3d.product.service import product_id

    raw_url = "https://www.amazon.com/Mid-Century-Velvet-Accent-Chair/dp/B09XYZ1234/ref=sr_1_2?th=1&psc=1&qid=1700000"
    assert canonical_url(raw_url) == "https://www.amazon.com/Mid-Century-Velvet-Accent-Chair/dp/B09XYZ1234"
    assert product_id(raw_url) == "amazon-b09xyz1234"

    amazon_html = """
    <html><head><title>Amazon.com: Mid-Century Velvet Accent Chair - Emerald Green</title></head>
    <body>
      <span id="productTitle">Mid-Century Modern Velvet Accent Chair, Emerald Green</span>
      <div id="corePriceDisplay_desktop_feature_div">
        <span class="a-price"><span class="a-offscreen">$249.99</span></span>
      </div>
      <img id="landingImage" data-old-hires="https://m.media-amazon.com/images/I/71chair.jpg" />
      <table id="productDetails_techSpec_section_1">
        <tr><th>Product Dimensions</th><td>31.5"D x 28.5"W x 34.5"H</td></tr>
        <tr><th>Color</th><td>Emerald Green</td></tr>
        <tr><th>Material</th><td>Velvet, Walnut Wood</td></tr>
      </table>
      <div id="wayfinding-breadcrumbs_feature_div">
        <a>Home &amp; Kitchen</a><a>Furniture</a><a>Living Room Furniture</a><a>Chairs</a>
      </div>
    </body></html>
    """
    info = extract(raw_url, amazon_html)
    assert info.title == "Mid-Century Modern Velvet Accent Chair, Emerald Green"
    assert info.price == 249.99
    assert info.currency == "USD"
    assert info.images == ["https://m.media-amazon.com/images/I/71chair.jpg"]
    # 28.5 in -> 0.7239 m, 34.5 in -> 0.8763 m, 31.5 in -> 0.8001 m
    assert abs(info.dims.width - 0.7239) < 1e-3
    assert abs(info.dims.height - 0.8763) < 1e-3
    assert abs(info.dims.depth - 0.8001) < 1e-3
    assert preview.classify(info.title, info.category, raw_url)[0] == "armchair"
    assert preview.finish_color([], info.title, specs=info.specs) == "#2F5E49"
    assert preview.finish_material([], info.title, specs=info.specs) == "velvet"


def test_general_furniture_site_falls_back_to_styled_category_glb(tmp_path, monkeypatch):
    service = ProductService(tmp_path / "products", tmp_path)
    url = "https://www.wayfair.com/furniture/pdp/walnut-coffee-table-w12345.html"
    html = """
    <html><head>
      <meta property="og:title" content="Soren Solid Walnut Coffee Table | Wayfair" />
      <meta property="og:image" content="https://assets.wfcdn.com/im/table.jpg" />
      <script type="application/ld+json">{
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Soren Solid Walnut Coffee Table",
        "color": "Walnut",
        "material": "Solid Wood",
        "offers": {"@type": "Offer", "price": "389.00", "priceCurrency": "USD"}
      }</script>
    </head><body>
      <table>
        <tr><th>Overall Dimensions</th><td>48 in. W x 24 in. D x 18 in. H</td></tr>
      </table>
    </body></html>
    """
    monkeypatch.setattr(fetch, "fetch", lambda u, **kw: fetch.Page(u, html, "test"))
    # Even when photo gallery download fails, the category mesh preview must succeed cleanly.
    monkeypatch.setattr(images, "download_gallery", lambda *args, **kwargs: [])
    try:
        job = service.submit_url(url)
        service._fast.shutdown(wait=True)
        result = service.status(job["id"])
        prod = result["product"]
        assert prod is not None
        assert prod["stage"] == "preview"
        assert prod["preview_kind"] == "table"
        assert prod["preview_color"] == "#694935"
        assert prod["preview_material"] == "wood"
        assert prod["price"] == 389.0
        assert prod["currency"] == "USD"
        # 48 in = 1.2192 m, 18 in = 0.4572 m, 24 in = 0.6096 m
        assert abs(prod["size_m"][0] - 1.2192) < 1e-3
        assert abs(prod["size_m"][1] - 0.4572) < 1e-3
        assert abs(prod["size_m"][2] - 0.6096) < 1e-3
        glb_path = tmp_path / "products" / prod["id"] / "preview.glb"
        assert glb_path.is_file()
        mesh = trimesh.load(glb_path, force="mesh")
        assert abs(mesh.extents[0] - 1.2192) < 1e-2
        assert abs(mesh.extents[1] - 0.4572) < 1e-2
        assert abs(mesh.extents[2] - 0.6096) < 1e-2
        assert abs(mesh.bounds[0][1]) < 1e-4
    finally:
        service._model.shutdown(wait=True)
        service._texture.shutdown(wait=True)

