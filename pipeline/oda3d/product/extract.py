"""Product info from a shop page: name, price, gallery, spec pairs, description, real dimensions.

Generic first (works on most shops): schema.org Product in JSON-LD (also nested in @graph or in embedded
state), OpenGraph tags, spec tables (<table>, <dl>, label/value element pairs) and description blocks.
Per-site adapters add what the generic pass misses:
    trendyol.com      JSON-LD (additionalProperty uses unitText for the value), full-size gallery
    hepsiburada.com   embedded redux state (gallery with size template, categories, price)
    amazon.*          #productTitle, colorImages gallery (hiRes), prodDetTable / overview rows, bullets
    ikea.com          retailer 3D model + exact measurements (mm) for the item number
"""

from __future__ import annotations

import html as htmlmod
import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from . import dims as dimsmod
from .fetch import site_of
from .variants import Variant, ikea_sku, ikea_variants, same_link, schema_variants


@dataclass
class ProductInfo:
    url: str
    site: str
    title: str = ""
    brand: str = ""
    price: float | None = None
    currency: str = ""
    category: str = ""
    images: list[str] = field(default_factory=list)
    specs: list[tuple[str, str]] = field(default_factory=list)
    description: str = ""
    model_url: str | None = None            # retailer's own 3D model (GLB), if any
    model_dims: list[float] | None = None   # its exact size [w, h, d] in meters
    dims: dimsmod.Dims = field(default_factory=dimsmod.Dims)
    variants: list[Variant] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["dims"] = self.dims.to_json()
        d["specs"] = [list(p) for p in self.specs[:60]]
        return d


# ------------------------------------------------------------------ helpers

def _text(el) -> str:
    """Element text with line breaks at block boundaries (keeps 'Genişlik: 72 cm' lines apart)."""
    if el is None:
        return ""
    for br in el.find_all(["br"]):
        br.replace_with("\n")
    for b in el.find_all(["p", "li", "div", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "table", "ul"]):
        b.insert_before("\n")
        b.insert_after("\n")
    t = el.get_text(" ")
    t = re.sub(r"[ \t ‎‏]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def _clean(s) -> str:
    return re.sub(r"\s+", " ", htmlmod.unescape(str(s or ""))).strip()


def _abs(url: str, base: str) -> str:
    url = (url or "").strip()
    if url.startswith("//"):
        return "https:" + url
    return urljoin(base, url)


def _add_images(info: ProductInfo, urls, base: str) -> None:
    seen = {re.sub(r"[?#].*$", "", u) for u in info.images}
    for u in urls or []:
        if not isinstance(u, str) or not u.strip():
            continue
        u = _abs(u, base)
        if not re.match(r"https?://", u) or re.search(r"\.(svg|gif)(\?|$)|sprite|logo|icon|placeholder", u, re.I):
            continue
        key = re.sub(r"[?#].*$", "", u)
        if key not in seen:
            seen.add(key)
            info.images.append(u)


def _add_spec(info: ProductInfo, k, v) -> None:
    k, v = _clean(k).strip(" :‎"), _clean(v).strip(" :‎")
    if not k or not v or len(k) > 60 or len(v) > 200 or k == v:
        return
    if (k, v) not in info.specs:
        info.specs.append((k, v))


def _price(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"[^\d.,]", "", str(v))
    if not s:
        return None
    if "," in s and "." in s:  # 15.511,36 (TR) or 1,299.00 (EN)
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def _currency_from_text(text: str | None, url: str = "") -> str:
    s = str(text or "")
    host = (urlparse(url).hostname or "").lower()
    if "₺" in s or re.search(r"\b(?:TRY|TL)\b", s, re.I):
        return "TRY"
    if "€" in s or re.search(r"\bEUR\b", s, re.I):
        return "EUR"
    if "£" in s or re.search(r"\bGBP\b", s, re.I):
        return "GBP"
    if "¥" in s or re.search(r"\bJPY\b", s, re.I):
        return "JPY"
    if "$" in s or re.search(r"\bUSD\b", s, re.I):
        if host.endswith(".ca"):
            return "CAD"
        if host.endswith(".com.au"):
            return "AUD"
        return "USD"
    return _domain_currency(url)


def _domain_currency(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith(".com.tr") or host.endswith(".tr"):
        return "TRY"
    if host.endswith(".co.uk"):
        return "GBP"
    if host.endswith(".ca"):
        return "CAD"
    if host.endswith(".com.au"):
        return "AUD"
    if host.endswith(".co.jp"):
        return "JPY"
    if host.endswith(".se"):
        return "SEK"
    if host.endswith(".pl"):
        return "PLN"
    if any(host.endswith(tld) for tld in (".de", ".fr", ".es", ".it", ".nl")):
        return "EUR"
    if host.endswith(".com"):
        return "USD"
    return ""


def _is_amazon_site(site: str) -> bool:
    return site.startswith("amazon.") or site in {"a.co", "amzn.to", "amzn.eu"}
def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _is_product(d: dict) -> bool:
    t = d.get("@type")
    return t == "Product" or (isinstance(t, list) and "Product" in t) or t == "ProductGroup"


def _qv(q) -> float | None:
    """schema.org QuantitativeValue -> meters."""
    if not isinstance(q, dict):
        v, _ = dimsmod.parse_value(str(q)) if q else (None, None)
        return v
    try:
        val = float(str(q.get("value")).replace(",", "."))
    except (TypeError, ValueError):
        return None
    unit = str(q.get("unitCode") or q.get("unitText") or "cm").upper()
    return {"MMT": val / 1000, "MM": val / 1000, "CMT": val / 100, "CM": val / 100, "MTR": val, "M": val,
            "INH": val * 0.0254, "IN": val * 0.0254}.get(unit, val / 100)


# ------------------------------------------------------------------ generic

def _jsonld_blocks(soup: BeautifulSoup) -> list:
    out = []
    for s in soup.find_all("script", type=re.compile("ld\\+json", re.I)):
        raw = s.string or s.get_text() or ""
        try:
            out.append(json.loads(raw))
        except Exception:
            try:  # some shops leave raw newlines / trailing commas
                out.append(json.loads(re.sub(r",\s*([}\]])", r"\1", raw.replace("\n", " "))))
            except Exception:
                continue
    return out


def apply_jsonld_product(info: ProductInfo, p: dict, base: str) -> None:
    info.title = info.title or _clean(p.get("name"))
    b = p.get("brand") or p.get("manufacturer")
    if isinstance(b, list):
        b = b[0] if b else ""
    info.brand = info.brand or _clean(b.get("name") if isinstance(b, dict) else b)
    img = p.get("image")
    urls: list = []
    for it in img if isinstance(img, list) else [img]:
        if isinstance(it, str):
            urls.append(it)
        elif isinstance(it, dict):
            cu = it.get("contentUrl") or it.get("url")
            urls.extend(cu if isinstance(cu, list) else [cu])
    _add_images(info, urls, base)
    offers = p.get("offers")
    for o in offers if isinstance(offers, list) else [offers]:
        if isinstance(o, dict) and info.price is None:
            spec = o.get("priceSpecification")
            spec_price = spec.get("price") if isinstance(spec, dict) else None
            spec_curr = spec.get("priceCurrency") if isinstance(spec, dict) else None
            raw_price = o.get("price") or o.get("lowPrice") or spec_price
            info.price = _price(raw_price)
            info.currency = info.currency or str(o.get("priceCurrency") or spec_curr or "")
            if info.price is not None and not info.currency:
                info.currency = _currency_from_text(str(raw_price or ""), base)
    info.category = info.category or _clean(p.get("category"))
    for key, label in (("color", "Color"), ("material", "Material")):
        val = p.get(key)
        if isinstance(val, list):
            val = ", ".join(_clean(v) for v in val if v)
        if isinstance(val, str) and val.strip():
            _add_spec(info, label, val)
    for ap in p.get("additionalProperty") or []:
        if isinstance(ap, dict):
            _add_spec(info, ap.get("name"), ap.get("value") if ap.get("value") not in (None, "") else ap.get("unitText"))
    for ax in ("width", "height", "depth"):
        v = _qv(p.get(ax))
        if v:
            info.dims.set(ax, v, "spec", f"schema.org {ax}")
    desc = _clean(p.get("description"))
    if desc and desc not in info.description:
        info.description = (info.description + "\n" + desc).strip()


def generic(info: ProductInfo, soup: BeautifulSoup, html: str) -> None:
    base = info.url
    blocks = _jsonld_blocks(soup)
    products = [node for block in blocks for node in _walk(block) if _is_product(node)]
    if products:
        page = urlparse(base)
        expected_sku = ikea_sku(page.path) if info.site == "ikea.com" else None

        def rank(node):
            url = node.get("url")
            target = _abs(url, base) if isinstance(url, str) else None
            if expected_sku:
                target_sku = ikea_sku(urlparse(target).path) if target else None
                sku = re.sub(r"[^s0-9]", "", str(node.get("sku") or "").lower())
                if (target_sku and target_sku != expected_sku) or (
                    re.fullmatch(r"s?\d{8}", sku) and sku.lstrip("s") != expected_sku.lstrip("s")
                ):
                    return -1
                if sku.lstrip("s") == expected_sku.lstrip("s") or target_sku == expected_sku:
                    return 3
            if target and same_link(target, base):
                return 2
            return int(node.get("@type") != "ProductGroup")

        selected = max(products, key=rank)
        if rank(selected) >= 0:
            apply_jsonld_product(info, selected, base)
        if not info.title:
            family = next((node for node in products if node.get("@type") == "ProductGroup"
                           and isinstance(node.get("hasVariant"), list) and selected in node["hasVariant"]), {})
            info.title = _clean(family.get("name"))
    for block in blocks:
        for d in _walk(block):  # breadcrumb -> category (decides typical sizes and placement)
            if isinstance(d, dict) and d.get("@type") == "BreadcrumbList" and not info.category:
                names = []
                for it in d.get("itemListElement") or []:
                    if isinstance(it, dict):
                        n = it.get("name") or (it.get("item") or {}).get("name") if isinstance(it.get("item"), dict) else it.get("name")
                        if n:
                            names.append(_clean(n))
                info.category = " > ".join(n for n in names[1:] if n and n != info.title)
    # OpenGraph / meta
    def meta(prop):
        m = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        return m.get("content") if m else None
    info.title = info.title or _clean(meta("og:title") or meta("twitter:title") or (soup.title.string if soup.title else ""))
    if not info.images or not any(option.selected for option in info.variants):
        _add_images(
            info,
            [m.get("content") for m in soup.find_all("meta", attrs={"property": "og:image"})]
            + [m.get("content") for m in soup.find_all("meta", attrs={"name": "twitter:image"})],
            base,
        )
    if info.price is None:
        raw_meta_price = meta("product:price:amount") or meta("og:price:amount")
        if raw_meta_price is None:
            price_el = soup.select_one('[itemprop="price"]')
            if price_el is not None:
                raw_meta_price = price_el.get("content") or price_el.get_text(" ", strip=True)
        info.price = _price(raw_meta_price)
        curr_el = soup.select_one('[itemprop="priceCurrency"]')
        raw_curr = meta("product:price:currency") or meta("og:price:currency") or (
            curr_el.get("content") or curr_el.get_text(" ", strip=True) if curr_el else ""
        )
        info.currency = info.currency or raw_curr or (_currency_from_text(raw_meta_price, base) if info.price is not None else "")
    for prop, label in (("color", "Color"), ("material", "Material")):
        el = soup.select_one(f'[itemprop="{prop}"]')
        if el is not None:
            _add_spec(info, label, el.get("content") or el.get_text(" ", strip=True))
    if not info.model_url and info.site != "ikea.com":
        mv = soup.select_one("model-viewer[src]")
        if mv and isinstance(mv.get("src"), str):
            cand = _abs(mv.get("src"), base)
            if urlparse(cand).scheme == "https" and urlparse(cand).path.lower().endswith(".glb"):
                info.model_url = cand
    # spec tables: <tr><th>k</th><td>v</td></tr>, <dt>k</dt><dd>v</dd>
    for tr in soup.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)
        if len(cells) == 2:
            _add_spec(info, cells[0].get_text(" "), cells[1].get_text(" "))
    for dt in soup.find_all("dt"):
        dd = dt.find_next_sibling("dd")
        if dd:
            _add_spec(info, dt.get_text(" "), dd.get_text(" "))
    # label/value element pairs for size words (obfuscated class names: compare texts, not classes)
    label_re = re.compile(r"^\s*(genişlik|yükseklik|derinlik|uzunluk|en|boy|çap|ölçüler|boyutlar|ürün boyutları|"
                          r"ürün ölçüleri|boyut/ebat|ebat|width|height|depth|length|diameter|dimensions|"
                          r"product dimensions|item dimensions|size)\s*:?\s*$", re.I)
    for el in soup.find_all(string=label_re):
        node = el.parent
        for _ in range(2):
            sib = node.find_next_sibling() if node else None
            if sib is not None:
                val = sib.get_text(" ", strip=True)
                if re.search(r"\d", val) and len(val) < 120:
                    _add_spec(info, el, val)
                    break
            node = node.parent if node is not None else None
    # description blocks
    parts = []
    for el in soup.select('[id*="escription" i], [class*="escription" i], [id*="feature-bullets"], '
                          '[class*="product-detail" i], [class*="productDetail" i], [id*="productDetail" i], '
                          '[class*="ozellik" i], [id*="ozellik" i]'):
        if el.name in ("script", "style", "meta", "link") or el.find_parent(attrs={"class": re.compile("review|comment|yorum", re.I)}):
            continue
        t = _text(el)
        if 8 < len(t) < 20000 and not any(t in p for p in parts):
            parts = [p for p in parts if p not in t] + [t]
    if parts:
        info.description = (info.description + "\n" + "\n".join(parts)).strip()


# ------------------------------------------------------------------ site adapters

def trendyol(info: ProductInfo, soup: BeautifulSoup, html: str) -> None:
    # gallery: full-size images live in the JSON-LD; the page state has the same list ('images':[...])
    m = re.search(r'"images":\s*(\["/[^\]]+\])', html)
    if m:
        try:
            _add_images(info, ["https://cdn.dsmcdn.com" + p for p in json.loads(m.group(1))], info.url)
        except Exception:
            pass
    # spec attributes from the embedded state ("key":{"name":..},"value":{"name":..})
    for k, v in re.findall(r'"key":\{"id":\d+,"name":"([^"]{1,60})"\},"value":\{"id":\d+,"name":"([^"]{1,120})"\}', html):
        _add_spec(info, json.loads(f'"{k}"'), json.loads(f'"{v}"'))
    info.images = [re.sub(r"/mnresize/\d+/\d+/", "/", u) for u in info.images]


def hepsiburada(info: ProductInfo, soup: BeautifulSoup, html: str) -> None:
    s = soup.find("script", id="reduxStore")
    if not s:
        return
    try:
        st = json.loads(s.string or s.get_text())
    except Exception:
        return
    p = (st.get("productState") or {}).get("product") or {}
    info.title = _clean(p.get("name")) and f"{_clean(p.get('brand'))} {_clean(p.get('name'))}".strip() or info.title
    info.brand = info.brand or _clean(p.get("brand"))
    media = [m for m in p.get("media") or [] if not m.get("isVideo")]
    media.sort(key=lambda m: m.get("showOrder", 0))
    sized = [m["url"].replace("{size}", str(min(int(m.get("maxZoomSize") or 1500), 1500))) for m in media if m.get("url")]
    if sized:  # the JSON-LD has small (375 px) webp copies: use the full-size gallery first
        info.images = []
        _add_images(info, sized, info.url)
    pr = (p.get("prices") or [{}])[0]
    if pr.get("value"):
        info.price, info.currency = float(pr["value"]), "TRY"
    cats = [c.get("categoryName") for c in p.get("categories") or [] if c.get("categoryName")]
    if cats:
        info.category = " > ".join(cats)


def amazon(info: ProductInfo, soup: BeautifulSoup, html: str) -> None:
    t = soup.select_one("#productTitle") or soup.select_one("#title")
    if t:
        cleaned = _clean(t.get_text()).removeprefix("Ürün Adı:").strip()
        cleaned = re.sub(r"^Amazon(?:\.[a-z]{2,3})+:\s*", "", cleaned, flags=re.I)
        if cleaned:
            info.title = cleaned
    m = re.search(r"'colorImages':\s*\{\s*'initial':\s*A\.\$\.parseJSON\('(\[.*?\])'\)", html, re.S) or \
        re.search(r"'colorImages':\s*\{\s*'initial':\s*(\[.*?\])\s*\}", html, re.S)
    urls = []
    if m:
        try:
            for it in json.loads(m.group(1).replace("\\'", "'")):
                urls.append(it.get("hiRes") or it.get("large"))
        except Exception:
            pass
    li = soup.select_one("#landingImage, #imgBlkFront")
    if li is not None:
        urls.append(li.get("data-old-hires"))
        try:
            dyn = json.loads(li.get("data-a-dynamic-image") or "{}")
            if dyn:
                urls.append(max(dyn.items(), key=lambda kv: kv[1][0])[0])
        except Exception:
            pass
        urls.append(li.get("src"))
    if urls:
        info.images = []
        _add_images(info, urls, info.url)
    for sel in (
        "table.prodDetTable tr",
        "#productDetails_techSpec_section_1 tr",
        "#productDetails_detailBullets_sections1 tr",
        "#productDetails_db_sections tr",
        "#productOverview_feature_div tr",
        "#technicalSpecifications_section_1 tr",
    ):
        for tr in soup.select(sel):
            th, td = tr.find(["th", "td"]), tr.find_all("td")
            if th is not None and td:
                _add_spec(info, th.get_text(" "), td[-1].get_text(" "))
    for li_el in soup.select("#detailBullets_feature_div li"):
        sp = li_el.select("span span")
        if len(sp) >= 2:
            _add_spec(info, sp[0].get_text(" ").strip(" :‏‎"), sp[1].get_text(" "))
    for sel, label in (
        ("#variation_color_name .selection, #inline-twister-expanded-dimension-text-color_name", "Color"),
        ("#variation_style_name .selection", "Style"),
        ("#variation_size_name .selection", "Size"),
    ):
        node = soup.select_one(sel)
        if node is not None:
            _add_spec(info, label, node.get_text(" ", strip=True))
    price_text = None
    for sel in (
        "#corePriceDisplay_desktop_feature_div .a-price .a-offscreen",
        "#corePrice_feature_div .a-price .a-offscreen",
        "#apex_desktop .a-price .a-offscreen",
        ".apexPriceToPay .a-offscreen",
        ".a-price .a-offscreen",
        "#priceblock_ourprice",
        "#priceblock_dealprice",
    ):
        node = soup.select_one(sel)
        if node is not None and _price(node.get_text()) is not None:
            price_text = node.get_text(" ", strip=True)
            break
    if price_text is None:
        whole = soup.select_one(".a-price .a-price-whole")
        frac = soup.select_one(".a-price .a-price-fraction")
        sym = soup.select_one(".a-price .a-price-symbol")
        if whole is not None:
            w = re.sub(r"[^\d]", "", whole.get_text())
            f = re.sub(r"[^\d]", "", frac.get_text()) if frac is not None else "00"
            if w:
                price_text = f"{sym.get_text(strip=True) if sym else ''}{w}.{f}"
    if price_text is None:
        pm = re.search(r'"priceAmount"\s*:\s*([0-9]+(?:\.[0-9]+)?)', html)
        if pm:
            price_text = pm.group(1)
    if price_text is not None:
        info.price = _price(price_text)
        info.currency = _currency_from_text(price_text, info.url) or info.currency or _domain_currency(info.url)
    elif info.price is not None and not info.currency:
        info.currency = _domain_currency(info.url)
    crumbs = [a.get_text(strip=True) for a in soup.select("#wayfinding-breadcrumbs_feature_div a")]
    if crumbs:
        info.category = " > ".join(crumbs)
    bullets = [b.get_text(" ", strip=True) for b in soup.select("#feature-bullets li")]
    desc = soup.select_one("#productDescription")
    extra_desc = "\n".join(bullets + ([_text(desc)] if desc else []))
    if extra_desc:
        info.description = (info.description + "\n" + extra_desc).strip() if info.description else extra_desc


IKEA_ITEM = re.compile(r"/p/[^/]+-s?(\d{8})/?$", re.I)
IKEA_FALLBACK_KEY = "4863e7d2-1428-4324-890b-ae5dede24fc6"  # Public Rotera web viewer key.
IKEA_LOOKUP_TIMEOUT = 4
IKEA_VIEWER_SCRIPT = re.compile(
    r"(?:https://www\.ikea\.com)?(/global/assets/rotera/script-fragment-[\w-]+\.js)"
)


@lru_cache(maxsize=8)
def _ikea_viewer_key(path: str) -> str:
    """Read the public key from a versioned viewer script."""
    from .fetch import get_bytes

    js = get_bytes(f"https://www.ikea.com{path}", referer="https://www.ikea.com/",
                   timeout=IKEA_LOOKUP_TIMEOUT).decode("utf-8", "ignore")
    key = re.search(r'APP_ROTERA_KEY\s*:\s*["\']([0-9a-f-]{36})', js, re.I)
    return key.group(1) if key else IKEA_FALLBACK_KEY


def _ikea_model_url(value, base: str, item: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        url = _abs(value, base)
        parsed = urlparse(url)
        file_name = parsed.path.rsplit("/", 1)[-1]
        encoded_sku = re.match(r"s?(\d{8})(?!\d)", file_name, re.I)
        if (parsed.scheme == "https" and site_of(url) == "ikea.com" and not parsed.username
                and file_name.lower().endswith(".glb") and (not encoded_sku or encoded_sku[1] == item)):
            return parsed._replace(fragment="").geturl()
    except ValueError:
        pass
    return None


def _ikea_embedded_model(soup: BeautifulSoup, base: str, item: str) -> str | None:
    """Find a same-SKU model in embedded media, without selecting a related product's GLB."""
    for node in soup.select("model-viewer[src], [data-model-url], [data-glb-url]"):
        for attr in ("src", "data-model-url", "data-glb-url"):
            url = _ikea_model_url(node.get(attr), base, item)
            if url and re.search(rf"(?<!\d){item}(?!\d)", urlparse(url).path):
                return url
    for block in _jsonld_blocks(soup):
        for product in _walk(block):
            sku = re.sub(r"\D", "", str(product.get("sku", "")))
            if not _is_product(product) or sku != item:
                continue
            for key in ("model", "subjectOf", "associatedMedia"):
                media = product.get(key)
                entries = _walk(media) if isinstance(media, (dict, list)) else (media,)
                for entry in entries:
                    values = (entry.get(k) for k in ("contentUrl", "modelUrl", "url")) if isinstance(entry, dict) else (entry,)
                    for value in values:
                        if url := _ikea_model_url(value, base, item):
                            return url
    return None


def ikea(info: ProductInfo, soup: BeautifulSoup, html: str, log=print) -> None:
    from .fetch import get_json

    path = urlparse(info.url).path
    m = IKEA_ITEM.search(path)
    loc = re.match(r"/([a-z]{2})/([a-z]{2})/", path, re.I)
    if not m or not loc:
        return
    item = m.group(1)
    cc, lang = (part.lower() for part in loc.groups())
    info.model_url = _ikea_embedded_model(soup, info.url, item)
    if not info.model_url:
        key = IKEA_FALLBACK_KEY
        if script := IKEA_VIEWER_SCRIPT.search(html):
            try:
                key = _ikea_viewer_key(script.group(1))
            except Exception:
                log("Could not read the IKEA viewer key; using the public default.")
        api = f"https://web-api.ikea.com/{cc}/{lang}/rotera/data/model/{item}/"
        try:
            data = get_json(api, referer=info.url, headers={"x-client-id": key},
                            timeout=IKEA_LOOKUP_TIMEOUT) or {}
            info.model_url = _ikea_model_url(data.get("modelUrl"), api, item)
            ms = {x["measurementType"]: x["value"] / 1000 for x in data.get("measurements") or []
                  if isinstance(x, dict) and x.get("measurementType") and isinstance(x.get("value"), (int, float))
                  and x["value"] > 0}
            # For items measured by width and length, length is the footprint depth.
            w, h = ms.get("width") or ms.get("length"), ms.get("height")
            d = ms.get("depth") or (ms.get("length") if ms.get("width") else None)
            if w and h and d:
                info.model_dims = [w, h, d]
            for ax, v in (("width", w), ("height", h), ("depth", d)):
                info.dims.set(ax, v, "retailer", "IKEA measurements")
            if not info.model_url:
                log(f"IKEA has no retailer GLB for item {item} in {cc}/{lang}.")
        except Exception as exc:
            log(f"IKEA model lookup failed for item {item}: {exc}")
    for mm in re.finditer(r'"measure":"([^"]+)","name":"([^"]+)"', html):  # measurements tab (page language)
        _add_spec(info, json.loads(f'"{mm.group(2)}"'), json.loads(f'"{mm.group(1)}"'))


ADAPTERS = {
    "trendyol.com": trendyol,
    "hepsiburada.com": hepsiburada,
    "amazon.com.tr": amazon, "amazon.com": amazon, "amazon.de": amazon, "amazon.co.uk": amazon,
    "amazon.fr": amazon, "amazon.es": amazon, "amazon.it": amazon, "amazon.ca": amazon,
    "amazon.nl": amazon, "amazon.se": amazon, "amazon.pl": amazon, "amazon.com.au": amazon,
    "amazon.co.jp": amazon,
    "ikea.com": ikea,
}


def extract(url: str, html: str, log=print) -> ProductInfo:
    site = site_of(url)
    info = ProductInfo(url=url, site=site)
    soup = BeautifulSoup(html, "lxml")
    # Read finish metadata before description extraction modifies the soup.
    info.variants = extract_variants(url, soup)
    generic(info, soup, html)
    adapter = ADAPTERS.get(site) or (amazon if _is_amazon_site(site) else None)
    if adapter is ikea:
        ikea(info, soup, html, log=log)
    elif adapter is not None:
        adapter(info, BeautifulSoup(html, "lxml"), html)
    info.title = re.sub(r"^Amazon(?:\.[a-z]{2,3})+:\s*", "", info.title, flags=re.I)
    info.title = re.sub(
        r"\s*[-|–]\s*(Fiyatı|Trendyol|Hepsiburada|Amazon(?:\.[a-z]{2,3})*|IKEA|Wayfair|West Elm|Target|Pottery Barn|Crate\s*&\s*Barrel).*$",
        "", info.title, flags=re.I,
    ).strip() or info.title
    found = dimsmod.extract_dims(info.specs, info.description, info.title)
    for ax in ("width", "height", "depth"):  # retailer / schema.org values first, then the parsed ones
        if getattr(info.dims, ax) is None and getattr(found, ax) is not None:
            info.dims.set(ax, getattr(found, ax), found.source.get(ax, "text"))
    info.dims.raw = (info.dims.raw + found.raw)[:8]
    if not info.title:
        raise ValueError("No product information was found. Check that the link opens a product page.")
    return info


def extract_variants(url: str, soup: BeautifulSoup) -> list[Variant]:
    """Extract finish options without downloading models or product photos."""
    if site_of(url) == "ikea.com" and (options := ikea_variants(soup, url, _walk)):
        return options
    return schema_variants((node for block in _jsonld_blocks(soup) for node in _walk(block)), url)
