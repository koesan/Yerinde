"""Extract purchasable finish options without treating related products as variants."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urljoin, urlsplit


@dataclass(frozen=True)
class Variant:
    name: str
    url: str | None
    group: str
    sku: str | None = None
    color_hex: str | None = None
    swatch_url: str | None = None
    selected: bool = False


FINISH = re.compile(r"colou?r|cover|fabric|material|finish|upholstery|frame", re.I)
IKEA_SKU = re.compile(r"-(s?\d{8})/?$", re.I)
AMAZON_ASIN = re.compile(r"/(?:dp|gp/product|gp/aw/d)/([A-Z0-9]{10})(?:/|$|\?)", re.I)
TRACKING_QUERY = re.compile(
    r"utm_.*|fbclid|gclid|msclkid|dclid|mc_cid|mc_eid|igshid|gad_source|srsltid|"
    r"ref_?|qid|sr|keywords|sprefix|crid|dib|dib_tag|pd_rd_.*|pf_rd_.*|"
    r"linkCode|tag|camp|creative|ascsubtag|smid|psc|th|ie|mcid|hv[a-z]+",
    re.I,
)


def product_query(query: str) -> list[tuple[str, str]]:
    return [(key, value) for key, value in parse_qsl(query, keep_blank_values=True)
            if not TRACKING_QUERY.fullmatch(key)]


def ikea_sku(path: str) -> str | None:
    if "/p/" in path and (match := IKEA_SKU.search(path)):
        return match[1].lower()
    return None


def amazon_asin(path: str) -> str | None:
    if match := AMAZON_ASIN.search(path or ""):
        return match[1].lower()
    return None


def _url(value, base: str, *, same_shop: bool = False) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        target = urlsplit(urljoin(base, value))
        origin = urlsplit(base)
        if target.scheme not in ("http", "https") or not target.hostname or target.username:
            return None
        if same_shop and target.hostname.removeprefix("www.") != origin.hostname.removeprefix("www."):
            return None
        return target._replace(fragment="").geturl()
    except ValueError:
        return None


def _text(value) -> str:
    return " ".join(value.split())[:100] if isinstance(value, str) else ""


def _image(value, base: str) -> str | None:
    if isinstance(value, dict):
        value = value.get("url") or value.get("contentUrl")
    if isinstance(value, list):
        return next((url for image in value if (url := _image(image, base))), None)
    return _url(value, base)


def _hex(value) -> str | None:
    return value.upper() if isinstance(value, str) and re.fullmatch(r"#[a-fA-F0-9]{6}", value) else None


def same_link(left: str, right: str) -> bool:
    a, b = urlsplit(left), urlsplit(right)
    return ((a.hostname or "").removeprefix("www."), a.path.rstrip("/"), product_query(a.query)) == (
        (b.hostname or "").removeprefix("www."), b.path.rstrip("/"), product_query(b.query))


def ikea_variants(soup, base: str, walk) -> list[Variant]:
    """Use IKEA's full style picker; the server-rendered row can omit collapsed options."""
    current_sku = ikea_sku(urlsplit(base).path)
    for script in soup.find_all("script", type="text/hydrate"):
        raw = script.string or ""
        if '"productStylePickerProps"' not in raw:
            continue
        try:
            state = json.loads(raw)
        except ValueError:
            continue
        for node in walk(state):
            picker = node.get("productStylePickerProps")
            if not isinstance(picker, dict):
                continue
            result = []
            for axis in picker.get("variationStyles") or []:
                if not isinstance(axis, dict):
                    continue
                code = _text(axis.get("code"))
                if not FINISH.search(code):
                    continue
                group = {"COVER": "Cover", "COLOR": "Color", "COLOUR": "Color",
                         "FRAME": "Frame", "MATERIAL": "Material"}.get(code.upper(), "Finish")
                variants = {}
                for option in axis.get("allOptions") or []:
                    if not isinstance(option, dict):
                        continue
                    name = _text(option.get("title"))
                    url = _url(option.get("url"), base, same_shop=True)
                    sku = ikea_sku(urlsplit(url).path) if url else None
                    if not name or not sku:
                        continue
                    variants[sku] = Variant(
                        name, url, group, sku, _hex(option.get("colorHex")),
                        _image(option.get("valueImage") or option.get("image"), base),
                        sku == current_sku,
                    )
                if len(variants) > 1 and current_sku in variants:
                    result.extend(variants.values())
            if result:
                return result[:64]
    return []


def schema_variants(nodes, base: str) -> list[Variant]:
    """Read schema.org ProductGroup finishes when IKEA-specific metadata is absent."""
    for group in nodes:
        if group.get("@type") != "ProductGroup":
            continue
        varies = group.get("variesBy") or []
        if isinstance(varies, str):
            varies = [varies]
        if varies and not any(FINISH.search(str(key)) for key in varies):
            continue
        options = group.get("hasVariant") or []
        if not isinstance(options, list):
            continue
        found = {}
        for entry in options:
            if not isinstance(entry, dict):
                continue
            color, material = _text(entry.get("color")), _text(entry.get("material"))
            url = _url(entry.get("url"), base, same_shop=True)
            sku = _text(entry.get("sku")) or None
            if not (color or material):
                continue
            found[url or sku or (color, material)] = Variant(
                color or material, url, "Color" if color else "Material",
                sku, _hex(entry.get("colorHex")) or _hex(color),
                _image(entry.get("swatchImage") or entry.get("image"), base), bool(url and same_link(url, base)),
            )
        # A family must include the current product; recommendation groups are unrelated.
        if len(found) > 1 and any(v.selected for v in found.values()):
            return list(found.values())[:64]
    return []
