"""Real product dimensions from shop pages (Turkish + English, mm / cm / m / inch, fractions).

Sources, best first: structured spec pairs ("Genişlik" -> "75 cm"), combined fields ("Ürün Boyutları:
80 x 40 x 75 cm", "W 80 x D 40 x H 75"), then the description text. Shop descriptions often list several
size blocks ("Dıştan Dışa Ölçüler", "Oturma Alanı Ölçüleri", "Paket Ölçüleri"): only the outer size counts,
so seat/arm/package/opened-bed blocks are skipped.

Axes follow the app: width = left-right (X), height = up (Y), depth = front-back (Z), meters.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

MIN_M, MAX_M = 0.02, 8.0

# words that mark a size that is NOT the product's outer size
_EXCLUDE = re.compile(
    r"oturma|oturum|\bseat|uzanma|kol\s*(?:yük|gen|der)|kolçak|\barm\b|paket|kutu|koli|ambalaj|kargo|package|"
    r"box\b|shipping|açık\s*hal|açıldığında|yatak\s*hal|yatak\s*ölç|opened|minder|sırt\s*yük|back\s*height|"
    r"ayak\s*(?:yük|uzun)|leg\s*height|çekmece|drawer|raf\s*ara|shelf\s*(?:depth|height|width)|iç\s*ölç|inner|"
    r"interior|kapak|door|abajur|lamba\s*şap|shade|kablo|cable|ekran|screen|kumaş|ağırlık|weight|kapasite|"
    r"taşıma|load|sırala|sırada|satan|rank|best\s*seller|puan|rating|yorum|garanti|warranty",
    re.I,
)
# section headings that bring us back to the product's own outer size
_INCLUDE_HEAD = re.compile(r"dıştan\s*dışa|dış\s*ölç|genel\s*ölç|ürün\s*ölç|ürün\s*boyut|ölçüler|boyutlar|"
                           r"dimensions|overall|kapalı\s*hal|ebat", re.I)

_AXIS_WORDS = {
    "w": r"genişlik|genişliği|gen\.|\ben\b|\beni\b|width|wide|\bw\b|\bg\b",
    "h": r"yükseklik|yüksekliği|yük\.|height|high|tall|\bh\b|\by\b",
    "d": r"derinlik|derinliği|der\.|depth|deep|\bd\b|\bderin\b",
    "l": r"uzunluk|uzunluğu|\bboy\b|\bboyu\b|length|long|\bl\b|\bu\b",
    "dia": r"çap|çapı|ø|⌀|diameter|dia\.",
}
_AXIS_RE = {k: re.compile(v, re.I) for k, v in _AXIS_WORDS.items()}
_COMBINED_KEY = re.compile(r"ürün\s*boyut|ürün\s*ölç|ölçü|boyut|ebat|dimension|size|ölçüler", re.I)

_NUM = r"(\d+(?:[.,]\d+)?(?:\s+\d+/\d+)?|\d+/\d+)"
_UNIT = r"(mm\.?|cm\.?|santimetre|santim|milimetre|m\b|metre|mt\b|in\.?(?=\s|\b|[WDHLwdhl(])|inch(?:es)?|\"|''|″|ft\.?(?=\s|\b)|feet)"
_UNIT_RE = re.compile(_UNIT, re.I)
_VALUE_START = re.compile(r"^\s*(?:[A-Za-zøØ⌀]{0,3}\s*[:.]?\s*)?\d")


@dataclass
class Dims:
    width: float | None = None
    height: float | None = None
    depth: float | None = None
    diameter: float | None = None
    source: dict = field(default_factory=dict)   # axis -> "spec" | "combined" | "text" | "retailer" | "user"
    raw: list = field(default_factory=list)      # the texts the values came from (for the UI)

    def as_list(self) -> list[float | None]:
        return [self.width, self.height, self.depth]

    def known(self) -> int:
        return sum(v is not None for v in self.as_list())

    def to_json(self) -> dict:
        d = asdict(self)
        d["known"] = self.known()
        return d

    def set(self, axis: str, value: float | None, source: str, raw: str = "") -> bool:
        if value is None or not (MIN_M <= value <= MAX_M):
            return False
        if getattr(self, axis) is not None:
            return False
        setattr(self, axis, round(float(value), 4))
        self.source[axis] = source
        if raw and raw not in self.raw:
            self.raw.append(raw[:160])
        return True

    def finish(self) -> Dims:
        """Round items: a diameter is width and depth when those are missing."""
        if self.diameter is not None:
            for ax in ("width", "depth"):
                if getattr(self, ax) is None:
                    setattr(self, ax, self.diameter)
                    self.source[ax] = self.source.get("diameter", "spec")
        return self


def _num(s: str) -> float | None:
    s = s.strip()
    try:
        if " " in s and "/" in s:  # 26 3/4
            whole, frac = s.split(None, 1)
            a, b = frac.split("/")
            return float(whole.replace(",", ".")) + float(a) / float(b)
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b)
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):  # 1.200 (thousands separator) -> 1200
            return float(s.replace(".", ""))
        return float(s.replace(",", "."))
    except (ValueError, ZeroDivisionError):
        return None


def _to_m(v: float, unit: str | None, default: str = "cm") -> float:
    u = (unit or default).lower().strip().rstrip(".")
    if u in ("mm", "milimetre"):
        return v / 1000
    if u in ("cm", "santim", "santimetre"):
        return v / 100
    if u in ("m", "metre", "mt"):
        return v
    if u in ("in", "inch", "inches", '"', "''", "″"):
        return v * 0.0254
    if u in ("ft", "feet"):
        return v * 0.3048
    return v / 100


def _guess_unit(vals: list[float]) -> str:
    """No unit written: furniture sizes are almost always cm; very large numbers are mm; tiny ones m."""
    mx = max(vals)
    if mx > 400:
        return "mm"
    if mx < 4 and any(v != int(v) for v in vals):
        return "m"
    return "cm"


def axis_of(label: str) -> str | None:
    lab = label.lower().replace("i̇", "i")
    if _EXCLUDE.search(lab):
        return None
    for ax in ("dia", "d", "h", "w", "l"):  # 'derinlik' before 'en' etc.
        if _AXIS_RE[ax].search(lab):
            return ax
    return None


def parse_value(value: str) -> tuple[float | None, str | None]:
    """'75 cm' -> (0.75, 'cm'); '26 3/4"' -> (0.6795, '"'); '1200' -> (1.2, guessed)."""
    m = re.search(_NUM + r"\s*" + _UNIT + "?", value, re.I)
    if not m:
        return None, None
    v = _num(m.group(1))
    if v is None:
        return None, None
    unit = m.group(2)
    if not unit:
        unit = _guess_unit([v])
    return _to_m(v, unit), unit


_LABEL_TOKEN = r"(?:genişlik|yükseklik|derinlik|uzunluk|width|height|depth|length|en|boy|[wghdylu])"
_POST_LABEL = rf"(?:\((?=\s*{_LABEL_TOKEN}\s*\))\s*)?({_LABEL_TOKEN})\b(?:\s*\))?"
_TRIPLE = re.compile(
    rf"(?:({_LABEL_TOKEN})\s*[:.]?\s*)?{_NUM}\s*{_UNIT}?\s*(?:{_POST_LABEL}\s*)?[x×*]\s*"
    rf"(?:({_LABEL_TOKEN})\s*[:.]?\s*)?{_NUM}\s*{_UNIT}?\s*(?:{_POST_LABEL}\s*)?"
    rf"(?:[x×*]\s*(?:({_LABEL_TOKEN})\s*[:.]?\s*)?{_NUM}\s*{_UNIT}?\s*(?:{_POST_LABEL})?)?"
    rf"(?:\s*\(?\s*([a-zçğıöşü]{{1,12}}\s*[x×*]\s*[a-zçğıöşü]{{1,12}}(?:\s*[x×*]\s*[a-zçğıöşü]{{1,12}})?)\s*\)?)?",
    re.I,
)
_KEY_ORDER_RE = re.compile(r"\b([wdhlgy])\s*[x×*]\s*([wdhlgy])\s*[x×*]\s*([wdhlgy])\b", re.I)


def parse_triple(text: str, key_hint: str = "") -> dict | None:
    """'80 x 40 x 75 cm (G x D x Y)', '31.5\"D x 28.5\"W x 34.5\"H', 'W 80 x D 40 x H 75 cm' -> meters."""
    for m in _TRIPLE.finditer(text):
        g = m.groups()
        nums = [g[1], g[5], g[9]]
        units = [g[2], g[6], g[10]]
        labels = [g[0] or g[3], g[4] or g[7], g[8] or g[11]]
        legend = g[12]
        vals = [_num(n) if n else None for n in nums]
        if vals[0] is None or vals[1] is None:
            continue
        given = [u for u in units if u]
        tail = text[m.end(): m.end() + 18]
        tu = _UNIT_RE.match(tail.strip()) if not given else None
        unit = given[-1] if given else (tu.group(1) if tu else _guess_unit([v for v in vals if v]))
        if not given and not tu and not re.search(r"cm|mm|in(?:ch)?|\"|ölç|boyut|ebat|dimension|size", text + " " + key_hint, re.I):
            continue  # "3 x 2" without any size context is probably not a size
        ms = [_to_m(v, unit) if v is not None else None for v in vals]
        if legend:
            labels = [p.strip() for p in re.split(r"[x×*]", legend)] + [None, None, None]
        elif not any(labels) and key_hint:
            km = _KEY_ORDER_RE.search(key_hint)
            if km:
                labels = list(km.groups())
        out: dict = {}
        for lab, v in zip(labels, ms):
            if v is None:
                continue
            ax = axis_of(lab) if lab else None
            if ax and ax not in out:
                out[ax] = v
        unl = [v for lab, v in zip(labels, ms) if v is not None and not (lab and axis_of(lab))]
        if unl and not out:
            if len(unl) == 3:  # unlabeled W x D x H (Turkish shops) / L x W x H (Amazon): footprint, then height
                out["w"], out["d"], out["h"] = max(unl[0], unl[1]), min(unl[0], unl[1]), unl[2]
                out["guessed_order"] = True
            elif len(unl) == 2:  # footprint (rugs, beds, tables) or W x H (frames): leave the meaning open
                out["pair"] = (unl[0], unl[1])
        elif unl:  # partially labeled: fill the remaining axes in W, D, H order
            for v in unl:
                for ax in ("w", "d", "h"):
                    if ax not in out:
                        out[ax] = v
                        break
        if out:
            return out
    return None


def _apply(d: Dims, found: dict, source: str, raw: str, pair_as: str | None = None) -> None:
    for k, ax in (("w", "width"), ("h", "height"), ("d", "depth"), ("dia", "diameter")):
        if k in found:
            d.set(ax, found[k], source, raw)
    if "l" in found:  # 'uzunluk/boy/length': the long side -> width if free, else depth
        if not d.set("width", found["l"], source, raw):
            d.set("depth", found["l"], source, raw)
    if "pair" in found and pair_as:
        a, b = found["pair"]
        if pair_as == "footprint":
            d.set("width", max(a, b), source, raw)
            d.set("depth", min(a, b), source, raw)
        elif pair_as == "wh":
            d.set("width", a, source, raw)
            d.set("height", b, source, raw)


def from_specs(specs: list[tuple[str, str]], d: Dims | None = None) -> Dims:
    """Structured key/value pairs from the shop's spec table."""
    d = d or Dims()
    combined = []
    for key, val in specs:
        if not key or not val:
            continue
        k = key.strip()
        ax = axis_of(k)
        if ax and not _VALUE_START.match(val):  # "3.408. sırada" is not a size
            continue
        if ax:
            v, _ = parse_value(val)
            if v is None:
                continue
            name = {"w": "width", "h": "height", "d": "depth", "dia": "diameter"}.get(ax)
            if name:
                d.set(name, v, "spec", f"{k}: {val}")
            else:  # length
                if not d.set("width", v, "spec", f"{k}: {val}"):
                    d.set("depth", v, "spec", f"{k}: {val}")
        elif _COMBINED_KEY.search(k) and not _EXCLUDE.search(k):
            combined.append((k, val))
    for k, val in combined:  # after the single-axis fields: they are more trustworthy
        t = parse_triple(val, key_hint=k)
        if t:
            _apply(d, t, "combined", f"{k}: {val}", pair_as="footprint" if d.height is not None else None)
    return d


def from_text(text: str, d: Dims | None = None) -> Dims:
    """Description text (one item per line). Skips seat/package/... blocks."""
    d = d or Dims()
    if not text:
        return d
    skipping = False
    for line in re.split(r"[\n\r]+|(?<=[.;])\s+(?=[A-ZÇĞİÖŞÜ])", text):
        heading = line.strip().endswith(":") and len(line.strip()) < 60
        s = line.strip(" \t-•*·:|")
        if not s:
            continue
        has_num = bool(re.search(r"\d", s))
        if not has_num or heading:
            # a heading: decides whether the following lines belong to the outer size
            if _EXCLUDE.search(s):
                skipping = True
            elif _INCLUDE_HEAD.search(s):
                skipping = False
            continue
        if _EXCLUDE.search(s.split(":")[0]) or (skipping and not _INCLUDE_HEAD.search(s)):
            continue
        if _INCLUDE_HEAD.search(s):
            skipping = False
        # "Genişlik: 72 cm", "Yerden Yükseklik : 105 cm", "Height 39 3/8 in"
        for m in re.finditer(r"([A-Za-zÇĞİÖŞÜçğıöşüø⌀ .]{1,30}?)\s*[:=]?\s*" + _NUM + r"\s*" + _UNIT + "?", s):
            lab = m.group(1).strip()
            ax = axis_of(lab)
            if not ax or not lab:
                continue
            v = _num(m.group(2))
            if v is None or (not m.group(3) and len(lab) <= 2):  # "En 3" / "W 2": too vague without a unit
                continue
            unit = m.group(3) or _guess_unit([v])
            val = _to_m(v, unit)
            name = {"w": "width", "h": "height", "d": "depth", "dia": "diameter"}.get(ax)
            if name:
                d.set(name, val, "text", s)
            elif not d.set("width", val, "text", s):
                d.set("depth", val, "text", s)
        if re.search(r"[x×*]", s) and re.search(r"\d\s*[x×*]\s*\d|\d\s*(?:cm|mm)?\s*[x×*]", s):
            t = parse_triple(s)
            if t:
                _apply(d, t, "text", s, pair_as="footprint" if d.height is not None and _COMBINED_KEY.search(s) else None)
    return d


def from_title(title: str, d: Dims | None = None) -> Dims:
    """Titles often carry the size: 'Orta Sehpa 90x60 cm', 'Kitaplık 80x180x30'."""
    d = d or Dims()
    t = parse_triple(title or "")
    if t:
        _apply(d, t, "title", title, pair_as="footprint" if d.height is not None else None)
    for m in re.finditer(r"(?:ø|⌀|çap\w*)\s*:?\s*" + _NUM + r"\s*" + _UNIT + "?", title or "", re.I):
        v = _num(m.group(1))
        if v is not None:
            d.set("diameter", _to_m(v, m.group(2) or "cm"), "title", title)
    return d


def extract_dims(specs: list[tuple[str, str]], text: str = "", title: str = "") -> Dims:
    d = from_specs(specs)
    from_text(text, d)
    from_title(title, d)
    return d.finish()


# typical sizes (meters, W x H x D) when the shop gives too little: a starting point the user confirms
CATEGORY_DEFAULTS: list[tuple[str, tuple[float, float, float], str]] = [
    (r"köşe\s*koltuk|köşe\s*takım|corner\s*sofa", (2.8, 0.85, 1.9), "floor"),
    (r"kanepe|üçlü|3'?\s*lü|ikili|2'?\s*li|sofa|couch|koltuk\s*takım", (2.1, 0.85, 0.9), "floor"),
    (r"berjer|tekli\s*koltuk|armchair|recliner|baba\s*koltu|bergere", (0.85, 1.0, 0.9), "floor"),
    (r"lambader|floor\s*lamp", (0.4, 1.6, 0.4), "floor"),
    (r"masa\s*lamba|abajur|table\s*lamp|lamba|lamp", (0.3, 0.5, 0.3), "surface"),
    (r"sandalye|chair|tabure|stool", (0.48, 0.85, 0.52), "floor"),
    (r"puf|pouf|ottoman", (0.5, 0.42, 0.5), "floor"),
    (r"orta\s*sehpa|coffee\s*table", (1.0, 0.42, 0.6), "floor"),
    (r"yan\s*sehpa|zigon|side\s*table|komodin|nightstand|bedside", (0.45, 0.5, 0.4), "floor"),
    (r"tv\s*ünite|tv\s*sehpa|tv\s*stand|media", (1.6, 0.5, 0.4), "floor"),
    (r"yemek\s*masa|dining\s*table|masa|desk|çalışma", (1.4, 0.75, 0.8), "floor"),
    (r"kitaplık|bookcase|bookshelf|raf\s*ünite", (0.8, 1.8, 0.3), "floor"),
    (r"gardırop|dolap|wardrobe|cabinet|şifonyer|dresser|konsol", (1.0, 1.9, 0.55), "floor"),
    (r"yatak|bed\b|baza|karyola", (1.6, 0.5, 2.0), "floor"),
    (r"halı|kilim|rug|carpet", (2.0, 0.01, 1.4), "floor"),
    (r"saksı|bitki|plant|vazo|vase", (0.3, 0.5, 0.3), "surface"),
    (r"ayna|mirror|tablo|çerçeve|frame|poster", (0.6, 0.9, 0.04), "floor"),
]


def category_default(text: str) -> tuple[tuple[float, float, float], str] | None:
    for pat, size, placement in CATEGORY_DEFAULTS:
        if re.search(pat, text or "", re.I):
            return size, placement
    return None
