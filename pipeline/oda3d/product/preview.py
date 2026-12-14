"""Untextured category stand-ins, in meters with +Y up and +Z forward."""

import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import trimesh


_KINDS = (
    ("sectional", r"sectional|corner sofas?|chaise sofa|kose koltuk", (2.8, .85, 1.9)),
    ("armchair", r"armchairs?|accent chairs?|lounge chairs?|club chairs?|recliners?|wing chairs?|barrel chairs?|berjer|tekli koltuk", (.85, .95, .85)),
    ("sofa", r"sofas?|couches?|loveseats?|settees?|kanepeler?|kanepe|[234] seat(?:er)?s?|ikili koltuk|uclu koltuk", (2.1, .85, .9)),
    ("chair", r"dining chairs?|office chairs?|desk chairs?|task chairs?|chairs?|sandalyeler?|sandalye", (.48, .85, .52)),
    ("ottoman", r"ottomans?|footstools?|bar stools?|counter stools?|stools?|benches|bench|poufs?|puf|tabure", (.5, .42, .5)),
    ("table", r"coffee tables?|side tables?|end tables?|console tables?|accent tables?|sehpa|nightstands?|bedside tables?|komodin", (1.0, .45, .6)),
    ("table", r"dining tables?|writing desks?|computer desks?|tables?|desks?|masalar?|masa", (1.4, .75, .8)),
    ("bed", r"beds?|bed frames?|platform beds?|headboards?|karyola|baza|yatak", (1.6, .9, 2.0)),
    ("rug", r"area rugs?|rugs?|carpets?|runners?|hali|kilim", (2.0, .01, 1.4)),
    ("shelf", r"bookcases?|bookshelves|bookshelf|shelving units?|shelves|shelf|kitaplik|raf unitesi", (.8, 1.8, .3)),
    ("cabinet", r"wardrobes?|cabinets?|dressers?|chests? of drawers|sideboards?|credenzas?|media consoles?|tv stands?|buffets?|dolap|gardiro[pb]|konsol", (1.0, 1.2, .5)),
    ("floor_lamp", r"floor lamps?|standing lamps?|arc lamps?|torchiere|lambader", (.4, 1.6, .4)),
    ("lamp", r"table lamps?|desk lamps?|bedside lamps?|lamps?|abajur|lamba", (.3, .5, .3)),
    ("vase", r"vases?|planters?|potted plants?|artificial plants?|vazo|saksi", (.3, .45, .3)),
)

SEATING = {"sectional", "sofa", "armchair", "chair"}


def _words(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in normalized if not unicodedata.combining(c)))


def classify(title: str, category: str = "", url: str = "") -> tuple[str, tuple]:
    # Prefer the item's title, then its specific breadcrumb, then its URL slug.
    slug = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    for candidate in (title, *reversed(category.split(">")), slug):
        words = _words(candidate)
        for kind, pattern, size in _KINDS:
            if re.search(rf"\b(?:{pattern})\b", words):
                return kind, size
    return "generic", (.6, .6, .6)


_COLORS = (
    ("green yellow|yellow green|chartreuse", "#A8AA56"),
    ("gray blue|grey blue|slate blue", "#596675"),
    ("red brown|rust|terracotta|burnt orange", "#9B5542"),
    ("off white|ivory|cream|alabaster|oatmeal", "#E6DFD2"),
    ("light beige|warm sand|sand", "#D7C8B2"),
    ("dark gray|dark grey|anthracite|charcoal|graphite|slate", "#49494D"),
    ("light gray|light grey|silver", "#B8B8BE"),
    ("deep green|dark green|emerald|forest green|hunter green", "#2F5E49"),
    ("light green|sage|mint", "#98A988"),
    ("olive|moss|khaki", "#6E734B"),
    ("navy|dark blue|midnight blue|indigo|lacivert", "#2E435E"),
    ("teal|turquoise|petrol", "#346B73"),
    ("light blue|sky blue|powder blue", "#8FB0C9"),
    ("cognac|camel|caramel|saddle|tan", "#A46B40"),
    ("espresso|dark brown|mahogany|chestnut", "#4E3426"),
    ("walnut", "#694935"),
    ("oak|natural wood|birch|beech|pine|ash|bamboo|teak|honey", "#C49E70"),
    ("mustard|ochre|dark yellow|gold|brass", "#C39B42"),
    ("burgundy|wine|bordeaux|maroon", "#743444"),
    ("blush|rose|dusty pink|pink|pembe", "#C48B96"),
    ("black|ebony|obsidian|siyah", "#302F34"),
    ("white|snow|beyaz", "#EAE7E0"),
    ("beige|taupe|ecru|bej", "#C6B599"),
    ("green|yesil", "#5E7B52"),
    ("blue|cobalt|mavi", "#4E6E8E"),
    ("red|crimson|kirmizi", "#A14B44"),
    ("orange|copper|turuncu", "#C77442"),
    ("yellow|sari", "#C5A54C"),
    ("brown|kahverengi", "#826148"),
    ("gray|grey|gri", "#828188"),
    ("purple|plum|violet|lavender|mor", "#7B638E"),
)

_MATERIALS = (
    ("boucle", r"\bboucle\b|\bsherpa\b|\bteddy\b"),
    ("velvet", r"\bvelvet\b|\bchenille\b|\bkadife\b"),
    ("leather", r"\bleather\b|\bfaux leather\b|\bpu leather\b|\bsuede\b|\bderi\b"),
    ("linen", r"\blinen\b|\bketen\b"),
    ("fabric", r"\bfabric\b|\bupholster\w*\b|\bpolyester\b|\bcotton\b|\bwool\b|\btweed\b|\bcorduroy\b|\bkumas\b"),
    ("wood", r"\bwood\b|\boak\b|\bwalnut\b|\bbirch\b|\bbeech\b|\bpine\b|\bteak\b|\bmahogany\b|\bbamboo\b|\bveneer\b|\bmdf\b|\bahsap\b"),
    ("metal", r"\bmetal\b|\bsteel\b|\biron\b|\baluminu?m\b|\bbrass\b|\bchrome\b|\bcopper\b|\bbronze\b|\bcelik\b"),
    ("ceramic", r"\bceramic\b|\bporcelain\b|\bstoneware\b|\bterracotta\b|\bseramik\b"),
    ("marble", r"\bmarble\b|\bstone\b|\bconcrete\b|\btravertine\b|\bmermer\b"),
    ("glass", r"\bglass\b|\btempered glass\b|\bcam\b"),
    ("rattan", r"\brattan\b|\bwicker\b|\bcane\b|\bjute\b"),
)

_MATERIAL_PBR = {
    "boucle": (0.98, 0.0),
    "velvet": (0.94, 0.0),
    "fabric": (0.95, 0.0),
    "linen": (0.94, 0.0),
    "rattan": (0.88, 0.0),
    "wood": (0.74, 0.0),
    "leather": (0.52, 0.0),
    "ceramic": (0.42, 0.0),
    "marble": (0.38, 0.0),
    "glass": (0.18, 0.10),
    "metal": (0.36, 0.72),
}


def _spec_values(specs: list | None, key_pattern: str) -> list[str]:
    out = []
    for pair in specs or []:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        if re.search(key_pattern, str(pair[0]), re.I):
            out.append(str(pair[1]))
    return out


def finish_color(variants: list[dict], title: str, specs: list | None = None, description: str = "") -> str | None:
    """Resolve the best preview color hex from selected variants, specs, title, or description."""
    selected = sorted((v for v in variants if v.get("selected")),
                      key=lambda v: str(v.get("group", "")).lower() == "frame")
    color_specs = _spec_values(specs, r"colou?r|renk|finish|shade|tone")
    candidates = [
        *selected,
        *({"name": val} for val in color_specs),
        {"name": title.partition(" - ")[2]},
        {"name": title},
        {"name": (description or "")[:400]},
    ]
    for item in candidates:
        rgb = item.get("color_hex")
        if isinstance(rgb, str) and re.fullmatch(r"#[a-fA-F0-9]{6}", rgb):
            return rgb.upper()
        name = _words(item.get("name") or "")
        if not name:
            continue
        for pattern, color in _COLORS:
            if re.search(rf"\b(?:{pattern})\b", name):
                return color
    return None


def finish_material(variants: list[dict], title: str, specs: list | None = None, description: str = "") -> str | None:
    """Resolve primary surface material (fabric, velvet, leather, wood, metal, ceramic, etc.)."""
    selected = sorted((v for v in variants if v.get("selected")),
                      key=lambda v: str(v.get("group", "")).lower() == "frame")
    mat_specs = _spec_values(specs, r"material|upholster|fabric|malzeme|cover|surface")
    candidates = [
        *(v.get("name") or "" for v in selected),
        *mat_specs,
        title or "",
        (description or "")[:500],
    ]
    for raw in candidates:
        words = _words(raw)
        if not words:
            continue
        for label, pattern in _MATERIALS:
            if re.search(pattern, words):
                return label
    return None


def build(kind: str, color: str | None, size: list[float], out: Path, material: str | None = None) -> None:
    """Write a clean, accurately proportioned category mesh GLB styled in the extracted color and material."""
    base = np.array([int((color or "#A4A09A")[i:i + 2], 16) for i in (1, 3, 5)])
    roughness, metallic = _MATERIAL_PBR.get((material or "").lower(), (0.88, 0.0))
    scene = trimesh.Scene()

    def part(bounds, tint=1.0, round_=False, frame=False):
        x, y, z, w, h, d = bounds
        if round_:
            mesh = trimesh.creation.cylinder(radius=.5, height=1, sections=24)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            mesh.apply_scale([w, h, d])
        else:
            mesh = trimesh.creation.box(extents=[w, h, d])
        mesh.apply_translation([x, y, z])
        part_rough = 0.62 if frame else roughness
        part_metal = 0.25 if (frame and metallic > 0.2) else (0.0 if frame else metallic)
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[*np.rint(base * tint).clip(0, 255).astype(int), 255],
            metallicFactor=part_metal, roughnessFactor=part_rough))
        scene.add_geometry(mesh)

    def legs(top, width=.08):
        for x in (-.43, .43):
            for z in (-.43, .43):
                part((x, top / 2, z, width, top, .08), .60, frame=True)

    if kind in SEATING | {"ottoman"}:
        chair = kind == "chair"
        footrest = kind == "ottoman"
        seat_y = .81 if footrest else .43
        legs(.70 if footrest else (.37 if chair else .15), .055 if not chair else .08)
        part((0, seat_y, 0, 1, .10 if chair else .22, 1), .90)
        part((0, seat_y + .10, .05, .80, .18, .80))
        if not footrest:
            part((0, .75, -.39, .92, .50, .22), .95)
        if kind in {"sectional", "sofa", "armchair"}:
            for x in (-.423, .423):
                part((x, .48, .015, .154, .46, .97), .85)
        if kind == "sectional":
            part((.305, .40, .59, .39, .28, .54), .90)
    elif kind == "table":
        legs(.94)
        part((0, .95, 0, 1, .10, 1))
    elif kind == "bed":
        legs(.20)
        part((0, .35, 0, 1, .30, 1), .80, frame=True)
        part((0, .57, .04, .94, .17, .89))
        part((0, .58, -.44, 1, .84, .12), .85)
    elif kind == "shelf":
        for x in (-.46, .46):
            part((x, .5, 0, .08, 1, 1), .85)
        for y in (.04, .27, .50, .73, .96):
            part((0, y, 0, .84, .08, 1))
    elif kind == "cabinet":
        legs(.12)
        part((0, .55, -.04, 1, .90, .92), .85)
        for x in (-.25, .25):
            part((x, .55, .46, .48, .86, .08))
    elif kind in {"lamp", "floor_lamp"}:
        part((0, .035, 0, .70, .07, .70), .70, True, frame=True)
        part((0, .45, 0, .09, .90, .09), .75, True, frame=True)
        part((0, .82, 0, 1, .36, 1), 1.05, True)
    elif kind == "vase":
        part((0, .10, 0, .66, .20, .66), .85, True)
        part((0, .46, 0, 1.0, .64, 1.0), 1.0, True)
        part((0, .86, 0, .52, .28, .52), .92, True)
    elif kind == "rug":
        part((0, .5, 0, 1, 1, 1))
    else:
        # An open measurement frame does not imply an unknown product is a solid box.
        for x in (-.47, .47):
            for z in (-.47, .47):
                part((x, .5, z, .06, 1, .06))
        for y in (.025, .975):
            for edge in (-.47, .47):
                part((edge, y, 0, .06, .05, 1))
                part((0, y, edge, 1, .05, .06))

    lo, hi = scene.bounds
    scene.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    scene.apply_transform(np.diag([*(np.array(size) / (hi - lo)), 1.0]))
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(scene.export(file_type="glb"))
    tmp.replace(out)
