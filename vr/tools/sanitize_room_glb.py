"""Rewrite a raw scan mesh (POSITION + COLOR_0, no material/normals) into a glb the PICO glTF loader accepts.

Usage: python sanitize_room_glb.py <in.glb> <out.glb> [--split N] [--no-color] [--no-normals] [--no-material]

Reads the single-primitive mesh from <in.glb>, then writes a glb with:
  - POSITION (float32 VEC3), NORMAL (float32 VEC3, area-weighted vertex normals)
  - COLOR_0 (unsigned-byte normalized VEC4, kept from the source)
  - indices as uint16 chunks (--split vertices per primitive, default: one uint32 primitive)
  - one double-sided white PBR material so the primitive is never material-less
Scale (meters) and orientation are untouched.
"""

import argparse
import json
import struct

import numpy as np


def read_glb(path):
    b = open(path, "rb").read()
    jl, _ = struct.unpack("<II", b[12:20])
    j = json.loads(b[20 : 20 + jl])
    off = 20 + jl
    bl, _ = struct.unpack("<II", b[off : off + 8])
    return j, b[off + 8 : off + 8 + bl]


def accessor(j, bin_, idx, dtype, comps):
    a = j["accessors"][idx]
    bv = j["bufferViews"][a["bufferView"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    n = a["count"] * comps
    arr = np.frombuffer(bin_, dtype=dtype, count=n, offset=start)
    return arr.reshape(-1, comps) if comps > 1 else arr


def vertex_normals(pos, idx):
    tri = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)  # area-weighted
    nrm = np.zeros_like(pos, dtype=np.float64)
    for k in range(3):
        np.add.at(nrm, tri[:, k], fn)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return (nrm / ln).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-normals", action="store_true")
    ap.add_argument("--no-material", action="store_true")
    args = ap.parse_args()

    j, bin_ = read_glb(args.src)
    prim = j["meshes"][0]["primitives"][0]
    pos = accessor(j, bin_, prim["attributes"]["POSITION"], np.float32, 3).copy()
    col = accessor(j, bin_, prim["attributes"]["COLOR_0"], np.uint8, 4).copy()
    idx = accessor(j, bin_, prim["indices"], np.uint32, 1).copy()
    nrm = None if args.no_normals else vertex_normals(pos, idx)

    chunks = []  # (vertex ids used, local indices)
    if args.split:
        tri = idx.reshape(-1, 3)
        # Sort triangles spatially (by x then z cell) so chunks stay compact.
        cen = pos[tri].mean(axis=1)
        order = np.lexsort((cen[:, 2], cen[:, 0]))
        tri = tri[order]
        start = 0
        while start < len(tri):
            used = {}
            end = start
            while end < len(tri) and len(used) + 3 <= args.split:
                for v in tri[end]:
                    used.setdefault(int(v), len(used))
                end += 1
            sub = tri[start:end]
            verts = np.fromiter(used.keys(), dtype=np.int64, count=len(used))
            remap = np.vectorize(used.__getitem__, otypes=[np.uint16])
            chunks.append((verts, remap(sub.reshape(-1)).astype(np.uint16)))
            start = end
    else:
        chunks.append((np.arange(len(pos)), idx.astype(np.uint32)))

    out = bytearray()
    views, accs, prims = [], [], []

    def add_view(data, target):
        while len(out) % 4:
            out.append(0)
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data), "target": target})
        out.extend(data)
        return len(views) - 1

    for verts, lidx in chunks:
        p = pos[verts]
        attrs = {}
        v = add_view(lidx.tobytes(), 34963)
        accs.append({
            "bufferView": v, "componentType": 5123 if lidx.dtype == np.uint16 else 5125,
            "count": int(lidx.size), "type": "SCALAR",
            "max": [int(lidx.max())], "min": [int(lidx.min())],
        })
        iacc = len(accs) - 1
        v = add_view(p.tobytes(), 34962)
        accs.append({"bufferView": v, "componentType": 5126, "count": len(p), "type": "VEC3",
                     "max": p.max(axis=0).tolist(), "min": p.min(axis=0).tolist()})
        attrs["POSITION"] = len(accs) - 1
        if nrm is not None:
            v = add_view(nrm[verts].tobytes(), 34962)
            accs.append({"bufferView": v, "componentType": 5126, "count": len(p), "type": "VEC3"})
            attrs["NORMAL"] = len(accs) - 1
        if not args.no_color:
            v = add_view(col[verts].tobytes(), 34962)
            accs.append({"bufferView": v, "componentType": 5121, "normalized": True,
                         "count": len(p), "type": "VEC4"})
            attrs["COLOR_0"] = len(accs) - 1
        pr = {"attributes": attrs, "indices": iacc, "mode": 4}
        if not args.no_material:
            pr["material"] = 0
        prims.append(pr)

    gltf = {
        "asset": {"version": "2.0", "generator": "sanitize_room_glb.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "room_surface", "mesh": 0}],
        "meshes": [{"name": "room_surface", "primitives": prims}],
        "accessors": accs,
        "bufferViews": views,
        "buffers": [{"byteLength": len(out)}],
    }
    if not args.no_material:
        gltf["materials"] = [{
            "name": "room",
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 1.0},
        }]

    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    body = bytes(out) + b"\0" * (-len(out) % 4)
    total = 12 + 8 + len(js) + 8 + len(body)
    with open(args.dst, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(body), 0x004E4942) + body)
    print(f"wrote {args.dst}: {len(pos)} verts, {len(idx)//3} tris, {len(chunks)} primitive(s), {total} bytes")


if __name__ == "__main__":
    main()
