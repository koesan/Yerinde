"""Photo-room pipeline without the neural network: DA3 is replaced by ground truth from the
synthetic room (4.0 x 2.6 x 3.2 m), placed into a random rotation like a real reconstruction.

Checks the parts the web viewer relies on: view filtering, alignment (floor y=0, meters),
exported intrinsics scaled to the stored photo size, and depth files + camera poses that
unproject onto the real floor/ceiling.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import synthetic_room as s  # noqa: E402
from oda3d import da3  # noqa: E402
from oda3d.photoroom import PhotoRoomConfig, build_photo_room, depth_edges, select_views, subset  # noqa: E402

PW, PH = 672, 504   # "phone" photo size
DW, DH = 336, 252   # "network" processing size


def _views(n=8, add_down=True):
    poses = s.camera_path(n)
    if add_down:  # a view of the floor (people take these by accident)
        c = poses[0].copy()
        c[:3, :3] = c[:3, :3] @ Rotation.from_euler("x", -65, degrees=True).as_matrix()
        poses.append(c)
    return poses


def _fake_result(poses, R):
    K = s.intrinsics(DW, DH)
    imgs, depths, w2cs = [], [], []
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0.7, -0.3, 1.1]
    for c2w in poses:
        img, d = s.render(c2w, K, DW, DH)
        imgs.append(img)
        depths.append(d)
        w2cs.append(np.linalg.inv(T @ c2w))
    n = len(poses)
    return da3.DA3Result(
        images=np.stack(imgs), depth=np.stack(depths), conf=np.ones((n, DH, DW), np.float32),
        w2c=np.stack(w2cs), K=np.stack([K] * n), metric_scale=1.0, scale_spread=0.0,
        per_scale=np.ones(n), seconds={},
    )


def test_build_photo_room(tmp_path, monkeypatch):
    poses = _views()
    R = Rotation.from_euler("xyz", [20, -40, 75], degrees=True).as_matrix()
    fake = _fake_result(poses, R)
    monkeypatch.setattr(da3, "run", lambda imgs, **kw: fake)
    photos = [s.render(c, s.intrinsics(PW, PH), PW, PH)[0] for c in poses]

    meta = build_photo_room(photos, tmp_path / "room", PhotoRoomConfig(name="Test", device="cpu"), log=lambda m: None)

    # the floor shot was dropped
    assert len(meta["photos"]) == len(poses) - 1
    assert any("looking up/down" in w for w in meta["quality"]["warnings"])

    # room size in meters (walls may come out in either X/Z order)
    w, h, d = meta["room"]["size_m"]
    assert abs(min(w, d) - 3.2) < 0.05 and abs(max(w, d) - 4.0) < 0.05, meta["room"]
    assert meta["room"]["floor_found"]
    # these views never see the ceiling (top ray hits the walls below 2.5 m): the height is
    # the highest observed surface and the ceiling is reported as unknown
    assert 2.3 < meta["room"]["bounds_max"][1] <= 2.62, meta["room"]
    assert meta["room"]["ceiling_height_m"] is None
    half = np.array(meta["room"]["size_m"]) / 2

    lowest = []
    for p in meta["photos"]:
        c2w = np.array(p["c2w"])
        assert abs(c2w[1, 3] - 1.5) < 0.08          # camera height above the floor
        R_ = c2w[:3, :3]
        assert np.allclose(R_ @ R_.T, np.eye(3), atol=1e-4)  # rotation stays orthonormal
        K = np.array(p["K"])
        assert (p["width"], p["height"]) == (PW, PH)
        assert abs(K[0, 0] - s.intrinsics(PW, PH)[0, 0]) < 0.5  # scaled to the stored photo
        # depth file: raw uint16 mm with the declared size
        raw = np.fromfile(tmp_path / "room" / p["depth"], dtype="<u2")
        assert raw.size == p["depth_width"] * p["depth_height"]
        depth = raw.reshape(p["depth_height"], p["depth_width"]) * p["depth_unit"]
        # unproject exactly like the web viewer: K scaled to the depth size, pixel centers, c2w
        sx, sy = p["depth_width"] / p["width"], p["depth_height"] / p["height"]
        fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
        v, u = np.mgrid[0:p["depth_height"], 0:p["depth_width"]]
        z = depth
        pc = np.stack([(u + 0.5 - cx) / fx * z, (v + 0.5 - cy) / fy * z, z], -1).reshape(-1, 3)
        pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
        assert np.percentile(pw[:, 1], 0.1) > -0.03                     # nothing below the floor
        lowest.append(np.percentile(pw[:, 1], 0.5))
        assert np.percentile(pw[:, 1], 99.9) < 2.62                     # nothing above the ceiling
        # walls land on the room bounds (centered room, X/Z axes along the walls)
        assert np.percentile(np.abs(pw[:, 0]), 99.9) < half[0] + 0.03
        assert np.percentile(np.abs(pw[:, 2]), 99.9) < half[2] + 0.03

    assert abs(min(lowest)) < 0.03  # the views that see the floor put it at y = 0

    # solid-space map: inside the wall and inside the table are solid, the middle of the room is free
    occ = meta["occupancy"]
    vol = np.fromfile(tmp_path / "room" / occ["file"], np.uint8).reshape(occ["dims"])
    # room coords are the synthetic coords up to a yaw of k*90° and a shift: find the table via the solid map
    def solid(x, y, z):
        i = np.floor((np.array([x, y, z]) - occ["origin"]) / occ["voxel"]).astype(int)
        return bool(vol[tuple(i)]) if np.all((i >= 0) & (i < occ["dims"])) else None
    hx, hz = np.array(meta["room"]["size_m"])[[0, 2]] / 2
    cx, cz = (np.array(meta["room"]["bounds_min"]) + meta["room"]["bounds_max"])[[0, 2]] / 2
    # inside the walls (8 views don't see every bit of wall; most of the band must be solid)
    band = [solid(cx + sx * (hx + 0.15), 1.2, cz + t * hz * 0.8) for sx in (-1, 1) for t in np.linspace(-1, 1, 9)]
    band += [solid(cx + t * hx * 0.8, 1.2, cz + sz * (hz + 0.15)) for sz in (-1, 1) for t in np.linspace(-1, 1, 9)]
    assert np.mean([bool(b) for b in band]) > 0.7, band
    free_mid = np.mean([not solid(cx + dx, 1.4, cz + dz) for dx in (-0.8, 0, 0.8) for dz in (-0.6, 0, 0.6)])
    assert free_mid > 0.8, free_mid
    assert 0.02 < occ["solid_fraction"] < 0.6

    files = {p.name for p in (tmp_path / "room").iterdir()}
    assert {"room.json", "room.glb", "preview.jpg", "photos", "depth", "occupancy.u8"} <= files

    # view surface (Poisson): lies on the real surfaces (walls / floor / table), no balloons into the room
    import trimesh

    assert "room_surface.glb" in files and meta["surface"]["triangles"] > 1000
    sv = np.asarray(trimesh.load(tmp_path / "room" / "room_surface.glb", force="mesh").vertices)
    lo_, hi_ = np.array(meta["room"]["bounds_min"]), np.array(meta["room"]["bounds_max"])
    shell = np.minimum.reduce([np.abs(sv[:, 0] - lo_[0]), np.abs(sv[:, 0] - hi_[0]), np.abs(sv[:, 2] - lo_[2]),
                               np.abs(sv[:, 2] - hi_[2]), np.abs(sv[:, 1])])
    # the rest is the table (top at 0.75 m, legs/sides below it)
    on_real = (shell < 0.05) | ((sv[:, 1] < 0.8) & (sv[:, 1] > -0.02))
    assert on_real.mean() > 0.95, on_real.mean()
    assert ((shell > 0.3) & (sv[:, 1] > 0.9)).mean() < 0.01  # nothing floating in the open room
    assert json.loads((tmp_path / "room" / "room.json").read_text())["format"] == "oda3d-photoroom"


def test_select_views_and_median_scale():
    poses = _views(6, add_down=True)
    fake = _fake_result(poses, np.eye(3))
    fake.per_scale = np.array([1.0, 1.02, 0.98, 1.6, 1.0, 1.01, 1.0])  # view 3 disagrees
    fake.depth[5] *= 0.2  # view 5 becomes a "close-up"
    keep, dropped = select_views(fake, PhotoRoomConfig())
    assert dropped == {3: "inconsistent scale", 5: "too close", 6: "looking up/down"}
    r = subset(fake, keep)
    assert len(r.depth) == 4 and abs(r.metric_scale - 1.0) < 0.02


def test_depth_edges():
    d = np.ones((10, 10), np.float32)
    d[:, 5:] = 2.0
    e = depth_edges(d, 0.04)
    assert e[:, 4].all() and e[:, 5].all() and not e[:, :4].any() and not e[:, 6:].any()


def test_slugify():
    from oda3d.server import slugify

    assert slugify("Çocuk Odası 2") == "cocuk-odasi-2"
    assert slugify("../../etc") == "etc"
    assert slugify("   ") == "oda"


def test_refine_depth_snaps_edges_to_photo():
    from oda3d.photoroom import refine_depth

    # photo: dark object on the left half (edge at x = 400 of 800); network depth is low-res and its
    # edge is blurred over many pixels -> after refinement the jump should sit at the photo edge
    photo = np.full((400, 800, 3), 220, np.uint8)
    photo[:, :400] = 40
    d_lo = np.full((50, 100), 3.0, np.float32)
    d_lo[:, :50] = 1.5
    import cv2
    d_lo = cv2.GaussianBlur(d_lo, (0, 0), 1.5)
    out = refine_depth(d_lo, photo, 800)
    assert out.shape == (400, 800)
    row = out[200]
    assert abs(row[380] - 1.5) < 0.15 and abs(row[420] - 3.0) < 0.15, (row[380], row[420])
    jump = int(np.argmax(np.abs(np.diff(row))))
    assert abs(jump - 399) <= 3


@pytest.fixture(scope="module")
def shared_room(tmp_path_factory):
    """One room built once for the texture and completion tests (same photos; read-only use)."""
    from oda3d import surface, texture

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(texture, "FACES", 60_000)  # as conftest._small_settings (module scope: set here)
        mp.setattr(texture, "FILL_MAX_CAMS", 10)
        mp.setattr(surface, "DEPTH", 9)
        mp.setattr(surface, "MAX_TRIANGLES", 150_000)
        poses = _views(add_down=False)
        R = Rotation.from_euler("xyz", [10, 30, -20], degrees=True).as_matrix()
        fake = _fake_result(poses, R)
        mp.setattr(da3, "run", lambda imgs, **kw: fake)
        photos = [s.render(c, s.intrinsics(PW, PH), PW, PH)[0] for c in poses]
        room = tmp_path_factory.mktemp("shared") / "room"
        meta = build_photo_room(photos, room, PhotoRoomConfig(name="T", device="cpu"), log=lambda m: None)
    return room, meta


def test_texture_matches_photos(shared_room):
    """The baked 3D texture shows what the photos show: random surface points, colored through
    their UVs, must match the photo pixels they project to (catches flipped UVs, wrong views,
    broken visibility)."""
    import cv2
    import open3d as o3d
    import trimesh

    room, meta = shared_room
    t = meta["texture"]
    assert t["seen_fraction"] > 0.8 and t["texel_sources"]["photo"] > 4 * t["texel_sources"]["guessed"]

    scene = trimesh.load(room / "room_tex.glb")
    meshes = list(scene.geometry.values())
    assert len(meshes) == t["pages"]
    rng = np.random.default_rng(1)
    errs = []
    for m in meshes:
        tex = np.asarray(m.visual.material.baseColorTexture.convert("RGB"), np.float32) / 255
        pts, fi = trimesh.sample.sample_surface(m, 3000, seed=1)
        bc = trimesh.triangles.points_to_barycentric(m.triangles[fi], pts)
        uv = (bc[:, :, None] * m.visual.uv[m.faces[fi]]).sum(1)  # trimesh: v up (it flips glTF's v)
        h, w = tex.shape[:2]
        col = tex[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
        rs = o3d.t.geometry.RaycastingScene()
        rs.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
        for p in meta["photos"][:4]:
            img = cv2.cvtColor(cv2.imread(str(room / p["file"])), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            c2w, K = np.array(p["c2w"]), np.array(p["K"])
            cam = pts @ np.linalg.inv(c2w)[:3, :3].T + np.linalg.inv(c2w)[:3, 3]
            z = cam[:, 2]
            u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
            v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            ok = (z > 0.2) & (u > 2) & (v > 2) & (u < p["width"] - 3) & (v < p["height"] - 3)
            o = np.repeat(c2w[None, :3, 3], len(pts), 0)
            d = pts - o
            dist = np.linalg.norm(d, axis=1)
            hit = rs.cast_rays(o3d.core.Tensor(np.hstack([o, d / dist[:, None]]).astype(np.float32)))["t_hit"].numpy()
            ok &= np.abs(hit - dist) < 0.02  # visible from this photo
            errs.append(np.abs(img[v[ok].astype(int), u[ok].astype(int)] - col[ok]).mean(1))
    err = np.concatenate(errs)
    assert len(err) > 500
    # the procedural walls have sharp texture; a few samples on edges / chart borders may differ
    assert np.median(err) < 0.06, np.median(err)
    assert (err < 0.15).mean() > 0.85, (err < 0.15).mean()


def test_export_splat_room_coordinates(tmp_path):
    """Gaussians are moved exactly like the room: metric scale, then the room alignment."""
    from oda3d.geometry import Alignment
    from oda3d.photoroom import export_splat

    A = np.eye(4)
    A[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    A[:3, 3] = [0.5, 0.0, -0.2]
    al = Alignment(A=A, scale=1.0, floor_found=True, walls_found=4, ceiling_height=2.5,
                   bounds_min=np.array([-3.0, 0, -3]), bounds_max=np.array([3.0, 2.5, 3]))
    g = {"means": np.array([[1.0, 0.5, 0.0], [0.0, 0.2, 0.4], [50, 50, 50]]),
         "scales": np.full((3, 3), 0.01), "rotations": np.array([[1.0, 0, 0, 0]] * 3),
         "rgb": np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]]), "opacity": np.array([0.9, 0.8, 0.9]),
         "view": np.array([0, 1, 1])}
    info = export_splat(g, [0, 1], 2.0, al, tmp_path / "r.splat")
    assert info["count"] == 2  # the far-away one is dropped
    rec = np.fromfile(tmp_path / "r.splat", dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    want = al.apply(g["means"][:2] * 2.0)
    got = rec["p"][np.argsort(-rec["c"][:, 0].astype(int))]  # red one first
    assert np.allclose(got, want, atol=1e-5)
    assert np.allclose(rec["s"], 0.02, atol=1e-6)
    q = (rec["r"][np.argmax(rec["c"][:, 0])].astype(float) - 128) / 128  # identity rotated by A -> 90° about y
    assert np.allclose(np.abs(q), [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0], atol=0.02)


def test_inpaint_continues_pattern():
    """LaMa fill: known pixels stay as they are, a hole in a regular tile pattern is continued
    (much closer to the truth than a flat mean colour would be)."""
    from oda3d.completion import inpaint

    yy, xx = np.mgrid[0:400, 0:600]
    grout = ((yy % 40) < 3) | ((xx % 40) < 3)
    truth = np.where(grout[..., None], [150, 150, 145], [235, 232, 225]).astype(np.uint8)
    hole = np.zeros((400, 600), bool)
    hole[150:260, 220:380] = True
    img = truth.copy()
    img[hole] = 0
    out = inpaint(img, hole)
    import cv2

    far = cv2.dilate(hole.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    assert np.abs(out[far].astype(int) - truth[far]).max() <= 1
    err = np.abs(out[hole].astype(float) - truth[hole]).mean()
    flat = np.abs(truth[~hole].mean(0) - truth[hole].astype(float)).mean()
    assert err < 0.75 * flat, (err, flat)


def test_completion_fills_room_shell(shared_room):
    """AI completion: floor and wall planes are found, sit just behind the real surfaces, face into
    the room, and their seen parts show what the photos show."""
    import trimesh

    from oda3d.completion import BEHIND

    room, meta = shared_room
    c = meta["completion"]
    planes = {p["name"]: p for p in c["planes"]}
    assert not planes["floor"].get("skipped") and planes["floor"]["seen"] > 0.03
    assert not planes["ceiling"].get("skipped")  # always there (like the floor), seen from below
    walls = [p for n, p in planes.items() if n.startswith("wall")]
    assert len(walls) == 4 and all(not p.get("skipped") and p["seen"] > 0.3 for p in walls), walls
    # the walls are found where the scene's walls are (3.2 x 4.0 m room)
    w = c["walls"]
    assert abs(w["x+"] - w["x-"] - 3.2) < 0.1 and abs(w["z+"] - w["z-"] - 4.0) < 0.1, w
    scene = trimesh.load(room / "room_fill.glb")
    centre = (np.array(meta["room"]["bounds_min"]) + np.array(meta["room"]["bounds_max"])) / 2
    for m in scene.geometry.values():
        v = np.asarray(m.vertices)
        if np.ptp(v[:, 1]) < 1e-6 and v[0, 1] < 1.0:  # the floor (the ceiling is flat too, up high)
            assert abs(v[0, 1] + BEHIND) < 1e-4
        # every face points into the room
        fc = m.triangles_center
        assert ((centre - fc) * m.face_normals).sum(1).min() > 0


def test_objects_closed_from_photos(tmp_path, monkeypatch):
    """Closing the furniture by space carving: the synthetic table (a solid 0.9 x 0.75 x 0.8 m box) comes
    out as a solid of about its size and height (never invented beyond what the photos allow), and
    the missing faces are textured and not on top of the real mesh."""
    import trimesh

    from oda3d.objects import VOXEL, carve

    def look_at(pos, target):
        fwd = np.asarray(target, float) - pos
        fwd /= np.linalg.norm(fwd)
        x = np.cross(fwd, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, np.cross(fwd, x), fwd, pos
        return c2w

    centre = (s.TABLE[0] + s.TABLE[1]) / 2
    # the room ring + photos taken around the table (as people do when an object matters)
    poses = s.camera_path(8) + [
        look_at(np.array([centre[0] + 1.1 * np.cos(a), 1.45, centre[2] + 1.1 * np.sin(a)]), centre)
        for a in np.radians([20, 110, 200, 290])]
    R = Rotation.from_euler("xyz", [10, 30, -20], degrees=True).as_matrix()
    fake = _fake_result(poses, R)
    monkeypatch.setattr(da3, "run", lambda imgs, **kw: fake)
    photos = [s.render(c, s.intrinsics(PW, PH), PW, PH)[0] for c in poses]
    room = tmp_path / "room"
    meta = build_photo_room(photos, room, PhotoRoomConfig(name="T", device="cpu"), log=lambda m: None)
    import open3d as o3d

    # what the 3D view shows (closed Poisson surface + added object faces) covers every side of the box:
    # the sides the photos missed are closed by one of the two
    shown = [trimesh.load(room / n, force="mesh") for n in ("room_surface.glb", "room_fill.glb")]
    sc = o3d.t.geometry.RaycastingScene()
    for m in shown:
        sc.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32)))
    # room coordinates = synthetic ones up to a yaw of k*90 deg and a shift: the table top locates the box
    y1 = float(s.TABLE[1, 1])
    fc, fn_ = shown[0].triangles_center, shown[0].face_normals
    top_ = fc[(np.abs(fc[:, 1] - y1) < 0.03) & (np.abs(fn_[:, 1]) > 0.9)]
    (x0, z0), (x1, z1) = np.percentile(top_[:, [0, 2]], 2, axis=0), np.percentile(top_[:, [0, 2]], 98, axis=0)
    assert abs((x1 - x0) * (z1 - z0) - np.prod((s.TABLE[1] - s.TABLE[0])[[0, 2]])) < 0.25, (x0, x1, z0, z1)
    g = np.linspace(0.1, 0.9, 6)
    side = [[x0 + (x1 - x0) * a, y1 * b, z] for a in g for b in g for z in (z0, z1)]
    side += [[x, y1 * b, z0 + (z1 - z0) * a] for a in g for b in g for x in (x0, x1)]
    side += [[x0 + (x1 - x0) * a, y1, z0 + (z1 - z0) * b] for a in g for b in g]
    d = sc.compute_distance(o3d.core.Tensor(np.array(side, np.float32))).numpy()
    assert (d < 0.05).mean() > 0.9, np.percentile(d, [50, 90])
    solid, lo = carve(room, meta, meta["completion"]["walls"])
    vol = solid.sum() * VOXEL ** 3
    true = float(np.prod(s.TABLE[1] - s.TABLE[0]))
    # a visual hull is never smaller than the object; with 8 photos it should be close
    assert 0.8 * true < vol < 1.8 * true, (vol, true)
    ys = np.nonzero(solid.any((0, 2)))[0]
    top = lo[1] + (ys.max() + 1) * VOXEL
    assert abs(top - s.TABLE[1, 1]) < 0.08, top
    # the closed faces are not where the real mesh already is
    real = trimesh.load(room / "room.glb", force="mesh")
    fill = trimesh.load(room / "room_fill.glb", force="mesh")
    pts = fill.triangles_center[fill.triangles_center[:, 1] > 0.1]
    pts = pts[(pts[:, 1] < 0.9)]
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(o3d.core.Tensor(np.asarray(real.vertices, np.float32)), o3d.core.Tensor(np.asarray(real.faces, np.uint32)))
    d = rs.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    assert np.median(d) > 0.015, np.median(d)


def test_multiview_check_drops_floating_depth():
    """A wrong depth patch in one photo (a 'floating sheet' in front of the wall) is contradicted by
    the other photos - they look right through it - and dropped; correct depth is kept."""
    from oda3d.photoroom import consistent_masks

    poses = _views(add_down=False)
    K = s.intrinsics(DW, DH)
    depth = np.stack([s.render(c, K, DW, DH)[1] for c in poses])
    w2c = np.stack([np.linalg.inv(c) for c in poses])
    bad = depth.copy()
    bad[0, 60:140, 150:300] *= 0.6  # pulled 40 % towards the camera
    masks = np.ones(depth.shape, bool)
    out, st = consistent_masks(bad, np.stack([K] * len(poses)), w2c, masks)
    patch = np.zeros(depth.shape, bool)
    patch[0, 60:140, 150:300] = True
    assert out[patch].mean() < 0.2, out[patch].mean()     # the floating patch is gone
    assert out[~patch].mean() > 0.97, out[~patch].mean()  # the rest stays


def test_texture_atlas_keeps_large_surfaces(tmp_path):
    """A 9 m floor at 800 texels/m is wider than a 4096 page: no face may be dropped by the packer."""
    from oda3d.texture import bake_mesh

    nx, nz = 90, 30
    xs, zs = np.meshgrid(np.linspace(0, 9, nx + 1), np.linspace(0, 3, nz + 1), indexing="ij")
    v = np.stack([xs.ravel(), np.zeros(xs.size), zs.ravel()], 1)
    f = []
    for i in range(nx):
        for j in range(nz):
            a, b, c, d = i * (nz + 1) + j, i * (nz + 1) + j + 1, (i + 1) * (nz + 1) + j, (i + 1) * (nz + 1) + j + 1
            f += [(a, b, c), (b, d, c)]
    f = np.array(f)
    c2w = np.eye(4)
    c2w[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()  # looking down
    c2w[:3, 3] = [4.5, 3.0, 1.5]
    img = np.full((480, 640, 3), 128, np.uint8)
    K = s.intrinsics(640, 480)
    views = [{"img": img, "K": K, "c2w": c2w, "w2c": np.linalg.inv(c2w), "w": 640, "h": 480}]
    prims, st = bake_mesh(v, f, np.full((len(v), 3), 0.5), views, page=1024, max_pages=8)
    assert sum(len(p["idx"]) for p in prims) == len(f)


def test_depth_alignment_pulls_views_together():
    """One photo's depth is bent by a smooth, low-frequency error (what single-image depth networks do);
    aligning against the other photos removes most of it - and leaves correct photos alone."""
    from oda3d.photoroom import align_depths

    poses = _views(add_down=False)
    K = s.intrinsics(DW, DH)
    depth = np.stack([s.render(c, K, DW, DH)[1] for c in poses]).astype(np.float32)
    w2c = np.stack([np.linalg.inv(c) for c in poses])
    xx = np.linspace(-1, 1, DW)[None, :]
    warp = (1 + 0.06 * xx).astype(np.float32)  # 6 % too far on the right, 6 % too near on the left
    bad = depth.copy()
    bad[0] *= warp
    masks = depth > 0
    out, st = align_depths(bad, np.stack([K] * len(poses)), w2c, masks)
    err_before = np.abs(bad[0] - depth[0])[masks[0]].mean()
    err_after = np.abs(out[0] - depth[0])[masks[0]].mean()
    assert err_after < 0.5 * err_before, (err_before, err_after)
    others = np.abs(out[1:] - depth[1:])[masks[1:]].mean() / depth[1:][masks[1:]].mean()
    assert others < 0.01, others  # the good photos barely move


def test_pose_refinement_pulls_cameras_back():
    """Color map optimization: a camera nudged by 1 cm / 0.3 degrees (the size of the network's pose errors)
    lands closer to where the truth puts the surfaces in its image."""
    from oda3d.colormap import refine_poses
    from oda3d.geometry import tsdf_fuse

    poses = s.camera_path(6)
    K = s.intrinsics(PW, PH)
    imgs, deps = zip(*[s.render(c, K, PW, PH) for c in poses])
    w2c = [np.linalg.inv(c) for c in poses]
    mesh = tsdf_fuse(list(imgs), list(deps), [K] * 6, w2c, voxel=0.02, depth_trunc=12.0, weight_threshold=1.0)
    bad = poses[2].copy()
    bad[:3, :3] = bad[:3, :3] @ Rotation.from_euler("y", 0.3, degrees=True).as_matrix()
    bad[:3, 3] += [0.01, 0.0, 0.0]
    start = [w.copy() for w in w2c]
    start[2] = np.linalg.inv(bad)
    new, stats = refine_poses(mesh, list(imgs), list(deps), [K] * 6, start)

    # image-space error: view 2's true surface points, projected with the true vs. the estimated pose
    d = deps[2]
    vv, uu = np.mgrid[0:PH:8, 0:PW:8]
    z = d[vv, uu]
    ok = z > 0
    X = np.stack([(uu[ok] + 0.5 - K[0, 2]) / K[0, 0] * z[ok], (vv[ok] + 0.5 - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1)
    P = X @ poses[2][:3, :3].T + poses[2][:3, 3]

    def pix(w):
        c = P @ w[:3, :3].T + w[:3, 3]
        return np.stack([K[0, 0] * c[:, 0] / c[:, 2], K[1, 1] * c[:, 1] / c[:, 2]], 1)

    ref = pix(w2c[2])
    e0 = np.median(np.linalg.norm(pix(start[2]) - ref, axis=1))
    e1 = np.median(np.linalg.norm(pix(new[2]) - ref, axis=1))
    assert e1 < 0.8 * e0, (e0, e1, stats)


def test_refine_depth_preserves_holes_without_smearing():
    """Zero-depth holes (masked flying pixels) stay 0 and do not drag neighbouring valid depth outward."""
    from oda3d.photoroom import refine_depth

    photo = np.full((200, 300, 3), 180, np.uint8)
    d_lo = np.full((100, 150), 2.0, np.float32)
    d_lo[40:60, 60:90] = 0.0  # masked hole in the middle
    out = refine_depth(d_lo, photo, 300)
    assert out.shape == (200, 300)
    # hole interior stays zero
    assert (out[84:116, 124:176] == 0).all()
    # valid pixels right next to the hole stay at 2.0 m (no smearing toward infinity)
    ring = out[70:78, 120:180]
    assert np.allclose(ring, 2.0, atol=0.05), (ring.min(), ring.max())


def test_occupancy_single_vote_per_photo_and_lean_behind(tmp_path):
    """BEHIND_M (~0.20 m) marks wall thickness solid without inflating 0.45 m behind it;
    a single photo with >3000 rays casts at most one vote per voxel across chunks."""
    from oda3d.occupancy import BEHIND_M, build_occupancy

    assert 0.12 <= BEHIND_M <= 0.25
    w, h = 400, 300  # 100*75 = 7500 rays at step=4 (>2 chunks of 3000)
    K = s.intrinsics(w, h)
    # camera at (0, 1.2, 0) looking along +Z at a flat wall at z = 2.0 m
    c2w = np.eye(4)
    c2w[:3, 3] = [0.0, 1.2, 0.0]
    dep = np.full((h, w), 2.0, np.float32)
    (tmp_path / "depth").mkdir()
    np.clip(dep * 1000, 0, 65535).astype("<u2").tofile(tmp_path / "depth" / "00.u16")
    meta = {
        "room": {"bounds_min": [-2.0, 0.0, -1.0], "bounds_max": [2.0, 2.5, 2.5]},
        "photos": [{
            "file": "photos/00.jpg", "depth": "depth/00.u16",
            "width": w, "height": h, "depth_width": w, "depth_height": h,
            "depth_format": "uint16le", "depth_unit": 0.001,
            "K": K.tolist(), "c2w": c2w.tolist(),
        }],
    }
    (tmp_path / "room.json").write_text(json.dumps(meta))
    out = build_occupancy(tmp_path, step=4, log=lambda m: None)
    occ = out["occupancy"]
    vol = np.fromfile(tmp_path / occ["file"], np.uint8).reshape(occ["dims"])

    def is_solid(x, y, z):
        i = np.floor((np.array([x, y, z]) - occ["origin"]) / occ["voxel"]).astype(int)
        return bool(vol[tuple(i)])

    assert not is_solid(0.0, 1.2, 1.0)   # open air in front of wall
    assert is_solid(0.0, 1.2, 2.02)      # front surface of wall (1 photo!)
    assert is_solid(0.0, 1.2, 2.15)      # inside wall thickness
    assert not is_solid(0.0, 1.2, 2.45)  # 45 cm behind wall must NOT be solid


def test_alignment_guards_collapsed_room_height():
    """Countertop-only point cloud (max y = 1.2 m) does not collapse room height below 2.2 m."""
    from oda3d.geometry import compute_alignment

    rng = np.random.default_rng(0)
    # floor at y=0, low counter/wall points only up to y=1.2
    fl = np.column_stack([rng.uniform(-2, 2, 2000), np.zeros(2000), rng.uniform(-1.5, 1.5, 2000)])
    wl = np.column_stack([np.full(1000, 2.0), rng.uniform(0, 1.2, 1000), rng.uniform(-1.5, 1.5, 1000)])
    pts = np.vstack([fl, wl])
    c2w = np.eye(4)[None].repeat(4, axis=0)
    c2w[:, 1, 1] = -1.0  # OpenCV y-down -> up = +Y
    c2w[:, 1, 3] = 1.4
    al, _ = compute_alignment(pts, c2w, dist_thresh=0.03, fixed_scale=1.0)
    assert al.floor_found
    assert al.bounds_max[1] >= 2.2, al.bounds_max


def test_completion_closes_unseen_wall(tmp_path):
    """A wall with < 8% seen (even 0% seen) is closed cleanly rather than skipped."""
    import trimesh
    from oda3d.completion import build_completion

    # build a minimal room with 1 photo looking only at +Z wall (so -Z wall has 0% seen)
    w, h = 320, 240
    K = s.intrinsics(w, h)
    c2w = np.eye(4)
    c2w[:3, 3] = [0.0, 1.5, 0.0]
    img, dep = s.render(c2w, K, w, h)
    (tmp_path / "photos").mkdir()
    (tmp_path / "depth").mkdir()
    from PIL import Image
    Image.fromarray(img).save(tmp_path / "photos" / "00.jpg")
    np.clip(dep * 1000, 0, 65535).astype("<u2").tofile(tmp_path / "depth" / "00.u16")
    # dummy room.glb (box)
    trimesh.creation.box(extents=[4.0, 2.6, 3.2], transform=trimesh.transformations.translation_matrix([0, 1.3, 0])).export(
        tmp_path / "room.glb"
    )
    meta = {
        "room": {"bounds_min": [-2.0, 0.0, -1.6], "bounds_max": [2.0, 2.6, 1.6], "ceiling_height_m": 2.6},
        "photos": [{
            "file": "photos/00.jpg", "depth": "depth/00.u16",
            "width": w, "height": h, "depth_width": w, "depth_height": h,
            "depth_format": "uint16le", "depth_unit": 0.001,
            "K": K.tolist(), "c2w": c2w.tolist(),
        }],
    }
    (tmp_path / "room.json").write_text(json.dumps(meta))
    out = build_completion(tmp_path, close_objects=False, log=lambda m: None)
    planes = {p["name"]: p for p in out["completion"]["planes"]}
    assert set(planes) == {"floor", "ceiling", "wall_z-", "wall_x+", "wall_z+", "wall_x-"}
    assert not any(p.get("skipped") for p in planes.values()), planes


def test_pose_refinement_and_surface_trim_in_shared_room(shared_room):
    """Pose refinement runs on full-res room.glb, depth/*.u16 has no artificial mask holes,
    room_fill.glb + completion are present, and Poisson surface stays inside the room envelope
    while matching the TSDF mesh (median < 2 cm)."""
    import open3d as o3d
    import trimesh

    room, meta = shared_room
    assert "pose_refinement" in meta["quality"]
    assert "pose_refine" in meta["timings_s"]
    assert "completion" in meta and (room / "room_fill.glb").is_file()
    for p in meta["photos"]:
        dep = np.fromfile(room / p["depth"], dtype="<u2")
        assert (dep == 0).mean() < 0.01, (p["depth"], float((dep == 0).mean()))
    tsdf = trimesh.load(room / "room.glb", force="mesh", process=False)
    surf = trimesh.load(room / "room_surface.glb", force="mesh", process=False)
    V = np.asarray(surf.vertices, np.float64)
    lo = np.array(meta["room"]["bounds_min"], np.float64) - 0.20
    hi = np.array(meta["room"]["bounds_max"], np.float64) + 0.20
    assert np.all(V >= lo) and np.all(V <= hi), (V.min(0), V.max(0), lo, hi)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.asarray(tsdf.vertices, np.float32)),
                     o3d.core.Tensor(np.asarray(tsdf.faces, np.uint32)))
    dist = sc.compute_distance(o3d.core.Tensor(np.asarray(surf.vertices, np.float32))).numpy()
    assert np.median(dist) < 0.02, np.percentile(dist, [50, 95, 99, 100])


def test_build_photo_room_photo_only(tmp_path, monkeypatch):
    """build_3d=False produces everything needed for Photo Mode and skips all 3D-only stages
    (splat, surface, texture, completion), and _upgrade_rooms() never auto-builds them."""
    from oda3d import server

    poses = _views(n=6, add_down=False)
    R = Rotation.from_euler("xyz", [15, -25, 40], degrees=True).as_matrix()
    fake = _fake_result(poses, R)
    seen_kw = {}

    def fake_run(imgs, **kw):
        seen_kw.update(kw)
        return fake

    monkeypatch.setattr(da3, "run", fake_run)
    photos = [s.render(c, s.intrinsics(PW, PH), PW, PH)[0] for c in poses]

    room = tmp_path / "photo_only"
    meta = build_photo_room(
        photos, room, PhotoRoomConfig(name="PhotoOnly", device="cpu", splat="on"),
        log=lambda m: None, build_3d=False,
    )

    assert seen_kw.get("gaussians") is False
    assert meta["build_3d"] is False
    saved = json.loads((room / "room.json").read_text())
    assert saved["build_3d"] is False
    assert "pose_refinement" in saved["quality"]
    assert "occupancy" in saved

    files = {p.name for p in room.iterdir()}
    assert {"room.json", "room.glb", "occupancy.u8", "preview.jpg", "photos", "photos_hd", "depth"} <= files
    assert len(list((room / "photos").glob("*.jpg"))) == len(poses)
    assert len(list((room / "depth").glob("*.u16"))) == len(poses)
    for skipped in ("room.splat", "room_surface.glb", "room_tex.glb", "room_fill.glb"):
        assert skipped not in files
    for key in ("splat", "surface", "texture", "completion"):
        assert key not in saved

    # _upgrade_rooms must never auto-build 3D stages for build_3d=False rooms
    monkeypatch.setattr(server, "ROOMS", tmp_path)
    server._upgrade_rooms()
    files_after = {p.name for p in room.iterdir()}
    for skipped in ("room_surface.glb", "room_tex.glb", "room_fill.glb"):
        assert skipped not in files_after
