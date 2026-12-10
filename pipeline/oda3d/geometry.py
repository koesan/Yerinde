"""Room geometry: TSDF mesh, floor/wall/ceiling planes, Y-up metric alignment.

Coordinate systems
- COLMAP world: arbitrary orientation and scale (what the splats are trained in).
- Room ("aligned"): Y up, floor at y=0, walls along the X/Z axes, units approximately meters.
  A (4x4, uniform scale s): p_room = A @ p_colmap
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------- planes / alignment

@dataclass
class Plane:
    normal: np.ndarray   # unit vector
    d: float             # n·x + d = 0
    inliers: int
    kind: str = ""       # floor | ceiling | wall | other

    def signed_dist(self, x: np.ndarray) -> np.ndarray:
        return x @ self.normal + self.d


def estimate_up(c2ws: np.ndarray) -> np.ndarray:
    """OpenCV cameras have y pointing down; the average of -y is roughly world up."""
    up = -c2ws[:, :3, 1].mean(0)
    return up / np.linalg.norm(up)


def fit_planes(points: np.ndarray, dist_thresh: float, max_planes: int = 12,
               min_ratio: float = 0.005, seed: int = 0) -> list[Plane]:
    """Sequential RANSAC (Open3D segment_plane)."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    total = len(points)
    planes = []
    o3d.utility.random.seed(seed)
    for _ in range(max_planes):
        if len(pcd.points) < max(100, total * min_ratio):
            break
        model, idx = pcd.segment_plane(distance_threshold=dist_thresh, ransac_n=3, num_iterations=2000)
        if len(idx) < total * min_ratio:
            break
        n = np.asarray(model[:3], np.float64)
        norm = np.linalg.norm(n)
        planes.append(Plane(n / norm, float(model[3] / norm), len(idx)))
        pcd = pcd.select_by_index(idx, invert=True)
    return planes


def classify_planes(planes: list[Plane], up: np.ndarray, centers: np.ndarray,
                    horiz_cos: float = 0.9, wall_cos: float = 0.2) -> dict:
    floor_cands, ceil_cands, walls = [], [], []
    for p in planes:
        c = float(p.normal @ up)
        if abs(c) >= horiz_cos:
            if c < 0:  # point the normal up
                p.normal, p.d = -p.normal, -p.d
            h = float(np.median(p.signed_dist(centers)))  # camera height above the plane
            (floor_cands if h > 0 else ceil_cands).append((p, h))
        elif abs(c) <= wall_cos:
            p.kind = "wall"
            walls.append(p)
    floor = ceiling = None
    if floor_cands:
        best_n = max(p.inliers for p, _ in floor_cands)
        big = [(p, h) for p, h in floor_cands if p.inliers >= 0.3 * best_n]
        floor = max(big, key=lambda t: t[1])[0]  # largest, lowest horizontal plane = floor (not a table)
        floor.kind = "floor"
    if ceil_cands:
        ceiling = max(ceil_cands, key=lambda t: t[0].inliers)[0]
        ceiling.kind = "ceiling"
    return {"floor": floor, "ceiling": ceiling, "walls": walls}


def manhattan_yaw(walls: list[Plane], up: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> float | None:
    """Dominant wall direction (mod 90°), inlier-weighted circular mean."""
    if not walls:
        return None
    s = c = 0.0
    for w in walls:
        n = w.normal - (w.normal @ up) * up
        if np.linalg.norm(n) < 1e-6:
            continue
        th = np.arctan2(n @ e2, n @ e1)
        s += w.inliers * np.sin(4 * th)
        c += w.inliers * np.cos(4 * th)
    if s == 0 and c == 0:
        return None
    return float(np.arctan2(s, c) / 4)


def plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


@dataclass
class Alignment:
    A: np.ndarray                 # 4x4, p_room = A @ p_colmap
    scale: float                  # colmap unit -> meters (estimated)
    floor_found: bool
    walls_found: int
    ceiling_height: float | None  # meters
    bounds_min: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bounds_max: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.A[:3, :3].T + self.A[:3, 3]

    def to_dict(self) -> dict:
        return {
            "matrix_rowmajor": self.A.tolist(),
            "scale_m_per_unit": self.scale,
            "floor_found": self.floor_found,
            "walls_found": self.walls_found,
            "ceiling_height_m": self.ceiling_height,
            "bounds_min": self.bounds_min.tolist(),
            "bounds_max": self.bounds_max.tolist(),
        }


def top_surface(y: np.ndarray, bin_m: float = 0.01, min_pts: int = 30) -> float:
    """Height of the highest horizontal surface that has some real support.

    When the camera looks mostly level the ceiling is a tiny fraction of the points, so a
    quantile cuts it off; instead take the highest 1 cm slice holding at least `min_pts`
    points (a few isolated outliers above it are ignored)."""
    if len(y) == 0:
        return 0.0
    lo, hi = float(np.quantile(y, 0.01)), float(y.max())
    if hi - lo < bin_m:
        return hi
    counts, edges = np.histogram(y, bins=int(np.ceil((hi - lo) / bin_m)), range=(lo, hi))
    need = max(min_pts, int(len(y) * 0.0005))
    for k in range(len(counts) - 1, -1, -1):
        if counts[k] >= need:
            return float(edges[k + 1])
    return float(np.quantile(y, 0.99))


def compute_alignment(points: np.ndarray, c2ws: np.ndarray, dist_thresh: float,
                      eye_height_m: float = 1.5, fixed_scale: float | None = None) -> tuple[Alignment, dict]:
    """fixed_scale: use this units->meters factor (e.g. 1.0 for already-metric input)
    instead of estimating it from the camera height."""
    centers = c2ws[:, :3, 3]
    up0 = estimate_up(c2ws)
    planes = fit_planes(points, dist_thresh)
    cls = classify_planes(planes, up0, centers)
    floor = cls["floor"]

    if floor is not None:
        up = floor.normal
        floor_d = floor.d
    else:  # fallback: the lowest 2% of points along the up direction
        up = up0
        floor_d = -float(np.quantile(points @ up, 0.02))
    cam_h = float(np.median(centers @ up + floor_d))
    if fixed_scale is not None:
        scale = float(fixed_scale)
    else:
        scale = eye_height_m / cam_h if cam_h > 1e-9 else 1.0

    e1, e2 = plane_basis(up)
    yaw = manhattan_yaw(cls["walls"], up, e1, e2)
    if yaw is None:  # no walls: main axis of the points (PCA)
        q = points - points.mean(0)
        q2 = np.stack([q @ e1, q @ e2], 1)
        evals, evecs = np.linalg.eigh(np.cov(q2.T))
        v = evecs[:, -1]
        yaw = float(np.arctan2(v[1], v[0]))
    X = np.cos(yaw) * e1 + np.sin(yaw) * e2
    Y = up
    Z = np.cross(X, Y)
    R = np.stack([X, Y, Z])  # rows: new axes
    A = np.eye(4)
    A[:3, :3] = scale * R
    A[1, 3] = scale * floor_d  # floor -> y = 0

    pr = points @ A[:3, :3].T + A[:3, 3]
    lo = np.quantile(pr, 0.01, axis=0)
    hi = np.quantile(pr, 0.99, axis=0)
    hi[1] = top_surface(pr[:, 1])
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    A[0, 3] -= cx
    A[2, 3] -= cz

    ceiling_h = None
    if cls["ceiling"] is not None:
        c = cls["ceiling"]
        # the ceiling plane n·x + d = 0 (n points up) -> height above the floor
        ch = float(scale * (floor_d - c.d))
        if 1.9 <= ch <= 4.5:  # guard against low shelves/hoods or far outlier planes
            ceiling_h = ch
    lo[0] -= cx; hi[0] -= cx; lo[2] -= cz; hi[2] -= cz
    lo[1] = 0.0
    if ceiling_h is not None:
        hi[1] = ceiling_h
    elif hi[1] < 2.2:
        # guard against collapsed room heights (e.g. countertop-only shots where ceiling isn't seen)
        hi[1] = max(hi[1], min(max(cam_h * scale + 0.9, 2.2), 2.6))

    al = Alignment(A=A, scale=scale, floor_found=floor is not None,
                   walls_found=len(cls["walls"]), ceiling_height=ceiling_h,
                   bounds_min=lo, bounds_max=hi)
    return al, cls


def room_c2w(al: Alignment, c2w: np.ndarray) -> np.ndarray:
    """Camera pose in room coordinates (rotation is re-orthonormalized)."""
    m = al.A @ c2w
    m[:3, :3] /= al.scale
    return m


def opencv_to_three_quat(R: np.ndarray) -> list[float]:
    """OpenCV camera (z forward, y down) -> three.js camera (−z forward, y up). Returns xyzw."""
    from scipy.spatial.transform import Rotation

    Rt = R @ np.diag([1.0, -1.0, -1.0])
    return Rotation.from_matrix(Rt).as_quat().tolist()


# ---------------------------------------------------------------- TSDF

def tsdf_fuse(rgbs, depths, Ks, w2cs, voxel: float, depth_trunc: float, weight_threshold: float = 3.0):
    """rgbs: uint8 [H,W,3] list, depths: float32 [H,W] (0 = empty). Returns a legacy TriangleMesh.

    Uses Open3D's VoxelBlockGrid (sparse, GPU when available); in Open3D 0.20 the
    older ScalableTSDFVolume returns empty meshes.
    """
    import open3d.core as o3c

    if o3c.cuda.is_available():
        try:
            return _tsdf_fuse(o3c.Device("CUDA:0"), rgbs, depths, Ks, w2cs, voxel, depth_trunc, weight_threshold)
        except RuntimeError as e:  # e.g. "invalid device ordinal" when called from a server worker thread
            print(f"[tsdf] GPU failed ({str(e)[:80]}), fusing on the CPU")
    return _tsdf_fuse(o3c.Device("CPU:0"), rgbs, depths, Ks, w2cs, voxel, depth_trunc, weight_threshold)


def _tsdf_fuse(dev, rgbs, depths, Ks, w2cs, voxel, depth_trunc, weight_threshold):
    import open3d as o3d
    import open3d.core as o3c

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=voxel, block_resolution=8, block_count=60_000, device=dev,
    )
    for rgb, d, K, w2c in zip(rgbs, depths, Ks, w2cs):
        depth = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(d[..., None], np.float32))).to(dev)
        color = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb, np.float32) / 255.0)).to(dev)
        Kt = o3c.Tensor(np.asarray(K, np.float64))
        ext = o3c.Tensor(np.asarray(w2c, np.float64))
        coords = vbg.compute_unique_block_coordinates(depth, Kt, ext, 1.0, float(depth_trunc))
        vbg.integrate(coords, depth, color, Kt, Kt, ext, 1.0, float(depth_trunc))
    # weight_threshold ~ how many views must see a surface; few-photo input needs 1
    return vbg.extract_triangle_mesh(weight_threshold=weight_threshold).to_legacy()


def clean_mesh(mesh, target_triangles: int, min_cluster_ratio: float = 0.01):
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        return mesh
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    small = counts[labels] < counts.max() * min_cluster_ratio
    mesh.remove_triangles_by_mask(small)
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_triangles)
    mesh.compute_vertex_normals()
    return mesh


def export_collider_glb(mesh, al: Alignment, path) -> dict:
    import trimesh

    v = al.apply(np.asarray(mesh.vertices))
    f = np.asarray(mesh.triangles)
    cols = np.asarray(mesh.vertex_colors)
    vc = (np.clip(cols, 0, 1) * 255).astype(np.uint8) if len(cols) else None
    tm = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=vc, process=False)
    tm.export(path)
    return {"vertices": int(len(v)), "triangles": int(len(f))}


def planarize(mesh, dist: float = 0.02, min_area: float = 0.25, max_planes: int = 40, angle_deg: float = 25.0,
              log=None):
    """Snap the near-planar parts of the room mesh onto their planes (walls, floor, cabinet doors,
    table tops). Network depth wobbles by a few cm; on flat surfaces that reads as melted, bumpy
    geometry and smears the texture. Planes are found by RANSAC on the vertices; a vertex is snapped
    only if it is within `dist` of the plane *and* its normal agrees, and only planes covering at least
    `min_area` m^2 are used (small things keep their shape). Returns the number of snapped vertices.
    """
    import open3d as o3d

    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices).copy()
    nrm = np.asarray(mesh.vertex_normals)
    tri = np.asarray(mesh.triangles)
    # area per vertex (1/3 of the adjacent triangles)
    t = v[tri]
    fa = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    va = np.zeros(len(v))
    np.add.at(va, tri.ravel(), np.repeat(fa / 3, 3))
    free = np.ones(len(v), bool)
    cos_min = np.cos(np.radians(angle_deg))
    snapped = 0
    planes = 0
    for _ in range(max_planes):
        idx = np.nonzero(free)[0]
        if len(idx) < 500:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(v[idx]))
        model, inl = pc.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=400)
        a, b, c, d = model
        n = np.array([a, b, c])
        n_len = np.linalg.norm(n)
        n, d = n / n_len, d / n_len
        inl = idx[np.asarray(inl)]
        ok = np.abs(nrm[inl] @ n) > cos_min
        inl = inl[ok]
        if va[inl].sum() < min_area:
            # the best plane left is small: done (but don't let it block the search forever)
            break
        # refine the plane on the agreeing vertices (least squares), then snap
        P = v[inl]
        cen = P.mean(0)
        _, _, vt = np.linalg.svd(P - cen, full_matrices=False)
        n2 = vt[2]
        sd = (v[inl] - cen) @ n2
        keep = np.abs(sd) < dist
        inl, sd = inl[keep], sd[keep]
        v[inl] -= sd[:, None] * n2[None]
        free[inl] = False
        snapped += len(inl)
        planes += 1
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.compute_vertex_normals()
    if log:
        log(f"[photoroom] planar surfaces: {planes} planes, {snapped / max(1, len(v)):.0%} of the mesh snapped")
    return snapped
