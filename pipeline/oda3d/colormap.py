"""Photo pose refinement by color map optimization (Zhou & Koltun, SIGGRAPH 2014; Open3D
`pipelines.color_map.run_rigid_optimizer`).

The cameras come from a feed-forward network (DA3) and are a few cm / about a degree off. Every photo
then lands a little beside where the others put the same surface: ghosting where photos are blended,
misaligned pieces where neighbouring triangles take different photos. Here each camera's 6-DoF pose is
optimized so that all photos agree on the colors of the fused mesh's vertices (photometric
consistency), with the mesh held fixed.

Measured on held-out photos (24-photo room): baked texture 20.76 -> 21.19 dB (SSIM .572 -> .599),
photo layers 22.08 -> 22.38 dB (SSIM .618 -> .640). Poses move 1-5 cm, 0.1-1.3 degrees. 300 iterations
or the non-rigid variant gave the same numbers as 100 rigid iterations (~3 s on a CPU).
"""

from __future__ import annotations

import numpy as np

MAX_MOVE_M = 0.15    # a refinement moving a camera further than this is not trusted (kept as it was)
MAX_TURN_DEG = 5.0


def refine_poses(mesh, images, depths, Ks, w2cs, iters: int = 100, max_depth: float = 10.0,
                 log=None) -> tuple[list[np.ndarray], dict]:
    """mesh: legacy o3d TriangleMesh with vertex colors; images uint8 [H,W,3]; depths float32 meters
    (0 = unknown) of the same size; Ks 3x3 for that size; w2cs 4x4. Returns refined w2cs + stats."""
    import open3d as o3d

    rgbd, params = [], []
    for img, d, K, w2c in zip(images, depths, Ks, w2cs):
        h, w = d.shape
        if img.shape[:2] != (h, w):
            import cv2

            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        dm = np.clip(np.nan_to_num(d) * 1000, 0, 65535).astype(np.uint16)
        rgbd.append(o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(img)), o3d.geometry.Image(dm), depth_scale=1000.0,
            depth_trunc=max_depth, convert_rgb_to_intensity=False))
        p = o3d.camera.PinholeCameraParameters()
        # Open3D pixel centers are at integers, ours (K from pixel-center + 0.5 math) at half pixels
        p.intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2] - 0.5, K[1, 2] - 0.5)
        p.extrinsic = np.asarray(w2c, np.float64)
        params.append(p)
    traj = o3d.camera.PinholeCameraTrajectory()
    traj.parameters = params
    opt = o3d.pipelines.color_map.RigidOptimizerOption(
        maximum_iteration=iters, maximum_allowable_depth=max_depth, depth_threshold_for_visibility_check=0.05)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        _, tr = o3d.pipelines.color_map.run_rigid_optimizer(o3d.geometry.TriangleMesh(mesh), rgbd, traj, opt)
    out, moves, turns, kept = [], [], [], 0
    for old, p in zip(w2cs, tr.parameters):
        new = np.asarray(p.extrinsic, np.float64)
        c_old, c_new = np.linalg.inv(old), np.linalg.inv(new)
        dt = float(np.linalg.norm(c_new[:3, 3] - c_old[:3, 3]))
        R = c_old[:3, :3].T @ c_new[:3, :3]
        da = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        if not np.isfinite(new).all() or dt > MAX_MOVE_M or da > MAX_TURN_DEG:
            out.append(np.asarray(old, np.float64).copy())
            kept += 1
            continue
        out.append(new)
        moves.append(dt)
        turns.append(da)
    stats = {"median_move_cm": round(float(np.median(moves)) * 100, 2) if moves else 0.0,
             "max_move_cm": round(float(np.max(moves)) * 100, 2) if moves else 0.0,
             "median_turn_deg": round(float(np.median(turns)), 3) if turns else 0.0, "rejected": kept}
    if log:
        log(f"[photoroom] pose refinement (color map optimization): cameras moved {stats['median_move_cm']:.1f} cm"
            f" (max {stats['max_move_cm']:.1f}), turned {stats['median_turn_deg']:.2f}° (median)"
            + (f", {kept} refinements rejected" if kept else ""))
    return out, stats


def refine_room(room_dir, iters: int = 100, log=print) -> dict:
    """Refine the cameras of a processed room in place (room.json c2w), from room.glb + photos + depth."""
    import json
    from pathlib import Path

    import cv2
    import open3d as o3d

    room_dir = Path(room_dir)
    meta = json.loads((room_dir / "room.json").read_text())
    mesh = o3d.io.read_triangle_mesh(str(room_dir / "room.glb"))
    imgs, deps, Ks, w2cs = [], [], [], []
    for p in meta["photos"]:
        dw, dh = p["depth_width"], p["depth_height"]
        d = np.fromfile(room_dir / p["depth"], dtype="<u2").reshape(dh, dw).astype(np.float32) * p["depth_unit"]
        img = cv2.cvtColor(cv2.imread(str(room_dir / p["file"])), cv2.COLOR_BGR2RGB)
        K = np.array(p["K"], np.float64)
        K[0] *= dw / p["width"]
        K[1] *= dh / p["height"]
        imgs.append(img)
        deps.append(d)
        Ks.append(K)
        w2cs.append(np.linalg.inv(np.array(p["c2w"], np.float64)))
    new, stats = refine_poses(mesh, imgs, deps, Ks, w2cs, iters=iters, log=log)
    for p, w2c in zip(meta["photos"], new):
        p["c2w"] = np.round(np.linalg.inv(w2c), 6).tolist()
    meta.setdefault("quality", {})["pose_refinement"] = stats
    (room_dir / "room.json").write_text(json.dumps(meta, indent=2))
    return meta
