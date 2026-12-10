"""Run the stages in order. Each stage writes its output to work_dir; finished stages
are skipped (so after a Colab disconnect you continue where you left off).

    from oda3d.pipeline import Pipeline
    from oda3d.config import preset
    p = Pipeline(preset("dengeli", work_dir=Path("/content/drive/MyDrive/oda3d/salon")))
    p.frames("video.mp4"); p.sfm(); p.depth(); p.train(); p.geometry(); p.export()
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import PipelineConfig


class Pipeline:
    def __init__(self, cfg: PipelineConfig, device: str = "cuda"):
        self.cfg = cfg
        self.work = Path(cfg.work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._scene = None
        self._splats = None
        self._alignment = None
        (self.work / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # ----------------------------------------------------------------- helpers
    def _json(self, name: str) -> dict | None:
        p = self.work / name
        return json.loads(p.read_text()) if p.exists() else None

    @property
    def previews(self) -> Path:
        p = self.work / "previews"
        p.mkdir(exist_ok=True)
        return p

    @property
    def scene(self):
        if self._scene is None:
            from .scene import load_scene

            self._scene = load_scene(self.work / "undistorted")
        return self._scene

    @property
    def splats(self):
        if self._splats is None:
            from .gs import load_splats

            self._splats, _ = load_splats(self.work / "ckpt" / "final.pt", self.device)
        return self._splats

    # ----------------------------------------------------------------- stages
    def frames(self, video: str | Path, force: bool = False) -> dict:
        from .frames import contact_sheet, extract_frames

        done = self._json("frames.json")
        if done and not force:
            print("[frames] already done, skipping")
            return done
        stats = extract_frames(Path(video), self.work, self.cfg.frames)
        contact_sheet(self.work / "images", self.previews / "frames.jpg")
        print(f"[frames] {stats['selected']} frames selected ({stats['dropped_blurry']} blurry windows dropped)")
        return stats

    def sfm(self, force: bool = False) -> dict:
        from .sfm import run_sfm

        done = self._json("sfm.json")
        if done and not force and (self.work / "undistorted").exists():
            print("[sfm] already done, skipping")
            return done
        stats = run_sfm(self.work, self.cfg.sfm, self.cfg.frames.long_side)
        self._scene = None
        for w in stats["warnings"]:
            print("⚠️ ", w)
        return stats

    def depth(self, force: bool = False) -> dict | None:
        from .depth import compute_depth_priors

        if not self.cfg.depth.enabled:
            print("[depth] off")
            return None
        done = self._json("depth/depth.json")
        if done and not force:
            print("[depth] already done, skipping")
            return done
        rep = compute_depth_priors(self.scene, self.work / "depth", self.cfg.depth, self.device)
        print(f"[depth] prior used for {rep['used']}/{rep['total']} frames")
        return rep

    def train(self, force: bool = False) -> dict:
        from .train import quality_label, train

        done = self._json("train.json")
        if done and not force and (self.work / "ckpt" / "final.pt").exists():
            print("[train] already done, skipping")
            return done
        if force:
            for p in (self.work / "ckpt").glob("*.pt"):
                p.unlink()
        depth_dir = self.work / "depth" if self.cfg.depth.enabled else None
        m = train(self.scene, self.work, self.cfg.train, depth_dir, self.device)
        self._splats = None
        print(f"[train] done — PSNR {m.get('psnr')} SSIM {m.get('ssim')} → {quality_label(m.get('psnr'))}")
        return m

    def geometry(self, force: bool = False) -> dict:
        import open3d as o3d

        from .geometry import clean_mesh, compute_alignment, export_collider_glb, tsdf_fuse
        from .render import depth_maps

        out = self.work / "room"
        out.mkdir(exist_ok=True)
        done = self._json("geometry.json")
        if done and not force and (out / "collider.glb").exists():
            print("[geometry] already done, skipping")
            self._alignment = None
            return done
        g = self.cfg.geometry
        sc = self.scene
        pts = sc.points[sc.point_err <= np.quantile(sc.point_err, 0.95)]
        ext = float(np.max(np.quantile(pts, 0.99, 0) - np.quantile(pts, 0.01, 0)))
        voxel = ext / g.tsdf_resolution

        print("[geometry] rendering depth maps + TSDF fusion…")
        rgbs, depths, Ks, w2cs = [], [], [], []
        for rgb, d, K, w2c in depth_maps(self.splats, sc, div=2, alpha_min=g.depth_alpha_min, device=self.device):
            rgbs.append(rgb); depths.append(d); Ks.append(K); w2cs.append(w2c)
        mesh = tsdf_fuse(rgbs, depths, Ks, w2cs, voxel, depth_trunc=ext * 1.5)
        mesh = clean_mesh(mesh, g.mesh_target_triangles)
        o3d.io.write_triangle_mesh(str(self.work / "mesh_colmap.ply"), mesh)

        print("[geometry] floor/walls/ceiling + alignment…")
        verts = np.asarray(mesh.vertices)
        if len(verts) < 1000:  # mesh failed -> use the sparse points
            verts = pts
        sample = verts[np.random.default_rng(0).choice(len(verts), min(len(verts), 200_000), replace=False)]
        c2ws = np.stack([f.c2w for f in sc.frames])
        al, cls = compute_alignment(sample, c2ws, dist_thresh=voxel * 2.0, eye_height_m=g.eye_height_m)
        info = export_collider_glb(mesh, al, out / "collider.glb")
        res = {"alignment": al.to_dict(), "collider": info, "voxel": voxel,
               "planes": {"floor": cls["floor"] is not None, "ceiling": cls["ceiling"] is not None,
                          "walls": len(cls["walls"])}}
        (self.work / "geometry.json").write_text(json.dumps(res, indent=2))
        self._alignment = al
        size = al.bounds_max - al.bounds_min
        print(f"[geometry] estimated room: {size[0]:.2f} × {size[2]:.2f} m, height {size[1]:.2f} m "
              f"(floor {'found' if al.floor_found else 'NOT found'}, {al.walls_found} walls)")
        return res

    @property
    def alignment(self):
        if self._alignment is None:
            from .geometry import Alignment

            d = self._json("geometry.json")["alignment"]
            self._alignment = Alignment(
                A=np.array(d["matrix_rowmajor"]), scale=d["scale_m_per_unit"],
                floor_found=d["floor_found"], walls_found=d["walls_found"],
                ceiling_height=d["ceiling_height_m"],
                bounds_min=np.array(d["bounds_min"]), bounds_max=np.array(d["bounds_max"]),
            )
        return self._alignment

    def previews_render(self, video: bool = True) -> dict:
        from .render import flythrough_video, reference_images

        files = reference_images(self.splats, self.scene, self.alignment, self.previews, self.device)
        if video:
            files["video"] = str(flythrough_video(self.splats, self.scene, self.previews / "flythrough.mp4",
                                                  device=self.device))
        return files

    def export(self) -> Path:
        from .export import export_room, make_zip

        e = self.cfg.export
        geo = self._json("geometry.json")
        meta = export_room(
            self.splats, self.scene, self.alignment, self.work / "room",
            room_name=self.cfg.room_name, margin=self.cfg.geometry.crop_margin_m,
            min_opacity=e.min_opacity, make_spz=e.spz, keep_ply=e.keep_ply,
            collider_info=geo["collider"], metrics=self._json("train.json") or {},
            sfm=self._json("sfm.json") or {},
        )
        z = make_zip(self.work / "room", self.previews, self.work / f"{self.cfg.room_name}.zip")
        print(f"[export] {meta['splat']['count']:,} splats → {meta['splat']['file']}; package: {z}")
        return z
