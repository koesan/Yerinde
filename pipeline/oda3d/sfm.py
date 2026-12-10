"""Camera poses with COLMAP (pycolmap): features -> sequential matching -> mapping -> undistortion."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pycolmap

from .config import SfmConfig


def _largest(recs: dict) -> pycolmap.Reconstruction | None:
    if not recs:
        return None
    return max(recs.values(), key=lambda r: r.num_reg_images())


def _map(kind: str, db: Path, images: Path, out: Path, errors: list) -> pycolmap.Reconstruction | None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    try:
        if kind == "global":
            recs = pycolmap.global_mapping(db, images, out, pycolmap.GlobalPipelineOptions())
        else:
            opts = pycolmap.IncrementalPipelineOptions()
            opts.multiple_models = False
            recs = pycolmap.incremental_mapping(db, images, out, opts)
    except Exception as exc:  # mapper can fail on hard videos; try the other one
        print(f"[sfm] {kind} mapping failed: {exc}")
        errors.append(f"{kind}: {exc}")
        return None
    return _largest(recs)


def local_dir(work: Path) -> Path:
    """COLMAP's SQLite database does not work on Google Drive (FUSE), so the
    work is done on the local disk and only the results are copied to work/."""
    base = Path(os.environ.get("ODA3D_LOCAL", "/content" if Path("/content").exists() else tempfile.gettempdir()))
    d = base / "_colmap_local" / Path(work).name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def reconstruction_stats(rec: pycolmap.Reconstruction, num_images: int) -> dict:
    return {
        "registered": rec.num_reg_images(),
        "total": num_images,
        "registered_ratio": rec.num_reg_images() / max(num_images, 1),
        "points3D": rec.num_points3D(),
        "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
        "mean_track_length": rec.compute_mean_track_length(),
    }


def run_sfm(work: Path, cfg: SfmConfig, max_image_size: int) -> dict:
    work = Path(work)
    local = local_dir(work)
    images = local / "images"
    print("[sfm] copying frames to the local disk…")
    shutil.copytree(work / "images", images)
    db = local / "database.db"
    num_images = len(list(images.glob("*.jpg")))

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = cfg.camera_model
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = max_image_size
    extraction.sift.max_num_features = cfg.max_num_features
    print(f"[sfm] extracting features ({num_images} frames)…")
    pycolmap.extract_features(
        db, images, camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader, extraction_options=extraction,
    )
    if not db.exists():
        raise RuntimeError(f"COLMAP database could not be created: {db}")

    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = cfg.seq_overlap
    pairing.quadratic_overlap = cfg.quadratic_overlap
    print("[sfm] sequential matching…")
    pycolmap.match_sequential(db, pairing_options=pairing)

    order = [cfg.mapper, "incremental" if cfg.mapper == "global" else "global"]
    best, best_kind, errors = None, None, []
    for kind in order:
        print(f"[sfm] {kind} mapping…")
        rec = _map(kind, db, images, local / f"sparse_{kind}", errors)
        if rec is None:
            continue
        ratio = rec.num_reg_images() / max(num_images, 1)
        print(f"[sfm] {kind}: {rec.num_reg_images()}/{num_images} frames registered")
        if best is None or rec.num_reg_images() > best.num_reg_images():
            best, best_kind = rec, kind
        if ratio >= cfg.min_registered_ratio:
            break
    if best is None:
        if errors:
            raise RuntimeError("COLMAP mapping failed:\n" + "\n".join(errors))
        raise RuntimeError(
            "No camera poses could be found. The video is probably too fast/blurry or the "
            "walls are too plain. Film again more slowly, including textured areas."
        )

    sparse = local / "sparse"
    sparse.mkdir()
    best.write(sparse)
    print("[sfm] undistorting images…")
    undist = local / "undistorted"
    pycolmap.undistort_images(undist, sparse, images)

    print("[sfm] copying the results to the work folder…")
    for src, dst in ((sparse, work / "colmap" / "sparse"), (undist, work / "undistorted")):
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
    shutil.copy(db, work / "colmap" / "database.db")  # just a copy, for inspection

    stats = reconstruction_stats(best, num_images)
    stats["mapper"] = best_kind
    stats["warnings"] = sfm_warnings(stats)
    (work / "sfm.json").write_text(json.dumps(stats, indent=2))
    shutil.rmtree(local, ignore_errors=True)
    return stats


def sfm_warnings(s: dict) -> list[str]:
    w = []
    if s["registered_ratio"] < 0.8:
        w.append(
            f"Only {s['registered_ratio']:.0%} of the frames were placed; parts of the room may be missing."
        )
    if s["mean_reprojection_error_px"] > 1.5:
        w.append("Reprojection error is high; the geometry may be shaky (blur or rolling shutter).")
    if s["points3D"] < 5000:
        w.append("Few 3D points; plain walls or low light. Training quality may drop.")
    return w
