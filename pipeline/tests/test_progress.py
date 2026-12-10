"""Progress bar / remaining time of a build (no models, instant)."""
import time

from oda3d.progress import Tracker, plan


def test_progress_follows_stages():
    st = plan(8, "best", gpu=True, splats=True)
    assert 200 < sum(s for _, s in st) < 450  # an 8-photo room on a 4 GB GPU: ~4.5 min measured
    assert sum(s for _, s in plan(24, "best", True)) > sum(s for _, s in st)
    assert sum(s for _, s in plan(8, "best", True, difix=True)) > sum(s for _, s in plan(8, "best", True))
    tr = Tracker(st)
    p0 = tr.status()
    assert 0 <= p0["progress"] < 0.05 and p0["eta_s"] > 100
    tr.t0 -= 30  # 30 s in: DA3 done
    tr.log("[photoroom] depth + cameras: 24.2s; 8 views kept")
    p1 = tr.status()
    assert p1["progress"] > p0["progress"] and p1["stage"] == "depth alignment"
    tr.log("[photoroom] view surface (Poisson, holes closed): 1 triangles (74.5s)")  # stages may be skipped
    p2 = tr.status()
    assert p2["progress"] > 0.4 and p2["stage"] == "texture" and p2["eta_s"] < p1["eta_s"]
    tr.log("[photoroom] room ≈ 4.52 × 2.93 m")
    assert tr.status()["progress"] == 1.0


def test_progress_photo_only_skips_3d_stages():
    full = plan(8, "best", gpu=True, splats=True, difix=True, build_3d=True)
    photo_only = plan(8, "best", gpu=True, splats=True, difix=True, build_3d=False)
    keys = {k for k, _ in photo_only}
    assert not (keys & {"gaussian splats", "view surface", "texture:", "AI completion:"})
    assert {"depth + cameras", "room mesh", "pose refinement", "solid-space map", "room ≈"} <= keys
    assert sum(s for _, s in photo_only) < 0.35 * sum(s for _, s in full)
