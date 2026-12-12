import numpy as np

from oda3d.edit import stroke_prompt


def _ring(cx, cy, rx, ry, gap=0.0, n=80):
    t = np.linspace(0, 2 * np.pi * (1 - gap), n)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1).tolist()


def test_ring_around_an_object_is_a_lasso():
    p = stroke_prompt(_ring(300, 200, 120, 80), (480, 640))
    assert p["mode"] == "lasso"
    x0, y0, x1, y1 = p["box"]
    assert abs(x0 - 180) < 2 and abs(x1 - 420) < 2 and abs(y0 - 120) < 2 and abs(y1 - 280) < 2
    assert p["region"][200, 300] and not p["region"][20, 20]
    # a hand-drawn ring that does not quite close is still a ring
    assert stroke_prompt(_ring(300, 200, 120, 80, gap=0.12), (480, 640))["mode"] == "lasso"


def test_scribble_over_an_object_gives_points_along_it():
    line = np.stack([np.linspace(100, 400, 50), np.linspace(100, 300, 50)], 1).tolist()
    p = stroke_prompt(line, (480, 640))
    assert p["mode"] == "scribble" and p["box"] is None
    pts = np.array(p["points"])
    assert 2 <= len(pts) <= 8 and all(l == 1 for l in p["labels"])
    assert np.allclose(pts[0], [100, 100], atol=1) and np.allclose(pts[-1], [400, 300], atol=1)


def test_tiny_stroke_is_ignored():
    assert stroke_prompt([[10, 10], [11, 10], [12, 11]], (100, 100)) is None


def test_photo_fill_falls_back_to_lama(monkeypatch):
    import numpy as np

    from oda3d import edit, moebius

    img = np.full((128, 128, 3), 100, np.uint8)
    hole = np.zeros((128, 128), bool)
    hole[60:64, 60:64] = True  # small hole (< BIG_HOLE of the picture): Moebius alone
    calls = []
    monkeypatch.setattr(edit, "_lama_fill", lambda im, h: calls.append("lama") or im)

    def broken(*a, **k):
        raise RuntimeError("no network")

    monkeypatch.setattr(moebius, "inpaint", broken)
    edit._photo_fill(img, hole, log=lambda *_: None)
    assert calls == ["lama"]
    monkeypatch.setattr(moebius, "inpaint", lambda im, h, log=None, strength=1.0, **k: calls.append(("moebius", strength)) or im)
    edit._photo_fill(img, hole, log=lambda *_: None)
    assert calls == ["lama", ("moebius", 1.0)]          # Moebius first when it runs
    big = np.zeros_like(hole)
    big[20:80, 20:80] = True
    calls.clear()
    edit._photo_fill(img, big, log=lambda *_: None)
    assert calls == ["lama", ("moebius", edit.REFINE)]  # big hole: LaMa layout, Moebius re-draws it
    calls[:] = ["lama", ("moebius", 1.0)]
    monkeypatch.setenv("ODA3D_FILL", "lama")
    edit._photo_fill(img, hole, log=lambda *_: None)
    assert calls == ["lama", ("moebius", 1.0), "lama"]  # ODA3D_FILL=lama keeps LaMa only
