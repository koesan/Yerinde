import pytest

# synthetic_room.py is a helper module (the test scene), not a pytest module
collect_ignore = ["synthetic_room.py"]


@pytest.fixture(autouse=True)
def _small_settings(monkeypatch):
    """Tests check behaviour, not final resolution: smaller meshes / fewer AI-fill views (production
    settings stay as they are)."""
    from oda3d import surface, texture

    monkeypatch.setattr(texture, "FACES", 60_000)
    monkeypatch.setattr(texture, "FILL_MAX_CAMS", 10)
    monkeypatch.setattr(surface, "DEPTH", 9)
    monkeypatch.setattr(surface, "MAX_TRIANGLES", 150_000)
