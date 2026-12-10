"""Builds the Colab notebook for the fast photo-room pipeline (photos/video -> package in seconds).

    python build_photo_notebook.py   ->  notebooks/oda3d_photo_colab.ipynb
"""

import json
from pathlib import Path



def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str, hidden: bool = False) -> dict:
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


ROOT = Path(__file__).parent
MODULES = ["__init__", "config", "frames", "geometry", "da3", "occupancy", "texture", "objects", "completion", "colormap", "surface", "difix", "progress", "photoroom"]

cells = [md("""
# 📸 Oda3D — photo room (fast)

A few **photos** (or a short **video**) of a room → a package that opens in the Oda3D web app,
where products are placed **into your real photos** with correct size, perspective and occlusion.

- Processing takes **seconds on a GPU** (no per-room training).
- Models: Depth Anything 3 any-view model (cameras + depth) + **DA3METRIC-LARGE** (metric scale).
  Quality: `fast` = DA3-BASE · `balanced` = DA3-LARGE-1.1 · `best` = DA3-GIANT-1.1 (CC BY-NC, needs ≥12 GB GPU: L4/A100).

**Steps:** run the cells top to bottom (▶). At the end a `.zip` is downloaded → in the web app press
**"Zip aç"** (or drag the zip onto the page).

> *Runtime → Change runtime type → T4 GPU* (free) is enough.

### 📷 How to take the photos
- One photo **from each corner** towards the opposite side (4–8 photos), plus the spot where the product will go.
- Phone at **chest height, horizontal**; 0.5× wide angle if available. **Keep the floor in view.**
- Lights on; no blurry photos. A slow walk-around **video** also works (the sharpest frames are picked).
"""),
code("""
#@title 1) GPU check + installation (~2–4 min) { display-mode: "form" }
import subprocess, sys, os
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "NONE — Runtime > Change runtime type > T4 GPU (CPU works but is ~10x slower)")
def pip(*a):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)
# DA3 without its heavy optional dependencies (video export, gradio, xformers ...)
# its metadata says Python <=3.13, which pip reads as "not 3.13.x" (Colab now has 3.13): pure Python, works fine
pip("--no-deps", "--ignore-requires-python", "depth-anything-3==0.1.1")
pip("einops", "addict", "omegaconf", "open3d", "trimesh", "pillow-heif", "plotly", "xatlas", "scipy", "onnxruntime", "scikit-image")
os.makedirs("/content/oda3d", exist_ok=True)
print("✓ installed")
""", hidden=True),
md("## Package code\nThe cells below write the `oda3d` Python package to disk (no need to change them).")]

for m in MODULES:
    src = (ROOT / "oda3d" / f"{m}.py").read_text()
    cells.append(code(f"%%writefile /content/oda3d/{m}.py\n{src}"))

cells += [
md("## 1b) Optional: Difix3D+ (NVIDIA) for the AI-filled surfaces"),
code("""
#@title 1b) Install Difix3D+ (optional, ~3 min; skip it if you don't use DIFIX below) { display-mode: "form" }
#@markdown Difix pins old diffusers/transformers versions, so it gets its own environment (reusing Colab's torch);
#@markdown the pipeline talks to it as a worker process. Model: `nvidia/difix_ref` (~4 GB download).
import subprocess, sys, os
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); raise RuntimeError(c)
if not os.path.exists("/content/Difix3D"):
    sh("git clone -q --depth 1 https://github.com/nv-tlabs/Difix3D /content/Difix3D")
if not os.path.exists("/content/difixenv/bin/python"):
    try:
        sh(f"{sys.executable} -m venv --system-site-packages /content/difixenv")
    except RuntimeError:
        sh(f"{sys.executable} -m pip install -q virtualenv && {sys.executable} -m virtualenv --system-site-packages /content/difixenv")
sh("/content/difixenv/bin/python -m pip install -q diffusers==0.25.1 transformers==4.38.0 huggingface-hub==0.25.1 "
   "peft==0.9.0 accelerate==0.27.2 einops opencv-python-headless")
os.environ["DIFIX_PYTHON"] = "/content/difixenv/bin/python"
os.environ["DIFIX_SRC"] = "/content/Difix3D/src"
sys.path.insert(0, "/content")
import importlib, numpy as np
import oda3d.difix as difix
importlib.reload(difix)
# a real test (loads the model, ~5 GB the first time): shows the actual error here, not mid-build
try:
    t = (np.random.default_rng(0).random((256, 320, 3)) * 255).astype(np.uint8)
    out = difix.refine(t, t)
    print("✓ Difix works:", out.shape)
except Exception as e:
    print("✗ Difix does not work — the build continues without it:")
    print(e)
finally:
    difix.stop()  # frees its GPU memory; the build starts it again
""", hidden=True),
md("## 2) Photos or video"),
code("""
#@title 2) Upload { display-mode: "form" }
ROOM_NAME = "Salon"  #@param {type:"string"}
#@markdown Leave empty to get an upload button; or give a folder / video path on Drive.
INPUT_PATH = ""  #@param {type:"string"}
import glob, shutil
from pathlib import Path
up = Path("/content/uploads")
if INPUT_PATH:
    if INPUT_PATH.startswith("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    p = Path(INPUT_PATH)
    INPUTS = sorted(str(x) for x in p.iterdir()) if p.is_dir() else [str(p)]
else:
    from google.colab import files
    shutil.rmtree(up, ignore_errors=True); up.mkdir()
    os.chdir(up)
    got = files.upload()
    os.chdir("/content")
    INPUTS = sorted(str(up / n) for n in got)
print(len(INPUTS), "files:", [Path(x).name for x in INPUTS][:12])
""", hidden=True),
md("## 3) Build the room"),
code("""
#@title 3) Build (seconds on a GPU) { display-mode: "form" }
QUALITY = "auto"  #@param ["auto", "fast", "balanced", "best"]
SPLAT = "auto"  #@param ["auto", "on", "off"]
DIFIX = False  #@param {type:"boolean"}
#@markdown `DIFIX`: refine the AI-filled views with Difix3D+ (run cell 1b first; +~1–2 s per view on a T4/L4).
#@markdown `auto`: on a big GPU the DA3-Giant model is used and its Gaussian head also makes splats (3D view → "Splat").
import sys, importlib
from pathlib import Path
sys.path.insert(0, "/content")
if "INPUTS" not in globals():
    raise SystemExit("Run cell 2) Upload first (choose the photos).")
import oda3d.photoroom as pr
importlib.reload(pr)
from IPython.display import Image as IPImage, display
OUT = Path("/content/rooms") / ROOM_NAME.replace("/", "_")
meta = pr.build_photo_room(INPUTS, OUT, pr.PhotoRoomConfig(name=ROOM_NAME, quality=QUALITY, splat=SPLAT, difix=DIFIX))
t = meta["timings_s"]
print(f"\\n✓ {len(meta['photos'])} views · room ≈ {meta['room']['size_m'][0]:.2f} × {meta['room']['size_m'][2]:.2f} m"
      f" · total {sum(t.get(k, 0) for k in ('load', 'da3', 'align', 'mesh', 'texture', 'completion', 'splat')):.1f}s")
if "completion" in meta:
    print("AI completion (LaMa):", ", ".join(f"{p['name']} {p['filled']:.0%}" for p in meta["completion"]["planes"] if not p.get("skipped")))
if "texture" in meta:
    print(f"3D texture: {meta['texture']['pages']} × 4K pages, {meta['texture']['seen_fraction']:.0%} of the surface seen by a photo")
if "splat" in meta:
    print(f"Gaussian splats: {meta['splat']['count']:,}")
print("Each row: photo | depth (blue = near, red = far). Smooth, sharp-edged depth = good occlusion.")
display(IPImage(str(OUT / "preview.jpg"), width=900))
""", hidden=True),
code("""
#@title 4) 3D check: room mesh + photo positions { display-mode: "form" }
import numpy as np, trimesh, plotly.graph_objects as go
m = trimesh.load(OUT / "room.glb", force="mesh")
keep = np.random.default_rng(0).choice(len(m.faces), min(len(m.faces), 120_000), replace=False)
f = m.faces[keep]; v = m.vertices
c = m.visual.vertex_colors[:, :3]
fig = go.Figure([go.Mesh3d(x=v[:, 0], y=v[:, 2], z=v[:, 1], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                           vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in c], flatshading=True)])
cams = np.array([np.array(p["c2w"])[:3, 3] for p in meta["photos"]])
fig.add_scatter3d(x=cams[:, 0], y=cams[:, 2], z=cams[:, 1], mode="markers+text",
                  text=[str(i + 1) for i in range(len(cams))], marker=dict(size=5, color="orange"))
fig.update_layout(scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="z (m)", zaxis_title="height (m)"),
                  height=650, margin=dict(l=0, r=0, t=0, b=0))
fig.show()
""", hidden=True),
code("""
#@title 5) Download the package → in the web app: "Zip aç" { display-mode: "form" }
z = pr.zip_room(OUT, f"/content/{OUT.name}.zip")
print(f"{z} ({z.stat().st_size / 1e6:.1f} MB)")
from google.colab import files
files.download(str(z))
""", hidden=True),
md("""
### Troubleshooting
| Problem | Fix |
|---|---|
| "N views were not used (looking up/down …)" | Normal for videos; for photos keep the phone level |
| "Photos disagree about the scale" | Measure something known in the web app (📏 Ölç) and press *Ölçeği düzelt* |
| "Floor not found" | Take photos where the floor is visible |
| Product looks too big/small | Same as above: calibrate with a known length (door width ≈ 80–90 cm) |
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": cells}
out = ROOT.parent / "notebooks" / "oda3d_photo_colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out, f"({len(cells)} cells)")
