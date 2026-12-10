"""Builds the Colab notebook: embeds the oda3d package as %%writefile cells.

    python build_notebook.py   ->  notebooks/oda3d_colab.ipynb
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent
MODULES = ["__init__", "config", "frames", "sfm", "scene", "depth", "plyio", "gs", "train",
           "geometry", "render", "export", "pipeline"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str, hidden: bool = False) -> dict:
    meta = {"cellView": "form"} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = []
cells.append(md("""
# 🏠 Oda3D: from phone video to a 3D room

This notebook turns a **normal phone video** into a high-quality **3D room** (Gaussian splatting).
The result opens in the `oda3d/web` viewer.

**Steps** (run the cells top to bottom with ▶):
1. Settings and GPU check
2. Installation (~5–10 min the first time; includes the gsplat compile)
3. Upload the video
4. Frame selection → camera poses (COLMAP) → depth prior → training → room geometry
5. **Reference images and video**: see what the result looks like before downloading
6. Download the package (`.zip`) → run `npm run add-room -- oda.zip` in the web project

> **GPU:** *Runtime → Change runtime type → T4 GPU* (free) or L4/A100 (faster).
> **Save to Drive:** recommended. If Colab disconnects, run the cells again and it continues where it left off.

### 🎥 Filming tips (they affect quality the most)
- **1–3 minutes**, walk **slowly**; avoid fast turns (they cause blur).
- Hold the phone at **chest height** and walk along the walls in a circle; then a second lap pointing slightly at the floor and the ceiling.
- Turn **on** every light; daylight is best. Use **4K/1080p at 30 fps**; keep stabilization on.
- Where there are mirrors, TV screens or large windows, film them briefly (they reflect and cause artifacts).
- Plain white walls are hard: film them so that furniture, frames or corners are also in the frame.
"""))

cells.append(code("""
#@title 1) Settings and GPU check { display-mode: "form" }
ROOM_NAME = "salon"  #@param {type:"string"}
QUALITY = "dengeli"  #@param ["hizli", "dengeli", "en_iyi"]
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
#@markdown **Depth prior model:** `Small` = Apache-2.0 (commercial OK) · `Large` = higher quality, non-commercial (CC-BY-NC)
DEPTH_MODEL = "Small"  #@param ["Small", "Large", "Off"]
#@markdown Phone height while filming (meters), used for the initial scale estimate; you can calibrate it in the web viewer.
EYE_HEIGHT_M = 1.5  #@param {type:"number"}

import subprocess, os
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
if not gpu:
    raise SystemExit("⚠️ No GPU! Runtime → Change runtime type → choose a GPU.")
print("GPU:", gpu)
if "T4" in gpu and QUALITY == "en_iyi":
    print("ℹ️ 'en_iyi' on a T4 can take 1.5–2.5 hours; 'dengeli' is recommended.")

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = f"/content/drive/MyDrive/oda3d/{ROOM_NAME}"
else:
    WORK = f"/content/oda3d_work/{ROOM_NAME}"
os.makedirs(WORK, exist_ok=True)
print("Work folder:", WORK)
""", hidden=True))

cells.append(code("""
#@title 2) Installation (first time ~5–10 min) { display-mode: "form" }
import subprocess, sys, time
t0 = time.time()
def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise RuntimeError(f"Command failed: {cmd}")
    return r

print("• Python packages…")
sh(f"{sys.executable} -m pip install -q ninja open3d trimesh imageio[ffmpeg] scipy")
# CUDA COLMAP (GPU SIFT); if it doesn't work, the CPU version
r = sh(f"{sys.executable} -m pip install -q pycolmap-cuda12", check=False)
if r.returncode != 0:
    sh(f"{sys.executable} -m pip install -q pycolmap")
sh(f"{sys.executable} -m pip install -q gsplat")
# fast SSIM (optional; otherwise the pure-PyTorch version is used)
sh(f"{sys.executable} -m pip install -q --no-build-isolation git+https://github.com/rahul-goel/fused-ssim@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38", check=False)

print("• Node 22 (for SPZ compression)…")
_nv = sh("node --version", check=False).stdout.strip().lstrip("v").split(".")[0]
if not _nv.isdigit() or int(_nv) < 22:
    sh("curl -fsSL https://deb.nodesource.com/setup_22.x | bash - > /dev/null && apt-get install -y -qq nodejs > /dev/null", check=False)
print("  node", sh("node --version", check=False).stdout.strip())

print("• Compiling gsplat CUDA kernels (once, a few minutes)…")
import torch
from gsplat import rasterization
_m = torch.zeros(1, 3, device="cuda"); _m[0, 2] = 2
rasterization(_m, torch.tensor([[1., 0, 0, 0]], device="cuda"), torch.full((1, 3), .1, device="cuda"),
              torch.ones(1, device="cuda"), torch.ones(1, 3, device="cuda"),
              torch.eye(4, device="cuda")[None], torch.tensor([[[50., 0, 32], [0, 50, 32], [0, 0, 1]]], device="cuda"), 64, 64)
import pycolmap
print(f"✓ Ready ({(time.time()-t0)/60:.1f} min) — torch {torch.__version__}, pycolmap {pycolmap.__version__}")
""", hidden=True))

cells.append(md("### Package code\nThe cell below writes the `oda3d` Python package to disk (no need to change it)."))
pkg = ["import os\nos.makedirs('/content/oda3d', exist_ok=True)\nprint('package folder ready')"]
cells.append(code(pkg[0], hidden=False))
for m in MODULES:
    src = (ROOT / "oda3d" / f"{m}.py").read_text()
    cells.append(code(f"%%writefile /content/oda3d/{m}.py\n{src}"))

cells.append(code("""
#@title 3) Upload the video (or give its path on Drive) { display-mode: "form" }
#@markdown If you leave this empty, an upload button appears. A Drive path is faster for big videos: e.g. `/content/drive/MyDrive/videolar/salon.mp4`
VIDEO_PATH = ""  #@param {type:"string"}
import os, shutil, sys
sys.path.insert(0, "/content")
if not VIDEO_PATH:
    existing = [f for f in os.listdir(WORK) if f.lower().endswith((".mp4", ".mov", ".m4v"))]
    if existing:
        VIDEO_PATH = os.path.join(WORK, existing[0]); print("Using the existing video:", VIDEO_PATH)
    else:
        from google.colab import files
        up = files.upload()
        name = next(iter(up))
        VIDEO_PATH = os.path.join(WORK, name)
        shutil.move(name, VIDEO_PATH)
print("Video:", VIDEO_PATH, f"({os.path.getsize(VIDEO_PATH)/1e6:.0f} MB)")
""", hidden=True))

cells.append(code("""
#@title 4) Frame selection { display-mode: "form" }
import importlib, sys
from pathlib import Path
from IPython.display import Image, display
sys.path.insert(0, "/content")
import oda3d.config as C
importlib.reload(C)
from oda3d.pipeline import Pipeline

cfg = C.preset(QUALITY)
cfg.room_name = ROOM_NAME
cfg.work_dir = Path(WORK)
cfg.geometry.eye_height_m = EYE_HEIGHT_M
if DEPTH_MODEL == "Off":
    cfg.depth.enabled = False
else:
    cfg.depth.model = f"depth-anything/Depth-Anything-V2-{DEPTH_MODEL}-hf"
P = Pipeline(cfg)
st = P.frames(VIDEO_PATH)
print(st)
display(Image(str(P.previews / "frames.jpg"), width=1000))
""", hidden=True))

cells.append(code("""
#@title 5) Camera poses (COLMAP) + 3D point cloud { display-mode: "form" }
import numpy as np, plotly.graph_objects as go
s = P.sfm()
print(f"Frames placed: {s['registered']}/{s['total']} · points: {s['points3D']:,} · "
      f"reprojection error: {s['mean_reprojection_error_px']:.2f} px · mapper: {s['mapper']}")
for w in s["warnings"]: print("⚠️", w)
sc = P.scene
idx = np.random.default_rng(0).choice(len(sc.points), min(60000, len(sc.points)), replace=False)
pts, cols = sc.points[idx], sc.colors[idx]
cams = sc.centers
fig = go.Figure([
    go.Scatter3d(x=pts[:,0], y=pts[:,1], z=pts[:,2], mode="markers",
                 marker=dict(size=1.2, color=[f"rgb({r},{g},{b})" for r,g,b in cols]), name="points"),
    go.Scatter3d(x=cams[:,0], y=cams[:,1], z=cams[:,2], mode="lines+markers",
                 marker=dict(size=2, color="red"), line=dict(color="red"), name="camera path"),
])
fig.update_layout(height=650, scene=dict(aspectmode="data"), margin=dict(l=0, r=0, t=30, b=0),
                  title="Sparse point cloud (red: camera path) · drag with the mouse")
fig.show()
""", hidden=True))

cells.append(code("""
#@title 6) Depth prior (flat walls, fewer floaters) { display-mode: "form" }
import matplotlib.pyplot as plt, numpy as np
rep = P.depth()
if rep:
    names = [n for n, e in rep["frames"].items() if e["used"]][:: max(1, rep["used"] // 4)][:4]
    if names:
        fig, ax = plt.subplots(2, len(names), figsize=(4 * len(names), 6))
        ax = np.array(ax).reshape(2, -1)
        for k, n in enumerate(names):
            ax[0, k].imshow(plt.imread(str(P.work / "undistorted" / "images" / n))); ax[0, k].set_title(n); ax[0, k].axis("off")
            d = np.load(P.work / "depth" / (Path(n).stem + ".npy")).astype(float)
            ax[1, k].imshow(np.where(d > 0, 1 / np.maximum(d, 1e-6), 0), cmap="turbo"); ax[1, k].axis("off")
        plt.tight_layout(); plt.show()
""", hidden=True))

cells.append(code("""
#@title 7) Training (longest step; progress is printed) { display-mode: "form" }
#@markdown If Colab disconnects: run cells 1, 2, 4 and then this one again; it resumes from the last checkpoint.
m = P.train()
from oda3d.train import quality_label
print(f"\\n✓ Quality: PSNR {m.get('psnr')} dB · SSIM {m.get('ssim')} → {quality_label(m.get('psnr'))}")
print(f"  Gaussians: {m['gaussians']:,} · time: {m['train_minutes']} min")
""", hidden=True))

cells.append(code("""
#@title 8) Test frames: real photo (left) vs. 3D render (right) { display-mode: "form" }
from IPython.display import Image, display
ev = sorted((P.previews / "eval").glob("*.jpg"))
print(f"{len(ev)} test frames (these frames were NOT used in training: an honest quality measure)")
for p in ev[:: max(1, len(ev) // 4)][:4]:
    display(Image(str(p), width=1100))
""", hidden=True))

cells.append(code("""
#@title 9) Room geometry: floor, walls, scale, collider mesh { display-mode: "form" }
import numpy as np, plotly.graph_objects as go, trimesh
g = P.geometry()
a = g["alignment"]
size = np.array(a["bounds_max"]) - np.array(a["bounds_min"])
print(f"Estimated room: {size[0]:.2f} m × {size[2]:.2f} m, height {size[1]:.2f} m (scale: estimated from phone height)")
print(f"Floor: {'✓' if a['floor_found'] else '✗ NOT found'} · walls: {a['walls_found']} · ceiling: {'✓' if g['planes']['ceiling'] else '—'}")
print(f"Collider mesh: {g['collider']['triangles']:,} triangles")
tm = trimesh.load(P.work / "room" / "collider.glb", force="mesh")
v, f = tm.vertices, tm.faces
step = max(1, len(f) // 120000)
f = f[::step]
vc = tm.visual.vertex_colors[:, :3] if hasattr(tm.visual, "vertex_colors") else None
fig = go.Figure(go.Mesh3d(x=v[:,0], y=v[:,2], z=v[:,1], i=f[:,0], j=f[:,2], k=f[:,1],
                          vertexcolor=[f"rgb({r},{g_},{b})" for r,g_,b in vc] if vc is not None else None,
                          flatshading=True))
fig.update_layout(height=650, scene=dict(aspectmode="data", zaxis_title="height (m)"),
                  margin=dict(l=0, r=0, t=30, b=0), title="Collider mesh (for placing furniture), Y-up meters")
fig.show()
""", hidden=True))

cells.append(code("""
#@title 10) 📸 Reference images + flythrough video (look at the result before downloading) { display-mode: "form" }
from IPython.display import Image, Video, display, HTML
files = P.previews_render(video=True)
display(HTML("<h3>Dollhouse (ceiling removed, from 4 corners)</h3>")); display(Image(files["dollhouse"], width=1100))
display(HTML("<h3>Top view (plan)</h3>")); display(Image(files["top_view"], width=800))
display(HTML("<h3>From the middle of the room at eye height, 4 directions</h3>")); display(Image(files["inside"], width=1100))
display(HTML("<h3>Flythrough along the filming path</h3>")); display(Video(files["video"], embed=True, width=900))
""", hidden=True))

cells.append(code("""
#@title 11) 📦 Package and download { display-mode: "form" }
DOWNLOAD = True  #@param {type:"boolean"}
z = P.export()
import os
print(f"Package: {z} ({os.path.getsize(z)/1e6:.1f} MB)")
print("On your computer:  cd oda3d/web && npm run add-room -- ~/Downloads/" + os.path.basename(z) + "  &&  npm run dev")
print("Or drag the zip straight onto the web page.")
if DOWNLOAD:
    from google.colab import files
    files.download(str(z))
""", hidden=True))

cells.append(md("""
### Troubleshooting
| Problem | Fix |
|---|---|
| "Only XX% of the frames were placed" | Film again more slowly, with more overlap; or `cfg.sfm.mapper = "incremental"` and rerun cell 5 with `P.sfm(force=True)` |
| Blurry / smudgy result | Better light, slower filming; try the `en_iyi` preset |
| Wavy walls | Make sure `DEPTH_MODEL` is not off; `Large` usually gives flatter walls |
| Out of GPU memory | `hizli` preset or `cfg.train.cap_max = 600_000` |
| To rerun one stage | e.g. `P.train(force=True)` (all later stages must run again too) |
"""))

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": cells,
}
out = ROOT.parent / "notebooks" / "oda3d_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("written:", out, f"({len(cells)} cells)")
