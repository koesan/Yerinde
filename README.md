# Oda3D: try products in your own room

Customers upload **15–30 photos (or a short video)** of their room. Seconds later they place
true-to-scale 3D products **into their real photos**, with correct perspective, occlusion and shadows.
There is also a 3D "dollhouse" overview and live AR on phones.

```
oda3d/
├── pipeline/                         Python (FastAPI server + processing)
│   ├── oda3d/photoroom.py            photos/video → room package (DA3 depth + cameras, metric scale, mesh)
│   ├── oda3d/da3.py                  Depth Anything 3 wrapper (any-view model + DA3METRIC-LARGE, GS head)
│   ├── oda3d/texture.py              photo-quality texture for the 3D view (view selection, seam leveling)
│   ├── oda3d/occupancy.py            solid-space map (realistic placement) + floor coverage (blind spots)
│   ├── oda3d/server.py               web app + upload API + job queue
│   ├── tools/make_products.py        demo product catalog (GLB)
│   ├── build_photo_notebook.py       → notebooks/oda3d_photo_colab.ipynb
│   └── tests/                        pytest (synthetic room, no network needed)
├── web/                              Vite + three.js app (index = app, ar.html = live AR, splat.html = old viewer)
├── notebooks/oda3d_photo_colab.ipynb photo pipeline on a Colab GPU (download zip → "Zip aç")
└── data/photorooms/<slug>/           processed rooms (room.json, photos/, photos_hd/, depth/*.u16, room.glb,
                                      room_tex.glb, room_fill.glb, occupancy.u8, floor_seen.u8, [room.splat], preview.jpg)
```

## Setup & Run (local)
```bash
git clone <repo-url> oda3d && cd oda3d

# 1. Python pipeline environment (Python 3.10+)
cd pipeline
python3 -m venv .venv
# Install PyTorch (CUDA wheel if using an NVIDIA GPU), Depth Anything 3, and pipeline deps:
.venv/bin/pip install torch torchvision fastapi uvicorn python-multipart opencv-python pillow scipy trimesh open3d xatlas huggingface_hub
.venv/bin/pip install "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
# Products from shop links (reading pages, cut-outs, free 3D services, shop GLBs):
.venv/bin/pip install curl_cffi patchright beautifulsoup4 lxml "rembg[cpu]" transformers timm kornia shapely mapbox-earcut gradio_client DracoPy
.venv/bin/patchright install chromium   # only used when a shop insists on a real browser

# 2. Frontend build (Node.js 18+; once, and after web changes)
cd ../web && npm install && npm run build

# 3. Start the server (serves the built web app + upload/processing API)
cd ../pipeline && .venv/bin/python -m oda3d.server  # → http://localhost:8000
```
- First run downloads the models (~2 GB, cached in `~/.cache/huggingface`).
- **Photo-Only fast mode (`3D oda oluştur` toggle / `build_3d=false`):** In the **Yeni oda** upload dialog,
  **3D oda oluştur** is checked by default. Unchecking it skips all 3D-room-only stages (`surface`, `texture`,
  `completion`, `splat`) and builds only what Photo Mode needs (DA3 poses + depth, `room.glb`, `occupancy.u8`,
  `photos/`, `depth/*.u16`), cutting processing time drastically while keeping full Photo Mode product placement,
  bilateral occlusion, shadows, pseudo-HDR IBL, and obstacle collisions. Photo-only rooms stay in Photo Mode in the
  viewer (the **3D** button is disabled with a tooltip).
- Quality (upload dialog / `--quality`): `fast` = DA3-BASE, `balanced` = DA3-LARGE-1.1 (default on CPU),
  `best` = DA3-GIANT-1.1 (CC BY-NC: fine for this non-commercial competition project; auto-selected on GPUs ≥ 12 GB).
- CPU: ~60–70 s for DA3 with `balanced`. NVIDIA GPU with CUDA torch: ~10–30 s (756 px depth on ≥ 8 GB GPUs;
  504 px on < 8 GB GPUs such as GTX 1650, with automatic fp32 → fp16 → 392 px OOM backoff before CPU fallback).
- Depth maps are masked (dropping low-confidence, flying-edge, and multi-view-contradicted pixels) and upsampled
  to 1008 px with nearest-neighbor hole fill + photo-guided filtering, then re-zeroed on invalid pixels so occlusion
  edges and occupancy stay crisp.
- **Phone on the same Wi-Fi:** `.venv/bin/python -m oda3d.server --https` → open `https://<laptop-ip>:8000`
  (accept the self-signed certificate warning). HTTPS is needed for the camera/AR on phones.
- Web development with hot reload: keep the server running, then `cd web && npm run dev` (proxies `/api`).

## Without a GPU server: Colab
Upload `notebooks/oda3d_photo_colab.ipynb` to Colab (T4 GPU) → run the cells → a zip is downloaded →
in the web app press **Zip aç** (or drag the zip onto the page). Regenerate after code changes:
`cd pipeline && .venv/bin/python build_photo_notebook.py`.

Command line: `.venv/bin/python -m oda3d.photoroom photos/*.jpg -o out/salon --name Salon --zip`

**Difix3D+ (optional, experimental):** `--difix` (or the checkbox in the upload dialog, or `DIFIX = True`
after cell 1b in Colab) refines each AI-fill view with NVIDIA's Difix3D+ (`nvidia/difix_ref`), guided by the
nearest photo, before it is written into the texture; seen texels are never changed. Difix pins old
diffusers/transformers versions, so it runs in its own environment as a worker process
(`DIFIX_PYTHON`, `DIFIX_SRC`; default `~/difix/.venv`, `~/difix/repo/src`). GTX 16xx cards give NaN in fp16
(black images): there it runs in fp32 streamed through the 4 GB GPU (~5-10 s per view).

**Build time:** the upload dialog shows an estimate as soon as photos are chosen (photo count, quality,
GPU); while building, the bar follows the pipeline stages and the remaining time is corrected by the
stages already measured.

## Taking the photos (affects quality the most)
- **15–30 photos**, each overlapping the previous one by **60–70 %** (turn slowly); from **every corner**,
  corners straight on and at 45°.
- **Two heights:** chest and knee height (under tables, cabinet fronts). Tilt up/down for a few shots so the
  ceiling and floor edges are in. Landscape, 0.5× wide angle if available, no zoom.
- Lights on, **lock the exposure**, no blur, nobody moving in the room; watch out for mirrors and glass.
- Video works too: walk slowly along the walls at two heights; the sharpest frames are used.
- Then check **3D → Kör noktalar** and add photos of the orange spots with **📷 Bu odaya fotoğraf ekle**.

## The 3D view: how the room gets its look
| Look | What it is | Made by |
|---|---|---|
| **Doku** (default) | the best 6 photos for the view, each drawn on **its own depth surface** and blended per pixel (photo layers, `photolayers.ts`); the baked texture atlas where no photo layer applies | `web/src/app/photolayers.ts` + `roomlook.ts` (live), `texture.py` (~2–3 min on a CPU) |
| **Kör noktalar** | orange: floor no photo saw and holes in the reconstruction; yellowish: seen by only one photo | `occupancy.py` + texture coverage |
| + **🪄 AI tamamla** | floor, ceiling and all 4 Manhattan walls completed by **LaMa** (native res on GPU/CPU; even < 2 % seen walls are closed cleanly); object gaps are closed by `room_surface.glb` (`objects.py` space carving is fallback only); violet in *Kör noktalar*; view only | `completion.py` (+ `objects.py` fallback), ~15–60 s |
| **Splat** (GPU) | feed-forward 3D Gaussians from the **DA3-Giant GS head** (one pass, no training), rendered with Spark | `photoroom.py --splat on`, `--quality best` |

Texture baking (after "Let There Be Color!", Waechter et al. ECCV 2014): the TSDF mesh is hole-filled, simplified
and UV-unwrapped (xatlas). Every face gets **one** photo (no blending → no ghosting), chosen by projected size in
full-res pixels × viewing angle, with exact visibility by ray casting, photo-consistency outlier rejection (people or
objects missing from the mesh) and a Potts smoothness term (ICM). Then one color gain per photo (exposure/white
balance) and local seam leveling (offsets at seam vertices, interpolated harmonically per patch). Texels a photo
can't see fall back to the next best photo, unseen ones to the fused vertex colors (marked as guessed).
Splats need a GPU (Giant ≈ 1.1 B parameters; ≥ 12 GB VRAM recommended; works on CPU but takes minutes);
on a GPU server/Colab `quality=auto` + `splat=auto` turns it on by itself.

### Consistent from every viewpoint, like the photos
Why it looked broken: (1) the old photo projection only worked within ~0.5 m of a photo's camera and then
switched to the baked texture → "good from one spot, distorted from another"; (2) the baked texture gives every
triangle **one** photo — where the geometry is a few cm off, neighbouring triangles show misaligned pieces of
different photos → fragmented, shard-like surfaces; (3) single-image depth bends each photo a little differently
(2–10 cm on the same counter), so fusion produced two interleaved layers of one surface.

Fixes:
- **Unstructured lumigraph rendering** in the viewer (`roomlook.ts`): the 6 photos best matching the current view
  (angle at the looked-at point + resolution penalty) are blended **per pixel** with weights 1/angle between the
  photo's ray and ours, × the surface's facing, × the photo's own depth test. Weights are continuous in the camera
  pose (a photo enters/leaves the set at weight 0, freshly loaded photos fade in), so nothing jumps while moving;
  at a photo's spot the room is that photo. No per-triangle pieces. Photos get mipmaps (no shimmer from afar).
  `?projection=0` = baked texture only.
- **Photo layers** (`photolayers.ts`, "inside-out" image-based rendering, Hedman et al. 2016/2018): projecting
  photos onto the fused mesh still ghosts wherever that mesh is a few cm off (thin things, clutter, objects missing
  from it). Each chosen photo is now rendered on its own depth surface (texture and geometry from the same photo,
  so they match exactly) into an off-screen layer (color, lumigraph weight, depth). The room material blends the
  layers per pixel with a soft depth test — layers behind the fused surface are hidden (the fused mesh is the
  consensus occluder), the front-most surface wins, layers within a few cm are averaged — and a backdrop pass shows
  them where the fused mesh has holes (chairs, table legs, floor under furniture come back from the photos).
- **Potts MRF + seam-leveling bake** (`texture.py`, `BLEND_K = 0`): the atlas assigns each face a single dominant
  photo via Potts ICM smoothness + photo-consistency outlier rejection, followed by per-photo exposure gains,
  harmonic seam leveling, and 6 px UV gutter dilation — crisp and ghost-free (while live photo layers handle
  per-pixel view-dependent blending in the viewer).
- **TSDF-trimmed closed view surface** (`surface.py`, screened Poisson, Kazhdan & Hoppe 2013): the TSDF mesh has holes wherever
  photos only grazed a surface (sofa sides, cabinet edges, under tables) and double layers where two photos put a
  surface a few cm apart. Every photo's cleaned depth becomes an oriented point cloud (normals towards the camera
  that saw the point) and one smooth surface is fitted through all of it — holes close the way the surface around
  them continues, double layers become one. Invented surface is cut where the Poisson density is low, where vertices
  drift > 9 cm from observed points or > 12 cm from the clean TSDF mesh (`room.glb`), outside the room envelope, and
  where photos looked *through* it (free space). The texture is baked on it (`room_surface.glb`); `room.glb` (TSDF)
  stays for measuring, collisions and the solid-space map. Held-out, whole image incl. holes: coverage 0.908 → 0.988,
  baked texture 18.41 → 20.63 dB, photo layers 21.51 → 21.77 dB; kitchen coverage 0.74 → 0.93, layers 16.95 →
  17.29 dB. (TSDF + Poisson only in its holes: 21.70 dB — the single surface wins.)
- **AI completion of every unseen surface** (`texture._inpaint_unseen`), not only floor/walls/ceiling: true unseen
  texels (the back of a cabinet side, a sofa corner, a gap under a shelf) are completed in *view space*. The
  unknown surface is grouped per 0.6 m cell **and facing direction** (clutter faces every way — one mean normal
  per cell is ~0 and no camera can face it); candidate cameras = the photo viewpoints + per group 1–1.6 m in front
  of it + the interior grid points that see it most frontally with a free line of sight. Greedily the camera showing
  the most unknown texels *not hidden behind other surfaces* (low-res depth test) renders the textured surface
  (upright, 640 px, wide context), LaMa fills the unknown pixels, and
  the result is written back into the texels it sees. Filled texels count as known for the next views, so views
  continue each other instead of inventing different things (the progressive scheme of Text2Room / NeRFiller). Any
  remaining grazing/occluded texels are closed by a UV-space push-pull fallback, giving **100 % blind-spot fill**
  (violet in *Kör noktalar*).
- **Camera pose refinement** (`colormap.py`, color map optimization after Zhou & Koltun, SIGGRAPH 2014, via
  Open3D `pipelines.color_map.run_rigid_optimizer`): the network's cameras are 1–5 cm / up to ~1° off, so each
  photo lands a little beside where the others put the same surface. Pose refinement runs **before** alignment,
  final TSDF meshing (`room.glb`), splat export, occupancy, surface, texture, and completion so every exported
  artifact shares the exact same refined 6-DoF camera poses (~3–6 s). Refinements that move a camera > 15 cm or
  turn it > 5° are rejected. Existing rooms are upgraded on server start (refine → re-bake → re-complete).
- **Depth alignment across photos** (`photoroom.align_depths`): before fusing, every depth map is bent towards
  what the other photos say (coarse 12×9 grid of depth factors, robust median of reprojected depths, 3 rounds
  half-way). Kitchen: median disagreement 1.4 % → 0.8 %.
- Object closing (`objects.py`): hull faces < 8 cm from a real surface only duplicated it a few cm in front
  (depth noise) and covered the photo-textured surface; > 30 cm from any real surface they were floating sheets
  at the edge of space no photo looked into. Both are dropped.

Diffusion-generated novel views (ViewCrafter, Stable Virtual Camera, 3DGS-Enhancer …) were considered: they need
14–24 GB of GPU memory and would *invent* pixels; on this hardware (4 GB) not possible, and ULR uses the real
photos instead.

All photos are judged **together**, not one by one:
- **Multi-view depth check** (`photoroom.consistent_masks`): every depth pixel of every photo is reprojected into all
  other photos. If other photos looked *through* that point more often than they confirmed it, it is a floating
  artifact (sky/glare/edge bleeding) and is not fused. Typical: ~3 % dropped, ~90 % confirmed by another photo.
- **Depth-agreeing texture** (`texture._depth_ok`): a photo may only paint a surface where its own depth map says it
  saw that surface. Otherwise an object missing from the mesh (towel, chair leg) was painted onto the wall behind it.
- **Texture atlas fix**: xatlas silently dropped charts wider than a 4096² page (an 8 m floor at 800 texels/m):
  whole floor/rug areas vanished in big rooms. Charts are now limited in size and a lost face is an error.
- **Ceiling**: the completion also adds a ceiling plane (shown from inside, cut away in the dollhouse view); never
  photographed → plain, in the color of the walls' top band, marked guessed. No more black sky above the walls.

Measured on held-out photos (4 of 24 photos of a Mip-NeRF 360 living room left out of the reconstruction, the 3D room
rendered from their exact cameras and compared; `scratchpad bench`):

| Change | Coverage | PSNR | SSIM |
|---|---|---|---|
| before (atlas bug) | 0.571 | — | — |
| atlas fix + multi-view check | 0.907 | 20.46 | 0.515 |
| + TSDF voxel 1.5 cm, 200k texture triangles, depth-agreeing texture | 0.908 | 20.67 | 0.531 |
| + AI completion | 1.000 | — | higher |
| depth alignment, baked texture | 0.908 | 20.67 | 0.527 |
| + lumigraph rendering (viewer, 6 photos) | 0.908 | 21.83 | 0.602 |
| blended bake, baked texture alone | 0.908 | 20.76 | 0.572 |
| + photo layers (viewer) | 0.987 | 22.08 | 0.618 |
| pose refinement, baked texture alone | 0.908 | 21.19 | 0.599 |
| **+ pose refinement, photo layers (viewer)** | **0.987** | **22.38** | **0.640** |

Kitchen (8 photos, 1 held out): SSIM baked .430 → lumigraph .459 → photo layers .495 (→ .497 with pose
refinement); coverage 74 % → 98 %.
**GPU (tested on a 4 GB GTX 1650, CUDA torch 2.15 cu134):** DA3 and LaMa run on the GPU when there is one.
GTX 16xx cards have no tensor cores — fp16 matrix math is slower than fp32 there, so DA3 tries fp32 first at
504 px on < 8 GB GPUs (bf16 on sm_80+, 756 px on ≥ 8 GB GPUs) and automatically backs off to fp16 weights/autocast
and then 392 px fp16 on OOM before falling back to CPU. The DA3 depth head decodes 2 views at a time and only one
model sits on a < 8 GB GPU at a time. Typical GTX 1650 timings: DA3 13 HD photos ~30 s (8 photos ~11 s, 24 photos
~45 s); LaMa plane fills ~8–13 s; full 8–13 photo HD room ~5–7 min (`mutfak-hd`, 13 HD photos: ~6.7 min; DA3-Giant
`mutfak3`: ~12.5 min).

Rejected after measuring: Prompt Depth Anything (CVPR 2025; photo + our depth as the metric prompt) — small model
21.68 dB, large model 21.88 dB but SSIM .642 → .635 and +7 min per room.
Difix3D+ (CVPR 2025, single-step diffusion that removes render artifacts, nearest photo as reference; fp16 UNet +
fp32 VAE fits the 4 GB card, 8 s per 576 px view): 21.75 → 21.80 dB, SSIM .638 → .649 — it smooths jagged edges
but cannot move misplaced geometry, and the viewer draws photo layers live in the browser where a diffusion pass
cannot run; for +0.05 dB it is not worth ~9 GB of models/CUDA libraries and the 4 GB card at its limit.
Copying real high-frequency detail from seen parts of the same plane into LaMa fills (reference-based detail
instead of a hallucinating upscaler): 21.80 → 21.50 dB with visible repeated patches — rejected.
Pose refinement variants: 30, 100 and 300 iterations and the non-rigid optimizer give the same numbers; refining at
the network's 504 px before fusing is worse (21.68 dB) — the full-resolution photos after meshing are what helps.
Tried, no gain: finer depth-alignment grid, 512-grid photo surfaces, wider/narrower soft depth test, sharper
weights (the best photo dominating: −0.4 dB room, −0.2 dB kitchen).

Tried and rejected (worse on the same measurement): fusing the refined/upsampled depth (19.86 dB), dropping soft
depth ramps at object borders (less coverage), DA3 at 756 px instead of 504 on CPU (18.65 dB, 4× slower), snapping
near-planar parts onto RANSAC planes (folds at plane borders, 20.45 dB / coverage 0.85).

AI completion (`completion.py`): rooms are mostly planes, and most blind spots are floor/wall behind furniture.
The floor (y = 0) and each wall (outermost dense band of inward-facing mesh points near the room bound) get a
rectified 5 mm/texel image from the full-res photos: a texel is *seen* where a photo's depth map agrees with the
plane (frontal, close views weighted most; where photos look *through* the plane — doorway, window — it is cut
open). Unseen texels are filled by [LaMa](https://github.com/advimman/lama) (big-lama, Apache-2.0,
[TorchScript](https://huggingface.co/JosephCatrambone/big-lama-torchscript), 200 MB; the 512 × 512
[ONNX](https://huggingface.co/Carve/LaMa-ONNX) export is the fallback). LaMa's Fourier convolutions are
resolution-robust, so it runs at the plane's own resolution (long side ≤ 1024, aspect kept) instead of squeezed
to 512 + tiles. Measured on hidden real wall/floor patches (PSNR / share of the real detail / time):

| fill | PSNR | detail | time |
|---|---|---|---|
| LaMa 512 + overlapping tiles (before) | 21.80 | 0.20 | 115 s |
| [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) (ICCV 2023, beats LaMa on Places2 FID) | 21.13 | 0.20 | 32 s |
| **LaMa at native resolution** | **21.81** | **0.24** | **73 s** |
| LaMa native + tiles | 21.74 | 0.29 | 142 s |

Then the fill is harmonized: LaMa's detail is kept but
the low frequencies (shading, tint) come from a push-pull interpolation of the surrounding real pixels — large holes
no longer turn flat grey. The planes are written as a 5 cm grid **1.5 cm behind** the real surfaces, so they only
show through holes. Everything guessed has `_COVERAGE = 0`; nothing of it goes into measuring or collisions
(`room.glb` and `occupancy.u8` are untouched). Walls with < 2 % seen area are closed cleanly with the median
observed wall color so the Manhattan shell has no open black holes. Off: `--no-complete`.

Closing the furniture (`objects.py`, fallback only): when `room_surface.glb` (TSDF-trimmed screened Poisson) is
built (the default), furniture and object shells are already closed and `completion.py` skips `objects.py` so no
translucent space-carving sheets are added in front of walls/cabinets. If `room_surface.glb` is absent, `objects.py`
falls back to 2.5 cm space carving / visual hull (`solid = (surface or behind) and never seen through`), keeping
faces 8–30 cm from real surfaces and texturing them 1 cm inside so real surfaces always win.

## Using the app
- **Odaya ekle:** the product is placed on a free spot of the floor in front of the camera (small items such as
  lamps/plants onto a table or counter); drag to move, Q/E, Shift+wheel or the slider to rotate, Delete to remove.
  The layout is saved per room (browser storage). **Ctrl+Z / Ctrl+Y** undo/redo.
- **🧱 Gerçekçi yerleşim** (on by default; button under the selected product and in Tools): no part of a product's
  bounding box may enter a wall, a cabinet, real furniture or another product. It uses a solid-space map
  (`occupancy.u8`, 5 cm voxels, deduplicated per-photo voting, 25 cm behind-surface wall/cabinet thickness): space
  a camera saw through is free, space behind a seen surface (inside a cabinet/wall) is solid. Products that cut into
  something turn into a red silhouette (visible even behind walls)
  and a banner says which; a product that fits nowhere in the room is reported as such. Older rooms get the map
  automatically when the server starts. New products follow the mouse until you click (Esc cancels) and are not
  selected until you click them. Green dashed lines show the free space
  around the selected product (cm).
- **⤓ Yüzeye oturt (G):** drops the product onto the nearest surface below it (floor, real table/counter top,
  another product). ▲/▼ (PgUp/PgDn) raise/lower it. **⇥ Duvara yasla (B):** pushes it back until it touches the wall.
- **Görünüm:** Fotoğraf / **Derinlik** (colored depth map; the pointer shows distance and height above the floor) /
  Karışık. **Önce / Sonra (H)** hides the products. **Işık ve gölge:** product brightness, shadow strength and direction.
- Occlusion uses `NearestFilter` depth sampling with a 5-tap RGB-guided bilateral soft edge (`stage.ts`), eliminating
  jagged/bleeding depth borders; product shadows and baked contact shadows fall on the real floor/table/counter surfaces.
- Products are lit by the room itself: a Pseudo-HDR cube map (inverse-sRGB + highlight lift + PMREM) rendered from
  the middle of the reconstructed room provides environment reflections and ambient light, with the dominant shadow
  light automatically oriented toward the room's brightest regions.
- Photo strip: switch between photos (the products stay at the same place in the room); **3D**: dollhouse view, **Plan**: top view,
  **Doku / Kör noktalar / Splat** (see above). **📷 Bu odaya fotoğraf ekle** (Oda bilgisi): the room is rebuilt with its
  photos + the new ones; the previous version goes to `data/trash/`.
- **Ölç:** click two points. If a known length (door ≈ 80–90 cm) is off, enter the real value → **Ölçeği düzelt**.
- **AR** next to a product: live AR on the phone (Android Scene Viewer / iOS Quick Look, true scale).
- **Kendi 3D modelini ekle:** any GLB in meters, +Y up, front facing +Z, origin on the floor at the center.
- **Eşyayı odadan kaldır** (`pipeline/oda3d/edit.py`): **draw around** the item with the mouse or a finger, as
  when cutting out an object in a phone photo app (a click still works; the **Çıkar** button or Alt-click excludes a part). A closed line
  is a lasso: [SAM 2.1](https://github.com/facebookresearch/sam2) (Apache-2.0, `hiera-large` on the GPU, ~1.4 GB,
  `hiera-small` on the CPU; `ODA3D_SAM=small` forces the small one) gets the box around the line plus depth cues
  (points close to the surface under the line are the object, farther wall/floor points are not) and the result is
  clipped to the drawn area; an open stroke is a scribble along the object. Candidates are ranked by how well they
  fill the line without running along it. SAM is released after 60 s idle and before room/3D jobs (4 GB GPUs).
  **Kaldır** cuts the item out of the 3D room, frees its voxels and fills what was behind it; undo is
  newest-first. Floor and walls come from a plane mosaic shared by all photos (real pixels from every photo that saw
  the spot, LaMa where none did); the rest is filled per photo by
  [Moebius](https://github.com/hustvl/Moebius) (hustvl, ECCV 2026, HUSTVL License 1.0, 0.22B removal diffusion;
  `oda3d/moebius.py`, code from a pinned commit + weights ~1.2 GB fetched on first use; LaMa when it cannot run,
  `ODA3D_FILL=lama` for LaMa only). Measured on hidden real door/floor patches of a test room (PSNR in the hole,
  GTX 1650 4 GB):

  | fill | door | floor | floor 2 | time / fill |
  |---|---|---|---|---|
  | LaMa (big-lama) | 25.7 | 22.6 | 23.6 | ~2 s GPU |
  | **Moebius** (`pretrained`, strength 1.0, 10 DDIM steps) | **33.2** | **28.7** | **30.0** | ~7 s GPU |
  | PowerPaint v2-1 (removal task prompt, 25 UniPC steps) | 31.2 | 27.1 | 28.1 | ~6.5 min CPU* |
  | BrushNetX (BrushEdit, "empty room" prompt, 25 steps) | 32.1 | 25.4 | 29.0 | ~4.5 min CPU* |

  \* SD1.5 models give NaN in fp16 on GTX 16xx and do not fit in 4 GB in fp32. On real removals PowerPaint
  sometimes picks the most sensible content (a radiator under the window) but BrushNetX often paints new objects;
  Moebius' official strength 0.99 lets the removed object leak back as a ghost; strength 1.0 fixes that.

  Big holes (> 1.5 % of the photo, e.g. an armchair) and never-seen plane cells: pure Moebius invents things there
  (clothes, a cabinet, debris), and on the rectified plane images it paints whole scenes. So LaMa lays down the
  layout first and Moebius re-draws it at strength 0.65 (SDEdit): 31.9 / 27.8 / 29.7 dB on the patches above, no
  invented objects. Never-seen plane cells are painted that way in the photo that sees them best (real
  perspective, which the models were trained on), written back into the mosaic so every photo shows the same
  fill, then colour-matched to the real plane around them. Tried and dropped: copying the real surface
  (shift-map exemplar fill: copies whole objects in perspective photos), and Moebius over the 3D room's unseen
  texture views (no visible gain, 4x the time); the 3D room's biggest flaws are geometry holes on glossy black
  surfaces (TV, speakers, piano), not the texture fill.

## Products
`web/public/products/products.json` + GLB files. The demo PBR catalog (with procedural wood, fabric, marble, and
brushed-metal diffuse/roughness/normal maps) is generated with
`cd pipeline && .venv/bin/python tools/make_products.py`. For real products use the retailer's
GLB/USDZ (most large retailers have them) or a scan/image-to-3D service; keep real dimensions.

### Products from a shop link (`pipeline/oda3d/product/`)
Paste a product link into **Linkten ürün ekle** (Trendyol, Hepsiburada, Amazon, IKEA tested; other shops through
schema.org/OpenGraph). Product links are normalized before fetching. IKEA's locale-specific Rotera lookup
checks the exact item number; variants may have different model availability. Product and job responses
include a `variants` array when a page exposes finish options. Each entry has a `name`, `group`, and
`selected` flag, plus the retailer `url`, `sku`, `swatch_url`, and `color_hex` when available. The PICO
app imports the selected option's exact SKU and swaps it at the existing pose after loading succeeds.

1. **Fast (~3–20 s): usable right away.** The page is read like a browser would (`fetch.py`: Chrome TLS fingerprint
   over HTTP; a real headless Chromium with human pacing only when a site shows a JavaScript check; one page per
   request, per-site pauses, cache). `extract.py` reads JSON-LD / embedded state / spec tables; `dims.py` finds the
   **outer** size (TR/EN, mm/cm/m/inch fractions, `55D x 60G x 84Y`, skips seat/package/opened-bed blocks).
   `images.py` picks the best product shot (plain background, not cropped, no size drawing; pasted-on-white room
   photos are un-framed first), cuts it out with BiRefNet (GPU ~0.6 s when free, CPU ~12 s) and keeps the main
   object. `proxy.py` extrudes the silhouette to the real W×H×D. With the default provider order, a retailer GLB
   is downloaded and sized here directly, without photo segmentation or the generation queue.
2. **3D model (background).** If needed, `generators.py` tries paid APIs when configured (Tripo, Meshy, fal.ai),
   then our Colab worker, free Hugging Face Spaces
   ([TRELLIS.2](https://github.com/microsoft/TRELLIS.2), MIT: shape **and** PBR texture; then Hunyuan3D-2.1, 2mv)
   → this computer's GPU (Hunyuan3D-2mini turbo, child process under the GPU lock). Gradio calls have per-attempt
   deadlines (Colab 45 s, TRELLIS.2 40 s, Hunyuan3D-2.1 40 s, Hunyuan3D-2mv 18 s), including the remote queue
   and download. A timeout or quota error advances to the next provider. A separate CPU worker textures
   shape-only results in `bake.py`: sRGB studio photos supply the base color. The primary photo takes
   precedence; other views must match both its lightness and chroma before filling gaps. Unseen
   surfaces are filled along the mesh, with the primary photo's median as a fallback for entirely
   unseen pieces. `normalize.py` turns the model upright, faces it +Z (footprint
   rectangle + the shop's width/depth ratio), stands it on y = 0 and scales it to the exact size. The web app swaps
   in the final model in place. The PICO app places the preview if full 3D is still pending after a short grace
   period; importing the same link later uses the completed model if available. Regenerate previously
   cached photo-baked models to apply the updated texture recipe.

Missing sizes are completed from the model's proportions, or typical sizes of the category when that gives
nonsense (marked in the card, editable: **G / D / Y** → *Uygula* rescales both models in < 1 s).
Files: `data/products/<id>/` (product.json, proxy.glb, base.glb, model.glb, images/).

**Free 3D, quota:** anonymous Hugging Face ZeroGPU calls are limited to a few per day per IP. Add a free HF token
(⚙ *3D servisleri* in the app, or `HF_TOKEN`), run `notebooks/oda3d_product_colab.ipynb` on a free T4 and paste its
`gradio.live` link, or use local generation (`pip install --no-deps git+https://github.com/Tencent/Hunyuan3D-2.git`
+ `diffusers einops omegaconf accelerate pymeshlab`; the 2mini-turbo weights, ~2.9 GB, download on first use).
API keys typed in the app are stored in `data/keys.json` (owner-only) and override nothing set in the environment.
When a shop refuses automated visits, drag the **«Oda3D'ye ekle»** bookmark (same dialog) to the bookmarks bar
and click it on the product page: the page is sent from your own browser.

## Tests
`cd pipeline && .venv/bin/python -m pytest -q tests/`

## Old video → Gaussian splat pipeline
Still available (`notebooks/oda3d_colab.ipynb`, `web/splat.html`), but slow (> 1 h) and not used by the app.
