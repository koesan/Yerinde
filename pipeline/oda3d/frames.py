"""Select sharp, evenly spaced frames from a video."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import FrameConfig


def probe_video(video: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(video),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)
    stream = info["streams"][0]
    num, den = (int(x) for x in stream["avg_frame_rate"].split("/"))
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": num / den if den else 30.0,
        "duration": float(info["format"]["duration"]),
    }


def sharpness(path: Path) -> float:
    """Variance of the Laplacian: higher means sharper."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    scale = 640 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def select_indices(scores: list[float], target: int, min_ratio: float) -> list[int]:
    """Split the candidates into `target` time windows and take the sharpest in each.

    Windows whose best frame is still very blurry are skipped: a blurry frame
    hurts SfM and training more than a missing one.
    """
    n = len(scores)
    if n == 0:
        return []
    target = min(target, n)
    edges = np.linspace(0, n, target + 1).astype(int)
    picks = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            picks.append(a + int(np.argmax(scores[a:b])))
    median = float(np.median([scores[i] for i in picks]))
    return [i for i in picks if scores[i] >= min_ratio * median]


def extract_frames(video: Path, out_dir: Path, cfg: FrameConfig) -> dict:
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    cand_dir = out_dir / "_candidates"
    for d in (images_dir, cand_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    info = probe_video(video)
    want = cfg.target_frames * cfg.candidates_per_frame
    rate = min(info["fps"], want / max(info["duration"], 1e-3))
    L = cfg.long_side
    # ffmpeg applies the phone's rotation metadata automatically; long edge -> L px (no upscaling)
    scale = (
        f"scale='if(gt(iw,ih),min({L},iw),-2)':'if(gt(iw,ih),-2,min({L},ih))':flags=lanczos"
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
            "-vf", f"fps={rate:.4f},{scale}", "-q:v", "2", str(cand_dir / "c_%05d.jpg"),
        ],
        check=True,
    )
    cands = sorted(cand_dir.glob("c_*.jpg"))
    scores = [sharpness(p) for p in cands]
    picks = select_indices(scores, cfg.target_frames, cfg.min_sharpness_ratio)
    for k, i in enumerate(picks):
        shutil.move(str(cands[i]), images_dir / f"frame_{k:05d}.jpg")
    shutil.rmtree(cand_dir)

    stats = {
        "video": info,
        "candidates": len(cands),
        "selected": len(picks),
        "sharpness_median": float(np.median(scores)) if scores else 0.0,
        "dropped_blurry": min(cfg.target_frames, len(cands)) - len(picks),
    }
    (out_dir / "frames.json").write_text(json.dumps(stats, indent=2))
    return stats


def contact_sheet(images_dir: Path, out_path: Path, cols: int = 8, max_images: int = 48) -> Path:
    paths = sorted(Path(images_dir).glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No frames in {images_dir}")
    step = max(1, len(paths) // max_images)
    paths = paths[::step][:max_images]
    thumbs = []
    for p in paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        s = 240 / max(h, w)
        thumbs.append(cv2.resize(img, (int(w * s), int(h * s))))
    th = max(t.shape[0] for t in thumbs)
    tw = max(t.shape[1] for t in thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * th, cols * tw, 3), 24, np.uint8)
    for k, t in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * th: r * th + t.shape[0], c * tw: c * tw + t.shape[1]] = t
    cv2.imwrite(str(out_path), sheet)
    return out_path
