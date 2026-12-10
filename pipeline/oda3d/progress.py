"""Build progress and remaining-time estimate for a photo-room job.

Each pipeline stage logs a known line when it ends; the stage times below were measured on a 4 GB
GTX 1650 (8-photo HD room: ~4.5 min) and scale with the photo count. While a job runs, the ratio of the
measured to the estimated time of the finished stages corrects the estimate of the rest (a slower or
faster machine); a stage that overruns its estimate extends it, so the bar never freezes.
"""

from __future__ import annotations

import time

import math

# (log line that ends the stage, seconds = a + b * photos) on a GPU; CPU multipliers below
_STAGES = [
    ("depth + cameras", 8.0, 2.0),     # DA3 (scaled by quality / device)
    ("depth alignment", 1.0, 0.9),
    ("multi-view check", 1.0, 0.4),
    ("room mesh", 1.0, 0.4),
    ("gaussian splats", 10.0, 1.0),    # only DA3-Giant on a GPU
    ("pose refinement", 1.0, 0.3),
    ("solid-space map", 2.0, 0.4),
    ("view surface", 30.0, 5.5),
    ("texture:", 80.0, 5.5),           # incl. the AI fill of unseen texels
    ("AI completion:", 10.0, 1.0),
    ("room ≈", 1.0, 0.0),
]
_DA3_QUALITY = {"fast": 0.6, "balanced": 1.0, "best": 1.4}
_3D_ONLY_STAGES = {"gaussian splats", "view surface", "texture:", "AI completion:"}


def plan(photos: int, quality: str, gpu: bool, splats: bool = False, difix: bool = False,
         small_gpu: bool = True, build_3d: bool = True) -> list[tuple[str, float]]:
    out = []
    for key, a, b in _STAGES:
        if not build_3d and key in _3D_ONLY_STAGES:
            continue
        if key == "gaussian splats" and not splats:
            continue
        s = a + b * photos
        if key == "depth + cameras":
            s *= _DA3_QUALITY.get(quality, 1.0) * (1.0 if gpu else 4.5)
        elif not gpu and key in ("texture:", "AI completion:"):
            s *= 3.0  # LaMa on the CPU
        if key == "texture:" and difix:  # model load + up to 48 views: ~8 s each on a 4 GB GPU, ~1.5 s on big ones
            s += 30 + 48 * (8.0 if small_gpu else 1.5 if gpu else 60.0)
        out.append((key, s))
    return out


class Tracker:
    def __init__(self, stages: list[tuple[str, float]]):
        self.stages = stages
        self.t0 = time.time()
        self.done: list[tuple[int, float]] = []  # (stage index, time it ended)

    def log(self, line: str) -> None:
        start = self.done[-1][0] + 1 if self.done else 0
        for i in range(start, len(self.stages)):
            if self.stages[i][0] in line:
                self.done.append((i, time.time()))
                return

    def status(self) -> dict:
        total = sum(s for _, s in self.stages)
        now = time.time()
        if self.done:
            i, t = self.done[-1]
            est_done = sum(s for _, s in self.stages[: i + 1])
            ratio = min(3.0, max(0.4, (t - self.t0) / max(est_done, 1.0)))
        else:
            i, t, est_done, ratio = -1, self.t0, 0.0, 1.0
        if i + 1 >= len(self.stages):
            return {"progress": 1.0, "eta_s": 0, "total_s": round(now - self.t0)}
        # the running stage; past its estimate the bar keeps creeping towards 99% (never freezes) and the
        # remaining time says "a bit more" instead of a number that has run out
        part = now - t
        est = self.stages[i + 1][1] * ratio
        rest = sum(s for _, s in self.stages[i + 2:]) * ratio
        done_w = est_done * ratio
        if part <= est:
            prog = (done_w + part) / (done_w + est + rest)
            remaining = est - part + rest
        else:
            p_est = (done_w + est) / (done_w + est + rest)
            prog = p_est + (0.99 - p_est) * (1 - math.exp(-(part - est) / max(est, 30.0))) * (0.5 if rest else 1.0)
            remaining = rest + max(15.0, 0.25 * (part - est))
        return {"progress": round(min(0.99, prog), 3), "eta_s": round(max(remaining, 5.0)),
                "total_s": round(now - self.t0 + remaining), "stage": self.stages[i + 1][0].rstrip(":")}
