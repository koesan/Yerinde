"""Pipeline settings and quality presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class FrameConfig:
    target_frames: int = 250          # how many frames go into SfM and training
    long_side: int = 1600             # long-edge pixel size of the extracted frames
    candidates_per_frame: int = 3     # for each chosen frame, compare this many candidates and keep the sharpest
    min_sharpness_ratio: float = 0.35  # drop frames sharper than only this fraction of the median


@dataclass
class SfmConfig:
    camera_model: str = "OPENCV"      # phone lenses have mild distortion; COLMAP estimates it
    max_num_features: int = 8192
    seq_overlap: int = 20             # each frame is matched with the next N frames
    quadratic_overlap: bool = True    # also pairs at distances 2, 4, 8 … (helps close loops)
    mapper: str = "global"            # "global" (GLOMAP, fast) or "incremental" (slow, very stable)
    min_registered_ratio: float = 0.6  # below this, retry with the other mapper


@dataclass
class DepthConfig:
    enabled: bool = True
    # Small: Apache-2.0 (commercial use OK). Large: CC-BY-NC (higher quality, non-commercial).
    model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    resolution_div: int = 2           # prior is computed and stored at 1/2 resolution
    min_corr: float = 0.6             # ignore a frame's prior when it agrees poorly with the sparse points


@dataclass
class TrainConfig:
    max_steps: int = 30_000
    cap_max: int = 1_000_000          # max number of Gaussians (MCMC)
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    ssim_lambda: float = 0.2
    depth_lambda_start: float = 0.05
    depth_lambda_end: float = 0.005
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    init_opacity: float = 0.5
    init_scale: float = 0.1
    color_correction: bool = True     # per-frame exposure/white-balance compensation
    holdout_every: int = 12           # every Nth frame is used only for measurement (0 = off)
    checkpoint_every: int = 5000
    seed: int = 42


@dataclass
class GeometryConfig:
    tsdf_resolution: int = 512        # voxel count along the long side of the scene
    depth_alpha_min: float = 0.7      # depth pixels below this opacity are ignored
    mesh_target_triangles: int = 200_000
    eye_height_m: float = 1.5         # assumed phone height while filming (for scale estimation)
    crop_margin_m: float = 0.35       # splats this far outside the walls are removed


@dataclass
class ExportConfig:
    spz: bool = True                  # compressed file for the web (~10x smaller)
    keep_ply: bool = True
    min_opacity: float = 0.01


@dataclass
class PipelineConfig:
    room_name: str = "oda"
    work_dir: Path = Path("work")
    frames: FrameConfig = field(default_factory=FrameConfig)
    sfm: SfmConfig = field(default_factory=SfmConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["work_dir"] = str(self.work_dir)
        return d


def preset(name: str, **overrides) -> PipelineConfig:
    """Quality presets.

    hizli   : quick check (T4 ~15-25 min)
    dengeli : good quality (T4 ~45-70 min)
    en_iyi  : highest quality (L4/A100 recommended; T4 ~1.5-2.5 h)
    Times are rough estimates; they depend on video length and GPU.
    """
    cfg = PipelineConfig()
    if name == "hizli":
        cfg.frames.target_frames = 160
        cfg.frames.long_side = 1280
        cfg.train.max_steps = 7_000
        cfg.train.cap_max = 500_000
        cfg.train.checkpoint_every = 3500
        cfg.geometry.tsdf_resolution = 384
    elif name == "dengeli":
        cfg.frames.target_frames = 250
        cfg.frames.long_side = 1600
        cfg.train.max_steps = 20_000
        cfg.train.cap_max = 1_000_000
    elif name == "en_iyi":
        cfg.frames.target_frames = 320
        cfg.frames.long_side = 1920
        cfg.train.max_steps = 30_000
        cfg.train.cap_max = 1_500_000
        cfg.geometry.tsdf_resolution = 640
    else:
        raise ValueError(f"Unknown preset: {name} (hizli | dengeli | en_iyi)")
    for key, value in overrides.items():
        section, _, attr = key.partition(".")
        target = getattr(cfg, section) if attr else cfg
        setattr(target, attr or section, value)
    return cfg
