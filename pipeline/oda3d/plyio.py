"""3DGS PLY writer (no torch dependency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_ply(path: Path, s: dict) -> int:
    """Standard 3DGS PLY (Inria format) — readable by Spark, SuperSplat and splat-transform."""
    n = len(s["means"])
    sh0 = s["sh0"].reshape(n, 3)
    shN = s["shN"]  # [N, K, 3] -> Inria order: all R coefficients, then G, then B
    f_rest = shN.transpose(0, 2, 1).reshape(n, -1) if shN.shape[1] else np.zeros((n, 0), np.float32)
    quats = s["quats"] / np.linalg.norm(s["quats"], axis=1, keepdims=True)
    cols = [s["means"], np.zeros((n, 3), np.float32), sh0, f_rest,
            s["opacities"].reshape(n, 1), s["scales"], quats]
    data = np.concatenate(cols, 1).astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
             + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    assert data.shape[1] == len(names)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {nm}\n" for nm in names) + "end_header\n"
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return n
