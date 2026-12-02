"""Reference (canonical) face shapes used for alignment, pose and identity centring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_obj_vertices(path: str | Path, n_expected: int = 468) -> NDArray[np.float64]:
    """Parse the 'v x y z' lines of a Wavefront OBJ (e.g. MediaPipe's canonical_face_model.obj)."""
    verts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    v = np.asarray(verts, dtype=np.float64)
    if v.shape[0] < n_expected:
        raise ValueError(f"expected at least {n_expected} vertices, found {v.shape[0]}")
    return v[:n_expected]
