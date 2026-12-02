"""Head-pose estimation by Procrustes alignment of 3D landmarks to a canonical face.

Convention (matches landmarks.synthetic.rotation_matrix): observed = canonical @ R.T with
R = Rz(roll) Rx(pitch) Ry(yaw). Positive yaw = head turned toward the subject's left as seen
from object space; the on-screen meaning is verified live with `python -m graphveil.app selftest`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from graphveil.graph.normalize import center_and_scale, kabsch_rotation

Array = NDArray[np.float64]


@dataclass(frozen=True)
class HeadPose:
    yaw: float
    pitch: float
    roll: float
    residual: float   # RMS alignment error in normalised units (fit quality)


def euler_from_rotation(r: Array) -> tuple[float, float, float]:
    """Inverse of R = Rz(roll) Rx(pitch) Ry(yaw); returns degrees (yaw, pitch, roll)."""
    pitch = np.arcsin(np.clip(r[2, 1], -1.0, 1.0))
    yaw = np.arctan2(-r[2, 0], r[2, 2])
    roll = np.arctan2(-r[0, 1], r[1, 1])
    return tuple(float(np.degrees(a)) for a in (yaw, pitch, roll))  # type: ignore[return-value]


class HeadPoseEstimator:
    """Estimate yaw/pitch/roll of object-space landmarks against a reference shape.

    If `auto_handedness` is set, the first call tests whether the input's z axis is mirrored
    relative to the reference (landmark detectors differ in depth sign) and fixes it.
    """

    def __init__(self, reference: Array, auto_handedness: bool = True) -> None:
        self.ref, _, _ = center_and_scale(np.asarray(reference, dtype=np.float64))
        self.z_sign: float | None = None if auto_handedness else 1.0

    def _fit(self, pts: Array) -> tuple[Array, float]:
        p, _, _ = center_and_scale(pts)
        r = kabsch_rotation(self.ref, p)          # ref @ r ≈ p  =>  r = R.T
        resid = float(np.sqrt(np.mean(np.sum((self.ref @ r - p) ** 2, axis=1))))
        return r.T, resid

    def estimate(self, points_object: Array) -> HeadPose:
        pts = np.asarray(points_object, dtype=np.float64)
        if pts.shape != self.ref.shape:
            raise ValueError(f"expected {self.ref.shape}, got {pts.shape}")
        if self.z_sign is None:
            flipped = pts * np.array([1.0, 1.0, -1.0])
            self.z_sign = -1.0 if self._fit(flipped)[1] < self._fit(pts)[1] else 1.0
        pts = pts * np.array([1.0, 1.0, self.z_sign])
        r, resid = self._fit(pts)
        yaw, pitch, roll = euler_from_rotation(r)
        return HeadPose(yaw, pitch, roll, resid)
