"""Geometric presentation-attack signal: 3D parallax vs. planar motion.

A printed photo or a phone/monitor screen is (nearly) flat, so as it is tilted or turned,
every landmark's 2D image position is related across frames by a single homography.
A real head is 3D: when it turns, the nose moves relative to the cheeks and ears, so no
homography explains both frames. We fit a homography (DLT, least squares) between a neutral
frame and the most-turned frames and measure the RMS residual in inter-ocular units.

Limitations (documented, not hidden): a *video replay* of a real person turning their head
contains real parallax and is not caught by this signal; that is what the randomised challenge
and the (experimental) screen-texture signal are for. Masks and 3D-printed heads are not
caught either. Thresholds are uncalibrated until evaluated on a PAD dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _normalise(pts: Array) -> tuple[Array, Array]:
    c = pts.mean(axis=0)
    s = np.sqrt(2) / (np.mean(np.linalg.norm(pts - c, axis=1)) + 1e-12)
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    ph = np.column_stack([pts, np.ones(len(pts))]) @ t.T
    return ph, t


def fit_homography(src: Array, dst: Array) -> Array:
    """Normalised DLT homography H with dst ~ H src (least squares over all points)."""
    if len(src) < 4:
        raise ValueError("need at least 4 correspondences")
    a, ta = _normalise(np.asarray(src, float))
    b, tb = _normalise(np.asarray(dst, float))
    rows = []
    for (x, y, _), (u, v, _) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(tb) @ hn @ ta
    return h / h[2, 2]


def homography_residual(src: Array, dst: Array) -> float:
    """RMS reprojection error (same units as dst) of the best homography src -> dst."""
    h = fit_homography(src, dst)
    p = np.column_stack([src, np.ones(len(src))]) @ h.T
    proj = p[:, :2] / p[:, 2:3]
    return float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))


@dataclass
class ParallaxAnalyzer:
    """Accumulates (yaw, 2D landmarks) and scores 3D-ness once the head has turned enough."""

    min_yaw_span: float = 6.0           # head-turn cue units (% eye distance; ~12+ degrees on real faces)
    # Residual / inter-ocular distance below this looks planar. First real-face reading (MediaPipe,
    # one ~15 deg turn) was ~0.020; flat photos are expected at landmark-jitter level (~0.005-0.01).
    planar_threshold: float = 0.012
    _neutral: tuple[float, Array, float] | None = None
    _turned: list[tuple[float, Array]] = field(default_factory=list)

    def update(self, yaw: float, points_xy: Array, interocular: float) -> None:
        pts = np.asarray(points_xy, dtype=np.float64)
        if self._neutral is None or abs(yaw) < abs(self._neutral[0]):
            self._neutral = (yaw, pts, interocular)
        if self._neutral is not None and abs(yaw - self._neutral[0]) >= self.min_yaw_span:
            self._turned.append((yaw, pts))
            self._turned = sorted(self._turned, key=lambda x: -abs(x[0] - self._neutral[0]))[:6]  # type: ignore[index]

    @property
    def ready(self) -> bool:
        return self._neutral is not None and bool(self._turned)

    def residual(self) -> float | None:
        """Median normalised residual over the most-turned frames (None if not enough motion)."""
        if not self.ready:
            return None
        _, ref, iod = self._neutral  # type: ignore[misc]
        vals = [homography_residual(ref, pts) / max(iod, 1e-9) for _, pts in self._turned]
        return float(np.median(vals))

    def score(self) -> float | None:
        """3D-ness score in [0,1]: ~0 planar (photo/screen), ~1 clearly 3D. None if not measurable."""
        r = self.residual()
        if r is None:
            return None
        return float(1.0 / (1.0 + np.exp(-(r - self.planar_threshold) / (0.25 * self.planar_threshold))))
