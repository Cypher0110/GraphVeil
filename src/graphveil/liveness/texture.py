"""EXPERIMENTAL screen/print texture cue (not trained, not calibrated).

Screens produce moiré and pixel-grid energy at high spatial frequency; prints often lose fine
skin texture. We report the ratio of high- to mid-frequency spectral energy on the face crop.
Because no PAD dataset has been used to calibrate it, this signal is displayed and may only
escalate a decision to STEP_UP; it never rejects or accepts on its own.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def face_crop(gray: NDArray[np.uint8], points_xy: NDArray[np.float64], size: int = 128) -> NDArray[np.float64] | None:
    x0, y0 = np.floor(points_xy.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points_xy.max(axis=0)).astype(int)
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    crop = gray[y0:y1, x0:x1].astype(np.float64)
    ys = np.linspace(0, crop.shape[0] - 1, size).astype(int)
    xs = np.linspace(0, crop.shape[1] - 1, size).astype(int)
    return crop[np.ix_(ys, xs)]


def high_frequency_ratio(crop: NDArray[np.float64]) -> float:
    f = np.abs(np.fft.fftshift(np.fft.fft2(crop - crop.mean())))
    n = crop.shape[0]
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - n / 2, xx - n / 2) / (n / 2)
    mid = f[(r > 0.1) & (r <= 0.4)].sum()
    high = f[(r > 0.6) & (r <= 1.0)].sum()
    return float(high / (mid + 1e-9))
