"""Landmark data types and the extractor interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LandmarkFrame:
    """Facial landmarks detected in a single frame.

    Attributes:
        points: (N, d) array of landmark coordinates, d in {2, 3}.
        timestamp: capture time in seconds (monotonic clock).
        confidence: detector confidence in [0, 1], if available.
        meta: non-identifying metadata (e.g. detector name, image size).
    """

    points: NDArray[np.float64]
    timestamp: float = 0.0
    confidence: float | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"points must have shape (N, 2|3), got {pts.shape}")
        if pts.shape[0] < 3:
            raise ValueError("at least 3 landmarks are required")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points contain NaN or inf")
        object.__setattr__(self, "points", pts)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def dim(self) -> int:
        return int(self.points.shape[1])


class LandmarkExtractor(Protocol):
    """Anything that turns an image (H, W, 3 uint8) into a LandmarkFrame, or None if no face."""

    def extract(self, image: NDArray[np.uint8], timestamp: float) -> LandmarkFrame | None: ...
