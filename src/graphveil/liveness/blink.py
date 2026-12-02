"""Blink detection with the eye aspect ratio (EAR; Soukupová & Čech, 2016).

EAR = (|p2 − p6| + |p3 − p5|) / (2 |p1 − p4|)

A blink = EAR drops below `close_ratio` × the user's own open-eye baseline (running median),
stays down for a plausible duration, then recovers. The adaptive baseline avoids a fixed
threshold that would fail on narrow or wide eyes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from graphveil.landmarks.schemes import LandmarkScheme


def eye_aspect_ratio(points: NDArray[np.float64], eye: tuple[int, ...]) -> float:
    p = np.asarray(points, dtype=np.float64)[list(eye), :2]
    horiz = np.linalg.norm(p[0] - p[3])
    if horiz < 1e-9:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * horiz))


def mean_ear(points: NDArray[np.float64], scheme: LandmarkScheme) -> float:
    return 0.5 * (eye_aspect_ratio(points, scheme.left_eye) + eye_aspect_ratio(points, scheme.right_eye))


@dataclass
class BlinkEvent:
    start: float
    end: float
    min_ratio: float


class BlinkDetector:
    def __init__(self, close_ratio: float = 0.7, open_ratio: float = 0.85, min_duration: float = 0.04,
                 max_duration: float = 0.8, baseline_window: int = 45, min_baseline_samples: int = 5) -> None:
        self.close_ratio, self.open_ratio = close_ratio, open_ratio
        self.min_duration, self.max_duration = min_duration, max_duration
        self._open = deque(maxlen=baseline_window)
        self._min_samples = min_baseline_samples
        self._closed_since: float | None = None
        self._suppressed = False          # eyes held closed too long: wait for them to reopen
        self._min_seen = 1.0
        self.events: list[BlinkEvent] = []

    @property
    def baseline(self) -> float | None:
        return float(np.median(self._open)) if len(self._open) >= self._min_samples else None

    def update(self, ear: float, t: float) -> BlinkEvent | None:
        base = self.baseline
        if base is None:
            self._open.append(ear)
            return None
        ratio = ear / base
        if self._suppressed:
            if ratio > self.open_ratio:
                self._suppressed = False
                self._open.append(ear)
            return None
        if self._closed_since is None:
            if ratio < self.close_ratio:
                self._closed_since, self._min_seen = t, ratio
            else:
                self._open.append(ear)
            return None
        self._min_seen = min(self._min_seen, ratio)
        if ratio > self.open_ratio:
            duration = t - self._closed_since
            start, self._closed_since = self._closed_since, None
            self._open.append(ear)
            if self.min_duration <= duration <= self.max_duration:
                ev = BlinkEvent(start, t, self._min_seen)
                self.events.append(ev)
                return ev
        elif t - self._closed_since > self.max_duration:   # eyes kept closed: not a blink
            self._closed_since, self._suppressed = None, True
        return None
