"""One-time camera calibration: which way do the turn/tilt cues move on THIS camera?

Some webcam drivers mirror the image, which reverses left/right; a mirrored face cannot be
distinguished from an unmirrored one by landmarks alone. So we ask the user to make two known
movements and store the signs (data folder, camera.json). No biometric data is stored.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CameraCalibration:
    yaw_sign: float = 1.0
    pitch_sign: float = 1.0
    calibrated: bool = False

    @classmethod
    def load(cls, path: Path) -> "CameraCalibration":
        if not path.exists():
            return cls()
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(float(d["yaw_sign"]), float(d["pitch_sign"]), True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"yaw_sign": self.yaw_sign, "pitch_sign": self.pitch_sign,
                                    "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


def movement_sign(rest: list[float], moved: list[float], min_change: float) -> float | None:
    """+1 / -1 for the dominant direction of movement away from rest; None if too small."""
    if len(rest) < 5 or len(moved) < 5:
        return None
    base = float(np.median(rest))
    held = np.asarray(moved[len(moved) // 3:], dtype=float)    # the user is asked to turn AND HOLD
    peak = float(np.median(held)) - base                        # median: robust to glitch frames
    if abs(peak) < min_change:
        return None
    return 1.0 if peak > 0 else -1.0
