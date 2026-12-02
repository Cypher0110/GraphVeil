"""Frame-quality assessment: sharpness, lighting, face size, centring, pose, face count.

All checks run on the in-memory frame; nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.schemes import LandmarkScheme
from graphveil.liveness.pose import HeadPose


@dataclass
class QualityConfig:
    min_sharpness: float = 25.0        # variance of Laplacian on a 128-px face crop
    min_brightness: float = 35.0       # indoor laptop webcams often sit at 35-50 (0-255 scale)
    max_brightness: float = 210.0
    max_clipped: float = 0.08          # fraction of pixels at 0 or 255 in the face crop
    min_interocular_px: float = 45.0
    max_frontal_yaw: float = 12.0
    max_frontal_pitch: float = 12.0
    max_roll: float = 15.0
    max_center_offset: float = 0.25    # face centre distance from frame centre, fraction of width


@dataclass
class QualityReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def message(self) -> str:
        return "OK" if self.ok else "; ".join(self.reasons)


def laplacian_variance(gray: NDArray[np.float64]) -> float:
    g = gray.astype(np.float64)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def to_gray(bgr: NDArray[np.uint8]) -> NDArray[np.float64]:
    b, g, r = bgr[..., 0].astype(np.float64), bgr[..., 1].astype(np.float64), bgr[..., 2].astype(np.float64)
    return 0.114 * b + 0.587 * g + 0.299 * r


def assess_quality(frame: LandmarkFrame | None, n_faces: int, scheme: LandmarkScheme,
                   pose: HeadPose | None, image_bgr: NDArray[np.uint8] | None = None,
                   config: QualityConfig | None = None, require_frontal: bool = True) -> QualityReport:
    cfg = config or QualityConfig()
    if frame is None or n_faces == 0:
        return QualityReport(False, ["no face detected"])
    reasons: list[str] = []
    m: dict[str, float] = {"faces": float(n_faces)}
    if n_faces > 1:
        reasons.append("more than one face in view")
    iod = scheme.interocular(frame.points)
    m["interocular_px"] = iod
    if iod < cfg.min_interocular_px:
        reasons.append("move closer to the camera")
    if pose is not None:
        m.update(yaw=pose.yaw, pitch=pose.pitch, roll=pose.roll)
        if abs(pose.roll) > cfg.max_roll:
            reasons.append("keep your head level")
        if require_frontal and (abs(pose.yaw) > cfg.max_frontal_yaw or abs(pose.pitch) > cfg.max_frontal_pitch):
            reasons.append("look straight at the camera")
    if image_bgr is not None:
        from graphveil.liveness.texture import face_crop

        h, w = image_bgr.shape[:2]
        xy = scheme.image_xy(frame.points)
        centre = xy.mean(axis=0)
        off = float(np.hypot(centre[0] - w / 2, centre[1] - h / 2) / w)
        m["center_offset"] = off
        if off > cfg.max_center_offset:
            reasons.append("centre your face in the frame")
        gray = to_gray(image_bgr)
        crop = face_crop(gray.astype(np.uint8), xy)
        if crop is None:
            reasons.append("face too small or out of frame")
        else:
            m["sharpness"] = laplacian_variance(crop)
            m["brightness"] = float(crop.mean())
            m["clipped"] = float(np.mean((crop <= 2) | (crop >= 253)))
            if m["sharpness"] < cfg.min_sharpness:
                reasons.append(f"image is blurry (sharpness {m['sharpness']:.0f}, need {cfg.min_sharpness:.0f}) "
                               "- hold still / clean the lens")
            if m["brightness"] < cfg.min_brightness:
                reasons.append(f"too dark (face brightness {m['brightness']:.0f}, need {cfg.min_brightness:.0f}) "
                               "- face a window or lamp")
            elif m["brightness"] > cfg.max_brightness:
                reasons.append("too bright")
            if m["clipped"] > cfg.max_clipped:
                reasons.append("harsh lighting / glare")
    return QualityReport(not reasons, reasons, m)
