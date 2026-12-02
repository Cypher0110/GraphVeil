"""MediaPipe Face Landmarker adapter (Tasks API, VIDEO running mode).

Requires `pip install mediapipe` and the model bundle `face_landmarker.task`
(download with `python -m graphveil.app setup`). Frames are processed in memory only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from graphveil.landmarks.base import LandmarkFrame


def result_to_frames(result, width: int, height: int, timestamp: float) -> list[LandmarkFrame]:  # type: ignore[no-untyped-def]
    """Convert a FaceLandmarkerResult into LandmarkFrames in pixel units (z scaled like x)."""
    frames = []
    for face in getattr(result, "face_landmarks", None) or []:
        pts = np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in face], dtype=np.float64)
        frames.append(LandmarkFrame(pts, timestamp=timestamp, confidence=None,
                                    meta={"source": "mediapipe", "width": width, "height": height}))
    return frames


class MediaPipeFaceLandmarker:
    def __init__(self, model_path: str | Path, max_faces: int = 2) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run: python -m graphveil.app setup")
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,          # >1 so that "more than one face" can be detected and refused
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, bgr: NDArray[np.uint8], timestamp: float) -> tuple[LandmarkFrame | None, int]:
        """Return (first face or None, number of faces). Timestamps must increase."""
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ms = max(int(timestamp * 1000), self._last_ms + 1)
        self._last_ms = ms
        result = self._lm.detect_for_video(image, ms)
        frames = result_to_frames(result, bgr.shape[1], bgr.shape[0], timestamp)
        return (frames[0] if frames else None), len(frames)

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> "MediaPipeFaceLandmarker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
