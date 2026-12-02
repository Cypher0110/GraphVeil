"""Webcam frame source. Frames are yielded in memory and never written to disk."""

from __future__ import annotations

import sys
import time
from typing import Iterator

import numpy as np
from numpy.typing import NDArray


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        import cv2

        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open camera {index}; is another app using it?")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._t0 = time.monotonic()

    def frames(self) -> Iterator[tuple[float, NDArray[np.uint8]]]:
        while True:
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError("camera stopped delivering frames")
            yield time.monotonic() - self._t0, frame

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
