"""OpenCV drawing: mirrored camera view with landmarks + a live facial-graph panel."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

ACCENT = (255, 200, 80)
OK = (90, 220, 120)
BAD = (80, 90, 240)
TEXT = (235, 235, 235)


def _text(img, s, org, scale=0.6, color=TEXT, thick=1):  # type: ignore[no-untyped-def]
    import cv2

    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def camera_panel(frame_bgr: NDArray[np.uint8], points_xy: NDArray[np.float64] | None,
                 edges: NDArray[np.int64] | None, prompt: str, lines: list[tuple[str, bool | None]],
                 progress: float, stage: str) -> NDArray[np.uint8]:
    """Mirror for a natural 'selfie' view; landmarks are mirrored to match."""
    import cv2

    img = cv2.flip(frame_bgr, 1).copy()
    h, w = img.shape[:2]
    if points_xy is not None:
        p = points_xy.copy()
        p[:, 0] = w - 1 - p[:, 0]
        pi = p.astype(int)
        if edges is not None:
            cv2.polylines(img, list(pi[edges].astype(np.int32)), False, (120, 120, 120), 1, cv2.LINE_AA)
        for x, y in pi:
            cv2.circle(img, (int(x), int(y)), 1, ACCENT, -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w, 56), (25, 25, 25), -1)
    _text(img, prompt, (16, 38), 0.9, ACCENT, 2)
    cv2.rectangle(img, (0, h - 10), (int(w * min(max(progress, 0), 1)), h), ACCENT, -1)
    _text(img, f"stage: {stage}", (16, 84), 0.55)
    y = 108
    for s, good in lines:
        _text(img, s, (16, y), 0.55, TEXT if good is None else (OK if good else BAD))
        y += 24
    return img


def graph_panel(aligned_xy: NDArray[np.float64] | None, edges: NDArray[np.int64] | None,
                height: int, info: list[str]) -> NDArray[np.uint8]:
    """Facial graph in the normalised (pose-removed) frame, nodes coloured by degree."""
    import cv2

    width = int(height * 0.8)
    img = np.full((height, width, 3), 18, np.uint8)
    _text(img, "Facial graph G=(V,E,X,A)", (14, 30), 0.65, ACCENT, 2)
    if aligned_xy is not None and edges is not None:
        p = aligned_xy[:, :2].copy()
        p[:, 1] *= -1                                    # object space y-up -> image y-down
        p -= p.min(axis=0)
        s = 0.8 * min(width / (np.ptp(p[:, 0]) + 1e-9), (height - 160) / (np.ptp(p[:, 1]) + 1e-9))
        p = p * s + np.array([(width - s * np.ptp(p[:, 0])) / 2, 60])
        pi = p.astype(int)
        deg = np.bincount(edges.ravel(), minlength=len(p)).astype(float)
        deg = (deg - deg.min()) / (np.ptp(deg) + 1e-9)
        cv2.polylines(img, list(pi[edges].astype(np.int32)), False, (70, 90, 110), 1, cv2.LINE_AA)
        for (x, y), d in zip(pi, deg):
            cv2.circle(img, (int(x), int(y)), 2, (int(120 + 135 * d), int(200 - 80 * d), 255 - int(200 * d)), -1)
    y = height - 20 - 22 * (len(info) - 1)
    for s in info:
        _text(img, s, (14, y), 0.5)
        y += 22
    return img


def result_card(height: int, width: int, title: str, ok: bool | None, lines: list[str]) -> NDArray[np.uint8]:
    import cv2

    img = np.full((height, width, 3), 22, np.uint8)
    color = OK if ok else (BAD if ok is False else ACCENT)
    cv2.rectangle(img, (0, 0), (width, 90), color, -1)
    _text(img, title, (24, 60), 1.4, (20, 20, 20), 3)
    y = 140
    for s in lines:
        _text(img, s, (24, y), 0.65)
        y += 32
    _text(img, "press any key to close", (24, height - 24), 0.55, (160, 160, 160))
    return img
