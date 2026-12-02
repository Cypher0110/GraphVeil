"""Landmark normalisation: translation, scale and Procrustes rotation removal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class NormalizedLandmarks:
    """Normalised landmarks plus the removed similarity transform (kept as pose signals only).

    Invariant: points ≈ ((raw - centroid) / scale) @ rotation
    """

    points: NDArray[np.float64]
    centroid: NDArray[np.float64]
    scale: float
    rotation: NDArray[np.float64]


def center_and_scale(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Remove translation and scale so that ||P||_F = sqrt(N)."""
    p = np.asarray(points, dtype=np.float64)
    centroid = p.mean(axis=0)
    centred = p - centroid
    scale = float(np.linalg.norm(centred) / np.sqrt(p.shape[0]))
    if scale < 1e-12:
        raise ValueError("degenerate landmark configuration (zero scale)")
    return centred / scale, centroid, scale


def kabsch_rotation(source: NDArray[np.float64], target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Proper rotation R (det=+1) minimising ||source @ R - target||_F."""
    h = source.T @ target
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    corr = np.eye(source.shape[1])
    corr[-1, -1] = d if d != 0 else 1.0
    return u @ corr @ vt


def normalize_landmarks(points: NDArray[np.float64], reference: NDArray[np.float64] | None = None,
                        align_rotation: bool = True) -> NormalizedLandmarks:
    """Normalise landmarks; optionally Procrustes-align to a reference with the same N and d.

    Args:
        points: (N, d) raw landmarks.
        reference: (N, d) canonical shape. Required when align_rotation is True.
        align_rotation: remove in-plane (2D) or 3D rotation relative to the reference.
    """
    p, centroid, scale = center_and_scale(points)
    d = p.shape[1]
    rot = np.eye(d)
    if align_rotation:
        if reference is None:
            raise ValueError("reference shape required for rotation alignment")
        ref = np.asarray(reference, dtype=np.float64)[:, :d]
        if ref.shape != p.shape:
            raise ValueError(f"reference shape {ref.shape} does not match points {p.shape}")
        ref_n, _, _ = center_and_scale(ref)
        rot = kabsch_rotation(p, ref_n)
        p = p @ rot
    return NormalizedLandmarks(points=p, centroid=centroid, scale=scale, rotation=rot)
