"""Synthetic, non-identifying facial landmark generator.

Used for the offline demo mode, CI tests and pipeline sanity experiments. Faces are
procedural: a hand-built 68-point reference shape (iBUG-300W index convention)
deformed by random smooth "identity" modes, expression modes, pose and noise.

IMPORTANT: synthetic identities have a separability that is fixed by the generator
parameters. Results on synthetic data validate the code, never real-world accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from graphveil.landmarks.base import LandmarkFrame

# iBUG-300W 68-point index ranges
JAW = range(0, 17)
R_BROW = range(17, 22)
L_BROW = range(22, 27)
NOSE_BRIDGE = range(27, 31)
NOSE_BASE = range(31, 36)
R_EYE = range(36, 42)
L_EYE = range(42, 48)
OUTER_LIP = range(48, 60)
INNER_LIP = range(60, 68)


def _ellipse(cx: float, cy: float, w: float, h: float, angles: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.stack([cx + w * np.cos(angles), cy + h * np.sin(angles)], axis=1)


def reference_shape_68() -> NDArray[np.float64]:
    """Return a canonical frontal 68x3 face shape (x right, y up, z toward camera)."""
    pts = np.zeros((68, 3))
    # jaw
    theta = np.pi * (0.05 + 0.9 * np.arange(17) / 16)
    pts[JAW, 0] = -np.cos(theta)
    pts[JAW, 1] = -1.2 * np.sin(theta) + 0.2
    # brows
    bx = np.linspace(-0.8, -0.2, 5)
    pts[R_BROW, 0] = bx
    pts[R_BROW, 1] = 0.55 + 0.08 * np.sin(np.linspace(0, np.pi, 5))
    pts[L_BROW, 0] = -bx[::-1]
    pts[L_BROW, 1] = pts[R_BROW, 1][::-1]
    # nose
    pts[NOSE_BRIDGE, 1] = np.linspace(0.35, -0.05, 4)
    pts[NOSE_BRIDGE, 2] = np.linspace(0.2, 0.5, 4)
    pts[NOSE_BASE, 0] = np.linspace(-0.2, 0.2, 5)
    pts[NOSE_BASE, 1] = -0.15 - 0.03 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 5))
    pts[NOSE_BASE, 2] = 0.3 + 0.05 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 5))
    # eyes: outer corner, 2 upper, inner corner, 2 lower
    eye_ang = np.array([np.pi, 2 * np.pi / 3, np.pi / 3, 0.0, -np.pi / 3, -2 * np.pi / 3])
    pts[R_EYE, :2] = _ellipse(-0.45, 0.3, 0.15, 0.06, eye_ang)
    pts[L_EYE, :2] = _ellipse(0.45, 0.3, 0.15, 0.06, eye_ang)  # iBUG: 42 inner, 43-44 upper, 45 outer, 46-47 lower
    # lips
    pts[OUTER_LIP, :2] = _ellipse(0.0, -0.5, 0.45, 0.18, np.pi - np.linspace(0, 2 * np.pi, 12, endpoint=False))
    pts[INNER_LIP, :2] = _ellipse(0.0, -0.5, 0.3, 0.06, np.pi - np.linspace(0, 2 * np.pi, 8, endpoint=False))
    # depth profile for non-nose points
    mask = np.ones(68, bool)
    mask[list(NOSE_BRIDGE) + list(NOSE_BASE)] = False
    pts[mask, 2] = 0.3 * (1 - pts[mask, 0] ** 2) - 0.3
    return pts


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> NDArray[np.float64]:
    """Rotation R = Rz(roll) @ Rx(pitch) @ Ry(yaw); applied to row vectors as P @ R.T."""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return rz @ rx @ ry


@dataclass(frozen=True)
class SyntheticIdentity:
    """Opaque synthetic identity: coefficients over the generator's identity basis."""

    identity_id: int
    coefficients: NDArray[np.float64]


class SyntheticFaceGenerator:
    """Procedural generator of landmark frames for synthetic identities.

    Args:
        n_modes: number of smooth identity deformation modes.
        identity_scale: std-dev of identity coefficients (controls inter-identity spread).
        population_seed: seed for the shared identity basis (fixed per "population").
        dim: output dimensionality (2 = orthographic projection, 3 = full).
    """

    def __init__(self, n_modes: int = 12, identity_scale: float = 0.06,
                 population_seed: int = 0, dim: int = 3) -> None:
        if dim not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        self.reference = reference_shape_68()
        self.dim = dim
        self.identity_scale = identity_scale
        rng = np.random.default_rng(population_seed)
        self.basis = self._smooth_modes(rng, n_modes)

    def _smooth_modes(self, rng: np.random.Generator, n_modes: int) -> NDArray[np.float64]:
        """Random smooth displacement fields built from Gaussian RBF bumps; each mode is unit-Frobenius."""
        ref = self.reference
        modes = np.zeros((n_modes, 68, 3))
        for k in range(n_modes):
            for _ in range(3):
                centre = ref[rng.integers(68)]
                width = rng.uniform(0.3, 0.8)
                w = np.exp(-np.sum((ref - centre) ** 2, axis=1) / (2 * width**2))
                modes[k] += w[:, None] * rng.normal(size=3)
            modes[k] /= np.linalg.norm(modes[k])
        return modes

    def identity(self, identity_id: int) -> SyntheticIdentity:
        rng = np.random.default_rng(10_000 + identity_id)
        coeffs = rng.normal(scale=self.identity_scale, size=self.basis.shape[0]) * np.sqrt(68)
        return SyntheticIdentity(identity_id, coeffs)

    def _expression(self, mouth_open: float, brow_raise: float, eye_closure: float, smile: float) -> NDArray[np.float64]:
        d = np.zeros((68, 3))
        lower_lip = [55, 56, 57, 58, 59, 65, 66, 67] + list(range(5, 12))
        d[lower_lip, 1] -= 0.25 * mouth_open
        d[list(R_BROW) + list(L_BROW), 1] += 0.1 * brow_raise
        for eye in (R_EYE, L_EYE):
            idx = list(eye)
            upper, lower = [idx[1], idx[2]], [idx[5], idx[4]]
            d[upper, 1] -= eye_closure * (self.reference[upper, 1] - self.reference[lower, 1])
        d[[48, 60], 0] -= 0.05 * smile
        d[[54, 64], 0] += 0.05 * smile
        d[[48, 54, 60, 64], 1] += 0.06 * smile
        return d

    def sample(self, ident: SyntheticIdentity, rng: np.random.Generator, *,
               yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
               scale: float = 100.0, translation: tuple[float, float] = (320.0, 240.0),
               mouth_open: float = 0.0, brow_raise: float = 0.0, eye_closure: float = 0.0,
               smile: float = 0.0, noise: float = 0.01, timestamp: float = 0.0) -> LandmarkFrame:
        shape = self.reference + np.tensordot(ident.coefficients, self.basis, axes=1)
        shape = shape + self._expression(mouth_open, brow_raise, eye_closure, smile)
        shape = shape + rng.normal(scale=noise, size=shape.shape)
        shape = shape @ rotation_matrix(yaw, pitch, roll).T
        pts = shape[:, : self.dim] * scale
        pts[:, 0] += translation[0]
        pts[:, 1] += translation[1]
        return LandmarkFrame(pts, timestamp=timestamp, confidence=1.0,
                             meta={"source": "synthetic", "dim": self.dim})

    def random_capture(self, ident: SyntheticIdentity, rng: np.random.Generator,
                       pose_std: float = 8.0, expr_std: float = 0.15, noise: float = 0.01) -> LandmarkFrame:
        """A frame with random moderate pose and expression, simulating a genuine capture."""
        return self.sample(
            ident, rng,
            yaw=rng.normal(0, pose_std), pitch=rng.normal(0, pose_std / 2), roll=rng.normal(0, pose_std / 2),
            scale=rng.uniform(80, 160), translation=(rng.uniform(200, 440), rng.uniform(150, 330)),
            mouth_open=abs(rng.normal(0, expr_std)), brow_raise=rng.normal(0, expr_std),
            smile=rng.normal(0, expr_std), noise=noise,
        )

    def sequence(self, ident: SyntheticIdentity, rng: np.random.Generator, n_frames: int = 30,
                 fps: float = 30.0, yaw_path: tuple[float, float] = (0.0, 0.0),
                 blink_at: int | None = None, noise: float = 0.01) -> list[LandmarkFrame]:
        """A temporal sequence with a linear yaw trajectory and an optional blink (for liveness tests)."""
        frames = []
        for t in range(n_frames):
            yaw = yaw_path[0] + (yaw_path[1] - yaw_path[0]) * t / max(n_frames - 1, 1)
            closure = 0.0
            if blink_at is not None:
                closure = float(np.clip(1 - abs(t - blink_at) / 3, 0, 1))
            frames.append(self.sample(ident, rng, yaw=yaw, eye_closure=closure,
                                      noise=noise, timestamp=t / fps))
        return frames
