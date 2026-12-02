"""Geometry embedding from landmark frames (the baseline used until a GNN is trained, phase 5).

z = normalise( P · vec( mean_t(align(frame_t)) − reference )[non-expression landmarks] )

* align = Procrustes (translation, scale, rotation) to the canonical reference, so head pose
  and distance to the camera are removed.
* Expression-driven landmarks (lips) are excluded; frames are averaged to suppress jitter.
* P is a fixed, public, seeded orthonormal projection to 128-D (part of the "model",
  not a secret). Template secrecy comes from the per-user BTP token, not from P.

HONEST LIMITATION: landmark geometry is expected to be far less discriminative than CNN face
embeddings (research gap G1). Its real-world FAR/FRR is NOT MEASURED.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from graphveil.graph.normalize import center_and_scale, kabsch_rotation
from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.schemes import LandmarkScheme

Array = NDArray[np.float64]


class GeometryEmbedder:
    def __init__(self, scheme: LandmarkScheme, reference: Array, dim: int = 128, seed: int = 20261202) -> None:
        self.scheme = scheme
        self.ref, _, _ = center_and_scale(np.asarray(reference, dtype=np.float64)[: scheme.n_graph])
        excluded = set(scheme.expression_indices)
        self.keep = np.array([i for i in range(scheme.n_graph) if i not in excluded])
        n_in = len(self.keep) * 3
        if dim > n_in:
            raise ValueError("embedding dim larger than feature count")
        q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n_in, dim)))
        self.proj = q
        self.dim = dim

    def align(self, frame: LandmarkFrame) -> Array:
        p = self.scheme.object_space(frame.points)
        best = None
        for z_sign in (1.0, -1.0):                 # detectors differ in depth sign: keep better fit
            pn, _, _ = center_and_scale(p * np.array([1.0, 1.0, z_sign]))
            r = kabsch_rotation(pn, self.ref)
            aligned = pn @ r
            err = float(np.sum((aligned - self.ref) ** 2))
            if best is None or err < best[0]:
                best = (err, aligned)
        assert best is not None
        return best[1]

    def mean_shape(self, frames: list[LandmarkFrame]) -> Array:
        if not frames:
            raise ValueError("no frames")
        return np.mean([self.align(f) for f in frames], axis=0)

    def embed(self, frames: list[LandmarkFrame]) -> Array:
        dev = (self.mean_shape(frames) - self.ref)[self.keep].ravel()
        z = dev @ self.proj
        n = np.linalg.norm(z)
        if n < 1e-12:
            raise ValueError("degenerate embedding")
        return z / n
