"""Replaceable biometric template protection (cancelable transforms).

Interface: protect(z, token) -> template; compare(ref, probe) -> similarity in [0, 1].

Security notes (see research/threat_model.md):
* These transforms are *not* proven one-way. Published cryptanalysis exists for BioHash
  (Kong et al. 2006, stolen-token) and IoM (Atighehchi et al. 2020).
* Plain cryptographic hashing (e.g. SHA-256 of float embeddings) is deliberately absent:
  it destroys similarity, so genuine probes would never match.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def rng_from_token(token: bytes, label: str) -> np.random.Generator:
    """Deterministic PRNG seeded from a secret token and a domain-separation label."""
    if len(token) < 16:
        raise ValueError("token must be at least 128 bits")
    digest = hashlib.sha256(b"graphveil/v1/btp-prng|" + label.encode() + b"|" + token).digest()
    return np.random.default_rng(np.frombuffer(digest, dtype=np.uint32).tolist())


class TemplateProtector(ABC):
    name: str = "abstract"
    insecure: bool = False

    @abstractmethod
    def protect(self, z: Array, token: bytes) -> NDArray: ...

    @abstractmethod
    def compare(self, ref: NDArray, probe: NDArray) -> float: ...

    @abstractmethod
    def descriptor(self) -> str:
        """Stable string identifying algorithm + parameters (stored in authenticated metadata)."""

    def to_bytes(self, template: NDArray) -> bytes:
        return np.ascontiguousarray(template).tobytes()

    @abstractmethod
    def from_bytes(self, raw: bytes) -> NDArray: ...

    @staticmethod
    def _check(z: Array, dim: int) -> Array:
        v = np.asarray(z, dtype=np.float64).ravel()
        if v.shape[0] != dim or not np.all(np.isfinite(v)):
            raise ValueError(f"embedding must be a finite vector of length {dim}")
        return v


class BioHashProtector(TemplateProtector):
    """BioHashing (Teoh et al., 2004): sign of token-seeded orthonormal random projections.

    t = 1[Rᵀ(z − μ) > 0],  R ∈ R^{n×k} with orthonormal columns (k ≤ n).
    Similarity = 1 − Hamming(t1, t2) / k.
    """

    name = "biohash"

    def __init__(self, dim: int, n_bits: int = 64, center: Array | None = None) -> None:
        if not 0 < n_bits <= dim:
            raise ValueError("n_bits must be in (0, dim] for orthonormal projection")
        self.dim, self.n_bits = dim, n_bits
        self.center = np.zeros(dim) if center is None else np.asarray(center, dtype=np.float64)

    def _projection(self, token: bytes) -> Array:
        g = rng_from_token(token, f"biohash/{self.dim}/{self.n_bits}")
        q, _ = np.linalg.qr(g.normal(size=(self.dim, self.n_bits)))
        return q

    def protect(self, z: Array, token: bytes) -> NDArray[np.uint8]:
        v = self._check(z, self.dim) - self.center
        return (v @ self._projection(token) > 0).astype(np.uint8)

    def compare(self, ref: NDArray, probe: NDArray) -> float:
        return 1.0 - float(np.count_nonzero(ref != probe)) / self.n_bits

    def descriptor(self) -> str:
        return f"biohash:n={self.dim}:k={self.n_bits}"

    def from_bytes(self, raw: bytes) -> NDArray[np.uint8]:
        t = np.frombuffer(raw, dtype=np.uint8)
        if t.shape[0] != self.n_bits or np.any(t > 1):
            raise ValueError("malformed BioHash template")
        return t.copy()


class IoMProtector(TemplateProtector):
    """Gaussian-random-projection Index-of-Max hashing (Jin et al., 2018).

    For q = 1..Q: t_q = argmax_j (W_qᵀ z)_j with W_q ∈ R^{n×m} seeded by the token.
    Similarity = fraction of equal indices. Magnitude-invariant by construction.
    """

    name = "iom"

    def __init__(self, dim: int, n_hashes: int = 256, m: int = 16) -> None:
        if m < 2 or n_hashes < 1:
            raise ValueError("need m >= 2 and n_hashes >= 1")
        self.dim, self.n_hashes, self.m = dim, n_hashes, m

    def protect(self, z: Array, token: bytes) -> NDArray[np.uint16]:
        v = self._check(z, self.dim)
        g = rng_from_token(token, f"iom/{self.dim}/{self.n_hashes}/{self.m}")
        w = g.normal(size=(self.n_hashes, self.dim, self.m))
        return np.argmax(np.einsum("n,qnm->qm", v, w), axis=1).astype(np.uint16)

    def compare(self, ref: NDArray, probe: NDArray) -> float:
        return float(np.mean(ref == probe))

    def descriptor(self) -> str:
        return f"iom-grp:n={self.dim}:q={self.n_hashes}:m={self.m}"

    def from_bytes(self, raw: bytes) -> NDArray[np.uint16]:
        t = np.frombuffer(raw, dtype=np.uint16)
        if t.shape[0] != self.n_hashes or np.any(t >= self.m):
            raise ValueError("malformed IoM template")
        return t.copy()


class IdentityProtector(TemplateProtector):
    """NO protection: returns the raw embedding. Ablation baseline only; refused by the store."""

    name = "identity"
    insecure = True

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def protect(self, z: Array, token: bytes) -> Array:
        return self._check(z, self.dim).copy()

    def compare(self, ref: NDArray, probe: NDArray) -> float:
        cos = float(ref @ probe / (np.linalg.norm(ref) * np.linalg.norm(probe) + 1e-12))
        return 0.5 * (cos + 1.0)

    def descriptor(self) -> str:
        return f"identity:n={self.dim}"

    def from_bytes(self, raw: bytes) -> Array:
        return np.frombuffer(raw, dtype=np.float64).copy()
