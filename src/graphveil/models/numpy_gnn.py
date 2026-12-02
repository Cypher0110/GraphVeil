"""NumPy reference implementations of GCN and GAT forward passes (inference only).

Purpose: a dependency-light, unit-testable specification of the math in
research/methodology.md §3. The PyTorch Geometric training implementation (phase 5)
must match these outputs numerically for identical weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def normalized_adjacency(adj: Array) -> Array:
    """Â_norm = D^{-1/2} (A + I) D^{-1/2}  (Kipf & Welling, 2017)."""
    a_hat = adj + np.eye(adj.shape[0])
    d_inv_sqrt = 1.0 / np.sqrt(a_hat.sum(axis=1))
    return a_hat * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]


def relu(x: Array) -> Array:
    return np.maximum(x, 0.0)


def elu(x: Array) -> Array:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def leaky_relu(x: Array, slope: float = 0.2) -> Array:
    return np.where(x > 0, x, slope * x)


def glorot(rng: np.random.Generator, fan_in: int, fan_out: int) -> Array:
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=(fan_in, fan_out))


def readout(h: Array, w_out: Array) -> Array:
    """z = l2normalize(W_o [mean_i h_i || max_i h_i])."""
    pooled = np.concatenate([h.mean(axis=0), h.max(axis=0)])
    z = pooled @ w_out
    return z / (np.linalg.norm(z) + 1e-12)


@dataclass
class GCNEncoder:
    """Two-layer GCN + mean/max readout producing an L2-normalised embedding."""

    weights: list[Array]
    w_out: Array

    @classmethod
    def init(cls, in_dim: int, hidden: int = 64, out_dim: int = 128, layers: int = 2, seed: int = 0) -> "GCNEncoder":
        rng = np.random.default_rng(seed)
        dims = [in_dim] + [hidden] * layers
        ws = [glorot(rng, dims[i], dims[i + 1]) for i in range(layers)]
        return cls(ws, glorot(rng, 2 * hidden, out_dim))

    def node_embeddings(self, x: Array, adj: Array) -> Array:
        a = normalized_adjacency(adj)
        h = x
        for w in self.weights:
            h = relu(a @ h @ w)
        return h

    def __call__(self, x: Array, adj: Array) -> Array:
        return readout(self.node_embeddings(x, adj), self.w_out)


@dataclass
class GATLayer:
    """Multi-head graph attention layer (Veličković et al., 2018)."""

    w: Array          # (heads, in, out)
    a_src: Array      # (heads, out)
    a_dst: Array      # (heads, out)
    concat: bool = True

    def __call__(self, x: Array, adj: Array) -> Array:
        mask = (adj + np.eye(adj.shape[0])) > 0
        outs = []
        for k in range(self.w.shape[0]):
            wh = x @ self.w[k]                                       # (N, out)
            e = leaky_relu((wh @ self.a_dst[k])[:, None] + (wh @ self.a_src[k])[None, :])
            e = np.where(mask, e, -np.inf)                           # e[i, j]: i attends to j
            e = e - e.max(axis=1, keepdims=True)
            alpha = np.exp(e)
            alpha /= alpha.sum(axis=1, keepdims=True)
            outs.append(alpha @ wh)
        return np.concatenate(outs, axis=1) if self.concat else np.mean(outs, axis=0)


@dataclass
class GATEncoder:
    layers: list[GATLayer]
    w_out: Array

    @classmethod
    def init(cls, in_dim: int, hidden: int = 16, heads: int = 4, out_dim: int = 128, seed: int = 0) -> "GATEncoder":
        rng = np.random.default_rng(seed)

        def layer(i: int, o: int, h: int, concat: bool) -> GATLayer:
            return GATLayer(np.stack([glorot(rng, i, o) for _ in range(h)]),
                            rng.normal(scale=0.1, size=(h, o)), rng.normal(scale=0.1, size=(h, o)), concat)

        l1 = layer(in_dim, hidden, heads, True)
        l2 = layer(hidden * heads, hidden * heads, 1, False)
        return cls([l1, l2], glorot(rng, 2 * hidden * heads, out_dim))

    def node_embeddings(self, x: Array, adj: Array) -> Array:
        h = x
        for layer in self.layers:
            h = elu(layer(h, adj))
        return h

    def __call__(self, x: Array, adj: Array) -> Array:
        return readout(self.node_embeddings(x, adj), self.w_out)


def standardize_features(x: Array, mean: Array, std: Array) -> Array:
    """Per-feature z-scoring using statistics from a *training* split only."""
    return (x - mean) / np.where(std > 1e-12, std, 1.0)
