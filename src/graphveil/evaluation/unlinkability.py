"""Unlinkability metrics of Gomez-Barrero et al., IEEE TIFS 13(6), 2018.

Given comparison scores between templates of the *same* subject from two different
applications (mated, H_m) and of *different* subjects (non-mated, H_nm):

    LR(s)   = p(s | H_m) / p(s | H_nm)
    D↔(s)   = 0                                   if ω·LR(s) <= 1
            = 2·ω·LR(s) / (1 + ω·LR(s)) − 1       otherwise
    D↔sys   = ∫ p(s | H_m) D↔(s) ds  ∈ [0, 1]

ω = P(H_m)/P(H_nm) (default 1). D↔sys = 0: fully unlinkable; 1: fully linkable.
Densities are estimated with Gaussian KDE; small samples bias the estimate.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def d_sys(mated: ArrayLike, non_mated: ArrayLike, omega: float = 1.0, grid_size: int = 512) -> float:
    from scipy.stats import gaussian_kde  # lazy: scipy only needed for this metric

    m, n = np.asarray(mated, float), np.asarray(non_mated, float)
    if len(m) < 5 or len(n) < 5:
        raise ValueError("need at least 5 scores per class")
    lo, hi = min(m.min(), n.min()), max(m.max(), n.max())
    pad = 0.05 * (hi - lo + 1e-9)
    s = np.linspace(lo - pad, hi + pad, grid_size)

    def kde(x: np.ndarray) -> np.ndarray:
        if np.ptp(x) < 1e-12:  # degenerate: all scores equal
            x = x + np.random.default_rng(0).normal(scale=1e-6, size=x.shape)
        return gaussian_kde(x)(s)

    pm, pn = kde(m), kde(n)
    pm /= np.trapezoid(pm, s)
    lr = pm / np.maximum(pn, 1e-300)
    d = np.where(omega * lr > 1, 2 * omega * lr / (1 + omega * lr) - 1, 0.0)
    return float(np.clip(np.trapezoid(pm * d, s), 0.0, 1.0))
