"""Verification and PAD metrics.

Score convention: higher = more similar (verification) / more likely bona fide (PAD).
PAD terminology follows ISO/IEC 30107-3: APCER is computed per PAI species and the
worst case is reported; BPCER over bona fide presentations; ACER is a non-ISO summary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class VerificationReport:
    eer: float
    eer_threshold: float
    roc_auc: float
    tar_at_far: dict[float, float]
    n_genuine: int
    n_impostor: int


def far_frr(genuine: ArrayLike, impostor: ArrayLike, thresholds: ArrayLike) -> tuple[NDArray, NDArray]:
    """FAR(t) = P(impostor >= t), FRR(t) = P(genuine < t)."""
    g, i, t = (np.asarray(a, dtype=np.float64) for a in (genuine, impostor, thresholds))
    far = (i[None, :] >= t[:, None]).mean(axis=1)
    frr = (g[None, :] < t[:, None]).mean(axis=1)
    return far, frr


def eer(genuine: ArrayLike, impostor: ArrayLike) -> tuple[float, float]:
    """Equal error rate with linear interpolation at the FAR/FRR crossing."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    t = np.unique(np.concatenate([g, i, [np.inf]]))
    far, frr = far_frr(g, i, t)
    diff = far - frr                      # decreasing in t
    k = int(np.argmax(diff <= 0))
    if k == 0:
        return float((far[0] + frr[0]) / 2), float(t[0])
    d0, d1 = diff[k - 1], diff[k]
    w = d0 / (d0 - d1) if d0 != d1 else 0.5
    e = (1 - w) * (far[k - 1] + frr[k - 1]) / 2 + w * (far[k] + frr[k]) / 2
    return float(e), float(t[k - 1] + w * (t[k] - t[k - 1]) if np.isfinite(t[k]) else t[k - 1])


def roc_auc(genuine: ArrayLike, impostor: ArrayLike) -> float:
    """AUC = P(genuine > impostor) + 0.5 P(tie)  (Mann-Whitney U)."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    allv = np.concatenate([g, i])
    from scipy.stats import rankdata

    r = rankdata(allv)
    u = r[: len(g)].sum() - len(g) * (len(g) + 1) / 2
    return float(u / (len(g) * len(i)))


def tar_at_far(genuine: ArrayLike, impostor: ArrayLike, target_far: float) -> float:
    """TAR at the smallest threshold whose empirical FAR <= target."""
    g = np.asarray(genuine, float)
    i_desc = np.sort(np.asarray(impostor, float))[::-1]
    n_allowed = int(np.floor(target_far * len(i_desc)))
    if n_allowed >= len(i_desc):
        return 1.0
    # threshold just above the (n_allowed+1)-th largest impostor score => #(i >= thr) <= n_allowed
    thr = np.nextafter(i_desc[n_allowed], np.inf)
    return float(np.mean(g >= thr))


def verification_report(genuine: ArrayLike, impostor: ArrayLike,
                        fars: tuple[float, ...] = (1e-2, 1e-3)) -> VerificationReport:
    e, t = eer(genuine, impostor)
    return VerificationReport(e, t, roc_auc(genuine, impostor),
                              {f: tar_at_far(genuine, impostor, f) for f in fars},
                              len(np.atleast_1d(genuine)), len(np.atleast_1d(impostor)))


@dataclass(frozen=True)
class PADReport:
    apcer_per_species: dict[str, float]
    apcer_max: float
    bpcer: float
    acer: float
    threshold: float


def pad_report(bona_fide_scores: ArrayLike, attack_scores: Mapping[str, ArrayLike], threshold: float) -> PADReport:
    """Classify as bona fide when score >= threshold."""
    bf = np.asarray(bona_fide_scores, float)
    apcer = {k: float(np.mean(np.asarray(v, float) >= threshold)) for k, v in attack_scores.items()}
    if not apcer:
        raise ValueError("at least one PAI species required")
    worst = max(apcer.values())
    bpcer = float(np.mean(bf < threshold))
    return PADReport(apcer, worst, bpcer, (worst + bpcer) / 2, threshold)


def bootstrap_ci(stat: Callable[..., float], *samples: ArrayLike, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap (point, lo, hi). Resample each sample independently.

    For biometric data, prefer resampling *subjects* (pass per-subject groups) to respect
    within-subject correlation; this helper resamples the units it is given.
    """
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(s) for s in samples]
    point = stat(*arrs)
    vals = [stat(*[a[rng.integers(0, len(a), len(a))] for a in arrs]) for _ in range(n_boot)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
