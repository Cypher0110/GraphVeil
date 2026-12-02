import numpy as np
import pytest

from graphveil.evaluation.metrics import bootstrap_ci, eer, pad_report, roc_auc, tar_at_far
from graphveil.evaluation.unlinkability import d_sys


def test_eer_perfect_separation():
    e, _ = eer([0.9, 0.95, 0.8], [0.1, 0.2, 0.3])
    assert e == 0.0


def test_eer_identical_distributions_is_half(rng):
    s = rng.normal(size=4000)
    e, _ = eer(s[:2000], s[2000:])
    assert abs(e - 0.5) < 0.04


def test_eer_known_gaussian(rng):
    # genuine N(1,1), impostor N(-1,1): EER = Phi(-1) ≈ 0.1587
    e, _ = eer(rng.normal(1, 1, 20000), rng.normal(-1, 1, 20000))
    assert abs(e - 0.1587) < 0.01


def test_auc_matches_definition():
    assert roc_auc([1, 2], [0, 3]) == pytest.approx(0.5)
    assert roc_auc([1, 2, 3], [0]) == 1.0


def test_tar_at_far_respects_far_bound(rng):
    g, i = rng.normal(2, 1, 5000), rng.normal(0, 1, 5000)
    tar = tar_at_far(g, i, 0.01)
    assert 0.3 < tar < 0.5   # analytic ≈ 0.37
    assert tar_at_far(g, i, 0.0) <= tar


def test_pad_report_iso_terms():
    r = pad_report([0.9, 0.8, 0.4], {"print": [0.1, 0.6], "replay": [0.2, 0.3]}, threshold=0.5)
    assert r.apcer_per_species == {"print": 0.5, "replay": 0.0}
    assert r.apcer_max == 0.5 and r.bpcer == pytest.approx(1 / 3)


def test_bootstrap_ci_contains_point(rng):
    p, lo, hi = bootstrap_ci(lambda a: float(np.mean(a)), rng.normal(size=500), n_boot=200)
    assert lo <= p <= hi


def test_dsys_extremes(rng):
    assert d_sys(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)) < 0.05
    assert d_sys(rng.normal(10, 1, 2000), rng.normal(0, 1, 2000)) > 0.95
