"""Synthetic pipeline sanity check: landmarks → graph → features → protection → metrics.

THIS IS NOT EVIDENCE ABOUT REAL FACES. Synthetic identity separability is a generator
parameter. The experiment checks that (1) the pipeline runs end to end, (2) protection
preserves ranking, (3) revocation and per-app tokens behave as designed, and (4) the
stolen-token scenario is measured rather than assumed away.

Usage: python experiments/evaluation/synthetic_sanity.py --out research/results_synthetic.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from graphveil.biometrics.protection import BioHashProtector, IdentityProtector, IoMProtector
from graphveil.evaluation.metrics import bootstrap_ci, eer, verification_report
from graphveil.evaluation.unlinkability import d_sys
from graphveil.graph.builder import build_graph
from graphveil.graph.topology import anatomical_68_edges
from graphveil.landmarks.synthetic import SyntheticFaceGenerator, reference_shape_68
from graphveil.models.numpy_gnn import GCNEncoder, standardize_features


def geometry_features(gen, ids, n_samples, rng, edges, ref):
    feats, t_graph = np.zeros((len(ids), n_samples, 68 * 3)), []
    for a, i in enumerate(ids):
        ident = gen.identity(i)
        for k in range(n_samples):
            t0 = time.perf_counter()
            g = build_graph(gen.random_capture(ident, rng), edges, ref)
            t_graph.append(time.perf_counter() - t0)
            feats[a, k] = g.positions.ravel()
    return feats, t_graph


def pairs(emb, protector, tokens, tokens_probe=None):
    """Genuine: sample 0 vs others (same id). Impostor: sample 0 of i vs sample 1 of j."""
    tokens_probe = tokens if tokens_probe is None else tokens_probe
    n, s = emb.shape[:2]
    ref = [protector.protect(emb[i, 0], tokens[i]) for i in range(n)]
    gen = [protector.compare(ref[i], protector.protect(emb[i, k], tokens_probe[i])) for i in range(n) for k in range(1, s)]
    imp = [protector.compare(ref[i], protector.protect(emb[j, 1], tokens_probe[i]))  # attacker probes victim i's slot
           for i in range(n) for j in range(n) if i != j]
    return np.array(gen), np.array(imp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/results_synthetic.json")
    ap.add_argument("--train-ids", type=int, default=150)
    ap.add_argument("--test-ids", type=int, default=80)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    gen = SyntheticFaceGenerator(dim=3, population_seed=args.seed)
    ref, edges = reference_shape_68(), anatomical_68_edges()
    train_ids = list(range(args.train_ids))                                   # identity-disjoint split
    test_ids = list(range(10_000, 10_000 + args.test_ids))

    tr, _ = geometry_features(gen, train_ids, 2, rng, edges, ref)
    te, t_graph = geometry_features(gen, test_ids, args.samples, rng, edges, ref)

    # PCA fitted on TRAIN identities only (no test leakage) → 128-D geometry embedding
    xtr = tr.reshape(-1, tr.shape[-1])
    mu, sd = xtr.mean(0), xtr.std(0)
    xtr_s = standardize_features(xtr, mu, sd)
    _, _, vt = np.linalg.svd(xtr_s, full_matrices=False)
    proj = vt[:128].T
    emb = standardize_features(te, mu, sd) @ proj
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)

    # untrained GCN embedding: pipeline/latency check only (random weights carry no identity training)
    gcn = GCNEncoder.init(in_dim=9, seed=0)
    one = build_graph(gen.random_capture(gen.identity(10_000), rng), edges, ref)
    t0 = time.perf_counter()
    for _ in range(50):
        gcn(one.x, one.adjacency())
    gcn_ms = (time.perf_counter() - t0) / 50 * 1e3

    toks_a = [rng.bytes(32) for _ in test_ids]
    toks_b = [rng.bytes(32) for _ in test_ids]
    results: dict[str, object] = {}
    for name, p in {"unprotected_geometry(A-like, insecure)": IdentityProtector(128),
                    "biohash_k64": BioHashProtector(128, 64),
                    "iom_q256_m16": IoMProtector(128, 256, 16)}.items():
        g, i = pairs(emb, p, toks_a)
        rep = verification_report(g, i)
        _, lo, hi = bootstrap_ci(lambda a, b: eer(a, b)[0], g, i, n_boot=200)
        # cross-application linkage: same subject, app A template vs app B template
        a_t = [p.protect(emb[k, 0], toks_a[k]) for k in range(len(test_ids))]
        b_t = [p.protect(emb[k, 1], toks_b[k]) for k in range(len(test_ids))]
        mated = [p.compare(a_t[k], b_t[k]) for k in range(len(test_ids))]
        non = [p.compare(a_t[k], b_t[m]) for k in range(len(test_ids)) for m in range(len(test_ids)) if k != m]
        # revocation: old template vs re-issued template of the same sample
        rev = [p.compare(p.protect(emb[k, 0], toks_a[k]), p.protect(emb[k, 0], toks_b[k])) for k in range(len(test_ids))]
        results[name] = {
            "eer": rep.eer, "eer_ci95_pair_bootstrap": [lo, hi], "roc_auc": rep.roc_auc,
            "tar_at_far": {str(k): v for k, v in rep.tar_at_far.items()},
            "n_genuine": rep.n_genuine, "n_impostor": rep.n_impostor,
            "d_sys_cross_app": d_sys(mated, non),
            "mean_score_old_vs_revoked_template": float(np.mean(rev)),
        }
    results["_notes"] = {
        "data": "SYNTHETIC procedural landmarks — not real faces; separability is a generator parameter",
        "token_model": "Tokens are server-derived per (app,user,epoch), so an impostor probing victim i's slot is "
                       "transformed with victim i's token. The EER is therefore the 'known/stolen-token' setting; "
                       "no benefit from token secrecy is claimed.",
        "ci": "pair-level bootstrap underestimates variance; subject-level bootstrap is planned",
        "graph_build_ms_mean": 1e3 * float(np.mean(t_graph)),
        "graph_build_ms_std": 1e3 * float(np.std(t_graph)),
        "gcn_forward_ms_untrained_numpy": gcn_ms,
        "python": platform.python_version(), "seed": args.seed,
        "split": {"train_ids": len(train_ids), "test_ids": len(test_ids), "samples_per_test_id": args.samples},
    }
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
