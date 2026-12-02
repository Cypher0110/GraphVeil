# Results

## 1. Real-data results

**NOT MEASURED.** No licensed dataset has been obtained or used yet.

| Ablation | Configuration | EER (LFW-style) | TAR@FAR=1e-3 | APCER (OULU-NPU P1–4) | BPCER | D↔sys | Inversion success |
|---|---|---|---|---|---|---|---|
| A | Conventional embedding baseline (ArcFace-class, licence review pending) | NOT MEASURED | NOT MEASURED | n/a | n/a | NOT MEASURED | NOT MEASURED |
| B | Static landmark graph (geometry vector) | NOT MEASURED | NOT MEASURED | n/a | n/a | NOT MEASURED | NOT MEASURED |
| C | GCN | NOT MEASURED | NOT MEASURED | n/a | n/a | NOT MEASURED | NOT MEASURED |
| D | GAT | NOT MEASURED | NOT MEASURED | n/a | n/a | NOT MEASURED | NOT MEASURED |
| E | Temporal graph | NOT MEASURED | NOT MEASURED | n/a | n/a | NOT MEASURED | NOT MEASURED |
| F | E + liveness | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| G | F + protected templates | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| H | Full GraphVeil | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |

## 2. Synthetic pipeline sanity check (`experiments/evaluation/synthetic_sanity.py`, seed 2026)

> **Read this first.** These numbers come from *procedural synthetic landmarks*. How separable the identities are is set by the generator, and here it was set far too easily. These numbers say **nothing** about real faces. They only show three things:
> - the pipeline runs end to end;
> - protection roughly preserves the ranking of genuine over impostor scores;
> - revocation and per-app tokens behave as designed.

Setup:
- 150 train identities (PCA fit only) and 80 disjoint test identities, with 4 captures each under random pose and expression.
- The embedding is a 128-D PCA projection of the normalised 3D landmark positions.
- 240 genuine pairs and 6,320 impostor pairs.
- Tokens are server-derived, so impostors are transformed with the victim's token. This is the known-token setting.

| Protector | EER | EER 95% CI (pair bootstrap*) | TAR@FAR=1e-3 | D↔sys cross-app | Old vs re-issued template score (chance) |
|---|---|---|---|---|---|
| None (insecure ablation) | 0.42% | [0.00, 0.81]% | 99.2% | **0.99** (fully linkable) | 1.00 (cannot revoke) |
| BioHash k=64 | 0.84% | [0.42, 1.33]% | 87.1% | **0.06** | 0.50 (0.50) |
| GRP-IoM Q=256, m=16 | 0.42% | [0.03, 0.71]% | 99.2% | **0.03** | 0.06 (0.0625) |

\*Pair-level bootstrap understates variance. Subject-level bootstrap is planned.

Computational, measured on this sandbox CPU in single-threaded NumPy:
- graph construction: 0.20 ± 0.06 ms per frame;
- untrained GCN forward pass: 0.07 ms.

GPU timings, memory and model size are NOT MEASURED.

**Interpretation limits.**
- The near-zero EERs show that the synthetic generator is too easy. Phase 3 must calibrate it against real landmark noise, or drop it from any accuracy claim.
- The unlinkability and revocation numbers are properties of the transforms with independent tokens. They hold regardless of the data, but they say nothing about the full-knowledge attacker.

_Re-run on 2026-12-02 after correcting the synthetic right-eye landmark order to the iBUG convention._

## 3. Liveness / presentation-attack detection (v0.2)

**Real-data PAD metrics: NOT MEASURED.** No OULU-NPU, Replay-Attack or CelebA-Spoof evaluation has been run, so APCER and BPCER are unknown.

What *is* verified, by synthetic simulation in `tests/integration/test_capture_pipeline.py` and `test_app_cli.py`:

| Scenario (synthetic) | Expected | Observed |
|---|---|---|
| Live user performs random challenges | liveness passes | passes; 3D-parallax score > 0.9 |
| Printed photo turned/tilted to mimic pose challenges | REJECT | pose challenge **fooled**, parallax score < 0.1 → REJECT |
| Photo asked to blink | fail | challenge not completed |
| Replay of a recorded *different* challenge sequence | fail | challenge not completed |
| Second face enters during challenge | abort | session fails |
| Impostor (live, different synthetic identity) | REJECT | REJECT (face_does_not_match) |

Not covered by any signal yet:
- a replayed video of the user that happens to perform the right random sequence;
- masks or 3D heads;
- virtual-camera injection;
- real-time face swaps.

The parallax and texture thresholds are **uncalibrated**.
