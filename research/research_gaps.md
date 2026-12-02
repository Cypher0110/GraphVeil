# Research Gaps and Novelty Assessment

## Research gaps

**G1: whether landmark-graph geometry discriminates identity on commodity 2D webcams.**
Prior landmark-GNN work targets expression, morphology, landmark detection, or 3D scans with texture (Face-GCN). We found no peer-reviewed study that reports 1:1 verification EER for *2D webcam landmark graphs* (static or temporal) against an ArcFace-class baseline under the same protocol. The expected answer is "substantially worse than CNN embeddings". A rigorous negative or auxiliary-signal result is still publishable and useful.
*Testable question:* What is the EER gap between a GCN or GAT on MediaPipe-landmark graphs and an ArcFace embedding on LFW-style pairs? Does late fusion help?

**G2: how protection behaves on geometry and temporal graph embeddings.**
BTP methods (BioHash, IoM, PolyProtect) and inversion attacks (NbNet, GaFaR) are evaluated on CNN embeddings. Graph-derived embeddings have different statistics: low intrinsic dimension and correlated features. Landmark geometry also carries soft-biometric information (Facchi et al. 2025). Irreversibility and unlinkability under both stolen-token and full-knowledge attackers have not, to our knowledge, been measured for this representation.

**G3: separate liveness signals combined with protected matching in one auditable risk decision.**
ISO/IEC 30107-3 excludes injection attacks, and a 2026 preprint reports uneven benefit from randomised challenges against real-time face swaps. Few systems report *per-signal* evidence: quality, passive PAD, challenge completion and the protected match score. Few also evaluate how errors in each signal propagate to the final ACCEPT / STEP_UP decision.

**G4 (engineering/reproducibility):** we did not find an open, tested pipeline that combines landmark graphs, BTP, authenticated encryption with context-separated keys, and ISO-style PAD reporting with a full ablation (A–H).

## Novelty matrix

✓ = addressed, ◐ = partially, ✗ = not addressed, ? = not determined from what we read.

| Capability | ArcFace [3] | Face-GCN [7] | BioHash/IoM [12,14] | PolyProtect [16] | FHE match [20] | Interactive PAD [30] | **GraphVeil (planned)** |
|---|---|---|---|---|---|---|---|
| 2D landmark graph features | ✗ | ◐ (3D) | ✗ | ✗ | ✗ | ✗ | ✓ |
| GNN (GCN/GAT) embedding | ✗ | ✓ (ST-GCN) | ✗ | ✗ | ✗ | ✗ | ✓ |
| Temporal graph | ✗ | ✓ | ✗ | ✗ | ✗ | ◐ | ✓ (planned) |
| CNN baseline comparison | n/a | ? | ✗ | ✓ | ✓ | ✗ | ✓ (planned) |
| Revocable template | ✗ | ✗ | ✓ | ✓ | ◐ (key change) | ✗ | ✓ |
| Unlinkability measured (D↔sys) | ✗ | ✗ | ◐ | ✓ | ? | ✗ | ✓ |
| Inversion attack evaluated | ✗ | ✗ | ◐ | ✓ | ✗ | ✗ | planned |
| Authenticated encryption at rest, key separation | ✗ | ✗ | ✗ | ✗ | ◐ | ✗ | ✓ |
| Active challenge-response | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ (planned) |
| Per-signal liveness outputs | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ✓ (planned) |
| Ablation of each component | ◐ | ? | ✗ | ◐ | ✗ | ◐ | ✓ (planned) |

## Honest novelty assessment

- **No individual component is novel.** GCN, GAT, ST-GCN, BioHash, IoM, AES-GCM, HKDF and challenge-response liveness all exist.
- **The defensible contribution is empirical and integrative:**
  1. a controlled measurement of G1 (it may be negative);
  2. the first (to our knowledge) irreversibility and unlinkability evaluation of BTP on landmark-graph embeddings (G2);
  3. an open, tested reference pipeline with per-signal reporting and full ablations (G3, G4).
- The phrase "to our knowledge" must stay until the phase-1b systematic search is done.
- The central research question can only be answered "yes" if ablation H beats A on a *joint* privacy-security-performance criterion. Pre-registering that criterion is in `methodology.md` §6.
