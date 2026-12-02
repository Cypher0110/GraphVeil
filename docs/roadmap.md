# Implementation Roadmap

| Phase | Deliverable | Exit criteria | Status |
|---|---|---|---|
| 1 | Literature review, gaps, novelty | Every citation verified or marked K | ✓ first pass |
| 1b | Systematic review (IEEE Xplore, ACM DL, Scopus queries; PRISMA flow) | ≥40 screened 2021–2026 papers; gaps re-checked | todo |
| 2 | Threat model, math design, architecture | STRIDE table; pre-registered success criterion | ✓ |
| 3 | Capture and quality: webcam loop, MediaPipe FaceLandmarker, blur (variance of Laplacian), exposure histogram, pose from Procrustes R | Quality unit tests on synthetic images; no frames written to disk (asserted by test) | ✓ v0.2 (webcam path needs a real camera to run) |
| 4 | Facial graph construction and visualisation | Invariance, symmetry and serialisation tests pass | ✓ |
| 5 | GNN: PyTorch Geometric GCN, GAT and ST-GCN; ArcFace training; checkpoints with hashes | PyG forward matches the NumPy reference within 1e-5; training reproducible with a fixed seed | NumPy reference ✓; PyG todo |
| 6 | Liveness: randomised challenge FSM (turn, look, blink), EAR blink detector, 3D-parallax PAD, experimental texture cue | Per-signal outputs; OULU-NPU protocol scripts | ✓ v0.2 except dataset evaluation and a trained texture PAD |
| 7 | Template protection, AES-GCM, HKDF, key rotation, revocation | Security tests pass; D↔sys computed | ✓ |
| 8 | FastAPI: enroll, verify, revoke; rate limit; session nonces; error hygiene | Integration tests; responses contain no secrets (tested) | todo |
| 9 | UI (10 screens), offline synthetic mode | Manual QA checklist; accessibility review | todo |
| 10 | Experiments on licensed datasets | Identity-disjoint splits; bootstrap CIs | todo (needs dataset access) |
| 11 | Ablations A–H, inversion and linkage attacks | Results table filled or marked NOT MEASURED | todo |
| 12 | Paper, poster, README | Compiles; every claim traceable to a result file | todo |

## Environment blockers found in phase 1

- This build sandbox has **no PyTorch or PyG and no package network access**. GNNs are therefore implemented as a NumPy reference. Install `torch` and `torch_geometric` locally for phase 5.
- No MediaPipe landmark model file is available offline. Download `face_landmarker.task` from Google's MediaPipe model page after reviewing its terms.
