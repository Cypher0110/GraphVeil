# Architecture

```
            ┌───────────────────────── Client (browser / desktop) ─────────────────────────┐
            │ consent ▸ camera ▸ challenge prompts ▸ result view   (no frames persisted)    │
            └──────────────┬────────────────────────────────────────────────────────────────┘
                           │ TLS, session nonce
┌──────────────────────────▼──────────────────────────── API (FastAPI, phase 8) ───────────────────────────┐
│ A capture/quality ─▶ landmarks ─▶ B graph (normalise, G=(V,E,X,A)) ─▶ C GNN embedding z                 │
│        │                                   │                                 │                            │
│        ▼                                   ▼                                 ▼                            │
│ D liveness: quality | passive PAD | challenge completion | motion consistency  (separate signals)        │
│                                                                              │                            │
│ E protect(z, token(app,user,epoch)) ─▶ t ─▶ compare(t, t_ref) ─▶ F risk engine ─▶ ACCEPT/REJECT/RETRY/STEP_UP │
└──────────────────────────────────────────────┬──────────────────────────────┬────────────────────────────┘
                                               │ AES-256-GCM records (AAD)    │ HKDF-derived keys
                                       ┌───────▼────────┐             ┌───────▼────────┐
                                       │ Record store   │             │ KeyProvider    │  (separate trust domain)
                                       └────────────────┘             └────────────────┘
```

## Package map

| Package | Responsibility | Status |
|---|---|---|
| `landmarks/` | `LandmarkFrame` type; synthetic generator (offline demo and tests); MediaPipe adapter (needs a model file) | synthetic ✓, adapter stub |
| `graph/` | normalisation, topologies, builder, temporal graph, serialisation, visualisation | ✓ |
| `models/` | NumPy reference GCN and GAT forward pass; PyTorch Geometric training | NumPy ✓, PyG phase 5 |
| `biometrics/` | `TemplateProtector` interface, BioHash, IoM, enrollment store | ✓ |
| `cryptography/` | `KeyProvider`, HKDF context keys, AES-GCM records, rotation | ✓ |
| `evaluation/` | FAR/FRR/EER/ROC-AUC, APCER/BPCER/ACER, D↔sys unlinkability | ✓ |
| `capture/`, `liveness/`, `authentication/`, `api/`, `monitoring/` | phases 3, 6, 8 | not started |

## Design decisions

1. **Protection is a pluggable interface.** BTP algorithms are compared in ablations, and the record store refuses any protector flagged `insecure`.
2. **Two key purposes, two derivations.** The record-encryption key and the BTP-token key are separate HKDF contexts, so a leak of one does not give the other.
3. **AAD binds the metadata.** This stops record-swap, expiry-extension and protector-downgrade attacks without a separate MAC.
4. **Synthetic landmarks for the offline demo and CI.** No biometric data enters the repository.
5. **A NumPy reference before PyTorch.** The math can be unit-tested without a GPU stack. Later PyG layers are tested against it numerically.
