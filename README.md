# GraphVeil

**Privacy-preserving graph-based facial verification with revocable templates and temporal liveness — research prototype (v0.2, phases 1–4, 6 and 7 of 12).**

> **Status:** this is an unreviewed research prototype. It is not published, not peer-reviewed and not endorsed by any institution. **No real-data results exist yet:** every accuracy figure on real faces is *NOT MEASURED*. Do not use it to protect anything that matters.

## Motivation

The project asks one question: can a dynamic facial-landmark graph, combined with revocable template protection and temporal liveness, improve the privacy–security–performance trade-off of face authentication?

The scope is **voluntary 1:1 verification only**. There is no 1:N search, no identification of strangers and no surveillance use.

## What exists today

| Module | Implemented | Tested |
|---|---|---|
| B. Facial graph `G=(V,E,X,A)`: Procrustes normalisation, anatomical-68, Delaunay and kNN topologies, node and edge features, temporal graph, NetworkX export, `.npz` serialisation (no pickle), plotting | ✓ | 15 tests |
| C. GCN and GAT NumPy reference forward pass (inference spec for the PyG training planned in phase 5) | ✓ | permutation equivariance and invariance, attention masking |
| E. Pluggable template protection: BioHash, GRP-IoM, and an insecure identity ablation that the store refuses | ✓ | revocation, cross-app unlinkability (D↔sys), malformed input |
| E. AES-256-GCM records with authenticated metadata (AAD); HKDF-SHA256 per-purpose keys; key rotation and retirement; env/KMS `KeyProvider` | ✓ | tampering (6 metadata fields), wrong key, nonce uniqueness, no key material in records |
| Enrollment service: consent record, expiry, revocation epochs, path-safe IDs | ✓ | expiry, traversal, consent mismatch |
| Metrics: FAR, FRR, EER, ROC-AUC, TAR@FAR, APCER/BPCER (ISO/IEC 30107-3 terms), bootstrap CI, Gomez-Barrero D↔sys | ✓ | analytic checks |
| A. Webcam capture (MediaPipe Face Landmarker, 478 points) and quality gate (blur, light, glare, size, centring, pose, one face only) | ✓ | synthetic images |
| D. Liveness as **separate signals**: random challenge sequence (turn, look, blink) with a nonce, blink by eye aspect ratio, **3D-parallax presentation-attack check**, experimental texture cue | ✓ | photo attack, replay, second face, blink |
| F. Explainable decision (ACCEPT / REJECT / RETRY / STEP_UP) with reason codes, lockout after repeated failures, hash-chained security event log | ✓ | decision table, lockout persistence |
| Live webcam app: `python -m graphveil.app` (setup, selftest, enroll, verify, revoke, history) | ✓ | end-to-end with a fake camera |
| GNN training, REST API, web UI, dataset evaluation, paper | ✗ | see `docs/roadmap.md` |

```
pip install -r requirements.txt
python -m pytest -q          # 122 tests
```

## Try it on your own face (webcam)

```
pip install -r requirements-capture.txt      # opencv-python + mediapipe
pip install -e .                             # installs the graphveil package (once)
python -m graphveil.app setup                # downloads the MediaPipe models (once)
python -m graphveil.app selftest             # live landmarks + graph + head pose; stores nothing
python -m graphveil.app calibrate            # once per camera: learns left/right, up/down (auto-run by enroll)
python -m graphveil.app enroll --user me     # consent -> quality -> random challenges -> encrypted template
python -m graphveil.app verify --user me     # ACCEPT / REJECT / RETRY / STEP_UP with reasons
python -m graphveil.app history              # security events (no biometric data)
python -m graphveil.app revoke --user me
```

The app keeps its data outside the repo, in `%LOCALAPPDATA%\GraphVeil` on Windows (models, a separate keys folder, encrypted records, the audit log). Camera frames are never saved.

Some webcam drivers mirror the image, which reverses left and right. `calibrate` detects this once and saves it. Enroll and verify run it automatically if it hasn't been done.

![synthetic graph](docs/figures/synthetic_graph.png)

## Architecture

See `docs/architecture.md`. In brief:

capture → quality → landmarks → **graph** → **GNN** → **protect(z, token(app, user, epoch))** → compare → risk → ACCEPT / REJECT / RETRY / STEP_UP.

Records are stored as AES-GCM ciphertext. Keys live in a separate `KeyProvider`.

## Example: enroll and verify (protected, 1:1)

```python
from graphveil.biometrics import BioHashProtector, EnrollmentService, InMemoryRecordStore, Consent
from graphveil.cryptography import InMemoryKeyProvider

svc = EnrollmentService(BioHashProtector(dim=128, n_bits=64), InMemoryKeyProvider(), InMemoryRecordStore())
svc.enroll("demo-app", "alice", embedding, Consent("alice", "policy-v1", granted_at=time.time()))
svc.match("demo-app", "alice", probe_embedding).similarity   # no template or embedding returned
svc.revoke("demo-app", "alice")                              # new epoch → new, unrelated template
```

## Security model (summary of `research/threat_model.md`)

- **Protects against:**
  - database theft (ciphertext only);
  - record tampering or swapping (AAD);
  - cross-application linkage (per-app tokens, D↔sys ≈ 0.04 on synthetic data);
  - template reuse after revocation.
- **Does not protect against:**
  - a compromised application server, which sees raw probes and embeddings in memory;
  - video injection or virtual cameras;
  - collusion between the KMS and DB operators.
- If both key domains are stolen, irreversibility rests on BioHash or IoM alone, **and both have published cryptanalysis**.

## Research documents

`research/literature_review.md` (32 sources, each marked by verification status) · `research_gaps.md` (4 gaps plus novelty matrix) · `methodology.md` (math and a pre-registered success criterion) · `threat_model.md` (STRIDE) · `results.md`.

## Limitations

- Landmark geometry is probably far less discriminative than CNN embeddings. That is a hypothesis we will test, not a claim.
- The synthetic generator is far too easy (EER < 1%). Synthetic numbers are not evidence.
- The build sandbox had no PyTorch, so the GNN is a reference forward pass only. Nothing has been trained.
- The live app matches on landmark geometry. How well that separates real people is **NOT MEASURED**.
- Liveness thresholds are uncalibrated (no PAD dataset yet). A replayed video that performs the exact random challenge sequence, a mask, or a virtual camera could get through.

## Roadmap

See `docs/roadmap.md`.

## Citation

See `CITATION.cff`. Please cite the original papers for every method used (see the literature review).

## License

Apache-2.0. **Note:** PolyProtect is patented and deliberately not included.
