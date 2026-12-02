# Threat Model (STRIDE)

## Scope and assets

- **Scope:** voluntary 1:1 verification of enrolled, consenting users. 1:N identification and searching arbitrary photos are **out of scope by design**: the API has no search endpoint, and every match needs a claimed `user_id`.
- **Assets:**
  - A1 raw frames (transient);
  - A2 landmarks and graph;
  - A3 unprotected embedding $z$;
  - A4 protection token;
  - A5 protected template $t$;
  - A6 encrypted record;
  - A7 master and derived keys;
  - A8 the decision and audit log.

## Components and trust boundaries

`Client (camera, UI)` ⇄ TLS ⇄ `API server (quality → PAD → graph → GNN → protect → match → risk)` ⇄ `Record store` and `KeyProvider (KMS/HSM)`.

## STRIDE

| Threat | Component | Example | Mitigation (status) |
|---|---|---|---|
| **S**poofing | Capture | Print, replay, mask, real-time face swap | Quality gate + passive PAD + randomised challenge, reported as separate signals (planned, phase 6). **Injection via virtual camera is not covered by PAD**; this needs device attestation (future). |
| **S**poofing | API | Replaying a captured probe | Server-issued nonce and challenge bound to the session, with a short TTL (planned, phase 8). |
| **T**ampering | Store | Changing ciphertext or metadata | AES-GCM tag plus AAD over the metadata (**implemented and tested**). |
| **T**ampering | Store | Swapping user A's record into user B's slot | `user_id` and `record_id` in the AAD (**tested**). |
| **R**epudiation | Admin ops | Disputed revocation | Append-only, hash-chained audit log (planned). |
| **I**nfo disclosure | Store compromise | Attacker gets the DB | Records are encrypted and keys live elsewhere (**implemented**). Even with keys, the attacker gets only protected templates (BTP). |
| **I**nfo disclosure | Key compromise | $K_{enc}$ stolen | Exposes protected templates only. If $K_{btp}$ is **also** stolen, the attacker can regenerate tokens: stolen-token scenario, with degraded irreversibility. This is reported, not hidden. |
| **I**nfo disclosure | App server compromise | Memory scraping during verification | Raw $z$ exists in memory transiently; **we cannot protect against this**. Mitigations: minimal lifetime, no logging of $z$, on-device protection (future). |
| **I**nfo disclosure | API responses | Leaking a score or embedding | Responses contain only the decision, coarse risk band, reason codes and timings. No embeddings, templates or keys (planned and tested in phase 8). |
| **I**nfo disclosure | Linkage | Linking the same person across apps | Per-app tokens; D↔sys measured (**implemented**). |
| **D**oS | API | Brute-force probing (hill-climbing) | Per-user and per-IP rate limits, lockout and step-up (planned, phase 8). |
| **E**levation | Insider | Operator decrypts records | Split duties: KMS policy separate from DB admin; audit (organisational, documented). |

## Attacker classes

| Attacker | Capability | What GraphVeil can protect | What it cannot |
|---|---|---|---|
| Malicious client | Controls camera and input | Detects some presentation attacks; rate limits | Video injection without attestation; adversarial perturbations (not yet evaluated) |
| Compromised database | Reads and writes the store | Confidentiality and integrity of records | Availability (deleting records) |
| Stolen encryption key | $K_{enc}$ | Templates still protected by BTP | If $K_{btp}$ also leaks, irreversibility rests only on the BTP transform, which is **not** cryptographically proven |
| Replay attacker | Records past sessions | Nonce-bound challenge (planned) | — |
| Malicious insider | Admin access | Separation of KMS and DB; audit | Collusion of KMS and DB admins |
| Network attacker | MITM | TLS (deployment requirement) | Misconfigured TLS |
| Compromised app server | Full runtime access | Nothing during the compromise | Sees raw probes and $z$ in memory |

## Explicit non-claims

- Encryption does not make a template irreversible or unlinkable.
- BioHash and IoM are **not** proven one-way functions. Published cryptanalysis exists.
- Liveness signals reduce, but do not eliminate, presentation attacks. No signal proves physical presence.
