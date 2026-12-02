# Limitations (living document)

- No real-data experiments yet; all real-face metrics are NOT MEASURED.
- Synthetic landmarks are too separable (EER < 1%) and must not be used for accuracy claims.
- BioHash and IoM are not provably one-way; see the cryptanalysis cited in the literature review.
- Server-derived tokens: anyone holding the BTP root key can regenerate tokens.
- PAD evaluation per ISO/IEC 30107-3 covers capture-device attacks only; injection attacks are out of its scope.
- Dataset licences: CelebA-Spoof is non-commercial only; OULU-NPU, Replay-Attack and CASIA-FASD need signed EULAs. LFW, CFP-FP and AgeDB were collected from the web without explicit research consent; weigh this before use.
- Landmark graphs carry soft-biometric (age and sex) information, so they are biometric data under GDPR Art. 9.
- The live app's identity feature is landmark *geometry* (MediaPipe mesh, Procrustes-aligned to the canonical face). How well it separates real people is NOT MEASURED; expect it to be much weaker than CNN face embeddings. Do not rely on it.
- Liveness thresholds (3D parallax 0.025 IOD, blink ratios, challenge angles) are set from first principles and synthetic tests, not calibrated on PAD datasets.
- 3D parallax catches flat photos and screens that are tilted. It does not catch a replayed video of a real head turn; the random challenge order is the defence there.
- The texture cue is experimental and can only escalate a decision to STEP_UP.
- `LocalFileKeyProvider` keeps dev keys in a separate folder on the same machine. Anyone with access to that folder can decrypt the records. Production needs a KMS or HSM.
- Head-pose sign conventions depend on the canonical-model orientation. Run `selftest` first; use `--flip-yaw` or `--flip-pitch` if the challenges are reversed.
