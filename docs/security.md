# Security

See research/threat_model.md for the STRIDE analysis. Implemented controls: AES-256-GCM with metadata AAD; HKDF-SHA256 per-purpose and per-app keys; separate root keys for record encryption and BTP tokens; key rotation and retirement; insecure protectors refused; strict ID validation; expiry; revocation epochs.
Tests live in tests/security. Report vulnerabilities privately to the maintainers; do not open public issues.
