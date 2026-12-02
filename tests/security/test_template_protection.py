"""Revocation, unlinkability, expiry, malformed input and protector-policy tests."""

import numpy as np
import pytest

from graphveil.biometrics.enrollment import (
    Consent,
    EnrollmentError,
    EnrollmentService,
    ExpiredEnrollmentError,
    InMemoryRecordStore,
    JsonFileRecordStore,
    NotEnrolledError,
)
from graphveil.biometrics.protection import BioHashProtector, IdentityProtector, IoMProtector
from graphveil.cryptography.keys import InMemoryKeyProvider
from graphveil.evaluation.metrics import eer
from graphveil.evaluation.unlinkability import d_sys

DIM = 128


def population(n_ids: int, n_samples: int, noise: float, seed: int = 0):
    """Generic synthetic embeddings: identity centre on the unit sphere + isotropic noise."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_ids, DIM))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    samples = centres[:, None, :] + rng.normal(scale=noise / np.sqrt(DIM), size=(n_ids, n_samples, DIM))
    return samples / np.linalg.norm(samples, axis=2, keepdims=True)


PROTECTORS = [lambda: BioHashProtector(DIM, 64), lambda: IoMProtector(DIM, 128, 8)]


def consent(u):
    return Consent(user_id=u, policy_version="v1", granted_at=0.0)


@pytest.mark.parametrize("make", PROTECTORS)
def test_genuine_beats_impostor_after_protection(make):
    p = make()
    emb = population(30, 3, noise=0.5)
    tok = {i: np.random.default_rng(i).bytes(32) for i in range(30)}
    gen = [p.compare(p.protect(emb[i, 0], tok[i]), p.protect(emb[i, k], tok[i])) for i in range(30) for k in (1, 2)]
    imp = [p.compare(p.protect(emb[i, 0], tok[i]), p.protect(emb[j, 1], tok[j]))
           for i in range(30) for j in range(30) if i != j][:300]
    assert np.mean(gen) > np.mean(imp) + 0.2
    assert eer(gen, imp)[0] < 0.1


@pytest.mark.parametrize("make", PROTECTORS)
def test_revocation_issues_unrelated_template(make):
    p = make()
    keys = InMemoryKeyProvider(test_seed=11)   # deterministic: no flaky outcomes
    svc = EnrollmentService(p, keys, InMemoryRecordStore())
    z = population(1, 2, 0.3)[0]
    svc.enroll("bank", "alice", z[0], consent("alice"))
    before = svc.match("bank", "alice", z[1]).similarity
    old_record = svc.store.get("bank", "alice")
    assert svc.revoke("bank", "alice") == 1
    with pytest.raises(NotEnrolledError):
        svc.match("bank", "alice", z[1])
    svc.enroll("bank", "alice", z[0], consent("alice"))
    new_ref = p.from_bytes(svc.cipher.open(svc.store.get("bank", "alice")))
    old_ref = p.from_bytes(svc.cipher.open(old_record))
    # the old (leaked) template no longer resembles the new one, yet the user still matches
    chance = 0.5 if isinstance(p, BioHashProtector) else 1 / p.m
    assert abs(p.compare(old_ref, new_ref) - chance) < 0.25
    # IoM and BioHash have different score scales; require "far above chance" for both
    assert svc.match("bank", "alice", z[1]).similarity > chance + 0.2 and before > chance + 0.2


def test_cross_application_unlinkability_biohash_vs_unprotected():
    emb = population(60, 2, noise=0.4, seed=3)
    rng = np.random.default_rng(9)
    tok_a = [rng.bytes(32) for _ in range(60)]
    tok_b = [rng.bytes(32) for _ in range(60)]
    bh, raw = BioHashProtector(DIM, 64), IdentityProtector(DIM)

    def scores(p):
        a = [p.protect(emb[i, 0], tok_a[i]) for i in range(60)]
        b = [p.protect(emb[i, 1], tok_b[i]) for i in range(60)]
        mated = [p.compare(a[i], b[i]) for i in range(60)]
        non = [p.compare(a[i], b[j]) for i in range(60) for j in range(60) if i != j][:1500]
        return mated, non

    d_protected = d_sys(*scores(bh))
    d_raw = d_sys(*scores(raw))
    assert d_raw > 0.9           # raw embeddings are trivially linkable across apps
    assert d_protected < 0.15    # per-app tokens make templates (nearly) unlinkable


def test_insecure_protector_refused():
    with pytest.raises(EnrollmentError):
        EnrollmentService(IdentityProtector(DIM), InMemoryKeyProvider(), InMemoryRecordStore())


def test_expired_enrollment():
    now = [1000.0]
    svc = EnrollmentService(BioHashProtector(DIM), InMemoryKeyProvider(), InMemoryRecordStore(),
                            default_ttl_days=1, clock=lambda: now[0])
    z = population(1, 1, 0.1)[0, 0]
    svc.enroll("bank", "bob", z, consent("bob"))
    now[0] += 2 * 86400
    with pytest.raises(ExpiredEnrollmentError):
        svc.match("bank", "bob", z)


@pytest.mark.parametrize("bad", [np.full(DIM, np.nan), np.zeros(DIM - 1), np.full(DIM, np.inf)])
def test_malformed_embeddings_rejected(bad):
    svc = EnrollmentService(BioHashProtector(DIM), InMemoryKeyProvider(), InMemoryRecordStore())
    with pytest.raises(ValueError):
        svc.enroll("bank", "carol", bad, consent("carol"))


@pytest.mark.parametrize("uid", ["../etc", "a/b", "", "x" * 65, ".hidden", "bob\x00"])
def test_identifier_validation_blocks_traversal(tmp_path, uid):
    svc = EnrollmentService(BioHashProtector(DIM), InMemoryKeyProvider(), JsonFileRecordStore(tmp_path))
    with pytest.raises(EnrollmentError):
        svc.enroll("bank", uid, np.ones(DIM), consent(uid))


def test_consent_must_match_user():
    svc = EnrollmentService(BioHashProtector(DIM), InMemoryKeyProvider(), InMemoryRecordStore())
    with pytest.raises(EnrollmentError):
        svc.enroll("bank", "dave", np.ones(DIM), consent("eve"))


def test_malformed_template_bytes_rejected():
    p = BioHashProtector(DIM, 64)
    with pytest.raises(ValueError):
        p.from_bytes(bytes([2] * 64))
    with pytest.raises(ValueError):
        IoMProtector(DIM, 16, 8).from_bytes(np.full(16, 9, np.uint16).tobytes())


def test_database_compromise_reveals_no_plain_template(tmp_path):
    """Attacker reads the store directory: only ciphertext + metadata, no template bits."""
    p = BioHashProtector(DIM, 64)
    keys = InMemoryKeyProvider()
    svc = EnrollmentService(p, keys, JsonFileRecordStore(tmp_path))
    z = population(1, 1, 0.1)[0, 0]
    svc.enroll("bank", "frank", z, consent("frank"))
    blob = b"".join(f.read_bytes() for f in tmp_path.rglob("*.json"))
    rec = svc.store.get("bank", "frank")
    plain = svc.cipher.open(rec)
    assert plain not in blob
    assert b"0.0" not in blob.split(b'"ciphertext"')[1][:200]  # ciphertext is opaque base64


def test_rotation_preserves_matching():
    p = BioHashProtector(DIM, 64)
    keys = InMemoryKeyProvider()
    svc = EnrollmentService(p, keys, InMemoryRecordStore())
    z = population(1, 2, 0.3)[0]
    svc.enroll("bank", "gina", z[0], consent("gina"))
    s1 = svc.match("bank", "gina", z[1]).similarity
    from graphveil.cryptography.keys import KeyPurpose

    keys.rotate(KeyPurpose.RECORD_ENCRYPTION)
    assert svc.rotate_encryption("bank", "gina").key_version == 2
    assert svc.match("bank", "gina", z[1]).similarity == s1


def test_match_result_contains_no_template_or_embedding():
    svc = EnrollmentService(BioHashProtector(DIM), InMemoryKeyProvider(), InMemoryRecordStore())
    z = population(1, 1, 0.1)[0, 0]
    svc.enroll("bank", "hal", z, consent("hal"))
    r = svc.match("bank", "hal", z)
    assert set(vars(r)) == {"similarity", "protector", "btp_epoch"}
