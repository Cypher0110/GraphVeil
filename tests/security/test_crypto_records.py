"""Defensive tests: authenticated encryption, key handling, rotation (module E)."""

import base64
import dataclasses
import json
import os

import pytest

from graphveil.cryptography.keys import (
    EnvKeyProvider,
    InMemoryKeyProvider,
    KeyPurpose,
    KeyUnavailableError,
    derive_btp_token,
    derive_key,
)
from graphveil.cryptography.records import EncryptedRecord, RecordCipher, RecordIntegrityError, RecordMetadata


@pytest.fixture
def keys():
    return InMemoryKeyProvider()


@pytest.fixture
def meta():
    return RecordMetadata(record_id="r1", user_id="alice", app_id="bank", protector="biohash:n=128:k=64",
                          btp_epoch=0, created_at=1.0, expires_at=2.0e9)


def _flip(b64: str, pos: int = 0) -> str:
    raw = bytearray(base64.b64decode(b64))
    raw[pos] ^= 0x01
    return base64.b64encode(bytes(raw)).decode()


def test_roundtrip(keys, meta):
    c = RecordCipher(keys)
    rec = c.seal(meta, b"template-bytes")
    assert c.open(rec) == b"template-bytes"
    assert rec.metadata.key_version == 1


def test_ciphertext_tampering_detected(keys, meta):
    c = RecordCipher(keys)
    rec = c.seal(meta, b"x" * 64)
    for pos in (0, 10, -1):
        bad = dataclasses.replace(rec, ciphertext_b64=_flip(rec.ciphertext_b64, pos))
        with pytest.raises(RecordIntegrityError):
            c.open(bad)


def test_invalid_tag_and_nonce_detected(keys, meta):
    c = RecordCipher(keys)
    rec = c.seal(meta, b"payload")
    with pytest.raises(RecordIntegrityError):
        c.open(dataclasses.replace(rec, nonce_b64=_flip(rec.nonce_b64)))
    with pytest.raises(RecordIntegrityError):
        c.open(dataclasses.replace(rec, nonce_b64=base64.b64encode(b"short").decode()))
    with pytest.raises(RecordIntegrityError):
        c.open(dataclasses.replace(rec, ciphertext_b64="!!notbase64!!"))


@pytest.mark.parametrize("field,value", [
    ("user_id", "mallory"),            # record swap between users
    ("app_id", "other-app"),           # cross-app reuse
    ("expires_at", 9.9e12),            # expiry extension
    ("protector", "identity:n=128"),   # protector downgrade
    ("btp_epoch", 5),                  # epoch rollback/forward
    ("record_id", "r2"),
])
def test_metadata_tampering_detected(keys, meta, field, value):
    c = RecordCipher(keys)
    rec = c.seal(meta, b"payload")
    tampered = dataclasses.replace(rec, metadata=dataclasses.replace(rec.metadata, **{field: value}))
    with pytest.raises(RecordIntegrityError):
        c.open(tampered)


def test_wrong_key_rejected(meta):
    rec = RecordCipher(InMemoryKeyProvider()).seal(meta, b"payload")
    with pytest.raises(RecordIntegrityError):
        RecordCipher(InMemoryKeyProvider()).open(rec)


def test_nonces_unique(keys, meta):
    c = RecordCipher(keys)
    nonces = {c.seal(meta, b"p").nonce_b64 for _ in range(2000)}
    assert len(nonces) == 2000


def test_key_rotation_and_retirement(keys, meta):
    c = RecordCipher(keys)
    old = c.seal(meta, b"payload")
    keys.rotate(KeyPurpose.RECORD_ENCRYPTION)
    new = c.rotate(old)
    assert new.metadata.key_version == 2 and c.open(new) == b"payload"
    keys.retire(KeyPurpose.RECORD_ENCRYPTION, 1)
    with pytest.raises((RecordIntegrityError, KeyUnavailableError)):
        c.open(old)
    with pytest.raises(KeyUnavailableError):
        keys.retire(KeyPurpose.RECORD_ENCRYPTION, 2)


def test_serialised_record_contains_no_key_material(keys, meta):
    c = RecordCipher(keys)
    rec = c.seal(meta, b"payload")
    blob = rec.to_json()
    root = keys.root_key(KeyPurpose.RECORD_ENCRYPTION, 1)
    derived = derive_key(root, KeyPurpose.RECORD_ENCRYPTION, 1, {"app": "bank"})
    for secret in (root, derived):
        assert base64.b64encode(secret).decode() not in blob and secret.hex() not in blob
    assert EncryptedRecord.from_json(blob) == rec


def test_purpose_and_context_separation(keys):
    root = os.urandom(32)
    k1 = derive_key(root, KeyPurpose.RECORD_ENCRYPTION, 1, {"app": "a"})
    assert k1 != derive_key(root, KeyPurpose.BTP_TOKEN, 1, {"app": "a"})
    assert k1 != derive_key(root, KeyPurpose.RECORD_ENCRYPTION, 1, {"app": "b"})
    assert k1 != derive_key(root, KeyPurpose.RECORD_ENCRYPTION, 2, {"app": "a"})
    t = derive_btp_token(keys, "a", "u", 0)
    assert t != derive_btp_token(keys, "b", "u", 0) != derive_btp_token(keys, "a", "u", 1)


def test_env_provider_requires_explicit_keys():
    with pytest.raises(KeyUnavailableError):
        EnvKeyProvider({}).active_version(KeyPurpose.RECORD_ENCRYPTION)
    env = {"GRAPHVEIL_KEY_RECORD_ENC_ACTIVE": "1", "GRAPHVEIL_KEY_RECORD_ENC_V1": base64.b64encode(b"short").decode()}
    with pytest.raises(KeyUnavailableError):
        EnvKeyProvider(env).root_key(KeyPurpose.RECORD_ENCRYPTION, 1)
    env["GRAPHVEIL_KEY_RECORD_ENC_V1"] = base64.b64encode(os.urandom(32)).decode()
    assert len(EnvKeyProvider(env).root_key(KeyPurpose.RECORD_ENCRYPTION, 1)) == 32


def test_short_root_key_rejected():
    with pytest.raises(KeyUnavailableError):
        derive_key(b"0" * 16, KeyPurpose.BTP_TOKEN, 1, {})


def test_no_hardcoded_keys_in_source():
    """Crude guard: no base64 blobs of 32+ bytes assigned to *key* names in the package source."""
    import pathlib
    import re

    pat = re.compile(r"(?i)key\w*\s*=\s*[\"'][A-Za-z0-9+/]{43,}={0,2}[\"']")
    src = pathlib.Path(__file__).resolve().parents[2] / "src"
    offenders = [str(p) for p in src.rglob("*.py") if pat.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_record_json_is_stable(keys, meta):
    rec = RecordCipher(keys).seal(meta, b"p")
    d = json.loads(rec.to_json())
    assert set(d) == {"metadata", "nonce", "ciphertext"}
