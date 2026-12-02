"""AES-256-GCM authenticated encryption of protected-template records.

The metadata is not secret but is *authenticated* as AAD, so tampering with user_id,
app_id, expiry, protector or key version makes decryption fail.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import asdict, dataclass, replace

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from graphveil.cryptography.keys import KeyPurpose, KeyProvider, derive_key

RECORD_SCHEMA_VERSION = 1
NONCE_BYTES = 12


class RecordIntegrityError(Exception):
    """Authentication failed: wrong key, tampered ciphertext or tampered metadata."""


@dataclass(frozen=True)
class RecordMetadata:
    record_id: str
    user_id: str
    app_id: str
    protector: str          # e.g. "biohash:k=64"
    btp_epoch: int
    created_at: float
    expires_at: float
    key_version: int = 0    # filled in by RecordCipher.seal
    schema_version: int = RECORD_SCHEMA_VERSION

    def aad(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class EncryptedRecord:
    metadata: RecordMetadata
    nonce_b64: str
    ciphertext_b64: str

    def to_json(self) -> str:
        return json.dumps({"metadata": asdict(self.metadata), "nonce": self.nonce_b64,
                           "ciphertext": self.ciphertext_b64}, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "EncryptedRecord":
        d = json.loads(raw)
        return cls(RecordMetadata(**d["metadata"]), d["nonce"], d["ciphertext"])


class RecordCipher:
    """Seals and opens records with per-app keys derived from the record-encryption root key."""

    def __init__(self, keys: KeyProvider) -> None:
        self._keys = keys

    def _key(self, app_id: str, version: int) -> bytes:
        root = self._keys.root_key(KeyPurpose.RECORD_ENCRYPTION, version)
        return derive_key(root, KeyPurpose.RECORD_ENCRYPTION, version, {"app": app_id})

    def seal(self, metadata: RecordMetadata, plaintext: bytes) -> EncryptedRecord:
        version = self._keys.active_version(KeyPurpose.RECORD_ENCRYPTION)
        meta = replace(metadata, key_version=version)
        nonce = os.urandom(NONCE_BYTES)
        ct = AESGCM(self._key(meta.app_id, version)).encrypt(nonce, plaintext, meta.aad())
        return EncryptedRecord(meta, base64.b64encode(nonce).decode(), base64.b64encode(ct).decode())

    def open(self, record: EncryptedRecord) -> bytes:
        meta = record.metadata
        if meta.schema_version != RECORD_SCHEMA_VERSION:
            raise RecordIntegrityError("unsupported record schema")
        try:
            nonce = base64.b64decode(record.nonce_b64, validate=True)
            ct = base64.b64decode(record.ciphertext_b64, validate=True)
            if len(nonce) != NONCE_BYTES:
                raise RecordIntegrityError("bad nonce length")
            return AESGCM(self._key(meta.app_id, meta.key_version)).decrypt(nonce, ct, meta.aad())
        except (InvalidTag, ValueError) as exc:
            raise RecordIntegrityError("record authentication failed") from exc

    def rotate(self, record: EncryptedRecord) -> EncryptedRecord:
        """Re-encrypt under the currently active key version (fresh nonce)."""
        return self.seal(record.metadata, self.open(record))
