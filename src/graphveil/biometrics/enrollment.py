"""Enrollment, protected matching, revocation and expiry over an encrypted record store.

Only 1:1 operations keyed by a claimed (app_id, user_id) exist. There is intentionally no
API to enumerate or search templates.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from graphveil.biometrics.protection import TemplateProtector
from graphveil.cryptography.keys import KeyProvider, derive_btp_token
from graphveil.cryptography.records import EncryptedRecord, RecordCipher, RecordMetadata

log = logging.getLogger("graphveil.enrollment")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")  # no dots/slashes: no path traversal


class EnrollmentError(Exception):
    pass


class NotEnrolledError(EnrollmentError):
    pass


class ExpiredEnrollmentError(EnrollmentError):
    pass


@dataclass(frozen=True)
class Consent:
    """Evidence of explicit, voluntary consent captured by the UI before enrollment."""

    user_id: str
    policy_version: str
    granted_at: float
    purpose: str = "1:1 verification for this application only"


class RecordStore(Protocol):
    def get(self, app_id: str, user_id: str) -> EncryptedRecord | None: ...
    def put(self, record: EncryptedRecord) -> None: ...
    def delete(self, app_id: str, user_id: str) -> bool: ...
    def get_epoch(self, app_id: str, user_id: str) -> int: ...
    def set_epoch(self, app_id: str, user_id: str, epoch: int) -> None: ...


class InMemoryRecordStore:
    def __init__(self) -> None:
        self._r: dict[tuple[str, str], EncryptedRecord] = {}
        self._e: dict[tuple[str, str], int] = {}

    def get(self, app_id: str, user_id: str) -> EncryptedRecord | None:
        return self._r.get((app_id, user_id))

    def put(self, record: EncryptedRecord) -> None:
        self._r[(record.metadata.app_id, record.metadata.user_id)] = record

    def delete(self, app_id: str, user_id: str) -> bool:
        return self._r.pop((app_id, user_id), None) is not None

    def get_epoch(self, app_id: str, user_id: str) -> int:
        return self._e.get((app_id, user_id), 0)

    def set_epoch(self, app_id: str, user_id: str, epoch: int) -> None:
        self._e[(app_id, user_id)] = epoch


class JsonFileRecordStore:
    """One JSON file per (app, user). Contains ciphertext + authenticated metadata only."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, app_id: str, user_id: str, kind: str) -> Path:
        if not (_ID_RE.match(app_id) and _ID_RE.match(user_id)):
            raise EnrollmentError("invalid identifier")
        return self.root / app_id / f"{user_id}.{kind}.json"

    def get(self, app_id: str, user_id: str) -> EncryptedRecord | None:
        p = self._path(app_id, user_id, "record")
        return EncryptedRecord.from_json(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, record: EncryptedRecord) -> None:
        p = self._path(record.metadata.app_id, record.metadata.user_id, "record")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(record.to_json(), encoding="utf-8")
        tmp.replace(p)

    def delete(self, app_id: str, user_id: str) -> bool:
        p = self._path(app_id, user_id, "record")
        if p.exists():
            p.unlink()
            return True
        return False

    def get_epoch(self, app_id: str, user_id: str) -> int:
        p = self._path(app_id, user_id, "epoch")
        return int(json.loads(p.read_text(encoding="utf-8"))["epoch"]) if p.exists() else 0

    def set_epoch(self, app_id: str, user_id: str, epoch: int) -> None:
        p = self._path(app_id, user_id, "epoch")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"epoch": epoch}), encoding="utf-8")


@dataclass(frozen=True)
class MatchResult:
    """Similarity of a probe against the enrolled protected reference. No template data."""

    similarity: float
    protector: str
    btp_epoch: int


class EnrollmentService:
    def __init__(self, protector: TemplateProtector, keys: KeyProvider, store: RecordStore,
                 default_ttl_days: float = 365.0, allow_insecure_for_research: bool = False,
                 clock=time.time) -> None:  # type: ignore[no-untyped-def]
        if protector.insecure and not allow_insecure_for_research:
            raise EnrollmentError(f"protector '{protector.name}' is insecure and refused")
        self.protector, self.keys, self.store = protector, keys, store
        self.cipher = RecordCipher(keys)
        self.ttl = default_ttl_days * 86400
        self.clock = clock

    @staticmethod
    def _check_ids(app_id: str, user_id: str) -> None:
        if not (_ID_RE.match(app_id) and _ID_RE.match(user_id)):
            raise EnrollmentError("invalid identifier")

    def enroll(self, app_id: str, user_id: str, embedding: NDArray[np.float64], consent: Consent) -> RecordMetadata:
        self._check_ids(app_id, user_id)
        if consent.user_id != user_id:
            raise EnrollmentError("consent does not belong to this user")
        epoch = self.store.get_epoch(app_id, user_id)
        token = derive_btp_token(self.keys, app_id, user_id, epoch)
        template = self.protector.protect(embedding, token)
        now = self.clock()
        meta = RecordMetadata(record_id=str(uuid.uuid4()), user_id=user_id, app_id=app_id,
                              protector=self.protector.descriptor(), btp_epoch=epoch,
                              created_at=now, expires_at=now + self.ttl)
        record = self.cipher.seal(meta, self.protector.to_bytes(template))
        self.store.put(record)
        log.info("enrolled", extra={"app_id": app_id, "record_id": meta.record_id, "epoch": epoch})
        return record.metadata

    def match(self, app_id: str, user_id: str, embedding: NDArray[np.float64]) -> MatchResult:
        self._check_ids(app_id, user_id)
        record = self.store.get(app_id, user_id)
        if record is None:
            raise NotEnrolledError("no active enrollment")
        meta = record.metadata
        if self.clock() >= meta.expires_at:
            raise ExpiredEnrollmentError("enrollment expired; re-enrollment required")
        if meta.protector != self.protector.descriptor():
            raise EnrollmentError("record was created with a different protector configuration")
        ref = self.protector.from_bytes(self.cipher.open(record))
        token = derive_btp_token(self.keys, app_id, user_id, meta.btp_epoch)
        probe = self.protector.protect(embedding, token)
        return MatchResult(self.protector.compare(ref, probe), meta.protector, meta.btp_epoch)

    def revoke(self, app_id: str, user_id: str) -> int:
        """Delete the record and advance the epoch so future templates use a fresh token."""
        self._check_ids(app_id, user_id)
        self.store.delete(app_id, user_id)
        new_epoch = self.store.get_epoch(app_id, user_id) + 1
        self.store.set_epoch(app_id, user_id, new_epoch)
        log.info("revoked", extra={"app_id": app_id, "new_epoch": new_epoch})
        return new_epoch

    def rotate_encryption(self, app_id: str, user_id: str) -> RecordMetadata:
        record = self.store.get(app_id, user_id)
        if record is None:
            raise NotEnrolledError("no active enrollment")
        new = self.cipher.rotate(record)
        self.store.put(new)
        return new.metadata
