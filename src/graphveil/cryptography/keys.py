"""Key management interface and HKDF context-separated key derivation.

Rules enforced here:
* Root keys come only from a KeyProvider (environment/KMS); never hard-coded, never stored
  alongside records.
* Each purpose (record encryption, BTP token derivation) has its *own* root key, so the
  compromise of one does not reveal the other.
* Derived keys are bound to (purpose, version, context) via HKDF-SHA256 `info`.
"""

from __future__ import annotations

import base64
import json
import os
from enum import Enum
from typing import Mapping, Protocol

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

HKDF_SALT = b"graphveil/v1/hkdf-salt"
KEY_BYTES = 32


class KeyPurpose(str, Enum):
    RECORD_ENCRYPTION = "record-enc"
    BTP_TOKEN = "btp-token"


class KeyUnavailableError(Exception):
    """Raised when a key is missing, malformed or retired."""


class KeyProvider(Protocol):
    def active_version(self, purpose: KeyPurpose) -> int: ...

    def root_key(self, purpose: KeyPurpose, version: int) -> bytes: ...


def _canonical(context: Mapping[str, object]) -> bytes:
    return json.dumps(dict(context), sort_keys=True, separators=(",", ":")).encode()


def derive_key(root: bytes, purpose: KeyPurpose, version: int, context: Mapping[str, object],
               length: int = KEY_BYTES) -> bytes:
    """HKDF-SHA256(root, salt=HKDF_SALT, info='graphveil/v1/<purpose>/v<version>|<canonical context>')."""
    if len(root) < KEY_BYTES:
        raise KeyUnavailableError("root key must be at least 256 bits")
    info = f"graphveil/v1/{purpose.value}/v{version}|".encode() + _canonical(context)
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=HKDF_SALT, info=info).derive(root)


class EnvKeyProvider:
    """Reads base64 root keys from environment variables.

    GRAPHVEIL_KEY_<PURPOSE>_V<n>   e.g. GRAPHVEIL_KEY_RECORD_ENC_V1
    GRAPHVEIL_KEY_<PURPOSE>_ACTIVE e.g. GRAPHVEIL_KEY_RECORD_ENC_ACTIVE=1

    Suitable for development. In production, implement KeyProvider over a KMS/HSM.
    """

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._env = os.environ if environ is None else environ

    @staticmethod
    def _prefix(purpose: KeyPurpose) -> str:
        return "GRAPHVEIL_KEY_" + purpose.value.upper().replace("-", "_")

    def active_version(self, purpose: KeyPurpose) -> int:
        raw = self._env.get(self._prefix(purpose) + "_ACTIVE")
        if raw is None or not raw.isdigit():
            raise KeyUnavailableError(f"{self._prefix(purpose)}_ACTIVE is not set")
        return int(raw)

    def root_key(self, purpose: KeyPurpose, version: int) -> bytes:
        name = f"{self._prefix(purpose)}_V{version}"
        raw = self._env.get(name)
        if not raw:
            raise KeyUnavailableError(f"{name} is not set")
        try:
            key = base64.b64decode(raw, validate=True)
        except ValueError as exc:
            raise KeyUnavailableError(f"{name} is not valid base64") from exc
        if len(key) < KEY_BYTES:
            raise KeyUnavailableError(f"{name} must decode to at least {KEY_BYTES} bytes")
        return key


class InMemoryKeyProvider:
    """Random in-process keys for tests and the offline demo. Keys vanish with the process.

    `test_seed` makes keys deterministic (reproducible tests ONLY - never use it for real data).
    """

    def __init__(self, test_seed: int | None = None) -> None:
        self._keys: dict[tuple[KeyPurpose, int], bytes] = {}
        self._active: dict[KeyPurpose, int] = {}
        self._seed = test_seed
        for p in KeyPurpose:
            self.rotate(p)

    def rotate(self, purpose: KeyPurpose) -> int:
        v = self._active.get(purpose, 0) + 1
        if self._seed is None:
            key = os.urandom(KEY_BYTES)
        else:
            import hashlib

            key = hashlib.sha256(f"graphveil-test-seed|{self._seed}|{purpose.value}|{v}".encode()).digest()
        self._keys[(purpose, v)] = key
        self._active[purpose] = v
        return v

    def retire(self, purpose: KeyPurpose, version: int) -> None:
        if version == self._active[purpose]:
            raise KeyUnavailableError("cannot retire the active key version")
        self._keys.pop((purpose, version), None)

    def active_version(self, purpose: KeyPurpose) -> int:
        return self._active[purpose]

    def root_key(self, purpose: KeyPurpose, version: int) -> bytes:
        try:
            return self._keys[(purpose, version)]
        except KeyError as exc:
            raise KeyUnavailableError(f"key {purpose.value} v{version} unavailable (retired?)") from exc


def derive_btp_token(provider: KeyProvider, app_id: str, user_id: str, epoch: int) -> bytes:
    """Per-(app, user, epoch) token seeding the cancelable transform.

    Distinct apps → unrelated tokens (unlinkability); new epoch → new token (revocation).
    Caveat: anyone holding the BTP root key can regenerate tokens (stolen-token scenario).
    """
    v = provider.active_version(KeyPurpose.BTP_TOKEN)
    root = provider.root_key(KeyPurpose.BTP_TOKEN, v)
    return derive_key(root, KeyPurpose.BTP_TOKEN, v, {"app": app_id, "user": user_id, "epoch": epoch})


def generate_root_key_b64() -> str:
    """Helper for operators: a fresh base64 256-bit root key (for .env in development)."""
    return base64.b64encode(os.urandom(KEY_BYTES)).decode()


class LocalFileKeyProvider:
    """DEVELOPMENT key store: random root keys in files under `key_dir`, created on first use.

    Keeps keys out of the repository and in a different directory from the records, so the
    demo survives restarts. It is NOT a substitute for a KMS/HSM: anyone with read access to
    `key_dir` can decrypt the records. Production deployments must implement KeyProvider
    over a real key-management service.
    """

    def __init__(self, key_dir: str | os.PathLike[str]) -> None:
        from pathlib import Path

        self.dir = Path(key_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        self._active_path = self.dir / "active.json"
        if not self._active_path.exists():
            for p in KeyPurpose:
                self._write_key(p, 1)
            self._save_active({p.value: 1 for p in KeyPurpose})

    def _key_path(self, purpose: KeyPurpose, version: int):  # type: ignore[no-untyped-def]
        return self.dir / f"{purpose.value}.v{version}.key"

    def _write_key(self, purpose: KeyPurpose, version: int) -> None:
        path = self._key_path(purpose, version)
        if path.exists():
            raise KeyUnavailableError(f"refusing to overwrite existing key {path.name}")
        path.write_text(base64.b64encode(os.urandom(KEY_BYTES)).decode(), encoding="ascii")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _load_active(self) -> dict[str, int]:
        return json.loads(self._active_path.read_text(encoding="utf-8"))

    def _save_active(self, active: dict[str, int]) -> None:
        self._active_path.write_text(json.dumps(active), encoding="utf-8")

    def active_version(self, purpose: KeyPurpose) -> int:
        return int(self._load_active()[purpose.value])

    def root_key(self, purpose: KeyPurpose, version: int) -> bytes:
        path = self._key_path(purpose, version)
        if not path.exists():
            raise KeyUnavailableError(f"key {purpose.value} v{version} unavailable")
        key = base64.b64decode(path.read_text(encoding="ascii"), validate=True)
        if len(key) < KEY_BYTES:
            raise KeyUnavailableError("stored key too short")
        return key

    def rotate(self, purpose: KeyPurpose) -> int:
        active = self._load_active()
        v = int(active[purpose.value]) + 1
        self._write_key(purpose, v)
        active[purpose.value] = v
        self._save_active(active)
        return v
