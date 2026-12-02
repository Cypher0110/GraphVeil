"""Security event history: append-only JSON lines, hash-chained, with no biometric data."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class AuditLog:
    FORBIDDEN_KEYS = {"embedding", "template", "key", "landmarks", "image", "points"}

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.exists():
            return "0" * 64
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        return json.loads(lines[-1])["hash"] if lines else "0" * 64

    def append(self, event: str, **fields: object) -> dict[str, object]:
        bad = self.FORBIDDEN_KEYS & set(fields)
        if bad:
            raise ValueError(f"refusing to log sensitive fields: {sorted(bad)}")
        entry: dict[str, object] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields,
                                    "prev": self._last_hash()}
        entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def entries(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for e in self.entries():
            body = {k: v for k, v in e.items() if k != "hash"}
            if e.get("prev") != prev or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != e["hash"]:
                return False
            prev = str(e["hash"])
        return True
