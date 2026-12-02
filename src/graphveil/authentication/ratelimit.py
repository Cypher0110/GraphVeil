"""Per-user attempt limiting with lockout, persisted so it survives app restarts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable


class LockedOutError(Exception):
    def __init__(self, seconds_left: float) -> None:
        super().__init__(f"too many failed attempts; try again in {int(seconds_left) + 1} s")
        self.seconds_left = seconds_left


class AttemptLimiter:
    def __init__(self, path: str | Path | None = None, max_failures: int = 5, window: float = 900.0,
                 lockout: float = 900.0, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path) if path else None
        self.max_failures, self.window, self.lockout, self.clock = max_failures, window, lockout, clock
        self._state: dict[str, dict[str, list[float] | float]] = {}
        if self.path and self.path.exists():
            self._state = json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._state), encoding="utf-8")

    def _key(self, app_id: str, user_id: str) -> str:
        return f"{app_id}/{user_id}"

    def check(self, app_id: str, user_id: str) -> None:
        st = self._state.get(self._key(app_id, user_id), {})
        until = float(st.get("locked_until", 0.0))  # type: ignore[arg-type]
        now = self.clock()
        if now < until:
            raise LockedOutError(until - now)

    def record(self, app_id: str, user_id: str, success: bool) -> None:
        k, now = self._key(app_id, user_id), self.clock()
        st = self._state.setdefault(k, {"failures": [], "locked_until": 0.0})
        if success:
            st["failures"] = []
        else:
            fails = [t for t in st["failures"] if now - t < self.window] + [now]  # type: ignore[union-attr]
            st["failures"] = fails
            if len(fails) >= self.max_failures:
                st["locked_until"], st["failures"] = now + self.lockout, []
        self._save()
