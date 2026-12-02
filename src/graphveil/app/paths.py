"""Where the app keeps models, keys, records and the audit log (never inside the repository)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

MODEL_URLS = {
    # Official link from Google's Face Landmarker page (Models section).
    "face_landmarker.task": "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
    # MediaPipe canonical face model (468 vertices, same topology as the face mesh).
    "canonical_face_model.obj": "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/"
                                "mediapipe/modules/face_geometry/data/canonical_face_model.obj",
}


def default_data_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "GraphVeil"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "graphveil"


@dataclass(frozen=True)
class AppPaths:
    root: Path

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def keys(self) -> Path:
        return self.root / "keys"          # separate directory from the records

    @property
    def records(self) -> Path:
        return self.root / "records"

    @property
    def attempts(self) -> Path:
        return self.root / "attempts.json"

    @property
    def camera_calibration(self) -> Path:
        return self.root / "camera.json"

    @property
    def audit(self) -> Path:
        return self.root / "security_events.jsonl"

    def model(self, name: str) -> Path:
        return self.models / name
