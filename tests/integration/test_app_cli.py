"""End-to-end test of the live app (enroll / verify / revoke / history) with a fake camera and a
fake MediaPipe landmarker that emits 478-point frames in MediaPipe's image convention.

Assumption under test: MediaPipe's canonical face model uses object space (x right, y up,
z toward the viewer). The real files are only available on a machine that ran `setup`.
"""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

from graphveil.app import cli  # noqa: E402
from graphveil.landmarks.base import LandmarkFrame  # noqa: E402
from graphveil.landmarks.synthetic import rotation_matrix  # noqa: E402
from graphveil.liveness.challenge import Challenge  # noqa: E402

N_MESH = 468


def pseudo_canonical(seed=0):
    """Face-like 3D point cloud (front of an ellipsoid) with eye corners where MediaPipe has them."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, N_MESH)
    v = rng.uniform(-1.2, 1.2, N_MESH)
    z = 0.6 * np.sqrt(np.clip(1 - u**2 / 1.2 - v**2 / 2.0, 0, None))
    pts = np.column_stack([u, v, z])
    pts[1] = [0, -0.1, 1.0]                         # nose tip sticks out
    pts[33], pts[263] = [-0.45, 0.35, 0.4], [0.45, 0.35, 0.4]          # outer eye corners
    pts[133], pts[362] = [-0.15, 0.35, 0.45], [0.15, 0.35, 0.45]       # inner eye corners
    return pts


CANON = pseudo_canonical()


def person(identity: int):
    rng = np.random.default_rng(1000 + identity)
    bumps = np.zeros_like(CANON)
    for _ in range(6):
        c = CANON[rng.integers(N_MESH)]
        w = np.exp(-np.sum((CANON - c) ** 2, axis=1) / 0.3)
        bumps += w[:, None] * rng.normal(scale=0.06, size=3)
    return CANON + bumps


def to_mediapipe_frame(shape3d, yaw, pitch, t, rng, flat=False, mirrored=False):
    s = shape3d.copy()
    if flat:
        s[:, 2] = 0.0
    obj = s @ rotation_matrix(yaw, pitch, 0).T
    obj = np.vstack([obj, obj[[33] * 5 + [263] * 5]])          # 10 iris points
    px = np.column_stack([640 + 300 * obj[:, 0], 360 - 300 * obj[:, 1], -300 * obj[:, 2]])
    px[:, :2] += rng.normal(scale=0.5, size=(len(px), 2))
    return LandmarkFrame(px, timestamp=t)


def script(challenges):
    poses = [(0.0, 0.0)] * 30
    targets = {Challenge.TURN_LEFT: (25, 0), Challenge.TURN_RIGHT: (-25, 0),
               Challenge.LOOK_UP: (0, -18), Challenge.LOOK_DOWN: (0, 18)}
    for c in challenges:
        y, p = targets[c]
        poses += [(y * k / 10, p * k / 10) for k in range(11)] + [(y, p)] * 15
        poses += [(y * k / 10, p * k / 10) for k in range(10, -1, -1)] + [(0, 0)] * 10
    return poses + [(0, 0)] * 30


class World:
    identity = 1
    flat = False
    mirrored = False
    challenges = [Challenge.TURN_LEFT, Challenge.TURN_RIGHT]
    poses = None                                   # explicit pose script (calibration tests)


CALIBRATION_SCRIPT = ([(0.0, 0.0)] * 60 + [(25.0, 0.0)] * 120        # rest 2 s, turn LEFT
                      + [(0.0, 0.0)] * 60 + [(0.0, -18.0)] * 120)     # rest 2 s, chin UP


class FakeLandmarker:
    def __init__(self, model_path, max_faces=2):
        self.poses = World.poses or script(World.challenges)
        self.k = 0
        self.rng = np.random.default_rng(World.identity)
        self.shape = person(World.identity)

    def detect(self, img, t):
        y, p = self.poses[min(self.k, len(self.poses) - 1)]
        self.k += 1
        # A mirroring webcam driver: the detector still labels landmarks by how the face LOOKS,
        # so the visible effect is that a turn to the user's left appears as a turn to the right.
        if World.mirrored:
            y = -y
        return to_mediapipe_frame(self.shape, y, p, t, self.rng, World.flat), 1


class FakeCamera:
    def __init__(self, index=0, *a, **k):
        rng = np.random.default_rng(0)
        self.img = np.clip(rng.normal(128, 30, (720, 1280, 3)), 0, 255).astype(np.uint8)

    def frames(self):
        for k in range(2000):
            yield k / 30.0, self.img

    def __enter__(self):
        return self

    def __exit__(self, *e):
        pass


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "face_landmarker.task").write_bytes(b"fake")
    (models / "canonical_face_model.obj").write_text(
        "\n".join(f"v {x} {y} {z}" for x, y, z in CANON) + "\nvt 0 0\n", encoding="utf-8")
    import graphveil.capture.camera as cam_mod
    import graphveil.landmarks.mediapipe_adapter as mp_mod
    import graphveil.liveness.session as sess_mod

    monkeypatch.setattr(mp_mod, "MediaPipeFaceLandmarker", FakeLandmarker)
    monkeypatch.setattr(cam_mod, "Camera", FakeCamera)
    monkeypatch.setattr(sess_mod, "generate_challenges", lambda n, b: list(World.challenges))
    for name in ("namedWindow", "imshow", "destroyWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    # Fixed dev keys so BioHash projections (and hence scores) are identical on every run.
    # With random keys a synthetic impostor lands in the STEP_UP band ~7% of the time.
    import base64
    import hashlib

    keys = tmp_path / "keys"
    keys.mkdir()
    for purpose in ("record-enc", "btp-token"):
        k = hashlib.sha256(f"app-cli-test|{purpose}".encode()).digest()
        (keys / f"{purpose}.v1.key").write_text(base64.b64encode(k).decode(), encoding="ascii")
    (keys / "active.json").write_text(json.dumps({"record-enc": 1, "btp-token": 1}), encoding="utf-8")
    (tmp_path / "camera.json").write_text(json.dumps({"yaw_sign": 1.0, "pitch_sign": 1.0}), encoding="utf-8")
    World.identity, World.flat, World.mirrored, World.poses = 1, False, False, None
    return tmp_path


def run(env, *argv):
    return cli.main(["--data-dir", str(env), *argv])


def test_enroll_verify_impostor_spoof_revoke(app_env, capsys):
    assert run(app_env, "enroll", "--user", "alice", "--yes") == 0
    assert "ENROLLED" in capsys.readouterr().out

    assert run(app_env, "verify", "--user", "alice") == 0             # genuine -> ACCEPT
    assert "ACCEPT" in capsys.readouterr().out

    World.identity = 2                                                # someone else, live
    assert run(app_env, "verify", "--user", "alice") == 4
    assert "face_does_not_match" in capsys.readouterr().out

    World.identity, World.flat = 1, True                              # alice's photo, tilted
    assert run(app_env, "verify", "--user", "alice") == 4
    out = capsys.readouterr().out
    assert "ACCEPT" not in out and ("challenge" in out or "presentation_attack_suspected" in out)

    World.flat = False
    assert run(app_env, "revoke", "--user", "alice") == 0
    assert run(app_env, "verify", "--user", "alice") == 4             # revoked -> no enrollment
    assert "no_enrollment" in capsys.readouterr().out

    assert run(app_env, "history") == 0
    out = capsys.readouterr().out
    assert "chain intact: True" in out and "enrolled" in out and "revoked" in out


def test_photo_cannot_enroll(app_env, capsys):
    World.flat = True
    assert run(app_env, "enroll", "--user", "bob", "--yes") == 2
    assert "ENROLLMENT REFUSED" in capsys.readouterr().out


def test_lockout_after_repeated_rejections(app_env, capsys):
    run(app_env, "enroll", "--user", "carol", "--yes")
    World.identity = 3
    for _ in range(5):
        run(app_env, "verify", "--user", "carol")
    assert run(app_env, "verify", "--user", "carol") == 3
    assert "Locked" in capsys.readouterr().out


def test_nothing_sensitive_written_to_disk(app_env):
    run(app_env, "enroll", "--user", "dave", "--yes")
    files = [p for p in app_env.rglob("*") if p.is_file()]
    assert not [p for p in files if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".avi", ".mp4", ".npz")]
    rec = json.loads(next((app_env / "records").rglob("dave.record.json")).read_text(encoding="utf-8"))
    assert set(rec) == {"metadata", "nonce", "ciphertext"}
    for line in (app_env / "security_events.jsonl").read_text(encoding="utf-8").splitlines():
        assert not {"embedding", "template", "landmarks"} & set(json.loads(line))
    # keys live in a different folder from records
    assert (app_env / "keys").is_dir() and not list((app_env / "records").rglob("*.key"))


def test_source_never_writes_frames():
    import pathlib

    src = pathlib.Path(cli.__file__).resolve().parents[1]
    for p in src.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "imwrite" not in text and "VideoWriter" not in text, p


def test_photo_attempts_count_toward_lockout(app_env, capsys):
    run(app_env, "enroll", "--user", "erin", "--yes")
    World.flat = True
    for _ in range(5):
        run(app_env, "verify", "--user", "erin")
    World.flat = False
    assert run(app_env, "verify", "--user", "erin") == 3          # locked even for the real user
    assert "Locked" in capsys.readouterr().out


def test_calibration_detects_normal_and_mirrored_camera(app_env, capsys):
    (app_env / "camera.json").unlink()
    World.poses = CALIBRATION_SCRIPT
    assert run(app_env, "calibrate") == 0
    assert json.loads((app_env / "camera.json").read_text(encoding="utf-8"))["yaw_sign"] == 1.0
    World.mirrored = True
    assert run(app_env, "calibrate") == 0
    cal = json.loads((app_env / "camera.json").read_text(encoding="utf-8"))
    assert cal["yaw_sign"] == -1.0 and cal["pitch_sign"] == 1.0
    assert "MIRRORED" in capsys.readouterr().out


def test_mirrored_camera_works_after_calibration(app_env, capsys):
    World.mirrored = True
    (app_env / "camera.json").write_text(json.dumps({"yaw_sign": -1.0, "pitch_sign": 1.0}), encoding="utf-8")
    assert run(app_env, "enroll", "--user", "mia", "--yes") == 0
    assert run(app_env, "verify", "--user", "mia") == 0
    assert "ACCEPT" in capsys.readouterr().out
    # without calibration the left/right challenges would be reversed and fail
    (app_env / "camera.json").write_text(json.dumps({"yaw_sign": 1.0, "pitch_sign": 1.0}), encoding="utf-8")
    assert run(app_env, "verify", "--user", "mia") == 4
    assert "challenge" in capsys.readouterr().out


def test_consent_is_case_insensitive_and_declining_keeps_old_enrollment(app_env, monkeypatch, capsys):
    assert run(app_env, "enroll", "--user", "zoe", "--yes") == 0
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    assert run(app_env, "enroll", "--user", "zoe", "--replace") == 1          # declined
    assert run(app_env, "verify", "--user", "zoe") == 0                       # old enrollment intact
    monkeypatch.setattr("builtins.input", lambda *_: "yes")                   # lowercase accepted
    assert run(app_env, "enroll", "--user", "zoe", "--replace") == 0
