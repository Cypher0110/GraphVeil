"""Phase 3 quality checks, decision engine, rate limiting and the local key store."""

import numpy as np
import pytest

from graphveil.authentication.decision import DecisionConfig, Outcome, decide
from graphveil.authentication.ratelimit import AttemptLimiter, LockedOutError
from graphveil.capture.quality import assess_quality, laplacian_variance
from graphveil.cryptography.keys import KeyPurpose, LocalFileKeyProvider
from graphveil.cryptography.records import RecordCipher, RecordMetadata
from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.schemes import IBUG68
from graphveil.landmarks.synthetic import SyntheticFaceGenerator
from graphveil.liveness.pose import HeadPose
from graphveil.liveness.session import CaptureResult, LivenessReport


def _face_image(frame: LandmarkFrame, brightness=128, blur=0, size=(480, 640)):
    rng = np.random.default_rng(0)
    img = np.full((*size, 3), brightness, np.float64)
    x0, y0 = frame.points[:, :2].min(0).astype(int)
    x1, y1 = frame.points[:, :2].max(0).astype(int)
    img[y0:y1, x0:x1] += rng.normal(0, 25, size=(y1 - y0, x1 - x0, 1))
    for _ in range(blur):            # repeated box blur
        img[1:-1, 1:-1] = (img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:] + img[1:-1, 1:-1]) / 5
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def frame():
    gen = SyntheticFaceGenerator(dim=2)
    return gen.sample(gen.identity(0), np.random.default_rng(0), scale=120, translation=(320, 240))


FRONTAL = HeadPose(0, 0, 0, 0)


def test_quality_ok_on_good_frame(frame):
    q = assess_quality(frame, 1, IBUG68, FRONTAL, _face_image(frame))
    assert q.ok, q.reasons


def test_quality_rejects_blur_dark_and_multiple_faces(frame):
    assert "blurry" in assess_quality(frame, 1, IBUG68, FRONTAL, _face_image(frame, blur=12)).message
    assert "too dark" in assess_quality(frame, 1, IBUG68, FRONTAL, _face_image(frame, brightness=15)).message
    assert "more than one face" in assess_quality(frame, 2, IBUG68, FRONTAL, _face_image(frame)).message
    assert not assess_quality(None, 0, IBUG68, None).ok


def test_quality_pose_and_size(frame):
    assert "look straight" in assess_quality(frame, 1, IBUG68, HeadPose(30, 0, 0, 0)).message
    assert assess_quality(frame, 1, IBUG68, HeadPose(30, 0, 0, 0), require_frontal=False).ok
    gen = SyntheticFaceGenerator(dim=2)
    tiny = gen.sample(gen.identity(0), np.random.default_rng(0), scale=20)
    assert "closer" in assess_quality(tiny, 1, IBUG68, FRONTAL).message


def test_laplacian_variance_drops_with_blur():
    rng = np.random.default_rng(0)
    sharp = rng.uniform(0, 255, (64, 64))
    smooth = np.cumsum(np.cumsum(np.ones((64, 64)), 0), 1)
    assert laplacian_variance(sharp) > 100 * laplacian_variance(smooth)


def _capture(completed=True, parallax=0.95, blinks=1, failure=None, texture=0.1, rate=0.9):
    lv = LivenessReport(["turn_left", "blink", "look_up"], completed, [1.0, 0.5, 1.2], blinks,
                        0.1, parallax, texture, "n")
    return CaptureResult([], rate, lv, failure)


@pytest.mark.parametrize("cap,sim,expected,reason", [
    (_capture(), 0.95, Outcome.ACCEPT, "face_matches"),
    (_capture(), 0.75, Outcome.STEP_UP, "match_borderline"),
    (_capture(), 0.55, Outcome.REJECT, "face_does_not_match"),
    (_capture(parallax=0.02), 0.99, Outcome.REJECT, "presentation_attack_suspected"),
    (_capture(parallax=None), 0.99, Outcome.RETRY, "insufficient_head_motion"),
    (_capture(completed=False), 0.99, Outcome.RETRY, "challenge_incomplete"),
    (_capture(failure="timeout"), 0.99, Outcome.RETRY, "capture_failed"),
    (_capture(rate=0.05), 0.99, Outcome.RETRY, "capture_quality_low"),
    (_capture(), None, Outcome.REJECT, "no_enrollment"),
])
def test_decision_table(cap, sim, expected, reason):
    d = decide(cap, sim)
    assert d.outcome == expected and any(reason in r for r in d.reasons), d


def test_spoof_never_accepted_even_with_perfect_match():
    assert decide(_capture(parallax=0.0), 1.0).outcome == Outcome.REJECT


def test_uncalibrated_texture_can_only_escalate():
    cfg = DecisionConfig(texture_step_up_above=0.5)
    assert decide(_capture(texture=0.9), 0.99, cfg).outcome == Outcome.STEP_UP
    assert decide(_capture(texture=0.9), 0.55, cfg).outcome == Outcome.REJECT   # match still decides reject


def test_decision_exposes_no_template_or_embedding():
    d = decide(_capture(), 0.95)
    assert set(d.signals) <= {"similarity", "parallax_score", "blinks", "challenges"}


def test_rate_limit_lockout_and_persistence(tmp_path):
    now = [0.0]
    lim = AttemptLimiter(tmp_path / "a.json", max_failures=3, window=60, lockout=100, clock=lambda: now[0])
    for _ in range(3):
        lim.check("app", "u")
        lim.record("app", "u", success=False)
    with pytest.raises(LockedOutError):
        lim.check("app", "u")
    # survives restart
    lim2 = AttemptLimiter(tmp_path / "a.json", max_failures=3, window=60, lockout=100, clock=lambda: now[0])
    with pytest.raises(LockedOutError):
        lim2.check("app", "u")
    now[0] = 101
    lim2.check("app", "u")                   # lockout expired
    lim2.check("app", "other-user")          # per-user


def test_success_resets_failures(tmp_path):
    lim = AttemptLimiter(None, max_failures=2)
    lim.record("a", "u", False)
    lim.record("a", "u", True)
    lim.record("a", "u", False)
    lim.check("a", "u")


def test_local_file_keys_persist_and_rotate(tmp_path):
    kp = LocalFileKeyProvider(tmp_path / "keys")
    meta = RecordMetadata("r", "u", "app", "biohash:n=128:k=64", 0, 0.0, 1e12)
    rec = RecordCipher(kp).seal(meta, b"secret-template")
    kp2 = LocalFileKeyProvider(tmp_path / "keys")          # new process
    assert RecordCipher(kp2).open(rec) == b"secret-template"
    assert kp2.rotate(KeyPurpose.RECORD_ENCRYPTION) == 2
    assert RecordCipher(kp2).open(rec) == b"secret-template"   # old version still readable
    assert len(set((tmp_path / "keys").glob("record-enc.v*.key"))) == 2
