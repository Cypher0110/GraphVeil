"""Phase 6 unit tests: head pose, blink, challenges, parallax PAD, texture."""

import secrets

import numpy as np
import pytest

from graphveil.landmarks.schemes import IBUG68
from graphveil.landmarks.synthetic import SyntheticFaceGenerator, reference_shape_68, rotation_matrix
from graphveil.liveness.blink import BlinkDetector, eye_aspect_ratio, mean_ear
from graphveil.liveness.challenge import Challenge, ChallengeTracker, generate_challenges
from graphveil.liveness.parallax import ParallaxAnalyzer, fit_homography, homography_residual
from graphveil.liveness.pose import HeadPoseEstimator, euler_from_rotation
from graphveil.liveness.texture import high_frequency_ratio


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (25, 0, 0), (-20, 10, 5), (10, -15, -8)])
def test_euler_roundtrip(yaw, pitch, roll):
    assert np.allclose(euler_from_rotation(rotation_matrix(yaw, pitch, roll)), (yaw, pitch, roll), atol=1e-9)


@pytest.mark.parametrize("yaw,pitch", [(20, 0), (-25, 5), (5, -15), (0, 12)])
def test_head_pose_relative_to_own_neutral(yaw, pitch):
    # A person's face differs from the reference, biasing absolute angles by a few degrees;
    # challenges use pose *changes* from the person's own neutral pose, where the bias cancels.
    gen = SyntheticFaceGenerator(dim=3)
    est = HeadPoseEstimator(reference_shape_68())
    ident = gen.identity(4)
    p0 = est.estimate(IBUG68.object_space(gen.sample(ident, np.random.default_rng(0), noise=0.002).points))
    p1 = est.estimate(IBUG68.object_space(
        gen.sample(ident, np.random.default_rng(1), yaw=yaw, pitch=pitch, noise=0.002).points))
    # measured: pure turns are within 0.3 deg; combined yaw+pitch on strongly non-average faces
    # shows up to ~2-4 deg crosstalk (well below the 10-15 deg challenge thresholds)
    assert abs((p1.yaw - p0.yaw) - yaw) < 3.0 and abs((p1.pitch - p0.pitch) - pitch) < 4.5


def test_head_pose_handles_mirrored_depth():
    gen = SyntheticFaceGenerator(dim=3, identity_scale=0.02)
    f = gen.sample(gen.identity(1), np.random.default_rng(0), yaw=20, noise=0.002)
    mirrored = IBUG68.object_space(f.points) * np.array([1, 1, -1])
    pose = HeadPoseEstimator(reference_shape_68()).estimate(mirrored)
    assert abs(abs(pose.yaw) - 20) < 3


def test_ear_open_vs_closed():
    gen = SyntheticFaceGenerator(dim=2)
    rng = np.random.default_rng(0)
    open_ = gen.sample(gen.identity(0), rng, noise=0)
    closed = gen.sample(gen.identity(0), rng, noise=0, eye_closure=1.0)
    assert mean_ear(open_.points, IBUG68) > 0.2
    assert mean_ear(closed.points, IBUG68) < 0.3 * mean_ear(open_.points, IBUG68)
    assert eye_aspect_ratio(open_.points, IBUG68.left_eye) == pytest.approx(
        eye_aspect_ratio(open_.points, IBUG68.right_eye), rel=0.5)


def test_blink_detector_counts_blinks_and_ignores_long_closure():
    d = BlinkDetector()
    t, events = 0.0, []
    seq = [0.3] * 20 + [0.3, 0.15, 0.05, 0.05, 0.15, 0.3] + [0.3] * 10 + [0.05] * 60 + [0.3] * 10
    for ear in seq:
        t += 1 / 30
        ev = d.update(ear, t)
        if ev:
            events.append(ev)
    assert len(events) == 1                     # one real blink; the 2-second closure is not a blink


def test_generate_challenges_properties():
    for _ in range(200):
        seq = generate_challenges(3, include_blink=True)
        assert len(seq) == 3
        assert any(c in (Challenge.TURN_LEFT, Challenge.TURN_RIGHT) for c in seq)
        assert len(set(seq)) == len(seq)          # no repeated challenge
    seqs = {tuple(generate_challenges(3)) for _ in range(200)}
    assert len(seqs) > 10                       # actually randomised


def _drive(tracker, script, dt=1 / 30):
    t = 0.0
    for yaw, pitch, blink, n in script:
        for _ in range(n):
            tracker.update(t, yaw, pitch, blink)
            t += dt
    return tracker


def test_challenge_order_and_hold_required():
    tr = ChallengeTracker([Challenge.TURN_LEFT, Challenge.TURN_RIGHT])
    tr.set_neutral(0, 0)
    _drive(tr, [(25, 0, False, 15), (0, 0, False, 5), (-25, 0, False, 15)])
    assert tr.completed and [r.challenge for r in tr.results] == [Challenge.TURN_LEFT, Challenge.TURN_RIGHT]


def test_challenge_wrong_direction_times_out():
    tr = ChallengeTracker([Challenge.TURN_LEFT])
    tr.set_neutral(0, 0)
    _drive(tr, [(-25, 0, False, 400)])          # turns right for > 10 s (the step timeout)
    assert tr.done and not tr.completed


def test_single_sustained_turn_cannot_satisfy_two_steps():
    tr = ChallengeTracker([Challenge.TURN_LEFT, Challenge.LOOK_UP])
    tr.set_neutral(0, 0)
    _drive(tr, [(25, 15, False, 60)])            # one held diagonal pose
    assert tr.results[0].completed and not tr.completed


def test_blink_challenge():
    tr = ChallengeTracker([Challenge.BLINK])
    tr.set_neutral(0, 0)
    _drive(tr, [(0, 0, False, 10), (0, 0, True, 1)])
    assert tr.completed


def test_nonce_is_random():
    assert ChallengeTracker([Challenge.BLINK]).nonce != ChallengeTracker([Challenge.BLINK]).nonce


def test_homography_exact_for_planar_and_not_for_3d():
    rng = np.random.default_rng(0)
    src = rng.uniform(-1, 1, size=(30, 2))
    h = np.array([[1.1, 0.2, 3], [-0.1, 0.9, 1], [0.01, 0.02, 1]])
    p = np.column_stack([src, np.ones(30)]) @ h.T
    dst = p[:, :2] / p[:, 2:3]
    assert np.allclose(fit_homography(src, dst), h / h[2, 2], atol=1e-6)
    assert homography_residual(src, dst) < 1e-8


def test_parallax_separates_3d_face_from_flat_photo():
    gen = SyntheticFaceGenerator(dim=3)
    ident = gen.identity(5)
    rng = np.random.default_rng(0)
    live, photo = ParallaxAnalyzer(), ParallaxAnalyzer()
    flat = gen.sample(ident, rng, noise=0).points
    c = flat.mean(axis=0)
    flat = flat - c
    flat[:, 2] = 0
    for yaw in [0, 5, 10, 15, 20, 25]:
        f = gen.sample(ident, rng, yaw=yaw, noise=0.006)
        live.update(yaw, f.points[:, :2], IBUG68.interocular(f.points))
        pts = flat @ rotation_matrix(yaw, 0, 0).T + c + rng.normal(scale=0.6, size=flat.shape)
        photo.update(yaw, pts[:, :2], IBUG68.interocular(pts))
    # decision gate is 0.5 (DecisionConfig.min_parallax_score). With the threshold lowered to fit
    # the first real-face reading, a flat photo with 0.6 px jitter lands near 0.3: still rejected,
    # but the margin is narrower and must be calibrated on real photo attacks.
    assert live.score() > 0.9 and photo.score() < 0.5
    assert ParallaxAnalyzer().score() is None   # no motion -> not measurable, never "pass"


def test_texture_ratio_higher_for_fine_pattern():
    yy, xx = np.mgrid[:128, :128]
    smooth = 128 + 40 * np.sin(xx / 12.0)
    grid = smooth + 30 * ((xx % 2) ^ (yy % 2))
    assert high_frequency_ratio(grid) > high_frequency_ratio(smooth)


def test_challenge_uses_csprng():
    class Fixed(secrets.SystemRandom):
        k = 0

        def choice(self, seq):
            self.k += 1
            return seq[(self.k - 1) % len(seq)]

        def shuffle(self, x):
            pass

    seq = generate_challenges(2, include_blink=False, rng=Fixed())
    assert seq[0] == Challenge.TURN_LEFT and len(seq) == 2

    class Broken(secrets.SystemRandom):
        def choice(self, seq):
            return seq[0]

    with pytest.raises(RuntimeError):
        generate_challenges(3, include_blink=False, rng=Broken())


# ---------------------------------------------------------------- head cues (challenge geometry)
from graphveil.landmarks.schemes import LandmarkScheme  # noqa: E402
from graphveil.liveness.headcues import head_cues  # noqa: E402


def _cues(yaw=0, pitch=0, roll=0):
    gen = SyntheticFaceGenerator(dim=3)
    f = gen.sample(gen.identity(3), np.random.default_rng(0), yaw=yaw, pitch=pitch, roll=roll, noise=0)
    return head_cues(f.points, IBUG68)


def test_head_cue_directions():
    t0, p0 = _cues()
    assert _cues(yaw=20)[0] - t0 > 8          # turn to the user's LEFT -> turn cue up
    assert _cues(yaw=-20)[0] - t0 < -8        # RIGHT -> down
    assert _cues(pitch=-15)[1] - p0 > 5       # look UP (nose rises) -> tilt cue up
    assert _cues(pitch=15)[1] - p0 < -5       # look DOWN -> tilt cue down


def test_head_cues_ignore_roll():
    assert np.allclose(_cues(roll=25), _cues(), atol=1e-9)


def test_head_cues_same_for_image_convention():
    """MediaPipe-style image coordinates (y down, z negated) give the same cues."""
    gen = SyntheticFaceGenerator(dim=3)
    f = gen.sample(gen.identity(3), np.random.default_rng(0), yaw=15, pitch=-10, noise=0)
    img = f.points * np.array([1, -1, -1])
    flipped = LandmarkScheme(**{**IBUG68.__dict__, "flip_to_object": True})
    assert np.allclose(head_cues(img, flipped), head_cues(f.points, IBUG68))


def test_failure_hint_reports_opposite_direction():
    tr = ChallengeTracker([Challenge.LOOK_UP])
    tr.set_neutral(0, 0)
    _drive(tr, [(0, -12, False, 400)])        # user tilts the "wrong" way for > timeout
    assert tr.failed and "OPPOSITE" in tr.failure_hint() and "--flip-pitch" in tr.failure_hint()


def test_progress_reported_while_moving():
    tr = ChallengeTracker([Challenge.TURN_LEFT])
    tr.set_neutral(0, 0)
    _drive(tr, [(4, 0, False, 1)])
    assert 0.4 < tr.progress < 0.6


def test_posture_drift_after_a_step_does_not_block_the_next():
    """Regression (real camera, 2026-12-02): after look_up the user's head stayed ~10 units
    higher instead of returning to rest; the old return-to-rest rule then timed out."""
    tr = ChallengeTracker([Challenge.LOOK_UP, Challenge.TURN_RIGHT])
    tr.set_neutral(3, -42)
    _drive(tr, [(3, -42, False, 10), (0, -35, False, 15),     # look up (+7 > 5)
                (-2, -31, False, 60),                          # stays raised (drift), no return
                (25, -32, False, 15)])                         # turns (user's) right... in cue terms:
    # TURN_RIGHT is a DEcrease of the turn cue with yaw_sign=+1, so +25 is the wrong way:
    assert not tr.completed
    tr2 = ChallengeTracker([Challenge.LOOK_UP, Challenge.TURN_RIGHT])
    tr2.set_neutral(3, -42)
    _drive(tr2, [(3, -42, False, 10), (0, -35, False, 15), (-2, -31, False, 60), (-12, -32, False, 15)])
    assert tr2.completed, tr2.results


def test_each_step_needs_new_movement():
    tr = ChallengeTracker([Challenge.TURN_LEFT, Challenge.LOOK_UP])
    tr.set_neutral(0, 0)
    _drive(tr, [(10, 0, False, 15),              # turn left done
                (10, 6, False, 15)])             # then tilt up by 6 (> 5) as a new movement
    assert tr.completed
    tr2 = ChallengeTracker([Challenge.TURN_LEFT, Challenge.LOOK_UP])
    tr2.set_neutral(0, 0)
    _drive(tr2, [(10, 6, False, 400)])           # one diagonal pose held: only the first step counts
    assert [r.completed for r in tr2.results] == [True, False]


def test_step_already_in_target_must_be_re_entered():
    tr = ChallengeTracker([Challenge.LOOK_UP, Challenge.TURN_LEFT])
    tr.set_neutral(0, 0)
    _drive(tr, [(0, 7, False, 9)])               # look up completes on the 9th frame
    assert len(tr.results) == 1
    _drive(tr, [(9, 7, False, 15)])              # already turned left as step 2 begins: not counted
    assert not tr.done
    _drive(tr, [(0, 7, False, 5), (9, 7, False, 15)])   # leave the target and come back: counted
    assert tr.completed


def test_returning_to_centre_is_not_a_turn_the_other_way():
    tr = ChallengeTracker([Challenge.TURN_RIGHT, Challenge.TURN_LEFT])
    tr.set_neutral(0, 0)
    _drive(tr, [(-10, 0, False, 15), (-10, 0, False, 20), (0, 0, False, 30)])   # right, then back to centre
    assert len(tr.results) == 1 and tr.results[0].completed                    # left NOT satisfied yet
    _drive(tr, [(9, 0, False, 15)])
    assert tr.completed


def test_calibration_movement_sign():
    from graphveil.app.calibration import movement_sign

    rest = [3.0, 3.2, 2.9, 3.1, 3.0]
    assert movement_sign(rest, [3, 8, 15, 20, 21, 20, 19], 6) == 1.0
    assert movement_sign(rest, [3, -5, -14, -20, -19, -21], 6) == -1.0
    assert movement_sign(rest, [3, 4, 2, 5, 3, 4], 6) is None              # too small


def test_calibration_ignores_single_frame_spike():
    from graphveil.app.calibration import movement_sign

    rest = [0.0] * 6
    assert movement_sign(rest, [0, 40, 0, -12, -13, -12, -14, -13], 6) == -1.0
