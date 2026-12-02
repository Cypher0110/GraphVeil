"""End-to-end (synthetic camera): capture session -> liveness -> embed -> protect -> encrypt -> decide."""

import time

import numpy as np
import pytest

from graphveil.authentication.decision import Outcome, decide, liveness_gate, DecisionConfig
from graphveil.biometrics import BioHashProtector, Consent, EnrollmentService, InMemoryRecordStore
from graphveil.biometrics.embedding import GeometryEmbedder
from graphveil.cryptography import InMemoryKeyProvider
from graphveil.graph.builder import build_graph
from graphveil.landmarks.schemes import IBUG68, edges_for
from graphveil.landmarks.synthetic import SyntheticFaceGenerator, reference_shape_68
from graphveil.liveness.challenge import Challenge
from graphveil.liveness.session import CaptureSession, Stage
from liveness_sim import live_user_stream, photo_attack_stream, run_session, with_second_face

REF = reference_shape_68()
CHALLENGES = [Challenge.TURN_LEFT, Challenge.BLINK, Challenge.LOOK_UP]


@pytest.fixture(scope="module")
def gen():
    return SyntheticFaceGenerator(dim=3)


def session(challenges=CHALLENGES):
    return CaptureSession(IBUG68, REF, challenges=list(challenges))


def test_live_user_passes_liveness(gen):
    res = run_session(session(), live_user_stream(gen, 1, CHALLENGES))
    assert res.failure is None and res.liveness.challenge_completed
    assert res.liveness.blinks_detected >= 1
    assert res.liveness.parallax_score > 0.9
    assert len(res.identity_frames) == 15
    assert liveness_gate(res, DecisionConfig()) is None


def test_photo_attack_fails_turn_challenge_and_3d_check(gen):
    """A flat photo turned in front of the camera: the nose cannot move relative to the eyes,
    so the turn challenge itself fails; the 3D-parallax signal also sees a planar object."""
    seq = [Challenge.TURN_LEFT, Challenge.TURN_RIGHT]
    res = run_session(session(seq), photo_attack_stream(gen, 1, seq))
    assert not res.liveness.challenge_completed
    assert "reached" in (res.failure or "")                     # diagnostic hint present
    assert decide(res, 0.99).outcome in (Outcome.RETRY, Outcome.REJECT)


def test_photo_cannot_blink(gen):
    seq = [Challenge.TURN_LEFT, Challenge.BLINK]
    res = run_session(session(seq), photo_attack_stream(gen, 1, seq))
    assert not res.liveness.challenge_completed
    assert decide(res, 0.99).outcome in (Outcome.RETRY, Outcome.REJECT)


def test_replayed_video_with_wrong_sequence_fails(gen):
    recorded = [Challenge.TURN_RIGHT, Challenge.LOOK_DOWN]   # what the attacker recorded earlier
    asked = [Challenge.TURN_LEFT, Challenge.LOOK_UP]          # fresh random challenge
    res = run_session(session(asked), live_user_stream(gen, 1, recorded))
    assert not res.liveness.challenge_completed


def test_second_face_aborts_session(gen):
    res = run_session(session(), with_second_face(live_user_stream(gen, 1, CHALLENGES), 40))
    assert res.failure and "more than one face" in res.failure


def test_graph_from_capture(gen):
    res = run_session(session(), live_user_stream(gen, 2, CHALLENGES))
    g = build_graph(res.identity_frames[0], edges_for(IBUG68), REF)
    assert g.num_nodes == 68 and g.num_undirected_edges > 60


def test_enroll_then_verify_genuine_and_impostor(gen):
    emb = GeometryEmbedder(IBUG68, REF)
    svc = EnrollmentService(BioHashProtector(128, 64), InMemoryKeyProvider(test_seed=3), InMemoryRecordStore())
    enrol = run_session(session(), live_user_stream(gen, 7, CHALLENGES, seed=1))
    assert liveness_gate(enrol, DecisionConfig()) is None
    svc.enroll("demo", "alice", emb.embed(enrol.identity_frames), Consent("alice", "v1", time.time()))

    again = run_session(session(), live_user_stream(gen, 7, CHALLENGES, seed=2))
    sim_g = svc.match("demo", "alice", emb.embed(again.identity_frames)).similarity
    assert decide(again, sim_g).outcome == Outcome.ACCEPT

    impostors = [run_session(session(), live_user_stream(gen, k, CHALLENGES, seed=k)) for k in (20, 21, 22)]
    sims = [svc.match("demo", "alice", emb.embed(r.identity_frames)).similarity for r in impostors]
    assert all(decide(r, s).outcome == Outcome.REJECT for r, s in zip(impostors, sims)), sims


def test_embedder_invariant_to_pose_scale_and_depth_sign(gen):
    emb = GeometryEmbedder(IBUG68, REF)
    ident = gen.identity(3)
    a = gen.sample(ident, np.random.default_rng(0), noise=0)
    b = gen.sample(ident, np.random.default_rng(0), yaw=15, roll=10, scale=230, noise=0)
    from graphveil.landmarks.base import LandmarkFrame

    c = LandmarkFrame(a.points * np.array([1, 1, -1]))
    za, zb, zc = emb.embed([a]), emb.embed([b]), emb.embed([c])
    assert za @ zb > 0.999 and za @ zc > 0.999
