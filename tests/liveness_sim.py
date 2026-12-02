"""Synthetic camera streams for liveness tests: a live user, a photo attack and a replay."""

from __future__ import annotations

import numpy as np

from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.synthetic import SyntheticFaceGenerator, rotation_matrix
from graphveil.liveness.challenge import Challenge

FPS = 30.0
TARGETS = {  # (yaw, pitch) in the synthetic rotation convention
    Challenge.TURN_LEFT: (25.0, 0.0), Challenge.TURN_RIGHT: (-25.0, 0.0),
    Challenge.LOOK_UP: (0.0, -18.0), Challenge.LOOK_DOWN: (0.0, 18.0),
}


def _ramp(a: float, b: float, n: int) -> list[float]:
    return list(np.linspace(a, b, n))


def live_user_stream(gen: SyntheticFaceGenerator, identity_id: int, challenges: list[Challenge],
                     seed: int = 0, align_frames: int = 25, noise: float = 0.006):
    """Yields (t, frame, n_faces) for a cooperative live user performing `challenges`."""
    rng = np.random.default_rng(seed)
    ident = gen.identity(identity_id)
    poses: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * align_frames  # (yaw, pitch, eye_closure)
    for c in challenges:
        if c == Challenge.BLINK:
            poses += [(0, 0, x) for x in [0, 0.5, 1, 1, 0.5, 0]] + [(0, 0, 0)] * 10
            continue
        y, p = TARGETS[c]
        poses += [(a, b, 0) for a, b in zip(_ramp(0, y, 12), _ramp(0, p, 12))]
        poses += [(y, p, 0)] * 15
        poses += [(a, b, 0) for a, b in zip(_ramp(y, 0, 12), _ramp(p, 0, 12))]
        poses += [(0, 0, 0)] * 8
    poses += [(0, 0, 0)] * 10
    for k, (y, p, e) in enumerate(poses):
        f = gen.sample(ident, rng, yaw=y + rng.normal(0, 0.5), pitch=p + rng.normal(0, 0.5),
                       eye_closure=e, noise=noise, timestamp=k / FPS)
        yield k / FPS, f, 1


def photo_attack_stream(gen: SyntheticFaceGenerator, identity_id: int, challenges: list[Challenge],
                        seed: int = 1, align_frames: int = 25):
    """A printed photo (flat) of the user, tilted/turned in front of the camera to mimic challenges."""
    rng = np.random.default_rng(seed)
    flat = gen.sample(gen.identity(identity_id), rng, noise=0.0).points.copy()
    centre = flat.mean(axis=0)
    flat = flat - centre
    flat[:, 2] = 0.0                                   # paper is flat
    poses: list[tuple[float, float]] = [(0.0, 0.0)] * align_frames
    for c in challenges:
        y, p = TARGETS.get(c, (0.0, 0.0))
        poses += list(zip(_ramp(0, y, 12), _ramp(0, p, 12))) + [(y, p)] * 15 + list(zip(_ramp(y, 0, 12), _ramp(p, 0, 12)))
        poses += [(0, 0)] * 8
    for k, (y, p) in enumerate(poses):
        pts = flat @ rotation_matrix(y, p, 0).T + centre + rng.normal(scale=0.6, size=flat.shape)
        yield k / FPS, LandmarkFrame(pts, timestamp=k / FPS), 1


def with_second_face(stream, from_frame: int):
    for k, (t, f, n) in enumerate(stream):
        yield t, f, (2 if k >= from_frame else n)


def run_session(session, stream):
    for t, f, n in stream:
        session.feed(t, f, n)
        if session.stage.value in ("done", "failed"):
            break
    # keep feeding idle frames so timeouts can trigger if the stream ended early
    t_last = t
    while session.stage.value not in ("done", "failed"):
        t_last += 1 / FPS
        session.feed(t_last, None, 0)
    return session.result()
