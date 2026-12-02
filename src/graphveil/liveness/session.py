"""Capture session: quality gate -> identity frames -> randomised challenges, with liveness signals.

The session is camera-agnostic: feed it (timestamp, LandmarkFrame|None, n_faces, image|None)
tuples. The live app feeds webcam frames; tests feed synthetic sequences.

Separate output signals (never collapsed into one "is live" boolean):
  capture quality, challenge completion, blink evidence, 3D parallax score, texture (experimental).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from graphveil.capture.quality import QualityConfig, QualityReport, assess_quality, to_gray
from graphveil.landmarks.base import LandmarkFrame
from graphveil.landmarks.schemes import LandmarkScheme
from graphveil.liveness.blink import BlinkDetector, mean_ear
from graphveil.liveness.challenge import Challenge, ChallengeConfig, ChallengeTracker, generate_challenges
from graphveil.liveness.headcues import head_cues
from graphveil.liveness.parallax import ParallaxAnalyzer
from graphveil.liveness.pose import HeadPose, HeadPoseEstimator
from graphveil.liveness.texture import face_crop, high_frequency_ratio


class Stage(str, Enum):
    ALIGN = "align"          # waiting for good-quality frontal frames
    CHALLENGE = "challenge"  # randomised challenge sequence running
    DONE = "done"
    FAILED = "failed"


@dataclass
class SessionConfig:
    identity_frames: int = 15
    n_challenges: int = 3
    include_blink: bool = True
    align_timeout: float = 25.0
    quality: QualityConfig = field(default_factory=QualityConfig)
    challenge: ChallengeConfig = field(default_factory=ChallengeConfig)


@dataclass
class LivenessReport:
    challenge_sequence: list[str]
    challenge_completed: bool
    challenge_latencies: list[float | None]
    blinks_detected: int
    parallax_residual: float | None      # normalised homography residual (higher = more 3D)
    parallax_score: float | None         # [0,1], ~0 planar (photo/screen), ~1 3D
    texture_hf_ratio: float | None       # EXPERIMENTAL, uncalibrated
    nonce: str


@dataclass
class CaptureResult:
    identity_frames: list[LandmarkFrame]
    quality_pass_rate: float
    liveness: LivenessReport
    failure: str | None = None


@dataclass
class SessionView:
    """What the UI should show for the current frame."""

    stage: Stage
    prompt: str
    quality: QualityReport | None
    pose: HeadPose | None
    progress: float


class CaptureSession:
    def __init__(self, scheme: LandmarkScheme, reference: NDArray[np.float64],
                 config: SessionConfig | None = None, challenges: list[Challenge] | None = None) -> None:
        self.scheme, self.cfg = scheme, config or SessionConfig()
        self.pose_estimator = HeadPoseEstimator(reference)
        seq = challenges or generate_challenges(self.cfg.n_challenges, self.cfg.include_blink)
        self.tracker = ChallengeTracker(seq, self.cfg.challenge)
        self.blinks = BlinkDetector()
        self.parallax = ParallaxAnalyzer()
        self.stage = Stage.ALIGN
        self.identity: list[LandmarkFrame] = []
        self._seen = self._good = 0
        self._t_start: float | None = None
        self._texture: list[float] = []
        self.failure: str | None = None
        self._reasons: dict[str, int] = {}
        self._recent_cues: list[tuple[float, float]] = []

    def feed(self, t: float, frame: LandmarkFrame | None, n_faces: int,
             image_bgr: NDArray[np.uint8] | None = None) -> SessionView:
        if self._t_start is None:
            self._t_start = t
        if self.stage in (Stage.DONE, Stage.FAILED):
            return SessionView(self.stage, self._final_prompt(), None, None, 1.0)

        pose = None
        if frame is not None and n_faces >= 1:
            pose = self.pose_estimator.estimate(self.scheme.object_space(frame.points))
        q = assess_quality(frame, n_faces, self.scheme, pose, image_bgr, self.cfg.quality,
                           require_frontal=self.stage == Stage.ALIGN)
        self._seen += 1
        self._good += int(q.ok)
        for r in q.reasons:
            key = r.split(" (")[0]
            self._reasons[key] = self._reasons.get(key, 0) + 1

        if self.stage == Stage.ALIGN:
            if q.ok and frame is not None:
                self.identity.append(frame)
                self._recent_cues = (self._recent_cues + [head_cues(frame.points, self.scheme)])[-8:]
                if image_bgr is not None:
                    crop = face_crop(to_gray(image_bgr).astype(np.uint8), self.scheme.image_xy(frame.points))
                    if crop is not None:
                        self._texture.append(high_frequency_ratio(crop))
            if len(self.identity) >= self.cfg.identity_frames:
                self.stage = Stage.CHALLENGE
                if self._recent_cues:
                    turn0, tilt0 = np.mean(self._recent_cues, axis=0)
                    self.tracker.set_neutral(float(turn0), float(tilt0))
            elif t - self._t_start > self.cfg.align_timeout:
                top = max(self._reasons, key=self._reasons.get) if self._reasons else "unknown"
                share = 100 * self._reasons.get(top, 0) / max(self._seen, 1)
                self._fail(f"could not get enough good-quality frames: '{top}' in {share:.0f}% of frames"
                           f" (last frame: {q.message})")
            prompt = "Look straight at the camera" if q.ok else q.message
            return SessionView(self.stage, prompt, q, pose, len(self.identity) / self.cfg.identity_frames)

        # CHALLENGE stage: quality problems that matter here are "no face" / "several faces"
        blinked = False
        if frame is not None and n_faces == 1 and pose is not None:
            blinked = self.blinks.update(mean_ear(frame.points, self.scheme), t) is not None
            turn, tilt = head_cues(frame.points, self.scheme)
            self.parallax.update(turn, self.scheme.image_xy(frame.points), self.scheme.interocular(frame.points))
            self.tracker.update(t, turn, tilt, blinked)
        else:
            self.tracker.update(t, None, None, False)
        if n_faces > 1:
            self._fail("more than one face appeared during the challenge")
        elif self.tracker.done:
            if self.tracker.completed:
                self.stage = Stage.DONE
            else:
                hint = self.tracker.failure_hint()
                self._fail("challenge not completed in time" + (f" ({hint})" if hint else ""))
        cur = self.tracker.current
        prompt = cur.prompt if cur else self._final_prompt()
        if cur is not None and cur != Challenge.BLINK:
            filled = int(round(10 * self.tracker.progress))
            prompt += "  [" + "#" * filled + "-" * (10 - filled) + "]"
        progress = len(self.tracker.results) / len(self.tracker.sequence)
        return SessionView(self.stage, prompt, q, pose, progress)

    def _fail(self, why: str) -> None:
        self.stage, self.failure = Stage.FAILED, why

    def _final_prompt(self) -> str:
        return "Done" if self.stage == Stage.DONE else f"Failed: {self.failure}"

    def result(self) -> CaptureResult:
        rep = LivenessReport(
            challenge_sequence=[c.value for c in self.tracker.sequence],
            challenge_completed=self.tracker.completed,
            challenge_latencies=[r.latency for r in self.tracker.results],
            blinks_detected=len(self.blinks.events),
            parallax_residual=self.parallax.residual(),
            parallax_score=self.parallax.score(),
            texture_hf_ratio=float(np.median(self._texture)) if self._texture else None,
            nonce=self.tracker.nonce,
        )
        rate = self._good / self._seen if self._seen else 0.0
        return CaptureResult(self.identity, rate, rep, self.failure)
