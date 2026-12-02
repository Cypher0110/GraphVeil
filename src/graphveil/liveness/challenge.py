"""Randomised active challenge-response (turn, look, blink).

The challenge sequence is drawn from a CSPRNG and bound to a session nonce, so a pre-recorded
video only succeeds if it happens to perform the same random sequence at the same pace.
Each step must be performed within its timeout and the head must return near neutral between
pose steps, so one sustained turn cannot satisfy two steps.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from enum import Enum


class Challenge(str, Enum):
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    LOOK_UP = "look_up"
    LOOK_DOWN = "look_down"
    BLINK = "blink"

    @property
    def prompt(self) -> str:
        return {
            "turn_left": "<-- Turn your head to your LEFT",
            "turn_right": "Turn your head to your RIGHT -->",
            "look_up": "^ Tilt your chin UP",
            "look_down": "v Tilt your chin DOWN",
            "blink": "Blink your eyes",
        }[self.value]


POSE_CHALLENGES = (Challenge.TURN_LEFT, Challenge.TURN_RIGHT, Challenge.LOOK_UP, Challenge.LOOK_DOWN)


def generate_challenges(n: int = 3, include_blink: bool = True, rng: secrets.SystemRandom | None = None) -> list[Challenge]:
    """Random sequence: at least one horizontal turn, optional blink, no immediate repeats."""
    r = rng or secrets.SystemRandom()
    seq = [r.choice((Challenge.TURN_LEFT, Challenge.TURN_RIGHT))]
    pool = list(POSE_CHALLENGES) + ([Challenge.BLINK] if include_blink else [])
    for _ in range(1000):                       # bounded: a broken RNG must not hang the app
        if len(seq) >= n:
            break
        c = r.choice(pool)
        if c not in seq:
            seq.append(c)
    if len(seq) < n:
        raise RuntimeError("could not generate a challenge sequence")
    r.shuffle(seq)
    return seq


@dataclass
class ChallengeConfig:
    """Thresholds in head-cue units: % of the inter-ocular distance (see liveness/headcues.py).

    A natural ~15-20 degree head turn moves the nose tip roughly 8-12 % of the eye distance;
    a natural ~10-15 degree nod changes the nose-to-eye height by roughly 5-8 %.

    Rules (revised after a real-camera session on 2026-12-02):
    * movement is measured from the user's REST pose on the axis being tested, so returning to
      the centre after an earlier move never counts as a move the other way (replay defence);
    * the axis NOT being tested slowly re-centres to the current posture (people do not return
      to exactly the same rest pose; a fixed rest made later steps time out);
    * a step only counts if it starts outside its target zone ("armed" below 80 %) and then
      reaches 100 % - one held pose cannot satisfy two steps.
    """
    rest_follow: float = 0.1         # per-frame re-centring rate of the axis not under test
    arm_below: float = 0.8

    yaw_threshold: float = 8.0
    pitch_threshold: float = 5.0
    hold_seconds: float = 0.25
    step_timeout: float = 10.0
    yaw_sign: float = 1.0            # +1: increasing "turn" cue = user's LEFT (use --flip-yaw if reversed)
    pitch_sign: float = 1.0          # +1: increasing "tilt" cue = looking UP (use --flip-pitch if reversed)


@dataclass
class StepResult:
    challenge: Challenge
    completed: bool
    latency: float | None
    best_progress: float = 0.0       # max fraction of the required movement reached (1.0 = done)
    best_opposite: float = 0.0       # max fraction reached in the OPPOSITE direction (sign diagnostics)


@dataclass
class ChallengeTracker:
    sequence: list[Challenge]
    config: ChallengeConfig = field(default_factory=ChallengeConfig)
    nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    results: list[StepResult] = field(default_factory=list)
    _step_start: float | None = None
    _hold_start: float | None = None
    _neutral: tuple[float, float] | None = None
    _armed: bool = False
    _best: float = 0.0
    _best_opp: float = 0.0
    progress: float = 0.0            # live progress of the current step, for the UI
    failed: bool = False

    @property
    def current(self) -> Challenge | None:
        return None if self.done else self.sequence[len(self.results)]

    @property
    def done(self) -> bool:
        return self.failed or len(self.results) == len(self.sequence)

    @property
    def completed(self) -> bool:
        return not self.failed and len(self.results) == len(self.sequence) and all(r.completed for r in self.results)

    def set_neutral(self, yaw: float, pitch: float) -> None:
        """Rest pose measured at the end of the alignment stage; the first step starts from it."""
        self._neutral = (yaw, pitch)
        if not self.results:
            self._armed = True

    def _directed(self, c: Challenge, yaw: float, pitch: float) -> float:
        """Value that increases when the user moves in the direction step `c` asks for."""
        cfg = self.config
        return {
            Challenge.TURN_LEFT: cfg.yaw_sign * yaw / cfg.yaw_threshold,
            Challenge.TURN_RIGHT: -cfg.yaw_sign * yaw / cfg.yaw_threshold,
            Challenge.LOOK_UP: cfg.pitch_sign * pitch / cfg.pitch_threshold,
            Challenge.LOOK_DOWN: -cfg.pitch_sign * pitch / cfg.pitch_threshold,
        }.get(c, 0.0)

    def failure_hint(self) -> str:
        """Human-readable diagnosis of the failed step (direction / amplitude)."""
        if not self.results or self.results[-1].completed:
            return ""
        r = self.results[-1]
        if r.challenge == Challenge.BLINK:
            return "blink: no blink detected"
        msg = f"{r.challenge.value}: reached {100 * r.best_progress:.0f}% of the required movement"
        if r.best_opposite >= 1.0 and r.best_progress < 0.5:
            flag = "--flip-yaw" if r.challenge in (Challenge.TURN_LEFT, Challenge.TURN_RIGHT) else "--flip-pitch"
            msg += f"; moved {100 * r.best_opposite:.0f}% in the OPPOSITE direction - if you moved the right way, add {flag}"
        return msg

    def update(self, t: float, yaw: float | None, pitch: float | None, blinked: bool) -> None:
        if self.done:
            return
        c = self.current
        assert c is not None
        cfg = self.config
        if self._step_start is None:
            self._step_start = t
        if t - self._step_start > cfg.step_timeout:
            self.results.append(StepResult(c, False, None, self._best, self._best_opp))
            self.failed = True
            return
        if c == Challenge.BLINK:
            self.progress = 0.0
            if yaw is not None and pitch is not None and self._neutral is not None:
                a = cfg.rest_follow
                self._neutral = (self._neutral[0] + a * (yaw - self._neutral[0]),
                                 self._neutral[1] + a * (pitch - self._neutral[1]))
            if blinked:
                self._finish(c, t)
            return
        if yaw is None or pitch is None:
            self._hold_start = None
            return
        if self._neutral is None:
            self._neutral = (yaw, pitch)
        ny, np_ = self._neutral
        a = cfg.rest_follow
        if c in (Challenge.TURN_LEFT, Challenge.TURN_RIGHT):
            np_ += a * (pitch - np_)             # tilt is not under test: follow posture
        else:
            ny += a * (yaw - ny)                 # turn is not under test: follow posture
        self._neutral = (ny, np_)
        frac = self._directed(c, yaw, pitch) - self._directed(c, ny, np_)
        if frac < cfg.arm_below:
            self._armed = True
        self.progress = max(0.0, min(frac, 1.0))
        self._best = max(self._best, frac)
        self._best_opp = max(self._best_opp, -frac)
        if self._armed and frac >= 1.0:
            self._hold_start = self._hold_start if self._hold_start is not None else t
            if t - self._hold_start >= cfg.hold_seconds:
                self._finish(c, t)
        else:
            self._hold_start = None

    def _finish(self, c: Challenge, t: float) -> None:
        assert self._step_start is not None
        self.results.append(StepResult(c, True, t - self._step_start, max(self._best, 1.0), self._best_opp))
        self._step_start, self._hold_start = t, None
        self._best = self._best_opp = self.progress = 0.0
        self._armed = False
