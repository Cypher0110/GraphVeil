"""Risk-adaptive, explainable decision: ACCEPT / REJECT / RETRY / STEP_UP_VERIFICATION.

Each signal is evaluated separately and contributes reason codes; no single classifier is
treated as proof of physical presence. Uncalibrated signals (texture) can only escalate to
STEP_UP, never accept or reject on their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from graphveil.liveness.session import CaptureResult


class Outcome(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    RETRY = "RETRY"
    STEP_UP = "STEP_UP_VERIFICATION"


@dataclass
class DecisionConfig:
    accept_threshold: float = 0.80        # protected-template similarity (BioHash: 1 - Hamming/k)
    step_up_threshold: float = 0.70
    min_parallax_score: float = 0.5
    min_quality_pass_rate: float = 0.2
    texture_step_up_above: float | None = None   # None until calibrated on a PAD dataset


@dataclass
class Decision:
    outcome: Outcome
    reasons: list[str] = field(default_factory=list)
    risk_score: int = 100                 # 0 = low risk, 100 = high risk
    signals: dict[str, object] = field(default_factory=dict)


def liveness_gate(capture: CaptureResult, cfg: DecisionConfig) -> Decision | None:
    """Return a blocking decision if liveness/quality evidence is insufficient, else None."""
    lv = capture.liveness
    sig: dict[str, object] = {
        "quality_pass_rate": round(capture.quality_pass_rate, 3),
        "challenge_completed": lv.challenge_completed,
        "challenges": lv.challenge_sequence,
        "blinks": lv.blinks_detected,
        "parallax_score": None if lv.parallax_score is None else round(lv.parallax_score, 3),
        "texture_hf_ratio(experimental)": None if lv.texture_hf_ratio is None else round(lv.texture_hf_ratio, 4),
    }
    if capture.failure:
        return Decision(Outcome.RETRY, [f"capture_failed: {capture.failure}"], 80, sig)
    if capture.quality_pass_rate < cfg.min_quality_pass_rate:
        return Decision(Outcome.RETRY, ["capture_quality_low"], 70, sig)
    if not lv.challenge_completed:
        return Decision(Outcome.RETRY, ["challenge_incomplete"], 80, sig)
    if lv.parallax_score is None:
        return Decision(Outcome.RETRY, ["insufficient_head_motion_for_3d_check"], 70, sig)
    if lv.parallax_score < cfg.min_parallax_score:
        return Decision(Outcome.REJECT, ["presentation_attack_suspected: planar_motion"], 95, sig)
    return None


def decide(capture: CaptureResult, similarity: float | None, cfg: DecisionConfig | None = None) -> Decision:
    cfg = cfg or DecisionConfig()
    blocked = liveness_gate(capture, cfg)
    if blocked is not None:
        return blocked
    lv = capture.liveness
    sig = {"similarity": None if similarity is None else round(similarity, 3),
           "parallax_score": round(lv.parallax_score or 0.0, 3), "blinks": lv.blinks_detected,
           "challenges": lv.challenge_sequence}
    if similarity is None:
        return Decision(Outcome.REJECT, ["no_enrollment"], 90, sig)
    risk = int(round(100 * (1 - min(1.0, max(0.0, (similarity - 0.5) / 0.5))) * 0.7
                     + 30 * (1 - (lv.parallax_score or 0.0))))
    if similarity < cfg.step_up_threshold:
        return Decision(Outcome.REJECT, ["face_does_not_match"], max(risk, 80), sig)
    reasons = ["liveness_ok"]
    if cfg.texture_step_up_above is not None and lv.texture_hf_ratio is not None \
            and lv.texture_hf_ratio > cfg.texture_step_up_above:
        return Decision(Outcome.STEP_UP, reasons + ["screen_texture_suspected(experimental)"], max(risk, 60), sig)
    if lv.blinks_detected == 0:
        reasons.append("no_natural_blink_seen")
    if similarity < cfg.accept_threshold:
        return Decision(Outcome.STEP_UP, reasons + ["match_borderline"], max(risk, 50), sig)
    return Decision(Outcome.ACCEPT, reasons + ["face_matches"], risk, sig)
