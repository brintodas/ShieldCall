"""Hybrid rule + multi-label neural decision fusion for ShieldCall BD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping

from src.rules import RuleResult, evaluate_rules
from src.schema import ALLOWED_TACTICS

RULE_PLUS_NEURAL_RED_THRESHOLD: float = 0.45
NEURAL_ONLY_RED_THRESHOLD: float = 0.80
NEURAL_ONLY_YELLOW_THRESHOLD: float = 0.50

AlertLevel = Literal["Green", "Yellow", "Red"]
EscalationReason = Literal[
    "rule_plus_neural_red",
    "rule_only_yellow",
    "neural_only_red",
    "neural_only_yellow",
    "benign_green",
]


def _validate_probability(value: object, name: str) -> float:
    """Validate that a score/probability is a non-boolean finite float in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Probability '{name}' must be a float in [0.0, 1.0], got {value!r}.")
    prob = float(value)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"Probability '{name}' must be finite and within [0.0, 1.0], got {value!r}.")
    return prob


def normalize_tactic_probs(tactic_probs: Mapping[str, float]) -> dict[str, float]:
    """Validate tactic keys/probabilities and return canonical dict across ALLOWED_TACTICS."""
    if not isinstance(tactic_probs, Mapping):
        raise ValueError(f"tactic_probs must be a mapping, got {type(tactic_probs).__name__}.")

    unknown_keys = sorted(set(tactic_probs.keys()) - set(ALLOWED_TACTICS))
    if unknown_keys:
        raise ValueError(
            f"Unknown tactic key(s): {unknown_keys}. Allowed tactics: {list(ALLOWED_TACTICS)}."
        )

    normalized: dict[str, float] = {}
    for tactic in ALLOWED_TACTICS:
        raw_val = tactic_probs.get(tactic, 0.0)
        normalized[tactic] = _validate_probability(raw_val, tactic)
    return normalized


def compute_neural_score(
    tactic_probs: Mapping[str, float],
    binary_scam_prob: float | None = None,
) -> float:
    """Compute overall neural scam score from binary probability or max tactic probability."""
    normalized = normalize_tactic_probs(tactic_probs)
    if binary_scam_prob is not None:
        return _validate_probability(binary_scam_prob, "binary_scam_prob")
    return max(normalized.values(), default=0.0)


@dataclass(frozen=True)
class FusionDecision:
    """Result of combining deterministic red-flag rules with neural scam probabilities."""

    alert_level: AlertLevel
    is_scam_alert: bool
    neural_score: float
    tactic_probs: dict[str, float]
    active_tactics: list[str]
    rule_result: RuleResult
    escalation_reason: EscalationReason


def fuse_decision(
    tactic_probs: Mapping[str, float],
    *,
    text: str = "",
    text_bn: str = "",
    text_banglish: str = "",
    rule_result: RuleResult | None = None,
    binary_scam_prob: float | None = None,
) -> FusionDecision:
    """Combine multi-label tactic scores with src/rules.py per SPEC.md Section 3 thresholds."""
    normalized_probs = normalize_tactic_probs(tactic_probs)
    neural_score = compute_neural_score(normalized_probs, binary_scam_prob=binary_scam_prob)

    resolved_rules = (
        rule_result
        if rule_result is not None
        else evaluate_rules(text, text_bn=text_bn, text_banglish=text_banglish)
    )

    if resolved_rules.triggered:
        if neural_score >= RULE_PLUS_NEURAL_RED_THRESHOLD:
            alert_level: AlertLevel = "Red"
            escalation_reason: EscalationReason = "rule_plus_neural_red"
        else:
            alert_level = "Yellow"
            escalation_reason = "rule_only_yellow"
        tactic_threshold = RULE_PLUS_NEURAL_RED_THRESHOLD
    else:
        if neural_score >= NEURAL_ONLY_RED_THRESHOLD:
            alert_level = "Red"
            escalation_reason = "neural_only_red"
        elif neural_score >= NEURAL_ONLY_YELLOW_THRESHOLD:
            alert_level = "Yellow"
            escalation_reason = "neural_only_yellow"
        else:
            alert_level = "Green"
            escalation_reason = "benign_green"
        tactic_threshold = NEURAL_ONLY_YELLOW_THRESHOLD

    inferred_set = set(resolved_rules.inferred_tactics)
    active_tactics = [
        tactic
        for tactic in ALLOWED_TACTICS
        if normalized_probs[tactic] >= tactic_threshold or tactic in inferred_set
    ]

    return FusionDecision(
        alert_level=alert_level,
        is_scam_alert=alert_level in ("Yellow", "Red"),
        neural_score=neural_score,
        tactic_probs=normalized_probs,
        active_tactics=active_tactics,
        rule_result=resolved_rules,
        escalation_reason=escalation_reason,
    )
