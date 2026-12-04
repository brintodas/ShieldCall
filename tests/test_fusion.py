"""Unit tests for src/fusion.py Green/Yellow/Red decision fusion thresholds."""

from __future__ import annotations

import math

import pytest

from src.fusion import (
    NEURAL_ONLY_RED_THRESHOLD,
    NEURAL_ONLY_YELLOW_THRESHOLD,
    RULE_PLUS_NEURAL_RED_THRESHOLD,
    compute_neural_score,
    fuse_decision,
    normalize_tactic_probs,
)
from src.rules import RuleResult


def _make_rule_result(*, triggered: bool, tactics: list[str] | None = None) -> RuleResult:
    resolved_tactics = list(tactics or [])
    if triggered and not resolved_tactics:
        resolved_tactics = ["otp_pin_extraction"]
    return RuleResult(
        triggered=triggered,
        otp_pin_request="otp_pin_extraction" in resolved_tactics,
        non_official_helpline="support_impersonation" in resolved_tactics,
        matched_rules=["otp_pin_request"] if triggered else [],
        inferred_tactics=resolved_tactics,
        matched_spans=["OTP bolen"] if triggered else [],
    )


@pytest.mark.parametrize(
    ("score", "rule_triggered", "expected_alert", "expected_reason", "expected_scam_flag"),
    [
        # Rule hit + neural score < 0.45 -> Yellow
        (0.0, True, "Yellow", "rule_only_yellow", True),
        (0.4499, True, "Yellow", "rule_only_yellow", True),
        # Rule hit + neural score >= 0.45 -> Red
        (0.45, True, "Red", "rule_plus_neural_red", True),
        (0.79, True, "Red", "rule_plus_neural_red", True),
        (1.0, True, "Red", "rule_plus_neural_red", True),
        # No rule hit + neural score < 0.50 -> Green (explicitly verify 0.45 stays Green!)
        (0.0, False, "Green", "benign_green", False),
        (0.45, False, "Green", "benign_green", False),
        (0.4999, False, "Green", "benign_green", False),
        # No rule hit + neural score in [0.50, 0.80) -> Yellow
        (0.50, False, "Yellow", "neural_only_yellow", True),
        (0.79, False, "Yellow", "neural_only_yellow", True),
        (0.7999, False, "Yellow", "neural_only_yellow", True),
        # No rule hit + neural score >= 0.80 -> Red
        (0.80, False, "Red", "neural_only_red", True),
        (1.0, False, "Red", "neural_only_red", True),
    ],
)
def test_escalation_thresholds_exact_boundaries(
    score: float,
    rule_triggered: bool,
    expected_alert: str,
    expected_reason: str,
    expected_scam_flag: bool,
) -> None:
    assert RULE_PLUS_NEURAL_RED_THRESHOLD == 0.45
    assert NEURAL_ONLY_YELLOW_THRESHOLD == 0.50
    assert NEURAL_ONLY_RED_THRESHOLD == 0.80

    decision = fuse_decision(
        {"fake_urgency": score},
        rule_result=_make_rule_result(triggered=rule_triggered),
    )
    assert decision.alert_level == expected_alert
    assert decision.escalation_reason == expected_reason
    assert decision.is_scam_alert is expected_scam_flag
    assert decision.neural_score == pytest.approx(score)


def test_binary_scam_prob_overrides_tactic_max_for_escalation() -> None:
    decision = fuse_decision(
        {"wrong_number_refund": 0.40},
        rule_result=_make_rule_result(triggered=False),
        binary_scam_prob=0.82,
    )
    assert decision.neural_score == pytest.approx(0.82)
    assert decision.alert_level == "Red"
    assert decision.escalation_reason == "neural_only_red"


def test_active_tactics_union_between_neural_and_rules() -> None:
    decision = fuse_decision(
        {
            "support_impersonation": 0.20,
            "otp_pin_extraction": 0.40,
            "fake_urgency": 0.62,
            "wrong_number_refund": 0.10,
        },
        rule_result=_make_rule_result(triggered=True, tactics=["otp_pin_extraction"]),
    )
    assert decision.alert_level == "Red"
    assert decision.active_tactics == ["otp_pin_extraction", "fake_urgency"]


def test_end_to_end_fusion_with_real_bangla_and_banglish_texts() -> None:
    # Rule hit + neural score >= 0.45 -> Red
    scam_decision = fuse_decision(
        {"support_impersonation": 0.55, "otp_pin_extraction": 0.72},
        text_bn="আমি বিকাশ অফিস থেকে বলছি, আপনার ওটিপি কোডটা বলেন।",
        text_banglish="Ami bKash office theke bolchi, apnar OTP code ta bolen.",
    )
    assert scam_decision.rule_result.triggered is True
    assert scam_decision.alert_level == "Red"
    assert "otp_pin_extraction" in scam_decision.active_tactics

    # Benign family bKash transfer with low neural score -> Green
    benign_decision = fuse_decision(
        {"support_impersonation": 0.05, "fake_urgency": 0.12},
        text_bn="আম্মু আমার বিকাশ নাম্বার ০১৭১২৩৪৫৬৭৮ এ ২০০০ টাকা পাঠাও।",
        text_banglish="Ammu amar bKash number 01712345678 e 2000 taka pathao.",
    )
    assert benign_decision.rule_result.triggered is False
    assert benign_decision.alert_level == "Green"
    assert benign_decision.is_scam_alert is False
    assert benign_decision.active_tactics == []


@pytest.mark.parametrize(
    "bad_probs",
    [
        {"unknown_tactic": 0.5},
        {"fake_urgency": -0.01},
        {"fake_urgency": 1.01},
        {"fake_urgency": math.nan},
        {"fake_urgency": math.inf},
        {"fake_urgency": True},
    ],
)
def test_invalid_probabilities_or_keys_raise_value_error(bad_probs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        normalize_tactic_probs(bad_probs)  # type: ignore[arg-type]


def test_compute_neural_score_validates_binary_scam_prob() -> None:
    assert compute_neural_score({}) == 0.0
    with pytest.raises(ValueError):
        compute_neural_score({"fake_urgency": 0.2}, binary_scam_prob=1.2)
    with pytest.raises(ValueError):
        compute_neural_score({"fake_urgency": 0.2}, binary_scam_prob=False)  # type: ignore[arg-type]
