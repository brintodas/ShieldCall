"""Unit tests for src/schema.py JSONL record validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.schema import (
    ALLOWED_CHANNELS,
    ALLOWED_TACTICS,
    SchemaValidationError,
    load_and_validate_jsonl,
    validate_record,
)


def _valid_scam_record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "rec_001",
        "text_bn": "আপনার বিকাশ পিনটা বলেন",
        "text_banglish": "Apnar bKash PIN ta bolen",
        "label": 1,
        "tactics": ["otp_pin_extraction"],
        "family_id": "scam_fam_test",
        "channel": "call_chunk",
        "reviewed_by_native": False,
    }
    base.update(overrides)
    return base


def _valid_benign_record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "rec_002",
        "text_bn": "আম্মু আমার বিকাশে ৫০০ টাকা পাঠাও",
        "text_banglish": "Ammu amar bKash e 500 taka pathao",
        "label": 0,
        "tactics": [],
        "family_id": "benign_fam_test",
        "channel": "sms",
        "reviewed_by_native": False,
    }
    base.update(overrides)
    return base


def test_valid_records_pass() -> None:
    scam = validate_record(
        _valid_scam_record(
            tactics=["support_impersonation", "otp_pin_extraction", "fake_urgency"]
        )
    )
    benign = validate_record(_valid_benign_record())
    pure_banglish = validate_record(_valid_benign_record(id="rec_003", text_bn=""))

    assert scam.label == 1
    assert len(scam.tactics) == 3
    assert benign.label == 0
    assert benign.tactics == []
    assert pure_banglish.text_bn == ""
    assert ALLOWED_CHANNELS == ("call_chunk", "sms")
    assert set(ALLOWED_TACTICS) == {
        "support_impersonation",
        "otp_pin_extraction",
        "fake_urgency",
        "wrong_number_refund",
    }


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"label": 2},
        {"label": -1},
        {"label": "1"},
        {"label": True},
        {"label": False, "tactics": []},
        {"label": 0, "tactics": ["fake_urgency"]},
        {"label": 1, "tactics": []},
        {"tactics": ["made_up_tactic"]},
        {"tactics": ["otp_pin_extraction", "otp_pin_extraction"]},
        {"channel": "whatsapp"},
        {"reviewed_by_native": "false"},
        {"reviewed_by_native": 0},
        {"reviewed_by_native": 1},
        {"id": "   "},
        {"family_id": ""},
        {"text_bn": "", "text_banglish": "   "},
        {"text_bn": "Pure ASCII without Bangla script"},
        {"unexpected_extra_field": "nope"},
    ],
)
def test_invalid_records_raise_schema_error(bad_overrides: dict[str, object]) -> None:
    base = _valid_benign_record() if bad_overrides.get("label") == 0 else _valid_scam_record()
    if "label" in bad_overrides and bad_overrides["label"] == 0 and "tactics" not in bad_overrides:
        base["tactics"] = []
    base.update(bad_overrides)

    with pytest.raises(SchemaValidationError):
        validate_record(base)


def test_jsonl_rejects_duplicate_ids_and_mixed_family_labels(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.jsonl"
    dup_rows = [_valid_scam_record(id="dup_1"), _valid_scam_record(id="dup_1")]
    dup_path.write_text("\n".join(json.dumps(r) for r in dup_rows) + "\n", encoding="utf-8")

    with pytest.raises(SchemaValidationError, match="duplicate id"):
        load_and_validate_jsonl(dup_path)

    mixed_path = tmp_path / "mixed.jsonl"
    mixed_rows = [
        _valid_scam_record(id="m1", family_id="shared_fam"),
        _valid_benign_record(id="m2", family_id="shared_fam"),
    ]
    mixed_path.write_text("\n".join(json.dumps(r) for r in mixed_rows) + "\n", encoding="utf-8")

    with pytest.raises(SchemaValidationError, match="mixes label"):
        load_and_validate_jsonl(mixed_path)


def test_seed_examples_file_validates_and_matches_week1_contract() -> None:
    seed_path = Path("data/raw/seed_examples.jsonl")
    records = load_and_validate_jsonl(seed_path)

    assert len(records) == 40
    assert sum(1 for r in records if r.label == 1) == 20
    assert sum(1 for r in records if r.label == 0) == 20
    assert all(r.reviewed_by_native is False for r in records)

    observed_tactics = {tactic for r in records for tactic in r.tactics}
    assert observed_tactics == set(ALLOWED_TACTICS)
    assert {r.channel for r in records} == set(ALLOWED_CHANNELS)
