"""Unit tests for src/split_data.py zero-leakage family_id splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl
from src.split_data import (
    assert_heldout_test_coverage,
    assert_zero_family_leakage,
    split_jsonl_file,
    split_records,
)


def _build_fixture_records() -> list[SampleRecord]:
    records: list[SampleRecord] = []
    for fam_idx in range(1, 7):
        for var_idx in range(1, 3):
            records.append(
                SampleRecord(
                    id=f"s_{fam_idx}_{var_idx}",
                    text_bn=f"বিকাশ ওটিপি দিন {fam_idx}-{var_idx}",
                    text_banglish=f"bKash OTP din {fam_idx}-{var_idx}",
                    label=1,
                    tactics=["otp_pin_extraction"],
                    family_id=f"scam_fam_{fam_idx}",
                    channel="sms" if var_idx == 1 else "call_chunk",
                    reviewed_by_native=False,
                )
            )
            records.append(
                SampleRecord(
                    id=f"b_{fam_idx}_{var_idx}",
                    text_bn=f"আম্মু বিকাশে টাকা পাঠাও {fam_idx}-{var_idx}",
                    text_banglish=f"Ammu bKash e taka pathao {fam_idx}-{var_idx}",
                    label=0,
                    tactics=[],
                    family_id=f"benign_fam_{fam_idx}",
                    channel="sms" if var_idx == 1 else "call_chunk",
                    reviewed_by_native=False,
                )
            )
    return records


@pytest.mark.parametrize("seed", [42, 7, 99])
def test_split_records_has_zero_family_overlap_and_preserves_families(seed: int) -> None:
    records = _build_fixture_records()
    train, val, test = split_records(records, seed=seed)

    assert_zero_family_leakage(train, val, test)
    assert len(train) + len(val) + len(test) == len(records)

    # Verify both classes appear in every split
    for split in (train, val, test):
        labels = {r.label for r in split}
        assert labels == {0, 1}

    # Verify every family stays intact inside a single split
    split_for_family: dict[str, str] = {}
    for split_name, rows in (("train", train), ("val", val), ("test", test)):
        for row in rows:
            prev = split_for_family.get(row.family_id)
            if prev is not None:
                assert prev == split_name
            split_for_family[row.family_id] = split_name


def test_assert_zero_family_leakage_catches_overlap() -> None:
    records = _build_fixture_records()
    train, val, test = split_records(records, seed=42)

    with pytest.raises(AssertionError, match="family_id leakage"):
        assert_zero_family_leakage(train, [*val, train[0]], test)

    with pytest.raises(AssertionError, match="family_id leakage"):
        assert_zero_family_leakage(train, val, [*test, train[0]])

    with pytest.raises(AssertionError, match="family_id leakage"):
        assert_zero_family_leakage(train, val, [*test, val[0]])


def test_split_jsonl_file_persists_valid_zero_leakage_splits(tmp_path: Path) -> None:
    splits = split_jsonl_file(
        "data/raw/seed_examples.jsonl",
        tmp_path,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert sum(len(rows) for rows in splits.values()) == 40
    assert_zero_family_leakage(splits["train"], splits["val"], splits["test"])


def test_assert_heldout_test_coverage_rejects_underrepresented_tactics_or_families() -> None:
    records = _build_fixture_records()
    with pytest.raises(AssertionError, match="below 25 positives"):
        assert_heldout_test_coverage(
            records,
            min_scam_families=4,
            min_benign_families=3,
            min_tactic_positives=25,
        )

    only_three_scam = [r for r in records if r.label == 0 or r.family_id in {"scam_fam_1", "scam_fam_2", "scam_fam_3"}]
    with pytest.raises(AssertionError, match="at least 4 scam families"):
        assert_heldout_test_coverage(only_three_scam, min_tactic_positives=1)


def test_processed_splits_exist_and_have_zero_leakage() -> None:
    train = load_and_validate_jsonl(Path("data/processed/train.jsonl"))
    val = load_and_validate_jsonl(Path("data/processed/val.jsonl"))
    test = load_and_validate_jsonl(Path("data/processed/test.jsonl"))
    test_heldout = load_and_validate_jsonl(Path("data/processed/test_heldout_families.jsonl"))

    assert len(train) + len(val) + len(test_heldout) == 1600
    assert len(test) == len(test_heldout)
    assert 250 <= len(test_heldout) <= 320
    assert_zero_family_leakage(train, val, test)
    assert_zero_family_leakage(train, val, test_heldout)

    tactic_counts = assert_heldout_test_coverage(
        test_heldout,
        min_scam_families=4,
        min_benign_families=3,
        min_tactic_positives=25,
    )
    assert set(tactic_counts.keys()) == set(ALLOWED_TACTICS)
    assert all(count >= 25 for count in tactic_counts.values())
