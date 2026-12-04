"""Leak-free family_id-grouped dataset splitting for ShieldCall BD."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from sklearn.model_selection import GroupShuffleSplit

from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl


def assert_zero_family_leakage(
    train: Sequence[SampleRecord],
    val: Sequence[SampleRecord],
    test: Sequence[SampleRecord],
) -> None:
    """Assert all splits are non-empty and share zero family_id or sample id overlap."""
    if not train or not val or not test:
        raise AssertionError(
            f"All splits must be non-empty (got train={len(train)}, val={len(val)}, test={len(test)})."
        )

    train_families = {r.family_id for r in train}
    val_families = {r.family_id for r in val}
    test_families = {r.family_id for r in test}

    tv_overlap = train_families & val_families
    tt_overlap = train_families & test_families
    vt_overlap = val_families & test_families

    if tv_overlap or tt_overlap or vt_overlap:
        raise AssertionError(
            "family_id leakage detected across splits: "
            f"train∩val={sorted(tv_overlap)}, "
            f"train∩test={sorted(tt_overlap)}, "
            f"val∩test={sorted(vt_overlap)}"
        )

    train_ids = {r.id for r in train}
    val_ids = {r.id for r in val}
    test_ids = {r.id for r in test}

    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise AssertionError("Duplicate sample id detected across splits.")


def count_tactic_positives(records: Sequence[SampleRecord]) -> dict[str, int]:
    """Count positive instances for each tactic in ALLOWED_TACTICS."""
    return {
        tactic: sum(1 for r in records if tactic in r.tactics)
        for tactic in ALLOWED_TACTICS
    }


def assert_heldout_test_coverage(
    test: Sequence[SampleRecord],
    *,
    min_scam_families: int = 4,
    min_benign_families: int = 3,
    min_tactic_positives: int = 25,
) -> dict[str, int]:
    """Assert held-out test split has enough scam/benign families and >= 25 positives per tactic."""
    scam_families = {r.family_id for r in test if r.label == 1}
    benign_families = {r.family_id for r in test if r.label == 0}

    if len(scam_families) < min_scam_families:
        raise AssertionError(
            f"Held-out test split must contain at least {min_scam_families} scam families, "
            f"got {len(scam_families)} ({sorted(scam_families)})."
        )
    if len(benign_families) < min_benign_families:
        raise AssertionError(
            f"Held-out test split must contain at least {min_benign_families} benign families, "
            f"got {len(benign_families)} ({sorted(benign_families)})."
        )

    tactic_counts = count_tactic_positives(test)
    deficient = {t: c for t, c in tactic_counts.items() if c < min_tactic_positives}
    if deficient:
        raise AssertionError(
            f"Held-out test split has tactics below {min_tactic_positives} positives: "
            f"{deficient} (all counts: {tactic_counts})."
        )
    return tactic_counts


def _group_split_indices(
    subset: Sequence[SampleRecord],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split a homogeneous or mixed subset strictly by family_id using GroupShuffleSplit."""
    groups = [r.family_id for r in subset]
    unique_families = set(groups)
    if len(unique_families) < 3:
        raise ValueError(
            f"Need at least 3 distinct family_id groups to split into train/val/test, got {len(unique_families)}."
        )

    holdout_ratio = val_ratio + test_ratio
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(gss_outer.split(subset, groups=groups))

    train_records = [subset[i] for i in train_idx]
    holdout_records = [subset[i] for i in holdout_idx]
    holdout_groups = [r.family_id for r in holdout_records]

    n_holdout_groups = len(set(holdout_groups))
    if n_holdout_groups < 2:
        raise ValueError(
            "Holdout split must contain at least 2 distinct family_id groups to separate val and test."
        )

    # When only 2 families are in holdout, allocate 1 to val and 1 to test so asymmetric ratios
    # (e.g. 0.13 / 0.17) never collapse val to 0 via math.ceil in GroupShuffleSplit.
    inner_test_size: int | float = 1 if n_holdout_groups == 2 else (test_ratio / holdout_ratio)
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=inner_test_size, random_state=seed + 1)
    val_idx, test_idx = next(gss_inner.split(holdout_records, groups=holdout_groups))

    val_records = [holdout_records[i] for i in val_idx]
    test_records = [holdout_records[i] for i in test_idx]
    return train_records, val_records, test_records


def _run_single_split(
    records: Sequence[SampleRecord],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    scam_records = [r for r in records if r.label == 1]
    benign_records = [r for r in records if r.label == 0]
    scam_families = {r.family_id for r in scam_records}
    benign_families = {r.family_id for r in benign_records}

    if len(scam_families) >= 3 and len(benign_families) >= 3:
        # Stratified by class at the family_id level so every split sees both scam and benign families.
        s_tr, s_va, s_te = _group_split_indices(scam_records, train_ratio, val_ratio, test_ratio, seed)
        b_tr, b_va, b_te = _group_split_indices(
            benign_records, train_ratio, val_ratio, test_ratio, seed + 100
        )
        train = sorted([*s_tr, *b_tr], key=lambda r: r.id)
        val = sorted([*s_va, *b_va], key=lambda r: r.id)
        test = sorted([*s_te, *b_te], key=lambda r: r.id)
        return train, val, test

    return _group_split_indices(list(records), train_ratio, val_ratio, test_ratio, seed)


def split_records(
    records: Sequence[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.13,
    test_ratio: float = 0.17,
    seed: int = 42,
    *,
    enforce_heldout_coverage: bool | None = None,
    min_test_scam_families: int = 4,
    min_test_benign_families: int = 3,
    min_test_tactic_positives: int = 25,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split validated SampleRecords into train/val/test with zero family_id overlap."""
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must all be > 0.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")
    if not records:
        raise ValueError("Cannot split an empty sequence of records.")

    # Verify each family_id has a consistent label so class-stratified group splitting never leaks.
    family_labels: dict[str, int] = {}
    for rec in records:
        prev = family_labels.get(rec.family_id)
        if prev is not None and prev != rec.label:
            raise ValueError(
                f"family_id '{rec.family_id}' contains mixed labels ({prev} and {rec.label})."
            )
        family_labels[rec.family_id] = rec.label

    should_enforce = (
        enforce_heldout_coverage if enforce_heldout_coverage is not None else len(records) >= 200
    )

    if not should_enforce:
        train, val, test = _run_single_split(records, train_ratio, val_ratio, test_ratio, seed)
    else:
        chosen: tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]] | None = None
        last_error: AssertionError | None = None
        for offset in range(128):
            cand_train, cand_val, cand_test = _run_single_split(
                records, train_ratio, val_ratio, test_ratio, seed + offset
            )
            try:
                assert_zero_family_leakage(cand_train, cand_val, cand_test)
                assert_heldout_test_coverage(
                    cand_test,
                    min_scam_families=min_test_scam_families,
                    min_benign_families=min_test_benign_families,
                    min_tactic_positives=min_test_tactic_positives,
                )
            except AssertionError as exc:
                last_error = exc
                continue

            # Ensure train and val also observe at least 1 positive per tactic when possible.
            train_tactics = count_tactic_positives(cand_train)
            val_tactics = count_tactic_positives(cand_val)
            if all(v > 0 for v in train_tactics.values()) and all(v > 0 for v in val_tactics.values()):
                chosen = (cand_train, cand_val, cand_test)
                break
            if chosen is None:
                chosen = (cand_train, cand_val, cand_test)

        if chosen is None:
            raise AssertionError(
                f"Could not find a zero-leakage family split meeting held-out test coverage: {last_error}"
            )
        train, val, test = chosen

    assert_zero_family_leakage(train, val, test)
    if should_enforce:
        assert_heldout_test_coverage(
            test,
            min_scam_families=min_test_scam_families,
            min_benign_families=min_test_benign_families,
            min_tactic_positives=min_test_tactic_positives,
        )
    if len(train) + len(val) + len(test) != len(records):
        raise AssertionError("Row count mismatch after splitting.")

    return train, val, test


def _write_jsonl(path: Path, records: Sequence[SampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def split_jsonl_file(
    input_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.13,
    test_ratio: float = 0.17,
    seed: int = 42,
    *,
    enforce_heldout_coverage: bool | None = None,
    min_test_scam_families: int = 4,
    min_test_benign_families: int = 3,
    min_test_tactic_positives: int = 25,
) -> dict[str, list[SampleRecord]]:
    """Load and validate JSONL input, split strictly by family_id, write and re-verify outputs."""
    records = load_and_validate_jsonl(input_path)
    should_enforce = (
        enforce_heldout_coverage if enforce_heldout_coverage is not None else len(records) >= 200
    )
    train, val, test = split_records(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        enforce_heldout_coverage=should_enforce,
        min_test_scam_families=min_test_scam_families,
        min_test_benign_families=min_test_benign_families,
        min_test_tactic_positives=min_test_tactic_positives,
    )

    out_dir = Path(output_dir)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_path = out_dir / "test.jsonl"
    heldout_test_path = out_dir / "test_heldout_families.jsonl"

    _write_jsonl(train_path, train)
    _write_jsonl(val_path, val)
    _write_jsonl(test_path, test)
    _write_jsonl(heldout_test_path, test)

    # Re-load from disk and assert zero leakage (and held-out coverage when enabled).
    reloaded_train = load_and_validate_jsonl(train_path)
    reloaded_val = load_and_validate_jsonl(val_path)
    reloaded_test = load_and_validate_jsonl(test_path)
    reloaded_heldout_test = load_and_validate_jsonl(heldout_test_path)
    assert_zero_family_leakage(reloaded_train, reloaded_val, reloaded_test)
    assert_zero_family_leakage(reloaded_train, reloaded_val, reloaded_heldout_test)
    if should_enforce:
        assert_heldout_test_coverage(
            reloaded_heldout_test,
            min_scam_families=min_test_scam_families,
            min_benign_families=min_test_benign_families,
            min_tactic_positives=min_test_tactic_positives,
        )

    return {"train": reloaded_train, "val": reloaded_val, "test": reloaded_test}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split ShieldCall BD JSONL dataset strictly by family_id with zero overlap."
    )
    parser.add_argument(
        "--input",
        default="data/raw/full_corpus.jsonl",
        help="Input JSONL file path (default: data/raw/full_corpus.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Output directory for train/val/test JSONL files (default: data/processed).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.13)
    parser.add_argument("--test-ratio", type=float, default=0.17)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    splits = split_jsonl_file(
        input_path=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    for split_name, rows in splits.items():
        scam_count = sum(1 for r in rows if r.label == 1)
        benign_count = len(rows) - scam_count
        families = sorted({r.family_id for r in rows})
        tactics = count_tactic_positives(rows)
        print(
            f"{split_name}: rows={len(rows)}, scam={scam_count}, "
            f"benign={benign_count}, families={len(families)} ({', '.join(families)})"
        )
        print(f"  tactic_positives={tactics}")
    print("ZERO-LEAKAGE CHECK PASSED: 0 overlapping family_id values across train/val/test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
