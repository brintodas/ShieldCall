# ShieldCall BD — Full-Scale (~1,600-Row) Dataset, Tactic-Guaranteed Holdout Splits & BanglaPhish-2026 OOD Plan

## Goal
Scale **ShieldCall BD** from the 40-row starter seed to a balanced **1,600-row** corpus (`800` scam + `800` hard-negative benign) with zero `family_id` leakage, guaranteed per-tactic test support (`>= 25` positive examples for every tactic), out-of-the-box `Xrenes/BanglaPhish-2026` OOD test-split ingestion, updated full-scale classical baselines in `results/baselines.json`, full `pytest` verification, and complete chronological documentation in `BUILD_LOG.md`.

---

## Ordered Execution Steps

### Step 1: Update `implementation_plan.md` First (Before Editing Any Other Files)
1. Update `/Users/brintodas/.gemini/antigravity/brain/3533a467-7548-48d9-8f98-70de8efd1328/implementation_plan.md`.
2. Write the identical updated `implementation_plan.md` to `/Users/brintodas/Downloads/SheildCall BD/implementation_plan.md`.

### Step 2: Implement `src/build_dataset.py` & Generate `data/raw/full_corpus.jsonl` (1,600 Rows)
1. Keep `data/raw/seed_examples.jsonl` (`40` rows) untouched so all Week 1 seed-contract tests continue to pass and seed provenance is preserved.
2. Create `src/build_dataset.py` that deterministically (`--seed 42`) builds `data/raw/full_corpus.jsonl` containing **1,600 unique, schema-validated rows** (`800` scam across `20` distinct `family_id` templates × `40` rows + `800` hard-negative benign across `16` distinct `family_id` templates × `50` rows):
   - Preserves `reviewed_by_native` from any existing seed records loaded from `--seed-path` (`True` stays `True`), while setting `reviewed_by_native: false` on all newly generated rows (`SPEC.md` Rule 5).
   - Populates natural Bangla (`text_bn`), romanized Banglish (`text_banglish`), channel (`call_chunk` or `sms`), and validates every row with `src/schema.py`.
   - Verifies benign rule false-positive rate stays `<= 0.03` via `src/rules.py`.

### Step 3: Update `src/split_data.py` for Full-Scale Family Holdout & Per-Tactic Test Assertions
1. Add `assert_heldout_test_coverage(test, min_scam_families=4, min_benign_families=3, min_tactic_positives=25)` in `src/split_data.py`.
2. Update `split_records(...)` and `split_jsonl_file(...)` with default `--input data/raw/full_corpus.jsonl` and `--train-ratio 0.68 --val-ratio 0.13 --test-ratio 0.19` (~`310` test rows across `4` scam families and `3` benign families), searching deterministic `GroupShuffleSplit` seeds to satisfy zero `family_id` leakage, `>= 25` positive examples per tactic in `test_heldout_families.jsonl`, and non-zero tactic support in `train` and `val`.
3. Materialize `data/processed/{train,val,test,test_heldout_families}.jsonl`.

### Step 4: Implement `src/fetch_ood_banglaphish.py` & Generate `data/raw/banglaphish_ood.jsonl`
1. Download the official `Xrenes/BanglaPhish-2026` test split (`data/splits/test.jsonl`), verify its upstream SHA-256 checksum, transliterate `text_bn` to romanized `text_banglish`, map metadata to ShieldCall BD schema fields (`reviewed_by_native: false`), and save to `data/raw/banglaphish_ood.jsonl`.
2. Verify both `load_and_validate_jsonl("data/raw/banglaphish_ood.jsonl")` and `src.train_classifier.load_ood_records("data/raw/banglaphish_ood.jsonl")` pass out of the box.

### Step 5: Update Tests, Re-Run `src/baselines.py` & `pytest`, and Append Entry 5 to `BUILD_LOG.md`
1. Extend `tests/test_split_data.py` and `tests/test_baselines_and_pipeline.py` to test corpus generation, `assert_heldout_test_coverage`, `fetch_ood_banglaphish`, and full-scale split invariants.
2. Run `python3 -m src.baselines` and `python3 -m pytest -v`.
3. Append Entry 5 to `BUILD_LOG.md` with exact family counts, tactic distributions, commands, and full outputs.
