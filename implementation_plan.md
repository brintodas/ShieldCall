# ShieldCall BD — Week 2 Implementation Plan (Text Core, Decision Fusion & $0 Baselines)

## Goal
Build Week 2 of **ShieldCall BD** in `/Users/brintodas/Downloads/SheildCall BD` strictly adhering to `SPEC.md` and extending Week 1:
1. Update `implementation_plan.md` **first** (both in the Antigravity artifact directory and workspace root) before editing any other files.
2. Materialize `data/processed/test_heldout_families.jsonl` via `src/split_data.py` (while keeping `data/processed/test.jsonl` for Week 1 test compatibility) with verified zero `family_id` overlap across `train`, `val`, and `test_heldout_families`.
3. Implement `src/fusion.py` combining multi-label tactic probabilities (`support_impersonation`, `otp_pin_extraction`, `fake_urgency`, `wrong_number_refund`) with `src/rules.py` using the exact Green / Yellow / Red escalation thresholds in `SPEC.md` Section 3, plus `tests/test_fusion.py` covering every boundary condition.
4. Implement shared utilities (`src/text_utils.py` for Banglish normalization & text-view extraction; `src/metrics.py` for binary/multi-label metrics & p95 latency) used consistently across baselines, neural training, and zero-shot LLM evaluation.
5. Implement `src/baselines.py` evaluating (a) the naive keyword list baseline and (b) `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + `LogisticRegression` (`OneVsRestClassifier` for multi-label tactics + binary scam head) across `bangla_only`, `banglish_only`, and `combined` views on `data/processed/test_heldout_families.jsonl`, saving real metrics and per-sample CPU p95 latency (ms) to `results/baselines.json`.
6. Implement `src/train_classifier.py` (VRAM-friendly PyTorch/Transformers script for free >= 4 GB VRAM Kaggle/Colab GPUs) to fine-tune `csebuetnlp/banglabert` / `csebuetnlp/banglabert_small` and `csebuetnlp/banglishbert` with `BCEWithLogitsLoss`, strict `family_id` split verification, Banglish normalization benchmarking (`raw` vs `canonical`), optional `--ood-path` evaluation on `Xrenes/BanglaPhish-2026`, and output to `results/neural_eval.json` (only written when actual GPU/CPU training runs — never mocked).
7. Implement `src/eval_zeroshot_llm.py` for the $0 4-bit NF4 quantized `Qwen/Qwen2.5-7B-Instruct` zero-shot baseline (runnable on free Kaggle/Colab GPUs) saving real evaluation output to `results/zeroshot_llm.json` (never mocked locally).
8. Run `src/baselines.py` and `pytest -v` locally, inspect the real TF-IDF vs. naive keyword results, verify all tests pass, and append a comprehensive chronological Entry 2 to `BUILD_LOG.md` per `SPEC.md` Rule 6.

---

## Ordered Execution Steps

### Step 1: Update `implementation_plan.md` First (Before Editing Any Other Files)
1. Update `/Users/brintodas/.gemini/antigravity/brain/3533a467-7548-48d9-8f98-70de8efd1328/implementation_plan.md`.
2. Write the identical updated `implementation_plan.md` to `/Users/brintodas/Downloads/SheildCall BD/implementation_plan.md`.

### Step 2: Update `src/split_data.py` to Persist `data/processed/test_heldout_families.jsonl`
1. Edit `src/split_data.py` (`split_jsonl_file`) so that in addition to writing `train.jsonl`, `val.jsonl`, and `test.jsonl`, it also writes `test_heldout_families.jsonl` in `output_dir`, validates it via `load_and_validate_jsonl`, and verifies `assert_zero_family_leakage(reloaded_train, reloaded_val, reloaded_test_heldout)`.
2. Run `python3 -m src.split_data` so `data/processed/test_heldout_families.jsonl` is materialized on disk and validated.

### Step 3: Implement `src/fusion.py` & `tests/test_fusion.py`
1. Create `src/fusion.py` implementing exact `SPEC.md` Section 3 thresholds (`0.45`, `0.50`, `0.80`), `normalize_tactic_probs`, `compute_neural_score`, `FusionDecision`, and `fuse_decision`.
2. Create `tests/test_fusion.py` covering every boundary condition, tactic union, end-to-end integration with Bangla/Banglish prompts, and invalid input guards.

### Step 4: Implement Shared Text Normalization & Metrics Helpers (`src/text_utils.py`, `src/metrics.py`)
1. Create `src/text_utils.py` (`TEXT_VIEWS`, `BANGLISH_NORM_MODES`, `normalize_banglish`, `extract_record_text`, `filter_records_for_view`).
2. Create `src/metrics.py` (`encode_multilabel_tactics`, `compute_classification_metrics` with `scam_recall`, `benign_fpr`, `macro_f1`, `tactic_macro_f1`, and `p95_latency_ms`).

### Step 5: Implement `src/baselines.py`
1. Implement `NaiveKeywordBaseline` and `TfidfLogRegBaseline` (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + `LogisticRegression` + `OneVsRestClassifier`) across `bangla_only`, `banglish_only`, and `combined` views (plus `combined_with_rule_fusion`).
2. Evaluate on `data/processed/test_heldout_families.jsonl` with zero-leakage assertions and real per-sample CPU p95 latency measurement, saving to `results/baselines.json`.

### Step 6: Implement `src/train_classifier.py`
1. Reproducible PyTorch/Transformers multi-label fine-tuning script for `csebuetnlp/banglabert` / `csebuetnlp/banglabert_small` and `csebuetnlp/banglishbert` using `BCEWithLogitsLoss`, strict `family_id` split verification, `raw` vs `canonical` Banglish normalization benchmarking, optional `--ood-path` (`Xrenes/BanglaPhish-2026`), and output to `results/neural_eval.json` (only when actually executed).

### Step 7: Implement `src/eval_zeroshot_llm.py`
1. Reproducible 4-bit NF4 `Qwen/Qwen2.5-7B-Instruct` zero-shot evaluator runnable on free Kaggle/Colab GPUs, with unit-tested JSON prompt/parser and output to `results/zeroshot_llm.json` (only when actually executed).

### Step 8: Write Week 2 Tests, Run `src/baselines.py` & `pytest`, and Append Entry 2 to `BUILD_LOG.md`
1. Create `tests/test_baselines_and_pipeline.py`.
2. Run `python3 -m src.split_data`, `python3 -m src.baselines`, `--help` checks, and `python3 -m pytest -v`.
3. Inspect `results/baselines.json` and append full Entry 2 to `BUILD_LOG.md`.
