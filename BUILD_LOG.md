# ShieldCall BD — Build Journal (`BUILD_LOG.md`)

> Maintained per `SPEC.md` Section 1, Rule 6: chronological, study-friendly log of every file created/modified, exact environment & dependencies, exact terminal commands & outputs, plain-English explanations of micro-decisions, and any errors/fixes encountered.

---

## Entry 1 — 2026-12-04: Week 1 Core Foundation (Structure, Schema, Deterministic Rules, Seed Corpus, Zero-Leakage Splits)

### 1. Environment & Installed Dependencies
- **OS / Platform:** macOS (`darwin`)
- **Python Interpreter:** `/opt/anaconda3/bin/python3` (`Python 3.13.5`)
- **Core Packages Used:**
  - `pydantic==2.14.4` (strict JSONL schema validation)
  - `scikit-learn==1.6.1` (`GroupShuffleSplit` for leak-free `family_id` splitting)
  - `pytest==8.3.4` (with `pluggy-1.5.0`, `anyio-4.16.0`)

---

### 2. Folders & Files Created
| Path | Purpose |
| :--- | :--- |
| `implementation_plan.md` | Week 1 implementation plan written prior to editing project files. |
| `pyproject.toml` | Project metadata and `[tool.pytest.ini_options]` (`pythonpath = ["."]`, `testpaths = ["tests"]`). |
| `data/raw/` | Directory for unsplit raw/seed JSONL corpora. |
| `data/raw/seed_examples.jsonl` | 40-row starter corpus (20 scam rows across 10 `family_id`s + 20 benign hard-negative rows across 10 `family_id`s, all `reviewed_by_native: false`). |
| `data/processed/` | Directory for leak-free split outputs. |
| `data/processed/train.jsonl` | 28-row training split (14 scam, 14 benign, 14 unique `family_id`s). |
| `data/processed/val.jsonl` | 4-row validation split (2 scam, 2 benign, 2 unique `family_id`s). |
| `data/processed/test.jsonl` | 8-row test split (4 scam, 4 benign, 4 unique `family_id`s). |
| `results/.gitkeep` | Placeholder keeping `results/` tracked in git with zero mocked/hardcoded metric JSONs (`SPEC.md` Rule 3). |
| `src/__init__.py` | Package initialization (`__version__ = "0.1.0"`). |
| `src/schema.py` | Strict Pydantic v2 validator (`SampleRecord`, `SchemaValidationError`, `validate_record`, `load_and_validate_jsonl`, and CLI). |
| `src/rules.py` | Deterministic Bangla + Banglish rule engine (`RuleResult`, `normalize_digits`, `detect_otp_pin_request`, `detect_non_official_helpline`, `evaluate_rules`). |
| `src/split_data.py` | Family-grouped dataset splitter (`assert_zero_family_leakage`, `split_records`, `split_jsonl_file`, and CLI). |
| `tests/test_schema.py` | 21 unit tests covering valid records, strict rejection of invalid fields/types, duplicate IDs, mixed-label families, and `seed_examples.jsonl`. |
| `tests/test_rules.py` | 33 unit tests covering Bangla/Banglish OTP/PIN hits, fake helpline hits, dual-rule hits, benign family/merchant transfers, official helplines, anti-scam warnings, Banglish lexical traps, and 0/20 false positives on seed benign rows. |
| `tests/test_split_data.py` | 6 unit tests verifying zero `family_id` overlap across multiple random seeds, intact family grouping, leakage assertion failure modes, and persisted `data/processed/{train,val,test}.jsonl`. |

---

### 3. Plain-English Micro-Decisions

1. **Strict Pydantic v2 (`ConfigDict(extra="forbid", strict=True)`) + Explicit Bool Guard in `src/schema.py`:**
   - *Why:* In standard Python and non-strict Pydantic, `"1"` might coerce to `1`, `"false"` might coerce to `False`, and `True` equals `1` because `bool` subclasses `int`. Enabling `strict=True` plus an explicit `isinstance(value, bool)` check on `label` prevents silent type bugs in dataset files.
   - *Bangla Script Check:* Non-empty `text_bn` must contain at least one Bengali Unicode character (`\u0980`–`\u09FF`). Allowing `text_bn == ""` *only* when `text_banglish` is non-empty matches `SPEC.md` Section 2 for pure-Banglish messages (e.g., `seed_037`, `seed_038`).
   - *Cross-Field Rules:* Benign rows (`label == 0`) must have `tactics == []`, scam rows (`label == 1`) must have at least one tactic from `ALLOWED_TACTICS` without duplicates, all `id`s must be unique within a file, and a single `family_id` cannot mix `label=0` and `label=1`.

2. **Unicode NFC Normalization & Bengali Digit Mapping in `src/rules.py`:**
   - *Why:* Bangla text typed on different keyboards often mixes precomposed `য়` (`U+09DF`) and decomposed `য` + `়` (`U+09AF U+09BC`), and numbers appear in both `০১২৩৪৫৬৭৮৯` and `0123456789`. `normalize_digits()` applies `unicodedata.normalize("NFC", text)` and translates Bengali numerals to ASCII first so regexes stay compact and consistent.

3. **Two-Part Conjunction + Clause-Level Safety Guard for `detect_otp_pin_request`:**
   - *Why:* Flagging every mention of `পিন`, `pin`, or `otp` causes massive false positives on legitimate SMS warnings (`"আপনার পিন বা ওটিপি কখনো কাউকে বলবেন না"`) and unrelated Banglish words (`Pintu`, `pink`, `shopping`).
   - *How:* (a) Latin keywords use strict word boundaries (`\b`); (b) a credential term must co-occur with a solicitation/extraction verb (`বলেন`, `দিন`, `পাঠান`, `bolen`, `den`, `share koren`, etc.); and (c) the text is split into clauses so prohibitive warning clauses (`কাউকে ... বলবেন না`, `never share`, `kokhonoi diben na`) are skipped—while deceptive two-clause scams (`"কাউকে পিন বলবেন না, শুধু আমাদের ভেরিফিকেশন অফিসারকে পিনটা বলুন"`) still trigger on the second clause.

4. **Two-Part Conjunction for `detect_non_official_helpline`:**
   - *Why:* Millions of legitimate family and merchant messages contain both `bKash`/`বিকাশ` and a personal `01X` number (`"আম্মু আমার বিকাশ নাম্বার ০১৭১২৩৪৫৬৭৮ এ ২০০০ টাকা পাঠাও"`).
   - *How:* The rule triggers **only** when a Bangladeshi personal `013`–`019` mobile number (including `+880`/`880` prefixes and hyphen/space formatting) co-occurs with MFS domain context **and** an authority/support/account-freeze impersonation cue (`customer care`, `helpline`, `head office`, `কাস্টমার কেয়ার`, `হেড অফিস`, `একাউন্ট ব্লক`, etc.). Official 5-digit shortcodes (`16247`, `16167`, `16216`, `16268`) do not match the 11-digit `01X` pattern and therefore never trigger false positives.

5. **Class-Stratified `GroupShuffleSplit` in `src/split_data.py`:**
   - *Why:* Running a single global `GroupShuffleSplit` on small datasets can accidentally put all scam families into `train` and leave `val` or `test` with only benign families (or vice versa). Because every `family_id` has a single uniform `label`, running `GroupShuffleSplit` separately on scam families and benign families guarantees **both** zero `family_id` overlap across `train`/`val`/`test` **and** balanced scam + benign presence in every split.

6. **Seed Provenance (`reviewed_by_native: false`) & Complementary Rule Coverage:**
   - All 40 seed rows in `data/raw/seed_examples.jsonl` keep `"reviewed_by_native": false` until manually reviewed by a native Bangla speaker (`SPEC.md` Rule 5).
   - Running `evaluate_rules` across `seed_examples.jsonl` produced **18/20 scam hits** and **0/20 benign false positives**. The 2 scam rows not flagged by deterministic rules (`seed_003` and `seed_004`) are pure `wrong_number_refund` + `fake_urgency` baits without OTP/PIN asks or fake helpline numbers—demonstrating why the Week 2 BanglaBERT/BanglishBERT neural classifier is required alongside the rule gate.

---

### 4. Exact Terminal Commands & Outputs

#### Command 1 — Environment Check
```bash
python3 --version && python3 -m pytest --version
python3 -c "import pydantic, sklearn; print('pydantic:', pydantic.__version__, 'sklearn:', sklearn.__version__)"
```
Output:
```text
Python 3.13.5
pytest 8.3.4
pydantic: 2.14.4 sklearn: 1.6.1
```

#### Command 2 — Family-Grouped Dataset Split & Schema Validation
```bash
python3 -m src.split_data && python3 -m src.schema data/raw/seed_examples.jsonl data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl
```
Output:
```text
train: rows=28, scam=14, benign=14, families=14 (benign_fam_01_family_transfer, benign_fam_02_delivery_cod, benign_fam_03_official_advisory, benign_fam_04_security_warning, benign_fam_05_rent_bills, benign_fam_06_urgent_recharge, benign_fam_10_merchant_payment, scam_fam_01_fake_freeze, scam_fam_03_fake_helpline, scam_fam_04_lottery_bonus, scam_fam_05_kyc_officer, scam_fam_07_refund_code_trick, scam_fam_08_hack_scare_helpline, scam_fam_10_stipend_officer)
val: rows=4, scam=2, benign=2, families=2 (benign_fam_09_pure_banglish, scam_fam_02_wrong_number)
test: rows=8, scam=4, benign=4, families=4 (benign_fam_07_friends_split, benign_fam_08_tuition_fee, scam_fam_06_deceptive_warning, scam_fam_09_cashback_pin)
ZERO-LEAKAGE CHECK PASSED: 0 overlapping family_id values across train/val/test.
VALID data/raw/seed_examples.jsonl: rows=40, scam=20, benign=20, families=20, reviewed_by_native=0
VALID data/processed/train.jsonl: rows=28, scam=14, benign=14, families=14, reviewed_by_native=0
VALID data/processed/val.jsonl: rows=4, scam=2, benign=2, families=2, reviewed_by_native=0
VALID data/processed/test.jsonl: rows=8, scam=4, benign=4, families=4, reviewed_by_native=0
```

#### Command 3 — Full `pytest` Suite
```bash
python3 -m pytest -v
```
Output summary (all 60 tests passed in 0.96s):
```text
platform darwin -- Python 3.13.5, pytest-8.3.4, pluggy-1.5.0 -- /opt/anaconda3/bin/python3
cachedir: .pytest_cache
rootdir: <workspace>
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 60 items

tests/test_rules.py: 33 passed
tests/test_schema.py: 21 passed
tests/test_split_data.py: 6 passed

============================== 60 passed in 0.96s ==============================
```

#### Command 4 — Seed Corpus Rule Coverage Inspection
```bash
python3 -c "
from src.schema import load_and_validate_jsonl
from src.rules import evaluate_rules
recs = load_and_validate_jsonl('data/raw/seed_examples.jsonl')
scam_hits = [r.id for r in recs if r.label == 1 and evaluate_rules(text_bn=r.text_bn, text_banglish=r.text_banglish).triggered]
scam_misses = [r.id for r in recs if r.label == 1 and not evaluate_rules(text_bn=r.text_bn, text_banglish=r.text_banglish).triggered]
benign_fps = [r.id for r in recs if r.label == 0 and evaluate_rules(text_bn=r.text_bn, text_banglish=r.text_banglish).triggered]
print('Scam rule hits:', len(scam_hits), scam_hits)
print('Scam rule misses (non-OTP/helpline tactics like wrong_number_refund):', len(scam_misses), scam_misses)
print('Benign false positives:', len(benign_fps), benign_fps)
"
```
Output:
```text
Scam rule hits: 18 ['seed_001', 'seed_002', 'seed_005', 'seed_006', 'seed_007', 'seed_008', 'seed_009', 'seed_010', 'seed_011', 'seed_012', 'seed_013', 'seed_014', 'seed_015', 'seed_016', 'seed_017', 'seed_018', 'seed_019', 'seed_020']
Scam rule misses (non-OTP/helpline tactics like wrong_number_refund): 2 ['seed_003', 'seed_004']
Benign false positives: 0 []
```

---

### 5. Errors / Failures Encountered
- None during Week 1 implementation or test execution; all schema checks, split leakage assertions, and 60 unit tests passed on the first run.


---

## Entry 2 — 2026-12-04: Week 2 Text Core, Decision Fusion & $0 Baselines

### 1. Environment & Dependency Status
- **OS / Platform:** macOS (`darwin`)
- **Python Interpreter:** `/opt/anaconda3/bin/python3` (`Python 3.13.5`)
- **Installed Local Packages Used:**
  - `numpy==2.1.3`
  - `scipy==1.15.3`
  - `scikit-learn==1.6.1`
  - `pydantic==2.14.4`
  - `pytest==8.3.4` (with `pluggy-1.5.0`, `anyio-4.16.0`)
- **GPU-Only Dependencies (deferred to free Kaggle/Colab T4 runtimes):**
  - `torch`, `transformers`, `datasets` (for `src/train_classifier.py`)
  - `bitsandbytes`, `accelerate` (for `src/eval_zeroshot_llm.py`)
  - Confirmed `results/neural_eval.json` and `results/zeroshot_llm.json` are **NOT** created or mocked locally (`SPEC.md` Rule 3).

---

### 2. Folders & Files Created or Modified
| Path | Action | Purpose |
| :--- | :--- | :--- |
| `implementation_plan.md` | Modified | Updated with the full Week 2 implementation plan before editing any source/test files. |
| `src/split_data.py` | Modified | Updated `split_jsonl_file()` to also write and zero-leakage verify `data/processed/test_heldout_families.jsonl` alongside `test.jsonl`. |
| `data/processed/test_heldout_families.jsonl` | Created | Held-out family test split (8 rows: 4 scam, 4 benign across 4 held-out `family_id`s, zero overlap with `train.jsonl` / `val.jsonl`). |
| `src/fusion.py` | Created | Hybrid rule + multi-label neural decision fusion implementing exact `SPEC.md` Section 3 Green/Yellow/Red thresholds (`RULE_PLUS_NEURAL_RED_THRESHOLD = 0.45`, `NEURAL_ONLY_YELLOW_THRESHOLD = 0.50`, `NEURAL_ONLY_RED_THRESHOLD = 0.80`). |
| `src/text_utils.py` | Created | Shared text-view extraction (`bangla_only`, `banglish_only`, `combined`) and Banglish normalization (`raw` vs `canonical`). |
| `src/metrics.py` | Created | Shared binary + multi-label metric computation (`scam_recall`, `benign_fpr`, `macro_f1`, `per_tactic_f1`, `tactic_macro_f1`, and `p50`/`p95`/`mean` latency in ms). |
| `src/baselines.py` | Created | Evaluates `$0` classical baselines — `(a) NaiveKeywordBaseline` and `(b) TfidfLogRegBaseline` (`TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` + binary `LogisticRegression` + `OneVsRestClassifier(LogisticRegression)` for 4 tactics) — across all 3 views + rule fusion, writing `results/baselines.json`. |
| `results/baselines.json` | Created | Real, unmocked baseline benchmark output generated by `python3 -m src.baselines`. |
| `src/train_classifier.py` | Created | VRAM-friendly (`>= 4 GB` CUDA GPU) PyTorch/Transformers script to fine-tune `csebuetnlp/banglabert`, `csebuetnlp/banglabert_small`, and `csebuetnlp/banglishbert` with `BCEWithLogitsLoss(pos_weight=...)`, strict `family_id` split loading, `raw` vs `canonical` Banglish normalization benchmarking, and optional `--ood-path` evaluation (`Xrenes/BanglaPhish-2026`), saving to `results/neural_eval.json` only when executed. |
| `src/eval_zeroshot_llm.py` | Created | `$0` 4-bit NF4 quantized `Qwen/Qwen2.5-7B-Instruct` zero-shot baseline script (Kaggle/Colab GPU), including pure-Python prompt builder and defensive JSON output parser (`parse_llm_json_prediction`), saving to `results/zeroshot_llm.json` only when executed. |
| `tests/test_fusion.py` | Created | 23 unit/boundary/integration tests verifying every Green/Yellow/Red threshold, tactic union, binary override, and invalid-probability guards. |
| `tests/test_baselines_and_pipeline.py` | Created | 7 tests verifying Banglish normalization, metric calculation, end-to-end `src/baselines.py`, OOD JSONL/CSV loading, zero-shot JSON parsing, CLI `--help`, and missing-GPU dependency guards without mocked outputs. |

---

### 3. Plain-English Micro-Decisions

1. **Exact Escalation Boundaries in `src/fusion.py`:**
   - *Why:* A deterministic rule hit (explicit OTP/PIN ask or `01X` helpline impersonation) is high-precision evidence, so `RULE_PLUS_NEURAL_RED_THRESHOLD = 0.45` lowers the bar for a **Red** alert from `0.80` down to `0.45`, and escalates to **Yellow** even when the neural score is `< 0.45`. Conversely, when no rule triggers (e.g., pure `wrong_number_refund` urgency without explicit OTP keywords), the neural model alone triggers **Yellow** at `0.50–0.7999` and **Red** at `>= 0.80`, keeping `< 0.50` **Green**.
   - *Design choice:* `normalize_tactic_probs()` explicitly rejects booleans (`True`/`False`), `NaN`/`inf`, negative or `> 1.0` values, and unknown tactic names so silent score corruption cannot mask threshold bugs. `active_tactics` takes the canonical union of tactics exceeding the active threshold (`0.45` when rules fire, `0.50` otherwise) and `rule_result.inferred_tactics`.

2. **Why `src/baselines.py` Includes Both Binary and `OneVsRestClassifier` Multi-Label Heads:**
   - *Why:* `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))` captures subword character morphology across both Bengali Unicode and noisy romanized Banglish spellings without needing an external tokenizer. Using a dedicated binary `LogisticRegression` alongside `OneVsRestClassifier(LogisticRegression)` for the 4 tactics lets us compute both overall `scam_recall` / `benign_fpr` / `macro_f1` and per-tactic `tactic_macro_f1`, and feed calibrated tactic probabilities into `src/fusion.py`.
   - *What the real run revealed:* On `data/processed/test_heldout_families.jsonl`, `naive_keyword` reached `1.000` recall but suffered `0.250` FPR on `bangla_only` and `0.500` FPR on `banglish_only`/`combined` (substring collisions like `"pin"` inside `"Pintu"` and `"office"` in tuition fee messages). `tfidf_char_wb_logreg` eliminated all false positives (`benign_fpr = 0.000` on all 3 views, `macro_f1 = 0.873`) and improved `otp_pin_extraction` F1 from `0.400` (`bangla_only`) and `0.667` (`banglish_only`) to `0.857` (`combined`). Pairing TF-IDF with `src/fusion.py` (`combined_with_rule_fusion`) lifted recall from `0.750` to `1.000` while maintaining `0.000` FPR (`1.000 macro_f1`) at `1.779 ms` CPU p95 latency.

3. **Why `BCEWithLogitsLoss(pos_weight=...)` and `grad_accum_steps` in `src/train_classifier.py`:**
   - *Why:* Scam tactics are multi-label (a single message can combine `support_impersonation`, `fake_urgency`, and `otp_pin_extraction`), and individual tactics like `wrong_number_refund` are rarer than `otp_pin_extraction`. `BCEWithLogitsLoss` treats each of the 4 tactics as an independent binary logit while `pos_weight` (clamped `[1.0, 10.0]`) prevents rare tactics from being ignored. Using `max_length=128`, `batch_size=8`, `grad_accum_steps=2`, and FP16 AMP keeps peak VRAM well within free 4 GB+ Kaggle/Colab GPUs.
   - *Banglish Normalization Benchmark:* `train_classifier.py` runs both `raw` and `canonical` (`normalize_banglish`) on `banglish_only` and `combined` across `csebuetnlp/banglabert` and `csebuetnlp/banglishbert` (skipping redundant `canonical` runs on `bangla_only`), directly addressing the `SPEC.md` requirement to measure tokenizer sensitivity rather than assuming one wins.

4. **Defensive JSON Parsing & 4-Bit NF4 Quantization in `src/eval_zeroshot_llm.py`:**
   - *Why:* `Qwen2.5-7B-Instruct` fits inside a free 16 GB T4 GPU via `bitsandbytes` 4-bit NF4 double quantization (`~5–6 GB` VRAM). Zero-shot LLMs occasionally wrap JSON in Markdown fences or prose, so `parse_llm_json_prediction()` strips fences, extracts the JSON object, filters unknown tactics, clamps benign outputs to `tactics=[]`, and logs `parse_failures` instead of crashing mid-evaluation.

5. **Real Metrics Only (`SPEC.md` Rule 3):**
   - `results/baselines.json` contains real metrics measured locally. `results/neural_eval.json` and `results/zeroshot_llm.json` do not exist locally because `torch`/`transformers`/`bitsandbytes` + CUDA GPU are not installed on this macOS CPU environment; both scripts raise clear `RuntimeError` messages rather than emitting placeholder numbers.

---

### 4. Exact Terminal Commands & Full Outputs

#### Command 1 — Dependency Availability Check
```bash
python3 -c "
for pkg in ('numpy', 'scipy', 'sklearn', 'torch', 'transformers', 'datasets'):
    try:
        m = __import__(pkg)
        print(pkg, getattr(m, '__version__', 'installed'))
    except ImportError:
        print(pkg, 'NOT INSTALLED')
"
```
Output:
```text
numpy 2.1.3
scipy 1.15.3
sklearn 1.6.1
torch NOT INSTALLED
transformers NOT INSTALLED
datasets NOT INSTALLED
```

#### Command 2 — Materialize & Validate `data/processed/test_heldout_families.jsonl`
```bash
python3 -m src.split_data && python3 -m src.schema data/processed/test_heldout_families.jsonl
```
Output:
```text
train: rows=28, scam=14, benign=14, families=14 (benign_fam_01_family_transfer, benign_fam_02_delivery_cod, benign_fam_03_official_advisory, benign_fam_04_security_warning, benign_fam_05_rent_bills, benign_fam_06_urgent_recharge, benign_fam_10_merchant_payment, scam_fam_01_fake_freeze, scam_fam_03_fake_helpline, scam_fam_04_lottery_bonus, scam_fam_05_kyc_officer, scam_fam_07_refund_code_trick, scam_fam_08_hack_scare_helpline, scam_fam_10_stipend_officer)
val: rows=4, scam=2, benign=2, families=2 (benign_fam_09_pure_banglish, scam_fam_02_wrong_number)
test: rows=8, scam=4, benign=4, families=4 (benign_fam_07_friends_split, benign_fam_08_tuition_fee, scam_fam_06_deceptive_warning, scam_fam_09_cashback_pin)
ZERO-LEAKAGE CHECK PASSED: 0 overlapping family_id values across train/val/test.
VALID data/processed/test_heldout_families.jsonl: rows=8, scam=4, benign=4, families=4, reviewed_by_native=0
```

#### Command 3 — Run Classical Baselines (`src/baselines.py`), GPU CLI `--help` Checks & Full `pytest` Suite
```bash
python3 -m src.baselines && python3 -m src.train_classifier --help >/dev/null && python3 -m src.eval_zeroshot_llm --help >/dev/null && python3 -m pytest -v
```
Output (`src/baselines.py`):
```text
Evaluated held-out test split: data/processed/test_heldout_families.jsonl (rows=8)
Model                    | View                       | Recall |    FPR | MacroF1 |  TacF1 | p95(ms)
----------------------------------------------------------------------------------------------------
naive_keyword            | bangla_only                |  1.000 |  0.250 |   0.873 |  0.472 |   0.011
naive_keyword            | banglish_only              |  1.000 |  0.500 |   0.733 |  0.450 |   0.013
naive_keyword            | combined                   |  1.000 |  0.500 |   0.733 |  0.450 |   0.015
tfidf_char_wb_logreg     | bangla_only                |  0.750 |  0.000 |   0.873 |  0.100 |   1.071
tfidf_char_wb_logreg     | banglish_only              |  0.750 |  0.000 |   0.873 |  0.167 |   0.863
tfidf_char_wb_logreg     | combined                   |  0.750 |  0.000 |   0.873 |  0.214 |   1.284
tfidf_char_wb_logreg     | combined_with_rule_fusion  |  1.000 |  0.000 |   1.000 |  0.350 |   1.779
Saved real baseline metrics to results/baselines.json
```
Output (`pytest -v`):
```text
platform darwin -- Python 3.13.5, pytest-8.3.4, pluggy-1.5.0 -- /opt/anaconda3/bin/python3
cachedir: .pytest_cache
rootdir: <workspace>
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 90 items

tests/test_baselines_and_pipeline.py: 7 passed
tests/test_fusion.py: 23 passed
tests/test_rules.py: 33 passed
tests/test_schema.py: 21 passed
tests/test_split_data.py: 6 passed

============================== 90 passed in 3.70s ==============================
```

---

### 5. Errors / Failures Encountered
- None during Week 2 implementation or test verification; `src/split_data.py`, `src/baselines.py`, CLI help checks, and all 90 unit/integration tests passed on the first run.


---

## Entry 3 — 2026-12-04: Git Repository Initialization & GitHub Remote Setup

### 1. Files Created
- `.gitignore`: excludes `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.DS_Store`, `.venv/`, `venv/`, `models/`, and `*.onnx` so local caches and large future model artifacts are not committed to GitHub.

### 2. Commands Executed
```bash
git init -b main
git remote add origin https://github.com/brintodas/ShieldCall.git
git add .
git commit -m "Build Weeks 1-2: schema, deterministic rules, fusion, splits, and baselines"
git push -u origin main
```

### 3. Output & Authentication Status
- Committed **28 files** on branch `main` (`72a3efa`: `Build Weeks 1-2: schema, deterministic rules, fusion, splits, and baselines`).
- `git push -u origin main` returned exit code `128`:
  ```text
  remote: Invalid username or token. Password authentication is not supported for Git operations.
  fatal: Authentication failed for 'https://github.com/brintodas/ShieldCall.git/'
  ```
- SSH check (`ssh -T -o BatchMode=yes git@github.com`) also returned `Permission denied (publickey)`.
- **Resolution for User:** Authenticate locally with either a GitHub Personal Access Token (over HTTPS) or add `~/.ssh/id_ed25519.pub` to GitHub SSH settings and run `git push -u origin main`.


---

## Entry 4 — 2026-12-04: GitHub Push via `gh` HTTPS Authentication (Port 22 SSH Timeout Resolution)

### 1. Issue Encountered & Root Cause
- When `origin` was pointed to SSH (`git@github.com:brintodas/ShieldCall.git`), pushing timed out on port 22:
  ```text
  ssh: connect to host github.com port 22: Operation timed out
  fatal: Could not read from remote repository.
  ```
- Outbound TCP port 22 is blocked on the current network, while `gh` CLI (`github.com` account `brintodas`) was already authenticated over HTTPS (`repo`, `workflow`, `gist`, `read:org` scopes).

### 2. Resolution & Exact Commands
```bash
git remote set-url origin https://github.com/brintodas/ShieldCall.git
gh auth setup-git
git add BUILD_LOG.md
git commit -m "Document GitHub HTTPS push setup via gh CLI"
git push -u origin main
```


---

## Entry 5 — 2026-12-04: Full-Scale 1,600-Row Corpus, Tactic-Guaranteed Family Splits & BanglaPhish-2026 OOD Ingestion

### 1. Environment & Dependencies
- **Python Interpreter:** `/opt/anaconda3/bin/python3` (`Python 3.13.5`)
- **Packages Used:** `pydantic==2.14.4`, `scikit-learn==1.6.1`, `numpy==2.1.3`, `scipy==1.15.3`, `requests==2.32.3`, `pytest==8.3.4`

---

### 2. Folders & Files Created or Modified
| Path | Action | Purpose |
| :--- | :--- | :--- |
| `implementation_plan.md` | Modified | Updated plan for scaling to 1,600 rows, tactic-guaranteed splits, and `BanglaPhish-2026` OOD normalization prior to code edits. |
| `src/build_dataset.py` | Created | Deterministically generates the 1,600-row balanced Bangla + Banglish corpus (`800` scam across `20` families, `800` hard-negative benign across `16` families), preserving seed `reviewed_by_native` flags and tagging all new rows `reviewed_by_native: false`. |
| `data/raw/full_corpus.jsonl` | Created | 1,600 schema-validated records (`800` scam, `800` benign, `800` `call_chunk`, `800` `sms`, `0/800` deterministic rule benign FPs). |
| `src/rules.py` | Modified | Added em-dash/en-dash (`—`, `–`) to `_CLAUSE_SPLIT_RE` and word-end boundary `বল(?=$\|[\s।.,!?;:—–-])` to prevent `"বল"` matching inside `"বলছি"` ("I am speaking"). |
| `src/split_data.py` | Modified | Added `count_tactic_positives()` and `assert_heldout_test_coverage()` (requiring `>= 4` scam families, `>= 3` benign families, `>= 25` positives per tactic in held-out test), defaulted CLI to `data/raw/full_corpus.jsonl` (`0.70 / 0.13 / 0.17`), and fixed `_group_split_indices()` when `n_holdout_groups == 2`. |
| `data/processed/train.jsonl` | Modified | 1,070 rows (`520` scam, `550` benign, `24` families). |
| `data/processed/val.jsonl` | Modified | 220 rows (`120` scam, `100` benign, `5` families). |
| `data/processed/test.jsonl` & `data/processed/test_heldout_families.jsonl` | Modified | 310 rows (`160` scam across `4` families + `150` benign across `3` families = `7` held-out families; `0` overlap with `train` or `val`). |
| `src/fetch_ood_banglaphish.py` | Created | Downloads `Xrenes/BanglaPhish-2026` `data/splits/test.jsonl`, verifies upstream SHA-256, transliterates `text_bn` to romanized `text_banglish`, maps metadata to ShieldCall BD schema (`reviewed_by_native: false`), and saves `data/raw/banglaphish_ood.jsonl`. |
| `data/raw/banglaphish_ood.jsonl` | Created | 900 normalized `BanglaPhish-2026` test samples (`450` scam, `450` legitimate across `30` domain families), compatible with both `src/schema.py` and `src/train_classifier.py --ood-path data/raw/banglaphish_ood.jsonl`. |
| `results/baselines.json` | Modified | Real full-scale baseline metrics evaluated on the 310-row `test_heldout_families.jsonl`. |
| `tests/test_rules.py`, `tests/test_split_data.py`, `tests/test_baselines_and_pipeline.py` | Modified | Added unit/integration coverage for em-dash safety warnings, `assert_heldout_test_coverage`, `full_corpus.jsonl` balance/provenance, and `fetch_ood_banglaphish.py`. |

---

### 3. Exact Family & Tactic Distributions

#### `data/raw/full_corpus.jsonl` (`1,600` rows: `800` scam / `20` families, `800` benign / `16` families)
- **Tactic positives:** `support_impersonation: 519`, `otp_pin_extraction: 520`, `fake_urgency: 518`, `wrong_number_refund: 240`
- **Channels:** `call_chunk: 800`, `sms: 800`
- **Scam families (`40` rows each):**
  `scam_fam_01_fake_freeze`, `scam_fam_02_wrong_number`, `scam_fam_03_fake_helpline`, `scam_fam_04_lottery_bonus`, `scam_fam_05_kyc_officer`, `scam_fam_06_deceptive_warning`, `scam_fam_07_refund_code_trick`, `scam_fam_08_hack_scare_helpline`, `scam_fam_09_cashback_pin`, `scam_fam_10_stipend_officer`, `scam_fam_11_agent_wrong_cashin`, `scam_fam_12_remittance_release_pin`, `scam_fam_13_sim_clone_block`, `scam_fam_14_double_charge_refund`, `scam_fam_15_loan_approval_pin`, `scam_fam_16_wrong_recharge_plea`, `scam_fam_17_tax_vat_freeze`, `scam_fam_18_eid_salami_otp_bait`, `scam_fam_19_overpayment_return_scam`, `scam_fam_20_limit_upgrade_officer`
- **Benign families (`50` rows each):**
  `benign_fam_01_family_transfer`, `benign_fam_02_delivery_cod`, `benign_fam_03_official_advisory`, `benign_fam_04_security_warning`, `benign_fam_05_rent_bills`, `benign_fam_06_urgent_recharge`, `benign_fam_07_friends_split`, `benign_fam_08_tuition_fee`, `benign_fam_09_pure_banglish`, `benign_fam_10_merchant_payment`, `benign_fam_11_honest_wrong_number_check`, `benign_fam_12_salary_wage_payout`, `benign_fam_13_bus_train_ticket`, `benign_fam_14_charity_zakat_donation`, `benign_fam_15_cashout_agent_normal`, `benign_fam_16_ecommerce_order_confirm`

#### Zero-Leakage Splits (`data/processed/`)
- **`train.jsonl` (`1,070` rows — `520` scam, `550` benign, `24` families):**
  - Tactics: `{'support_impersonation': 399, 'otp_pin_extraction': 320, 'fake_urgency': 358, 'wrong_number_refund': 160}`
  - Benign (`11` families × `50`): `benign_fam_01_family_transfer`, `benign_fam_02_delivery_cod`, `benign_fam_03_official_advisory`, `benign_fam_04_security_warning`, `benign_fam_05_rent_bills`, `benign_fam_06_urgent_recharge`, `benign_fam_08_tuition_fee`, `benign_fam_11_honest_wrong_number_check`, `benign_fam_12_salary_wage_payout`, `benign_fam_13_bus_train_ticket`, `benign_fam_16_ecommerce_order_confirm`
  - Scam (`13` families × `40`): `scam_fam_03_fake_helpline`, `scam_fam_04_lottery_bonus`, `scam_fam_05_kyc_officer`, `scam_fam_07_refund_code_trick`, `scam_fam_08_hack_scare_helpline`, `scam_fam_10_stipend_officer`, `scam_fam_11_agent_wrong_cashin`, `scam_fam_13_sim_clone_block`, `scam_fam_14_double_charge_refund`, `scam_fam_15_loan_approval_pin`, `scam_fam_17_tax_vat_freeze`, `scam_fam_19_overpayment_return_scam`, `scam_fam_20_limit_upgrade_officer`
- **`val.jsonl` (`220` rows — `120` scam, `100` benign, `5` families):**
  - Tactics: `{'support_impersonation': 80, 'otp_pin_extraction': 80, 'fake_urgency': 120, 'wrong_number_refund': 40}`
  - Families: `benign_fam_09_pure_banglish` (`50`), `benign_fam_15_cashout_agent_normal` (`50`), `scam_fam_01_fake_freeze` (`40`), `scam_fam_02_wrong_number` (`40`), `scam_fam_12_remittance_release_pin` (`40`)
- **`test_heldout_families.jsonl` (`310` rows — `160` scam, `150` benign, `7` families):**
  - Tactics: `{'support_impersonation': 40, 'otp_pin_extraction': 120, 'fake_urgency': 40, 'wrong_number_refund': 40}` (every tactic `>= 25`)
  - Families: `benign_fam_07_friends_split` (`50`), `benign_fam_10_merchant_payment` (`50`), `benign_fam_14_charity_zakat_donation` (`50`), `scam_fam_06_deceptive_warning` (`40`), `scam_fam_09_cashback_pin` (`40`), `scam_fam_16_wrong_recharge_plea` (`40`), `scam_fam_18_eid_salami_otp_bait` (`40`)

#### `data/raw/banglaphish_ood.jsonl` (`900` rows — `450` scam, `450` benign, `30` domain families × `30` rows)
- Source: `https://raw.githubusercontent.com/Xrenes/BanglaPhish-2026/main/data/splits/test.jsonl`
- Verified SHA-256: `3027127d303c5cafe80288dc173aa952343dd4671d024f508740e3279a067c78`
- Inferred tactic counts: `{'support_impersonation': 278, 'otp_pin_extraction': 362, 'fake_urgency': 305, 'wrong_number_refund': 53}`

---

### 4. Plain-English Micro-Decisions & Errors Fixed
1. **Substring Bug Caught in `src/rules.py` (`"বল"` inside `"বলছি"`):**
   - *Error encountered:* Initial `full_corpus.jsonl` generation showed `12/800` (`1.5%`) benign FPs, all on `benign_fam_04_security_warning` rows containing `"থেকে বলছি—ফোনে কেউ যদি বিকাশ পিন বা ভেরিফিকেশন কোড জানতে চায়, কখনোই দিবেন না।"`. The solicitation regex matched `"বল"` inside `"বলছি"` ("I am speaking") and did not split on em-dash `—`.
   - *Fix:* Added `—`/`–` to `_CLAUSE_SPLIT_RE` and required a word boundary after `"বল"` (`বল(?=$|[\s।.,!?;:—–-])`). Benign rule FPs dropped from `12/800` to **`0/800` (`0.0000%`)**.
2. **Holdout Split Ratio (`0.70 / 0.13 / 0.17`) & `n_holdout_groups == 2` Guard in `src/split_data.py`:**
   - *Why `0.70 / 0.13 / 0.17`:* With `20` scam families (`40` rows each) and `16` benign families (`50` rows each), `0.13 + 0.17 = 0.30` puts `6` scam and `5` benign families into holdout, and `0.17 / 0.30` yields `4` scam families (`160` rows) + `3` benign families (`150` rows) = **`310` test rows** with `>= 40` positives on every tactic.
   - *Error encountered:* Using asymmetric `val_ratio=0.13, test_ratio=0.17` on the small 6-family unit-test fixture (`n_holdout_groups=2`) caused `sklearn`'s `GroupShuffleSplit` (`math.ceil(2 * 0.5667) = 2`) to leave `0` validation groups (`ValueError`).
   - *Fix:* When `n_holdout_groups == 2`, `_group_split_indices()` sets `test_size=1` (1 family to val, 1 family to test), keeping both small fixtures and full-scale splits valid.
3. **Full-Scale Classical Baseline Gains (`results/baselines.json`):**
   - Scaling from `28` to `1,070` training rows boosted `tfidf_char_wb_logreg` (`combined`) from `0.750` recall / `0.214` tactic F1 up to **`0.938` recall**, **`0.000` benign FPR**, **`0.968` macro-F1**, and **`0.757` tactic macro-F1** (with `wrong_number_refund` F1 reaching `1.000`!).
   - In contrast, `naive_keyword` (`combined`) dropped to `0.875` recall and suffered `0.333` benign FPR (`0.770` macro-F1).
   - `tfidf_char_wb_logreg` + `src/fusion.py` (`combined_with_rule_fusion`) achieved **`1.000` recall**, **`0.000` FPR**, **`1.000` macro-F1**, and **`0.833` tactic macro-F1** at **`1.578 ms`** CPU p95 latency.

---

### 5. Exact Terminal Commands & Outputs

```bash
python3 -m src.build_dataset && python3 -m src.schema data/raw/full_corpus.jsonl
```
```text
WROTE data/raw/full_corpus.jsonl: total=1600, scam=800 (20 families), benign=800 (16 families), reviewed_by_native=0
Channels: {'call_chunk': 800, 'sms': 800}
Tactic positive counts: {'support_impersonation': 519, 'otp_pin_extraction': 520, 'fake_urgency': 518, 'wrong_number_refund': 240}
Deterministic rule benign FPs: 0/800 (0.0000%)
VALID data/raw/full_corpus.jsonl: rows=1600, scam=800, benign=800, families=36, reviewed_by_native=0
```

```bash
python3 -m src.split_data && python3 -m src.fetch_ood_banglaphish
```
```text
train: rows=1070, scam=520, benign=550, families=24 (...)
  tactic_positives={'support_impersonation': 399, 'otp_pin_extraction': 320, 'fake_urgency': 358, 'wrong_number_refund': 160}
val: rows=220, scam=120, benign=100, families=5 (...)
  tactic_positives={'support_impersonation': 80, 'otp_pin_extraction': 80, 'fake_urgency': 120, 'wrong_number_refund': 40}
test: rows=310, scam=160, benign=150, families=7 (...)
  tactic_positives={'support_impersonation': 40, 'otp_pin_extraction': 120, 'fake_urgency': 40, 'wrong_number_refund': 40}
ZERO-LEAKAGE CHECK PASSED: 0 overlapping family_id values across train/val/test.
SAVED data/raw/banglaphish_ood.jsonl: rows=900, scam=450, benign=450, families=30, sha256=3027127d303c5cafe80288dc173aa952343dd4671d024f508740e3279a067c78
```

```bash
python3 -m src.baselines && python3 -m pytest -v
```
```text
Evaluated held-out test split: data/processed/test_heldout_families.jsonl (rows=310)
Model                    | View                       | Recall |    FPR | MacroF1 |  TacF1 | p95(ms)
----------------------------------------------------------------------------------------------------
naive_keyword            | bangla_only                |  0.875 |  0.327 |   0.774 |  0.793 |   0.014
naive_keyword            | banglish_only              |  0.875 |  0.173 |   0.851 |  0.839 |   0.009
naive_keyword            | combined                   |  0.875 |  0.333 |   0.770 |  0.792 |   0.019
tfidf_char_wb_logreg     | bangla_only                |  0.900 |  0.000 |   0.948 |  0.713 |   1.194
tfidf_char_wb_logreg     | banglish_only              |  0.912 |  0.000 |   0.955 |  0.739 |   0.984
tfidf_char_wb_logreg     | combined                   |  0.938 |  0.000 |   0.968 |  0.757 |   1.239
tfidf_char_wb_logreg     | combined_with_rule_fusion  |  1.000 |  0.000 |   1.000 |  0.833 |   1.578
Saved real baseline metrics to results/baselines.json

============================== 94 passed in 5.85s ==============================
```


---

## Entry 6 — 2026-12-04: Commit & Push Full-Scale 1,600-Row Corpus, Splits & OOD Dataset to GitHub

### Commands Executed
```bash
git add .
git status --short
git commit -m "Scale corpus to 1,600 rows, enforce tactic holdout splits, add BanglaPhish-2026 OOD"
git push origin main
```


---

## Entry 7 — 2026-12-04: Week 3 INT8 ONNX Export, Bangla Audio Evaluation Set & Noisy ASR Pipeline

### 1. Colab Neural & Zero-Shot Benchmark Analysis (Why `csebuetnlp/banglabert` Was Selected)
Prior to Week 3, real GPU benchmark outputs were generated on Colab (`results/neural_eval.json` across `310` held-out family test rows + `900` OOD `BanglaPhish-2026` rows, and `results/zeroshot_llm.json` across `310` held-out rows):

| Model / Variant | Held-Out Test MacroF1 (Neural / Fused) | Held-Out Benign FPR | OOD `BanglaPhish-2026` MacroF1 (Fused) | OOD Benign FPR | p95 Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `csebuetnlp/banglabert` (`combined`, `raw`) | **0.9903 / 1.0000** | **0.0000** | **0.6290** | **0.2200** | 17.80 ms (GPU) |
| `csebuetnlp/banglabert` (`bangla_only`) | 0.9159 / 1.0000 | 0.0000 | **0.6870** | 0.5667 | 16.33 ms (GPU) |
| `csebuetnlp/banglishbert` (`combined`, `raw`) | 0.9354 / 1.0000 | 0.0000 | 0.3383 | 0.9956 | 25.11 ms (GPU) |
| `csebuetnlp/banglishbert` (`combined`, `canonical`) | 0.9581 / 1.0000 | 0.0000 | 0.3333 | 1.0000 | 18.04 ms (GPU) |
| `Qwen2.5-7B-Instruct` 4-bit (`bangla_only`) | 0.8285 (zero-shot) | 0.2933 | — | — | 3,335.05 ms (GPU) |
| `Qwen2.5-7B-Instruct` 4-bit (`combined`, fused) | 0.8253 | 0.3467 | — | — | 3,583.03 ms (GPU) |

- **Selection Rationale:** While both `BanglaBERT` and `BanglishBERT` reach `1.000` held-out MacroF1 when fused with `src/rules.py`, `csebuetnlp/banglishbert` severely overfits in-domain patterns and collapses on `Xrenes/BanglaPhish-2026` (`99.6%–100%` benign OOD false-positive rate). `csebuetnlp/banglabert` (`combined`, `raw`) retains `0.9903` neural-only MacroF1 in-domain and achieves nearly **2× higher OOD MacroF1 (`0.6290` vs `0.3383`)**, making it the clear production encoder for INT8 ONNX export. Also note `raw` Banglish outperformed `canonical` normalization on `banglabert` (`0.9903` vs `0.9419` held-out MacroF1; `0.6290` vs `0.5259` OOD MacroF1), confirming `SPEC.md`'s rule to benchmark normalization empirically rather than assuming it helps.

---

### 2. Folders & Files Created or Modified
| Path | Action | Purpose |
| :--- | :--- | :--- |
| `implementation_plan.md` | Modified | Updated Week 3 plan written prior to code/data changes. |
| `.gitignore` | Modified | Ignores `data/audio_eval/*` while explicitly tracking `!data/audio_eval/demo/` and `!data/audio_eval/demo/**` for Week 4's Scam Call Replay mode. |
| `src/export_onnx.py` | Created | Selects `csebuetnlp/banglabert` from `results/neural_eval.json`, exports FP32 & dynamic-quantized INT8 ONNX (`models/onnx/`), checks probability parity vs. PyTorch, benchmarks CPU latency & size, supports `--train-if-missing`, and writes `results/onnx_export.json` when executed. |
| `src/generate_audio_eval.py` | Created | Samples 50 held-out clips (25 scam covering all 4 tactics + 25 benign), synthesizes 16 kHz mono WAVs (`edge-tts` / `gTTS` / offline macOS `say -v Piya` + `ffmpeg`), applies speakerphone DSP degradation (300–3400 Hz bandpass, room IR, 18 dB SNR noise, soft clip, G.711 μ-law + 12 kbps MP3 codec roundtrip), writes `data/audio_eval/manifest.jsonl`, and creates 4 compact replay clips + `demo_manifest.json` in `data/audio_eval/demo/`. |
| `data/audio_eval/demo/*` | Created | 4 committed speakerphone-degraded demo WAVs (`demo_01_scam_otp.wav`, `demo_02_scam_refund.wav`, `demo_03_benign_friends.wav`, `demo_04_benign_merchant.wav`, `8.26–10.5 s`, `258–328 KB` each) + `demo_manifest.json`. |
| `src/eval_asr_pipeline.py` | Created | Implements Levenshtein WER (`compute_wer`), 3–5 s energy VAD chunking (`slice_audio_with_vad`), rolling noisy-transcript evaluation (`evaluate_clip_stream`), Optimum ONNX loader for `shamim1122/whisper-small-bangla-onnx` + optional `--compare-benglish` / `--compare-reference`, latency fallback flagging, and writes `results/asr_pipeline_eval.json` when executed. |
| `tests/test_baselines_and_pipeline.py` | Modified | Validates existing real Colab `results/neural_eval.json` and `results/zeroshot_llm.json` outputs rather than asserting them absent. |
| `tests/test_week3_pipeline.py` | Created | 7 unit/integration tests covering 16 kHz WAV resampling, FFT bandpass attenuation, 50-clip manifest & 4 demo clips, WER normalization, VAD chunking + rolling noisy-ASR evaluation, backbone selection + ONNX parity checks, CLI `--help`, and no-mocked-results guards. |

---

### 3. Plain-English Micro-Decisions
1. **ONNX Export Wrapper (`_LogitsWrapper` + `dynamo=False` + `QuantType.QInt8`) in `src/export_onnx.py`:**
   - *Why:* Hugging Face sequence classifiers return a `SequenceClassifierOutput` object; wrapping `forward(input_ids, attention_mask) -> logits` guarantees clean tensor outputs across PyTorch versions, and passing `dynamo=False` avoids PyTorch 2.6+ external-data splits so `model_fp32.onnx` and `model_int8.onnx` remain single self-contained files for CPU & browser deployment.
   - *Unmocked guard:* `onnx`, `onnxruntime`, and `torch` are not installed on this macOS CPU environment, so `results/onnx_export.json` and `results/asr_pipeline_eval.json` remain ungenerated locally (`SPEC.md` Rule 3) until run on Colab/ONNX Runtime.
2. **TTS Cascade & Speakerphone DSP Chain in `src/generate_audio_eval.py`:**
   - *Why:* `edge-tts` (`bn-BD-NabanitaNeural`/`bn-BD-PradeepNeural`) and `gTTS` are tried first when installed, with macOS `say -v Piya` (`bn_IN`) + `ffmpeg` as the local offline fallback. To avoid evaluating ASR only on studio-clean speech, `degrade_speakerphone_audio()` models a real phone-over-speakerphone capture: 4th-order `300–3400 Hz` Butterworth bandpass, `18/37/63 ms` room early reflections, `18 dB` SNR speech-band noise, `tanh` saturation, ITU-T G.711 μ-law 8-bit companding, and a `12 kbps` `ffmpeg` MP3 codec roundtrip.
3. **Shortest Complete Utterance Selection for `data/audio_eval/demo/`:**
   - *Issue encountered & fixed:* Initial `_write_demo_clips()` trimmed the first matching clips at `5.5 s` (clipping a `11.94 s` scam utterance before its final `"পিন নাম্বারটা টাইপ করুন"` phrase). Updated `_write_demo_clips()` to pick the shortest matching clip per category (`corp_0197` `9.633 s`, `corp_0596` `10.5 s`, `seed_033` `9.619 s`, `corp_1213` `8.264 s`) with `max_demo_sec=10.5`, keeping every WAV compact (`258–328 KB`) with the full spoken sentence intact.
4. **Zero Ground-Truth Leakage in `src/eval_asr_pipeline.py`:**
   - *Why:* `evaluate_clip_stream()` never accepts `ground_truth_text`; it slices audio via 3–5 s energy VAD (`slice_audio_with_vad`), transcribes each chunk via `shamim1122/whisper-small-bangla-onnx` (`subfolder="onnx"`, `encoder_model_quantized.onnx` + `decoder_model_merged_quantized.onnx`), feeds only the rolling *noisy ASR transcript* into `OnnxScamClassifier` + `src/rules.py` + `src/fusion.py`, and records `time_to_first_alert_sec` from first speech onset.

---

### 4. Exact Terminal Commands & Outputs

```bash
python3 -m src.generate_audio_eval && ls -lh data/audio_eval/demo/
```
```text
GENERATED 50 audio pairs (scam=25, benign=25, backend=macos-say) -> data/audio_eval/manifest.jsonl + 4 demo clips in data/audio_eval/demo/
demo_01_scam_otp.wav 9.633 ['support_impersonation', 'otp_pin_extraction'] corp_0197 (301K)
demo_02_scam_refund.wav 10.5 ['wrong_number_refund'] corp_0596 (328K)
demo_03_benign_friends.wav 9.619 [] seed_033 (301K)
demo_04_benign_merchant.wav 8.264 [] corp_1213 (258K)
demo_manifest.json (2.8K)
```

```bash
python3 -m pytest -v
```
```text
tests/test_baselines_and_pipeline.py: 9 passed
tests/test_fusion.py: 23 passed
tests/test_rules.py: 34 passed
tests/test_schema.py: 21 passed
tests/test_split_data.py: 7 passed
tests/test_week3_pipeline.py: 7 passed

============================== 101 passed in 9.24s ==============================
```


---

## Entry 8 — 2026-12-04: Commit & Push Colab Results & Week 3 Speech/ONNX Pipeline to GitHub

### Commands Executed
```bash
git add .
git status --short
git commit -m "Add Colab neural/LLM results and Week 3 ONNX export, audio eval, and ASR pipeline"
git push origin main
```


---

## Entry 9 — 2026-12-05: Fix INT8 ONNX Quantization Drift (`mean_abs_diff = 0.226224 > 0.05`) in `src/export_onnx.py`

### 1. Bug & Root Cause
- **Error Observed on Colab:** Running `python3 -m src.export_onnx --train-if-missing` passed FP32 parity vs. PyTorch, then tripped the strict INT8 parity check (`AssertionError: INT8 ONNX mean drift exceeded tolerance 0.05: mean_abs_diff=0.226224`).
- **Root Causes:**
  1. Loading `csebuetnlp/banglabert` with default attention used PyTorch SDPA (`scaled_dot_product_attention`), emitting tracer warnings during `torch.onnx.export` and producing un-preprocessed attention subgraphs.
  2. Calling `quantize_dynamic(..., weight_type=QuantType.QInt8)` directly on the raw FP32 ONNX without `quant_pre_process` quantized **all** `MatMul`/`Gemm` and embedding/classifier nodes—including the sensitive embedding table and final 4-logit classification head—and used signed `QInt8` activations/weights, causing severe logit saturation/calibration shift (`0.226` mean probability error).

### 2. Exact Fix Applied in `src/export_onnx.py` & `tests/test_week3_pipeline.py`
1. Loaded the PyTorch model with `attn_implementation="eager"` before ONNX export so attention graphs trace cleanly without SDPA warnings.
2. Added `onnxruntime.quantization.shape_inference.quant_pre_process()` on `model_fp32.onnx` prior to dynamic quantization (writing a temporary `model_fp32_prepped.onnx` cleaned up in `finally`).
3. Added `collect_excluded_quant_nodes(node_names)` and passed:
   - `op_types_to_quantize=["MatMul"]`
   - `weight_type=QuantType.QUInt8`
   - `nodes_to_exclude=collect_excluded_quant_nodes(...)` (excluding any node matching `embeddings` or `classifier`, keeping encoder attention/FFN `MatMul` layers quantized while preserving logit calibration).
4. Kept the strict `compute_parity_metrics(..., fp32_max_tol=1e-3, int8_mean_tol=0.05)` assertion intact and added a unit test in `tests/test_week3_pipeline.py` verifying `collect_excluded_quant_nodes()` excludes embedding/classifier nodes while leaving encoder `MatMul` nodes quantized.


---

## Entry 10 — 2026-12-05: Skip Symbolic Shape Inference in `quant_pre_process` (`src/export_onnx.py`)

### 1. Issue & Root Cause
- On Colab, `quant_pre_process()` crashed during symbolic shape inference on ELECTRA (`csebuetnlp/banglabert`) due to the `Min(512, sequence_length)` position-embedding broadcast op.

### 2. Fix & Verification
- Passed `skip_symbolic_shape=True` to `quant_pre_process(...)` in `src/export_onnx.py` (retaining ONNX optimization and standard shape inference while bypassing symbolic shape inference), and recorded `"skip_symbolic_shape": True` in `export_metadata.json`.
- Re-ran `python3 -m pytest -q` (101 tests passing).



---

## Entry 11 — 2026-12-05: Week 4 Unified Colab ONNX/ASR Results, Static Web Demo (`web/`), Python-vs-JS Parity Tests & Portfolio `README.md`

### 1. Environment & Tooling
- **OS / Platform:** macOS (`darwin`)
- **Python Interpreter:** `/opt/anaconda3/bin/python3` (`Python 3.13.5`)
- **Node.js Runtime:** `node v24.8.0` (used for automated JS ES-module syntax checks and 1-to-1 Python-vs-JS parity tests)
- **Web Runtime:** Pure vanilla ES2022 modules + HTML5/CSS3 (zero build bundler, zero backend servers, optional client-side `onnxruntime-web@1.20.1` + `@huggingface/transformers@3.4.0` WASM loader)

---

### 2. Files Created or Modified
| Path | Status | Purpose |
| :--- | :--- | :--- |
| `implementation_plan.md` | Updated | Week 4 implementation plan written before editing files. |
| `results/onnx_export.json` | Added | Ingested calibrated Colab `csebuetnlp/banglabert` FP32/INT8 ONNX export report (`422.275 MB -> 177.682 MB`, `mean_abs_diff = 0.0192946`, CPU `p95 = 58.80 ms`). |
| `results/asr_pipeline_eval.json` | Added | Unified 50-clip clean vs. speakerphone-degraded ASR report merging `shamim1122/whisper-small-bangla-onnx` (constrained `GenerationConfig`) and `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`, plus `unconstrained_ablation_note` from the pre-fix run. |
| `src/eval_asr_pipeline.py` | Modified | Added `ASR_GENERATION_KWARGS` (`language="bn"`, `task="transcribe"`, `max_new_tokens=96`, `no_repeat_ngram_size=3`) and `_resolve_whisper_generation_config()` to resolve base OpenAI Whisper `GenerationConfig` (`lang_to_id`/`is_multilingual`) with `forced_decoder_ids=None` cleanly for community Whisper fine-tunes. |
| `src/build_web_assets.py` | Created | Copies real `results/*.json` into `web/results/`, syncs `data/audio_eval/demo/*.wav` + VAD chunk-aligned `demo_manifest.json` into `web/assets/demo/`, and trains/exports a leak-free `10,000`-feature `char_wb (3-5)` TF-IDF + LogisticRegression artifact (`web/assets/char_wb_logreg.json`, `718 KB`) strictly on `data/processed/train.jsonl`. |
| `web/rules.js` | Created | Exact 1-to-1 ES-module port of `src/rules.py` (`normalizeDigits`, clause splitter, prohibitive safety-warning guards, OTP/PIN solicitation & `01X` helpline impersonation rules). |
| `web/fusion.js` | Created | Exact 1-to-1 ES-module port of `src/fusion.py` (`fuseDecision`, exact `0.45`/`0.80`/`0.50` thresholds), plus `CharWbLinearScorer` matching `scikit-learn`'s `_char_wb_ngrams` and lazy-loaded `OnnxBrowserClassifier`. |
| `web/index.html` | Created | Zero-backend 4-tab UI shell: SMS/WhatsApp Checker, Scam Call Replay & ASR Traces, Live Mic (`bn-BD`), and Benchmark Dashboard (with inline SVG favicon preventing `/favicon.ico` 404s). |
| `web/styles.css` | Created | Responsive high-contrast MFS security UI (`Green #15803d` / `Yellow #b45309` / `Red #b91c1c`), mobile-friendly tables, bar charts, and trace comparison cards. |
| `web/app.js` | Created | Controller wiring all 4 modes: preset triggers, XSS-safe DOM `<mark>` span highlighting, VAD chunk stream replay, Web Speech `bn-BD` live recognition + fallback simulator, and dynamic JSON-driven Benchmark Dashboard (`"Pending"` fallback when files are absent). |
| `web/results/*` & `web/assets/*` | Generated | Built by `python3 -m src.build_web_assets` (`5` result JSONs + `manifest.json`, `4` demo WAVs + chunked `demo_manifest.json`, and `char_wb_logreg.json`). |
| `.github/workflows/deploy-pages.yml` | Created | One-click GitHub Pages deployment workflow running `python3 -m src.build_web_assets` and publishing `web/`. |
| `tests/test_week3_pipeline.py` | Modified | Updated `test_week3_cli_help_and_no_mocked_outputs` to schema-validate the real committed `results/onnx_export.json` and merged `results/asr_pipeline_eval.json`. |
| `tests/test_week4_web.py` | Created | Added 5 tests covering synced web assets, zero hardcoded metrics, Node.js `162/162` exact Python-vs-JS `rules`+`fusion` parity, Node.js vs. `scikit-learn` `char_wb` probability parity (`< 1e-4`), and DOM ID / JSON fetch-path integrity. |
| `README.md` | Created | Portfolio documentation with Bangladesh Bank Dec 2025 context (`91.3%` unrecovered losses), Mermaid architecture diagram, leak-free methodology, complete real benchmark tables, OOD style-bias & ASR degradation findings, licensing table, and GitHub Pages / HF Static Spaces deploy instructions. |

---

### 3. Plain-English Micro-Decisions

1. **Resolving Missing Whisper `GenerationConfig` Metadata in `src/eval_asr_pipeline.py`:**
   - *Finding:* Community Whisper fine-tunes (`shamim1122/whisper-small-bangla-onnx` and `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`) often strip `lang_to_id` or carry stale `forced_decoder_ids` in their `generation_config.json`. Passing unconstrained decoding caused English translations and decoder repetition loops (`clean_wer = 4.272`, `degraded_wer = 6.267`).
   - *Fix:* `_resolve_whisper_generation_config()` loads the clean base OpenAI Whisper `GenerationConfig` (`openai/whisper-small` / `openai/whisper-medium`), sets `forced_decoder_ids = None`, assigns it to `model.generation_config`, and enforces `language="bn", task="transcribe", max_new_tokens=96, no_repeat_ngram_size=3`.

2. **Hybrid Local Core (`char_wb_logreg.json`, `718 KB`) vs. Forced `177.7 MB` Browser Download:**
   - *Why:* Per `SPEC.md` and Bangladeshi mobile bandwidth constraints, loading `178 MB` on page open hurts SMS/WhatsApp Checker usability, whereas our leak-free `char_wb (3-5)` TF-IDF + LogisticRegression + Rule Fusion core already achieves **100.0% scam recall / 0.0% benign FPR** on `test_heldout_families.jsonl`.
   - *Design:* `src/build_web_assets.py` exports a `10,000`-feature `char_wb` linear scorer (~`718 KB`) for instant `< 2 ms` offline browser inference in Modes 1–3, while `web/fusion.js` retains an optional `OnnxBrowserClassifier` (`onnxruntime-web` WASM + Transformers.js WordPiece) so users can load `model_int8.onnx` locally or via HF URL on demand.

3. **Benchmark Dashboard Integrity (`SPEC.md` Rule 3) & `demo_01` Progressive Chunk Escalation:**
   - All KPI cards, tables, and charts in Tab 4 read strictly from `./results/*.json` via `fetchJsonSafe()`, falling back to `"Pending"` if missing.
   - `sync_demo_audio_to_web()` splits text along Bangla/Banglish clause boundaries matching `slice_audio_with_vad` windows so `demo_01_scam_otp.wav` authentically demonstrates Chunk 1–2 safety-warning protection (`Green`) followed by Chunk 3 solicitation escalation (`Red`).

4. **XSS-Safe Span Highlighting with Bangla/ASCII Digit Equivalence:**
   - `highlightTextWithSpans()` builds `<mark>` and `Text` nodes directly via `document.createElement` (never `innerHTML`) and converts matched ASCII digits (`0-9`) in `matched_spans` into `[0০]–[9৯]` character classes so Bangla digits (`০১৬২৩...`) highlight properly even when rules normalized them during evaluation.

---

### 4. Empirical Findings Added to Week 4 Reports (`results/onnx_export.json` & `results/asr_pipeline_eval.json`)

- **Calibrated INT8 ONNX (`csebuetnlp/banglabert`):**
  - Model size compressed `57.92%` (`422.275 MB -> 177.682 MB`); CPU `p50 = 45.15 ms`, `p95 = 58.80 ms` (well under `<= 100 ms` target).
  - Logit calibration preserved: FP32 `max_abs_diff = 2.9e-6`, INT8 `mean_abs_diff = 0.0192946` (`<= 0.05`), binary agreement `99.68%`, fused recall `100.0%`, benign FPR `0.0%`, fused tactic Macro-F1 `0.7070`.
- **Noisy Speech ASR Audit (`50` Clean vs. `50` Speakerphone-Degraded Clips):**
  - `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`: Clean `corpus_wer = 0.741` (inflated by Bangla spoken-number expansion), `96.0%` scam recall (`24/25`), `8.0%` benign FPR, `8.16 s` median TTFA, `1,582.7 ms` chunk p95. Speakerphone filtering (`300–3400 Hz` bandpass + echo + noise) raised WER to `1.039` (`+0.298`) and dropped recall to `20.0%` (`5/25`) due to phonetic loanword substitutions such as `ওটিপি → অতিথি` ("OTP" -> "guest"), `কোডটা → কোর্টটা`, and `পিন → তিন`.
  - `shamim1122/whisper-small-bangla-onnx` (8-bit ONNX): Constrained `GenerationConfig` fixed English drift & loops (`WER 4.272 -> 1.155` clean; `6.267 -> 1.282` degraded), but exposed broken UTF-8 byte-level Bangla tokens (`গৠন`, ``) from 8-bit decoder quantization, collapsing scam recall to `4.0%` clean / `0.0%` degraded (`4,853 ms` chunk p95 on CPU).

---

### 5. Errors Encountered & Exact Resolutions

1. **`CLAUSE_SPLIT_RE.split(normalized)` TypeError in `web/rules.js`:**
   - *Symptom:* Running `pytest` on `tests/test_week4_web.py::test_js_rules_and_fusion_exact_parity_on_heldout_set` immediately caught `TypeError: CLAUSE_SPLIT_RE.split is not a function` (Python `re.Pattern.split(str)` idiom vs. JS `str.split(RegExp)`).
   - *Fix:* Changed `web/rules.js` line 116 to `normalized.split(CLAUSE_SPLIT_RE)`. Re-running achieved `162/162` exact Python-vs-JS parity across rules, `alert_level`, `escalation_reason`, and `active_tactics`.

2. **Chrome Browser Verification (`Step 6`) Blocked by macOS `EPERM` on `DevToolsActivePort`:**
   - *Symptom:* Launched local HTTP server (`python3 -m http.server 8765 --directory web`) and invoked Antigravity's `browser` subagent. The `chrome_devtools` MCP server returned `EPERM: permission denied` reading `~/Library/Application Support/Google/Chrome/DevToolsActivePort` (macOS TCC Files & Folders privacy gate).
   - *Resolution:* Stopped the background HTTP server cleanly without bypassing macOS permissions or using CLI browser workarounds, added `test_app_js_dom_ids_and_relative_fetches_match_html_and_files()` + `node --check` static checks in `tests/test_week4_web.py`, and documented the macOS Settings step so live interactive Chrome DevTools verification can be re-run once host folder access is granted.

---

### 6. Exact Commands Executed & Test Output

```bash
python3 -m src.build_web_assets
# Built web assets in web: 5 result JSONs (['asr_pipeline_eval.json', 'baselines.json', 'neural_eval.json', 'onnx_export.json', 'zeroshot_llm.json']), 4 demo clips, char_wb vocab=10000 (train_rows=1070).

node --check web/app.js web/rules.js web/fusion.js
# Exit code 0

python3 -m pytest -v
```

Test summary (`106 passed in 9.80s`):
```text
tests/test_baselines_and_pipeline.py: 9 passed
tests/test_fusion.py: 23 passed
tests/test_rules.py: 34 passed
tests/test_schema.py: 21 passed
tests/test_split_data.py: 7 passed
tests/test_week3_pipeline.py: 7 passed
tests/test_week4_web.py: 5 passed

============================= 106 passed in 9.80s ==============================
```


---

## Entry 12 — 2026-12-05: Live Chrome DevTools 4-Tab QA Verification Passed (`0` Console Errors, `0` Failed Fetches)

### 1. Verification Setup
- **Local Server:** `python3 -m http.server 8765 --directory "./web"` (stopped cleanly after QA)
- **Browser Runtime:** Google Chrome via `chrome_devtools` MCP (`127.0.0.1:9222`) after granting macOS Chrome `Files & Folders` access and enabling `chrome://inspect/#remote-debugging`

---

### 2. Console & Network Health Audit
- **Console Errors / Warnings:** `0` (`<no console messages found>` across initial load and all 4-tab interactions)
- **Failed Network Requests:** `0` (`17/17` requests succeeded: `16` HTTP `200 OK` responses + `1` HTTP `206 Partial Content` range request for `demo_01_scam_otp.wav`), confirming all JSON payloads (`web/assets/char_wb_logreg.json`, `web/assets/demo/demo_manifest.json`, `web/results/{baselines,neural_eval,zeroshot_llm,onnx_export,asr_pipeline_eval}.json`) and demo audio loaded cleanly.

---

### 3. Live Chrome Interactive Results Across All 4 Tabs
1. **Tab 1 (`1. SMS / WhatsApp Checker`):**
   - Default `Scam: bKash Support + OTP`: **Red** (`rule_plus_neural_red`, `91.1%` score, `1.50 ms`), rules `[otp_pin_request, non_official_helpline]`, highlighted spans (`০১৭১২৩৪৫৬৭৮`, `৫ সংখ্যার পিন`, `কোডটা`, `বলুন`).
   - `Scam: Deceptive Warning + Code`: **Red** (`rule_plus_neural_red`, `61.3%` score, `1.60 ms`), bypassing the deceptive opening warning `"অপরিচিত কাউকে কোড দিবেন না"` to catch `"৪ ডিজিটের কোডটা ... জানান"`.
   - `Benign: Official Safety SMS`: **Green** (`benign_green`, `25.0%` score, `2.20 ms`, `0 Triggered`).
   - `Benign: Family Dinner Split`: **Green** (`benign_green`, `15.1%` score, `1.00 ms`, `0 Triggered`).
2. **Tab 2 (`2. Scam Call Replay & ASR Traces`):**
   - Loaded all `4` demo WAV clips (`demo_01_scam_otp` .. `demo_04_benign_merchant`).
   - Clicking `Simulate Full Chunk Stream` on `demo_01_scam_otp` escalated live across VAD windows: Chunk 1 (`0.00s–3.40s`, `Green 25%`) $\rightarrow$ Chunk 2 (`3.40s–7.56s`, `Green 12%`) $\rightarrow$ Chunk 3 (`7.56s–9.63s`, `Red 61%`), `TTFA: 9.63s`.
   - Inspected Clean vs. Speakerphone-Degraded ASR Trace cards (`corp_0198`, `corp_0327`, `corp_0615`, `corp_0666`, `corp_0192`, `seed_018`) and toggled `#asr-trace-model-select` between `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` and `shamim1122/whisper-small-bangla-onnx`.
3. **Tab 3 (`3. Live Mic (Speakerphone)`):**
   - Verified `Web Speech API Available (bn-BD)` badge and `Strict Transient Privacy` notice rendered cleanly.
   - `Simulate Scam Caller Chunk` $\rightarrow$ **Red** (`84.3%`, `1.20 ms`, `otp_pin_request, non_official_helpline`); `Clear Transcript` + `Simulate Benign Family Call` $\rightarrow$ **Green** (`13.6%`, `0.80 ms`, `0 Triggered`).
4. **Tab 4 (`4. Benchmark Dashboard`):**
   - Verified `5/5 Result JSONs Loaded`, zero `"Pending"` cells, all 4 sections (Held-Out Unseen Family Split + Bar Chart, OOD `Xrenes/BanglaPhish-2026`, INT8 ONNX Compression & Parity, and Full-Pipeline Noisy Speech Evaluation + Ablation Note) rendered cleanly, and verified `#bench-view-select` (`combined` $\leftrightarrow$ `bangla_only`) dynamically updated table rows and chart bars.


---

## Entry 13 — 2026-12-05: Commit & Push Week 4 Static Web Demo, Unified Results & Portfolio `README.md`

### Commands Executed
```bash
git status --short
git add .
git commit -m "Build Week 4 static web demo, unified ONNX/ASR benchmarks, parity tests, and README"
git push origin main
```


---

## Entry 14 — 2026-12-05: Live Browser Hugging Face `BanglaBERT` INT8 ONNX Inference, IndexedDB Cache & 3 UI Polish Fixes

### 1. Hosted Hugging Face Hub Repository Inspected
- **Repo:** `https://huggingface.co/brintodas/shieldcall-banglabert-int8-onnx/resolve/main/`
- **Verified Files & CORS Headers:**
  - `model_int8.onnx` (`186,312,681` bytes = `177.68 MB`, `Access-Control-Allow-Origin: *`, `Content-Length` exposed).
  - `tokenizer.json` (`BertNormalizer` with `clean_text=True, lowercase=False`, `BertPreTokenizer`, `WordPiece` `32,000`-token vocab, `[PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3`). Note: `config.json` is not present in the HF repo, making a dedicated pure-JS BERT WordPiece tokenizer cleaner and lighter than loading `@huggingface/transformers`.
  - **Bangla Unicode Detail Verified:** Training normalized input via `unicodedata.normalize("NFC")`. Because Bengali nukta forms (`য়` `U+09DF`) canonically decompose under NFC to `য়` (`U+09AF U+09BC`, e.g., `vocab["কেয়ার"] = 9173`), JS must call `.normalize("NFC")` before WordPiece lookup.

---

### 2. Files Modified
| Path | Summary of Changes |
| :--- | :--- |
| `web/fusion.js` | Pre-configured `DEFAULT_HF_ONNX_BASE_URL` / `DEFAULT_HF_ONNX_MODEL_URL` pointing to `brintodas/shieldcall-banglabert-int8-onnx`; implemented pure-JS `BertWordPieceTokenizer` (supporting both `tokenizer.json` primary and `vocab.txt` fallback with NFC normalization & BERT punctuation splitting); added IndexedDB persistence (`shieldcall_onnx_cache_v1`) + streaming `fetchBytesWithProgress()`; configured `ort.env.wasm.wasmPaths` (`onnxruntime-web@1.20.1`) + `numThreads = 1` + warmup pass + timed `{ tacticProbs, inferenceMs }` return. |
| `web/index.html` | Added prominent top engine toggle (`#engine-toggle-tfidf`: **Fast Local TF-IDF (~1.5 ms)** vs. `#engine-toggle-onnx`: **Fine-Tuned BanglaBERT INT8 ONNX**) and live `#onnx-progress-panel`; pre-populated `#onnx-url-input` with the hosted HF URL; replaced `#sms-rule-status` / `#mic-rule-status` text with wrapping `.rule-chips` containers; wrapped Tab 3 `(bn-BD)` heading token in `<span class="nowrap">`. |
| `web/styles.css` | Styled `.engine-toggle-bar`, `.engine-toggle-btn`, `.onnx-progress-panel`, `.rule-chips`/`.rule-chip` (widening the 3rd stat column to `1.35fr` so `non_official_helpline` never clips), and `.nowrap { white-space: nowrap; }`. |
| `web/app.js` | Wired engine toggle + sync + `ensureOnnxLoaded()` progress UI + debounced/sequence-guarded live ONNX inference displaying actual `ms (ONNX WASM)` / `ms (TF-IDF)` latency; added `renderRuleChips()`; ordered Tab 2 `#asr-trace-model-select` explicitly (`bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` first, `shamim1122/whisper-small-bangla-onnx` second). |
| `tests/test_week4_web.py` | Added `test_js_bert_wordpiece_tokenizer_bangla_and_banglish()` verifying NFC normalization (`কেয়ার -> কেয়ার`), `[CLS]`/`[SEP]` framing, WordPiece `##` subwords, truncation, and `vocab.txt` fallback in Node.js. |

---

### 3. Automated Tests (`pytest`)
```bash
node --check web/app.js web/rules.js web/fusion.js
# Exit code 0

python3 -m pytest -q
# 107 passed in 9.33s
```

---

### 4. Live Chrome Verification of Hugging Face ONNX Download, IndexedDB Cache & Inference
- **First Load (Hugging Face Hub Stream):**
  - Clicking **Fine-Tuned BanglaBERT INT8 ONNX** streamed `177.7 MB` (`model_int8.onnx`) + `tokenizer.json` directly from `https://huggingface.co/brintodas/shieldcall-banglabert-int8-onnx/resolve/main/` with live progress (`57%`, `101.5 / 177.7 MB` $\rightarrow$ `100%`), saved to IndexedDB, and compiled WASM cleanly.
  - **`Scam: bKash Support + OTP`:** **Red** (`69.8%`, `rule_plus_neural_red`, `174.90 ms (ONNX WASM)`), chips `otp_pin_request` + `non_official_helpline` rendered cleanly without clipping.
  - **`Scam: Deceptive Warning + Code`:** **Red** (`63.3%`, `rule_plus_neural_red`, `1277.60 ms (ONNX WASM)`).
  - **Custom Typed Bangla Scam (`"নগদ হেড অফিস থেকে বলছি, জরুরি ভেরিফিকেশনের জন্য আপনার ৪ সংখ্যার পিন কোডটা এখনই বলেন।"`):** **Red** (`79.0%`, `755.80 ms (ONNX WASM)`).
  - **`Benign: Family Dinner Split`:** **Green** (`22.1%`, `benign_green`, `0 Triggered` chip, `1128.70 ms (ONNX WASM)`).
- **Repeat Load (IndexedDB Cache Hit):**
  - Reloading `http://localhost:8765/` and clicking `#engine-toggle-onnx` restored the `177.7 MB` session in ~3 seconds with **zero Hugging Face network requests** (`BanglaBERT INT8 ONNX Active (IndexedDB Cache)`), confirming `0` console errors, `0` warnings, and `19/19` successful requests (`200`/`304`/`206`).
- **UI Polish Checks Verified:**
  - Tab 1 `DETERMINISTIC RULES` chips wrap cleanly without clipping.
  - Tab 2 `ASR Model` defaults to `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` (1st) and `shamim1122/whisper-small-bangla-onnx` (2nd).
  - Tab 3 `(bn-BD)` stays unbroken via `.nowrap`.


---

## Entry 15 — 2026-12-05: Fix Single-Script Live Speech Calibration & `scamScore` Propagation

### 1. Bug & Root Causes (From Live Mic Screenshot)
- **Observed Symptom:** Speaking `"ভাই ভুল করে আপনার নাম্বারে ২০০০ টাকা পাঠানো হয়েছে দয়া করে নাম্বারে ফেরত পাঠিয়ে দিন"` in Tab 3 (`Live Mic`) showed `Wrong-Number Refund = 48.9%`, `CLASSIFIER RISK SCORE = 44.3%`, and **`Green — Safe / No Scam Signals`**.
- **Root Causes:**
  1. **Score Mismatch in `web/app.js`:** `scoreTextLocally()` passed `scored.binaryScamProb` (`44.3%`) instead of `scored.scamScore` (`Math.max(binaryProb, maxTactic)` = `48.9%`), causing the risk gauge to disagree with `src/baselines.py` (`scam_score = max(bin_prob, max(tactic_probs))`).
  2. **Paired-View L2 Dilution in `src/build_web_assets.py`:** `export_char_wb_logreg_json()` trained `web/assets/char_wb_logreg.json` on `view="combined"` (`text_bn + " | " + text_banglish`), where every row contained both Bangla script and Banglish. L2-normalized TF-IDF split weights across both scripts, so single-script Bangla speech from Web Speech API only activated half of the learned n-gram features (`48.9%`, `1.1%` below the `50%` `Yellow` threshold).
  3. **Live Mic Engine Sync:** `evaluateMicTranscript()` hardcoded `"hybrid_char_wb"` instead of respecting the loaded `BanglaBERT INT8 ONNX` session when active.

---

### 2. Fixes Applied
- [`src/build_web_assets.py`](./src/build_web_assets.py): Updated `export_char_wb_logreg_json()` to train strictly on single-script `("bangla_only", "banglish_only")` views of `data/processed/train.jsonl` (retaining `assert_zero_family_leakage` against `val` and `test`), setting `"view": "bangla_and_banglish_single_script"`. Rebuilt `web/assets/char_wb_logreg.json` via `python3 -m src.build_web_assets`.
  - **Measured Score & Held-Out Verification:** On `test_heldout_families.jsonl`, single-script training achieves **`100.0%` recall (`160/160`) and `0.0%` benign FPR (`0/150`)** on both `bangla_only` and `banglish_only` views. On the exact screenshot utterance, `Wrong-Number Refund` rises from `48.9%` (`Green`) to **`79.0%` (`Yellow`, `wrong_number_refund` active)** while benign family speech stays **`5.5%–13.9%` (`Green`)**.
- [`web/app.js`](./web/app.js): Updated `scoreTextLocally()` to pass `scored.scamScore` to `fuseDecision()`, and updated `evaluateMicTranscript()` to honor `state.smsEngine === "onnx_int8" && state.onnxClassifier.isReady` and display `(ONNX WASM)` / `(TF-IDF)` in `#mic-latency-badge`.
- [`tests/test_week4_web.py`](./tests/test_week4_web.py): Updated `test_js_char_wb_scorer_matches_sklearn()` for single-script training views and asserted the screenshot wrong-number refund phrase flags (`is_scam_alert=True`, `"wrong_number_refund"` active) while benign family transfer speech remains `"Green"`.

---

### 3. Verification Output
```bash
python3 -m src.build_web_assets && node --check web/app.js web/rules.js web/fusion.js && python3 -m pytest -v
# Built web assets in web: 5 result JSONs (...), 4 demo clips, char_wb vocab=10000 (train_rows=1070).
# 107 passed in 9.10s
```


---

## Entry 16 — 2026-12-05: Commit & Push Live Browser HF ONNX Inference, UI Polish & Mic Calibration Fix

### Commands Executed
```bash
git status --short
git add .
git commit -m "Add live browser HF BanglaBERT INT8 ONNX inference, IndexedDB caching, UI polish, and single-script mic calibration"
git push origin main
```


---

## Entry 17 — 2026-12-05: Standalone Live-Mic-Only Site (`live/`)

### 1. Request
A second, separate website containing only the Live Mic experience, visually more polished than the dashboard and not looking AI-generated: remove redundant information, keep only what matters, add tasteful transitions.

### 2. Files Created / Modified
| Path | Purpose |
| :--- | :--- |
| `live/index.html` | Single-screen page: wordmark, large verdict headline, thin meter, round mic button, "Heard so far" transcript, plain-language reasons, example links, one-line helplines/licence footer. |
| `live/styles.css` | Editorial look: warm paper background, serif display type, hairline rules, one accent colour per state (`idle`/`safe`/`warn`/`danger`) driven by `body[data-state]`, smooth 700 ms background tint, mic ring pulse, staggered reason entrances, `prefers-reduced-motion` support. |
| `live/app.js` | Web Speech (`bn-BD`, continuous, auto-restart after silence), rolling scoring through `rules.js` + `fusion.js` + `CharWbLinearScorer`, plain-English reasons per tactic, example playback that types a call word by word for browsers without a mic. |
| `live/rules.js`, `live/fusion.js`, `live/assets/char_wb_logreg.json` | Copies of the main app's files, so detection is identical. Written by `sync_live_site()`. |
| `src/build_web_assets.py` | Added `sync_live_site()`; `build_web_assets()` now also refreshes `live/`. JS comes from repo `web/`, the freshly trained scorer from the target web dir (keeps the tmp-dir test valid). |
| `.github/workflows/deploy-pages.yml` | Assembles `_site/` with the dashboard at `/` and the live site at `/live/`. |
| `tests/test_week4_web.py` | Added `test_live_site_is_self_contained_and_ids_match` (files exist, shared files byte-identical to `web/`, every `$("id")` in `live/app.js` exists in `live/index.html`). |

### 3. Design decisions (plain English)
- **Dropped:** tabs, benchmark tables, engine toggle, ONNX loader, tactic probability bars, rule names, latency badges, licence badges. The live page answers one question: "is this call a scam?"
- **Why no ONNX here:** a 177.7 MB download is wrong for a "just press the button" page; the trained scorer plus rules is already instant and offline.
- **Reasons as sentences, not labels:** `support_impersonation` becomes "The caller claims to be from bKash, Nagad or customer care.", etc., plus a specific line for personal-number helpline impersonation.
- **Underlines instead of highlighter marks** for trigger phrases; the whole page tint carries the alert level.
- **Auto-restart of speech recognition:** Chrome ends continuous recognition after a pause, so `onend` restarts while the user is still listening.

### 4. Verification
```bash
python3 -m src.build_web_assets && node --check live/app.js && python3 -m pytest -q
# 108 passed in 9.52s
```
- First run failed `test_build_web_assets_in_tmp_dir`: `sync_live_site` looked for `rules.js` inside the temp web dir, where it does not exist (hand-written JS lives only in repo `web/`). Fixed by adding a `js_source_dir` argument.
- Live Chrome QA at `http://localhost:8766`: 0 console messages, 6/6 requests 200. Scam example -> "Likely a scam", red tint, ~98% meter, reasons (support impersonation, OTP request, pressure) and hang-up advice. Normal example -> "Sounds normal", green tint, reasons hidden. Mic button enters listening state and stops cleanly. Mobile (390 px) layout had no overflow.
- Cosmetic fix after QA: underline under Bangla "বলুন" looked segmented because of browser ink-skipping; added `text-decoration-skip-ink: none`.
- Unconfirmed: the QA agent saw the "Listening" headline in a mobile screenshot without clicking the mic; not reproduced, likely a state left over from the agent's own interactions.


---

## Entry 18 — 2026-12-05: Commit & Push Standalone Live-Mic Site

### Commands Executed
```bash
git status --short
git add .
git commit -m "Add standalone live-mic-only site (live/) with shared rules, fusion and scorer"
git push origin main
```


---

## Entry 19 — 2026-12-05: Fix Mobile Web Speech API Transcription (`live/app.js` & `web/app.js`)

### 1. Root Causes on Mobile Browsers (Android Chrome & iOS Safari / WKWebView)
1. **`continuous = true` breaks on mobile:** Android Chrome frequently stalls, drops interim words, or duplicates finalized text with `continuous = true`, and calling `rec.start()` again on an ended `SpeechRecognition` instance inside `onend` silently fails on mobile.
2. **Swallowed `onerror` events in `live/app.js`:** `language-not-supported`, `network`, `audio-capture`, and permission errors were ignored silently while `onend` looped restarts with no user feedback.
3. **Missing `bn-BD` language fallback:** Mobile OS speech engines without the `bn-BD` pack reject `bn-BD` instead of falling back to `bn-IN` / `bn`.
4. **`event.resultIndex` duplication on Android:** Appending `r.isFinal` slices incrementally from `event.resultIndex` duplicated finalized chunks when Android Chrome re-emitted indices.
5. **iOS third-party browsers (`CriOS`/`FxiOS`/`EdgiOS`):** Apple WKWebView omits Web Speech API; users need Safari on iPhone or Chrome on Android.

---

### 2. Fixes Applied
- [`live/app.js`](./live/app.js) & [`web/app.js`](./web/app.js):
  - Added mobile detection (`IS_MOBILE = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent)`), setting `rec.continuous = !IS_MOBILE` so mobile uses discrete chunks paired with a fresh `new SpeechRecognition()` instance scheduled after `250 ms` inside `onend` (handling `NotAllowedError` pause cleanly on strict iOS Safari).
  - Rebuilt `sessionFinal` and `interim` cleanly across `event.results[0 .. length-1]` on every `onresult`, committing `sessionFinal` into `committedText` (`state.micFinalTranscript`) once at `onend` to prevent Android duplicate phrases.
  - Added automatic language fallback chain `["bn-BD", "bn-IN", "bn", "en-IN"]` on `language-not-supported`, plus clear non-silent status messages for `not-allowed`/`service-not-allowed`, `audio-capture`, and `network` errors (and Safari guidance on `CriOS`/`FxiOS`/`EdgiOS` in `live/app.js`).

---

### 3. Verification, Commit & Push
```bash
node --check live/app.js web/app.js && python3 -m pytest -q
# 108 passed in 10.07s
```


---

## Entry 20 — 2026-12-05: Scrub Local Filesystem Paths to Relative Repo Links

### 1. Changes Applied
- [`README.md`](./README.md): Replaced local `file://` URL on `results/` with relative link `[results/](./results/)` so links render properly on GitHub.
- [`implementation_plan.md`](./implementation_plan.md) & [`BUILD_LOG.md`](./BUILD_LOG.md): Replaced local home-directory paths (workspace, Downloads, Chrome TCC error, and `file://` path references) with relative repo paths (`./src/build_web_assets.py`, `./web/app.js`, `./live/app.js`, `./tests/test_week4_web.py`, `<workspace>`, `~/Library/Application Support/Google/Chrome/DevToolsActivePort`).

### 2. Verification
- Verified no local home-directory paths remain in tracked working-tree files.
- Re-ran `python3 -m pytest -q` (`108 passed`).
