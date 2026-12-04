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
rootdir: /Users/brintodas/Downloads/SheildCall BD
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
rootdir: /Users/brintodas/Downloads/SheildCall BD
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
