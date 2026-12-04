# ShieldCall BD — On-Device Bangla & Banglish MFS Scam Guardian

> **Non-Commercial Research Prototype:** `csebuetnlp/banglabert`, `csebuetnlp/banglishbert`, and `Xrenes/BanglaPhish-2026` are restricted to **non-commercial research use** (`CC BY-NC-SA 4.0` / `CC BY-NC 4.0`). See [Licensing & Commercial Replacement](#licensing--commercial-replacement-guide) before any commercial deployment.

**ShieldCall BD** is a privacy-first, zero-cost AI system built to detect Bangladeshi Mobile Financial Services (MFS) social-engineering scams (across bKash, Nagad, Rocket, and Upay) in **Bangla Unicode** and **romanized Banglish**, running 100% locally with zero backend servers and zero external API fees.

---

## 1. Why ShieldCall BD?

Per the **Bangladesh Bank Payment Systems Report (Dec 2025, calendar year 2025 Q1–Q4)**, **91.3%** (**BDT 742.56 million** out of **BDT 813.26 million**) of reported MFS fraud losses went unrecovered once victims read out a 4- to 6-digit OTP/PIN or completed a social-engineered transfer—with quarterly fraud peaking in Q2 2025 at **18,623 cases** (**BDT 219.87 million**). Existing defenses miss the moment that matters:
- **Bank-side transaction models** react *after* a victim shares their PIN/OTP and funds leave the wallet.
- **Crowdsourced caller-ID blocklists** miss scammers rotating fresh SIM cards.
- **Commercial OS scam detection** does not cover Bangladesh or Bangla/Banglish, and **remote cloud LLMs** expose private calls and fail over congested mobile networks.

**Design stance:** The **Bangla/Banglish text pipeline** (SMS / WhatsApp checker + rule fusion) is the reliable production core (`100%` held-out recall, `0%` false-positive rate, `< 60 ms` CPU p95). Live speakerphone ASR transcription and streaming call warnings sit on top as an assistive real-time layer audited honestly on speakerphone-degraded audio.

---

## 2. System Architecture

```mermaid
flowchart LR
    SMS["SMS / WhatsApp Paste (Bangla / Banglish)"] --> Norm["Unicode NFC + Bangla Digit Normalization"]
    Mic["Live Mic (bn-BD) / Demo Call Audio"] --> VAD["3-5s Energy VAD + Rolling ASR"]
    VAD --> Norm

    Norm --> Rules["Deterministic Rule Gate (src/rules.py / web/rules.js)\n- Clause-guarded OTP/PIN solicitation\n- MFS impersonation + personal 01X number"]
    Norm --> Neural["Multi-Label Tactic Classifier\n- BanglaBERT INT8 ONNX (177.7 MB)\n- Or Local char_wb (3-5) TF-IDF + LogReg (< 2 ms)"]

    Rules --> Fusion["Thresholded Decision Fusion (src/fusion.py / web/fusion.js)"]
    Neural --> Fusion

    Fusion --> Green["Green: Safe"]
    Fusion --> Yellow["Yellow: Rule Only (>=0.50 Neural-Only) - Verify"]
    Fusion --> Red["Red: Rule + >=0.45 Neural OR >=0.80 Neural-Only"]
```

### Decision Fusion Rules (`SPEC.md` Section 3)
1. **Rule Hit + Neural Score $\ge 0.45$** $\rightarrow$ **Red** (`rule_plus_neural_red`)
2. **Rule Hit alone (Neural Score $< 0.45$)** $\rightarrow$ **Yellow** (`rule_only_yellow`)
3. **No Rule Hit + Neural Score $\ge 0.80$** $\rightarrow$ **Red** (`neural_only_red`)
4. **No Rule Hit + Neural Score $0.50\text{–}0.79$** $\rightarrow$ **Yellow** (`neural_only_yellow`)
5. **Otherwise** $\rightarrow$ **Green** (`benign_green`)

Official Bangladeshi MFS customer care uses **shortcodes only** (`16247` bKash, `16167` Nagad, `16216` Rocket, `16268` Upay) — never personal `01X` mobile numbers asking for an OTP or PIN.

---

## 3. Leak-Free Dataset & Evaluation Protocol

To avoid inflated metrics caused by template memorization (`SPEC.md` Rule 1), every record is tagged with a `family_id` and split strictly at the **family level**:
- **Full Corpus (`data/raw/full_corpus.jsonl`):** `1,600` validated rows (`800` scam across `20` scenario families covering `support_impersonation`, `otp_pin_extraction`, `fake_urgency`, and `wrong_number_refund`; `800` hard-negative benign rows across `16` families covering family bKash transfers, friends dinner splits, rent/tuition, merchant payments, and official `16247`/`16167` anti-scam warning SMS).
- **Zero-Leakage Family Split:**
  - `train.jsonl`: `1,070` rows
  - `val.jsonl`: `220` rows
  - `test_heldout_families.jsonl`: `310` rows across **7 unseen families** (`4` scam, `3` benign), with `>= 40` positive rows per tactic and `0` `family_id` overlap across splits.
- **External Out-of-Distribution Stress Test:** `900` normalized samples (`450` scam / `450` benign) from `Xrenes/BanglaPhish-2026` (`data/raw/banglaphish_ood.jsonl`).
- **Provenance Note (`SPEC.md` Rule 5):** Dataset templates carry `reviewed_by_native: false` until human native-speaker review is logged.

---

## 4. Real Benchmarks & Key Empirical Findings

All tables below report **observed JSON outputs** in [`results/`](file:///Users/brintodas/Downloads/SheildCall%20BD/results) with zero mocked or interpolated figures.

### Table 1 — Held-Out Unseen Family Evaluation (`310` rows, `combined` Bangla + Banglish view)

| Model / Pipeline | Mode / Variant | Scam Recall | Benign FPR | Macro-F1 | Tactic Macro-F1 | p95 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Keyword Substring | No warning guards (CPU) | 87.5% | 33.3% | 0.7704 | 0.7924 | 0.04 ms |
| `char_wb (3-5)` TF-IDF + LogReg | Raw Banglish (CPU) | 93.8% | 0.0% | 0.9677 | 0.7575 | 1.17 ms |
| `char_wb (3-5)` TF-IDF + Rule Fusion | Hybrid (CPU) | **100.0%** | **0.0%** | **1.0000** | **0.8329** | **0.95 ms** |
| `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) | Zero-shot LLM (GPU) | 94.4% | 34.7% | 0.7973 | 0.5010 | 3,583.0 ms |
| `Qwen/Qwen2.5-7B-Instruct` + Rule Fusion | Hybrid LLM (GPU) | 100.0% | 34.7% | 0.8253 | 0.5962 | 3,583.0 ms |
| `csebuetnlp/banglishbert` (FP32) | Neural Only, Raw (GPU) | 87.5% | 0.0% | 0.9354 | 0.6434 | 25.11 ms |
| `csebuetnlp/banglabert` (PyTorch FP32) | Neural Only, Raw (CPU) | 98.1% | 0.0% | 0.9903 | 0.6611 | 106.73 ms |
| `csebuetnlp/banglabert` (ONNX FP32, `422.3 MB`) | Neural Only, Raw (CPU) | 98.1% | 0.0% | 0.9903 | 0.6611 | 67.71 ms |
| `csebuetnlp/banglabert` (ONNX INT8, `177.7 MB`) | Neural Only, Raw (CPU) | 97.5% | 0.0% | 0.9871 | 0.6979 | 58.80 ms |
| **`csebuetnlp/banglabert` INT8 ONNX + Rule Fusion** | **Hybrid Core (CPU)** | **100.0%** | **0.0%** | **1.0000** | **0.7070** | **58.80 ms** |

- **SPEC Target Comparison (`combined`):** Scam Recall `100.0%` (target `>= 90%`), Benign FPR `0.0%` (target `<= 3%`), CPU p95 Latency `58.80 ms` (target `<= 100 ms`).
- **INT8 ONNX Engineering (`results/onnx_export.json`):** Exporting with `attn_implementation="eager"`, `quant_pre_process(..., skip_symbolic_shape=True)`, and `QUInt8` dynamic MatMul-only quantization while **excluding `embeddings` and `classifier` head nodes** cut model size by **57.92%** (`422.28 MB -> 177.68 MB`), reduced CPU p95 latency from `106.73 ms` (PyTorch FP32) to **`58.80 ms`** (`45.15 ms` p50), and kept INT8-vs-PyTorch mean probability drift at **`0.0193`** (`99.68%` binary agreement; vs. `0.2262` drift before node exclusion).

### Table 2 — External OOD Generalization (`Xrenes/BanglaPhish-2026`, `900` rows)

| Model Backbone | Text View / Norm | OOD Macro-F1 (Fused) | OOD Scam Recall | OOD Benign FPR |
| :--- | :--- | :---: | :---: | :---: |
| `csebuetnlp/banglabert` | `bangla_only` / `raw` | **0.6870** | 98.9% | 56.7% |
| `csebuetnlp/banglabert` | `combined` / `raw` | **0.6290** | 49.3% | **22.0%** |
| `csebuetnlp/banglabert` | `combined` / `canonical` | 0.5259 | 24.4% | 8.7% |
| `csebuetnlp/banglishbert` | `combined` / `raw` | 0.3383 | 100.0% | **99.6%** |
| `csebuetnlp/banglishbert` | `combined` / `canonical` | 0.3333 | 100.0% | **100.0%** |

> **Empirical Finding 1 — OOD Style-Bias:** On unseen formal Bangladeshi banking/notice corpora (`BanglaPhish-2026`), `BanglishBERT` suffered catastrophic false-positive collapse (**99.6%–100.0% benign FPR**), whereas `BanglaBERT` retained 78.0% benign specificity (`22.0%` FPR) on `combined` and `0.6870` Macro-F1 on `bangla_only`—directly governing our selection of `csebuetnlp/banglabert` for INT8 ONNX deployment and proving why domain-diverse negative mining is essential before commercial rollout.

### Table 3 — End-to-End Speech-to-Alert Evaluation (`50` Clean vs. `50` Speakerphone-Degraded Clips)

Every audio clip from `test_heldout_families.jsonl` (`25` scam + `25` benign) was sliced with 3–5 s energy VAD, transcribed with Whisper, and classified **strictly on the noisy ASR transcript**:

| Whisper Model | Audio Condition | Corpus WER | Scam Recall | Benign FPR | Macro-F1 | Chunk p95 Latency | Median TTFA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | Clean 16 kHz | 0.741* | **96.0%** (`24/25`) | 8.0% | 0.9400 | 1,582.7 ms | **8.16 s** |
| `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | Speakerphone Degraded (300–3400 Hz + echo + noise) | 1.039 (`+0.298`) | 20.0% (`5/25`) | 0.0% | 0.5238 | 1,531.1 ms | 8.04 s |
| `shamim1122/whisper-small-bangla-onnx` (8-bit ONNX) | Clean 16 kHz (Constrained `GenerationConfig`) | 1.155 | 4.0% (`1/25`) | 0.0% | 0.3763 | 4,853.4 ms | 12.09 s |
| `shamim1122/whisper-small-bangla-onnx` (8-bit ONNX) | Speakerphone Degraded (Constrained) | 1.282 (`+0.127`) | 0.0% (`0/25`) | 0.0% | 0.3333 | 4,577.2 ms | None |

*\*Surface WER is inflated even on intelligible clean transcripts because `tugstugi` spells out Bangla numerals as words (`১২০০` $\rightarrow$ `এক হাজার দুশো`, `018...` $\rightarrow$ `শূন্য এক আট...`).*

- **Empirical Finding 2 — 8-Bit Whisper Decoder UTF-8 Corruption & Repetition Loops:** Before applying `GenerationConfig(language="bn", task="transcribe", max_new_tokens=96, no_repeat_ngram_size=3)` (clearing missing multilingual prompt tokens on community fine-tunes), `shamim1122/whisper-small-bangla-onnx` drifted into English translation hallucinations and decoder loops (`clean_wer = 4.272`, `degraded_wer = 6.267`, `p95 = 8,415.8 ms`). Constraining decoding eliminated loops (`WER 4.272 -> 1.155`), but exposed malformed UTF-8 Bangla byte-BPE tokens (`গৠন`, `মতড়ৎ`, ``) caused by aggressive 8-bit decoder weight quantization.
- **Empirical Finding 3 — Speakerphone Bandpass Loanword Substitution (`ওটিপি → অতিথি`):** Under `300–3400 Hz` telephone bandpass filtering plus room echo, Whisper's Bangla language prior regularly misrecognized English MFS loanwords whose consonant bursts sit above `3.4 kHz`—for example transcribing `ওটিপি` ("OTP") as **`অতিথি`** ("guest"), `কোডটা` ("the code") as `কোর্টটা`, and `পিন` ("PIN") as `তিন` ("three")—erasing exact trigger tokens and dropping end-to-end scam recall from `96.0%` to `20.0%`. This validates keeping text as the primary defense while motivating telephony-augmented ASR and phonetically fuzzy Bangla rules in future work.

---

## 5. Zero-Cost Static Web App (`web/`)

All four modes run locally in the browser with **zero backend servers**:
1. **SMS / WhatsApp Checker:** Runs our exact JS port of `src/rules.py` (`web/rules.js`) + `src/fusion.py` (`web/fusion.js`) paired with a trained client-side `char_wb (3-5)` LogisticRegression scorer (`web/assets/char_wb_logreg.json`, `718 KB`), plus an optional browser WASM INT8 ONNX loader (`model_int8.onnx` local file or HF Hub URL).
2. **Built-In Bangla Scam Call Replay & ASR Traces:** Streams 4 demo `16 kHz` WAV clips chunk-by-chunk with live escalation (showing deceptive safety warnings staying Green until solicitation arrives) alongside a Clean vs. Speakerphone-Degraded ASR trace explorer loaded directly from `results/asr_pipeline_eval.json`.
3. **Live Mic (Speakerphone Simulator):** Uses the browser Web Speech API (`bn-BD`, zero 290 MB download) for transient real-time transcript scoring with an interactive simulator fallback when Web Speech is unavailable.
4. **Dynamic Benchmark Dashboard:** Fetches `./results/*.json` live—zero hardcoded numbers, automatically displaying `"Pending"` if any file is absent.

---

## 6. Local Quickstart & One-Click Deployment

### Run Locally
```bash
# 1. Verify tests (including Python-vs-JS exact parity via Node.js)
python3 -m pytest -v

# 2. Build/sync static web assets (web/results/, web/assets/demo/, web/assets/char_wb_logreg.json)
python3 -m src.build_web_assets

# 3. Preview locally
python3 -m http.server 8765 --directory web
```

### Deploy to GitHub Pages (1-Click)
1. Push this repository to GitHub (`.github/workflows/deploy-pages.yml` is already configured).
2. In your GitHub repository, open **Settings $\rightarrow$ Pages $\rightarrow$ Build and deployment $\rightarrow$ Source** and select **GitHub Actions**.
3. Every push to `main` automatically runs `python3 -m src.build_web_assets` and deploys `web/` to GitHub Pages.

### Deploy to Hugging Face Static Spaces (1-Click)
1. Run `python3 -m src.build_web_assets` locally so `web/results/`, `web/assets/`, `index.html`, `styles.css`, `app.js`, `rules.js`, and `fusion.js` are populated.
2. Create a new Hugging Face Space with **Space SDK: `Static`** (`Blank` template).
3. Either upload the contents of `web/` to the root of the Space repository, or push this repo and add `app_file: web/index.html` to the Space's YAML frontmatter in `README.md`:
   ```yaml
   ---
   title: ShieldCall BD
   sdk: static
   app_file: web/index.html
   ---
   ```

---

## 7. Licensing & Commercial Replacement Guide

| Component | Artifact / Model | License | Commercial Use? |
| :--- | :--- | :--- | :--- |
| Text Encoder | `csebuetnlp/banglabert`, `csebuetnlp/banglishbert` | `CC BY-NC-SA 4.0` | **No** (research only) |
| External OOD Set | `Xrenes/BanglaPhish-2026` | `CC BY-NC 4.0` | **No** (research only) |
| Browser Bangla ASR | `shamim1122/whisper-small-bangla-onnx` | `Apache-2.0` | Yes (note 8-bit quality gap above) |
| Code-Switched ASR | `the-blue-panther/whisper-small-benglish` | `MIT` | Yes |
| Offline Ref ASR | `bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium` | `Apache-2.0` | Yes |
| Code / Rules / Web UI | `src/*`, `web/*`, `tests/*` | Research Prototype (`CC BY-NC-SA 4.0` w/ NC models) | Replace NC weights first |

**To ship commercially:** Swap `csebuetnlp/banglabert` for a permissively licensed multilingual encoder such as `xlm-roberta-base` (`MIT`), train strictly on natively authored/cleared commercial data, and replace any `CC BY-NC*` evaluation datasets before packaging.
