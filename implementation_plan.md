# ShieldCall BD — Week 4 Implementation Plan (Zero-Cost Static Web Demo, Real Benchmark Dashboard & Portfolio README)

## Goal
Deliver Week 4 of **ShieldCall BD** in `/Users/brintodas/Downloads/SheildCall BD` strictly following `SPEC.md`:
1. Ingest `/Users/brintodas/Downloads/onnx_export (1).json` into `results/onnx_export.json` and merge `/Users/brintodas/Downloads/asr_pipeline_eval (1).json` (`shamim1122/whisper-small-bangla-onnx`) + `/Users/brintodas/Downloads/asr_tugstugi.json` (`bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`) into a unified `results/asr_pipeline_eval.json` while syncing the `GenerationConfig` (`language="bn"`, `task="transcribe"`, `max_new_tokens=96`, `no_repeat_ngram_size=3`) fix into `src/eval_asr_pipeline.py`.
2. Build `src/build_web_assets.py` to copy real `results/*.json` into `web/results/`, sync and chunk-annotate the 4 demo clips from `data/audio_eval/demo/` into `web/assets/demo/`, and export a leak-free `char_wb` (3–5) TF-IDF + LogisticRegression statistical scorer (`web/assets/char_wb_logreg.json`) trained strictly on `data/processed/train.jsonl`.
3. Build a zero-cost, zero-backend static web app in `web/` (`index.html`, `styles.css`, `app.js`, `rules.js`, `fusion.js`) deployable to GitHub Pages and Hugging Face Static Spaces with all 4 modes:
   - **Mode 1 — SMS / WhatsApp Checker (Reliable Core):** Exact JS port of `src/rules.py` + `src/fusion.py`, real `char_wb` local classifier (`< 2 ms`), optional client-side INT8 ONNX Runtime Web / Transformers.js hook, risk gauge, tactic breakdown, and highlighted trigger spans.
   - **Mode 2 — Built-in Bangla Scam Call Replay:** Interactive audio player for the 4 demo clips with synchronized chunk-by-chunk risk escalation plus Clean vs. Degraded ASR trace comparison from `results/asr_pipeline_eval.json` (`ওটিপি → অতিথি`, 8-bit UTF-8 byte-token corruption).
   - **Mode 3 — Live Mic (Speakerphone Simulator):** Transient Web Speech API (`bn-BD`) live transcription into `rules.js` + `fusion.js` with fallback banner and speakerphone simulation.
   - **Mode 4 — Benchmark Dashboard:** Dynamically fetches `web/results/*.json` (zero hardcoded metrics, `"Pending"` fallback if missing) and renders KPI cards, comparison tables, OOD `BanglaPhish-2026` style-bias analysis, ONNX compression/latency stats, and ASR WER/recall charts.
4. Add `.github/workflows/deploy-pages.yml` and `tests/test_week4_web.py` (including Node.js 1-to-1 Python-vs-JS parity tests), verify all 4 tabs in Chrome via Antigravity's `browser` subagent with zero console/fetch errors, write a portfolio-grade `README.md`, run `pytest -v`, and append chronological **Entry 11** to `BUILD_LOG.md`.

---

## Ordered Execution Steps

### Step 1: Write Updated `implementation_plan.md` First
- Save this plan in both `/Users/brintodas/.gemini/antigravity/brain/3533a467-7548-48d9-8f98-70de8efd1328/implementation_plan.md` and `/Users/brintodas/Downloads/SheildCall BD/implementation_plan.md` before editing any other files.

### Step 2: Merge Results JSONs, Sync `src/eval_asr_pipeline.py`, & Update Week 3 Tests
- Copy `onnx_export (1).json` -> `results/onnx_export.json`.
- Merge `asr_pipeline_eval (1).json` and `asr_tugstugi.json` into `results/asr_pipeline_eval.json` (preserving both models' clean/degraded metrics & sample traces plus the unconstrained pre-fix ablation note).
- Add `_resolve_whisper_generation_config` + `ASR_GENERATION_KWARGS` (`language="bn"`, `task="transcribe"`, `max_new_tokens=96`, `no_repeat_ngram_size=3`) to `src/eval_asr_pipeline.py`.
- Update `tests/test_week3_pipeline.py` to validate the real Colab JSONs in `results/onnx_export.json` and `results/asr_pipeline_eval.json`.

### Step 3: Implement `src/build_web_assets.py`
- Copy `results/*.json` -> `web/results/` (+ `manifest.json`).
- Copy `data/audio_eval/demo/*.wav` -> `web/assets/demo/` and enrich `web/assets/demo/demo_manifest.json` with VAD chunk timings + clause-aligned text chunks.
- Train and export leak-free `web/assets/char_wb_logreg.json` (`min_df=3`, `max_features=10000`, `C=2.0`, binary + 4 OneVsRest tactic heads) on `data/processed/train.jsonl` (`assert_zero_family_leakage` verified).

### Step 4: Build `web/` (`rules.js`, `fusion.js`, `index.html`, `styles.css`, `app.js`)
- 1-to-1 ES module port of `src/rules.py` and `src/fusion.py` plus `CharWbLinearScorer` and optional `OnnxBrowserClassifier` (`model_int8.onnx` local/HF hook).
- Responsive 4-tab UI implementing SMS/WhatsApp Checker, Scam Call Replay + ASR Trace Explorer, Live Mic (`bn-BD`), and dynamic Benchmark Dashboard.

### Step 5: Add `.github/workflows/deploy-pages.yml` & `tests/test_week4_web.py`
- CI workflow running `python3 -m src.build_web_assets` and deploying `web/` to GitHub Pages.
- Unit + Node.js Python-vs-JS parity tests + anti-hardcoding checks.

### Step 6: Browser Subagent Verification
- Run `python3 -m src.build_web_assets`, start `python3 -m http.server 8765 --directory web`, verify all 4 tabs in Chrome via `browser` subagent (zero console errors, zero failed network fetches), then stop the server.

### Step 7: Portfolio `README.md`, `pytest -v`, and `BUILD_LOG.md`
- Author complete `README.md` with honest benchmark tables, findings, licensing, and GitHub Pages / HF Static Space deploy instructions.
- Run `python3 -m pytest -v` and append Entry 11 to `BUILD_LOG.md`.
