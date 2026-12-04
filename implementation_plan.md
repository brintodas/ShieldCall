# ShieldCall BD — Week 3 Implementation Plan (INT8 ONNX Export, Bangla ASR Speech Layer & Full-Pipeline Noisy Audio Evaluation)

## Goal
Deliver Week 3 of **ShieldCall BD** in `/Users/brintodas/Downloads/SheildCall BD` strictly following `SPEC.md`:
1. Update `implementation_plan.md` **first** (in both the Antigravity artifact directory and workspace root) before editing any other files.
2. Update `.gitignore` to keep large audio datasets (`data/audio_eval/*`) and model checkpoints/ONNX binaries (`models/`, `*.onnx`) ignored while explicitly allowing `data/audio_eval/demo/` (`!data/audio_eval/demo/`, `!data/audio_eval/demo/**`) for Week 4's Scam Call Replay mode.
3. Update `tests/test_baselines_and_pipeline.py` so the newly added real Colab benchmark files (`results/neural_eval.json` and `results/zeroshot_llm.json`) are schema-checked when present rather than asserted absent.
4. Implement `src/export_onnx.py` to select and export fine-tuned `csebuetnlp/banglabert` (chosen over `csebuetnlp/banglishbert` due to markedly stronger OOD generalization on `Xrenes/BanglaPhish-2026` in `results/neural_eval.json`) to FP32 and INT8 dynamic-quantized ONNX (`models/onnx/`), verify max/mean probability drift vs. PyTorch on `data/processed/test_heldout_families.jsonl`, measure pure-CPU single-sample `p50`/`p95` latency (ms) and file sizes (MB), support `--train-if-missing` for one-command Colab execution, and write real metrics to `results/onnx_export.json` (never mocked locally).
5. Implement `src/generate_audio_eval.py` to sample 50 stratified clips from `data/processed/test_heldout_families.jsonl` (`25` scam covering all 4 tactics + `25` benign hard negatives), synthesize clean 16 kHz mono Bangla speech WAVs (`edge-tts` -> `gTTS` -> macOS `say -v Piya` fallback), create realistic speakerphone-degraded counterparts (300–3400 Hz Butterworth bandpass, early room reflections, 18 dB SNR ambient noise, and low-bitrate codec/μ-law compression), write `data/audio_eval/manifest.jsonl`, and export 4 compact demo clips + `demo_manifest.json` into `data/audio_eval/demo/`.
6. Implement `src/eval_asr_pipeline.py` to slice audio into 3–5 s speech chunks with VAD (skipping silence), transcribe with `shamim1122/whisper-small-bangla-onnx` (`Apache-2.0`) plus optional `--compare-benglish` (`the-blue-panther/whisper-small-benglish`, `MIT`) and `--compare-reference` (`bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`, `Apache-2.0`), score rolling *actual noisy ASR transcripts* through the INT8 ONNX classifier + `src/rules.py` + `src/fusion.py`, and save real WER, scam recall, benign FPR, per-chunk latency (ms), and simulated time-to-first-alert (s) to `results/asr_pipeline_eval.json` (never mocked locally).
7. Implement `tests/test_week3_pipeline.py`, generate the local 50-clip audio set + 4 committed demo clips in `data/audio_eval/demo/`, run `pytest -v`, and append chronological **Entry 7** to `BUILD_LOG.md`.

---

## Ordered Execution Steps

### Step 1: Update `implementation_plan.md` First (Before Editing Any Other Files)
1. Update `/Users/brintodas/.gemini/antigravity/brain/3533a467-7548-48d9-8f98-70de8efd1328/implementation_plan.md`.
2. Write the identical updated `implementation_plan.md` to `/Users/brintodas/Downloads/SheildCall BD/implementation_plan.md`.

### Step 2: Update `.gitignore` & Existing Result-File Test Assertion
1. Ignore `data/audio_eval/*` while un-ignoring `!data/audio_eval/demo/` and `!data/audio_eval/demo/**`.
2. Update `tests/test_baselines_and_pipeline.py` so existing real Colab outputs (`results/neural_eval.json`, `results/zeroshot_llm.json`) are validated if present while asserting `results/onnx_export.json` and `results/asr_pipeline_eval.json` are not mocked locally.

### Step 3: Implement `src/export_onnx.py`
1. `select_best_backbone_from_eval()` comparing `csebuetnlp/banglabert` vs `csebuetnlp/banglishbert` in `results/neural_eval.json`.
2. `compute_parity_metrics()` verifying FP32 and INT8 probability drift and binary agreement vs. PyTorch.
3. `OnnxScamClassifier` CPU inference wrapper (`CPUExecutionProvider`) reusable by `src/eval_asr_pipeline.py`.
4. `export_banglabert_to_onnx()` with `--train-if-missing` (loading strict `family_id` splits via `src/train_classifier.py`), `model_fp32.onnx`, `model_int8.onnx`, latency/size benchmarking, and real output to `results/onnx_export.json`.

### Step 4: Implement `src/generate_audio_eval.py` & Generate 50 Clips + 4 Demo Clips
1. Stratified 50-clip sampling from `data/processed/test_heldout_families.jsonl` (25 scam covering all 4 tactics + 25 benign).
2. Clean 16 kHz mono WAV synthesis (`edge-tts` -> `gTTS` -> macOS `say -v Piya` + `ffmpeg`).
3. Speakerphone degradation (`300–3400 Hz` bandpass, room reflections, `18 dB` SNR noise, soft clip + G.711 μ-law / optional codec).
4. Write `data/audio_eval/manifest.jsonl` and 4 compact replay clips + `demo_manifest.json` in `data/audio_eval/demo/`.

### Step 5: Implement `src/eval_asr_pipeline.py`
1. `normalize_for_wer` and `compute_wer` (Levenshtein word error rate).
2. `slice_audio_with_vad` (3.0–5.0 s speech chunking skipping silence).
3. `evaluate_clip_stream` (rolling noisy ASR transcript -> `OnnxScamClassifier` + `src/rules.py` + `src/fusion.py`, measuring time-to-first-alert and per-chunk latency).
4. `run_asr_pipeline_eval` supporting `shamim1122/whisper-small-bangla-onnx`, `--compare-benglish`, `--compare-reference`, latency fallback reporting, `--max-samples`, and saving real results to `results/asr_pipeline_eval.json`.

### Step 6: Write `tests/test_week3_pipeline.py`, Run `pytest -v`, and Append Entry 7 to `BUILD_LOG.md`
1. Verify all unit tests, demo clips, gitignore rules, and document everything in `BUILD_LOG.md`.
