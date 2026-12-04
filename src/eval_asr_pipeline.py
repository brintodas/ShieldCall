"""End-to-end VAD + Bangla Whisper ASR + INT8 ONNX + Rule/Fusion evaluation for ShieldCall BD.

Strictly evaluates the classifier and deterministic rule layer on *actual noisy ASR
transcripts* (never ground-truth text), measuring clean vs. speakerphone-degraded WER,
end-to-end scam recall, benign FPR, per-chunk latency (ms), and time-to-first-alert (s).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.export_onnx import OnnxScamClassifier
from src.fusion import fuse_decision
from src.generate_audio_eval import TARGET_SR, load_wav_mono_16k
from src.metrics import compute_classification_metrics
from src.schema import ALLOWED_TACTICS

PRIMARY_BROWSER_ASR = "shamim1122/whisper-small-bangla-onnx"
CODE_SWITCHED_ASR = "the-blue-panther/whisper-small-benglish"
OFFLINE_REFERENCE_ASR = "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"
FALLBACK_TINY_ASR = "openai/whisper-tiny"

ASR_GENERATION_KWARGS: dict[str, Any] = {
    "language": "bn",
    "task": "transcribe",
    "max_new_tokens": 96,
    "no_repeat_ngram_size": 3,
}

_BN_DIGIT_TRANSLATION = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_WER_PUNCT_RE = re.compile(r"[।.,!?;:\"'`~@#$%^&*()\[\]{}<>/\\|_+=\-–—]+")


@dataclass(frozen=True)
class AudioChunk:
    """Active speech chunk produced by energy-based VAD."""

    chunk_index: int
    start_sec: float
    end_sec: float
    samples: np.ndarray


@dataclass(frozen=True)
class ClipStreamResult:
    """Streaming evaluation trace for a single audio clip."""

    asr_transcript: str
    final_alert_level: str
    pred_label: int
    pred_tactics: list[str]
    alert_triggered: bool
    first_speech_sec: float
    simulated_alert_time_sec: float | None
    time_to_first_alert_sec: float | None
    num_chunks: int
    chunk_asr_latencies_ms: list[float]
    chunk_clf_latencies_ms: list[float]
    chunk_total_latencies_ms: list[float]


def normalize_for_wer(text: str) -> list[str]:
    """Normalize Bangla/Banglish transcript for word error rate calculation."""
    nfc = unicodedata.normalize("NFC", text).translate(_BN_DIGIT_TRANSLATION).lower()
    cleaned = _WER_PUNCT_RE.sub(" ", nfc)
    return [tok for tok in cleaned.split() if tok]


def compute_wer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """Compute word-level Levenshtein WER returning (wer, word_edits, ref_word_count)."""
    ref_words = normalize_for_wer(reference)
    hyp_words = normalize_for_wer(hypothesis)

    if not ref_words:
        edits = len(hyp_words)
        return (0.0 if edits == 0 else 1.0), edits, 0

    n_ref = len(ref_words)
    n_hyp = len(hyp_words)
    prev = list(range(n_hyp + 1))

    for i in range(1, n_ref + 1):
        curr = [i] + [0] * n_hyp
        r_word = ref_words[i - 1]
        for j in range(1, n_hyp + 1):
            cost = 0 if r_word == hyp_words[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr

    edits = prev[n_hyp]
    return float(edits / n_ref), edits, n_ref


def slice_audio_with_vad(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    *,
    min_chunk_sec: float = 3.0,
    max_chunk_sec: float = 5.0,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    min_rms_threshold: float = 0.008,
    silence_pad_frames: int = 12,
) -> list[AudioChunk]:
    """Slice 1D audio into 3-5 s active speech chunks using energy VAD, skipping silence."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"Expected 1D mono audio array, got shape {samples.shape}.")
    if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-4:
        return []

    frame_len = max(1, int(round((frame_ms / 1000.0) * sr)))
    hop_len = max(1, int(round((hop_ms / 1000.0) * sr)))

    if samples.size <= frame_len:
        rms_val = float(np.sqrt(np.mean(np.square(samples))))
        if rms_val < min_rms_threshold:
            return []
        return [AudioChunk(0, 0.0, float(samples.size / sr), samples)]

    num_frames = 1 + (samples.size - frame_len) // hop_len
    frame_rms = np.empty(num_frames, dtype=np.float32)
    for f_idx in range(num_frames):
        start = f_idx * hop_len
        seg = samples[start : start + frame_len]
        frame_rms[f_idx] = float(np.sqrt(np.mean(np.square(seg))))

    peak_rms = float(np.percentile(frame_rms, 95))
    thresh = max(min_rms_threshold, 0.10 * peak_rms)
    active = frame_rms >= thresh
    if not np.any(active):
        return []

    # Bridge brief inter-word pauses so natural speech stays contiguous before 3-5 s splitting.
    bridged = active.copy()
    last_active = -999999
    for idx in range(num_frames):
        if active[idx]:
            if 0 < idx - last_active <= silence_pad_frames:
                bridged[last_active:idx] = True
            last_active = idx

    # Extract contiguous active intervals in sample coordinates.
    intervals: list[tuple[int, int]] = []
    in_seg = False
    seg_start_frame = 0
    for idx, flag in enumerate(bridged):
        if flag and not in_seg:
            seg_start_frame = idx
            in_seg = True
        elif not flag and in_seg:
            s_samp = max(0, (seg_start_frame * hop_len) - int(0.05 * sr))
            e_samp = min(samples.size, (idx * hop_len) + frame_len + int(0.05 * sr))
            intervals.append((s_samp, e_samp))
            in_seg = False
    if in_seg:
        s_samp = max(0, (seg_start_frame * hop_len) - int(0.05 * sr))
        intervals.append((s_samp, samples.size))

    # Merge intervals separated by < 0.4 s
    merged: list[tuple[int, int]] = []
    for s_samp, e_samp in intervals:
        if merged and (s_samp - merged[-1][1]) <= int(0.40 * sr):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_samp))
        else:
            merged.append((s_samp, e_samp))

    min_len = int(round(min_chunk_sec * sr))
    max_len = int(round(max_chunk_sec * sr))

    chunks: list[AudioChunk] = []
    for seg_start, seg_end in merged:
        cursor = seg_start
        while cursor < seg_end:
            remaining = seg_end - cursor
            if remaining <= max_len:
                cut = seg_end
            else:
                search_start_frame = min(num_frames - 1, (cursor + min_len) // hop_len)
                search_end_frame = min(num_frames - 1, (cursor + max_len) // hop_len)
                if search_end_frame > search_start_frame:
                    min_rel = int(np.argmin(frame_rms[search_start_frame : search_end_frame + 1]))
                    cut = min(seg_end, (search_start_frame + min_rel) * hop_len)
                    if cut - cursor < min_len:
                        cut = min(seg_end, cursor + max_len)
                else:
                    cut = min(seg_end, cursor + max_len)

            chunk_samples = samples[cursor:cut]
            if float(np.sqrt(np.mean(np.square(chunk_samples)))) >= (min_rms_threshold * 0.5):
                chunks.append(
                    AudioChunk(
                        chunk_index=len(chunks),
                        start_sec=round(float(cursor / sr), 4),
                        end_sec=round(float(cut / sr), 4),
                        samples=chunk_samples,
                    )
                )
            cursor = cut

    return chunks


def evaluate_clip_stream(
    audio: np.ndarray,
    sr: int,
    transcribe_fn: Callable[[np.ndarray], tuple[str, float]],
    classify_probs_fn: Callable[[str], tuple[dict[str, float], float]],
    *,
    min_chunk_sec: float = 3.0,
    max_chunk_sec: float = 5.0,
) -> ClipStreamResult:
    """Evaluate a clip chunk-by-chunk using ONLY ASR transcripts (no ground-truth leakage)."""
    chunks = slice_audio_with_vad(
        audio,
        sr=sr,
        min_chunk_sec=min_chunk_sec,
        max_chunk_sec=max_chunk_sec,
    )
    if not chunks:
        return ClipStreamResult(
            asr_transcript="",
            final_alert_level="Green",
            pred_label=0,
            pred_tactics=[],
            alert_triggered=False,
            first_speech_sec=0.0,
            simulated_alert_time_sec=None,
            time_to_first_alert_sec=None,
            num_chunks=0,
            chunk_asr_latencies_ms=[],
            chunk_clf_latencies_ms=[],
            chunk_total_latencies_ms=[],
        )

    first_speech_sec = chunks[0].start_sec
    transcript_parts: list[str] = []
    asr_lats: list[float] = []
    clf_lats: list[float] = []
    tot_lats: list[float] = []

    simulated_alert_time: float | None = None
    final_alert = "Green"
    final_tactics: list[str] = []
    alert_triggered = False

    for chunk in chunks:
        chunk_text, asr_ms = transcribe_fn(chunk.samples)
        cleaned_chunk = chunk_text.strip()
        if cleaned_chunk:
            transcript_parts.append(cleaned_chunk)
        rolling_transcript = " ".join(transcript_parts).strip()

        if rolling_transcript:
            tactic_probs, clf_ms = classify_probs_fn(rolling_transcript)
        else:
            tactic_probs = {t: 0.0 for t in ALLOWED_TACTICS}
            clf_ms = 0.0

        decision = fuse_decision(tactic_probs, text=rolling_transcript)

        asr_lats.append(float(asr_ms))
        clf_lats.append(float(clf_ms))
        tot_lats.append(float(asr_ms + clf_ms))

        final_alert = decision.alert_level
        final_tactics = list(decision.active_tactics)
        if decision.is_scam_alert and not alert_triggered:
            alert_triggered = True
            simulated_alert_time = round(chunk.end_sec + ((asr_ms + clf_ms) / 1000.0), 4)

    time_to_first_alert = (
        round(max(0.0, simulated_alert_time - first_speech_sec), 4)
        if simulated_alert_time is not None
        else None
    )

    return ClipStreamResult(
        asr_transcript=" ".join(transcript_parts).strip(),
        final_alert_level=final_alert,
        pred_label=1 if alert_triggered or final_alert in ("Yellow", "Red") else 0,
        pred_tactics=final_tactics,
        alert_triggered=alert_triggered,
        first_speech_sec=first_speech_sec,
        simulated_alert_time_sec=simulated_alert_time,
        time_to_first_alert_sec=time_to_first_alert,
        num_chunks=len(chunks),
        chunk_asr_latencies_ms=asr_lats,
        chunk_clf_latencies_ms=clf_lats,
        chunk_total_latencies_ms=tot_lats,
    )


def _resolve_whisper_generation_config(model_id: str, model: Any) -> Any:
    """Resolve a multilingual Whisper GenerationConfig with cleared legacy forced_decoder_ids."""
    from transformers import GenerationConfig

    lower_id = model_id.lower()
    if "medium" in lower_id:
        base_repo = "openai/whisper-medium"
    elif "tiny" in lower_id:
        base_repo = "openai/whisper-tiny"
    else:
        base_repo = "openai/whisper-small"

    try:
        gen_cfg = GenerationConfig.from_pretrained(base_repo)
    except Exception:
        gen_cfg = copy.deepcopy(getattr(model, "generation_config", GenerationConfig()))

    gen_cfg.forced_decoder_ids = None
    model.generation_config = gen_cfg
    return gen_cfg


def _load_asr_transcriber(model_id: str) -> Callable[[np.ndarray], tuple[str, float]]:
    """Load ONNX or Transformers Whisper model and return a timed chunk transcriber."""
    try:
        from transformers import WhisperProcessor
    except ImportError as exc:
        raise RuntimeError(
            "ASR evaluation requires `transformers` (and `optimum[onnxruntime]` for ONNX Whisper). "
            "Install with: pip install transformers optimum[onnxruntime] onnxruntime torch"
        ) from exc

    is_onnx_repo = "onnx" in model_id.lower()
    if is_onnx_repo:
        try:
            from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
        except ImportError as exc:
            raise RuntimeError(
                f"Loading ONNX Whisper repo {model_id} requires `optimum[onnxruntime]`. "
                "Install with: pip install optimum[onnxruntime] onnxruntime"
            ) from exc

        processor = WhisperProcessor.from_pretrained(model_id)
        model = ORTModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            subfolder="onnx",
            encoder_file_name="encoder_model_quantized.onnx",
            decoder_file_name="decoder_model_merged_quantized.onnx",
            decoder_with_past_file_name="decoder_model_merged_quantized.onnx",
            use_merged=True,
        )
        gen_cfg = _resolve_whisper_generation_config(model_id, model)

        def _transcribe_onnx(chunk_samples: np.ndarray) -> tuple[str, float]:
            t0 = time.perf_counter()
            inputs = processor(chunk_samples, sampling_rate=TARGET_SR, return_tensors="pt")
            gen_ids = model.generate(
                inputs.input_features,
                generation_config=gen_cfg,
                **ASR_GENERATION_KWARGS,
            )
            text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return text, elapsed_ms

        return _transcribe_onnx

    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            f"Loading {model_id} requires `torch` and `transformers`. "
            "Install with: pip install torch transformers accelerate"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    gen_cfg = _resolve_whisper_generation_config(model_id, model)

    def _transcribe_pt(chunk_samples: np.ndarray) -> tuple[str, float]:
        t0 = time.perf_counter()
        inputs = processor(chunk_samples, sampling_rate=TARGET_SR, return_tensors="pt")
        feats = inputs.input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            gen_ids = model.generate(
                feats,
                generation_config=gen_cfg,
                **ASR_GENERATION_KWARGS,
            )
        text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return text, elapsed_ms

    return _transcribe_pt


def _load_audio_manifest(
    manifest_path: str | Path,
    *,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Audio manifest not found at {path}. Run `python3 -m src.generate_audio_eval` first."
        )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_samples is not None and max_samples < len(rows):
        scam_rows = [r for r in rows if r["label"] == 1]
        benign_rows = [r for r in rows if r["label"] == 0]
        half = max(1, max_samples // 2)
        picked = scam_rows[:half] + benign_rows[: max_samples - min(half, len(scam_rows))]
        return picked[:max_samples]
    return rows


def run_asr_pipeline_eval(
    *,
    manifest_path: str | Path = "data/audio_eval/manifest.jsonl",
    onnx_dir: str | Path = "models/onnx",
    asr_models: Sequence[str] = (PRIMARY_BROWSER_ASR,),
    output_path: str | Path = "results/asr_pipeline_eval.json",
    max_samples: int | None = None,
    chunk_budget_ms: float = 4000.0,
) -> dict[str, Any]:
    """Evaluate VAD + ASR + INT8 ONNX + rules/fusion on clean and degraded audio clips."""
    manifest = _load_audio_manifest(manifest_path, max_samples=max_samples)
    classifier = OnnxScamClassifier(onnx_dir, model_filename="model_int8.onnx")

    def _classify_timed(transcript: str) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        probs = classifier.predict_probs(transcript)
        return probs, (time.perf_counter() - t0) * 1000.0

    model_reports: dict[str, Any] = {}
    for asr_model_id in asr_models:
        transcribe_fn = _load_asr_transcriber(asr_model_id)
        condition_reports: dict[str, Any] = {}

        for condition in ("clean", "degraded"):
            path_key = "clean_path" if condition == "clean" else "degraded_path"
            y_true_bin: list[int] = []
            y_pred_bin: list[int] = []
            y_true_tactics: list[list[int]] = []
            y_pred_tactics: list[list[int]] = []
            total_edits = 0
            total_ref_words = 0
            clip_wers: list[float] = []
            chunk_asr_lats: list[float] = []
            chunk_clf_lats: list[float] = []
            chunk_tot_lats: list[float] = []
            alert_times: list[float] = []
            sample_traces: list[dict[str, Any]] = []

            for row in manifest:
                samples, sr = load_wav_mono_16k(row[path_key])
                stream_res = evaluate_clip_stream(
                    samples,
                    sr,
                    transcribe_fn,
                    _classify_timed,
                )
                wer_val, edits, ref_words = compute_wer(
                    row["ground_truth_text"],
                    stream_res.asr_transcript,
                )
                total_edits += edits
                total_ref_words += ref_words
                clip_wers.append(wer_val)

                y_true_bin.append(int(row["label"]))
                y_pred_bin.append(int(stream_res.pred_label))
                y_true_tactics.append([1 if t in row["tactics"] else 0 for t in ALLOWED_TACTICS])
                y_pred_tactics.append([1 if t in stream_res.pred_tactics else 0 for t in ALLOWED_TACTICS])

                chunk_asr_lats.extend(stream_res.chunk_asr_latencies_ms)
                chunk_clf_lats.extend(stream_res.chunk_clf_latencies_ms)
                chunk_tot_lats.extend(stream_res.chunk_total_latencies_ms)
                if row["label"] == 1 and stream_res.time_to_first_alert_sec is not None:
                    alert_times.append(stream_res.time_to_first_alert_sec)

                if len(sample_traces) < 6:
                    sample_traces.append(
                        {
                            "id": row["id"],
                            "label": row["label"],
                            "ground_truth": row["ground_truth_text"],
                            "asr_transcript": stream_res.asr_transcript,
                            "wer": round(wer_val, 4),
                            "final_alert_level": stream_res.final_alert_level,
                            "time_to_first_alert_sec": stream_res.time_to_first_alert_sec,
                        }
                    )

            cls_metrics = compute_classification_metrics(
                y_true_bin,
                y_pred_bin,
                y_true_tactics=np.asarray(y_true_tactics, dtype=np.int64),
                y_pred_tactics=np.asarray(y_pred_tactics, dtype=np.int64),
                latencies_ms=chunk_tot_lats,
            )
            corpus_wer = round(float(total_edits / max(1, total_ref_words)), 6)
            p95_chunk_tot = float(np.percentile(chunk_tot_lats, 95)) if chunk_tot_lats else 0.0
            condition_reports[condition] = {
                "corpus_wer": corpus_wer,
                "mean_clip_wer": round(float(np.mean(clip_wers)), 6) if clip_wers else 0.0,
                "classification": cls_metrics,
                "chunk_asr_p50_ms": round(float(np.percentile(chunk_asr_lats, 50)), 2) if chunk_asr_lats else 0.0,
                "chunk_asr_p95_ms": round(float(np.percentile(chunk_asr_lats, 95)), 2) if chunk_asr_lats else 0.0,
                "chunk_classifier_p95_ms": round(float(np.percentile(chunk_clf_lats, 95)), 2) if chunk_clf_lats else 0.0,
                "chunk_total_p95_ms": round(p95_chunk_tot, 2),
                "latency_fallback_recommended": p95_chunk_tot > chunk_budget_ms,
                "fallback_policy": f"Use {FALLBACK_TINY_ASR} or buffered 4-8 s lag if p95 > {chunk_budget_ms:.0f} ms",
                "time_to_first_alert_sec": {
                    "mean": round(float(np.mean(alert_times)), 3) if alert_times else None,
                    "median": round(float(np.median(alert_times)), 3) if alert_times else None,
                    "p95": round(float(np.percentile(alert_times, 95)), 3) if alert_times else None,
                    "detected_scam_clips": len(alert_times),
                },
                "sample_traces": sample_traces,
            }

        clean_wer = condition_reports["clean"]["corpus_wer"]
        degraded_wer = condition_reports["degraded"]["corpus_wer"]
        model_reports[asr_model_id] = {
            "clean": condition_reports["clean"],
            "degraded": condition_reports["degraded"],
            "wer_degradation_delta": round(degraded_wer - clean_wer, 6),
        }

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "onnx_dir": str(onnx_dir),
        "evaluated_clips": len(manifest),
        "chunk_budget_ms": chunk_budget_ms,
        "generation_config": dict(ASR_GENERATION_KWARGS),
        "asr_models": model_reports,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate VAD + Whisper ASR + INT8 ONNX + Rules/Fusion on noisy audio."
    )
    parser.add_argument("--manifest", default="data/audio_eval/manifest.jsonl")
    parser.add_argument("--onnx-dir", default="models/onnx")
    parser.add_argument("--output", default="results/asr_pipeline_eval.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--compare-benglish", action="store_true")
    parser.add_argument("--compare-reference", action="store_true")
    parser.add_argument("--asr-models", nargs="+", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.asr_models:
        models = list(args.asr_models)
    else:
        models = [PRIMARY_BROWSER_ASR]
        if args.compare_benglish:
            models.append(CODE_SWITCHED_ASR)
        if args.compare_reference:
            models.append(OFFLINE_REFERENCE_ASR)

    payload = run_asr_pipeline_eval(
        manifest_path=args.manifest,
        onnx_dir=args.onnx_dir,
        asr_models=models,
        output_path=args.output,
        max_samples=args.max_samples,
    )
    for model_id, rep in payload["asr_models"].items():
        d = rep["degraded"]
        cls = d["classification"]
        print(
            f"{model_id}: clean_wer={rep['clean']['corpus_wer']:.3f}, "
            f"degraded_wer={d['corpus_wer']:.3f}, "
            f"scam_recall={cls['scam_recall']:.3f}, benign_fpr={cls['benign_fpr']:.3f}, "
            f"chunk_p95={d['chunk_total_p95_ms']:.1f} ms"
        )
    print(f"Saved ASR pipeline evaluation to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
