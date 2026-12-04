"""Unit and integration tests for Week 3 ONNX export, audio generation, and ASR pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from src.eval_asr_pipeline import compute_wer, evaluate_clip_stream, slice_audio_with_vad
from src.export_onnx import (
    collect_excluded_quant_nodes,
    compute_parity_metrics,
    export_banglabert_to_onnx,
    select_best_backbone_from_eval,
)
from src.generate_audio_eval import (
    TARGET_SR,
    degrade_speakerphone_audio,
    load_wav_mono_16k,
    resample_to_16k_mono,
    save_wav_mono_16k,
    select_audio_eval_samples,
)
from src.schema import ALLOWED_TACTICS, load_and_validate_jsonl


def test_audio_resampling_and_wav_roundtrip_16k_mono(tmp_path: Path) -> None:
    orig_sr = 24000
    t = np.linspace(0, 1.0, orig_sr, endpoint=False, dtype=np.float32)
    stereo_24k = np.column_stack([0.4 * np.sin(2 * np.pi * 600 * t), 0.4 * np.sin(2 * np.pi * 600 * t)])
    mono_16k = resample_to_16k_mono(stereo_24k, orig_sr=orig_sr)

    assert mono_16k.ndim == 1
    assert mono_16k.dtype == np.float32
    assert mono_16k.size == TARGET_SR

    wav_file = tmp_path / "roundtrip.wav"
    save_wav_mono_16k(wav_file, mono_16k, sr=TARGET_SR)
    with wave.open(str(wav_file), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TARGET_SR
        assert wf.getsampwidth() == 2

    reloaded, sr = load_wav_mono_16k(wav_file)
    assert sr == TARGET_SR
    assert reloaded.size == TARGET_SR


def test_speakerphone_degradation_preserves_shape_and_bandlimits_spectrum() -> None:
    sr = TARGET_SR
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    # Multi-tone signal: out-of-band low (80 Hz), speech band (1000 Hz), out-of-band high (6200 Hz)
    clean = (
        0.35 * np.sin(2 * np.pi * 80.0 * t)
        + 0.35 * np.sin(2 * np.pi * 1000.0 * t)
        + 0.35 * np.sin(2 * np.pi * 6200.0 * t)
    ).astype(np.float32)

    degraded = degrade_speakerphone_audio(clean, sr=sr, seed=42, snr_db=18.0, use_ffmpeg_codec=False)
    assert degraded.shape == clean.shape
    assert degraded.dtype == np.float32
    assert float(np.max(np.abs(degraded))) <= 0.9501
    assert not np.allclose(degraded, clean)

    freqs = np.fft.rfftfreq(degraded.size, d=1.0 / sr)
    mag = np.abs(np.fft.rfft(degraded))
    in_band_power = float(np.max(mag[(freqs >= 900) & (freqs <= 1100)]))
    low_oob_power = float(np.max(mag[(freqs >= 60) & (freqs <= 100)]))
    high_oob_power = float(np.max(mag[(freqs >= 6000) & (freqs <= 6400)]))

    assert low_oob_power < 0.25 * in_band_power
    assert high_oob_power < 0.25 * in_band_power


def test_audio_eval_selection_manifest_and_committed_demo_clips() -> None:
    test_records = load_and_validate_jsonl("data/processed/test_heldout_families.jsonl")
    picked = select_audio_eval_samples(test_records, num_scam=25, num_benign=25, seed=42)
    assert len(picked) == 50
    assert sum(1 for r in picked if r.label == 1) == 25
    assert sum(1 for r in picked if r.label == 0) == 25
    assert {t for r in picked for t in r.tactics} == set(ALLOWED_TACTICS)

    manifest_path = Path("data/audio_eval/manifest.jsonl")
    assert manifest_path.exists()
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 50
    assert sum(1 for r in rows if r["label"] == 1) == 25
    assert sum(1 for r in rows if r["label"] == 0) == 25
    for row in rows[:4]:
        assert Path(row["clean_path"]).exists()
        assert Path(row["degraded_path"]).exists()
        assert row["sample_rate"] == TARGET_SR
        assert row["duration_sec"] > 0.5

    demo_manifest_path = Path("data/audio_eval/demo/demo_manifest.json")
    assert demo_manifest_path.exists()
    demo_entries = json.loads(demo_manifest_path.read_text(encoding="utf-8"))
    assert len(demo_entries) == 4
    assert sum(1 for d in demo_entries if d["label"] == 1) == 2
    assert sum(1 for d in demo_entries if d["label"] == 0) == 2
    for d in demo_entries:
        samples, sr = load_wav_mono_16k(d["path"])
        assert sr == TARGET_SR
        assert samples.size > sr  # at least 1s of non-empty audio
        assert float(np.max(np.abs(samples))) > 0.05


def test_compute_wer_normalization_and_edit_counts() -> None:
    # Identical after Bengali digit + punctuation normalization -> 0.0 WER
    wer_eq, edits_eq, ref_n = compute_wer(
        "বিকাশে ৫০০ টাকা পাঠাও!",
        "বিকাশে 500 টাকা পাঠাও",
    )
    assert wer_eq == pytest.approx(0.0)
    assert edits_eq == 0
    assert ref_n == 4

    # 1 substitution out of 4 words -> 0.25 WER
    wer_sub, edits_sub, _ = compute_wer(
        "আপনার বিকাশ পিনটা বলেন",
        "আপনার নগদ পিনটা বলেন",
    )
    assert edits_sub == 1
    assert wer_sub == pytest.approx(0.25)

    # 1 deletion + 1 insertion
    wer_del, edits_del, _ = compute_wer("এক দুই তিন", "এক তিন চার")
    assert edits_del == 2
    assert wer_del == pytest.approx(2.0 / 3.0)


def test_vad_chunker_and_rolling_noisy_asr_evaluation() -> None:
    sr = TARGET_SR
    # Pure silence yields 0 chunks
    silence = np.zeros(2 * sr, dtype=np.float32)
    assert slice_audio_with_vad(silence, sr=sr) == []

    # 1.5s leading silence + 8.0s active tone + 1.5s trailing silence -> >= 2 chunks, each <= 5.0s
    t_speech = np.linspace(0, 8.0, 8 * sr, endpoint=False, dtype=np.float32)
    speech = 0.25 * np.sin(2 * np.pi * 500.0 * t_speech)
    padded = np.concatenate([np.zeros(int(1.5 * sr), dtype=np.float32), speech, np.zeros(int(1.5 * sr), dtype=np.float32)])

    chunks = slice_audio_with_vad(padded, sr=sr, min_chunk_sec=3.0, max_chunk_sec=5.0)
    assert len(chunks) >= 2
    assert chunks[0].start_sec >= 1.2
    assert all(0.0 < (c.end_sec - c.start_sec) <= 5.05 for c in chunks)

    # Simulate noisy chunked ASR transcripts -> Red scam alert on chunk 1
    scam_transcripts = iter(["হ্যালো আমি বিকাশ অফিস থেকে বলছি", "আপনার ওটিপি কোডটা বলেন"])
    scam_res = evaluate_clip_stream(
        padded,
        sr,
        transcribe_fn=lambda _wav: (next(scam_transcripts, ""), 120.0),
        classify_probs_fn=lambda txt: (
            {"support_impersonation": 0.65, "otp_pin_extraction": 0.72 if "ওটিপি" in txt else 0.15},
            18.0,
        ),
    )
    assert scam_res.alert_triggered is True
    assert scam_res.pred_label == 1
    assert scam_res.final_alert_level == "Red"
    assert scam_res.time_to_first_alert_sec is not None and scam_res.time_to_first_alert_sec > 0.0

    # Benign transcript stays Green
    benign_transcripts = iter(["পিন্টু ভাই শপিং এর পর", "৪৫০ টাকা আমার বিকাশে দিও"])
    benign_res = evaluate_clip_stream(
        padded,
        sr,
        transcribe_fn=lambda _wav: (next(benign_transcripts, ""), 110.0),
        classify_probs_fn=lambda _txt: ({"support_impersonation": 0.03, "otp_pin_extraction": 0.02}, 15.0),
    )
    assert benign_res.alert_triggered is False
    assert benign_res.pred_label == 0
    assert benign_res.final_alert_level == "Green"
    assert benign_res.time_to_first_alert_sec is None


def test_backbone_selection_and_onnx_parity_checks() -> None:
    excluded = collect_excluded_quant_nodes(
        [
            "/base_model/electra/embeddings/LayerNorm/Add",
            "/base_model/electra/encoder/layer.0/attention/self/query/MatMul",
            "/base_model/electra/encoder/layer.0/output/dense/MatMul",
            "/base_model/classifier/dense/MatMul",
            "/base_model/classifier/out_proj/MatMul",
            "",
        ]
    )
    assert excluded == [
        "/base_model/electra/embeddings/LayerNorm/Add",
        "/base_model/classifier/dense/MatMul",
        "/base_model/classifier/out_proj/MatMul",
    ]

    selection = select_best_backbone_from_eval("results/neural_eval.json")
    assert selection["selected_model"] == "csebuetnlp/banglabert"
    assert selection["banglabert_ood_macro_f1"] > selection["banglishbert_ood_macro_f1"]

    pt = np.array([[0.85, 0.12, 0.70, 0.05], [0.04, 0.03, 0.05, 0.02]], dtype=np.float64)
    fp32 = pt + np.array([[1e-5, -1e-5, 2e-5, 0.0], [0.0, 1e-5, -1e-5, 0.0]])
    int8 = pt + np.array([[-0.01, 0.01, -0.02, 0.01], [0.01, -0.01, 0.01, 0.0]])

    parity = compute_parity_metrics(pt, fp32, int8)
    assert parity["parity_passed"] is True
    assert parity["int8_binary_agreement_rate"] == pytest.approx(1.0)

    # Excessive FP32 or INT8 drift must raise AssertionError
    with pytest.raises(AssertionError, match="FP32 ONNX drift"):
        compute_parity_metrics(pt, pt + 0.05, int8, fp32_max_tol=1e-3)

    with pytest.raises(AssertionError, match="INT8 ONNX mean drift"):
        compute_parity_metrics(pt, fp32, np.clip(pt + 0.25, 0.0, 1.0), int8_mean_tol=0.05)


def test_week3_cli_help_and_no_mocked_outputs(tmp_path: Path) -> None:
    for mod in ("src.export_onnx", "src.generate_audio_eval", "src.eval_asr_pipeline"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    try:
        import onnxruntime  # noqa: F401
        import torch  # noqa: F401
        has_export_deps = True
    except ImportError:
        has_export_deps = False

    if not has_export_deps:
        fake_onnx_res = tmp_path / "onnx_export.json"
        with pytest.raises(RuntimeError, match="ONNX export requires"):
            export_banglabert_to_onnx(
                output_dir=tmp_path / "onnx_dir",
                results_path=fake_onnx_res,
            )
        assert not fake_onnx_res.exists()

    onnx_path = Path("results/onnx_export.json")
    if onnx_path.exists():
        onnx_data = json.loads(onnx_path.read_text(encoding="utf-8"))
        assert onnx_data["backbone_selection"]["selected_model"] == "csebuetnlp/banglabert"
        assert onnx_data["parity"]["parity_passed"] is True
        assert onnx_data["parity"]["int8_vs_pytorch_mean_abs_diff"] <= 0.05
        assert onnx_data["artifacts"]["int8_size_mb"] > 0

    asr_path = Path("results/asr_pipeline_eval.json")
    if asr_path.exists():
        asr_data = json.loads(asr_path.read_text(encoding="utf-8"))
        assert asr_data["evaluated_clips"] == 50
        for expected_model in (
            "shamim1122/whisper-small-bangla-onnx",
            "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium",
        ):
            assert expected_model in asr_data["asr_models"]
            assert "clean" in asr_data["asr_models"][expected_model]
            assert "degraded" in asr_data["asr_models"][expected_model]
