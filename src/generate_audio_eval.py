"""Generate 50-clip clean & speakerphone-degraded Bangla audio eval set for ShieldCall BD.

Supports `edge-tts` (bn-BD-NabanitaNeural / bn-BD-PradeepNeural), `gTTS` fallback,
and offline macOS `say -v Piya` + `ffmpeg` fallback. Produces 16 kHz mono PCM WAVs,
`data/audio_eval/manifest.jsonl`, and 4 compact replay clips in `data/audio_eval/demo/`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl

TARGET_SR = 16000
EDGE_TTS_VOICES: tuple[str, str] = ("bn-BD-NabanitaNeural", "bn-BD-PradeepNeural")
TTSBackend = Literal["auto", "edge-tts", "gtts", "macos-say"]


def resample_to_16k_mono(audio: np.ndarray, orig_sr: int, *, target_sr: int = TARGET_SR) -> np.ndarray:
    """Convert arbitrary mono/multi-channel audio to float32 mono at target_sr (16 kHz)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")

    if arr.size == 0:
        return arr.astype(np.float32)

    if orig_sr != target_sr:
        gcd = int(np.gcd(orig_sr, target_sr))
        up = target_sr // gcd
        down = orig_sr // gcd
        arr = resample_poly(arr, up, down).astype(np.float32)

    peak = float(np.max(np.abs(arr)))
    if peak > 1.0:
        arr = (arr / peak).astype(np.float32)
    return arr


def save_wav_mono_16k(path: str | Path, audio: np.ndarray, sr: int = TARGET_SR) -> Path:
    """Write a float32 [-1, 1] mono array as 16-bit PCM WAV at 16 kHz."""
    out_file = Path(path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    mono = resample_to_16k_mono(audio, orig_sr=sr, target_sr=TARGET_SR)
    clipped = np.clip(mono, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    with wave.open(str(out_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm16.tobytes())
    return out_file


def load_wav_mono_16k(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file and return normalized float32 mono samples at 16 kHz."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes in {wav_path}")

    if channels > 1:
        data = data.reshape(-1, channels)
    return resample_to_16k_mono(data, orig_sr=orig_sr, target_sr=TARGET_SR), TARGET_SR


def select_audio_eval_samples(
    records: Sequence[SampleRecord],
    *,
    num_scam: int = 25,
    num_benign: int = 25,
    seed: int = 42,
) -> list[SampleRecord]:
    """Select balanced held-out scam & benign clips covering all 4 tactics."""
    rng = random.Random(seed)

    def _round_robin_pick(pool: Sequence[SampleRecord], count: int) -> list[SampleRecord]:
        by_family: dict[str, list[SampleRecord]] = defaultdict(list)
        for rec in pool:
            if rec.text_bn.strip():
                by_family[rec.family_id].append(rec)

        for fam_list in by_family.values():
            rng.shuffle(fam_list)

        family_keys = sorted(by_family.keys())
        picked: list[SampleRecord] = []
        cursor = 0
        while len(picked) < count and any(by_family[k] for k in family_keys):
            fam = family_keys[cursor % len(family_keys)]
            if by_family[fam]:
                picked.append(by_family[fam].pop())
            cursor += 1
        return picked

    scam_pool = [r for r in records if r.label == 1]
    benign_pool = [r for r in records if r.label == 0]
    scam_picked = _round_robin_pick(scam_pool, num_scam)
    benign_picked = _round_robin_pick(benign_pool, num_benign)

    if len(scam_picked) < num_scam or len(benign_picked) < num_benign:
        raise ValueError(
            f"Insufficient records with non-empty text_bn: got scam={len(scam_picked)}, benign={len(benign_picked)}."
        )

    covered_tactics = {t for rec in scam_picked for t in rec.tactics}
    if covered_tactics != set(ALLOWED_TACTICS):
        missing = sorted(set(ALLOWED_TACTICS) - covered_tactics)
        raise AssertionError(f"Selected scam clips missing tactics: {missing}")

    return [*scam_picked, *benign_picked]


def _ffmpeg_to_wav_16k(src_audio: Path, dst_wav: Path, *, low_bitrate_codec: bool = False) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` is required to convert synthesized audio to 16 kHz mono WAV.")
    if low_bitrate_codec:
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "codec.mp3"
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src_audio), "-ar", "8000", "-ac", "1", "-b:a", "12k", str(mp3_path)],
                check=True,
            )
            subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", str(TARGET_SR), "-ac", "1", "-sample_fmt", "s16", str(dst_wav)],
                check=True,
            )
    else:
        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src_audio), "-ar", str(TARGET_SR), "-ac", "1", "-sample_fmt", "s16", str(dst_wav)],
            check=True,
        )


def degrade_speakerphone_audio(
    clean_audio: np.ndarray,
    sr: int = TARGET_SR,
    *,
    seed: int = 42,
    snr_db: float = 18.0,
    use_ffmpeg_codec: bool = False,
) -> np.ndarray:
    """Simulate mobile speakerphone capture: 300-3400 Hz bandpass, room echo, noise, and mu-law/codec."""
    samples = np.asarray(clean_audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"Expected 1D mono audio array, got shape {samples.shape}.")
    if sr <= 6800:
        raise ValueError(f"Sample rate must exceed 6800 Hz for 300-3400 Hz bandpass, got {sr}.")
    if samples.size == 0:
        return samples.copy()

    # 1. Telephone speech bandpass (300 - 3400 Hz)
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=float(sr), output="sos")
    bandpassed = sosfilt(sos, samples).astype(np.float32)

    # 2. Subtle small-room speakerphone impulse response (0ms, 18ms, 37ms, 63ms)
    ir = np.zeros(int(0.070 * sr) + 1, dtype=np.float32)
    ir[0] = 1.0
    for delay_ms, gain in ((18.0, 0.24), (37.0, 0.12), (63.0, 0.05)):
        idx = int(round((delay_ms / 1000.0) * sr))
        if idx < ir.size:
            ir[idx] = gain
    reverbed = np.convolve(bandpassed, ir)[: samples.size].astype(np.float32)

    # 3. Deterministic speech-band ambient background noise at target SNR
    rng = np.random.default_rng(seed)
    white_noise = rng.normal(0.0, 1.0, size=samples.size).astype(np.float32)
    shaped_noise = sosfilt(sos, white_noise).astype(np.float32)

    active_mask = np.abs(reverbed) > (0.05 * float(np.max(np.abs(reverbed)) + 1e-8))
    sig_rms = float(np.sqrt(np.mean(np.square(reverbed[active_mask])))) if np.any(active_mask) else float(np.sqrt(np.mean(np.square(reverbed))))
    noise_rms = float(np.sqrt(np.mean(np.square(shaped_noise))) + 1e-8)
    desired_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noisy = reverbed + shaped_noise * np.float32(desired_noise_rms / noise_rms)

    # 4. Mild speakerphone saturation + 8-bit ITU-T G.711 mu-law companding simulation
    saturated = np.tanh(noisy * 1.15).astype(np.float32)
    mu = 255.0
    clipped = np.clip(saturated, -1.0, 1.0)
    mu_encoded = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / np.log1p(mu)
    mu_quantized = np.round(((mu_encoded + 1.0) * 0.5) * 255.0) / 255.0 * 2.0 - 1.0
    degraded = (np.sign(mu_quantized) * ((1.0 + mu) ** np.abs(mu_quantized) - 1.0) / mu).astype(np.float32)

    if use_ffmpeg_codec and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_wav = Path(tmpdir) / "pre_codec.wav"
            post_wav = Path(tmpdir) / "post_codec.wav"
            save_wav_mono_16k(raw_wav, degraded, sr=sr)
            _ffmpeg_to_wav_16k(raw_wav, post_wav, low_bitrate_codec=True)
            degraded, _ = load_wav_mono_16k(post_wav)
            if degraded.size > samples.size:
                degraded = degraded[: samples.size]
            elif degraded.size < samples.size:
                degraded = np.pad(degraded, (0, samples.size - degraded.size)).astype(np.float32)

    peak = float(np.max(np.abs(degraded)))
    if peak > 0.95:
        degraded = (degraded * (0.95 / peak)).astype(np.float32)
    return degraded


def _resolve_tts_backend(requested: TTSBackend) -> str:
    if requested != "auto":
        return requested
    try:
        import edge_tts  # noqa: F401
        return "edge-tts"
    except ImportError:
        pass
    try:
        import gtts  # noqa: F401
        return "gtts"
    except ImportError:
        pass
    if sys.platform == "darwin" and shutil.which("say"):
        return "macos-say"
    raise RuntimeError(
        "No Bangla TTS backend available. Install `edge-tts` or `gTTS` "
        "(pip install edge-tts gTTS), or run on macOS with `say` + `ffmpeg`."
    )


def synthesize_bangla_tts(
    text_bn: str,
    out_wav: str | Path,
    *,
    backend: TTSBackend = "auto",
    voice_index: int = 0,
) -> tuple[str, str]:
    """Synthesize Bangla text into a 16 kHz mono PCM WAV file and return (backend, voice)."""
    resolved = _resolve_tts_backend(backend)
    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if resolved == "edge-tts":
            import edge_tts

            voice = EDGE_TTS_VOICES[voice_index % len(EDGE_TTS_VOICES)]
            mp3_path = tmp / "tts.mp3"

            async def _run() -> None:
                comm = edge_tts.Communicate(text_bn, voice=voice)
                await comm.save(str(mp3_path))

            asyncio.run(_run())
            _ffmpeg_to_wav_16k(mp3_path, out_path)
            return "edge-tts", voice

        if resolved == "gtts":
            from gtts import gTTS

            mp3_path = tmp / "tts.mp3"
            gTTS(text=text_bn, lang="bn", tld="com.bd").save(str(mp3_path))
            _ffmpeg_to_wav_16k(mp3_path, out_path)
            return "gtts", "bn-com.bd"

        if resolved == "macos-say":
            aiff_path = tmp / "tts.aiff"
            say_bin = shutil.which("say") or "/usr/bin/say"
            subprocess.run([say_bin, "-v", "Piya", text_bn, "-o", str(aiff_path)], check=True)
            _ffmpeg_to_wav_16k(aiff_path, out_path)
            return "macos-say", "Piya (bn_IN)"

    raise ValueError(f"Unsupported TTS backend: {resolved!r}")


def _write_demo_clips(
    manifest_rows: Sequence[dict[str, object]],
    demo_dir: Path,
    *,
    max_demo_sec: float = 10.5,
) -> list[dict[str, object]]:
    """Select 4 shortest representative speakerphone-degraded clips without truncating speech."""
    demo_dir.mkdir(parents=True, exist_ok=True)

    def _pick_shortest(predicate: Any) -> dict[str, object]:
        matches = [row for row in manifest_rows if predicate(row)]
        if not matches:
            raise RuntimeError("Could not locate expected demo clip category in manifest.")
        return min(matches, key=lambda r: float(r["duration_sec"]))

    picks = [
        ("demo_01_scam_otp.wav", _pick_shortest(lambda r: r["label"] == 1 and "otp_pin_extraction" in r["tactics"] and "support_impersonation" in r["tactics"])),
        ("demo_02_scam_refund.wav", _pick_shortest(lambda r: r["label"] == 1 and "wrong_number_refund" in r["tactics"])),
        ("demo_03_benign_friends.wav", _pick_shortest(lambda r: r["label"] == 0 and "friends" in str(r["family_id"]))),
        ("demo_04_benign_merchant.wav", _pick_shortest(lambda r: r["label"] == 0 and "merchant" in str(r["family_id"]))),
    ]

    demo_entries: list[dict[str, object]] = []
    max_samples = int(max_demo_sec * TARGET_SR)
    for filename, row in picks:
        samples, sr = load_wav_mono_16k(str(row["degraded_path"]))
        if samples.size > max_samples:
            samples = samples[:max_samples]
        dest = demo_dir / filename
        save_wav_mono_16k(dest, samples, sr=sr)
        demo_entries.append(
            {
                "filename": filename,
                "path": str(dest),
                "source_id": row["id"],
                "family_id": row["family_id"],
                "label": row["label"],
                "tactics": row["tactics"],
                "text_bn": row["text_bn"],
                "text_banglish": row["text_banglish"],
                "duration_sec": round(float(samples.size / TARGET_SR), 3),
                "sample_rate": TARGET_SR,
            }
        )

    (demo_dir / "demo_manifest.json").write_text(
        json.dumps(demo_entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return demo_entries


def build_audio_eval_set(
    *,
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    output_dir: str | Path = "data/audio_eval",
    num_scam: int = 25,
    num_benign: int = 25,
    backend: TTSBackend = "auto",
    seed: int = 42,
    use_ffmpeg_codec: bool = True,
) -> dict[str, Any]:
    """Generate 50 clean + degraded Bangla speech clips, manifest.jsonl, and 4 demo WAVs."""
    records = load_and_validate_jsonl(test_path)
    selected = select_audio_eval_samples(
        records,
        num_scam=num_scam,
        num_benign=num_benign,
        seed=seed,
    )

    out_root = Path(output_dir)
    clean_dir = out_root / "clean"
    degraded_dir = out_root / "degraded"
    demo_dir = out_root / "demo"
    manifest_path = out_root / "manifest.jsonl"

    clean_dir.mkdir(parents=True, exist_ok=True)
    degraded_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, object]] = []
    for idx, rec in enumerate(selected):
        clean_path = clean_dir / f"{rec.id}.wav"
        degraded_path = degraded_dir / f"{rec.id}.wav"

        used_backend, used_voice = synthesize_bangla_tts(
            rec.text_bn,
            clean_path,
            backend=backend,
            voice_index=idx,
        )
        clean_samples, sr = load_wav_mono_16k(clean_path)
        degraded_samples = degrade_speakerphone_audio(
            clean_samples,
            sr=sr,
            seed=seed + idx,
            snr_db=18.0,
            use_ffmpeg_codec=use_ffmpeg_codec,
        )
        save_wav_mono_16k(degraded_path, degraded_samples, sr=sr)

        manifest_rows.append(
            {
                "id": rec.id,
                "family_id": rec.family_id,
                "ground_truth_text": rec.text_bn,
                "text_bn": rec.text_bn,
                "text_banglish": rec.text_banglish,
                "label": rec.label,
                "tactics": list(rec.tactics),
                "clean_path": str(clean_path),
                "degraded_path": str(degraded_path),
                "sample_rate": TARGET_SR,
                "duration_sec": round(float(clean_samples.size / TARGET_SR), 3),
                "tts_backend": used_backend,
                "voice": used_voice,
            }
        )

    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    demo_entries = _write_demo_clips(manifest_rows, demo_dir)
    return {
        "manifest_path": str(manifest_path),
        "total_clips": len(manifest_rows),
        "scam_clips": sum(1 for r in manifest_rows if r["label"] == 1),
        "benign_clips": sum(1 for r in manifest_rows if r["label"] == 0),
        "demo_clips": len(demo_entries),
        "tts_backend": manifest_rows[0]["tts_backend"] if manifest_rows else None,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 50 clean + speakerphone-degraded Bangla audio clips for ShieldCall BD."
    )
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    parser.add_argument("--output-dir", default="data/audio_eval")
    parser.add_argument("--num-scam", type=int, default=25)
    parser.add_argument("--num-benign", type=int, default=25)
    parser.add_argument("--backend", choices=("auto", "edge-tts", "gtts", "macos-say"), default="auto")
    parser.add_argument("--no-ffmpeg-codec", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = build_audio_eval_set(
        test_path=args.test_path,
        output_dir=args.output_dir,
        num_scam=args.num_scam,
        num_benign=args.num_benign,
        backend=args.backend,
        seed=args.seed,
        use_ffmpeg_codec=not args.no_ffmpeg_codec,
    )
    print(
        f"GENERATED {summary['total_clips']} audio pairs "
        f"(scam={summary['scam_clips']}, benign={summary['benign_clips']}, "
        f"backend={summary['tts_backend']}) -> {summary['manifest_path']} "
        f"+ {summary['demo_clips']} demo clips in data/audio_eval/demo/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
