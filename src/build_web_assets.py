"""Build static web assets for ShieldCall BD's zero-backend GitHub Pages / HF Spaces demo.

Copies real evaluation JSONs from ``results/`` into ``web/results/``, enriches the
committed demo WAV clips in ``data/audio_eval/demo/`` with real VAD speech chunk
timings into ``web/assets/demo/``, and exports a compact, leak-free ``char_wb`` (3-5)
TF-IDF + LogisticRegression classifier trained strictly on ``data/processed/train.jsonl``
to ``web/assets/char_wb_logreg.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.eval_asr_pipeline import slice_audio_with_vad
from src.generate_audio_eval import load_wav_mono_16k
from src.metrics import encode_multilabel_tactics
from src.schema import ALLOWED_TACTICS, load_and_validate_jsonl
from src.split_data import assert_zero_family_leakage
from src.text_utils import extract_record_text

_CLAUSE_BOUNDARY_RE = re.compile(r"(?<=[।!?;,—–])\s+")


def _split_text_for_chunks(text: str, num_chunks: int) -> list[str]:
    """Split text cleanly across ``num_chunks`` VAD windows preferring clause boundaries."""
    cleaned = text.strip()
    if num_chunks <= 1 or not cleaned:
        return [cleaned] if cleaned else [""] * max(1, num_chunks)

    clauses = [c.strip() for c in _CLAUSE_BOUNDARY_RE.split(cleaned) if c.strip()]
    if len(clauses) >= num_chunks:
        groups: list[list[str]] = [[] for _ in range(num_chunks)]
        total_chars = sum(len(c) for c in clauses)
        target_per_chunk = total_chars / num_chunks
        cur_idx = 0
        cur_chars = 0
        for idx, clause in enumerate(clauses):
            remaining_clauses = len(clauses) - idx
            remaining_slots = num_chunks - cur_idx
            groups[cur_idx].append(clause)
            cur_chars += len(clause)
            if (
                cur_idx < num_chunks - 1
                and remaining_clauses > remaining_slots
                and cur_chars >= target_per_chunk * 0.85
            ):
                cur_idx += 1
                cur_chars = 0
            elif remaining_clauses - 1 == remaining_slots - 1 and cur_idx < num_chunks - 1:
                cur_idx += 1
                cur_chars = 0
        return [" ".join(group).strip() for group in groups]

    # Fallback: proportional word split when a sentence has fewer clauses than VAD chunks.
    words = cleaned.split()
    if len(words) <= num_chunks:
        padded = list(words) + [""] * (num_chunks - len(words))
        return padded[:num_chunks]

    chunk_texts: list[str] = []
    start = 0
    for idx in range(num_chunks):
        end = round((idx + 1) * len(words) / num_chunks)
        chunk_texts.append(" ".join(words[start:end]).strip())
        start = end
    return chunk_texts


def sync_results_to_web(
    results_dir: str | Path = "results",
    web_results_dir: str | Path = "web/results",
) -> list[str]:
    """Copy real JSON outputs from ``results/`` into ``web/results/`` and write a manifest."""
    src_dir = Path(results_dir)
    dst_dir = Path(web_results_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    for json_file in sorted(src_dir.glob("*.json")):
        shutil.copy2(json_file, dst_dir / json_file.name)
        copied_files.append(json_file.name)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": copied_files,
    }
    (dst_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return copied_files


def sync_demo_audio_to_web(
    demo_dir: str | Path = "data/audio_eval/demo",
    web_demo_dir: str | Path = "web/assets/demo",
) -> list[dict[str, Any]]:
    """Copy committed demo WAVs into ``web/assets/demo/`` and annotate VAD speech chunks."""
    src_dir = Path(demo_dir)
    dst_dir = Path(web_demo_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = src_dir / "demo_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Demo manifest not found at {manifest_path}.")

    demo_entries: list[dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    enriched: list[dict[str, Any]] = []

    for entry in demo_entries:
        filename = entry["filename"]
        wav_src = src_dir / filename
        if not wav_src.exists():
            raise FileNotFoundError(f"Demo WAV clip missing: {wav_src}")
        shutil.copy2(wav_src, dst_dir / filename)

        samples, sr = load_wav_mono_16k(wav_src)
        vad_chunks = slice_audio_with_vad(samples, sr)
        n_chunks = max(1, len(vad_chunks))
        bn_parts = _split_text_for_chunks(entry.get("text_bn", ""), n_chunks)
        bl_parts = _split_text_for_chunks(entry.get("text_banglish", ""), n_chunks)

        chunk_records: list[dict[str, Any]] = []
        if vad_chunks:
            for idx, chunk in enumerate(vad_chunks):
                chunk_records.append(
                    {
                        "chunk_index": chunk.chunk_index,
                        "start_sec": chunk.start_sec,
                        "end_sec": chunk.end_sec,
                        "text_bn": bn_parts[idx] if idx < len(bn_parts) else "",
                        "text_banglish": bl_parts[idx] if idx < len(bl_parts) else "",
                    }
                )
        else:
            chunk_records.append(
                {
                    "chunk_index": 0,
                    "start_sec": 0.0,
                    "end_sec": float(entry.get("duration_sec", round(len(samples) / max(1, sr), 3))),
                    "text_bn": entry.get("text_bn", ""),
                    "text_banglish": entry.get("text_banglish", ""),
                }
            )

        updated = dict(entry)
        updated["web_path"] = f"./assets/demo/{filename}"
        updated["chunks"] = chunk_records
        enriched.append(updated)

    (dst_dir / "demo_manifest.json").write_text(
        json.dumps(enriched, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return enriched


def export_char_wb_logreg_json(
    *,
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    output_path: str | Path = "web/assets/char_wb_logreg.json",
    min_df: int = 3,
    max_features: int = 10000,
    c_value: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train leak-free char_wb (3-5) TF-IDF + LogisticRegression and export for browser scoring."""
    train_records = load_and_validate_jsonl(train_path)
    val_records = load_and_validate_jsonl(val_path)
    test_records = load_and_validate_jsonl(test_path)
    assert_zero_family_leakage(train_records, val_records, test_records)

    base_tactics = encode_multilabel_tactics(train_records)
    texts: list[str] = []
    bin_labels: list[int] = []
    tactic_rows: list[np.ndarray] = []
    for idx, rec in enumerate(train_records):
        for view_name in ("bangla_only", "banglish_only"):
            text_val = extract_record_text(rec, view=view_name, banglish_norm="raw")
            if text_val.strip():
                texts.append(text_val)
                bin_labels.append(rec.label)
                tactic_rows.append(base_tactics[idx])

    y_bin = np.asarray(bin_labels, dtype=np.int64)
    y_tactics = np.vstack(tactic_rows)

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        sublinear_tf=True,
        min_df=min_df,
        max_features=max_features,
    )
    x_train = vectorizer.fit_transform(texts)

    binary_clf = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    binary_clf.fit(x_train, y_bin)

    tactic_clf = OneVsRestClassifier(
        LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    )
    tactic_clf.fit(x_train, y_tactics)

    ordered_vocab = [
        gram for gram, _idx in sorted(vectorizer.vocabulary_.items(), key=lambda kv: kv[1])
    ]
    idf_values = [round(float(val), 7) for val in vectorizer.idf_.tolist()]

    tactic_heads: dict[str, dict[str, Any]] = {}
    for idx, tactic in enumerate(ALLOWED_TACTICS):
        est = tactic_clf.estimators_[idx]
        tactic_heads[tactic] = {
            "coef": [round(float(w), 7) for w in est.coef_[0].tolist()],
            "intercept": round(float(est.intercept_[0]), 7),
        }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "tfidf_char_wb_logreg",
        "view": "bangla_and_banglish_single_script",
        "banglish_norm": "raw",
        "analyzer": "char_wb",
        "ngram_range": [3, 5],
        "lowercase": True,
        "sublinear_tf": True,
        "norm": "l2",
        "train_rows": len(train_records),
        "zero_family_leakage_verified": True,
        "vocab_size": len(ordered_vocab),
        "tactics": list(ALLOWED_TACTICS),
        "vocab": ordered_vocab,
        "idf": idf_values,
        "binary": {
            "coef": [round(float(w), 7) for w in binary_clf.coef_[0].tolist()],
            "intercept": round(float(binary_clf.intercept_[0]), 7),
        },
        "tactic_heads": tactic_heads,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def sync_live_site(
    web_dir: str | Path = "web",
    live_dir: str | Path | None = None,
    js_source_dir: str | Path = "web",
) -> list[str]:
    """Copy shared rules/fusion JS (hand-written, from `js_source_dir`) and the freshly built
    scorer (from `web_dir`) into the standalone `live/` site so both sites never drift."""
    web_root = Path(web_dir)
    js_root = Path(js_source_dir)
    live_root = Path(live_dir) if live_dir is not None else web_root.parent / "live"
    (live_root / "assets").mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for rel, src_root in (
        ("rules.js", js_root),
        ("fusion.js", js_root),
        ("assets/char_wb_logreg.json", web_root),
    ):
        shutil.copy2(src_root / rel, live_root / rel)
        copied.append(rel)
    return copied


def build_web_assets(
    *,
    results_dir: str | Path = "results",
    demo_dir: str | Path = "data/audio_eval/demo",
    web_dir: str | Path = "web",
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
) -> dict[str, Any]:
    """Build all static web assets into ``web/`` cleanly and idempotently."""
    web_root = Path(web_dir)
    copied_results = sync_results_to_web(
        results_dir=results_dir,
        web_results_dir=web_root / "results",
    )
    demo_clips = sync_demo_audio_to_web(
        demo_dir=demo_dir,
        web_demo_dir=web_root / "assets" / "demo",
    )
    model_payload = export_char_wb_logreg_json(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        output_path=web_root / "assets" / "char_wb_logreg.json",
    )
    return {
        "copied_results": copied_results,
        "demo_clips": len(demo_clips),
        "vocab_size": model_payload["vocab_size"],
        "train_rows": model_payload["train_rows"],
        "live_files": sync_live_site(web_root),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare static web assets for ShieldCall BD.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--demo-dir", default="data/audio_eval/demo")
    parser.add_argument("--web-dir", default="web")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    args = parser.parse_args(argv)

    summary = build_web_assets(
        results_dir=args.results_dir,
        demo_dir=args.demo_dir,
        web_dir=args.web_dir,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
    )
    print(
        f"Built web assets in {args.web_dir}: "
        f"{len(summary['copied_results'])} result JSONs ({summary['copied_results']}), "
        f"{summary['demo_clips']} demo clips, "
        f"char_wb vocab={summary['vocab_size']} (train_rows={summary['train_rows']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
