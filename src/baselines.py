"""Classical $0 baselines for ShieldCall BD (naive keywords & char_wb TF-IDF + LogReg)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.fusion import fuse_decision
from src.metrics import compute_classification_metrics, encode_multilabel_tactics
from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl
from src.split_data import assert_zero_family_leakage
from src.text_utils import (
    TEXT_VIEWS,
    BanglishNormMode,
    TextView,
    extract_record_text,
    filter_records_for_view,
)

# Deliberately naive substring lists (no negation guards or contextual conjunctions)
# so baseline comparison demonstrates why naive keyword matching suffers false positives.
NAIVE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "support_impersonation": (
        "কাস্টমার কেয়ার",
        "কাস্টমার কেয়ার",
        "হেল্পলাইন",
        "হটলাইন",
        "হেড অফিস",
        "অফিসিয়াল",
        "অফিসিয়াল",
        "ভেরিফিকেশন",
        "প্রতিনিধি",
        "সাপোর্ট",
        "customer care",
        "helpline",
        "hotline",
        "head office",
        "official",
        "verification",
        "officer",
        "support",
    ),
    "otp_pin_extraction": (
        "ওটিপি",
        "পিন",
        "কোড",
        "গোপন",
        "otp",
        "pin",
        "code",
        "verification code",
        "security code",
    ),
    "fake_urgency": (
        "এখনই",
        "এক্ষুনি",
        "জরুরি",
        "তাড়াতাড়ি",
        "তাড়াতাড়ি",
        "ব্লক",
        "সাসপেন্ড",
        "বন্ধ",
        "লক",
        "মামলা",
        "হ্যাক",
        "ekhoni",
        "ekshuni",
        "joruri",
        "taratari",
        "block",
        "suspend",
        "bondho",
        "lock",
        "hack",
        "minute",
    ),
    "wrong_number_refund": (
        "ভুল করে",
        "ভুল নাম্বারে",
        "ফেরত",
        "রিফান্ড",
        "bhul kore",
        "bhul number",
        "ferot",
        "refund",
    ),
}


class NaiveKeywordBaseline:
    """Naive substring-matching baseline across the four ShieldCall BD scam tactics."""

    def __init__(self, keywords: dict[str, tuple[str, ...]] | None = None) -> None:
        self.keywords = keywords or NAIVE_KEYWORDS

    def predict_single(self, text: str) -> tuple[int, float, np.ndarray, dict[str, float]]:
        normalized = unicodedata.normalize("NFC", text).lower()
        tactic_vec = np.zeros(len(ALLOWED_TACTICS), dtype=np.int64)
        tactic_probs: dict[str, float] = {}

        for idx, tactic in enumerate(ALLOWED_TACTICS):
            hits = sum(1 for kw in self.keywords[tactic] if kw in normalized)
            if hits > 0:
                tactic_vec[idx] = 1
                tactic_probs[tactic] = 1.0
            else:
                tactic_probs[tactic] = 0.0

        pred_label = int(np.any(tactic_vec == 1))
        scam_score = 1.0 if pred_label == 1 else 0.0
        return pred_label, scam_score, tactic_vec, tactic_probs


class TfidfLogRegBaseline:
    """Character n-gram TF-IDF (char_wb, 3-5) + LogisticRegression binary & OneVsRest heads."""

    def __init__(self, seed: int = 42, c_value: float = 2.0) -> None:
        self.seed = seed
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
        )
        self.binary_clf = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        self.tactic_clf = OneVsRestClassifier(
            LogisticRegression(
                C=c_value,
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            )
        )
        self._is_fitted = False

    def fit(
        self,
        records: Sequence[SampleRecord],
        view: TextView,
        banglish_norm: BanglishNormMode = "raw",
    ) -> TfidfLogRegBaseline:
        texts = [extract_record_text(rec, view=view, banglish_norm=banglish_norm) for rec in records]
        y_bin = np.asarray([rec.label for rec in records], dtype=np.int64)
        y_tactics = encode_multilabel_tactics(records)

        if len(set(y_bin.tolist())) < 2:
            raise ValueError(f"Training split for view '{view}' must contain both scam and benign classes.")

        x_train = self.vectorizer.fit_transform(texts)
        self.binary_clf.fit(x_train, y_bin)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            self.tactic_clf.fit(x_train, y_tactics)

        self._is_fitted = True
        return self

    def predict_single(self, text: str) -> tuple[int, float, np.ndarray, dict[str, float]]:
        if not self._is_fitted:
            raise RuntimeError("TfidfLogRegBaseline must be fitted before calling predict_single().")

        x_vec = self.vectorizer.transform([text])
        bin_prob = float(self.binary_clf.predict_proba(x_vec)[0, 1])
        tactic_prob_arr = np.asarray(self.tactic_clf.predict_proba(x_vec)[0], dtype=np.float64)

        tactic_vec = (tactic_prob_arr >= 0.50).astype(np.int64)
        tactic_probs = {
            tactic: float(np.clip(tactic_prob_arr[idx], 0.0, 1.0))
            for idx, tactic in enumerate(ALLOWED_TACTICS)
        }
        scam_score = float(np.clip(max(bin_prob, float(np.max(tactic_prob_arr))), 0.0, 1.0))
        pred_label = int(scam_score >= 0.50)
        return pred_label, scam_score, tactic_vec, tactic_probs


def _measure_single_sample_latencies(
    predict_fn: Any,
    texts: Sequence[str],
    *,
    min_timed_calls: int = 40,
) -> tuple[list[tuple[int, float, np.ndarray, dict[str, float]]], list[float]]:
    """Run single-sample predictions with warmup and return predictions + per-sample latencies (ms)."""
    if not texts:
        return [], []

    # Warmup pass so vectorizer/classifier code paths are warm before timing.
    _ = predict_fn(texts[0])

    first_pass_preds: list[tuple[int, float, np.ndarray, dict[str, float]]] = []
    latencies_ms: list[float] = []

    repeats = max(1, (min_timed_calls + len(texts) - 1) // len(texts))
    for rep in range(repeats):
        for text in texts:
            t0 = time.perf_counter()
            pred = predict_fn(text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            if rep == 0:
                first_pass_preds.append(pred)

    return first_pass_preds, latencies_ms


def _evaluate_predictor_on_view(
    predictor: NaiveKeywordBaseline | TfidfLogRegBaseline,
    test_records: Sequence[SampleRecord],
    view: TextView,
    banglish_norm: BanglishNormMode = "raw",
    *,
    apply_rule_fusion: bool = False,
) -> dict[str, Any]:
    """Evaluate a baseline predictor on one text view, returning metrics and skipped row count."""
    filtered_records, skipped_count = filter_records_for_view(test_records, view)
    texts = [
        extract_record_text(rec, view=view, banglish_norm=banglish_norm) for rec in filtered_records
    ]

    if apply_rule_fusion:

        def _predict_with_fusion(idx_and_text: tuple[int, str]) -> tuple[int, float, np.ndarray, dict[str, float]]:
            rec_idx, sample_text = idx_and_text
            rec = filtered_records[rec_idx]
            _, scam_score, tactic_vec, tactic_probs = predictor.predict_single(sample_text)
            decision = fuse_decision(
                tactic_probs,
                text_bn=rec.text_bn,
                text_banglish=rec.text_banglish,
                binary_scam_prob=scam_score,
            )
            fused_label = int(decision.is_scam_alert)
            fused_tactics = np.asarray(
                [1 if t in decision.active_tactics else 0 for t in ALLOWED_TACTICS],
                dtype=np.int64,
            )
            return fused_label, decision.neural_score, np.maximum(tactic_vec, fused_tactics), tactic_probs

        indexed_texts = list(enumerate(texts))
        # Warmup and timed passes for fusion evaluation
        _ = _predict_with_fusion(indexed_texts[0])
        preds: list[tuple[int, float, np.ndarray, dict[str, float]]] = []
        latencies_ms: list[float] = []
        repeats = max(1, (40 + len(indexed_texts) - 1) // len(indexed_texts))
        for rep in range(repeats):
            for item in indexed_texts:
                t0 = time.perf_counter()
                pred = _predict_with_fusion(item)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if rep == 0:
                    preds.append(pred)
    else:
        preds, latencies_ms = _measure_single_sample_latencies(predictor.predict_single, texts)

    y_true_bin = [rec.label for rec in filtered_records]
    y_pred_bin = [p[0] for p in preds]
    y_true_tactics = encode_multilabel_tactics(filtered_records)
    y_pred_tactics = np.vstack([p[2] for p in preds])

    metrics = compute_classification_metrics(
        y_true_bin,
        y_pred_bin,
        y_true_tactics=y_true_tactics,
        y_pred_tactics=y_pred_tactics,
        latencies_ms=latencies_ms,
    )
    metrics["view"] = view
    metrics["skipped_empty_bn_rows"] = skipped_count
    metrics["rule_fusion_applied"] = apply_rule_fusion
    return metrics


def run_baselines(
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    output_path: str | Path = "results/baselines.json",
    *,
    seed: int = 42,
    banglish_norm: BanglishNormMode = "raw",
) -> dict[str, Any]:
    """Run naive keyword and char_wb TF-IDF + LogReg baselines on held-out family splits."""
    train_records = load_and_validate_jsonl(train_path)
    val_records = load_and_validate_jsonl(val_path)
    test_records = load_and_validate_jsonl(test_path)
    assert_zero_family_leakage(train_records, val_records, test_records)

    naive_model = NaiveKeywordBaseline()
    naive_results: dict[str, Any] = {}
    tfidf_results: dict[str, Any] = {}

    for view in TEXT_VIEWS:
        naive_results[view] = _evaluate_predictor_on_view(
            naive_model,
            test_records,
            view=view,
            banglish_norm=banglish_norm,
        )

        train_view_records, _ = filter_records_for_view(train_records, view)
        tfidf_model = TfidfLogRegBaseline(seed=seed).fit(
            train_view_records,
            view=view,
            banglish_norm=banglish_norm,
        )
        tfidf_results[view] = _evaluate_predictor_on_view(
            tfidf_model,
            test_records,
            view=view,
            banglish_norm=banglish_norm,
        )

        if view == "combined":
            tfidf_results["combined_with_rule_fusion"] = _evaluate_predictor_on_view(
                tfidf_model,
                test_records,
                view="combined",
                banglish_norm=banglish_norm,
                apply_rule_fusion=True,
            )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "banglish_norm": banglish_norm,
        "dataset": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
            "train_rows": len(train_records),
            "val_rows": len(val_records),
            "test_rows": len(test_records),
            "test_families": sorted({r.family_id for r in test_records}),
            "zero_family_leakage_verified": True,
        },
        "models": {
            "naive_keyword": naive_results,
            "tfidf_char_wb_logreg": tfidf_results,
        },
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _print_summary_table(payload: dict[str, Any]) -> None:
    print(f"Evaluated held-out test split: {payload['dataset']['test_path']} (rows={payload['dataset']['test_rows']})")
    header = (
        f"{'Model':<24} | {'View':<26} | {'Recall':>6} | {'FPR':>6} | "
        f"{'MacroF1':>7} | {'TacF1':>6} | {'p95(ms)':>7}"
    )
    print(header)
    print("-" * len(header))
    for model_name, views_dict in payload["models"].items():
        for view_name, metrics in views_dict.items():
            print(
                f"{model_name:<24} | {view_name:<26} | "
                f"{metrics['scam_recall']:>6.3f} | {metrics['benign_fpr']:>6.3f} | "
                f"{metrics['macro_f1']:>7.3f} | {metrics.get('tactic_macro_f1', 0.0):>6.3f} | "
                f"{metrics.get('p95_latency_ms', 0.0):>7.3f}"
            )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate $0 classical baselines on ShieldCall BD held-out family split."
    )
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    parser.add_argument("--output", default="results/baselines.json")
    parser.add_argument("--banglish-norm", choices=("raw", "canonical"), default="raw")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    payload = run_baselines(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        output_path=args.output,
        seed=args.seed,
        banglish_norm=args.banglish_norm,
    )
    _print_summary_table(payload)
    print(f"Saved real baseline metrics to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
