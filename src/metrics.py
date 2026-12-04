"""Shared evaluation metrics and latency calculations for ShieldCall BD."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_score

from src.schema import ALLOWED_TACTICS, SampleRecord


def encode_multilabel_tactics(records: Sequence[SampleRecord]) -> np.ndarray:
    """Encode SampleRecord.tactics as a binary (N, 4) matrix aligned to ALLOWED_TACTICS."""
    matrix = np.zeros((len(records), len(ALLOWED_TACTICS)), dtype=np.int64)
    tactic_to_idx = {tactic: idx for idx, tactic in enumerate(ALLOWED_TACTICS)}
    for row_idx, rec in enumerate(records):
        for tactic in rec.tactics:
            matrix[row_idx, tactic_to_idx[tactic]] = 1
    return matrix


def compute_classification_metrics(
    y_true_bin: Sequence[int],
    y_pred_bin: Sequence[int],
    *,
    y_true_tactics: np.ndarray | None = None,
    y_pred_tactics: np.ndarray | None = None,
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute binary scam recall, benign FPR, macro-F1, tactic macro-F1, and p95 latency."""
    y_true = np.asarray(y_true_bin, dtype=np.int64)
    y_pred = np.asarray(y_pred_bin, dtype=np.int64)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch between y_true {y_true.shape} and y_pred {y_pred.shape}.")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty evaluation set.")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    scam_support = tp + fn
    benign_support = fp + tn

    scam_recall = float(tp / scam_support) if scam_support > 0 else 0.0
    benign_fpr = float(fp / benign_support) if benign_support > 0 else 0.0
    binary_precision = float(precision_score(y_true, y_pred, zero_division=0.0))
    binary_f1 = float(f1_score(y_true, y_pred, zero_division=0.0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0.0))

    metrics: dict[str, Any] = {
        "evaluated_samples": int(y_true.size),
        "scam_support": scam_support,
        "benign_support": benign_support,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "scam_recall": round(scam_recall, 6),
        "benign_fpr": round(benign_fpr, 6),
        "binary_precision": round(binary_precision, 6),
        "binary_f1": round(binary_f1, 6),
        "macro_f1": round(macro_f1, 6),
    }

    if y_true_tactics is not None and y_pred_tactics is not None:
        true_t = np.asarray(y_true_tactics, dtype=np.int64)
        pred_t = np.asarray(y_pred_tactics, dtype=np.int64)
        if true_t.shape != pred_t.shape or true_t.shape[1] != len(ALLOWED_TACTICS):
            raise ValueError(
                f"Expected tactic arrays of shape ({y_true.size}, {len(ALLOWED_TACTICS)}), "
                f"got {true_t.shape} and {pred_t.shape}."
            )

        per_tactic_f1: dict[str, float] = {}
        per_tactic_support: dict[str, int] = {}
        present_f1s: list[float] = []

        for idx, tactic in enumerate(ALLOWED_TACTICS):
            t_support = int(np.sum(true_t[:, idx] == 1))
            t_f1 = float(f1_score(true_t[:, idx], pred_t[:, idx], zero_division=0.0))
            per_tactic_f1[tactic] = round(t_f1, 6)
            per_tactic_support[tactic] = t_support
            if t_support > 0:
                present_f1s.append(t_f1)

        tactic_macro_f1 = float(np.mean(list(per_tactic_f1.values())))
        tactic_macro_f1_present = float(np.mean(present_f1s)) if present_f1s else 0.0

        metrics["per_tactic_f1"] = per_tactic_f1
        metrics["per_tactic_support"] = per_tactic_support
        metrics["tactic_macro_f1"] = round(tactic_macro_f1, 6)
        metrics["tactic_macro_f1_present_only"] = round(tactic_macro_f1_present, 6)

    if latencies_ms is not None and len(latencies_ms) > 0:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        metrics["p50_latency_ms"] = round(float(np.percentile(lat_arr, 50)), 4)
        metrics["p95_latency_ms"] = round(float(np.percentile(lat_arr, 95)), 4)
        metrics["mean_latency_ms"] = round(float(np.mean(lat_arr)), 4)

    return metrics
