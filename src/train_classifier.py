"""Multi-label BanglaBERT & BanglishBERT fine-tuning and OOD evaluator for ShieldCall BD.

Designed to run with zero paid APIs on free Kaggle/Colab GPUs (>= 4 GB VRAM) using FP16 AMP,
gradient accumulation, strict family_id split verification, and BCEWithLogitsLoss.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.fusion import fuse_decision
from src.metrics import compute_classification_metrics, encode_multilabel_tactics
from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl
from src.split_data import assert_zero_family_leakage
from src.text_utils import (
    BANGLISH_NORM_MODES,
    TEXT_VIEWS,
    BanglishNormMode,
    TextView,
    extract_record_text,
    filter_records_for_view,
)

MODEL_ALIASES: dict[str, str] = {
    "banglabert": "csebuetnlp/banglabert",
    "banglabert-small": "csebuetnlp/banglabert_small",
    "banglishbert": "csebuetnlp/banglishbert",
}

DEFAULT_MODELS: tuple[str, ...] = (
    "csebuetnlp/banglabert",
    "csebuetnlp/banglishbert",
)


@dataclass(frozen=True)
class OODSample:
    """Normalized out-of-distribution sample (e.g., Xrenes/BanglaPhish-2026)."""

    id: str
    text: str
    label: int


def resolve_model_name(name_or_alias: str) -> str:
    """Resolve convenient short aliases to Hugging Face model identifiers."""
    key = name_or_alias.strip().lower()
    return MODEL_ALIASES.get(key, name_or_alias.strip())


def compute_pos_weights(y_tactics: np.ndarray, *, max_weight: float = 10.0) -> np.ndarray:
    """Compute per-tactic positive weights for BCEWithLogitsLoss from training label counts."""
    if y_tactics.ndim != 2 or y_tactics.shape[1] != len(ALLOWED_TACTICS):
        raise ValueError(f"Expected shape (N, {len(ALLOWED_TACTICS)}), got {y_tactics.shape}.")
    num_rows = float(y_tactics.shape[0])
    pos_counts = np.sum(y_tactics, axis=0).astype(np.float64)
    neg_counts = num_rows - pos_counts
    weights = np.where(pos_counts > 0, neg_counts / np.maximum(pos_counts, 1.0), 1.0)
    return np.clip(weights, 1.0, max_weight).astype(np.float32)


def _coerce_binary_label(raw_label: Any) -> int:
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, int) and raw_label in (0, 1):
        return raw_label
    text = str(raw_label).strip().lower()
    if text in {"1", "true", "scam", "phishing", "spam", "fraud"}:
        return 1
    if text in {"0", "false", "benign", "ham", "legitimate", "normal"}:
        return 0
    raise ValueError(f"Cannot coerce OOD label {raw_label!r} into 0 or 1.")


def _extract_ood_text_and_label(row: dict[str, Any], idx: int) -> OODSample:
    text = ""
    for col in ("text", "text_bn", "message", "sms", "content", "sentence"):
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            text = val.strip()
            break
    if not text:
        bn = str(row.get("text_bn", "") or "").strip()
        bg = str(row.get("text_banglish", "") or "").strip()
        text = f"{bn} | {bg}".strip(" |")
    if not text:
        raise ValueError(f"OOD row {idx} has no non-empty text field.")

    raw_label = None
    for col in ("label", "is_scam", "is_phishing", "target", "class"):
        if col in row and row[col] is not None and str(row[col]).strip() != "":
            raw_label = row[col]
            break
    if raw_label is None:
        raise ValueError(f"OOD row {idx} has no recognizable label field.")

    sample_id = str(row.get("id") or f"ood_{idx:05d}")
    return OODSample(id=sample_id, text=text, label=_coerce_binary_label(raw_label))


def load_ood_records(ood_path: str, *, max_samples: int | None = None) -> list[OODSample]:
    """Load an OOD evaluation set from local JSONL/CSV or 'hf://Xrenes/BanglaPhish-2026'."""
    if ood_path.startswith("hf://"):
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Loading hf:// datasets requires `datasets`. Install with: pip install datasets"
            ) from exc

        dataset_id = ood_path[len("hf://") :]
        ds_dict = load_dataset(dataset_id)
        split_name = "test" if "test" in ds_dict else next(iter(ds_dict.keys()))
        rows = list(ds_dict[split_name])
        if max_samples is not None:
            rows = rows[:max_samples]
        return [_extract_ood_text_and_label(dict(row), idx) for idx, row in enumerate(rows)]

    path = Path(ood_path)
    if not path.exists():
        raise FileNotFoundError(f"OOD dataset path not found: {path}")

    samples: list[OODSample] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                samples.append(_extract_ood_text_and_label(json.loads(line), idx))
                if max_samples is not None and len(samples) >= max_samples:
                    break
        return samples

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                samples.append(_extract_ood_text_and_label(dict(row), idx))
                if max_samples is not None and len(samples) >= max_samples:
                    break
        return samples

    raise ValueError(f"Unsupported OOD file extension '{path.suffix}'. Use .jsonl, .csv, or hf://...")


def _require_training_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Import torch and transformers lazily with an actionable error if missing."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Hugging Face Transformers are required for neural fine-tuning. "
            "Run on Kaggle/Colab GPU or install locally with: "
            "pip install torch transformers accelerate"
        ) from exc
    return (
        torch,
        nn,
        DataLoader,
        Dataset,
        (AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup),
        torch.cuda.is_available(),
    )


def _set_seed(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def _train_and_eval_single_run(
    *,
    model_name: str,
    view: TextView,
    banglish_norm: BanglishNormMode,
    train_records: Sequence[SampleRecord],
    val_records: Sequence[SampleRecord],
    test_records: Sequence[SampleRecord],
    ood_samples: Sequence[OODSample] | None,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    max_length: int,
    lr: float,
    weight_decay: float,
    seed: int,
    save_dir: Path | None,
) -> dict[str, Any]:
    """Fine-tune one backbone on one view/normalization config and evaluate on held-out families."""
    torch, nn, DataLoader, Dataset, hf_objs, cuda_available = _require_training_dependencies()
    AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup = hf_objs

    _set_seed(seed, torch)
    device = torch.device("cuda" if cuda_available else "cpu")

    train_view, train_skipped = filter_records_for_view(train_records, view)
    val_view, val_skipped = filter_records_for_view(val_records, view)
    test_view, test_skipped = filter_records_for_view(test_records, view)

    train_texts = [extract_record_text(r, view=view, banglish_norm=banglish_norm) for r in train_view]
    val_texts = [extract_record_text(r, view=view, banglish_norm=banglish_norm) for r in val_view]
    test_texts = [extract_record_text(r, view=view, banglish_norm=banglish_norm) for r in test_view]

    y_train_tactics = encode_multilabel_tactics(train_view)
    y_val_tactics = encode_multilabel_tactics(val_view)
    y_test_tactics = encode_multilabel_tactics(test_view)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class _EncodedDataset(Dataset):
        def __init__(self, texts: Sequence[str], targets: np.ndarray) -> None:
            self.encodings = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            self.targets = torch.tensor(targets, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.targets.shape[0])

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = self.targets[idx]
            return item

    train_loader = DataLoader(_EncodedDataset(train_texts, y_train_tactics), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_EncodedDataset(val_texts, y_val_tactics), batch_size=batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(ALLOWED_TACTICS),
        problem_type="multi_label_classification",
    )
    model.to(device)

    pos_weights = torch.tensor(compute_pos_weights(y_train_tactics), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = max(1, (len(train_loader) * epochs) // max(1, grad_accum_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cuda_available)

    best_val_macro_f1 = -1.0
    best_state_dict: dict[str, Any] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda_available):
                logits = model(**inputs).logits
                loss = criterion(logits, labels) / max(1, grad_accum_steps)

            scaler.scale(loss).backward()
            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # Validation pass
        model.eval()
        val_probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                batch.pop("labels")
                inputs = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda_available):
                    logits = model(**inputs).logits
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                val_probs_list.append(probs)

        val_probs = np.vstack(val_probs_list)
        val_pred_tactics = (val_probs >= 0.50).astype(np.int64)
        val_pred_bin = (np.max(val_probs, axis=1) >= 0.50).astype(np.int64)
        val_metrics = compute_classification_metrics(
            [r.label for r in val_view],
            val_pred_bin,
            y_true_tactics=y_val_tactics,
            y_pred_tactics=val_pred_tactics,
        )

        if val_metrics["macro_f1"] >= best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    model.eval()

    if save_dir is not None:
        slug = f"{model_name.replace('/', '_')}__{view}__{banglish_norm}"
        ckpt_dir = save_dir / slug
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)

    # Single-sample inference timing on held-out family test split
    def _predict_probs(text: str) -> np.ndarray:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda_available):
                logits = model(**encoded).logits
        return torch.sigmoid(logits)[0].detach().cpu().numpy()

    if test_texts:
        _ = _predict_probs(test_texts[0])

    test_probs_list: list[np.ndarray] = []
    latencies_ms: list[float] = []
    for text in test_texts:
        t0 = time.perf_counter()
        probs = _predict_probs(text)
        if cuda_available:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        test_probs_list.append(probs)

    test_probs = np.vstack(test_probs_list)
    test_pred_tactics = (test_probs >= 0.50).astype(np.int64)
    test_pred_bin = (np.max(test_probs, axis=1) >= 0.50).astype(np.int64)
    neural_metrics = compute_classification_metrics(
        [r.label for r in test_view],
        test_pred_bin,
        y_true_tactics=y_test_tactics,
        y_pred_tactics=test_pred_tactics,
        latencies_ms=latencies_ms,
    )

    # Evaluate hybrid rule + neural fusion on the held-out test split
    fused_bin: list[int] = []
    fused_tactics: list[np.ndarray] = []
    for idx, rec in enumerate(test_view):
        prob_dict = {t: float(test_probs[idx, col]) for col, t in enumerate(ALLOWED_TACTICS)}
        decision = fuse_decision(
            prob_dict,
            text_bn=rec.text_bn if view != "banglish_only" else "",
            text_banglish=rec.text_banglish if view != "bangla_only" else "",
        )
        fused_bin.append(int(decision.is_scam_alert))
        fused_tactics.append(
            np.asarray([1 if t in decision.active_tactics else 0 for t in ALLOWED_TACTICS], dtype=np.int64)
        )

    fusion_metrics = compute_classification_metrics(
        [r.label for r in test_view],
        fused_bin,
        y_true_tactics=y_test_tactics,
        y_pred_tactics=np.vstack(fused_tactics),
        latencies_ms=latencies_ms,
    )

    ood_metrics: dict[str, Any] | None = None
    if ood_samples:
        ood_preds_bin: list[int] = []
        ood_fused_bin: list[int] = []
        for sample in ood_samples:
            probs = _predict_probs(sample.text)
            ood_preds_bin.append(int(float(np.max(probs)) >= 0.50))
            prob_dict = {t: float(probs[col]) for col, t in enumerate(ALLOWED_TACTICS)}
            decision = fuse_decision(prob_dict, text=sample.text)
            ood_fused_bin.append(int(decision.is_scam_alert))

        ood_true = [s.label for s in ood_samples]
        ood_metrics = {
            "neural_only": compute_classification_metrics(ood_true, ood_preds_bin),
            "with_rule_fusion": compute_classification_metrics(ood_true, ood_fused_bin),
        }

    del model
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "view": view,
        "banglish_norm": banglish_norm,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "skipped_empty_bn_rows": {
            "train": train_skipped,
            "val": val_skipped,
            "test": test_skipped,
        },
        "test_neural_only": neural_metrics,
        "test_with_rule_fusion": fusion_metrics,
        "ood_eval": ood_metrics,
    }


def train_and_evaluate(
    *,
    models: Sequence[str] = DEFAULT_MODELS,
    views: Sequence[TextView] = TEXT_VIEWS,
    banglish_norms: Sequence[BanglishNormMode] = BANGLISH_NORM_MODES,
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    ood_path: str | None = None,
    ood_max_samples: int | None = None,
    output_path: str | Path = "results/neural_eval.json",
    save_dir: str | Path | None = None,
    epochs: int = 5,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    max_length: int = 128,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Train BanglaBERT/BanglishBERT backbones and save real metrics to results/neural_eval.json."""
    train_records = load_and_validate_jsonl(train_path)
    val_records = load_and_validate_jsonl(val_path)
    test_records = load_and_validate_jsonl(test_path)
    assert_zero_family_leakage(train_records, val_records, test_records)

    ood_samples = load_ood_records(ood_path, max_samples=ood_max_samples) if ood_path else None
    resolved_models = [resolve_model_name(m) for m in models]
    resolved_save_dir = Path(save_dir) if save_dir else None

    runs: list[dict[str, Any]] = []
    for model_name in resolved_models:
        for view in views:
            # Banglish normalization only affects views that include Banglish text.
            norms_for_view = ("raw",) if view == "bangla_only" else tuple(banglish_norms)
            for norm_mode in norms_for_view:
                run_result = _train_and_eval_single_run(
                    model_name=model_name,
                    view=view,
                    banglish_norm=norm_mode,
                    train_records=train_records,
                    val_records=val_records,
                    test_records=test_records,
                    ood_samples=ood_samples,
                    epochs=epochs,
                    batch_size=batch_size,
                    grad_accum_steps=grad_accum_steps,
                    max_length=max_length,
                    lr=lr,
                    weight_decay=weight_decay,
                    seed=seed,
                    save_dir=resolved_save_dir,
                )
                runs.append(run_result)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "max_length": max_length,
            "lr": lr,
            "weight_decay": weight_decay,
            "loss": "BCEWithLogitsLoss(pos_weight)",
        },
        "dataset": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
            "ood_path": ood_path,
            "ood_samples": len(ood_samples) if ood_samples else 0,
            "zero_family_leakage_verified": True,
        },
        "runs": runs,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune BanglaBERT / BanglishBERT multi-label classifiers for ShieldCall BD."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Backbone model IDs or aliases (banglabert, banglabert-small, banglishbert).",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=TEXT_VIEWS,
        default=list(TEXT_VIEWS),
        help="Text views to train and evaluate.",
    )
    parser.add_argument(
        "--banglish-norms",
        nargs="+",
        choices=BANGLISH_NORM_MODES,
        default=list(BANGLISH_NORM_MODES),
        help="Banglish normalization variants to benchmark across backbones.",
    )
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    parser.add_argument(
        "--ood-path",
        default=None,
        help="Optional OOD benchmark path (.jsonl, .csv, or hf://Xrenes/BanglaPhish-2026).",
    )
    parser.add_argument("--ood-max-samples", type=int, default=None)
    parser.add_argument("--output", default="results/neural_eval.json")
    parser.add_argument("--save-dir", default=None, help="Optional directory to save model checkpoints.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    payload = train_and_evaluate(
        models=args.models,
        views=args.views,
        banglish_norms=args.banglish_norms,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        ood_path=args.ood_path,
        ood_max_samples=args.ood_max_samples,
        output_path=args.output,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_length=args.max_length,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    print(f"Completed {len(payload['runs'])} neural run(s); saved results to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
