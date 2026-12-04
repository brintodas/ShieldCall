"""Export fine-tuned BanglaBERT to FP32 and INT8 dynamic-quantized ONNX for ShieldCall BD.

Selected backbone: `csebuetnlp/banglabert` (chosen over `csebuetnlp/banglishbert` based on
markedly stronger out-of-distribution generalization on `Xrenes/BanglaPhish-2026` in
`results/neural_eval.json`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.fusion import fuse_decision
from src.metrics import compute_classification_metrics, encode_multilabel_tactics
from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl
from src.split_data import assert_zero_family_leakage
from src.text_utils import BanglishNormMode, TextView, extract_record_text, filter_records_for_view

DEFAULT_BACKBONE = "csebuetnlp/banglabert"


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def select_best_backbone_from_eval(
    eval_json_path: str | Path = "results/neural_eval.json",
    *,
    view: TextView = "combined",
    banglish_norm: BanglishNormMode = "raw",
) -> dict[str, Any]:
    """Select the production ONNX backbone from real Colab results in results/neural_eval.json."""
    path = Path(eval_json_path)
    if not path.exists():
        return {
            "selected_model": DEFAULT_BACKBONE,
            "reason": "results/neural_eval.json not present; defaulting to SPEC.md primary csebuetnlp/banglabert.",
            "source_eval_path": None,
        }

    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = payload.get("runs", [])
    candidates = [
        r for r in runs if r.get("view") == view and r.get("banglish_norm") == banglish_norm
    ]
    if not candidates:
        candidates = [r for r in runs if r.get("view") == view] or runs

    if not candidates:
        return {
            "selected_model": DEFAULT_BACKBONE,
            "reason": "No neural evaluation runs found; defaulting to csebuetnlp/banglabert.",
            "source_eval_path": str(path),
        }

    def _score_run(run: dict[str, Any]) -> tuple[float, float, float]:
        ood = (run.get("ood_eval") or {}).get("with_rule_fusion") or {}
        test_fused = run.get("test_with_rule_fusion") or {}
        test_neural = run.get("test_neural_only") or {}
        return (
            float(ood.get("macro_f1", 0.0)),
            float(test_fused.get("macro_f1", 0.0)),
            float(test_neural.get("macro_f1", 0.0)),
        )

    best = max(candidates, key=_score_run)
    by_model = {r.get("model"): r for r in candidates}
    bb_run = by_model.get("csebuetnlp/banglabert")
    bg_run = by_model.get("csebuetnlp/banglishbert")

    return {
        "selected_model": str(best.get("model", DEFAULT_BACKBONE)),
        "view": view,
        "banglish_norm": banglish_norm,
        "source_eval_path": str(path),
        "banglabert_test_neural_macro_f1": (bb_run or {}).get("test_neural_only", {}).get("macro_f1"),
        "banglabert_ood_macro_f1": (bb_run or {}).get("ood_eval", {}).get("with_rule_fusion", {}).get("macro_f1"),
        "banglabert_ood_benign_fpr": (bb_run or {}).get("ood_eval", {}).get("with_rule_fusion", {}).get("benign_fpr"),
        "banglishbert_test_neural_macro_f1": (bg_run or {}).get("test_neural_only", {}).get("macro_f1"),
        "banglishbert_ood_macro_f1": (bg_run or {}).get("ood_eval", {}).get("with_rule_fusion", {}).get("macro_f1"),
        "banglishbert_ood_benign_fpr": (bg_run or {}).get("ood_eval", {}).get("with_rule_fusion", {}).get("benign_fpr"),
        "reason": (
            "Selected based on highest out-of-distribution (BanglaPhish-2026) macro-F1 "
            "and held-out family macro-F1."
        ),
    }


def compute_parity_metrics(
    pytorch_probs: np.ndarray,
    fp32_probs: np.ndarray,
    int8_probs: np.ndarray,
    *,
    fp32_max_tol: float = 1e-3,
    int8_mean_tol: float = 0.05,
) -> dict[str, Any]:
    """Verify FP32 & INT8 ONNX probability drift and binary agreement against PyTorch."""
    pt = np.asarray(pytorch_probs, dtype=np.float64)
    f32 = np.asarray(fp32_probs, dtype=np.float64)
    q8 = np.asarray(int8_probs, dtype=np.float64)

    if pt.shape != f32.shape or pt.shape != q8.shape:
        raise ValueError(
            f"Probability matrix shape mismatch: pt={pt.shape}, fp32={f32.shape}, int8={q8.shape}."
        )
    if pt.size == 0:
        raise ValueError("Cannot compute parity metrics on empty arrays.")

    fp32_diff = np.abs(pt - f32)
    int8_diff = np.abs(pt - q8)

    pt_bin = (np.max(pt, axis=1) >= 0.50).astype(np.int64)
    f32_bin = (np.max(f32, axis=1) >= 0.50).astype(np.int64)
    q8_bin = (np.max(q8, axis=1) >= 0.50).astype(np.int64)

    fp32_max_abs = float(np.max(fp32_diff))
    fp32_mean_abs = float(np.mean(fp32_diff))
    int8_max_abs = float(np.max(int8_diff))
    int8_mean_abs = float(np.mean(int8_diff))

    if fp32_max_abs > fp32_max_tol:
        raise AssertionError(
            f"FP32 ONNX drift exceeded tolerance {fp32_max_tol}: max_abs_diff={fp32_max_abs:.6f}."
        )
    if int8_mean_abs > int8_mean_tol:
        raise AssertionError(
            f"INT8 ONNX mean drift exceeded tolerance {int8_mean_tol}: mean_abs_diff={int8_mean_abs:.6f}."
        )

    return {
        "samples_checked": int(pt.shape[0]),
        "fp32_vs_pytorch_max_abs_diff": round(fp32_max_abs, 7),
        "fp32_vs_pytorch_mean_abs_diff": round(fp32_mean_abs, 7),
        "int8_vs_pytorch_max_abs_diff": round(int8_max_abs, 7),
        "int8_vs_pytorch_mean_abs_diff": round(int8_mean_abs, 7),
        "fp32_binary_agreement_rate": round(float(np.mean(pt_bin == f32_bin)), 6),
        "int8_binary_agreement_rate": round(float(np.mean(pt_bin == q8_bin)), 6),
        "int8_tactic_agreement_rate": round(
            float(np.mean((pt >= 0.50) == (q8 >= 0.50))), 6
        ),
        "parity_passed": True,
    }


def collect_excluded_quant_nodes(node_names: Sequence[str]) -> list[str]:
    """Return ONNX node names matching 'embeddings' or 'classifier' to keep in FP32."""
    excluded: list[str] = []
    seen: set[str] = set()
    for name in node_names:
        if not name:
            continue
        lowered = name.lower()
        if ("embeddings" in lowered or "classifier" in lowered) and name not in seen:
            excluded.append(name)
            seen.add(name)
    return excluded


def _require_export_dependencies() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Import onnx, torch, transformers, and onnxruntime lazily with an actionable install message."""
    try:
        import onnx
        import onnxruntime as ort
        import torch
        import torch.nn as nn
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ONNX export requires `torch`, `transformers`, `onnx`, and `onnxruntime`. "
            "Install with: pip install torch transformers onnx onnxruntime"
        ) from exc
    return (
        onnx,
        torch,
        nn,
        ort,
        QuantType,
        quantize_dynamic,
        quant_pre_process,
        (AutoModelForSequenceClassification, AutoTokenizer),
    )


class OnnxScamClassifier:
    """Pure-CPU ONNX Runtime classifier wrapper for exported ShieldCall BD encoders."""

    def __init__(self, onnx_dir: str | Path, *, model_filename: str = "model_int8.onnx") -> None:
        onnx_path = Path(onnx_dir)
        model_file = onnx_path / model_filename
        if not model_file.exists():
            raise FileNotFoundError(f"ONNX model file not found: {model_file}")

        meta_file = onnx_path / "export_metadata.json"
        metadata = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        self.max_length: int = int(metadata.get("max_length", 128))
        self.tactics: tuple[str, ...] = tuple(metadata.get("tactics", ALLOWED_TACTICS))

        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "OnnxScamClassifier requires `onnxruntime` and `transformers`. "
                "Install with: pip install onnxruntime transformers"
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(str(onnx_path))
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self.session.get_inputs()}

    def predict_prob_array(self, text: str) -> np.ndarray:
        """Predict 4-element probability vector across ALLOWED_TACTICS for a single text."""
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        ort_inputs = {
            k: v.astype(np.int64)
            for k, v in encoded.items()
            if k in self._input_names
        }
        logits = self.session.run(None, ort_inputs)[0][0]
        return _sigmoid(np.asarray(logits, dtype=np.float64))

    def predict_probs(self, text: str) -> dict[str, float]:
        """Predict canonical tactic probability dict for a single text."""
        probs = self.predict_prob_array(text)
        return {tactic: float(probs[idx]) for idx, tactic in enumerate(self.tactics)}


def _benchmark_single_sample_inference(
    predict_fn: Any,
    texts: Sequence[str],
) -> tuple[np.ndarray, list[float]]:
    """Warm up and measure single-sample CPU probabilities + per-sample latency (ms)."""
    if not texts:
        raise ValueError("Cannot benchmark empty text sequence.")

    _ = predict_fn(texts[0])
    probs_list: list[np.ndarray] = []
    latencies_ms: list[float] = []
    for text in texts:
        t0 = time.perf_counter()
        probs = predict_fn(text)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_list.append(np.asarray(probs, dtype=np.float64))
    return np.vstack(probs_list), latencies_ms


def _evaluate_probs_on_records(
    records: Sequence[SampleRecord],
    probs_matrix: np.ndarray,
    latencies_ms: Sequence[float],
    *,
    view: TextView,
) -> dict[str, Any]:
    y_true_bin = [r.label for r in records]
    y_true_tactics = encode_multilabel_tactics(records)
    pred_tactics = (probs_matrix >= 0.50).astype(np.int64)
    pred_bin = (np.max(probs_matrix, axis=1) >= 0.50).astype(np.int64)

    neural_only = compute_classification_metrics(
        y_true_bin,
        pred_bin,
        y_true_tactics=y_true_tactics,
        y_pred_tactics=pred_tactics,
        latencies_ms=latencies_ms,
    )

    fused_bin: list[int] = []
    fused_tactics: list[np.ndarray] = []
    for idx, rec in enumerate(records):
        prob_dict = {t: float(probs_matrix[idx, col]) for col, t in enumerate(ALLOWED_TACTICS)}
        decision = fuse_decision(
            prob_dict,
            text_bn=rec.text_bn if view != "banglish_only" else "",
            text_banglish=rec.text_banglish if view != "bangla_only" else "",
        )
        fused_bin.append(int(decision.is_scam_alert))
        fused_tactics.append(
            np.asarray([1 if t in decision.active_tactics else 0 for t in ALLOWED_TACTICS], dtype=np.int64)
        )

    with_rule_fusion = compute_classification_metrics(
        y_true_bin,
        fused_bin,
        y_true_tactics=y_true_tactics,
        y_pred_tactics=np.vstack(fused_tactics),
        latencies_ms=latencies_ms,
    )
    return {"neural_only": neural_only, "with_rule_fusion": with_rule_fusion}


def export_banglabert_to_onnx(
    *,
    model_name: str | None = None,
    checkpoint_dir: str | Path | None = None,
    output_dir: str | Path = "models/onnx",
    results_path: str | Path = "results/onnx_export.json",
    neural_eval_path: str | Path = "results/neural_eval.json",
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    view: TextView = "combined",
    banglish_norm: BanglishNormMode = "raw",
    max_length: int = 128,
    train_if_missing: bool = False,
    epochs: int = 5,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Export fine-tuned BanglaBERT to FP32 & INT8 ONNX and write parity/latency report."""
    train_records = load_and_validate_jsonl(train_path)
    val_records = load_and_validate_jsonl(val_path)
    test_records = load_and_validate_jsonl(test_path)
    assert_zero_family_leakage(train_records, val_records, test_records)

    selection = select_best_backbone_from_eval(
        neural_eval_path,
        view=view,
        banglish_norm=banglish_norm,
    )
    resolved_model = model_name or selection["selected_model"]

    onnx, torch, nn, ort, QuantType, quantize_dynamic, quant_pre_process, hf_objs = (
        _require_export_dependencies()
    )
    AutoModelForSequenceClassification, AutoTokenizer = hf_objs

    ckpt_slug = f"{resolved_model.replace('/', '_')}__{view}__{banglish_norm}"
    ckpt_root = Path("models/checkpoints")
    resolved_ckpt = Path(checkpoint_dir) if checkpoint_dir else (ckpt_root / ckpt_slug)

    if not (resolved_ckpt / "config.json").exists():
        if not train_if_missing:
            raise FileNotFoundError(
                f"Fine-tuned checkpoint not found at {resolved_ckpt}. "
                "Pass --train-if-missing to fine-tune and export in one command, "
                "or specify --checkpoint-dir."
            )
        from src.train_classifier import _train_and_eval_single_run

        _train_and_eval_single_run(
            model_name=resolved_model,
            view=view,
            banglish_norm=banglish_norm,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            ood_samples=None,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=2,
            max_length=max_length,
            lr=3e-5,
            weight_decay=0.01,
            seed=seed,
            save_dir=ckpt_root,
        )

    tokenizer = AutoTokenizer.from_pretrained(str(resolved_ckpt))
    pt_model = AutoModelForSequenceClassification.from_pretrained(
        str(resolved_ckpt),
        attn_implementation="eager",
    )
    pt_model.cpu()
    pt_model.eval()

    class _LogitsWrapper(nn.Module):
        def __init__(self, base_model: Any) -> None:
            super().__init__()
            self.base_model = base_model

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = _LogitsWrapper(pt_model)
    wrapper.eval()

    onnx_out_dir = Path(output_dir)
    onnx_out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_out_dir / "model_fp32.onnx"
    int8_path = onnx_out_dir / "model_int8.onnx"

    dummy = tokenizer(
        "বিকাশ অফিস থেকে বলছি, আপনার ওটিপি বলেন।",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 14,
        "do_constant_folding": True,
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            **export_kwargs,
        )

    prepped_path = onnx_out_dir / "model_fp32_prepped.onnx"
    try:
        quant_pre_process(
            input_model_path=str(fp32_path),
            output_model_path=str(prepped_path),
            skip_symbolic_shape=True,
        )
    except TypeError:
        # Handle older onnxruntime signatures using positional args (input_model, output_model_path)
        quant_pre_process(str(fp32_path), str(prepped_path), skip_symbolic_shape=True)

    prepped_graph = onnx.load(str(prepped_path))
    excluded_nodes = collect_excluded_quant_nodes(
        [node.name for node in prepped_graph.graph.node if node.name]
    )

    try:
        quantize_dynamic(
            model_input=str(prepped_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
            nodes_to_exclude=excluded_nodes,
        )
    finally:
        if prepped_path.exists():
            prepped_path.unlink()

    tokenizer.save_pretrained(str(onnx_out_dir))
    metadata_payload = {
        "model_name": resolved_model,
        "checkpoint_dir": str(resolved_ckpt),
        "view": view,
        "banglish_norm": banglish_norm,
        "max_length": max_length,
        "tactics": list(ALLOWED_TACTICS),
        "fp32_file": fp32_path.name,
        "int8_file": int8_path.name,
        "attn_implementation": "eager",
        "quantization": {
            "quant_pre_process": True,
            "skip_symbolic_shape": True,
            "op_types_to_quantize": ["MatMul"],
            "weight_type": "QUInt8",
            "excluded_node_patterns": ["embeddings", "classifier"],
            "excluded_node_count": len(excluded_nodes),
        },
    }
    (onnx_out_dir / "export_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    test_view, _ = filter_records_for_view(test_records, view)
    test_texts = [
        extract_record_text(r, view=view, banglish_norm=banglish_norm) for r in test_view
    ]

    def _pt_predict(text: str) -> np.ndarray:
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            logits = pt_model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            ).logits[0].cpu().numpy()
        return _sigmoid(logits)

    fp32_clf = OnnxScamClassifier(onnx_out_dir, model_filename="model_fp32.onnx")
    int8_clf = OnnxScamClassifier(onnx_out_dir, model_filename="model_int8.onnx")

    pt_probs, pt_latencies = _benchmark_single_sample_inference(_pt_predict, test_texts)
    fp32_probs, fp32_latencies = _benchmark_single_sample_inference(
        fp32_clf.predict_prob_array, test_texts
    )
    int8_probs, int8_latencies = _benchmark_single_sample_inference(
        int8_clf.predict_prob_array, test_texts
    )

    parity = compute_parity_metrics(pt_probs, fp32_probs, int8_probs)

    fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 3)
    int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 3)
    compression_ratio = round(fp32_size_mb / max(int8_size_mb, 1e-6), 3)

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone_selection": selection,
        "export_config": metadata_payload,
        "artifacts": {
            "fp32_path": str(fp32_path),
            "int8_path": str(int8_path),
            "fp32_size_mb": fp32_size_mb,
            "int8_size_mb": int8_size_mb,
            "size_reduction_pct": round((1.0 - (int8_size_mb / max(fp32_size_mb, 1e-6))) * 100.0, 2),
            "compression_ratio": compression_ratio,
        },
        "parity": parity,
        "cpu_benchmarks": {
            "pytorch_fp32": _evaluate_probs_on_records(
                test_view, pt_probs, pt_latencies, view=view
            ),
            "onnx_fp32": _evaluate_probs_on_records(
                test_view, fp32_probs, fp32_latencies, view=view
            ),
            "onnx_int8": _evaluate_probs_on_records(
                test_view, int8_probs, int8_latencies, view=view
            ),
        },
    }

    res_file = Path(results_path)
    res_file.parent.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export fine-tuned BanglaBERT to FP32 and INT8 ONNX for ShieldCall BD."
    )
    parser.add_argument("--model-name", default=None, help="Defaults to best OOD backbone in results/neural_eval.json.")
    parser.add_argument("--checkpoint-dir", default=None, help="Path to fine-tuned Hugging Face checkpoint.")
    parser.add_argument("--output-dir", default="models/onnx")
    parser.add_argument("--results-path", default="results/onnx_export.json")
    parser.add_argument("--neural-eval-path", default="results/neural_eval.json")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    parser.add_argument("--view", choices=("bangla_only", "banglish_only", "combined"), default="combined")
    parser.add_argument("--banglish-norm", choices=("raw", "canonical"), default="raw")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="Fine-tune BanglaBERT automatically on train/val splits if checkpoint is missing.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    payload = export_banglabert_to_onnx(
        model_name=args.model_name,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        results_path=args.results_path,
        neural_eval_path=args.neural_eval_path,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        view=args.view,
        banglish_norm=args.banglish_norm,
        max_length=args.max_length,
        train_if_missing=args.train_if_missing,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    art = payload["artifacts"]
    int8_m = payload["cpu_benchmarks"]["onnx_int8"]["with_rule_fusion"]
    print(
        f"EXPORTED {payload['export_config']['model_name']} -> "
        f"FP32={art['fp32_size_mb']} MB, INT8={art['int8_size_mb']} MB "
        f"({art['size_reduction_pct']}% smaller), "
        f"INT8 p95 CPU={int8_m['p95_latency_ms']} ms, "
        f"Recall={int8_m['scam_recall']:.3f}, FPR={int8_m['benign_fpr']:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
