"""Zero-shot 4-bit Qwen2.5-7B-Instruct baseline evaluator for ShieldCall BD.

Designed for $0 evaluation on free Kaggle/Colab GPUs (T4 16 GB VRAM) using 4-bit NF4
quantization via bitsandbytes. Never mocks or fabricates results when run without GPU deps.
"""

from __future__ import annotations

import argparse
import json
import re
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
    TEXT_VIEWS,
    BanglishNormMode,
    TextView,
    extract_record_text,
    filter_records_for_view,
)

DEFAULT_LLM_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

SYSTEM_PROMPT = (
    "You are a Bangladeshi Mobile Financial Services (bKash, Nagad, Rocket, Upay) fraud analyst. "
    "Classify the message or call transcript chunk strictly as JSON with keys: "
    '"label" (0 for benign/legitimate, 1 for scam), '
    '"confidence" (float 0.0 to 1.0), and '
    '"tactics" (list subset of ["support_impersonation", "otp_pin_extraction", '
    '"fake_urgency", "wrong_number_refund"]; empty list [] if label is 0). '
    "Do not flag normal family money transfers, merchant payments, official 16247/16167/16216 advisories, "
    "or anti-fraud warnings telling users never to share PIN/OTP. Output ONLY valid JSON."
)


@dataclass(frozen=True)
class ParsedLLMPrediction:
    """Validated zero-shot prediction parsed from model output."""

    label: int
    confidence: float
    tactics: list[str]
    parse_error: bool


def build_zeroshot_messages(text: str) -> list[dict[str, str]]:
    """Build chat messages for Qwen2.5-7B-Instruct zero-shot classification."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Analyze this Bangla/Banglish text and return ONLY JSON:\n\n{text}",
        },
    ]


def parse_llm_json_prediction(raw_output: str) -> ParsedLLMPrediction:
    """Parse raw LLM text into a bounded ParsedLLMPrediction without crashing on noisy output."""
    cleaned = raw_output.strip()
    candidate = cleaned

    fenced = _CODE_FENCE_RE.search(cleaned)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        obj_match = _JSON_OBJECT_RE.search(cleaned)
        if obj_match:
            candidate = obj_match.group(0).strip()

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return ParsedLLMPrediction(label=0, confidence=0.0, tactics=[], parse_error=True)

    if not isinstance(data, dict) or "label" not in data:
        return ParsedLLMPrediction(label=0, confidence=0.0, tactics=[], parse_error=True)

    raw_label = data.get("label")
    if isinstance(raw_label, bool):
        label = int(raw_label)
    elif raw_label in (0, 1):
        label = int(raw_label)
    elif str(raw_label).strip() in ("0", "1"):
        label = int(str(raw_label).strip())
    else:
        return ParsedLLMPrediction(label=0, confidence=0.0, tactics=[], parse_error=True)

    raw_conf = data.get("confidence", 1.0 if label == 1 else 0.0)
    try:
        confidence = float(np.clip(float(raw_conf), 0.0, 1.0))
    except (TypeError, ValueError):
        confidence = 1.0 if label == 1 else 0.0

    raw_tactics = data.get("tactics", [])
    tactics: list[str] = []
    if isinstance(raw_tactics, list):
        allowed_set = set(ALLOWED_TACTICS)
        for item in raw_tactics:
            if isinstance(item, str) and item in allowed_set and item not in tactics:
                tactics.append(item)

    if label == 0:
        tactics = []

    return ParsedLLMPrediction(label=label, confidence=confidence, tactics=tactics, parse_error=False)


def _require_llm_dependencies() -> tuple[Any, Any, Any]:
    """Import torch, transformers, and bitsandbytes lazily with clear instructions."""
    try:
        import bitsandbytes  # noqa: F401
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "4-bit Qwen2.5-7B-Instruct evaluation requires `torch`, `transformers`, "
            "`accelerate`, and `bitsandbytes` on a CUDA GPU (e.g., Kaggle/Colab T4). "
            "Install with: pip install torch transformers accelerate bitsandbytes"
        ) from exc
    return torch, (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig), torch.cuda.is_available()


def evaluate_zeroshot_llm(
    *,
    model_id: str = DEFAULT_LLM_MODEL_ID,
    views: Sequence[TextView] = TEXT_VIEWS,
    banglish_norm: BanglishNormMode = "raw",
    train_path: str | Path = "data/processed/train.jsonl",
    val_path: str | Path = "data/processed/val.jsonl",
    test_path: str | Path = "data/processed/test_heldout_families.jsonl",
    output_path: str | Path = "results/zeroshot_llm.json",
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Run 4-bit quantized Qwen2.5-7B-Instruct zero-shot evaluation on held-out families."""
    train_records = load_and_validate_jsonl(train_path)
    val_records = load_and_validate_jsonl(val_path)
    test_records = load_and_validate_jsonl(test_path)
    assert_zero_family_leakage(train_records, val_records, test_records)

    torch, (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig), cuda_available = (
        _require_llm_dependencies()
    )
    if not cuda_available:
        raise RuntimeError(
            "4-bit NF4 bitsandbytes inference requires a CUDA GPU (free Kaggle/Colab T4)."
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()

    def _infer_single(text: str) -> ParsedLLMPrediction:
        messages = build_zeroshot_messages(text)
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return parse_llm_json_prediction(raw_text)

    view_results: dict[str, Any] = {}
    for view in views:
        view_records, skipped = filter_records_for_view(test_records, view)
        texts = [extract_record_text(rec, view=view, banglish_norm=banglish_norm) for rec in view_records]

        if texts:
            _ = _infer_single(texts[0])

        preds: list[ParsedLLMPrediction] = []
        latencies_ms: list[float] = []
        for text in texts:
            t0 = time.perf_counter()
            pred = _infer_single(text)
            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(pred)

        y_true_bin = [rec.label for rec in view_records]
        y_pred_bin = [p.label for p in preds]
        y_true_tactics = encode_multilabel_tactics(view_records)
        y_pred_tactics = np.asarray(
            [[1 if t in p.tactics else 0 for t in ALLOWED_TACTICS] for p in preds],
            dtype=np.int64,
        )

        metrics = compute_classification_metrics(
            y_true_bin,
            y_pred_bin,
            y_true_tactics=y_true_tactics,
            y_pred_tactics=y_pred_tactics,
            latencies_ms=latencies_ms,
        )
        metrics["view"] = view
        metrics["skipped_empty_bn_rows"] = skipped
        metrics["parse_failures"] = sum(1 for p in preds if p.parse_error)
        view_results[view] = metrics

        if view == "combined":
            fused_bin: list[int] = []
            fused_tactics: list[np.ndarray] = []
            for rec, pred in zip(view_records, preds):
                prob_dict = {
                    t: (pred.confidence if t in pred.tactics else 0.0) for t in ALLOWED_TACTICS
                }
                decision = fuse_decision(
                    prob_dict,
                    text_bn=rec.text_bn,
                    text_banglish=rec.text_banglish,
                    binary_scam_prob=pred.confidence if pred.label == 1 else (1.0 - pred.confidence) * 0.5,
                )
                fused_bin.append(int(decision.is_scam_alert))
                fused_tactics.append(
                    np.asarray(
                        [1 if t in decision.active_tactics else 0 for t in ALLOWED_TACTICS],
                        dtype=np.int64,
                    )
                )
            fusion_metrics = compute_classification_metrics(
                y_true_bin,
                fused_bin,
                y_true_tactics=y_true_tactics,
                y_pred_tactics=np.vstack(fused_tactics),
                latencies_ms=latencies_ms,
            )
            fusion_metrics["view"] = "combined_with_rule_fusion"
            view_results["combined_with_rule_fusion"] = fusion_metrics

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "quantization": "4bit_nf4_double_quant",
        "banglish_norm": banglish_norm,
        "dataset": {
            "test_path": str(test_path),
            "test_rows": len(test_records),
            "zero_family_leakage_verified": True,
        },
        "views": view_results,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate $0 4-bit Qwen2.5-7B-Instruct zero-shot baseline for ShieldCall BD."
    )
    parser.add_argument("--model-id", default=DEFAULT_LLM_MODEL_ID)
    parser.add_argument("--views", nargs="+", choices=TEXT_VIEWS, default=list(TEXT_VIEWS))
    parser.add_argument("--banglish-norm", choices=("raw", "canonical"), default="raw")
    parser.add_argument("--train-path", default="data/processed/train.jsonl")
    parser.add_argument("--val-path", default="data/processed/val.jsonl")
    parser.add_argument("--test-path", default="data/processed/test_heldout_families.jsonl")
    parser.add_argument("--output", default="results/zeroshot_llm.json")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    evaluate_zeroshot_llm(
        model_id=args.model_id,
        views=args.views,
        banglish_norm=args.banglish_norm,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        output_path=args.output,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Saved zero-shot LLM results to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
