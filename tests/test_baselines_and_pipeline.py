"""Unit and integration tests for Week 2 baselines, text utils, metrics, and evaluators."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.baselines import NaiveKeywordBaseline, TfidfLogRegBaseline, run_baselines
from src.build_dataset import build_corpus
from src.eval_zeroshot_llm import (
    build_zeroshot_messages,
    evaluate_zeroshot_llm,
    parse_llm_json_prediction,
)
from src.fetch_ood_banglaphish import fetch_and_normalize_banglaphish, transliterate_bn_to_banglish
from src.metrics import compute_classification_metrics, encode_multilabel_tactics
from src.rules import evaluate_rules
from src.schema import ALLOWED_TACTICS, load_and_validate_jsonl
from src.text_utils import extract_record_text, filter_records_for_view, normalize_banglish
from src.train_classifier import (
    compute_pos_weights,
    load_ood_records,
    resolve_model_name,
    train_and_evaluate,
)


def test_banglish_normalization_and_view_extraction() -> None:
    raw = "Bikash acount e ekshuniiii 500 tk pathan plz"
    assert normalize_banglish(raw, mode="raw") == raw
    canonical = normalize_banglish(raw, mode="canonical")
    assert "bkash account" in canonical
    assert "taka" in canonical
    assert "please" in canonical

    records = load_and_validate_jsonl("data/raw/seed_examples.jsonl")
    bn_only_records, skipped = filter_records_for_view(records, "bangla_only")
    assert skipped == 2  # seed_037 and seed_038 are pure Banglish
    assert len(bn_only_records) == 38

    pure_banglish = next(r for r in records if r.id == "seed_037")
    assert extract_record_text(pure_banglish, view="bangla_only") == ""
    assert "bkash" in extract_record_text(pure_banglish, view="banglish_only", banglish_norm="canonical")
    assert extract_record_text(pure_banglish, view="combined") == pure_banglish.text_banglish


def test_metrics_computation_and_multilabel_encoding() -> None:
    records = load_and_validate_jsonl("data/processed/test_heldout_families.jsonl")
    y_tactics = encode_multilabel_tactics(records)
    assert y_tactics.shape == (len(records), len(ALLOWED_TACTICS))

    metrics = compute_classification_metrics(
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        y_true_tactics=np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
        y_pred_tactics=np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
        latencies_ms=[1.0, 2.0, 3.0, 4.0],
    )
    assert metrics["scam_recall"] == pytest.approx(0.5)
    assert metrics["benign_fpr"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["p95_latency_ms"] >= 3.0


def test_naive_and_tfidf_baselines_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "baselines.json"
    payload = run_baselines(output_path=out_json, seed=42)

    assert out_json.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["dataset"]["zero_family_leakage_verified"] is True
    assert parsed["dataset"]["test_rows"] == 310
    assert len(parsed["dataset"]["test_families"]) >= 7

    for model_key in ("naive_keyword", "tfidf_char_wb_logreg"):
        for view_key in ("bangla_only", "banglish_only", "combined"):
            m = parsed["models"][model_key][view_key]
            assert 0.0 <= m["scam_recall"] <= 1.0
            assert 0.0 <= m["benign_fpr"] <= 1.0
            assert 0.0 <= m["macro_f1"] <= 1.0
            assert 0.0 <= m["tactic_macro_f1"] <= 1.0
            assert m["p95_latency_ms"] > 0.0

    # Also verify combined_with_rule_fusion is emitted under tfidf_char_wb_logreg
    fused = parsed["models"]["tfidf_char_wb_logreg"]["combined_with_rule_fusion"]
    assert fused["rule_fusion_applied"] is True
    assert 0.0 <= fused["scam_recall"] <= 1.0


def test_baselines_individual_predictors_smoke() -> None:
    naive = NaiveKeywordBaseline()
    lbl, score, vec, probs = naive.predict_single("Apnar bKash OTP bolen ekhoni")
    assert lbl == 1
    assert score == 1.0
    assert vec.sum() >= 1
    assert probs["otp_pin_extraction"] == 1.0

    train = load_and_validate_jsonl("data/processed/train.jsonl")
    clf = TfidfLogRegBaseline(seed=42).fit(train, view="combined")
    lbl2, score2, vec2, probs2 = clf.predict_single("বিকাশ অফিস থেকে বলছি, আপনার ওটিপি দিন")
    assert lbl2 in (0, 1)
    assert 0.0 <= score2 <= 1.0
    assert vec2.shape == (4,)
    assert set(probs2.keys()) == set(ALLOWED_TACTICS)


def test_train_classifier_helpers_and_ood_loader(tmp_path: Path) -> None:
    assert resolve_model_name("banglabert") == "csebuetnlp/banglabert"
    assert resolve_model_name("banglabert-small") == "csebuetnlp/banglabert_small"
    assert resolve_model_name("banglishbert") == "csebuetnlp/banglishbert"

    weights = compute_pos_weights(np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    assert weights.tolist() == pytest.approx([2.0, 1.0, 1.0, 1.0])

    ood_jsonl = tmp_path / "banglaphish_sample.jsonl"
    ood_jsonl.write_text(
        '{"text": "বিকাশ ওটিপি দিন", "label": "scam"}\n'
        '{"message": "আব্বু টাকা পাঠাও", "is_phishing": 0}\n',
        encoding="utf-8",
    )
    samples = load_ood_records(str(ood_jsonl))
    assert [(s.text, s.label) for s in samples] == [
        ("বিকাশ ওটিপি দিন", 1),
        ("আব্বু টাকা পাঠাও", 0),
    ]

    ood_csv = tmp_path / "banglaphish_sample.csv"
    ood_csv.write_text("sms,label\n\"OTP bolen\",1\n\"Good morning\",0\n", encoding="utf-8")
    csv_samples = load_ood_records(str(ood_csv))
    assert [s.label for s in csv_samples] == [1, 0]


def test_zeroshot_llm_prompt_and_parser() -> None:
    msgs = build_zeroshot_messages("bKash OTP bolen")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"

    clean = parse_llm_json_prediction(
        '{"label": 1, "confidence": 0.91, "tactics": ["otp_pin_extraction", "unknown_tag"]}'
    )
    assert clean.parse_error is False
    assert clean.label == 1
    assert clean.confidence == pytest.approx(0.91)
    assert clean.tactics == ["otp_pin_extraction"]

    fenced = parse_llm_json_prediction(
        'Here is the output:\n```json\n{"label": 0, "confidence": 0.95, "tactics": ["fake_urgency"]}\n```'
    )
    assert fenced.parse_error is False
    assert fenced.label == 0
    assert fenced.tactics == []  # Benign outputs must clamp tactics to []

    malformed = parse_llm_json_prediction("Sorry, I cannot determine.")
    assert malformed.parse_error is True
    assert malformed.label == 0


def test_gpu_scripts_cli_help_and_no_mocked_results(tmp_path: Path) -> None:
    for mod in ("src.train_classifier", "src.eval_zeroshot_llm"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Confirm missing GPU dependencies raise RuntimeError without creating fake result files.
    fake_neural_out = tmp_path / "neural_eval.json"
    fake_llm_out = tmp_path / "zeroshot_llm.json"
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if not has_torch:
        with pytest.raises(RuntimeError, match="PyTorch"):
            train_and_evaluate(output_path=fake_neural_out)
        assert not fake_neural_out.exists()

        with pytest.raises(RuntimeError, match="CUDA GPU|bitsandbytes|torch"):
            evaluate_zeroshot_llm(output_path=fake_llm_out)
        assert not fake_llm_out.exists()

    neural_path = Path("results/neural_eval.json")
    if neural_path.exists():
        neural_payload = json.loads(neural_path.read_text(encoding="utf-8"))
        assert neural_payload["dataset"]["zero_family_leakage_verified"] is True
        assert len(neural_payload["runs"]) >= 1
        assert neural_payload["runs"][0]["test_neural_only"]["evaluated_samples"] == 310

    llm_path = Path("results/zeroshot_llm.json")
    if llm_path.exists():
        llm_payload = json.loads(llm_path.read_text(encoding="utf-8"))
        assert llm_payload["dataset"]["zero_family_leakage_verified"] is True
        assert llm_payload["dataset"]["test_rows"] == 310
        assert "combined" in llm_payload["views"]


def test_full_corpus_scale_balance_and_seed_provenance() -> None:
    full_records = load_and_validate_jsonl("data/raw/full_corpus.jsonl")
    assert len(full_records) == 1600
    scam = [r for r in full_records if r.label == 1]
    benign = [r for r in full_records if r.label == 0]
    assert len(scam) == 800
    assert len(benign) == 800
    assert len({r.family_id for r in scam}) >= 16
    assert len({r.family_id for r in benign}) >= 12

    benign_fps = sum(
        1 for r in benign if evaluate_rules(text_bn=r.text_bn, text_banglish=r.text_banglish).triggered
    )
    assert benign_fps / len(benign) <= 0.03

    # Verify build_corpus preserves reviewed_by_native=True on manually reviewed seeds
    seeds = load_and_validate_jsonl("data/raw/seed_examples.jsonl")
    reviewed_seed = seeds[0].model_copy(update={"reviewed_by_native": True})
    corpus = build_corpus(seed_records=[reviewed_seed, *seeds[1:]], seed=42)
    by_id = {r.id: r for r in corpus}
    assert by_id[reviewed_seed.id].reviewed_by_native is True
    assert all(r.reviewed_by_native is False for r in corpus if r.id != reviewed_seed.id)


def test_fetch_ood_banglaphish_offline_and_persisted_file(tmp_path: Path) -> None:
    assert "bikash" in transliterate_bn_to_banglish("বিকাশ পিন").lower()

    raw_ood = tmp_path / "raw_bp.jsonl"
    raw_ood.write_text(
        json.dumps(
            {
                "sample_id": "D01_0001",
                "domain_id": "D01",
                "text_bn": "আপনার বিকাশ ওটিপি কোড পাঠান এখনই।",
                "label": "scam",
                "label_binary": 1,
                "source_type": "SMS",
                "persuasion_tactic": "Authority + Fear",
                "requested_sensitive_data": "OTP/PIN",
            },
            ensure_ascii=False,
        )
        + "\n"
        + json.dumps(
            {
                "sample_id": "D02_0002",
                "domain_id": "D02",
                "text_bn": "আম্মু বাসা ভাড়া ৫০০০ টাকা পাঠিয়েছি।",
                "label": "legitimate",
                "label_binary": 0,
                "source_type": "Voice Call",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    out_ood = tmp_path / "norm_bp.jsonl"
    summary = fetch_and_normalize_banglaphish(
        source_file=raw_ood,
        output_path=out_ood,
        expected_sha256=None,
    )
    assert summary["total_rows"] == 2
    norm_recs = load_and_validate_jsonl(out_ood)
    assert norm_recs[0].channel == "sms"
    assert norm_recs[1].channel == "call_chunk"
    assert all(r.reviewed_by_native is False for r in norm_recs)

    # Verify the fetched data/raw/banglaphish_ood.jsonl works out of the box with load_ood_records
    ood_samples = load_ood_records("data/raw/banglaphish_ood.jsonl")
    assert len(ood_samples) == 900
    assert sum(s.label == 1 for s in ood_samples) == 450
    assert sum(s.label == 0 for s in ood_samples) == 450
