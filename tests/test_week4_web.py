"""Week 4 tests: web asset sync, zero hardcoded metrics, and Python-vs-JS parity."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.build_web_assets import build_web_assets
from src.fusion import fuse_decision
from src.metrics import encode_multilabel_tactics
from src.rules import evaluate_rules
from src.schema import ALLOWED_TACTICS, load_and_validate_jsonl
from src.text_utils import extract_record_text


def test_web_files_and_synced_assets_exist() -> None:
    for rel_path in (
        "web/index.html",
        "web/styles.css",
        "web/app.js",
        "web/rules.js",
        "web/fusion.js",
        "web/assets/char_wb_logreg.json",
        "web/assets/demo/demo_manifest.json",
        "web/results/baselines.json",
        "web/results/neural_eval.json",
        "web/results/zeroshot_llm.json",
        "web/results/onnx_export.json",
        "web/results/asr_pipeline_eval.json",
    ):
        assert Path(rel_path).exists(), f"Missing expected web asset: {rel_path}"

    manifest = json.loads(Path("web/assets/demo/demo_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4
    for entry in manifest:
        assert Path("web/assets/demo") / entry["filename"]
        assert (Path("web/assets/demo") / entry["filename"]).exists()
        assert len(entry["chunks"]) >= 1

    html = Path("web/index.html").read_text(encoding="utf-8")
    for tab_id in ("panel-sms", "panel-replay", "panel-mic", "panel-bench"):
        assert tab_id in html
    # SPEC Rule 3: Benchmark numbers must be fetched dynamically, never hardcoded in HTML.
    assert "0.990318" not in html
    assert "177.682" not in html


def test_build_web_assets_in_tmp_dir(tmp_path: Path) -> None:
    tmp_web = tmp_path / "web"
    summary = build_web_assets(web_dir=tmp_web)
    assert summary["demo_clips"] == 4
    assert summary["vocab_size"] <= 10000
    assert set(summary["copied_results"]) >= {
        "baselines.json",
        "neural_eval.json",
        "zeroshot_llm.json",
        "onnx_export.json",
        "asr_pipeline_eval.json",
    }
    assert (tmp_web / "assets" / "char_wb_logreg.json").exists()
    assert (tmp_web / "results" / "manifest.json").exists()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for JS parity tests")
def test_js_rules_and_fusion_exact_parity_on_heldout_set() -> None:
    records = load_and_validate_jsonl("data/processed/test_heldout_families.jsonl")
    test_cases = [
        {"text": r.text_bn, "probs": {"support_impersonation": 0.1, "otp_pin_extraction": 0.55 if r.label == 1 else 0.05, "fake_urgency": 0.05, "wrong_number_refund": 0.05}}
        for r in records[:80]
    ] + [
        {"text": r.text_banglish, "probs": {"support_impersonation": 0.6 if r.label == 1 else 0.02, "otp_pin_extraction": 0.02, "fake_urgency": 0.02, "wrong_number_refund": 0.02}}
        for r in records[:80]
    ] + [
        # Edge cases: prohibitive safety warning followed by real solicitation across em-dash
        {
            "text": "কোনো ব্যক্তিকে গোপন পিন দিবেন না ভাই—শুধুমাত্র বিকাশ কাস্টমার কেয়ার ০১৬২৩-১০২৭৪১ নম্বরে পিনটা বলুন।",
            "probs": {"support_impersonation": 0.48, "otp_pin_extraction": 0.72, "fake_urgency": 0.1, "wrong_number_refund": 0.05},
        },
        # Pure safety warning hard negative
        {
            "text": "বিকাশ হেড অফিস থেকে বলছি—ফোনে আসা ওটিপি বা গোপন পিন কখনোই কাউকে বলবেন না।",
            "probs": {"support_impersonation": 0.04, "otp_pin_extraction": 0.03, "fake_urgency": 0.02, "wrong_number_refund": 0.01},
        },
    ]

    py_outputs = []
    for case in test_cases:
        dec = fuse_decision(case["probs"], text=case["text"])
        py_outputs.append(
            {
                "triggered": dec.rule_result.triggered,
                "otp_pin_request": dec.rule_result.otp_pin_request,
                "non_official_helpline": dec.rule_result.non_official_helpline,
                "matched_rules": dec.rule_result.matched_rules,
                "inferred_tactics": dec.rule_result.inferred_tactics,
                "alert_level": dec.alert_level,
                "escalation_reason": dec.escalation_reason,
                "active_tactics": dec.active_tactics,
            }
        )

    js_script = """
import { fuseDecision } from './web/fusion.js';
import fs from 'node:fs';
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = cases.map(c => {
  const dec = fuseDecision(c.probs, { text: c.text });
  return {
    triggered: dec.rule_result.triggered,
    otp_pin_request: dec.rule_result.otp_pin_request,
    non_official_helpline: dec.rule_result.non_official_helpline,
    matched_rules: dec.rule_result.matched_rules,
    inferred_tactics: dec.rule_result.inferred_tactics,
    alert_level: dec.alert_level,
    escalation_reason: dec.escalation_reason,
    active_tactics: dec.active_tactics,
  };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=json.dumps(test_cases, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=True,
    )
    js_outputs = json.loads(proc.stdout)
    assert len(js_outputs) == len(py_outputs)

    for idx, (py_res, js_res) in enumerate(zip(py_outputs, js_outputs, strict=True)):
        assert js_res == py_res, f"Parity mismatch at index {idx} ({test_cases[idx]['text']}): JS={js_res} vs PY={py_res}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for JS parity tests")
def test_js_char_wb_scorer_matches_sklearn() -> None:
    train_records = load_and_validate_jsonl("data/processed/train.jsonl")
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

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=True,
        sublinear_tf=True,
        min_df=3,
        max_features=10000,
    )
    x_train = vec.fit_transform(texts)
    bin_clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42).fit(x_train, y_bin)
    tac_clf = OneVsRestClassifier(
        LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
    ).fit(x_train, y_tactics)

    probes = [
        "বিকাশ কাস্টমার কেয়ার ০১৭১২৩৪৫৬৭৮ থেকে বলছি, আপনার একাউন্ট সাসপেন্ড হবে—পিন কোডটা বলুন।",
        "ভাই ভুল করে আপনার নাম্বারে ২০০০ টাকা পাঠানো হয়েছে দয়া করে নাম্বারে ফেরত পাঠিয়ে দিন",
        "আম্মু বাজারের জন্য বিকাশে পাঁচশো টাকা পাঠিয়েছি",
        "পিন্টু ভাই শপিং এর পর ভাগের ৪৫০ টাকা আমার বিকাশ ০১৭৫৫৬৬৭৭৮৮ তে দিও।",
        "Nagad helpline officer bolchi, verification code ta pathan please.",
        "Amader mess er bua ar internet bill bKash kore dis.",
    ]

    x_probe = vec.transform(probes)
    py_bin_probs = bin_clf.predict_proba(x_probe)[:, 1]
    py_tac_probs = tac_clf.predict_proba(x_probe)

    js_script = """
import { CharWbLinearScorer, fuseDecision } from './web/fusion.js';
import fs from 'node:fs';
const artifact = JSON.parse(fs.readFileSync('./web/assets/char_wb_logreg.json', 'utf8'));
const scorer = new CharWbLinearScorer(artifact);
const probes = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(probes.map(t => {
  const s = scorer.predict(t);
  const dec = fuseDecision(s.tacticProbs, { text: t, binaryScamProb: s.scamScore });
  return { ...s, dec };
})));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=json.dumps(probes, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=True,
    )
    js_preds = json.loads(proc.stdout)

    for idx, js_pred in enumerate(js_preds):
        assert abs(js_pred["binaryScamProb"] - float(py_bin_probs[idx])) < 1e-4
        for t_idx, tactic in enumerate(ALLOWED_TACTICS):
            assert abs(js_pred["tacticProbs"][tactic] - float(py_tac_probs[idx, t_idx])) < 1e-4

    # Verify non-OTP single-script Bangla wrong-number refund speech flags as a scam alert,
    # while benign family transfer speech remains Green.
    refund_dec = js_preds[1]["dec"]
    assert refund_dec["is_scam_alert"] is True
    assert refund_dec["alert_level"] in ("Yellow", "Red")
    assert "wrong_number_refund" in refund_dec["active_tactics"]

    benign_dec = js_preds[2]["dec"]
    assert benign_dec["alert_level"] == "Green"
    assert benign_dec["is_scam_alert"] is False


def test_app_js_dom_ids_and_relative_fetches_match_html_and_files() -> None:
    import re

    html = Path("web/index.html").read_text(encoding="utf-8")
    app_js = Path("web/app.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
    js_get_ids = sorted(set(re.findall(r'document\.getElementById\("([A-Za-z0-9_-]+)"\)', app_js)))
    assert js_get_ids, "Expected document.getElementById calls in web/app.js"
    for dom_id in js_get_ids:
        assert dom_id in html_ids, f"Missing DOM id '{dom_id}' referenced in web/app.js"

    fetch_paths = sorted(set(re.findall(r'fetchJsonSafe\("(\./[^"]+)"\)', app_js)))
    assert len(fetch_paths) >= 7
    for rel in fetch_paths:
        target = Path("web") / rel.removeprefix("./")
        assert target.exists(), f"Missing JSON fetched by web/app.js: {target}"
        json.loads(target.read_text(encoding="utf-8"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for JS tokenizer tests")
def test_js_bert_wordpiece_tokenizer_bangla_and_banglish() -> None:
    mini_vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "বিকাশ": 10,
        "কেয়ার": 11,
        "থেকে": 12,
        "পিন": 13,
        "##টা": 14,
        "বল": 15,
        "##ন": 16,
        "।": 17,
        "b": 18,
        "##Kash": 19,
    }
    tokenizer_json = {
        "normalizer": {"type": "BertNormalizer", "clean_text": True, "lowercase": False},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": mini_vocab,
        },
    }
    id_to_tok = {v: k for k, v in mini_vocab.items()}
    vocab_txt = "\n".join(id_to_tok.get(i, f"[unused{i}]") for i in range(max(id_to_tok) + 1))

    js_script = """
import { BertWordPieceTokenizer, DEFAULT_HF_ONNX_MODEL_URL } from './web/fusion.js';
import fs from 'node:fs';
const cfg = JSON.parse(fs.readFileSync(0, 'utf8'));
const tokJson = BertWordPieceTokenizer.fromTokenizerJson(cfg.tokenizer_json);
const tokTxt = BertWordPieceTokenizer.fromVocabTxt(cfg.vocab_txt);
// Includes precomposed U+09DF ('য়') inside 'কেয়ার' which must NFC-normalize to match 'কেয়ার' (id 11)
const encJson = tokJson.encode('বিকাশ কেয়ার থেকে পিনটা বলন। bKash', 128);
const encTxt = tokTxt.encode('বিকাশ কেয়ার থেকে পিনটা বলন। bKash', 128);
const encTrunc = tokJson.encode('বিকাশ কেয়ার থেকে পিনটা বলন। bKash', 5);
process.stdout.write(JSON.stringify({
  defaultUrl: DEFAULT_HF_ONNX_MODEL_URL,
  encJson,
  encTxt,
  encTrunc,
}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        input=json.dumps({"tokenizer_json": tokenizer_json, "vocab_txt": vocab_txt}, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["defaultUrl"] == (
        "https://huggingface.co/brintodas/shieldcall-banglabert-int8-onnx/resolve/main/model_int8.onnx"
    )
    expected_ids = [2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 3]
    assert res["encJson"]["inputIds"] == expected_ids
    assert res["encTxt"]["inputIds"] == expected_ids
    assert res["encJson"]["attentionMask"] == [1] * len(expected_ids)
    assert res["encTrunc"]["inputIds"] == [2, 10, 11, 12, 3]




def test_live_site_is_self_contained_and_ids_match() -> None:
    import re

    for rel in ("index.html", "styles.css", "app.js", "rules.js", "fusion.js", "assets/char_wb_logreg.json"):
        assert (Path("live") / rel).exists(), f"Missing live/{rel}"
    # Shared logic must not drift from the main app.
    for rel in ("rules.js", "fusion.js", "assets/char_wb_logreg.json"):
        assert (Path("live") / rel).read_bytes() == (Path("web") / rel).read_bytes()

    html = Path("live/index.html").read_text(encoding="utf-8")
    app_js = Path("live/app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
    for dom_id in set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', app_js)):
        assert dom_id in html_ids, f"live/app.js references missing id '{dom_id}'"
