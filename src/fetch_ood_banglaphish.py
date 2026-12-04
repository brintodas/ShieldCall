"""Download and normalize Xrenes/BanglaPhish-2026 test split into ShieldCall BD JSONL schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from src.schema import SampleRecord, load_and_validate_jsonl, validate_record

BANGLAPHISH_TEST_URL = (
    "https://raw.githubusercontent.com/Xrenes/BanglaPhish-2026/main/data/splits/test.jsonl"
)
BANGLAPHISH_TEST_SHA256 = "3027127d303c5cafe80288dc173aa952343dd4671d024f508740e3279a067c78"

_BN_DIGIT_TRANSLATION = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

_CONSONANTS: dict[str, str] = {
    "ক": "k",
    "খ": "kh",
    "গ": "g",
    "ঘ": "gh",
    "ঙ": "ng",
    "চ": "ch",
    "ছ": "chh",
    "জ": "j",
    "ঝ": "jh",
    "ঞ": "n",
    "ট": "t",
    "ঠ": "th",
    "ড": "d",
    "ঢ": "dh",
    "ণ": "n",
    "ত": "t",
    "থ": "th",
    "দ": "d",
    "ধ": "dh",
    "ন": "n",
    "প": "p",
    "ফ": "f",
    "ব": "b",
    "ভ": "bh",
    "ম": "m",
    "য": "j",
    "র": "r",
    "ল": "l",
    "শ": "sh",
    "ষ": "sh",
    "স": "s",
    "হ": "h",
    "ড়": "r",
    "ঢ়": "rh",
    "য়": "y",
    "ৎ": "t",
}

_INDEPENDENT_VOWELS: dict[str, str] = {
    "অ": "o",
    "আ": "a",
    "ই": "i",
    "ঈ": "i",
    "উ": "u",
    "ঊ": "u",
    "ঋ": "ri",
    "এ": "e",
    "ঐ": "oi",
    "ও": "o",
    "ঔ": "ou",
}

_MATRAS: dict[str, str] = {
    "া": "a",
    "ি": "i",
    "ী": "i",
    "ু": "u",
    "ূ": "u",
    "ৃ": "ri",
    "ে": "e",
    "ৈ": "oi",
    "ো": "o",
    "ৌ": "ou",
}

_MODIFIERS: dict[str, str] = {
    "ং": "ng",
    "ঃ": "h",
    "ঁ": "",
    "।": ".",
}


def transliterate_bn_to_banglish(text: str) -> str:
    """Deterministically transliterate Bengali Unicode text to readable romanized Banglish."""
    nfc = unicodedata.normalize("NFC", text).translate(_BN_DIGIT_TRANSLATION)
    out: list[str] = []
    i = 0
    length = len(nfc)

    while i < length:
        ch = nfc[i]
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            nxt = nfc[i + 1] if i + 1 < length else ""
            if nxt == "্":
                i += 2
                continue
            if nxt in _MATRAS:
                out.append(_MATRAS[nxt])
                i += 2
                continue
            # Inherent vowel 'o' when followed by another Bengali letter inside a word
            if nxt in _CONSONANTS or nxt in _MODIFIERS:
                out.append("o")
            i += 1
            continue
        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue
        if ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
            continue
        if ch in _MODIFIERS:
            out.append(_MODIFIERS[ch])
            i += 1
            continue
        if ch == "্":
            i += 1
            continue
        out.append(ch)
        i += 1

    cleaned = re.sub(r"\s+", " ", "".join(out)).strip()
    return cleaned or "banglaphish_sample"


def _infer_ood_tactics(row: dict[str, Any], text_bn: str, label: int) -> list[str]:
    if label == 0:
        return []

    meta = " ".join(
        str(row.get(k, "") or "")
        for k in ("domain", "subcategory", "attack_goal", "persuasion_tactic", "requested_sensitive_data")
    ).lower()
    bn_lower = text_bn.lower()
    tactics: list[str] = []

    if any(k in meta for k in ("authority", "impersonation", "brand", "support", "bank", "bkash", "nagad", "rocket", "government")):
        tactics.append("support_impersonation")
    if any(k in meta or k in bn_lower for k in ("otp", "pin", "credential", "ওটিপি", "পিন", "কোড", "পাসওয়ার্ড", "তথ্য")):
        tactics.append("otp_pin_extraction")
    if any(k in meta or k in bn_lower for k in ("urgency", "fear", "deadline", "urgent", "এখনই", "জরুরি", "বন্ধ", "ব্লক")):
        tactics.append("fake_urgency")
    if any(k in meta or k in bn_lower for k in ("refund", "wrong", "রিফান্ড", "ভুল", "ফেরত")):
        tactics.append("wrong_number_refund")

    if not tactics:
        tactics.append("support_impersonation")
    return tactics


def normalize_banglaphish_record(row: dict[str, Any], idx: int) -> SampleRecord:
    """Convert one raw BanglaPhish-2026 JSON object into a validated ShieldCall BD SampleRecord."""
    sample_id = str(row.get("sample_id") or row.get("id") or f"bp2026_{idx:05d}").strip()
    text_bn = unicodedata.normalize("NFC", str(row.get("text_bn") or row.get("text") or "")).strip()
    if not text_bn:
        raise ValueError(f"BanglaPhish row {idx} ({sample_id}) has empty text_bn.")

    raw_label = row.get("label_binary")
    if raw_label is None:
        raw_str = str(row.get("label", "")).strip().lower()
        if raw_str in ("scam", "1", "phishing"):
            label = 1
        elif raw_str in ("legitimate", "0", "benign"):
            label = 0
        else:
            raise ValueError(f"BanglaPhish row {idx} ({sample_id}) has unrecognized label {row.get('label')!r}.")
    else:
        label = int(raw_label)

    domain_id = str(row.get("domain_id") or "D00").strip().lower()
    family_id = f"bp2026_{domain_id}_{'scam' if label == 1 else 'legit'}"

    source_type = str(row.get("source_type") or "").strip().lower()
    channel = "call_chunk" if any(tok in source_type for tok in ("voice", "call", "audio")) else "sms"

    text_banglish = transliterate_bn_to_banglish(text_bn)
    tactics = _infer_ood_tactics(row, text_bn, label)

    return validate_record(
        {
            "id": f"bp2026_{sample_id}",
            "text_bn": text_bn,
            "text_banglish": text_banglish,
            "label": label,
            "tactics": tactics,
            "family_id": family_id,
            "channel": channel,
            "reviewed_by_native": False,
        }
    )


def fetch_and_normalize_banglaphish(
    *,
    source_url: str = BANGLAPHISH_TEST_URL,
    source_file: str | Path | None = None,
    output_path: str | Path = "data/raw/banglaphish_ood.jsonl",
    expected_sha256: str | None = BANGLAPHISH_TEST_SHA256,
) -> dict[str, Any]:
    """Fetch (or read locally), verify SHA-256, normalize, and write BanglaPhish-2026 OOD JSONL."""
    if source_file is not None:
        raw_bytes = Path(source_file).read_bytes()
    else:
        resp = requests.get(source_url, timeout=30)
        resp.raise_for_status()
        raw_bytes = resp.content

    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for BanglaPhish-2026 test split: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )

    raw_text = raw_bytes.decode("utf-8")
    normalized_records: list[SampleRecord] = []
    for idx, line in enumerate(raw_text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        normalized_records.append(normalize_banglaphish_record(payload, idx))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        for rec in normalized_records:
            handle.write(rec.model_dump_json() + "\n")

    validated = load_and_validate_jsonl(out_file)
    label_counts = Counter(r.label for r in validated)
    family_counts = len({r.family_id for r in validated})
    return {
        "output_path": str(out_file),
        "sha256": actual_sha256,
        "total_rows": len(validated),
        "scam_rows": label_counts[1],
        "benign_rows": label_counts[0],
        "families": family_counts,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and normalize Xrenes/BanglaPhish-2026 test split for ShieldCall BD OOD evaluation."
    )
    parser.add_argument("--source-url", default=BANGLAPHISH_TEST_URL)
    parser.add_argument("--source-file", default=None, help="Optional local JSONL file instead of downloading.")
    parser.add_argument("--output", default="data/raw/banglaphish_ood.jsonl")
    parser.add_argument("--no-verify-sha256", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    expected_hash = None if (args.no_verify_sha256 or args.source_file) else BANGLAPHISH_TEST_SHA256
    summary = fetch_and_normalize_banglaphish(
        source_url=args.source_url,
        source_file=args.source_file,
        output_path=args.output,
        expected_sha256=expected_hash,
    )
    print(
        f"SAVED {summary['output_path']}: rows={summary['total_rows']}, "
        f"scam={summary['scam_rows']}, benign={summary['benign_rows']}, "
        f"families={summary['families']}, sha256={summary['sha256']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
