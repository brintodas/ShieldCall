"""Shared Bangla & Banglish text-view extraction and normalization utilities."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal, Sequence

from src.rules import normalize_digits
from src.schema import SampleRecord

TextView = Literal["bangla_only", "banglish_only", "combined"]
BanglishNormMode = Literal["raw", "canonical"]

TEXT_VIEWS: tuple[TextView, ...] = ("bangla_only", "banglish_only", "combined")
BANGLISH_NORM_MODES: tuple[BanglishNormMode, ...] = ("raw", "canonical")

_REPEATED_CHAR_RE = re.compile(r"([a-z])\1{2,}")

# Canonicalize common romanized Banglish spelling variants without altering semantic tokens.
_BANGLISH_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:b-?kash|bikash|bksh|bekash)\b"), "bkash"),
    (re.compile(r"\b(?:nogod|nagod)\b"), "nagad"),
    (re.compile(r"\broket\b"), "rocket"),
    (re.compile(r"\b(?:acount|accnt|acnt|accaunt)\b"), "account"),
    (re.compile(r"\b(?:nmbr|numbr|namber|nambar)\b"), "number"),
    (re.compile(r"\b(?:ekshuni|ekhuni|akhoni|ekhani)\b"), "ekhoni"),
    (re.compile(r"\b(?:plz|pls|plzz)\b"), "please"),
    (re.compile(r"\b(?:tka|tk)\b"), "taka"),
    (re.compile(r"\b(?:msz|msg)\b"), "message"),
    (re.compile(r"\b(?:phn|fne)\b"), "phone"),
    (re.compile(r"\b(?:kno|konow)\b"), "kono"),
    (re.compile(r"\b(?:korun|koren|korben)\b"), "koren"),
)


def normalize_banglish(text: str, mode: BanglishNormMode = "raw") -> str:
    """Normalize romanized Banglish text in 'raw' (NFC + whitespace) or 'canonical' mode."""
    if mode not in BANGLISH_NORM_MODES:
        raise ValueError(f"Unsupported banglish normalization mode: {mode!r}")

    nfc = unicodedata.normalize("NFC", text)
    collapsed = re.sub(r"\s+", " ", nfc).strip()
    if mode == "raw":
        return collapsed

    ascii_digits = normalize_digits(collapsed).lower()
    deduped = _REPEATED_CHAR_RE.sub(r"\1\1", ascii_digits)
    canonical = deduped
    for pattern, replacement in _BANGLISH_REPLACEMENTS:
        canonical = pattern.sub(replacement, canonical)
    return re.sub(r"\s+", " ", canonical).strip()


def extract_record_text(
    record: SampleRecord,
    view: TextView = "combined",
    banglish_norm: BanglishNormMode = "raw",
) -> str:
    """Extract the requested text view ('bangla_only', 'banglish_only', 'combined')."""
    if view not in TEXT_VIEWS:
        raise ValueError(f"Unsupported text view: {view!r}. Expected one of {TEXT_VIEWS}.")

    text_bn = unicodedata.normalize("NFC", record.text_bn).strip()
    text_banglish = normalize_banglish(record.text_banglish, mode=banglish_norm)

    if view == "bangla_only":
        return text_bn
    if view == "banglish_only":
        return text_banglish
    if text_bn and text_banglish:
        return f"{text_bn} | {text_banglish}"
    return text_bn or text_banglish


def filter_records_for_view(
    records: Sequence[SampleRecord],
    view: TextView,
) -> tuple[list[SampleRecord], int]:
    """Filter records that lack text for the selected view (e.g. pure-Banglish rows on bangla_only)."""
    if view != "bangla_only":
        return list(records), 0

    filtered = [rec for rec in records if rec.text_bn.strip()]
    skipped = len(records) - len(filtered)
    return filtered, skipped
