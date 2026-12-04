"""Strict JSONL schema validation for ShieldCall BD datasets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

ALLOWED_TACTICS: tuple[str, ...] = (
    "support_impersonation",
    "otp_pin_extraction",
    "fake_urgency",
    "wrong_number_refund",
)
ALLOWED_CHANNELS: tuple[str, ...] = ("call_chunk", "sms")

TacticLiteral = Literal[
    "support_impersonation",
    "otp_pin_extraction",
    "fake_urgency",
    "wrong_number_refund",
]
ChannelLiteral = Literal["call_chunk", "sms"]

_BENGALI_UNICODE_RE = re.compile(r"[\u0980-\u09FF]")


class SchemaValidationError(ValueError):
    """Raised when a ShieldCall BD record or JSONL dataset fails schema validation."""


class SampleRecord(BaseModel):
    """Validated ShieldCall BD text sample record."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictStr
    text_bn: StrictStr
    text_banglish: StrictStr
    label: Literal[0, 1]
    tactics: list[TacticLiteral]
    family_id: StrictStr
    channel: ChannelLiteral
    reviewed_by_native: StrictBool

    @field_validator("id", "family_id", "text_banglish")
    @classmethod
    def _must_be_non_empty(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"Field '{info.field_name}' must be a non-empty string.")
        return value

    @field_validator("text_bn")
    @classmethod
    def _validate_text_bn_script(cls, value: str) -> str:
        # Empty string is permitted only for pure-Banglish samples (checked at model level).
        if value != "" and not value.strip():
            raise ValueError("Field 'text_bn' cannot be whitespace-only.")
        if value.strip() and not _BENGALI_UNICODE_RE.search(value):
            raise ValueError(
                "Non-empty 'text_bn' must contain at least one Bengali Unicode character (U+0980..U+09FF)."
            )
        return value

    @field_validator("label", mode="before")
    @classmethod
    def _reject_bool_label(cls, value: Any) -> Any:
        # In Python, bool subclasses int (True == 1, False == 0); reject booleans explicitly.
        if isinstance(value, bool):
            raise ValueError("Field 'label' must be integer 0 or 1, not a boolean.")
        return value

    @field_validator("tactics")
    @classmethod
    def _no_duplicate_tactics(cls, value: list[TacticLiteral]) -> list[TacticLiteral]:
        if len(set(value)) != len(value):
            raise ValueError("Field 'tactics' must not contain duplicate entries.")
        return value

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> SampleRecord:
        if self.text_bn == "" and not self.text_banglish.strip():
            raise ValueError("'text_bn' can be empty only when 'text_banglish' is non-empty.")

        if self.label == 0 and self.tactics:
            raise ValueError("Benign records (label=0) must have an empty 'tactics' list [].")

        if self.label == 1 and not self.tactics:
            raise ValueError("Scam records (label=1) must specify at least one tactic.")

        return self


def validate_record(record: dict[str, Any]) -> SampleRecord:
    """Validate a single dictionary against the ShieldCall BD SampleRecord schema."""
    if not isinstance(record, dict):
        raise SchemaValidationError(f"Expected a JSON object/dict, got {type(record).__name__}.")
    try:
        return SampleRecord.model_validate(record)
    except ValidationError as exc:
        raise SchemaValidationError(str(exc)) from exc


def load_and_validate_jsonl(path: str | Path) -> list[SampleRecord]:
    """Load a UTF-8 JSONL file, validating every record, unique IDs, and family label consistency."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    records: list[SampleRecord] = []
    seen_ids: set[str] = set()
    family_labels: dict[str, int] = {}

    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise SchemaValidationError(f"{file_path}:{line_num}: blank lines are not allowed in JSONL.")
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(f"{file_path}:{line_num}: invalid JSON: {exc}") from exc

            try:
                record = validate_record(payload)
            except SchemaValidationError as exc:
                raise SchemaValidationError(f"{file_path}:{line_num}: {exc}") from exc

            if record.id in seen_ids:
                raise SchemaValidationError(f"{file_path}:{line_num}: duplicate id '{record.id}'.")
            seen_ids.add(record.id)

            expected_label = family_labels.get(record.family_id)
            if expected_label is not None and expected_label != record.label:
                raise SchemaValidationError(
                    f"{file_path}:{line_num}: family_id '{record.family_id}' mixes label "
                    f"{expected_label} and {record.label}."
                )
            family_labels[record.family_id] = record.label
            records.append(record)

    if not records:
        raise SchemaValidationError(f"{file_path}: dataset is empty.")

    return records


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate one or more ShieldCall BD JSONL files against src/schema.py."
    )
    parser.add_argument("paths", nargs="+", help="Path(s) to JSONL files to validate.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    for raw_path in args.paths:
        records = load_and_validate_jsonl(raw_path)
        scam_count = sum(1 for r in records if r.label == 1)
        benign_count = len(records) - scam_count
        family_count = len({r.family_id for r in records})
        native_reviewed_count = sum(1 for r in records if r.reviewed_by_native)
        print(
            f"VALID {raw_path}: rows={len(records)}, scam={scam_count}, "
            f"benign={benign_count}, families={family_count}, "
            f"reviewed_by_native={native_reviewed_count}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
