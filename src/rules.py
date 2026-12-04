"""Deterministic high-precision red-flag rules for ShieldCall BD."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

OFFICIAL_HELPLINES: dict[str, str] = {
    "bkash": "16247",
    "nagad": "16167",
    "rocket": "16216",
    "upay": "16268",
}

_BENGALI_DIGIT_TRANSLATION = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_CLAUSE_SPLIT_RE = re.compile(r"(?:[।.!?;,\n—–]+|\b(?:but|just)\b|(?:কিন্তু|তবে|শুধু))", re.IGNORECASE)

# --- Rule 1: Explicit OTP / PIN / verification-code extraction ---
_CREDENTIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bangla script terms (NFC-normalized)
    re.compile(r"ও\.?\s*টি\.?\s*পি(?:\s*(?:কোড|নাম্বার|নম্বর)?\s*(?:টা|টি)?)?"),
    re.compile(r"পিন(?:\s*(?:কোড|নাম্বার|নম্বর)?\s*(?:টা|টি)?)?"),
    re.compile(r"(?:ভেরিফিকেশন|সিকিউরিটি|গোপন|কনফার্মেশন)\s*(?:কোড|পিন|নাম্বার|নম্বর)(?:টা|টি)?"),
    re.compile(r"(?:4|5|6)\s*(?:সংখ্যার|ডিজিটের|ডিজিট)\s*(?:একটা\s*)?(?:কোড|পিন|নাম্বার|নম্বর)(?:টা|টি)?"),
    re.compile(r"(?<!প্রমো\s)(?<!পোস্ট\s)(?<!পোস্টাল\s)কোড(?:টা|টি)"),
    # Banglish / English terms (strict word boundaries to prevent substring false hits)
    re.compile(
        r"\b(?:o\.?\s*t\.?\s*p|pin)(?:\s*(?:code|number|num|no)?\s*(?:ta|ti))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:verification|security|confirmation|secret)\s+(?:code|pin|number)(?:\s*(?:ta|ti))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:4|5|6)\s*[-\s]?(?:digit(?:er)?|songkhar)\s*(?:code|pin|number)(?:\s*(?:ta|ti))?\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!promo\s)(?<!postal\s)(?<!zip\s)\bcode\s*(?:ta|ti)\b", re.IGNORECASE),
)

_SOLICITATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bangla solicitation verbs & phrasing
    re.compile(
        r"(?:বলেন|বলুন|বলো|বল(?=$|[\s।.,!?;:—–-])|দেন|দিন|দাও|পাঠান|পাঠাও|জানান|জানাও|দেখান|দেখাও|"
        r"শেয়ার\s*কর\S*|কনফার্ম\s*কর\S*|টাইপ\s*কর\S*|ভেরিফাই\s*কর\S*|"
        r"রিপ্লাই\s*(?:দিন|দেন|কর\S*)|লিখে\s*(?:পাঠান|দেন|দিন))"
    ),
    re.compile(r"(?:কত|কী|কি)\s*(?:গেছে|আসছে|এসেছে)"),
    # Banglish / English solicitation verbs & phrasing
    re.compile(
        r"\b(?:bolen|bolun|bolo|den|din|dao|pathan|pathao|janan|janao|"
        r"share\s*kor\w*|confirm\s*kor\w*|type\s*kor\w*|verify\s*kor\w*|"
        r"reply\s*(?:den|din|kor\w*)|likhe\s*(?:pathan|den|din)|"
        r"send\s*(?:koren|korun|kor|me)|tell\s+me|give\s+(?:me|your)|"
        r"share\s+your|enter\s+your|provide\s+your)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:koto|ki)\s*(?:geche|ashche|esheche)\b", re.IGNORECASE),
)

_PROHIBITIVE_WARNING_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bangla safety warnings ("কাউকে বলবেন না", "কখনো শেয়ার করবেন না")
    re.compile(r"(?:কাউকে|কারো\s*(?:কাছে|সাথে)|কখনো|কখনও)"),
    re.compile(
        r"(?:বলবেন|দিবেন|দেবেন|পাঠাবেন|শেয়ার\s*করবেন|জানাবেন|বলবা|দিবা|পাঠাবা|শেয়ার\s*করবা)\s*না"
    ),
    # Banglish / English safety warnings ("never share", "kauke bolben na", "don't tell")
    re.compile(
        r"\b(?:never|do\s+not|don't|dont|kakhono|kokhono|kauke|karo\s*(?:sathe|kache))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bolben|diben|deben|pathaben|share\s*korben|janaben|bolba|diba|pathaba)\s+na\b",
        re.IGNORECASE,
    ),
)

# --- Rule 2: Official MFS impersonation paired with personal 01X mobile number ---
_PERSONAL_BD_MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+?880|880|0)1[3-9]\d{2}(?:[-\s]?\d{3}[-\s]?\d{3}|[-\s]?\d{6})(?!\d)"
)

_MFS_DOMAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:বিকাশ|নগদ|রকেট|উপায়|মোবাইল\s*ব্যাংকিং|হেল্পলাইন|হেল্প\s*লাইন|কাস্টমার\s*(?:কেয়ার|সার্ভিস|সাপোর্ট))"),
    re.compile(
        r"\b(?:bkash|bKash|nagad|rocket|upay|mfs|helpline|help\s*line|customer\s*(?:care|service|support))\b",
        re.IGNORECASE,
    ),
)

_IMPERSONATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bangla authority / support / account-freeze impersonation cues
    re.compile(
        r"(?:কাস্টমার\s*(?:কেয়ার|সার্ভিস|সাপোর্ট)|হেল্পলাইন|হেল্প\s*লাইন|হটলাইন|"
        r"হেড\s*অফিস|অফিস\s*থেকে|অফিসিয়াল|ভেরিফিকেশন\s*(?:অফিসার|ডিপার্টমেন্ট|টিম|সেন্টার|নাম্বার|নম্বর|লাইন)|"
        r"প্রতিনিধি|সাপোর্ট\s*(?:টিম|সেন্টার|নাম্বার|নম্বর)|"
        r"(?:একাউন্ট|অ্যাকাউন্ট)\s*(?:ব্লক|বন্ধ|সাসপেন্ড|ফ্রিজ|লক))"
    ),
    # Banglish / English impersonation cues
    re.compile(
        r"\b(?:customer\s*(?:care|service|support)|helpline|help\s*line|hotline|"
        r"head\s*office|(?:bkash|nagad|rocket|upay)\s*office|"
        r"official\s*(?:number|support|agent|officer|helpline)|"
        r"verification\s*(?:officer|department|team|center|number|line)|"
        r"support\s*(?:team|center|number)|"
        r"account\s*(?:block|blocked|freeze|frozen|suspend|suspended|lock|locked|bondho))\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class RuleResult:
    """Structured output of the deterministic ShieldCall BD rule layer."""

    triggered: bool
    otp_pin_request: bool
    non_official_helpline: bool
    matched_rules: list[str]
    inferred_tactics: list[str]
    matched_spans: list[str]


def normalize_digits(text: str) -> str:
    """Normalize Unicode to NFC, convert Bengali digits to ASCII, and collapse whitespace."""
    nfc = unicodedata.normalize("NFC", text)
    ascii_digits = nfc.translate(_BENGALI_DIGIT_TRANSLATION)
    return re.sub(r"\s+", " ", ascii_digits).strip()


def _is_prohibitive_warning_clause(clause: str) -> bool:
    """Return True if a clause warns the user *not* to share a PIN/OTP."""
    return any(pattern.search(clause) for pattern in _PROHIBITIVE_WARNING_PATTERNS)


def detect_otp_pin_request(text: str) -> tuple[bool, list[str]]:
    """Detect explicit OTP/PIN/verification-code solicitation in Bangla or Banglish."""
    normalized = normalize_digits(text)
    if not normalized:
        return False, []

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized) if c.strip()]
    matched_spans: list[str] = []

    for clause in clauses:
        if _is_prohibitive_warning_clause(clause):
            continue

        cred_hits = [m.group(0) for pat in _CREDENTIAL_PATTERNS if (m := pat.search(clause))]
        solic_hits = [m.group(0) for pat in _SOLICITATION_PATTERNS if (m := pat.search(clause))]

        if cred_hits and solic_hits:
            matched_spans.extend(cred_hits)
            matched_spans.extend(solic_hits)

    # Fallback: handle cases where credential and solicitation span adjacent non-warning clauses
    if not matched_spans:
        active_clauses = [c for c in clauses if not _is_prohibitive_warning_clause(c)]
        joined_active = " ".join(active_clauses)
        if joined_active:
            cred_hits = [m.group(0) for pat in _CREDENTIAL_PATTERNS if (m := pat.search(joined_active))]
            solic_hits = [m.group(0) for pat in _SOLICITATION_PATTERNS if (m := pat.search(joined_active))]
            if cred_hits and solic_hits:
                matched_spans.extend(cred_hits)
                matched_spans.extend(solic_hits)

    unique_spans = list(dict.fromkeys(matched_spans))
    return bool(unique_spans), unique_spans


def detect_non_official_helpline(text: str) -> tuple[bool, list[str]]:
    """Detect MFS/support impersonation paired with a personal 01X mobile number."""
    normalized = normalize_digits(text)
    if not normalized:
        return False, []

    mobile_matches = [m.group(0) for m in _PERSONAL_BD_MOBILE_RE.finditer(normalized)]
    if not mobile_matches:
        return False, []

    mfs_hits = [m.group(0) for pat in _MFS_DOMAIN_PATTERNS if (m := pat.search(normalized))]
    impersonation_hits = [m.group(0) for pat in _IMPERSONATION_PATTERNS if (m := pat.search(normalized))]

    if not (mfs_hits and impersonation_hits):
        return False, []

    unique_spans = list(dict.fromkeys([*impersonation_hits, *mobile_matches]))
    return True, unique_spans


def evaluate_rules(
    text: str = "",
    *,
    text_bn: str = "",
    text_banglish: str = "",
) -> RuleResult:
    """Run all deterministic red-flag rules across Bangla and Banglish text inputs."""
    combined_parts = [part.strip() for part in (text, text_bn, text_banglish) if part and part.strip()]
    if not combined_parts:
        return RuleResult(
            triggered=False,
            otp_pin_request=False,
            non_official_helpline=False,
            matched_rules=[],
            inferred_tactics=[],
            matched_spans=[],
        )

    # Evaluate each non-empty variant independently and across combined text for mixed messages.
    candidates = list(dict.fromkeys([*combined_parts, " . ".join(combined_parts)]))

    otp_hit = False
    otp_spans: list[str] = []
    helpline_hit = False
    helpline_spans: list[str] = []

    for candidate in candidates:
        hit_otp, spans_otp = detect_otp_pin_request(candidate)
        if hit_otp:
            otp_hit = True
            otp_spans.extend(spans_otp)

        hit_help, spans_help = detect_non_official_helpline(candidate)
        if hit_help:
            helpline_hit = True
            helpline_spans.extend(spans_help)

    matched_rules: list[str] = []
    inferred_tactics: list[str] = []
    if otp_hit:
        matched_rules.append("otp_pin_request")
        inferred_tactics.append("otp_pin_extraction")
    if helpline_hit:
        matched_rules.append("non_official_helpline")
        inferred_tactics.append("support_impersonation")

    all_spans = list(dict.fromkeys([*otp_spans, *helpline_spans]))
    return RuleResult(
        triggered=bool(matched_rules),
        otp_pin_request=otp_hit,
        non_official_helpline=helpline_hit,
        matched_rules=matched_rules,
        inferred_tactics=inferred_tactics,
        matched_spans=all_spans,
    )
