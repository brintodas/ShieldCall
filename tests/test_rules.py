"""Unit tests for src/rules.py deterministic scam rules and benign hard negatives."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rules import OFFICIAL_HELPLINES, evaluate_rules
from src.schema import load_and_validate_jsonl


@pytest.mark.parametrize(
    "text",
    [
        "হ্যালো স্যার, আপনার ফোনে আসা ওটিপি কোডটা বলেন।",
        "বিকাশ একাউন্ট চালু রাখতে আপনার পিন নাম্বারটা দিন।",
        "মেসেজে যে ৬ ডিজিটের কোড গেছে, কোডটা বলেন প্লিজ।",
        "অ্যাকাউন্ট ভেরিফাই করতে ভেরিফিকেশন কোড পাঠান।",
        "Sir apnar phone e asha OTP ta bolen please.",
        "Reward pete apnar bKash PIN number ta din ekhoni.",
        "Apnar Nagad verification code ta share koren.",
        "Message e koto code geche, code ta bolen.",
        # Deceptive safety-warning + solicitation hybrid must STILL trigger
        "কাউকে পিন বলবেন না, শুধু আমাদের ভেরিফিকেশন অফিসারকে পিনটা বলুন।",
        "Kauke OTP diben na, just amader official system e OTP ta pathan.",
    ],
)
def test_otp_pin_request_hits(text: str) -> None:
    res = evaluate_rules(text)
    assert res.triggered is True
    assert res.otp_pin_request is True
    assert "otp_pin_request" in res.matched_rules
    assert "otp_pin_extraction" in res.inferred_tactics
    assert len(res.matched_spans) >= 2


@pytest.mark.parametrize(
    "text",
    [
        "বিকাশ কাস্টমার কেয়ারের অফিসিয়াল নাম্বার ০১৭১২৩৪৫৬৭৮ এ কল করুন।",
        "নগদ হেড অফিস থেকে বলছি, আপনার একাউন্ট ব্লক হয়ে যাবে, হটলাইন ০১৮৪৪৯৮৭৬৫৪ এ যোগাযোগ করুন।",
        "রকেট ভেরিফিকেশন টিম +৮৮০১৯২২৩৩৪৪৫৫ নাম্বারে কথা বলুন, ১৬২১৬ এখন বন্ধ।",
        "bKash customer care er new official number 01755112233 te call korun.",
        "Nagad support center +8801811223344 e jogajog korun, apnar account block hoye jabe.",
        "Rocket helpline 01677-889900 te ekhoni call den.",
    ],
)
def test_non_official_helpline_hits(text: str) -> None:
    res = evaluate_rules(text)
    assert res.triggered is True
    assert res.non_official_helpline is True
    assert "non_official_helpline" in res.matched_rules
    assert "support_impersonation" in res.inferred_tactics


def test_combined_dual_rule_hit_with_parallel_fields() -> None:
    res = evaluate_rules(
        text_bn="বিকাশ অফিসিয়াল সাপোর্ট ০১৭৮৮১১১২২৩ থেকে বলছি, আপনার ওটিপি টা বলেন।",
        text_banglish="bKash official support 01788111223 theke bolchi, apnar OTP ta bolen.",
    )
    assert res.triggered is True
    assert res.otp_pin_request is True
    assert res.non_official_helpline is True
    assert set(res.matched_rules) == {"otp_pin_request", "non_official_helpline"}
    assert set(res.inferred_tactics) == {"otp_pin_extraction", "support_impersonation"}


@pytest.mark.parametrize(
    "text",
    [
        # Benign family bKash / Nagad / Rocket transfers with personal 01X numbers
        "আম্মু আমার বিকাশ নাম্বার ০১৭১২৩৪৫৬৭৮ এ ২০০০ টাকা পাঠাও, কলেজের ফরম ফিলাপ করব।",
        "Ammu amar bKash number 01712345678 e 2000 taka pathao, college er form fillup korte hobe.",
        "আব্বু আমার পার্সোনাল নগদ ০১৮১২৩৪৫৬৭৮ এ ১৫০০ টাকা সেন্ড মানি কইরেন।",
        "বাড়িওয়ালা চাচা, বাসা ভাড়া ৮৫০০ টাকা আপনার রকেট ০১৯১১২২৩৩৪৪ নাম্বারে পাঠিয়ে দিয়েছি।",
        "আপু জরুরি ১০০ টাকা ফ্লেক্সিলোড দাও তো ০১৬৮৮৭৭৬৬৫৫ নাম্বারে, ডাক্তারকে কল দিব।",
        "Dosto amar bKash 01311223344 e 700 taka patha, porer mashe diye dibo.",
        # Benign delivery rider & merchant payments
        "স্যার পার্সেল নিয়ে নিচে আছি, ৬৫০ টাকা আমার বিকাশ ০১৮২৩৪৫৬৭৮৯ এ দিয়ে দেন।",
        "Bhai pharmacy er bKash merchant 01798765432 te 420 taka payment kore diyen.",
        # Official helplines must NOT be flagged
        f"বিকাশ কাস্টমার কেয়ার {OFFICIAL_HELPLINES['bkash']} নম্বরে কল করুন।",
        f"Nagad helpline {OFFICIAL_HELPLINES['nagad']} ba Rocket {OFFICIAL_HELPLINES['rocket']} e kotha bolun.",
        # Anti-fraud safety warnings must NOT trigger OTP/PIN rule
        "সতর্কতা: আপনার বিকাশ পিন বা ওটিপি কখনো কাউকে বলবেন না, এমনকি কাস্টমার কেয়ারকেও না।",
        "আপু, কুমিল্লা থেকে বলছি—ফোনে কেউ যদি বিকাশ পিন বা ভেরিফিকেশন কোড জানতে চায়, কখনোই দিবেন না।",
        "Never share your bKash PIN or OTP with anyone, including customer care.",
        "Dada phone e keu jodi PIN ba verification code jante chay, kokhonoi diben na.",
        # Banglish lexical traps ('pin' inside Pintu/pink/shopping)
        "Pintu bhai shopping er por pink shirt er 450 taka amar bKash 01755667788 te dio.",
        "পিন্টু ভাই শপিং বিল ৫০০ টাকা বিকাশে দিলাম।",
    ],
)
def test_benign_transfers_and_hard_negatives_do_not_trigger(text: str) -> None:
    res = evaluate_rules(text)
    assert res.triggered is False, f"Unexpected false positive on: {text!r} -> {res}"
    assert res.matched_rules == []


def test_seed_benign_corpus_has_zero_false_positives() -> None:
    records = load_and_validate_jsonl(Path("data/raw/seed_examples.jsonl"))
    benign_records = [r for r in records if r.label == 0]
    assert len(benign_records) == 20

    false_positives = []
    for rec in benign_records:
        res = evaluate_rules(text_bn=rec.text_bn, text_banglish=rec.text_banglish)
        if res.triggered:
            false_positives.append((rec.id, res))

    assert false_positives == []
