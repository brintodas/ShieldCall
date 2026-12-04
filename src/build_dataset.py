"""Build the full ~1,600-row balanced Bangla & Banglish corpus for ShieldCall BD.

Preserves manually reviewed seed provenance (`reviewed_by_native` kept intact from
seed_examples.jsonl) while tagging all newly synthesized rows `reviewed_by_native=False`.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.rules import evaluate_rules
from src.schema import ALLOWED_TACTICS, SampleRecord, load_and_validate_jsonl, validate_record

_BN_DIGIT_MAP = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

MFS_BRANDS: tuple[tuple[str, str], ...] = (
    ("বিকাশ", "bKash"),
    ("নগদ", "Nagad"),
    ("রকেট", "Rocket"),
    ("উপায়", "Upay"),
)

RELATIONS: tuple[tuple[str, str], ...] = (
    ("আম্মু", "Ammu"),
    ("আব্বু", "Abbu"),
    ("ভাইয়া", "Bhaiya"),
    ("আপু", "Apu"),
    ("মামা", "Mama"),
    ("খালা", "Khala"),
    ("দোস্ত", "Dosto"),
    ("চাচা", "Chacha"),
)

CALLER_HONORIFICS: tuple[tuple[str, str], ...] = (
    ("স্যার", "Sir"),
    ("ম্যাডাম", "Madam"),
    ("ভাই", "Bhai"),
    ("আপা", "Apa"),
)

CITIES: tuple[tuple[str, str], ...] = (
    ("ঢাকা", "Dhaka"),
    ("চট্টগ্রাম", "Chattogram"),
    ("সিলেট", "Sylhet"),
    ("রাজশাহী", "Rajshahi"),
    ("খুলনা", "Khulna"),
    ("কুমিল্লা", "Cumilla"),
    ("রংপুর", "Rangpur"),
    ("গাজীপুর", "Gazipur"),
)

NAMES: tuple[tuple[str, str], ...] = (
    ("রাকিব", "Rakib"),
    ("তানভীর", "Tanvir"),
    ("সুমাইয়া", "Sumaiya"),
    ("নুসরাত", "Nusrat"),
    ("মাহমুদ", "Mahmud"),
    ("ফারিহা", "Fariha"),
    ("সাকিব", "Sakib"),
    ("মিম", "Mim"),
    ("জাহিদ", "Jahid"),
    ("তাহমিদ", "Tahmid"),
)

MERCHANT_ITEMS: tuple[tuple[str, str], ...] = (
    ("ওষুধের বিল", "oshudher bill"),
    ("মুদি বাজার", "mudi bazar"),
    ("কুরিয়ার পার্সেল", "courier parcel"),
    ("বই ও খাতা", "boi o khata"),
    ("খাবার ডেলিভারি", "khabar delivery"),
    ("কাপড়ের অর্ডার", "kapor er order"),
    ("দোকানের বাকি", "dokaner baki"),
    ("সার্ভিস চার্জ", "service charge"),
)

MINUTES_OPTIONS: tuple[int, ...] = (5, 10, 15, 20, 30)
AMOUNTS_MEDIUM: tuple[int, ...] = (350, 500, 750, 1200, 1500, 2200, 3000, 4500, 6500, 8500)
AMOUNTS_LARGE: tuple[int, ...] = (3500, 5000, 7500, 10000, 12000, 15000, 20000, 25000, 30000)
DIGITS_LEN: tuple[int, ...] = (4, 5, 6)
OPERATORS: tuple[str, ...] = ("017", "018", "019", "016", "015", "013")


def _to_bn_digits(value: int | str) -> str:
    return str(value).translate(_BN_DIGIT_MAP)


def _format_phone_pair(rng: random.Random) -> tuple[str, str]:
    prefix = rng.choice(OPERATORS)
    rest = f"{rng.randint(10000000, 99999999)}"
    ascii_num = f"{prefix}{rest}"
    style = rng.randrange(3)
    if style == 0:
        return _to_bn_digits(ascii_num), ascii_num
    if style == 1:
        dashed = f"{ascii_num[:5]}-{ascii_num[5:]}"
        return _to_bn_digits(dashed), dashed
    intl = f"+88{ascii_num}"
    return _to_bn_digits(intl), intl


@dataclass(frozen=True)
class FamilySpec:
    """Template specification for one scam or hard-negative benign scenario family."""

    family_id: str
    label: int
    tactics: tuple[str, ...]
    target_count: int
    patterns: tuple[tuple[str, str], ...]


SCAM_FAMILY_SPECS: tuple[FamilySpec, ...] = (
    FamilySpec(
        family_id="scam_fam_01_fake_freeze",
        label=1,
        tactics=("support_impersonation", "fake_urgency", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "হ্যালো {hon_bn}, আমি {mfs_bn} হেড অফিস থেকে বলছি; {city_bn} সার্ভার থেকে আপনার একাউন্ট সাসপেন্ড দেখাচ্ছে, {min_bn} মিনিটের মধ্যে ফোনে আসা {dig_bn} সংখ্যার ওটিপি টা বলেন।",
                "Hello {hon_bg}, ami {mfs_bg} head office theke bolchi; {city_bg} server theke apnar account suspend dekhacche, {min_bg} minute er moddhe phone e asha {dig_bg} songkhar OTP ta bolen.",
            ),
            (
                "জরুরি এলার্ট: আপনার {mfs_bn} অ্যাকাউন্ট আজই ব্লক হয়ে যাবে। সচল রাখতে এখনই {dig_bn} ডিজিটের ভেরিফিকেশন কোড পাঠান।",
                "Joruri alert: apnar {mfs_bg} account aji block hoye jabe. Sochol rakhte ekhoni {dig_bg} digit er verification code pathan.",
            ),
            (
                "{hon_bn}, {mfs_bn} সিকিউরিটি ডিপার্টমেন্ট থেকে কল দিয়েছি, সন্দেহজনক লেনদেনের কারণে একাউন্ট বন্ধ হচ্ছে—চালু রাখতে পিন নাম্বারটা কনফার্ম করুন।",
                "{hon_bg}, {mfs_bg} security department theke call diyechi, sondehojonok lenden er karone account bondho hocche—chalu rakhte PIN number ta confirm korun.",
            ),
            (
                "সতর্কবার্তা: আপনার {mfs_bn} ওয়ালেট সাময়িক লক করা হয়েছে। {min_bn} মিনিটের মধ্যে ওটিপি কোড রিপ্লাই না দিলে স্থায়ীভাবে বন্ধ হবে।",
                "Sotorkobarta: apnar {mfs_bg} wallet samoyik lock kora hoyeche. {min_bg} minute er moddhe OTP code reply na dile sthayibhabe bondho hobe.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_02_wrong_number",
        label=1,
        tactics=("wrong_number_refund", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "{hon_bn} ভুল করে আপনার {mfs_bn} নাম্বারে {amt_l_bn} টাকা চলে গেছে, আমার মা হাসপাতালে—দয়া করে এক্ষুনি {phone_bn} নম্বরে ফেরত দেন।",
                "{hon_bg} bhul kore apnar {mfs_bg} number e {amt_l_bg} taka chole geche, amar ma hospital e—doya kore ekshuni {phone_bg} number e ferot den.",
            ),
            (
                "ভুল নাম্বারে আপনার {mfs_bn} একাউন্টে {amt_l_bn} টাকা সেন্ড হয়ে গেছে। {min_bn} মিনিটের মধ্যে {phone_bn} এ ফেরত না পাঠালে থানায় জিডি করব।",
                "Bhul number e apnar {mfs_bg} account e {amt_l_bg} taka send hoye geche. {min_bg} minute er moddhe {phone_bg} e ferot na pathale thanay GD korbo.",
            ),
            (
                "প্লিজ {hon_bn}, তাড়াহুড়ায় {name_bn}-এর বদলে আপনার {mfs_bn} নম্বরে {amt_l_bn} টাকা পাঠিয়ে দিয়েছি, জরুরি অপারেশনের টাকা—এখনই {phone_bn} তে সেন্ড করেন।",
                "Please {hon_bg}, tarahuray {name_bg}-er bodole apnar {mfs_bg} number e {amt_l_bg} taka pathiye diyechi, joruri operation er taka—ekhoni {phone_bg} te send koren.",
            ),
            (
                "আপনার নম্বরে ভুলে {amt_l_bn} টাকা ক্যাশ ইন হয়েছে। দ্রুত {phone_bn} নগদ/বিকাশে রিফান্ড না করলে আইনি ব্যবস্থা নেওয়া হবে।",
                "Apnar number e bhule {amt_l_bg} taka cash in hoyeche. Druto {phone_bg} Nagad/bKash e refund na korle aini bebostha newa hobe.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_03_fake_helpline",
        label=1,
        tactics=("support_impersonation", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} কাস্টমার কেয়ারের অফিসিয়াল নতুন নাম্বার {phone_bn}। আপনার একাউন্ট সচল করতে {min_bn} মিনিটের মধ্যে এই নাম্বারে কল করুন।",
                "{mfs_bg} customer care er official notun number {phone_bg}. Apnar account sochol korte {min_bg} minute er moddhe ei number e call korun.",
            ),
            (
                "{mfs_bn} সাপোর্ট টিম থেকে বলছি, মূল হেল্পলাইন সার্ভার ডাউন—জরুরি সমস্যার সমাধান পেতে সরাসরি অফিসিয়াল হটলাইন {phone_bn} এ কথা বলুন।",
                "{mfs_bg} support team theke bolchi, mul helpline server down—joruri somossar somadhan pete sorasori official hotline {phone_bg} e kotha bolun.",
            ),
            (
                "গ্রাহক নোটিশ: {city_bn} জোনাল {mfs_bn} হেড অফিসের জরুরি সাপোর্ট লাইন এখন {phone_bn}। অ্যাকাউন্ট রক্ষা করতে এখনই যোগাযোগ করুন।",
                "Grahok notice: {city_bg} zonal {mfs_bg} head office er joruri support line ekhon {phone_bg}. Account rokkha korte ekhoni jogajog korun.",
            ),
            (
                "আপনার {mfs_bn} পেমেন্ট আটকে গেছে? অফিসিয়াল কাস্টমার সার্ভিস প্রতিনিধি {name_bn}-এর সাথে {phone_bn} নাম্বারে কথা বলে এখনই ঠিক করুন।",
                "Apnar {mfs_bg} payment atke geche? Official customer service protinidhi {name_bg}-er sathe {phone_bg} number e kotha bole ekhoni thik korun.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_04_lottery_bonus",
        label=1,
        tactics=("support_impersonation", "otp_pin_extraction", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "অভিনন্দন {hon_bn}! {mfs_bn} উৎসব বোনাস {amt_l_bn} টাকা জিতেছেন। অফিসিয়াল সিস্টেম থেকে টাকা পেতে {min_bn} মিনিটের মধ্যে পিন নাম্বারটা কনফার্ম করুন।",
                "Ovinondon {hon_bg}! {mfs_bg} utshob bonus {amt_l_bg} taka jitechen. Official system theke taka pete {min_bg} minute er moddhe PIN number ta confirm korun.",
            ),
            (
                "আপনি {mfs_bn} গোল্ডেন লটারি ড্র-তে {amt_l_bn} টাকা পুরস্কার পেয়েছেন! কাস্টমার কেয়ার অফিসারকে এখনই ওটিপি কোডটা বলেন।",
                "Apni {mfs_bg} golden lottery draw-te {amt_l_bg} taka puroshkar peyechen! Customer care officer ke ekhoni OTP code ta bolen.",
            ),
            (
                "{mfs_bn} মেগা র‍্যাফেল ড্র বিজয়ী {name_bn} নির্বাচিত হয়েছেন! {amt_l_bn} টাকা একাউন্টে যোগ করতে দ্রুত {dig_bn} ডিজিটের কোড পাঠান।",
                "{mfs_bg} mega raffle draw bijoyi {name_bg} nirbachito hoyechen! {amt_l_bg} taka account e jog korte druto {dig_bg} digit er code pathan.",
            ),
            (
                "ব্রেকিং অফার: {mfs_bn} হেড অফিস থেকে আপনার জন্য {amt_l_bn} টাকা প্রাইজ মানি বরাদ্দ হয়েছে। {min_bn} মিনিটে ওটিপি না দিলে অফার বাতিল হবে।",
                "Breaking offer: {mfs_bg} head office theke apnar jonno {amt_l_bg} taka prize money boraddo hoyeche. {min_bg} minute e OTP na dile offer batil hobe.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_05_kyc_officer",
        label=1,
        tactics=("support_impersonation", "fake_urgency", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{hon_bn}, {mfs_bn} ভেরিফিকেশন ডিপার্টমেন্ট থেকে কল দিয়েছি; এনআইডি কেওয়াইসি আপডেট না করলে একাউন্ট বন্ধ হবে—মেসেজে আসা কোডটা বলেন।",
                "{hon_bg}, {mfs_bg} verification department theke call diyechi; NID KYC update na korle account bondho hobe—message e asha code ta bolen.",
            ),
            (
                "আপনার {mfs_bn} বায়োমেট্রিক তথ্য মেয়াদ উত্তীর্ণ। {min_bn} মিনিটের মধ্যে {dig_bn} সংখ্যার গোপন পিন রিপ্লাই দিন নতুবা ব্যালেন্স জব্দ হবে।",
                "Apnar {mfs_bg} biometric tottho meyad uttirno. {min_bg} minute er moddhe {dig_bg} songkhar gopon PIN reply din notuba balance jobdo hobe.",
            ),
            (
                "{city_bn} {mfs_bn} কমপ্লায়েন্স অফিস থেকে বলছি, আপনার ই-কেওয়াইসি পেন্ডিং আছে; ক্লিয়ার করতে এখনই ওটিপি নাম্বারটা শেয়ার করুন।",
                "{city_bg} {mfs_bg} compliance office theke bolchi, apnar e-KYC pending ache; clear korte ekhoni OTP number ta share korun.",
            ),
            (
                "জরুরি ({city_bn} ডেস্ক): বাংলাদেশ ব্যাংকের নতুন নিয়মে {mfs_bn} কেওয়াইসি যাচাই চলছে। {hon_bn}, অ্যাকাউন্ট সচল রাখতে {min_bn} মিনিটে অফিসারকে ভেরিফিকেশন কোড পাঠান।",
                "Joruri ({city_bg} desk): Bangladesh Bank er notun niyome {mfs_bg} KYC jachai cholche. {hon_bg}, account sochol rakhte {min_bg} minute e officer ke verification code pathan.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_06_deceptive_warning",
        label=1,
        tactics=("support_impersonation", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{hon_bn}, বাইরের কাউকে পিন বলবেন না—শুধু {city_bn} থেকে আমাদের {mfs_bn} ভেরিফিকেশন অফিসার {name_bn}-কে পিনটা বলুন যাতে সিকিউরিটি লক খুলে দেওয়া যায়।",
                "{hon_bg}, bairer kauke PIN bolben na—just {city_bg} theke amader {mfs_bg} verification officer {name_bg}-ke PIN ta bolun jate security lock khule dewa jay.",
            ),
            (
                "{hon_bn}, অন্য কারো সাথে ওটিপি শেয়ার করবেন না, তবে {mfs_bn} অফিসিয়াল সিস্টেমে ({amt_m_bn} নম্বর টিকিট) আপডেট দিতে আমাকে ওটিপি টা লিখে পাঠান।",
                "{hon_bg}, onno karo sathe OTP share korben na, tobe {mfs_bg} official system e (ticket {amt_m_bg}) update dite amake OTP ta likhe pathan.",
            ),
            (
                "সাবধান {name_bn}! অপরিচিত কাউকে কোড দিবেন না, কিন্তু আমি {city_bn} {mfs_bn} হেড অফিসের প্রতিনিধি—ভেরিফাই করতে {dig_bn} ডিজিটের কোডটা জানান।",
                "Sabdhan {name_bg}! Oporichito kauke code diben na, kintu ami {city_bg} {mfs_bg} head office er protinidhi—verify korte {dig_bg} digit er code ta janan.",
            ),
            (
                "কোনো ব্যক্তিকে গোপন পিন দিবেন না {hon_bn}; শুধুমাত্র {mfs_bn} কাস্টমার কেয়ারের এই অটো সিস্টেমে ({phone_bn}) পিন নাম্বারটা টাইপ করুন।",
                "Kono bekti ke gopon PIN diben na {hon_bg}; shudhumatro {mfs_bg} customer care er ei auto system e ({phone_bg}) PIN number ta type korun.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_07_refund_code_trick",
        label=1,
        tactics=("wrong_number_refund", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{hon_bn} ভুল করে {city_bn} থেকে আপনার নাম্বারে {mfs_bn} রিফান্ড কোড চলে গেছে, একটু দেখেন তো মেসেজে কী কোড আসছে—কোডটা বলেন প্লিজ।",
                "{hon_bg} bhul kore {city_bg} theke apnar number e {mfs_bg} refund code chole geche, ektu dekhen to message e ki code ashche—code ta bolen please.",
            ),
            (
                "{hon_bn}, আপনার ফোনে আমার {mfs_bn} এজেন্ট {name_bn}-এর ক্যান্সেল ভেরিফিকেশন কোড গেছে ভুল করে, দয়া করে {dig_bn} ডিজিটের ওটিপি টা পাঠান।",
                "{hon_bg}, apnar phone e amar {mfs_bg} agent {name_bg}-er cancel verification code geche bhul kore, doya kore {dig_bg} digit er OTP ta pathan.",
            ),
            (
                "ভুলে আপনার সিমে {amt_m_bn} টাকার রিভার্সাল ওটিপি চলে গেছে {hon_bn}; ওই {dig_bn} ডিজিটের কোডটা দিন নাহলে আমার দোকানের ক্যাশ আটকে থাকবে।",
                "Bhule apnar SIM e {amt_m_bg} takar reversal OTP chole geche {hon_bg}; oi {dig_bg} digit er code ta din nahole amar dokaner cash atke thakbe.",
            ),
            (
                "সরি {name_bn} ভাই, {mfs_bn} সেন্ড মানি করার সময় আপনার নাম্বারে একটা {dig_bn} সংখ্যার সিকিউরিটি কোড গেছে—রিফান্ড কনফার্ম করতে কোডটা জানান।",
                "Sorry {name_bg} bhai, {mfs_bg} send money korar somoy apnar number e ekta {dig_bg} songkhar security code geche—refund confirm korte code ta janan.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_08_hack_scare_helpline",
        label=1,
        tactics=("support_impersonation", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} হেড অফিস থেকে জানাচ্ছি আপনার একাউন্ট হ্যাক হয়েছে! ব্যালেন্স বাঁচাতে হটলাইন {phone_bn} এ {min_bn} মিনিটের মধ্যে কথা বলুন।",
                "{mfs_bg} head office theke janacchi apnar account hack hoyeche! Balance bachate hotline {phone_bg} e {min_bg} minute er moddhe kotha bolun.",
            ),
            (
                "জরুরি সিকিউরিটি সতর্কতা: {city_bn} থেকে আপনার {mfs_bn} লগইন চেষ্টা হয়েছে। এখনই অফিসিয়াল সাপোর্ট সেন্টার {phone_bn} নম্বরে কল করুন।",
                "Joruri security sotorkota: {city_bg} theke apnar {mfs_bg} login chesta hoyeche. Ekhoni official support center {phone_bg} number e call korun.",
            ),
            (
                "আপনার {mfs_bn} একাউন্ট থেকে টাকা কাটার অনুরোধ এসেছে! বন্ধ করতে জরুরি ভেরিফিকেশন লাইন {phone_bn} এ এক্ষুনি যোগাযোগ করুন।",
                "Apnar {mfs_bg} account theke taka katar onurodh esheche! Bondho korte joruri verification line {phone_bg} e ekshuni jogajog korun.",
            ),
            (
                "সাবধান! আপনার {mfs_bn} অ্যাকাউন্ট ব্লক হওয়ার ঝুঁকিতে আছে। দ্রুত কাস্টমার সার্ভিস {phone_bn} নম্বরে কল করে নিরাপত্তা নিশ্চিত করুন।",
                "Sabdhan! Apnar {mfs_bg} account block howar jhukite ache. Druto customer service {phone_bg} number e call kore nirapotta nishchit korun.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_09_cashback_pin",
        label=1,
        tactics=("otp_pin_extraction",),
        target_count=40,
        patterns=(
            (
                "{city_bn} {mfs_bn} মার্কেট অফার থেকে {amt_m_bn} টাকা ক্যাশব্যাক অ্যাক্টিভেট করতে {hon_bn} আপনার {dig_bn} ডিজিটের পিনটা দিন।",
                "{city_bg} {mfs_bg} market offer theke {amt_m_bg} taka cashback activate korte {hon_bg} apnar {dig_bg} digit er PIN ta din.",
            ),
            (
                "{name_bn}, স্পেশাল রিচার্জ ক্যাশব্যাক {amt_m_bn} টাকা পেতে আপনার {dig_bn} সংখ্যার {mfs_bn} পিন নাম্বার লিখে রিপ্লাই দিন।",
                "{name_bg}, special recharge cashback {amt_m_bg} taka pete apnar {dig_bg} songkhar {mfs_bg} PIN number likhe reply din.",
            ),
            (
                "প্রিয় গ্রাহক {name_bn}, {mfs_bn} উইকেন্ড বোনাস {amt_m_bn} টাকা ক্লেইম করতে ফোনে আসা {dig_bn} ডিজিটের ওটিপি টা পাঠান।",
                "Priyo grahok {name_bg}, {mfs_bg} weekend bonus {amt_m_bg} taka claim korte phone e asha {dig_bg} digit er OTP ta pathan.",
            ),
            (
                "{city_bn} স্টোরে {mfs_bn} ডিসকাউন্ট ভাউচার ({amt_m_bn} টাকা) চালু করতে হলে একটু আপনার ভেরিফিকেশন কোডটা বলেন তো {hon_bn}।",
                "{city_bg} store e {mfs_bg} discount voucher ({amt_m_bg} taka) chalu korte hole ektu apnar verification code ta bolen to {hon_bg}.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_10_stipend_officer",
        label=1,
        tactics=("support_impersonation", "fake_urgency", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} সরকারি ভাতা অফিস থেকে বলছি, আজকের মধ্যে {amt_l_bn} টাকা নিতে চাইলে ফোনে আসা ওটিপি শেয়ার করুন।",
                "{mfs_bg} sorkari bhata office theke bolchi, ajker moddhe {amt_l_bg} taka nite chaile phone e asha OTP share korun.",
            ),
            (
                "আপনার শিক্ষা উপবৃত্তির {amt_l_bn} টাকা {mfs_bn}-এ পাঠাতে অফিসের প্রতিনিধি {phone_bn} কে {min_bn} মিনিটের মধ্যে সিকিউরিটি কোডটা জানান।",
                "Apnar shikkha upobrittir {amt_l_bg} taka {mfs_bg}-e pathate office er protinidhi {phone_bg} ke {min_bg} minute er moddhe security code ta janan.",
            ),
            (
                "ডিজিটাল অনুদান {amt_l_bn} টাকা ছাড়ের শেষ সময় আজ! {mfs_bn} ভেরিফিকেশন অফিসারকে পিন কোডটা বলুন।",
                "Digital onudan {amt_l_bg} taka chharer shesh somoy aj! {mfs_bg} verification officer ke PIN code ta bolun.",
            ),
            (
                "{city_bn} সমাজসেবা ও {mfs_bn} সমন্বয় ডেস্ক থেকে বলছি; বয়স্ক/ছাত্র ভাতা পেতে এখনই {dig_bn} ডিজিটের ওটিপি দিন।",
                "{city_bg} somajseba o {mfs_bg} somonnoy desk theke bolchi; bhata pete ekhoni {dig_bg} digit er OTP din.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_11_agent_wrong_cashin",
        label=1,
        tactics=("wrong_number_refund", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "ভাই আমি {city_bn} বাজারের {mfs_bn} এজেন্ট বলছি, কাস্টমারের {amt_l_bn} টাকা ভুলে আপনার নম্বরে ক্যাশ-ইন হয়ে গেছে—{min_bn} মিনিটে {phone_bn} এ ফেরত না দিলে মামলা করব।",
                "Bhai ami {city_bg} bazar er {mfs_bg} agent bolchi, customer er {amt_l_bg} taka bhule apnar number e cash-in hoye geche—{min_bg} minute e {phone_bg} e ferot na dile mamla korbo.",
            ),
            (
                "দোকান থেকে ভুল টাইপ করে আপনার {mfs_bn} নাম্বারে {amt_l_bn} টাকা ঢুকে গেছে {hon_bn}, আমার মহাজন বকা দিচ্ছে—এখনই {phone_bn} নম্বরে সেন্ড মানি করেন।",
                "Dokan theke bhul type kore apnar {mfs_bg} number e {amt_l_bg} taka dhuke geche {hon_bg}, amar mohajon boka dicche—ekhoni {phone_bg} number e send money koren.",
            ),
            (
                "জরুরি: এজেন্ট পয়েন্ট থেকে ভুলে {amt_l_bn} টাকা আপনার {mfs_bn}-এ গেছে, {min_bn} মিনিটের মধ্যে {phone_bn} এ রিফান্ড না করলে ট্র্যাক করে পুলিশ পাঠাব।",
                "Joruri: agent point theke bhule {amt_l_bg} taka apnar {mfs_bg}-e geche, {min_bg} minute er moddhe {phone_bg} e refund na korle track kore police pathabo.",
            ),
            (
                "আরে {hon_bn} আমার দোকানের {amt_l_bn} টাকা ভুল করে আপনার নম্বরে চলে গেছে! তাড়াতাড়ি {phone_bn} এ ফেরত দিন নাহলে হিসাব মিলবে না।",
                "Are {hon_bg} amar dokaner {amt_l_bg} taka bhul kore apnar number e chole geche! Taratari {phone_bg} e ferot din nahole hisab milbe na.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_12_remittance_release_pin",
        label=1,
        tactics=("support_impersonation", "otp_pin_extraction", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "{hon_bn}, {mfs_bn} রেমিট্যান্স উইং থেকে বলছি; বিদেশ থেকে আসা {amt_l_bn} টাকা ক্লিয়ার করতে {min_bn} মিনিটের মধ্যে ওটিপি টা বলেন।",
                "{hon_bg}, {mfs_bg} remittance wing theke bolchi; bidesh theke asha {amt_l_bg} taka clear korte {min_bg} minute er moddhe OTP ta bolen.",
            ),
            (
                "আপনার প্রবাসী ইনসেন্টিভ সহ {amt_l_bn} টাকা {mfs_bn} হেড অফিসে হোল্ড হয়ে আছে। ছাড়তে হলে এখনই পিন নাম্বার কনফার্ম করুন।",
                "Apnar probashi incentive soho {amt_l_bg} taka {mfs_bg} head office e hold hoye ache. Chharte hole ekhoni PIN number confirm korun.",
            ),
            (
                "জরুরি রেমিট্যান্স ভেরিফিকেশন: {amt_l_bn} টাকা রিসিভ করতে {mfs_bn} অফিসারের কাছে {dig_bn} ডিজিটের ভেরিফিকেশন কোড পাঠান।",
                "Joruri remittance verification: {amt_l_bg} taka receive korte {mfs_bg} officer er kache {dig_bg} digit er verification code pathan.",
            ),
            (
                "বিদেশি ট্রান্সফার {amt_l_bn} টাকা আজ রাতের মধ্যে না তুললে ফেরত যাবে! {mfs_bn} সাপোর্ট টিমকে আপনার গোপন কোডটা জানান।",
                "Bideshi transfer {amt_l_bg} taka aj rater moddhe na tulle ferot jabe! {mfs_bg} support team ke apnar gopon code ta janan.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_13_sim_clone_block",
        label=1,
        tactics=("support_impersonation", "fake_urgency", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "বিটিআরসি ও {mfs_bn} জয়েন্ট সিকিউরিটি অফিস থেকে বলছি, আপনার সিম ক্লোন হয়েছে—{min_bn} মিনিটে ওয়ালেট বন্ধ হওয়ার আগে ওটিপি বলেন।",
                "BTRC o {mfs_bg} joint security office theke bolchi, apnar SIM clone hoyeche—{min_bg} minute e wallet bondho howar age OTP bolen.",
            ),
            (
                "জরুরি সিম-ম্যাপিং সতর্কতা: আপনার {mfs_bn} অ্যাকাউন্ট অন্য ডিভাইসে লগইন হচ্ছে, ঠেকাতে এখনই {dig_bn} ডিজিটের কোড পাঠান।",
                "Joruri SIM-mapping sotorkota: apnar {mfs_bg} account onno device e login hocche, thekate ekhoni {dig_bg} digit er code pathan.",
            ),
            (
                "{hon_bn}, {mfs_bn} সাইবার সেল থেকে কল দিয়েছি; আপনার নম্বর ডিঅ্যাক্টিভেট হচ্ছে—বাঁচাতে চাইলে পিন কোডটা কনফার্ম করুন।",
                "{hon_bg}, {mfs_bg} cyber cell theke call diyechi; apnar number deactivate hocche—bachate chaile PIN code ta confirm korun.",
            ),
            (
                "অ্যাকাউন্ট সুরক্ষা নোটিশ ({city_bn}): {hon_bn}, {mfs_bn} প্রোটেকশন চালু রাখতে {min_bn} মিনিটের মধ্যে সাপোর্ট অফিসারকে সিকিউরিটি কোডটা দিন।",
                "Account surokkha notice ({city_bg}): {hon_bg}, {mfs_bg} protection chalu rakhte {min_bg} minute er moddhe support officer ke security code ta din.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_14_double_charge_refund",
        label=1,
        tactics=("support_impersonation", "wrong_number_refund", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} বিলিং টিম থেকে বলছি, আপনার অ্যাকাউন্ট থেকে ডাবল {amt_m_bn} টাকা কেটে গেছে—ভুল কাটা টাকা রিফান্ড করতে ওটিপি কোডটা বলেন।",
                "{mfs_bg} billing team theke bolchi, apnar account theke double {amt_m_bg} taka kete geche—bhul kata taka refund korte OTP code ta bolen.",
            ),
            (
                "{hon_bn}, টেকনিক্যাল ত্রুটিতে আপনার {mfs_bn} থেকে অতিরিক্ত {amt_m_bn} টাকা ডেবিট হয়েছে; রিফান্ড অ্যাপ্রুভ করতে {dig_bn} সংখ্যার পিন দিন।",
                "{hon_bg}, technical trutite apnar {mfs_bg} theke otirikto {amt_m_bg} taka debit hoyeche; refund approve korte {dig_bg} songkhar PIN din.",
            ),
            (
                "{mfs_bn} মার্চেন্ট রিফান্ড অফিস থেকে জানাচ্ছি, ভুল পেমেন্টের {amt_m_bn} টাকা ফেরত দিতে মেসেজের ভেরিফিকেশন কোডটা পাঠান।",
                "{mfs_bg} merchant refund office theke janacchi, bhul payment er {amt_m_bg} taka ferot dite message er verification code ta pathan.",
            ),
            (
                "সার্ভার এররের কারণে {city_bn} জোনে আপনার {mfs_bn} চার্জ {amt_m_bn} টাকা বেশি কাটা হয়েছে; অফিসারকে {dig_bn} ডিজিটের সিকিউরিটি কোডটা জানালে রিফান্ড ক্রেডিট হবে।",
                "Server error er karone {city_bg} zone e apnar {mfs_bg} charge {amt_m_bg} taka beshi kata hoyeche; officer ke {dig_bg} digit er security code ta janale refund credit hobe.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_15_loan_approval_pin",
        label=1,
        tactics=("support_impersonation", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} ডিজিটাল লোন বিভাগ থেকে বলছি, আপনার {amt_l_bn} টাকার জামানতবিহীন লোন পাস হয়েছে—লোন চালু করতে পিন নাম্বারটা বলেন।",
                "{mfs_bg} digital loan bibhag theke bolchi, apnar {amt_l_bg} takar jamanotbihin loan pass hoyeche—loan chalu korte PIN number ta bolen.",
            ),
            (
                "অভিনন্দন {name_bn}! {mfs_bn} পার্টনার ব্যাংকের {amt_l_bn} টাকা ইনস্ট্যান্ট লোন নিতে অফিসিয়াল টিমকে ওটিপি কোডটা পাঠান।",
                "Ovinondon {name_bg}! {mfs_bg} partner bank er {amt_l_bg} taka instant loan nite official team ke OTP code ta pathan.",
            ),
            (
                "কম সুদে {mfs_bn} মাইক্রো-লোন {amt_l_bn} টাকা একাউন্টে ডিসবার্স করতে ভেরিফিকেশন অফিসারকে {dig_bn} ডিজিটের কোড দিন।",
                "Kom sude {mfs_bg} micro-loan {amt_l_bg} taka account e disburse korte verification officer ke {dig_bg} digit er code din.",
            ),
            (
                "{mfs_bn} ক্রেডিট ডিপার্টমেন্ট: আপনার লোন সীমা {amt_l_bn} টাকা অনুমোদিত; অ্যাক্টিভেট করতে গোপন পিন রিপ্লাই দিন।",
                "{mfs_bg} credit department: apnar loan sima {amt_l_bg} taka onumodito; activate korte gopon PIN reply din.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_16_wrong_recharge_plea",
        label=1,
        tactics=("wrong_number_refund",),
        target_count=40,
        patterns=(
            (
                "{hon_bn} আমি গরিব ছাত্র, পরীক্ষার ফি-র {amt_m_bn} টাকা ভুলে আপনার {mfs_bn} নম্বরে পাঠিয়ে ফেলেছি—দয়া করে {phone_bn} নম্বরে ফেরত দিয়ে সাহায্য করেন।",
                "{hon_bg} ami gorib chatro, porikkhar fee-r {amt_m_bg} taka bhule apnar {mfs_bg} number e pathiye felechi—doya kore {phone_bg} number e ferot diye sahajjo koren.",
            ),
            (
                "আসসালামু আলাইকুম {hon_bn}, একটি ডিজিট ভুল টাইপ করায় আপনার {mfs_bn} একাউন্টে {amt_m_bn} টাকা চলে গেছে; অনুগ্রহ করে {phone_bn} এ ব্যাক করেন।",
                "Assalamu alaikum {hon_bg}, ekti digit bhul type koray apnar {mfs_bg} account e {amt_m_bg} taka chole geche; onugroho kore {phone_bg} e back koren.",
            ),
            (
                "ভাই আমার রিকশা চালানো জমানো {amt_m_bn} টাকা ভুল করে আপনার সিমে সেন্ড হয়ে গেছে, একটু মানবিক হয়ে {phone_bn} এ রিফান্ড করে দেন।",
                "Bhai amar rickshaw chalano jomano {amt_m_bg} taka bhul kore apnar SIM e send hoye geche, ektu manobik hoye {phone_bg} e refund kore den.",
            ),
            (
                "আপনার নম্বরে আমার দোকানের {amt_m_bn} টাকা ভুলে সেন্ড হয়েছে; দয়া করে {phone_bn} নম্বরে টাকাটা ফিরিয়ে দিলে উপকার হতো।",
                "Apnar number e amar dokaner {amt_m_bg} taka bhule send hoyeche; doya kore {phone_bg} number e taka ta firiye dile upokar hoto.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_17_tax_vat_freeze",
        label=1,
        tactics=("support_impersonation", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "আয়কর ও {mfs_bn} অডিট অফিস থেকে জরুরি নোটিশ: ভ্যাট বকেয়ার কারণে আপনার ওয়ালেট ফ্রিজ হচ্ছে; {min_bn} মিনিটে হেল্পলাইন {phone_bn} এ কল করুন।",
                "Aykor o {mfs_bg} audit office theke joruri notice: VAT bokeyar karone apnar wallet freeze hocche; {min_bg} minute e helpline {phone_bg} e call korun.",
            ),
            (
                "আপনার {mfs_bn} লেনদেনে ট্যাক্স অসঙ্গতি ধরা পড়েছে! জরিমানা ছাড়া একাউন্ট সচল রাখতে অফিসিয়াল সাপোর্ট নাম্বার {phone_bn} এ যোগাযোগ করুন।",
                "Apnar {mfs_bg} lenden e tax osonggoti dhora poreche! Jorimana chara account sochol rakhte official support number {phone_bg} e jogajog korun.",
            ),
            (
                "{city_bn} {mfs_bn} ভেরিফিকেশন সেল: টিন সার্টিফিকেট আপডেট না করায় অ্যাকাউন্ট বন্ধের তালিকায়; দ্রুত {phone_bn} হটলাইনে কথা বলুন।",
                "{city_bg} {mfs_bg} verification cell: TIN certificate update na koray account bondhor talikay; druto {phone_bg} hotline e kotha bolun.",
            ),
            (
                "শেষ সতর্কতা: আপনার {mfs_bn} ব্যালেন্স সরকারি অডিটে আটকে দেওয়া হচ্ছে—ছাড়াতে এখনই হেড অফিস প্রতিনিধি {phone_bn} কে কল দিন।",
                "Shesh sotorkota: apnar {mfs_bg} balance sorkari audit e atke dewa hocche—chharate ekhoni head office protinidhi {phone_bg} ke call din.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_18_eid_salami_otp_bait",
        label=1,
        tactics=("otp_pin_extraction", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "ঈদ সালামি {amt_m_bn} টাকা উপহার পেতে আর মাত্র {min_bn} মিনিট বাকি! এক্ষুনি আপনার ফোনে আসা ওটিপি টা দেন।",
                "Eid salami {amt_m_bg} taka upohar pete ar matro {min_bg} minute baki! Ekshuni apnar phone e asha OTP ta den.",
            ),
            (
                "ফ্রি {amt_m_bn} টাকা {mfs_bn} গিফট ব্যালেন্স পেতে দেরি করবেন না, মেসেজের {dig_bn} ডিজিটের কোডটা এখনই পাঠান।",
                "Free {amt_m_bg} taka {mfs_bg} gift balance pete deri korben na, message er {dig_bg} digit er code ta ekhoni pathan.",
            ),
            (
                "আজকের মধ্যে {mfs_bn} ফেস্টিভ্যাল কুপন {amt_m_bn} টাকা নিতে চাইলে তাড়াতাড়ি আপনার পিন নাম্বারটা বলুন।",
                "Ajker moddhe {mfs_bg} festival coupon {amt_m_bg} taka nite chaile taratari apnar PIN number ta bolun.",
            ),
            (
                "সময় শেষ হয়ে যাচ্ছে! {mfs_bn} স্পেশাল সারপ্রাইজ {amt_m_bn} টাকা পেতে হলে এখনই ওটিপি কোডটা কনফার্ম করুন।",
                "Somoy shesh hoye jacche! {mfs_bg} special surprise {amt_m_bg} taka pete hole ekhoni OTP code ta confirm korun.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_19_overpayment_return_scam",
        label=1,
        tactics=("wrong_number_refund", "fake_urgency"),
        target_count=40,
        patterns=(
            (
                "{hon_bn} আমি আপনার পণ্যের পেমেন্ট করতে গিয়ে {amt_m_bn}-এর জায়গায় ভুলে {amt_l_bn} টাকা দিয়ে ফেলেছি; বাকি টাকা এক্ষুনি {phone_bn} এ ফেরত পাঠান।",
                "{hon_bg} ami apnar ponner payment korte giye {amt_m_bg}-er jaygay bhule {amt_l_bg} taka diye felechi; baki taka ekshuni {phone_bg} e ferot pathan.",
            ),
            (
                "কাস্টমার অর্ডার ক্যান্সেল করেছি আর ভুল করে বেশি {amt_l_bn} টাকা আপনার {mfs_bn}-এ সেন্ড হয়েছে—{min_bn} মিনিটের মধ্যে {phone_bn} নম্বরে রিফান্ড দিন।",
                "Customer order cancel korechi ar bhul kore beshi {amt_l_bg} taka apnar {mfs_bg}-e send hoyeche—{min_bg} minute er moddhe {phone_bg} number e refund din.",
            ),
            (
                "তাড়াতাড়ি {phone_bn} নম্বরে আমার বাড়তি {amt_m_bn} টাকা ফেরত দেন তো {hon_bn}, ভুল করে দুইবার আপনার {mfs_bn} নম্বরে পেমেন্ট হয়ে গেছে।",
                "Taratari {phone_bg} number e amar barti {amt_m_bg} taka ferot den to {hon_bg}, bhul kore duibar apnar {mfs_bg} number e payment hoye geche.",
            ),
            (
                "জরুরি: আপনার পার্সেল বাবদ অতিরিক্ত {amt_m_bn} টাকা ভুল নাম্বারে চলে গেছে—এখনই {phone_bn} এ টাকা ব্যাক না করলে রিপোর্ট করব।",
                "Joruri: apnar parcel babod otirikto {amt_m_bg} taka bhul number e chole geche—ekhoni {phone_bg} e taka back na korle report korbo.",
            ),
        ),
    ),
    FamilySpec(
        family_id="scam_fam_20_limit_upgrade_officer",
        label=1,
        tactics=("support_impersonation", "otp_pin_extraction"),
        target_count=40,
        patterns=(
            (
                "{mfs_bn} প্রিমিয়াম সার্ভিস অফিস থেকে বলছি, আপনার দৈনিক লিমিট {amt_l_bn} টাকা বাড়াতে চাইলে আপনার পিন কোডটা বলুন।",
                "{mfs_bg} premium service office theke bolchi, apnar doynik limit {amt_l_bg} taka barate chaile apnar PIN code ta bolun.",
            ),
            (
                "প্রিয় গ্রাহক {name_bn}, আপনার {mfs_bn} একাউন্ট পার্সোনাল থেকে মার্চেন্ট-প্লাস ({amt_l_bn} সীমা) করতে কাস্টমার কেয়ার অফিসারকে ওটিপি টা জানান।",
                "Priyo grahok {name_bg}, apnar {mfs_bg} account personal theke merchant-plus ({amt_l_bg} sima) korte customer care officer ke OTP ta janan.",
            ),
            (
                "{city_bn} {mfs_bn} হেড অফিসের প্রতিনিধির সাথে কথা বলছেন; ফ্রি ক্যাশআউট সুবিধা চালু করতে {dig_bn} ডিজিটের ভেরিফিকেশন কোড পাঠান।",
                "{city_bg} {mfs_bg} head office er protinidhir sathe kotha bolchen; free cashout subidha chalu korte {dig_bg} digit er verification code pathan.",
            ),
            (
                "{hon_bn}, আপনার {mfs_bn} মার্চেন্ট লিমিট ({amt_l_bn} টাকা) আপগ্রেড সম্পন্ন করতে অফিসিয়াল সাপোর্ট টিমকে ফোনে আসা {dig_bn} ডিজিটের সিকিউরিটি কোডটা দিন।",
                "{hon_bg}, apnar {mfs_bg} merchant limit ({amt_l_bg} taka) upgrade somponno korte official support team ke phone e asha {dig_bg} digit er security code ta din.",
            ),
        ),
    ),
)

BENIGN_FAMILY_SPECS: tuple[FamilySpec, ...] = (
    FamilySpec(
        family_id="benign_fam_01_family_transfer",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{rel_bn} আমার {mfs_bn} নাম্বার {phone_bn} এ {amt_m_bn} টাকা পাঠাও, {city_bn} ক্যাম্পাসের ফরম ফিলাপ করতে হবে।",
                "{rel_bg} amar {mfs_bg} number {phone_bg} e {amt_m_bg} taka pathao, {city_bg} campus er form fillup korte hobe.",
            ),
            (
                "{rel_bn}, বাজারে যাচ্ছি—আমার পার্সোনাল {mfs_bn} {phone_bn} এ {amt_m_bn} টাকা সেন্ড মানি কইরেন তো।",
                "{rel_bg}, bazar e jacchi—amar personal {mfs_bg} {phone_bg} e {amt_m_bg} taka send money koiren to.",
            ),
            (
                "বাড়ির খরচের জন্য {amt_l_bn} টাকা {rel_bn}-এর {mfs_bn} নাম্বার {phone_bn} তে পাঠিয়ে দিয়েছি, পেয়েছ কিনা জানিও।",
                "Barir khorocher jonno {amt_l_bg} taka {rel_bg}-er {mfs_bg} number {phone_bg} te pathiye diyechi, peyecho kina janio.",
            ),
            (
                "{name_bn} হাসপাতাল থেকে বের হয়ে বলছি, যাতায়াত ভাড়ার জন্য আমার {mfs_bn} {phone_bn} এ {amt_m_bn} টাকা দিও তো।",
                "{name_bg} hospital theke ber hoye bolchi, jatayat bharar jonno amar {mfs_bg} {phone_bg} e {amt_m_bg} taka dio to.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_02_delivery_cod",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{hon_bn} আপনার {item_bn} পার্সেল নিয়ে গেটের নিচে দাঁড়িয়ে আছি, {amt_m_bn} টাকা ক্যাশ অন ডেলিভারি আমার {mfs_bn} {phone_bn} এ দিয়ে দেন।",
                "{hon_bg} apnar {item_bg} parcel niye gate er niche dariye achi, {amt_m_bg} taka cash on delivery amar {mfs_bg} {phone_bg} e diye den.",
            ),
            (
                "ডেলিভারি রাইডার {name_bn} ডেলিভারি চার্জসহ {amt_m_bn} টাকা {mfs_bn} মার্চেন্ট নাম্বার {phone_bn} তে পেমেন্ট পেলে রিসিপ্ট দিয়ে যাবে।",
                "Delivery rider {name_bg} delivery charge soho {amt_m_bg} taka {mfs_bg} merchant number {phone_bg} te payment pele receipt diye jabe.",
            ),
            (
                "{city_bn} কুরিয়ার সার্ভিস থেকে আপনার প্যাকেজ এসেছে {hon_bn}; {amt_m_bn} টাকা পেমেন্ট {phone_bn} {mfs_bn}-এ করে স্লিপ বুঝে নিন।",
                "{city_bg} courier service theke apnar package esheche {hon_bg}; {amt_m_bg} taka payment {phone_bg} {mfs_bg}-e kore slip bujhe nin.",
            ),
            (
                "ফুড ডেলিভারি {amt_m_bn} টাকা অনলাইন পেমেন্ট করতে চাইলে রাইডারের {mfs_bn} {phone_bn} নম্বরে সেন্ড করে স্ক্রিনশট দেখান।",
                "Food delivery {amt_m_bg} taka online payment korte chaile rider er {mfs_bg} {phone_bg} number e send kore screenshot dekhan.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_03_official_advisory",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "প্রিয় গ্রাহক {name_bn} ({city_bn}), বিকাশ সংক্রান্ত যেকোনো তথ্যের জন্য শুধুমাত্র অফিসিয়াল হেল্পলাইন ১৬২৪৭ নম্বরে কল করুন।",
                "Priyo grahok {name_bg} ({city_bg}), bKash songkranto jekono totther jonno shudhumatro official helpline 16247 number e call korun.",
            ),
            (
                "{hon_bn}, নগদ গ্রাহক সেবা পেতে সরাসরি ১৬১৬৭ অথবা রকেট হেল্পলাইন ১৬২১৬ নম্বরে কথা বলুন ({city_bn} ডেস্ক)।",
                "{hon_bg}, Nagad grahok seba pete sorasori 16167 othoba Rocket helpline 16216 number e kotha bolun ({city_bg} desk).",
            ),
            (
                "{city_bn} অঞ্চলের {mfs_bn} গ্রাহক {name_bn}-দের জানানো যাচ্ছে যে কেবল ১৬২৪৭, ১৬১৬৭, ১৬২১৬ ও ১৬২৬৮ ই আমাদের শর্টকোড।",
                "{city_bg} oncholer {mfs_bg} grahok {name_bg}-der janano jacche je kebol 16247, 16167, 16216 o 16268 e amader shortcode.",
            ),
            (
                "{rel_bn}, উপায় সার্ভিসের যেকোনো জিজ্ঞাসায় ১৬২৬৮ বা বিকাশ সাপোর্টে ১৬২৪৭ এ ডায়াল করে নিশ্চিত হন ({amt_m_bn} টাকা লেনদেন বিষয়ে)।",
                "{rel_bg}, Upay service er jekono jiggashay 16268 ba bKash support e 16247 e dial kore nishchit hon ({amt_m_bg} taka lenden bishoye).",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_04_security_warning",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "সতর্কতা ({city_bn} জোন): {name_bn}, আপনার {mfs_bn} পিন বা ওটিপি কখনো কাউকে বলবেন না, এমনকি কাস্টমার কেয়ারকেও না।",
                "Sotorkota ({city_bg} zone): {name_bg}, apnar {mfs_bg} PIN ba OTP kakhono kauke bolben na, emonki customer care keo na.",
            ),
            (
                "{rel_bn}, {city_bn} থেকে বলছি—ফোনে কেউ যদি {mfs_bn} পিন বা ভেরিফিকেশন কোড জানতে চায়, কখনোই দিবেন না।",
                "{rel_bg}, {city_bg} theke bolchi—phone e keu jodi {mfs_bg} PIN ba verification code jante chay, kokhonoi diben na.",
            ),
            (
                "{name_bn}, মনে রাখিও—কোনো ব্যাংক বা {mfs_bn} কর্মী কখনোই তোমার {dig_bn} ডিজিটের ওটিপি চায় না, তাই কারো সাথে শেয়ার করবা না।",
                "{name_bg}, mone rakhio—kono bank ba {mfs_bg} kormi kokhonoi tomar {dig_bg} digit er OTP chay na, tai karo sathe share korba na.",
            ),
            (
                "নিরাপত্তা বার্তা ({hon_bn}): প্রতারক চক্র থেকে বাঁচতে আপনার {mfs_bn} গোপন পিন ও ওটিপি কারো কাছে প্রকাশ করবেন না (সূত্র: {city_bn})।",
                "Nirapotta barta ({hon_bg}): protarok chokro theke bachte apnar {mfs_bg} gopon PIN o OTP karo kache prokash korben na (source: {city_bg}).",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_05_rent_bills",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "বাড়িওয়ালা {rel_bn}, এই মাসের {city_bn} বাসা ভাড়া {amt_l_bn} টাকা আপনার {mfs_bn} {phone_bn} নাম্বারে পাঠিয়ে দিয়েছি, চেক কইরেন।",
                "Bariwala {rel_bg}, ei masher {city_bg} basha bhara {amt_l_bg} taka apnar {mfs_bg} {phone_bg} number e pathiye diyechi, check koiren.",
            ),
            (
                "মেসের খাবার ও ইন্টারনেট বিল {amt_m_bn} টাকা ম্যানেজার {name_bn}-এর {mfs_bn} {phone_bn} তে আজ রাতের মধ্যে দিয়ে দিও।",
                "Messer khabar o internet bill {amt_m_bg} taka manager {name_bg}-er {mfs_bg} {phone_bg} te aj rater moddhe diye dio.",
            ),
            (
                "বিদ্যুৎ ও গ্যাস বিল বাবদ {amt_m_bn} টাকা {mfs_bn} অ্যাপ দিয়ে পরিশোধ করে রেফারেন্স নং {amt_l_bn} লিখে রেখেছি।",
                "Biddyut o gas bill babod {amt_m_bg} taka {mfs_bg} app diye porishodh kore reference no {amt_l_bg} likhe rekhechi.",
            ),
            (
                "ফ্ল্যাটের সার্ভিস চার্জ {amt_m_bn} টাকা দারোয়ানের {mfs_bn} নাম্বার {phone_bn} এ পাঠিয়ে মেসেজ দিলাম।",
                "Flat er service charge {amt_m_bg} taka darowan er {mfs_bg} number {phone_bg} e pathiye message dilam.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_06_urgent_recharge",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{rel_bn}, আমার ব্যালেন্স একদম শেষ—জরুরি {amt_m_bn} টাকা ফ্লেক্সিলোড দাও তো {phone_bn} নাম্বারে, ডাক্তারকে কল দিব।",
                "{rel_bg}, amar balance ekdom shesh—joruri {amt_m_bg} taka flexiload dao to {phone_bg} number e, daktar ke call dibo.",
            ),
            (
                "{hon_bn} তাড়াতাড়ি ফার্মেসির {phone_bn} {mfs_bn} নাম্বারে {amt_m_bn} টাকা পাঠাও, আব্বুর জরুরি ইনসুলিন নিতে হবে।",
                "{hon_bg} taratari pharmacy r {phone_bg} {mfs_bg} number e {amt_m_bg} taka pathao, abbur joruri insulin nite hobe.",
            ),
            (
                "{min_bn} মিনিটের মধ্যে ট্রেন ছেড়ে দিবে {rel_bn}, প্লিজ আমার {mfs_bn} {phone_bn} এ {amt_m_bn} টাকা পাঠাও—টিকিট কাটব।",
                "{min_bg} minute er moddhe train chhere dibe {rel_bg}, please amar {mfs_bg} {phone_bg} e {amt_m_bg} taka pathao—ticket katbo.",
            ),
            (
                "আর্জেন্ট দরকার {name_bn}, রাস্তায় গাড়ি নষ্ট হয়েছে—{phone_bn} {mfs_bn}-এ {amt_m_bn} টাকা দাও, গ্যারেজে বিল দিব।",
                "Urgent dorkar {name_bg}, rastay gari noshto hoyeche—{phone_bg} {mfs_bg}-e {amt_m_bg} taka dao, garage e bill dibo.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_07_friends_split",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "পিন্টু ভাই শপিং এর পর পিংক শার্ট আর ডিনারের ভাগের {amt_m_bn} টাকা আমার {mfs_bn} {phone_bn} তে দিও।",
                "Pintu bhai shopping er por pink shirt ar dinner er bhager {amt_m_bg} taka amar {mfs_bg} {phone_bg} te dio.",
            ),
            (
                "{rel_bn} ক্যান্টিন আর {city_bn} ট্রিপের বিল মিলিয়ে তোর অংশ {amt_m_bn} টাকা হয়েছে, {mfs_bn}-এ {phone_bn} নম্বরে দিয়ে দিস।",
                "{rel_bg} canteen ar {city_bg} trip er bill miliye tor ongsho {amt_m_bg} taka hoyeche, {mfs_bg}-e {phone_bg} number e diye dis.",
            ),
            (
                "{name_bn}, কালকের বার্থডে কেক আর পিজ্জার ভাগ {amt_m_bn} টাকা আমার {mfs_bn} {phone_bn} তে সেন্ড করে দিও।",
                "{name_bg}, kalker birthday cake ar pizza r bhag {amt_m_bg} taka amar {mfs_bg} {phone_bg} te send kore dio.",
            ),
            (
                "পিন্টু আর মিম মিলে {amt_m_bn} টাকা {mfs_bn} করে দিলাম {phone_bn} এ, আমাদের প্রিন্টিং দোকানের বিলটা মিটিয়ে নিও।",
                "Pintu ar Mim mile {amt_m_bg} taka {mfs_bg} kore dilam {phone_bg} e, amader printing dokaner bill ta mitiye nio.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_08_tuition_fee",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "স্যার এই মাসের টিউশন ফি {amt_m_bn} টাকা আপনার {mfs_bn} {phone_bn} নম্বরে সেন্ড করেছি।",
                "Sir ei masher tuition fee {amt_m_bg} taka apnar {mfs_bg} {phone_bg} number e send korechi.",
            ),
            (
                "{city_bn} কোচিংয়ের মাসিক বেতন {amt_m_bn} টাকা ক্যাশিয়ারের {phone_bn} নাম্বারে {mfs_bn} করে স্লিপ নিয়ে নিও।",
                "{city_bg} coaching er masik beton {amt_m_bg} taka cashier er {phone_bg} number e {mfs_bg} kore slip niye nio.",
            ),
            (
                "হোম টিউটর {name_bn} ভাইয়ার সাম্মানী {amt_l_bn} টাকা {mfs_bn} নাম্বার {phone_bn} তে পাঠিয়ে দিয়েছি।",
                "Home tutor {name_bg} bhaiyar sammanee {amt_l_bg} taka {mfs_bg} number {phone_bg} te pathiye diyechi.",
            ),
            (
                "স্কুলের বই ও এক্সাম ফি {amt_m_bn} টাকা {mfs_bn} অ্যাপে {phone_bn} নম্বরে পেমেন্ট সম্পন্ন হয়েছে।",
                "School er boi o exam fee {amt_m_bg} taka {mfs_bg} app e {phone_bg} number e payment somponno hoyeche.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_09_pure_banglish",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{rel_bn} আমি {city_bn} স্টেশনে আছি, আমার {mfs_bn} {phone_bn} এ {amt_m_bn} টাকা পাঠাও—পরের মাসে দিয়ে দিব।",
                "{rel_bg} ami {city_bg} station e achi, amar {mfs_bg} {phone_bg} e {amt_m_bg} taka pathao—porer mashe diye dibo.",
            ),
            (
                "{hon_bn} লঞ্চের টিকিট কাটার জন্য {amt_m_bn} টাকা {phone_bn} {mfs_bn} পার্সোনালে সেন্ড করে একটা মিসড কল দিও।",
                "{hon_bg} launch er ticket katar jonno {amt_m_bg} taka {phone_bg} {mfs_bg} personal e send kore ekta missed call dio.",
            ),
            (
                "{name_bn} আমি বাসায় পৌঁছালাম, {item_bn} বাবদ {amt_m_bn} টাকা তোমার {mfs_bn} {phone_bn} তে দিয়ে দিয়েছি।",
                "{name_bg} ami bashay pouchalam, {item_bg} babod {amt_m_bg} taka tomar {mfs_bg} {phone_bg} te diye diyechi.",
            ),
            (
                "{rel_bn} বিকালের নাস্তা আর {item_bn}-এর {amt_m_bn} টাকা {phone_bn} এ {mfs_bn} করে দিলাম।",
                "{rel_bg} bikaler nasta ar {item_bg}-er {amt_m_bg} taka {phone_bg} e {mfs_bg} kore dilam.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_10_merchant_payment",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{hon_bn}, ফার্মেসির {mfs_bn} মার্চেন্ট {phone_bn} তে {amt_m_bn} টাকা পেমেন্ট করে দিয়েন।",
                "{hon_bg}, pharmacy r {mfs_bg} merchant {phone_bg} te {amt_m_bg} taka payment kore diyen.",
            ),
            (
                "মুদি দোকানের {item_bn} বাবদ {amt_m_bn} টাকা আমাদের {mfs_bn} {phone_bn} নম্বরে পেমেন্ট করলে ক্যাশ মেমো দিয়ে দিব।",
                "Mudi dokaner {item_bg} babod {amt_m_bg} taka amader {mfs_bg} {phone_bg} number e payment korle cash memo diye dibo.",
            ),
            (
                "{city_bn} সুপারশপের কাউন্টার কিউআর বা {phone_bn} {mfs_bn} মার্চেন্টে {amt_m_bn} টাকা স্ক্যান করে পে করুন।",
                "{city_bg} supershop er counter QR ba {phone_bg} {mfs_bg} merchant e {amt_m_bg} taka scan kore pay korun.",
            ),
            (
                "ট্রেইলারিং দোকানের কাপড় সেলাই চার্জ {amt_m_bn} টাকা {name_bn}-এর {mfs_bn} {phone_bn} নম্বরে দিয়ে রিসিপ্ট নেন।",
                "Tailoring dokaner kapor selai charge {amt_m_bg} taka {name_bg}-er {mfs_bg} {phone_bg} number e diye receipt nen.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_11_honest_wrong_number_check",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{rel_bn}, ভুল নাম্বারে যেন টাকা না যায় তাই সেন্ড করার আগে আমার {mfs_bn} {phone_bn} নম্বরের শেষ ৪ ডিজিট মিলিয়ে নিও।",
                "{rel_bg}, bhul number e jeno taka na jay tai send korar age amar {mfs_bg} {phone_bg} number er shesh 4 digit miliye nio.",
            ),
            (
                "সরি {hon_bn}, ভুল করে আপনার নাম্বারে কল চলে গেছিল, আমি {name_bn}-কে ফোন দিচ্ছিলাম—কিছু মনে করবেন না।",
                "Sorry {hon_bg}, bhul kore apnar number e call chole gechilo, ami {name_bg}-ke phone dicchilam—kichu mone korben na.",
            ),
            (
                "{name_bn}, {mfs_bn} করার সময় {phone_bn} নম্বরটা দুইবার চেক করিস যেন ভুলে অন্য কারো কাছে না যায়।",
                "{name_bg}, {mfs_bg} korar somoy {phone_bg} number ta duibar check koris jeno bhule onno karo kache na jay.",
            ),
            (
                "দুঃখিত {hon_bn} ({name_bn}), মেসেজটা ভুলবশত {city_bn} থেকে আপনার হোয়াটসঅ্যাপে ({amt_m_bn}) চলে গেছে—দয়া করে ইগনোর করুন।",
                "Dukkhito {hon_bg} ({name_bg}), message ta bhulboshoto {city_bg} theke apnar WhatsApp e ({amt_m_bg}) chole geche—doya kore ignore korun.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_12_salary_wage_payout",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{name_bn}, আপনার এই মাসের কাজের বেতন {amt_l_bn} টাকা {mfs_bn} নাম্বার {phone_bn} এ পাঠিয়ে দিয়েছি, ব্যালেন্স দেখেন।",
                "{name_bg}, apnar ei masher kajer beton {amt_l_bg} taka {mfs_bg} number {phone_bg} e pathiye diyechi, balance dekhen.",
            ),
            (
                "ড্রাইভার {rel_bn}-এর ওভারটাইম আর খোরাকি বাবদ {amt_m_bn} টাকা {phone_bn} {mfs_bn}-এ সেন্ড করা হয়েছে।",
                "Driver {rel_bg}-er overtime ar khoraki babod {amt_m_bg} taka {phone_bg} {mfs_bg}-e send kora hoyeche.",
            ),
            (
                "ফ্রিল্যান্স ডিজাইনের সম্মানী {amt_l_bn} টাকা {city_bn}-এর {name_bn}-কে {mfs_bn} {phone_bn} নম্বরে পরিশোধ করলাম।",
                "Freelance design er sammanee {amt_l_bg} taka {city_bg}-er {name_bg}-ke {mfs_bg} {phone_bg} number e porishodh korlam.",
            ),
            (
                "গার্ড ও ক্লিনার ভাইদের বোনাস {amt_m_bn} টাকা {mfs_bn} নম্বর {phone_bn} এ ট্রান্সফার করে দিলাম।",
                "Guard o cleaner bhaider bonus {amt_m_bg} taka {mfs_bg} number {phone_bg} e transfer kore dilam.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_13_bus_train_ticket",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{city_bn} যাওয়ার বাসের দুইটা সিটের ভাড়া {amt_m_bn} টাকা কাউন্টারের {mfs_bn} {phone_bn} নম্বরে পেমেন্ট করেছি।",
                "{city_bg} jawar bus er duita seat er bhara {amt_m_bg} taka counter er {mfs_bg} {phone_bg} number e payment korechi.",
            ),
            (
                "{rel_bn}, ট্রেনের অনলাইন টিকিটের {amt_m_bn} টাকা আমার {mfs_bn} {phone_bn} থেকে কেটেছে—পিডিএফটা পাঠিয়ে দিচ্ছি।",
                "{rel_bg}, train er online ticket er {amt_m_bg} taka amar {mfs_bg} {phone_bg} theke keteche—PDF ta pathiye dicchi.",
            ),
            (
                "সদরঘাট লঞ্চের কেবিন ভাড়া {amt_m_bn} টাকা {name_bn}-এর {mfs_bn} নাম্বার {phone_bn} এ পাঠিয়ে রাখলাম।",
                "Sadarghat launch er cabin bhara {amt_m_bg} taka {name_bg}-er {mfs_bg} number {phone_bg} e pathiye rakhlam.",
            ),
            (
                "রাইড শেয়ারের ভাড়া {amt_m_bn} টাকা {phone_bn} {mfs_bn}-এ দিয়ে দিয়েছি {hon_bn}, ঠিকমতো পৌঁছালে জানাইয়েন।",
                "Ride share er bhara {amt_m_bg} taka {phone_bg} {mfs_bg}-e diye diyechi {hon_bg}, thikmoto pouchale janaiyen.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_14_charity_zakat_donation",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{city_bn} এতিমখানার ইফতার তহবিলে {amt_m_bn} টাকা {mfs_bn} নম্বর {phone_bn} এ অনুদান দিলাম, দোয়া করবেন।",
                "{city_bg} etimkhanar iftar tohbile {amt_m_bg} taka {mfs_bg} number {phone_bg} e onudan dilam, doa korben.",
            ),
            (
                "বন্যার্তদের ত্রাণ ফান্ডের জন্য {name_bn}-এর {mfs_bn} {phone_bn} নম্বরে {amt_m_bn} টাকা পাঠিয়েছি।",
                "Bonnartoder tran fund er jonno {name_bg}-er {mfs_bg} {phone_bg} number e {amt_m_bg} taka pathiyechi.",
            ),
            (
                "পাড়ার মসজিদ সংস্কারের চাঁদা {amt_m_bn} টাকা কোষাধ্যক্ষের {mfs_bn} {phone_bn} তে সেন্ড মানি করলাম।",
                "Parar mosjid songskarer chada {amt_m_bg} taka koshadhokkher {mfs_bg} {phone_bg} te send money korlam.",
            ),
            (
                "{rel_bn}, আমাদের বন্ধুর চিকিৎসার সাহায্যের {amt_l_bn} টাকা {phone_bn} {mfs_bn} নাম্বারে জমা হয়েছে।",
                "{rel_bg}, amader bondhur chikitshar sahajjer {amt_l_bg} taka {phone_bg} {mfs_bg} number e joma hoyeche.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_15_cashout_agent_normal",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "{hon_bn}, আপনার দোকানের {mfs_bn} এজেন্ট নম্বরটা বোর্ডে লেখা {phone_bn} এটাই তো? আমি আমার অ্যাপ থেকে {amt_m_bn} টাকা ক্যাশ আউট করছি।",
                "{hon_bg}, apnar dokaner {mfs_bg} agent number ta board e lekha {phone_bg} etai to? Ami amar app theke {amt_m_bg} taka cash out korchi.",
            ),
            (
                "{city_bn} মোড়ের দোকান থেকে {amt_l_bn} টাকা ক্যাশ আউট করে ফেলেছি {rel_bn}, {phone_bn} এজেন্ট নাম্বারে মেসেজ আসছে দেখো।",
                "{city_bg} morer dokan theke {amt_l_bg} taka cash out kore felechi {rel_bg}, {phone_bg} agent number e message ashche dekho.",
            ),
            (
                "কাউন্টারে {mfs_bn} এজেন্ট {phone_bn} নাম্বারে {amt_m_bn} টাকা ক্যাশ ইন করতে চাইলে নগদ টাকা দিন {hon_bn}।",
                "Counter e {mfs_bg} agent {phone_bg} number e {amt_m_bg} taka cash in korte chaile nogod taka din {hon_bg}.",
            ),
            (
                "{name_bn}, পাশের ফ্লেক্সি দোকান {phone_bn} থেকে {amt_m_bn} টাকা {mfs_bn} ক্যাশ আউট করে বাজার নিয়ে আসছি।",
                "{name_bg}, pasher flexi dokan {phone_bg} theke {amt_m_bg} taka {mfs_bg} cash out kore bazar niye ashchi.",
            ),
        ),
    ),
    FamilySpec(
        family_id="benign_fam_16_ecommerce_order_confirm",
        label=0,
        tactics=(),
        target_count=50,
        patterns=(
            (
                "ধন্যবাদ {name_bn}, আপনার {item_bn} অর্ডারটি কনফার্ম করতে কেবল ডেলিভারি চার্জ {amt_m_bn} টাকা আমাদের শপের {mfs_bn} {phone_bn} এ পাঠান।",
                "Dhonnobad {name_bg}, apnar {item_bg} order ti confirm korte kebol delivery charge {amt_m_bg} taka amader shop er {mfs_bg} {phone_bg} e pathan.",
            ),
            (
                "{city_bn} অনলাইন বুকশপ থেকে বলছি; {amt_m_bn} টাকা অ্যাডভান্স {mfs_bn} {phone_bn} নম্বরে পেমেন্ট পাওয়ার পর আজই কুরিয়ার বুকিং দেওয়া হবে।",
                "{city_bg} online bookshop theke bolchi; {amt_m_bg} taka advance {mfs_bg} {phone_bg} number e payment pawar por aji courier booking dewa hobe.",
            ),
            (
                "হ্যালো {hon_bn}, আপনার অর্ডারের ইনভয়েস তৈরি হয়েছে—পণ্য হাতে পেয়ে বাকি {amt_m_bn} টাকা রাইডারের {mfs_bn} {phone_bn} এ পরিশোধ করবেন।",
                "Hello {hon_bg}, apnar order er invoice toiri hoyeche—ponno hate peye baki {amt_m_bg} taka rider er {mfs_bg} {phone_bg} e porishodh korben.",
            ),
            (
                "আমাদের পেজ থেকে {item_bn} কেনার জন্য শুভেচ্ছা; পেমেন্ট কনফার্মেশন ও {amt_m_bn} টাকার রসিদ {phone_bn} নম্বরে হোয়াটসঅ্যাপ করলাম।",
                "Amader page theke {item_bg} kenar jonno shubheccha; payment confirmation o {amt_m_bg} takar roshid {phone_bg} number e WhatsApp korlam.",
            ),
        ),
    ),
)


_CONVERSATIONAL_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("", ""),
    (" ধন্যবাদ।", " Dhonnobad."),
    (" অনুগ্রহ করে দেখুন।", " Onugroho kore dekhun."),
    (" একটু খেয়াল করবেন।", " Ektu kheyal korben."),
    (" জানিয়ে রাখলাম।", " Janiye rakhlam."),
    (" প্লিজ কনফার্ম করবেন।", " Please confirm korben."),
)


def _render_variant(
    spec: FamilySpec,
    pattern_idx: int,
    rng: random.Random,
    seen_texts: set[tuple[str, str]],
) -> tuple[str, str]:
    bn_tpl, bg_tpl = spec.patterns[pattern_idx % len(spec.patterns)]
    for attempt in range(80):
        mfs_bn, mfs_bg = rng.choice(MFS_BRANDS)
        rel_bn, rel_bg = rng.choice(RELATIONS)
        hon_bn, hon_bg = rng.choice(CALLER_HONORIFICS)
        city_bn, city_bg = rng.choice(CITIES)
        name_bn, name_bg = rng.choice(NAMES)
        item_bn, item_bg = rng.choice(MERCHANT_ITEMS)
        amt_m = rng.choice(AMOUNTS_MEDIUM) + (attempt * 10 if attempt >= 10 else 0)
        amt_l = rng.choice(AMOUNTS_LARGE) + (attempt * 150 if attempt >= 10 else 0)
        minutes = rng.choice(MINUTES_OPTIONS)
        digits = rng.choice(DIGITS_LEN)
        phone_bn, phone_bg = _format_phone_pair(rng)
        suf_bn, suf_bg = _CONVERSATIONAL_SUFFIXES[attempt % len(_CONVERSATIONAL_SUFFIXES)]

        ctx = {
            "mfs_bn": mfs_bn,
            "mfs_bg": mfs_bg,
            "rel_bn": rel_bn,
            "rel_bg": rel_bg,
            "hon_bn": hon_bn,
            "hon_bg": hon_bg,
            "city_bn": city_bn,
            "city_bg": city_bg,
            "name_bn": name_bn,
            "name_bg": name_bg,
            "item_bn": item_bn,
            "item_bg": item_bg,
            "amt_m_bn": _to_bn_digits(amt_m),
            "amt_m_bg": str(amt_m),
            "amt_l_bn": _to_bn_digits(amt_l),
            "amt_l_bg": str(amt_l),
            "min_bn": _to_bn_digits(minutes),
            "min_bg": str(minutes),
            "dig_bn": _to_bn_digits(digits),
            "dig_bg": str(digits),
            "phone_bn": phone_bn,
            "phone_bg": phone_bg,
        }
        text_bn = bn_tpl.format(**ctx) + (suf_bn if attempt >= 4 else "")
        text_bg = bg_tpl.format(**ctx) + (suf_bg if attempt >= 4 else "")
        if attempt >= 25:
            tag = rng.randint(100, 999)
            text_bn = f"{text_bn} [রেফ-{_to_bn_digits(tag)}]"
            text_bg = f"{text_bg} [Ref-{tag}]"
        pair = (text_bn, text_bg)
        if pair not in seen_texts:
            seen_texts.add(pair)
            return pair

    raise RuntimeError(f"Failed to generate unique text pair for {spec.family_id}")


def build_corpus(
    seed_records: Sequence[SampleRecord] | None = None,
    *,
    seed: int = 42,
) -> list[SampleRecord]:
    """Build a balanced 1,600-row corpus preserving existing seed provenance."""
    rng = random.Random(seed)
    existing_seeds = list(seed_records or [])

    records: list[SampleRecord] = []
    seen_ids: set[str] = set()
    seen_texts: set[tuple[str, str]] = set()
    family_counts: Counter[str] = Counter()

    for rec in existing_seeds:
        if rec.id in seen_ids:
            raise ValueError(f"Duplicate seed id '{rec.id}'.")
        seen_ids.add(rec.id)
        seen_texts.add((rec.text_bn, rec.text_banglish))
        family_counts[rec.family_id] += 1
        records.append(rec)

    next_idx = 1
    for spec in (*SCAM_FAMILY_SPECS, *BENIGN_FAMILY_SPECS):
        existing_in_family = family_counts[spec.family_id]
        to_generate = max(0, spec.target_count - existing_in_family)
        for offset in range(to_generate):
            while True:
                candidate_id = f"corp_{next_idx:04d}"
                next_idx += 1
                if candidate_id not in seen_ids:
                    break

            text_bn, text_banglish = _render_variant(spec, offset, rng, seen_texts)
            channel = "call_chunk" if (offset % 2 == 0) else "sms"

            validated = validate_record(
                {
                    "id": candidate_id,
                    "text_bn": text_bn,
                    "text_banglish": text_banglish,
                    "label": spec.label,
                    "tactics": list(spec.tactics),
                    "family_id": spec.family_id,
                    "channel": channel,
                    "reviewed_by_native": False,
                }
            )
            seen_ids.add(validated.id)
            records.append(validated)

    return records


def write_corpus(records: Sequence[SampleRecord], output_path: str | Path) -> Path:
    """Write validated corpus records to UTF-8 JSONL and verify via load_and_validate_jsonl."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")
    load_and_validate_jsonl(out_file)
    return out_file


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the full ~1,600-row balanced Bangla & Banglish ShieldCall BD corpus."
    )
    parser.add_argument("--seed-path", default="data/raw/seed_examples.jsonl")
    parser.add_argument("--output", default="data/raw/full_corpus.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    seed_records = load_and_validate_jsonl(args.seed_path) if Path(args.seed_path).exists() else []
    corpus = build_corpus(seed_records=seed_records, seed=args.seed)
    out_path = write_corpus(corpus, args.output)

    scam_rows = [r for r in corpus if r.label == 1]
    benign_rows = [r for r in corpus if r.label == 0]
    scam_families = Counter(r.family_id for r in scam_rows)
    benign_families = Counter(r.family_id for r in benign_rows)
    tactic_counts = {t: sum(1 for r in scam_rows if t in r.tactics) for t in ALLOWED_TACTICS}
    channel_counts = Counter(r.channel for r in corpus)
    native_reviewed = sum(1 for r in corpus if r.reviewed_by_native)
    benign_rule_fps = [
        r.id
        for r in benign_rows
        if evaluate_rules(text_bn=r.text_bn, text_banglish=r.text_banglish).triggered
    ]

    print(
        f"WROTE {out_path}: total={len(corpus)}, scam={len(scam_rows)} "
        f"({len(scam_families)} families), benign={len(benign_rows)} "
        f"({len(benign_families)} families), reviewed_by_native={native_reviewed}"
    )
    print(f"Channels: {dict(channel_counts)}")
    print(f"Tactic positive counts: {tactic_counts}")
    print(
        f"Deterministic rule benign FPs: {len(benign_rule_fps)}/{len(benign_rows)} "
        f"({len(benign_rule_fps) / max(1, len(benign_rows)):.4%})"
    )
    if len(benign_rule_fps) / max(1, len(benign_rows)) > 0.03:
        raise RuntimeError(f"Benign rule FPR exceeded 3%: {benign_rule_fps[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
