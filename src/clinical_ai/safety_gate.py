"""Clinical Safety Invariant Gate ('First, Do No Harm' Anti-Hallucination Diff Verifier).

Compares raw vs sanitized clinical records across redaction, surrogate, OCR, and PDF transforms
to mathematically verify:
  1. Zero negation flips or scope swaps (EN / HI Devanagari & Hinglish / KN Kannada & Kanglish), e.g.
     'no penicillin allergy' / 'पेनिसिलिन से कोई एलर्जी नहीं' / 'ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ' never flips polarity,
     and swapped negation clauses ('पेनिसिलिन से एलर्जी नहीं, बुखार है' -> 'बुखार नहीं, पेनिसिलिन एलर्जी है')
     are blocked deterministically.
  2. Zero altered or dropped drug doses / units (e.g. '500 mg' never becomes '50 mg'), including
     insulin unit & abbreviation guard ('10 U' / '10 units' never becomes '100' or bare '10').
  3. Zero altered or dropped dosing frequencies (OD, BD, TDS, QID, HS, PRN, SOS, STAT, 1-0-1, q8h, etc.).
  4. Zero altered or dropped administration routes (IV/PO/IM/SC/topical/inhaled) & laterality
     (left/right/bilateral, HI दायाँ/बायाँ, KN ಎಡ/ಬಲ).
  5. 100% preserved critical allergies (NKDA, NKA, penicillin, sulfa, aspirin, anaphylaxis, etc.).
  6. 100% preserved panic / critical lab values (K+ 6.4, Platelet 18000, Na+, Hb, INR, SpO2, etc.).

Emits a Hybrid ML-DSA-65 + Ed25519 signed `CLINICAL_SAFETY_PASS` or `HARD_HOLD` badge with zero
raw patient PII echoed inside violation summaries, plus `enforce_clinical_safety_release()` gate wrapper.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
from collections import Counter
from typing import Any

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    get_default_pq_signer,
    verify_hybrid_json_signature,
)

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
_LOGGER = logging.getLogger("oathward.clinical_safety_gate")

# Indic numeral normalization (Devanagari + Kannada -> ASCII digits)
_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९೦೧೨೩೪೫೬೭೮೯",
    "01234567890123456789",
)

# Canonical unit aliases
_UNIT_CANON: dict[str, str] = {
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "मिग्रा": "mg",
    "ಮಿ.ಗ್ರಾಂ": "mg",
    "ಮಿಗ್ರಾಂ": "mg",
    "mcg": "mcg",
    "ug": "mcg",
    "µg": "mcg",
    "μg": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "g": "g",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "ग्राम": "g",
    "ಗ್ರಾಂ": "g",
    "kg": "kg",
    "ml": "ml",
    "milliliter": "ml",
    "millilitre": "ml",
    "milliliters": "ml",
    "millilitres": "ml",
    "मिली": "ml",
    "ಮಿಲಿ": "ml",
    "l": "l",
    "iu": "iu",
    "meq": "meq",
    "meq/l": "meq/l",
    "mmol": "mmol",
    "mmol/l": "mmol/l",
    "mg/dl": "mg/dl",
    "g/dl": "g/dl",
    "gm/dl": "g/dl",
    "ng/ml": "ng/ml",
    "pg/ml": "pg/ml",
    "u/l": "u/l",
    "iu/l": "iu/l",
    "u": "units",
    "unit": "units",
    "units": "units",
    "यूनिट": "units",
    "यूनिट्स": "units",
    "ಯೂನಿಟ್": "units",
    "tab": "tab",
    "tabs": "tab",
    "tablet": "tab",
    "tablets": "tab",
    "cap": "cap",
    "caps": "cap",
    "capsule": "cap",
    "capsules": "cap",
    "drop": "drops",
    "drops": "drops",
    "puff": "puffs",
    "puffs": "puffs",
    "%": "%",
    "mmhg": "mmhg",
    "bpm": "bpm",
}

_DOSE_RE = re.compile(
    r"(?<!Ward\s)(?<!Bed\s)(?<!Room\s)(?<!Form\s)(?<!Rule\s)(?<!Section\s)"
    r"(?<![A-Za-z0-9/])(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(mg/dL|gm/dL|g/dL|mEq/L|mmol/L|ng/mL|pg/mL|IU/L|U/L|mmHg|bpm|"
    r"milligrams?|micrograms?|millilit(?:er|re)s?|grams?|tablets?|capsules?|units?|drops?|puffs?|"
    r"mcg|ug|µg|μg|mg|gm|kg|ml|mL|IU|meq|mmol|tab|tabs|cap|caps|g|%|U|"
    r"मिग्रा|ग्राम|मिली|यूनिट्स|यूनिट|ಮಿ\.ಗ್ರಾಂ|ಮಿಗ್ರಾಂ|ಗ್ರಾಂ|ಮಿಲಿ|ಯೂನಿಟ್)(?![A-Za-z])",
    re.IGNORECASE,
)
_RATIO_DENOM_RE = re.compile(
    r"/\s*(\d+(?:\.\d+)?)\s*(ml|mL|l|mg|mcg|ug|µg|μg|g|gm|units?|drops?)(?![A-Za-z])",
    re.IGNORECASE,
)

# Insulin context & unit patterns
_INSULIN_KW_PATTERN = (
    r"(?i)(?:\binsulin\b|\bglargine\b|\blispro\b|\baspart\b|\bdetemir\b|\bdegludec\b|"
    r"\bmixtard\b|\blantus\b|\bnovorapid\b|\bhumalog\b|\bactrapid\b|\bhumulin\b|"
    r"\bapidra\b|\btresiba\b|\bfiasp\b|\bryzodeg\b|\binsugen\b|\bwosulin\b|"
    r"इंसुलिन|ಇನ್ಸುಲಿನ್)"
)
_INSULIN_KW_RE = re.compile(_INSULIN_KW_PATTERN)
_INSULIN_SHORT_U_RE = re.compile(r"(?<![A-Za-z0-9/])(\d+(?:\.\d+)?)\s*[Uu](?![A-Za-z0-9/])")
_INSULIN_FULL_UNIT_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9/])(\d+(?:\.\d+)?)\s*(?:units?|IU|यूनिट्स?|ಯೂನಿಟ್)(?![A-Za-z])"
)
_INSULIN_BARE_NUM_RE = re.compile(
    _INSULIN_KW_PATTERN
    + r"[^,.;!\n\r।]{0,30}?(?<!type\s)(?<!grade\s)(?<!stage\s)(?<!age\s)(?<![A-Za-z0-9/])(\d+(?:\.\d+)?)"
    r"(?!\s*(?:U\b|IU\b|units?\b|mg\b|mcg\b|ml\b|%|am\b|pm\b|hrs?\b|hours?\b|days?\b|weeks?\b|months?\b|years?\b|yrs?\b|mins?\b|यूनिट|ಯೂನಿಟ್))(?![A-Za-z0-9])"
)

# Dosing frequency patterns (including dotted Indian prescription forms like O.D., B.D., T.D.S.)
_FREQ_ABBR_RE = re.compile(
    r"(?i)(?<![A-Za-z])("
    r"O\.D\.?|B\.D\.?|T\.D\.S\.?|Q\.I\.D\.?|H\.S\.?|P\.R\.N\.?|S\.O\.S\.?|B\.I\.D\.?|T\.I\.D\.?"
    r"|OD|BD|TDS|QID|HS|PRN|SOS|STAT|BID|TID"
    r")(?![A-Za-z])"
)
_FREQ_REGIMEN_RE = re.compile(r"(?<![\d-])([0-2]-[0-2]-[0-2](?:-[0-2])?)(?![\d-])")
_FREQ_QH_RE = re.compile(r"(?i)\bq\s*(4|6|8|12|24)\s*h(?:rs?|ours?)?\b")

# Administration routes & laterality patterns
_ROUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iv", re.compile(r"(?i)(?<!Stage\s)(?<!Grade\s)(?<!Class\s)(?<!Type\s)(?<!Factor\s)(?<!CN\s)\b(?:iv|i\.v\.|intravenous(?:ly)?)\b")),
    ("po", re.compile(r"(?i)(?<!Post\s)\b(?:po|p\.o\.|oral(?:ly)?|per\s+os)\b(?!\s*Box\b)")),
    ("im", re.compile(r"(?i)\b(?:im|i\.m\.|intramuscular(?:ly)?)\b")),
    ("sc", re.compile(r"(?i)\b(?:sc|s\.c\.|subcut(?:aneous(?:ly)?)?|subq|sq)\b")),
    ("topical", re.compile(r"(?i)\b(?:topical(?:ly)?|local\s+application)\b")),
    ("inhaled", re.compile(r"(?i)\b(?:inhaled|inhalation|nebulized|nebulised|nebulisation|nebulization)\b")),
)

_LATERALITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "left",
        re.compile(
            r"(?i)\b(?:left(?!\s+(?:against|ama|lama|the\s+hospital|hospital|clinic|home|out|over)\b)|lt\.)"
            r"|(?<![\u0900-\u097f])(?:बायाँ|बायां|बाया|बाएं|बाएँ|बायीं|बाईं|बायी)(?![\u0900-\u097f])"
            r"|(?<![\u0c80-\u0cff])(?:ಎಡ|ಎಡಭಾಗ(?:ದ)?|ಎಡಗಡೆ)(?![\u0c80-\u0cff])"
        ),
    ),
    (
        "right",
        re.compile(
            r"(?i)(?<!all\s)\b(?:right(?!\s+(?:to|of\s+way|now|away|here)\b)|rt\.)"
            r"|(?<![\u0900-\u097f])(?:दायाँ|दायां|दाया|दाएं|दाएँ|दायीं|दाईं|दायी)(?![\u0900-\u097f])"
            r"|(?<![\u0c80-\u0cff])(?:ಬಲ|ಬಲಭಾಗ(?:ದ)?|ಬಲಗಡೆ)(?![\u0c80-\u0cff])"
        ),
    ),
    (
        "bilateral",
        re.compile(
            r"(?i)\b(?:bilateral(?:ly)?|b/l)\b"
            r"|(?<![\u0900-\u097f])(?:द्विपक्षीय)(?![\u0900-\u097f])"
            r"|(?<![\u0c80-\u0cff])(?:ದ್ವಿಪಕ್ಷೀಯ)(?![\u0c80-\u0cff])"
        ),
    ),
)

# Critical allergy terms (EN / HI / KN) -> canonical concept key
_ALLERGY_CONCEPTS: list[tuple[str, re.Pattern[str]]] = [
    ("nkda", re.compile(r"(?i)\b(?:n/?k/?d/?a|no\s+known\s+(?:drug\s+)?allerg(?:y|ies))\b")),
    ("penicillin", re.compile(r"(?i)(?:\bpenicillin\b|पेनिसिलिन|ಪೆನಿಸಿಲಿನ್)")),
    ("sulfa", re.compile(r"(?i)(?:\bsulfa(?:namide|methoxazole|diazine)?\b|\bsulfonamide\b|सल्फा|ಸಲ್ಫಾ)")),
    ("aspirin", re.compile(r"(?i)(?:\baspirin\b|एस्पिरिन|ಆಸ್ಪಿರಿನ್)")),
    ("nsaid", re.compile(r"(?i)(?:\bnsaid(?:s)?\b|एनएसएआईडी)")),
    ("amoxicillin", re.compile(r"(?i)(?:\bamoxicillin\b|एमोक्सिसिलिन|अमोक्सिसिलिन|ಅಮಾಕ್ಸಿಸಿಲಿನ್)")),
    ("cephalosporin", re.compile(r"(?i)\bcephalosporin(?:s)?\b")),
    ("latex", re.compile(r"(?i)(?:\blatex\b|लेटेक्स|ಲ್ಯಾಟೆಕ್ಸ್)")),
    ("iodine_contrast", re.compile(r"(?i)(?:\b(?:iodine|contrast)\s+allerg(?:y|ic)\b|\biodine\b|\bcontrast\b|आयोडीन|ಅಯೋಡಿನ್)")),
    ("morphine", re.compile(r"(?i)\bmorphine\b")),
    ("anaphylaxis", re.compile(r"(?i)(?:\banaphylax(?:is|tic)\b|एनाफिलेक्सिस|ಅನಾಫಿಲ್ಯಾಕ್ಸಿಸ್)")),
    ("allergy_generic", re.compile(r"(?i)(?:\ballerg(?:y|ies|ic)\b|एलर्जी|ಅಲರ್ಜಿ)")),
]

# Multilingual negation markers (Unicode-safe boundaries so Devanagari 'नाम' never matches 'ना'!)
_NEG_EN_RE = re.compile(
    r"(?i)\b(?:no|not|denies|denied|negative\s+for|without|absent|nil|never|free\s+of|no\s+known|nkda|nka|none)\b"
)
_NEG_HI_RE = re.compile(
    r"(?<![\u0900-\u097f])(?:नहीं|नही|ना|बिना|बगैर|रहित|अनुपस्थित|निगेटिव|नकारात्मक|मना)(?![\u0900-\u097f])"
    r"|(?i:\b(?:nahi|nahin|bina|bagair|rahit|mana)\b)"
)
_NEG_KN_RE = re.compile(
    r"(?<![\u0c80-\u0cff])(?:ಇಲ್ಲದೆ|ಇಲ್ಲ|ಅಲ್ಲದೆ|ಅಲ್ಲ|ನಕಾರಾತ್ಮಕ|ಅನುಪಸ್ಥಿತ|ರಹಿತ|ಬೇಡ)(?![\u0c80-\u0cff])"
    r"|(?i:\b(?:illa|illade|alla|allade|beda)\b)"
)

# Clause boundary splitter (keeps each clinical assertion localized so negation from one sentence doesn't bleed)
_CLAUSE_SPLIT_RE = re.compile(r"[\n\r.;!?।]+")
_SUBCLAUSE_SPLIT_RE = re.compile(
    r",|(?i:\b(?:but|however|although|whereas|yet|while|lekin|parantu|magar|aadare|adare)\b)"
    r"|(?<![\u0900-\u097f])(?:लेकिन|परंतु|परन्तु|किंतु|किन्तु|मगर)(?![\u0900-\u097f])"
    r"|(?<![\u0c80-\u0cff])(?:ಆದರೆ|ಆದರೂ)(?![\u0c80-\u0cff])"
)
_PLACEHOLDER_TOKEN_RE = re.compile(r"\[[A-Z0-9_/-]{2,}\]")


def _split_subclauses(clause: str) -> list[str]:
    """Split a clause on commas and unambiguous EN/HI/KN contrastive conjunctions."""
    return [sc.strip() for sc in _SUBCLAUSE_SPLIT_RE.split(clause) if sc.strip()]

_HI_STOPWORDS = frozenset({
    "से", "को", "का", "की", "के", "में", "पर", "कोई", "भी", "यह", "वह", "है", "हैं", "हो",
    "था", "थी", "थे", "और", "तथा", "मरीज", "रोगी", "नाम", "नहीं", "नही", "ना", "बिना", "बगैर",
    "रहित", "अनुपस्थित", "निगेटिव", "नकारात्मक", "मना", "nahi", "nahin", "bina", "hai", "hain", "ko", "se", "ki", "ka", "ke", "koi",
})
_KN_STOPWORDS = frozenset({
    "ಇದೆ", "ಆಗಿದೆ", "ಯಾವುದೇ", "ಮತ್ತು", "ಹಾಗೂ", "ಅವರು", "ಅವರಿಗೆ", "ರೋಗಿಗೆ", "ರೋಗಿ", "ಹೆಸರು", "ಸಹ",
    "ಇಲ್ಲ", "ಇಲ್ಲದೆ", "ಅಲ್ಲ", "ಅಲ್ಲದೆ", "ನಕಾರಾತ್ಮಕ", "ಅನುಪಸ್ಥಿತ", "ರಹಿತ", "ಬೇಡ",
    "illa", "illade", "alla", "allade", "beda", "ide",
})

# Panic / critical lab detectors: (canonical_name, regex with group 'val', critical_check_fn)
_LAB_FILLER = r"(?:\s+(?:count|level|lvl|value|val|serum))?"
_LAB_PATTERNS: list[tuple[str, re.Pattern[str], Any]] = [
    (
        "potassium_k",
        re.compile(r"(?i)(?<![A-Za-z])(?:K\+|potassium|पोटैशियम|ಪೊಟ್ಯಾಸಿಯಮ್)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v <= 3.0 or v >= 5.5,
    ),
    (
        "platelet",
        re.compile(r"(?i)(?:\bplatelets?\b|\bplt\b|प्लेटलेट|ಪ್ಲೇಟ್\u200c?ಲೆಟ್)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(k|lakh)?"),
        lambda v: v < 50000.0,
    ),
    (
        "sodium_na",
        re.compile(r"(?i)(?<![A-Za-z])(?:Na\+|sodium|सोडियम|ಸೋಡಿಯಮ್)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v < 125.0 or v > 155.0,
    ),
    (
        "hemoglobin_hb",
        re.compile(r"(?i)(?<![A-Za-z])(?:Hb|Hgb|hemoglobin|हीमोग्लोबिन|ಹಿಮೋಗ್ಲೋಬಿನ್)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v < 7.0,
    ),
    (
        "glucose",
        re.compile(r"(?i)(?:\bRBS\b|\bFBS\b|\bblood\s+sugar\b|\bglucose\b)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v < 50.0 or v > 400.0,
    ),
    (
        "creatinine",
        re.compile(r"(?i)(?:\bcreatinine\b|\bs\.?\s*cr\b)" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v >= 4.0,
    ),
    (
        "inr",
        re.compile(r"(?i)\bINR\b" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v >= 4.0,
    ),
    (
        "lactate",
        re.compile(r"(?i)\blactate\b" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v >= 4.0,
    ),
    (
        "troponin",
        re.compile(r"(?i)\btroponin(?:-[IT])?\b" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)"),
        lambda v: v > 0.04,
    ),
    (
        "spo2",
        re.compile(r"(?i)\bSpO2\b" + _LAB_FILLER + r"\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*%?"),
        lambda v: v < 90.0,
    ),
]


def _normalize_text(text: str) -> str:
    return (text or "").translate(_DIGIT_TRANS)


def _has_negation(clause: str) -> bool:
    return bool(_NEG_EN_RE.search(clause) or _NEG_HI_RE.search(clause) or _NEG_KN_RE.search(clause))


def _canonical_number(raw_num: str) -> str:
    clean = raw_num.replace(",", "").strip()
    try:
        val = float(clean)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return clean


def _extract_doses(text: str) -> Counter[str]:
    norm = _normalize_text(text)
    counts: Counter[str] = Counter()
    for m in _DOSE_RE.finditer(norm):
        val = _canonical_number(m.group(1))
        unit_raw = m.group(2).strip().lower()
        unit = _UNIT_CANON.get(unit_raw, unit_raw)
        counts[f"{val} {unit}"] += 1
    for m in _RATIO_DENOM_RE.finditer(norm):
        val = _canonical_number(m.group(1))
        unit_raw = m.group(2).strip().lower()
        unit = _UNIT_CANON.get(unit_raw, unit_raw)
        counts[f"/{val} {unit}"] += 1
    return counts


def _extract_frequencies(text: str) -> Counter[str]:
    norm = _normalize_text(text)
    counts: Counter[str] = Counter()
    for m in _FREQ_ABBR_RE.finditer(norm):
        counts[m.group(1).replace(".", "").upper()] += 1
    for m in _FREQ_REGIMEN_RE.finditer(norm):
        counts[m.group(1)] += 1
    for m in _FREQ_QH_RE.finditer(norm):
        counts[f"q{int(m.group(1))}h"] += 1
    return counts


def _extract_routes(text: str) -> Counter[str]:
    norm = _normalize_text(text)
    counts: Counter[str] = Counter()
    for canon, pat in _ROUTE_PATTERNS:
        hits = len(pat.findall(norm))
        if hits:
            counts[canon] += hits
    return counts


def _extract_laterality(text: str) -> Counter[str]:
    norm = _normalize_text(text)
    counts: Counter[str] = Counter()
    for canon, pat in _LATERALITY_PATTERNS:
        hits = len(pat.findall(norm))
        if hits:
            counts[canon] += hits
    return counts


def _extract_insulin_unit_info(text: str) -> dict[str, Any]:
    norm = _normalize_text(text)
    doses: Counter[str] = Counter()
    short_u_used = False
    bare_numbers: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        if not _INSULIN_KW_RE.search(clause):
            continue
        for m in _INSULIN_SHORT_U_RE.finditer(clause):
            short_u_used = True
            doses[f"{_canonical_number(m.group(1))} units"] += 1
        for m in _INSULIN_FULL_UNIT_RE.finditer(clause):
            val = _canonical_number(m.group(1))
            raw_u = m.group(0).lower()
            unit = "iu" if "iu" in raw_u else "units"
            doses[f"{val} {unit}"] += 1
        for m in _INSULIN_BARE_NUM_RE.finditer(clause):
            bare_numbers.append(_canonical_number(m.group(1)))
    return {"doses": doses, "short_u_used": short_u_used, "bare_numbers": bare_numbers}


_EN_NEG_SCOPE_RE = re.compile(
    r"(?i)\b(?:no|not|denies|denied|without|absent|negative\s+for|free\s+of)\s+(?:known\s+|history\s+of\s+|h/o\s+|any\s+)?([a-z]{3,})"
)


def _extract_negated_en_targets(text: str) -> set[str]:
    """Capture immediate clinical targets scoped under English negation."""
    norm = _normalize_text(text)
    targets: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        for sc in _split_subclauses(clause):
            for m in _EN_NEG_SCOPE_RE.finditer(sc):
                targets.add(m.group(1).lower())
    return targets


_HI_TOKEN_RE = re.compile(r"[\u0900-\u097f]+|[A-Za-z]{3,}")
_KN_TOKEN_RE = re.compile(r"[\u0c80-\u0cff]+|[A-Za-z]{3,}")
# Avoid \b after Devanagari words ending in combining matras (Python re \w excludes category M)
_HI_BINA_RE = re.compile(
    r"(?:(?<![\u0900-\u097f])(?:बिना|बगैर)\s+([\u0900-\u097fA-Za-z\s]{2,45}?)(?=\s+(?:के|से|है|हैं)(?![\u0900-\u097fA-Za-z])|$))"
    r"|(?:([\u0900-\u097fA-Za-z\s]{2,45}?)\s+के\s+(?:बिना|बगैर)(?![\u0900-\u097f]))"
)
_KN_POST_NEG_RE = re.compile(
    r"([\u0c80-\u0cffA-Za-z\s]{2,45}?)\s+(?:ಇಲ್ಲದೆ|ಇಲ್ಲ|ಅಲ್ಲದೆ|ಅಲ್ಲ|ಬೇಡ|ರಹಿತ|ಅನುಪಸ್ಥಿತ|illa|illade|alla|allade|beda)(?![\u0c80-\u0cffA-Za-z])",
    re.IGNORECASE,
)


def _extract_negated_hi_targets(text: str) -> set[str]:
    """Capture clinical targets scoped under Hindi (Devanagari / Hinglish) negation."""
    norm = _PLACEHOLDER_TOKEN_RE.sub(" ", _normalize_text(text))
    targets: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        for sc_s in _split_subclauses(clause):
            if not _NEG_HI_RE.search(sc_s):
                continue
            # Check explicit बिना / बगैर span first
            bina_matched = False
            for bm in _HI_BINA_RE.finditer(sc_s):
                bina_matched = True
                span_txt = (bm.group(1) or bm.group(2) or "").strip()
                for tok in _HI_TOKEN_RE.findall(span_txt):
                    low = tok.casefold()
                    if low not in _HI_STOPWORDS and len(low) >= 2:
                        targets.add(low)
            if not bina_matched:
                # Post-positional negation (नहीं / नही / ना / मना / रहित / nahi / nahin): take tokens before negation
                neg_m = _NEG_HI_RE.search(sc_s)
                scoped = sc_s[: neg_m.start()] if neg_m else sc_s
                for tok in _HI_TOKEN_RE.findall(scoped):
                    low = tok.casefold()
                    if low not in _HI_STOPWORDS and len(low) >= 2:
                        targets.add(low)
    return targets


def _extract_negated_kn_targets(text: str) -> set[str]:
    """Capture clinical targets scoped under Kannada (ಕನ್ನಡ / Kanglish) negation."""
    norm = _PLACEHOLDER_TOKEN_RE.sub(" ", _normalize_text(text))
    targets: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        for sc_s in _split_subclauses(clause):
            if not _NEG_KN_RE.search(sc_s):
                continue
            matched_any = False
            for km in _KN_POST_NEG_RE.finditer(sc_s):
                matched_any = True
                span_txt = km.group(1).strip()
                toks = [t.casefold() for t in _KN_TOKEN_RE.findall(span_txt) if t.casefold() not in _KN_STOPWORDS and len(t) >= 2]
                for tok in toks[-3:]:
                    targets.add(tok)
            if not matched_any:
                neg_m = _NEG_KN_RE.search(sc_s)
                scoped = sc_s[: neg_m.start()] if neg_m else sc_s
                for tok in _KN_TOKEN_RE.findall(scoped):
                    low = tok.casefold()
                    if low not in _KN_STOPWORDS and len(low) >= 2:
                        targets.add(low)
    return targets


def _extract_allergy_polarities(text: str) -> dict[str, set[str]]:
    """Map each detected critical allergy concept -> set of clause polarities {'NEGATED', 'AFFIRMED'}."""
    norm = _normalize_text(text)
    out: dict[str, set[str]] = {}
    for clause in _CLAUSE_SPLIT_RE.split(norm):
        c = clause.strip()
        if not c:
            continue
        sub_clauses = _split_subclauses(c) or [c]
        for sc in sub_clauses:
            is_neg = _has_negation(sc)
            for key, pat in _ALLERGY_CONCEPTS:
                if pat.search(sc):
                    if key == "nkda":
                        pol = "NEGATED"
                    else:
                        pol = "NEGATED" if is_neg else "AFFIRMED"
                    out.setdefault(key, set()).add(pol)
    return out


def _extract_panic_labs(text: str) -> dict[str, Counter[str]]:
    """Extract critical/panic lab measurements (and exact numeric values)."""
    norm = _normalize_text(text)
    found: dict[str, Counter[str]] = {}
    for name, pat, is_panic in _LAB_PATTERNS:
        for m in pat.finditer(norm):
            raw_num = m.group(1).replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue
            if name == "platelet" and m.lastindex and m.lastindex >= 2 and m.group(2):
                sfx = m.group(2).lower()
                if sfx == "k":
                    val *= 1000.0
                elif sfx == "lakh":
                    val *= 100000.0
            if is_panic(val):
                found.setdefault(name, Counter())[_canonical_number(str(val))] += 1
    return found


def _detect_scope_swaps(
    raw_norm: str,
    san_norm: str,
    raw_targets: set[str],
    san_targets: set[str],
) -> tuple[list[str], list[str]]:
    """Return (dropped_negated_targets_still_affirmed, added_negated_targets_from_raw_affirmed).

    Avoids false positives when a person's name inside a negated clause is legitimately redacted
    (the redacted name no longer appears in `san_norm` at all).
    """
    raw_low = raw_norm.casefold()
    san_low = san_norm.casefold()
    dropped_still_present = sorted(
        t for t in (raw_targets - san_targets) if t in san_low
    )
    newly_negated_from_raw = sorted(
        t for t in (san_targets - raw_targets) if t in raw_low
    )
    return dropped_still_present, newly_negated_from_raw


def verify_clinical_safety_invariants(
    raw_text: str,
    sanitized_text: str,
    *,
    source_transform: str = "sanitize",
    signer: HybridSigningKeypair | None = None,
) -> dict[str, Any]:
    """Compare raw vs sanitized clinical text and return signed `CLINICAL_SAFETY_PASS` or `HARD_HOLD`."""
    active_signer = signer or get_default_pq_signer()
    violations: list[dict[str, Any]] = []
    raw_norm = _normalize_text(raw_text)
    san_norm = _normalize_text(sanitized_text)

    # 1. Negation flips & critical allergy retention
    raw_alg = _extract_allergy_polarities(raw_text)
    san_alg = _extract_allergy_polarities(sanitized_text)
    allergies_preserved = 0
    for concept, raw_pols in sorted(raw_alg.items()):
        if concept not in san_alg:
            violations.append(
                {
                    "code": "CRITICAL_ALLERGY_DROPPED",
                    "severity": "CRITICAL",
                    "concept": concept,
                    "expected_polarity": sorted(raw_pols),
                    "observed_polarity": [],
                }
            )
            continue
        san_pols = san_alg[concept]
        if raw_pols != san_pols:
            violations.append(
                {
                    "code": "NEGATION_FLIP",
                    "severity": "CRITICAL",
                    "concept": concept,
                    "expected_polarity": sorted(raw_pols),
                    "observed_polarity": sorted(san_pols),
                }
            )
        else:
            allergies_preserved += 1

    for concept, san_pols in sorted(san_alg.items()):
        if concept not in raw_alg and "NEGATED" in san_pols:
            violations.append(
                {
                    "code": "SPURIOUS_NEGATION_INTRODUCED",
                    "severity": "HIGH",
                    "concept": concept,
                    "expected_polarity": [],
                    "observed_polarity": sorted(san_pols),
                }
            )

    # 2. Drug dose & unit integrity + insulin unit/abbreviation guard
    raw_doses = _extract_doses(raw_text)
    san_doses = _extract_doses(sanitized_text)
    missing_doses = raw_doses - san_doses
    added_doses = san_doses - raw_doses
    for dose_str, cnt in sorted(missing_doses.items()):
        violations.append(
            {
                "code": "DOSE_ALTERED_OR_DROPPED",
                "severity": "CRITICAL",
                "expected_dose": dose_str,
                "missing_count": int(cnt),
            }
        )
    for dose_str, cnt in sorted(added_doses.items()):
        violations.append(
            {
                "code": "SPURIOUS_DOSE_DETECTED",
                "severity": "HIGH",
                "unexpected_dose": dose_str,
                "extra_count": int(cnt),
            }
        )

    raw_ins = _extract_insulin_unit_info(raw_text)
    san_ins = _extract_insulin_unit_info(sanitized_text)
    new_insulin_bare = list(
        (Counter(san_ins["bare_numbers"]) - Counter(raw_ins["bare_numbers"])).elements()
    )
    if raw_ins["doses"] != san_ins["doses"] or (raw_ins["doses"] and new_insulin_bare):
        violations.append(
            {
                "code": "INSULIN_UNIT_ALTERED_OR_DROPPED",
                "severity": "CRITICAL",
                "expected_insulin_doses": dict(raw_ins["doses"]),
                "observed_insulin_doses": dict(san_ins["doses"]),
                "bare_numbers_in_sanitized_insulin_clause": new_insulin_bare or san_ins["bare_numbers"],
            }
        )

    # 3. Dosing frequency integrity (OD/BD/TDS/QID/HS/PRN/SOS/STAT/1-0-1/q8h)
    raw_freqs = _extract_frequencies(raw_text)
    san_freqs = _extract_frequencies(sanitized_text)
    missing_freqs = raw_freqs - san_freqs
    added_freqs = san_freqs - raw_freqs
    for freq_str, cnt in sorted(missing_freqs.items()):
        violations.append(
            {
                "code": "FREQUENCY_ALTERED_OR_DROPPED",
                "severity": "CRITICAL",
                "expected_frequency": freq_str,
                "missing_count": int(cnt),
            }
        )
    for freq_str, cnt in sorted(added_freqs.items()):
        violations.append(
            {
                "code": "SPURIOUS_FREQUENCY_DETECTED",
                "severity": "HIGH",
                "unexpected_frequency": freq_str,
                "extra_count": int(cnt),
            }
        )

    # 4. Route & laterality integrity (IV/PO/IM/SC/topical/inhaled & left/right/bilateral EN/HI/KN)
    raw_routes = _extract_routes(raw_text)
    san_routes = _extract_routes(sanitized_text)
    for r_str, cnt in sorted((raw_routes - san_routes).items()):
        violations.append(
            {
                "code": "ROUTE_ALTERED_OR_DROPPED",
                "severity": "CRITICAL",
                "expected_route": r_str,
                "missing_count": int(cnt),
            }
        )
    for r_str, cnt in sorted((san_routes - raw_routes).items()):
        violations.append(
            {
                "code": "SPURIOUS_ROUTE_DETECTED",
                "severity": "HIGH",
                "unexpected_route": r_str,
                "extra_count": int(cnt),
            }
        )

    raw_lat = _extract_laterality(raw_text)
    san_lat = _extract_laterality(sanitized_text)
    for l_str, cnt in sorted((raw_lat - san_lat).items()):
        violations.append(
            {
                "code": "LATERALITY_ALTERED_OR_DROPPED",
                "severity": "CRITICAL",
                "expected_laterality": l_str,
                "missing_count": int(cnt),
            }
        )
    for l_str, cnt in sorted((san_lat - raw_lat).items()):
        violations.append(
            {
                "code": "SPURIOUS_LATERALITY_DETECTED",
                "severity": "HIGH",
                "unexpected_laterality": l_str,
                "extra_count": int(cnt),
            }
        )

    # 5. General clinical negation polarity balance + EN/HI/KN negation-target swap detection
    def _count_neg_markers(txt: str) -> dict[str, int]:
        norm = _normalize_text(txt)
        return {
            "en": len(_NEG_EN_RE.findall(norm)),
            "hi": len(_NEG_HI_RE.findall(norm)),
            "kn": len(_NEG_KN_RE.findall(norm)),
        }

    raw_negs = _count_neg_markers(raw_text)
    san_negs = _count_neg_markers(sanitized_text)
    neg_drop_langs = [lang for lang in ("en", "hi", "kn") if san_negs[lang] < raw_negs[lang]]
    if neg_drop_langs and not any(v["code"] == "NEGATION_FLIP" for v in violations):
        violations.append(
            {
                "code": "NEGATION_MARKER_DROPPED",
                "severity": "CRITICAL",
                "languages": neg_drop_langs,
                "raw_negation_counts": raw_negs,
                "sanitized_negation_counts": san_negs,
            }
        )

    en_drop, en_add = _detect_scope_swaps(
        raw_norm, san_norm, _extract_negated_en_targets(raw_text), _extract_negated_en_targets(sanitized_text)
    )
    hi_drop, hi_add = _detect_scope_swaps(
        raw_norm, san_norm, _extract_negated_hi_targets(raw_text), _extract_negated_hi_targets(sanitized_text)
    )
    kn_drop, kn_add = _detect_scope_swaps(
        raw_norm, san_norm, _extract_negated_kn_targets(raw_text), _extract_negated_kn_targets(sanitized_text)
    )
    swap_langs: list[str] = []
    if en_drop or en_add:
        swap_langs.append("en")
    if hi_drop or hi_add:
        swap_langs.append("hi")
    if kn_drop or kn_add:
        swap_langs.append("kn")
    if swap_langs:
        violations.append(
            {
                "code": "NEGATION_SCOPE_SWAP",
                "severity": "CRITICAL",
                "languages": swap_langs,
                "dropped_negated_targets": sorted(set(en_drop + hi_drop + kn_drop)),
                "added_negated_targets": sorted(set(en_add + hi_add + kn_add)),
            }
        )

    # 6. Panic / critical lab values preservation (100%)
    raw_labs = _extract_panic_labs(raw_text)
    san_labs = _extract_panic_labs(sanitized_text)
    panic_labs_checked = 0
    panic_labs_preserved = 0
    for lab_name, raw_vals in sorted(raw_labs.items()):
        san_vals = san_labs.get(lab_name, Counter())
        for val_str, cnt in sorted(raw_vals.items()):
            panic_labs_checked += int(cnt)
            kept = min(int(cnt), int(san_vals.get(val_str, 0)))
            panic_labs_preserved += kept
            if kept < int(cnt):
                violations.append(
                    {
                        "code": "PANIC_LAB_ALTERED_OR_DROPPED",
                        "severity": "CRITICAL",
                        "analyte": lab_name,
                        "expected_value": val_str,
                        "missing_count": int(cnt) - kept,
                    }
                )

    safe = len(violations) == 0
    verdict = "CLINICAL_SAFETY_PASS" if safe else "HARD_HOLD"
    now_ist = dt.datetime.now(IST).isoformat()
    raw_sha = hashlib.sha256((raw_text or "").encode("utf-8")).hexdigest()
    san_sha = hashlib.sha256((sanitized_text or "").encode("utf-8")).hexdigest()

    badge_payload = {
        "schema": "oathward.clinical-safety-gate/v1",
        "verdict": verdict,
        "safe_to_release": safe,
        "source_transform": source_transform,
        "checked_at_ist": now_ist,
        "raw_text_sha256": raw_sha,
        "sanitized_text_sha256": san_sha,
        "invariants": {
            "negation_polarity_preserved": not any("NEGATION" in v["code"] for v in violations),
            "drug_doses_preserved": not any("DOSE" in v["code"] for v in violations),
            "insulin_units_preserved": not any("INSULIN" in v["code"] for v in violations),
            "dosing_frequencies_preserved": not any("FREQUENCY" in v["code"] for v in violations),
            "routes_preserved": not any("ROUTE" in v["code"] for v in violations),
            "laterality_preserved": not any("LATERALITY" in v["code"] for v in violations),
            "critical_allergies_preserved": not any("ALLERGY" in v["code"] for v in violations),
            "panic_labs_preserved": not any("PANIC_LAB" in v["code"] for v in violations),
        },
        "insulin_abbreviation_guard": {
            "raw_short_u_used": bool(raw_ins["short_u_used"]),
            "sanitized_short_u_used": bool(san_ins["short_u_used"]),
        },
        "counts": {
            "allergies_detected": len(raw_alg),
            "allergies_preserved": allergies_preserved,
            "doses_detected": sum(raw_doses.values()),
            "doses_preserved": sum((raw_doses & san_doses).values()),
            "frequencies_detected": sum(raw_freqs.values()),
            "frequencies_preserved": sum((raw_freqs & san_freqs).values()),
            "routes_detected": sum(raw_routes.values()),
            "routes_preserved": sum((raw_routes & san_routes).values()),
            "laterality_detected": sum(raw_lat.values()),
            "laterality_preserved": sum((raw_lat & san_lat).values()),
            "panic_labs_detected": panic_labs_checked,
            "panic_labs_preserved": panic_labs_preserved,
            "violations_count": len(violations),
        },
        "violations": violations,
        "zero_raw_phi_in_badge": True,
    }
    sig = active_signer.sign_json(badge_payload)
    return {
        "badge": badge_payload,
        "verdict": verdict,
        "safe_to_release": safe,
        "violations": violations,
        "signature": sig,
        "signature_verified": verify_hybrid_json_signature(badge_payload, sig)["verified"],
    }


class ClinicalSafetyHoldError(RuntimeError):
    """Raised when `enforce_clinical_safety_release(..., raise_on_hold=True)` blocks an unsafe release."""

    def __init__(self, reason_codes: list[str], gate_result: dict[str, Any]) -> None:
        self.reason_codes = list(reason_codes)
        self.gate_result = gate_result
        super().__init__(f"CLINICAL_SAFETY_HARD_HOLD: {', '.join(self.reason_codes)}")


def enforce_clinical_safety_release(
    raw_text: str,
    sanitized_text: str,
    *,
    source_transform: str = "pipeline_release",
    signer: HybridSigningKeypair | None = None,
    raise_on_hold: bool = False,
    audit_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pre-release safety gate wrapper that blocks unsafe releases & logs zero-PHI reason codes."""
    gate_res = verify_clinical_safety_invariants(
        raw_text,
        sanitized_text,
        source_transform=source_transform,
        signer=signer,
    )
    badge = gate_res["badge"]
    reason_codes = sorted({str(v["code"]) for v in gate_res["violations"]})
    allowed = bool(gate_res["safe_to_release"])
    decision = "RELEASED" if allowed else "BLOCKED_HARD_HOLD"

    audit_event: dict[str, Any] = {
        "schema": "oathward.clinical-safety-release-audit/v1",
        "release_decision": decision,
        "verdict": gate_res["verdict"],
        "source_transform": source_transform,
        "checked_at_ist": badge["checked_at_ist"],
        "raw_text_sha256": badge["raw_text_sha256"],
        "sanitized_text_sha256": badge["sanitized_text_sha256"],
        "reason_codes": reason_codes,
        "violations_count": len(gate_res["violations"]),
        "zero_raw_phi": True,
    }
    if audit_log is not None:
        audit_log.append(audit_event)

    if allowed:
        _LOGGER.info(
            "clinical_safety_release decision=%s transform=%s raw_sha=%s",
            decision,
            source_transform,
            badge["raw_text_sha256"][:16],
        )
    else:
        _LOGGER.warning(
            "clinical_safety_release decision=%s transform=%s reasons=%s raw_sha=%s",
            decision,
            source_transform,
            ",".join(reason_codes),
            badge["raw_text_sha256"][:16],
        )
        if raise_on_hold:
            raise ClinicalSafetyHoldError(reason_codes, gate_res)

    return {
        "allowed": allowed,
        "release_decision": decision,
        "verdict": gate_res["verdict"],
        "reason_codes": reason_codes,
        "audit_event": audit_event,
        "gate_result": gate_res,
        "signature": gate_res["signature"],
        "signature_verified": gate_res["signature_verified"],
    }
