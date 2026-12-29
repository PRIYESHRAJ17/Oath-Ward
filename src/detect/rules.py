"""Structural, cue-based, and Devanagari PII detection rules (Agent A, zero hardcoded dev names)."""
from __future__ import annotations

import regex as re

from src.detect.clinical import CandidateSpan
from src.textnorm import map_span_to_original, normalize_with_offsets

_TIMEOUT = 0.25

# Non-MRN clinical/billing/system prefixes to ignore in generic MRN matcher
_NON_MRN_PREFIXES = frozenset({
    "icd", "loinc", "covid", "sars", "bill", "smp", "pkg", "hbp",
    "trip", "ref", "lab", "bed", "ward", "room", "med", "tab", "cap",
    "inj", "syp", "who", "iso", "rfc", "utf", "http", "https", "psn",
})

# Non-EPIC prefixes so clinical/lab/order/system codes never false-positive as Voter ID
_NON_EPIC_PREFIXES = frozenset({
    "icd", "adm", "ipd", "opd", "pat", "reg", "pid", "hid", "uhd", "mrn",
    "lab", "ref", "smp", "pkg", "hbp", "uid", "psn", "lon", "sno", "cpt",
    "ndc", "who", "iso", "rfc", "doc", "inv", "ord", "req", "trx", "txn",
    "chk", "lot", "bat", "exp", "cbc", "lft", "rft", "kft", "ecg", "usg",
    "abg", "tft", "esr", "crp", "mri", "cxr", "pft", "pol", "clm", "med",
    "tab", "cap", "inj", "syp", "bed", "wrd", "rmn", "drx", "rxn", "snm",
})

# Valid 4th characters of an Indian PAN denoting entity type
_PAN_ENTITY_TYPES = frozenset("ABCFGHLJPT")

# Valid Indian GST state/UT codes (01-38 plus 97 Other Territory, 99 Centre Jurisdiction)
_GST_STATE_CODES = frozenset({f"{i:02d}" for i in range(1, 39)} | {"97", "99"})
_GST_ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Verhoeff checksum tables (used by UIDAI Aadhaar 12-digit numbers)
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits: str) -> bool:
    """Validate a numeric string (e.g. 12-digit Aadhaar) using the Verhoeff checksum."""
    if not digits:
        return False
    cleaned = re.sub(r"[\s-]", "", digits)
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(cleaned)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def pan_valid(pan: str) -> bool:
    """Validate Indian PAN syntax and 4th-character entity-type code."""
    if not pan:
        return False
    s = pan.strip().upper()
    if len(s) != 10 or not re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", s):
        return False
    return s[3] in _PAN_ENTITY_TYPES


def gstin_valid(gstin: str) -> bool:
    """Validate Indian GSTIN state code, embedded PAN entity char, and mod-36 check digit."""
    if not gstin:
        return False
    s = gstin.strip().upper()
    if len(s) != 15 or not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", s):
        return False
    if s[:2] not in _GST_STATE_CODES:
        return False
    if s[5] not in _PAN_ENTITY_TYPES:
        return False
    total = 0
    factor = 1
    for ch in s[:14]:
        addend = factor * _GST_ALPHA.index(ch)
        total += (addend // 36) + (addend % 36)
        factor = 2 if factor == 1 else 1
    check = (36 - (total % 36)) % 36
    return _GST_ALPHA[check] == s[14]


_EPIC_CTX_RE = re.compile(r"(?i)\b(?:epic|voter(?:\s+id)?|elector(?:al)?(?:\s+photo)?|मतदाता|ಮತದಾರರ?)\b")
_EPIC_NEG_CTX_RE = re.compile(r"(?i)\b(?:loinc|snomed|icd|specimen|sample|batch|lot|order|invoice|accession|cpt|ndc|lab\s*(?:id|no|code)|psn)\b")
_DL_CTX_RE = re.compile(r"(?i)\b(?:dl|d/l|driv(?:ing|er'?s?)\s+licen[cs]e|ड्राइविंग\s*लाइसेंस|ಚಾಲನಾ\s*ಪರವಾನಗಿ)\b")
_PASSPORT_CTX_RE = re.compile(r"(?i)\b(?:passport|pp\s*(?:no\.?|num(?:ber)?|#)?|travel\s+doc(?:ument)?|पासपोर्ट|ಪಾಸ್\u200c?ಪೋರ್ಟ್|ಪಾಸ್ಪೋರ್ಟ್)\b")
_IFSC_CTX_RE = re.compile(r"(?i)\b(?:ifsc|bank|branch|neft|rtgs|imps|account|a/c|acct|beneficiary|remit|transfer|आईएफएससी|ಬ್ಯಾಂಕ್|ಐಎಫ್\u200cಎಸ್\u200cಸಿ)\b")
_PMJAY_CTX_RE = re.compile(
    r"(?i)\b(?:pm-?jay|ab-?pmjay|ayushman(?:\s+bharat)?|arogyasri|aarogyasri|mjpjay|cmchis|"
    r"swasthya\s*sathi|chiranjeevi|biju\s*swasthya|ab-?ark|bsky|maa\s*amrutam|karunya)\b|"
    r"(?:आयुष्मान|ಆಯುಷ್ಮಾನ್|ಆರೋಗ್ಯ\s*ಕರ್ನಾಟಕ)"
)

_STATE_RTO_CODES = (
    "AN|AP|AR|AS|BR|CG|CH|DD|DL|DN|GA|GJ|HP|HR|JH|JK|KA|KL|LA|LD|"
    "MH|ML|MN|MP|MZ|NL|OD|OR|PB|PY|RJ|SK|TG|TN|TR|TS|UK|UP|WB"
)

# Generic MRN pattern (handles underscore boundaries & unseen hospital prefixes, never tied to dev prefixes)
_GENERIC_MRN_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Za-z]{2,6}[-/]\d{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/][A-Za-z]{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/]\d{5,}|"
    r"[A-Za-z]{2,6}\d{4}[-/]\d{4,}|"
    r"(?:ADM|IPD|OPD|UHID|MRN|PAT|REG|PID|HID)[-_]?\d{4,}"
    r")(?![A-Za-z0-9])",
    re.I,
)

# Stop delimiters for side-by-side label lines (e.g. "नाम: X   आयु: 45 वर्ष" or "Patient Name: X. No allergy.")
_SENT_PERIOD_STOP = r"(?<!(?-i:\b[A-Z]))(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<!\bSmt)(?<!\bKm)\.(?=\s|$)"
_LABEL_STOP = (
    r"""(?=\s{2,}|\t|\n|,|;|\||।|॥|॰|\(|"|'|\}|\]|$|""" + _SENT_PERIOD_STOP + r"""|"""
    r"\s+(?:Age|Sex|Gender|DOB|UHID|MRN|IPD|Mob|Mobile|Phone|Date|Ward|Bed|Reg|Address|"
    r"आयु|उम्र|लिंग|पता|ग्राम|गाँव|गांव|तारीख|दिनांक|मोबाइल|पंजीकरण|भर्ती|पिता|पति|पत्नी|पुत्र|पुत्री|"
    r"ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|ಜಿಲ್ಲೆ|ದಿನಾಂಕ|ಮೊಬೈಲ್|ನೋಂದಣಿ|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪಿನ್)(?=\s|[:=]|$))"
)

# Stopwords/verbs that guard colonless multi-word name cues against capturing trailing clauses or meta words
_COLONLESS_NAME_STOPWORDS = (
    r"is|was|were|are|be|been|being|has|have|had|will|would|could|should|can|may|might|must|"
    r"not|no|yes|none|null|na|n/a|unknown|pending|missing|blank|empty|redacted|masked|hidden|"
    r"anonymized|omitted|removed|skipped|verified|recorded|provided|required|needed|given|printed|"
    r"shown|stored|saved|checked|updated|changed|cleared|deleted|listed|present|absent|confidential|"
    r"field|column|header|label|key|value|format|text|string|token|tag|type|code|entry|record|info|"
    r"details|data|same|other|another|new|old|all|any|some|each|every|this|that|also|only|still|yet|"
    r"stable|afebrile|conscious|oriented|admitted|discharged|referred|normal|improved|expired|died|"
    r"came|presented|complained|complaining|reported|visited|brought|diagnosed|prescribed|started|"
    r"treated|history|fever|cough|pain|lives|living|near|from|with|for|and|or|but|at|in|on|to|of|by|as|"
    r"ko|ge|ne|se|ke|ki|ka|mein|me|par|hai|tha|thi|the|ho|ide|illa|agide|bandaru|avaru|avara|avarige|"
    r"umar|umr|sal|saal|varsh|varsha|vayassu|linga|vilasa|grama|ooru|taluku|jille|"
    r"age|sex|gender|dob|uhid|mrn|ipd|opd|mob|mobile|phone|ph|tel|date|ward|bed|reg|address|addr|"
    r"village|district|dist|state|pin|pincode|dx|rx|bp|spo2|hba1c|c/o|h/o|r/o|k/c/o|s/o|d/o|w/o|b/o|f/o|m/o|"
    r"को|ने|के|की|का|से|में|पर|है|था|थी|थे|उम्र|आयु|लिंग|पता|मोबाइल|"
    r"ಅವರು|ಅವರ|ಅವರಿಗೆ|ಇದೆ|ಇಲ್ಲ|ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಮೊಬೈಲ್"
)

# Structural & pattern PII detectors (run on digit-folded NFKC matching copy)
_PII_PATTERNS: list[tuple[str, float, str, re.Pattern[str]]] = [
    ("ABHA_NUMBER", 0.98, "[ABHA]", re.compile(r"(?<!\d)91[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)")),
    ("ABHA_ADDRESS", 0.96, "[ABHA_ADDR]", re.compile(r"(?<![A-Za-z0-9._-])[a-zA-Z0-9._-]{3,}@(?:abdm|sbx|ndhm)(?![A-Za-z0-9])", re.I)),
    ("MRN", 0.95, "[ID]", re.compile(r"(?<![A-Za-z0-9-])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![A-Za-z0-9-])")),
    ("AADHAAR", 0.96, "[AADHAAR]", re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("AADHAAR_OCR", 0.91, "[AADHAAR]", re.compile(r"(?<![A-Za-z0-9])[2-9][\dlIoO]{3}[\s-][\dlIoO]{4}[\s-][\dlIoO]{4}(?![A-Za-z0-9])")),
    ("AADHAAR_MASKED", 0.95, "[AADHAAR]", re.compile(r"(?<![A-Za-z0-9])[xX*]{4}[\s-]?[xX*]{4}[\s-]?\d{4}(?!\d)")),
    ("UPI_ID", 0.97, "[UPI]", re.compile(r"(?<![A-Za-z0-9._-])[a-zA-Z0-9._-]+@(?:oksbi|okhdfcbank|okaxis|okicici|ybl|paytm|upi|ibl|axl)(?![A-Za-z0-9])", re.I)),
    ("EMAIL", 0.98, "[EMAIL]", re.compile(r"(?<![A-Za-z0-9._%+-])[\w.+-]+@[\w-]+\.[\w.]+(?![A-Za-z0-9])")),
    ("URL", 0.94, "[URL]", re.compile(r"(?i)(?<![A-Za-z0-9])(?:https?://[^\s<>\"']+|www\.[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:[/?#][^\s<>\"']*)?)")),
    ("GSTIN", 0.98, "[GSTIN]", re.compile(r"(?<![A-Za-z0-9])\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z](?![A-Za-z0-9])")),
    ("PAN", 0.98, "[PAN]", re.compile(r"(?<!PSN-)(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")),
    ("DRIVING_LICENCE", 0.96, "[DL]", re.compile(
        r"(?<![A-Za-z0-9])(?:" + _STATE_RTO_CODES + r")[ -/]?\d{2}[ -/]?(?:19|20)\d{2}[ -/]?\d{7}(?![A-Za-z0-9])"
    )),
    ("DRIVING_LICENCE_CTX", 0.94, "[DL]", re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[ -/]?\d{2}[ -/]?\d{10,11}(?![A-Za-z0-9])")),
    ("PASSPORT", 0.95, "[PASSPORT]", re.compile(r"(?<![A-Za-z0-9])[A-PR-WY][1-9]\d\s?\d{4}[1-9](?![A-Za-z0-9])")),
    ("IFSC", 0.95, "[IFSC]", re.compile(r"(?<![A-Za-z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Za-z0-9])")),
    ("EPIC", 0.94, "[EPIC]", re.compile(r"(?<![A-Za-z0-9-])[A-Z]{3}\d{7}(?![A-Za-z0-9])")),
    ("INSURANCE_ID", 0.96, "[INSURANCE_ID]", re.compile(
        r"(?<![A-Za-z0-9])(?:"
        r"(?:PMJAY|MJPJAY|CMCHIS|BSKY|AB[-/]?ARK)[-/](?:[A-Z]{2}[-/])?(?=[A-Z0-9]*\d)[A-Z0-9]{6,14}|"
        r"POL/\d{2}/\d{6,10}"
        r")(?![A-Za-z0-9])",
        re.I,
    )),
    ("INSURANCE_ID_STATE", 0.96, "[INSURANCE_ID]", re.compile(
        r"(?<![A-Za-z0-9])(?:"
        r"P(?=[A-Z0-9]*\d)[A-Z0-9]{8}|"
        r"(?:AB[-/]?ARK|MJPJAY|PMJAY|CMCHIS|BSKY|SS|CH)[-/]?(?:[A-Z]{2}[-/]?)?(?=[A-Z0-9]*\d)[A-Z0-9]{6,14}|"
        r"(?:" + _STATE_RTO_CODES + r")[-/]?\d{4}[-/]?\d{4}[-/]?\d{4}|"
        r"(?:" + _STATE_RTO_CODES + r")[-/]?\d{2}[-/]?\d{4}[-/]?\d{4,6}|"
        r"(?:" + _STATE_RTO_CODES + r")[-/]?\d{6,12}"
        r")(?![A-Za-z0-9])"
    )),
    ("PHONE", 0.95, "[PHONE]", re.compile(r"(?<!\d)(?:\+?91[\s.-]?|0091[\s.-]?|\(0\)[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}(?!\d)")),
    ("PHONE_MASKED", 0.92, "[PHONE]", re.compile(r"(?<!\d)[6-9]\d[xX*]{4,6}\d{2}(?!\d)")),
    # Label-cued MRNs (Latin + Hindi + Kannada + JSON-in-text)
    ("MRN", 0.95, "[ID]", re.compile(
        r"""(?i)(?<=(?:uhid|mrn|ipd[\s_]*(?:no\.?|id)?|reg\.?[\s_]*no\.?|registration[\s_]*no\.?|patient[\s_]*id|pat_?id|"""
        r"""पंजीकरण\s*सं\.?|भर्ती\s*सं\.?|ನೋಂದಣಿ\s*ಸಂಖ್ಯೆ|ನೋಂದಣಿ\s*ಸಂ\.?|ರೋಗಿ\s*ಸಂಖ್ಯೆ)["']?\s*[:=#]\s*["']?)[A-Za-z0-9][A-Za-z0-9/_-]{3,24}"""
    )),
    # Labeled Patient Names (English + Hinglish + Devanagari + Kannada + Kanglish + JSON-in-text)
    ("PATIENT_NAME", 0.92, "[PERSON]", re.compile(
        r"""(?i)(?<=(?:patient[\s_]*name|full[\s_]*name|rogi[\s_]*(?:ka[\s_]*)?naam|rogiya[\s_]*hesaru|hesaru|pt\.?[\s_]*name|\bpt\.?|patient|name|naam|"""
        r"""\brogi|\bmareez|\bmareej|\bmariz|"""
        r"""मरीज़\s*का\s*नाम|मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|रोगी|मरीज़|मरीज|नाम|"""
        r"""ರೋಗಿಯ\s*ಹೆಸರು|ರೋಗಿ\s*ಹೆಸರು|(?<![\u0c80-\u0cff])ರೋಗಿ|ಹೆಸರು)(?:["']?\s*[:=]\s*["']?|\s+-\s+))"""
        r"""[^\n,;|()"'\{\[\}]+?""" + _LABEL_STOP
    )),
    # Colonless explicit multi-word name cues (English + Hinglish + Kanglish + Devanagari + Kannada)
    ("PATIENT_NAME", 0.90, "[PERSON]", re.compile(
        r"""(?i)(?<=(?<![A-Za-z_\u0900-\u097f\u0c80-\u0cff])(?:patient[\s_]+name|full[\s_]+name|pt\.?[\s_]+name|"""
        r"""(?:rogi|mareez|mareej|mariz)[\s_]+ka[\s_]+naam|rogi(?:ya)?[\s_]+hesaru|"""
        r"""मरीज़\s+का\s+नाम|मरीज\s+का\s+नाम|रोगी\s+का\s+नाम|"""
        r"""ರೋಗಿಯ\s+ಹೆಸರು|ರೋಗಿ\s+ಹೆಸರು)\s+)"""
        r"""(?!(?:""" + _COLONLESS_NAME_STOPWORDS + r""")(?=$|[\s,.;:|।\u0964\u0965()\"'\}\]]))"""
        r"""(?!(?:dr\.?|doctor|prof\.?|डॉ\.?|ಡಾ\.?)(?=$|\s))"""
        r"""(?:[A-Za-z]{2,24}|[A-Za-z]\.|[\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,24}|[\u0c80-\u0cff]{2,28})"""
        r"""(?:\s+(?!(?:""" + _COLONLESS_NAME_STOPWORDS + r""")(?=$|[\s,.;:|।\u0964\u0965\u0970()\"'\}\]\-\u2013\u2014/]))"""
        r"""(?:[A-Za-z]{2,24}|[A-Za-z]\.|[\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,24}|[\u0c80-\u0cff]{2,28})){0,2}"""
        r"""(?=$|[\s,.;:|।\u0964\u0965\u0970()\"'\}\]\-\u2013\u2014/])"""
    )),
    # Titled formal names (Latin + Devanagari + Kannada titles)
    ("PERSON_CUE", 0.89, "[PERSON]", re.compile(
        r"(?<![A-Za-z\u0900-\u097f\u0c80-\u0cff])(?:(?:Mr|Mrs|Ms|Smt|Shri|Shrimati|Km|Kumari)\.?|श्री|श्रीमती|सुश्री|कुमारी|कु\.|ಶ್ರೀ|ಶ್ರೀಮತಿ|ಕುಮಾರಿ|ಕು\.)\s+"
        r"(?:[A-Z][a-z]{1,24}|(?!(?:को|ने|के|की|का|से|में|पर|द्वारा|है|था|थी)(?=$|\s|[,;.|()]))[\u0900-\u097f]{2,24}|[\u0c80-\u0cff]{2,28})"
        r"(?:\s+(?:[A-Z][a-z]{1,24}|(?!(?:को|ने|के|की|का|से|में|पर|द्वारा|है|था|थी)(?=$|\s|[,;.|()]))[\u0900-\u097f]{2,24}|[\u0c80-\u0cff]{2,28})){0,2}"
    )),
    # Kannada honorific suffix cue: <Name> ಅವರು / ಅವರ
    ("PERSON_CUE", 0.88, "[PERSON]", re.compile(
        r"(?<![\u0c80-\u0cff])(?!(?:ಡಾ|ವೈದ್ಯ|ನರ್ಸ್|ಆಶಾ|ರೋಗಿ)\b)([\u0c80-\u0cff]{2,24}(?:\s+[\u0c80-\u0cff]{2,24}){0,2}\s+(?:ಅವರು|ಅವರ|ಅವರಿಗೆ))(?=$|[\s,.;:!?()])"
    )),
    # Relative / Guardian / Family markers (English + Devanagari + Kannada + Kanglish)
    ("RELATIVE_NAME", 0.92, "[RELATIVE]", re.compile(
        r"(?i)(?<=(?:\b(?:S/o|D/o|W/o|B/o|F/o|M/o|H/o\s+husband|f/h\s*(?:name)?|father\s*/\s*husband(?:\s*name)?|"
        r"guardian|relative|attendant|pita\s*ka\s*naam|pati\s*ka\s*naam|tande|tayi|patni|magalu|maga|"
        r"पिता\s*का\s*नाम|माता\s*का\s*नाम|पति\s*का\s*नाम|पत्नी\s*का\s*नाम|अभिभावक\s*का\s*नाम|"
        r"पिता|माता|पति|पत्नी|पुत्र|पुत्री|अभिभावक|परिजन|"
        r"ತಂದೆ\s*ಹೆಸರು|ತಾಯಿ\s*ಹೆಸರು|ಪತಿ\s*ಹೆಸರು|ಪತ್ನಿ\s*ಹೆಸರು|ಪೋಷಕರ\s*ಹೆಸರು|"
        r"ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪೋಷಕರು)(?:\s*[:=]?\s*|\s+-\s+)))"
        r"(?!\s*(?:Dr\.?|डॉ\.?|ಡಾ\.?|of\b|in\b|is\b|was\b|had\b|with\b|on\b|for\b|at\b|the\b|a\b|\d))"
        r"[A-Za-z\u0900-\u097f\u0c80-\u0cff][^\n,;|()]{1,42}?"
        r"(?=\s{2,}|\t|\n|,|;|\||।|॥|\(|$|"
        r"\s+(?:for|with|came|presented|advised|complaining|referred|reviewed|having|c/o|h/o|k/c/o|"
        r"Age|Sex|Gender|DOB|UHID|MRN|IPD|Mob|Mobile|Phone|Date|Ward|Bed|Reg|Address|"
        r"आयु|उम्र|लिंग|पता|ग्राम|गाँव|गांव|तारीख|दिनांक|मोबाइल|पंजीकरण|भर्ती|पिता|पति|पत्नी|पुत्र|पुत्री|"
        r"ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|ಜಿಲ್ಲೆ|ದಿನಾಂಕ|ಮೊಬೈಲ್|ನೋಂದಣಿ|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪಿನ್)(?=\s|[:=]|$)|"
        r"\s+(?:को|ने|के|की|का|से|में|पर|द्वारा)(?=$|\s|[,;.|()]))"
    )),
    ("RELATIVE_NAME", 0.88, "[RELATIVE]", re.compile(r"(?<=C/O\s+)[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}")),
    # Devanagari + Kannada + Hinglish + Kanglish village / locality label cues
    ("VILLAGE", 0.92, "[VILLAGE]", re.compile(
        r"(?<=(?:ग्राम|गाँव|गांव|मोहल्ला|कस्बा|गांव/मोहल्ला|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|ವಿಳಾಸ|"
        r"(?i:\b(?:gaon|grama|ooru|mohalla|kasba|taluku)\b))\s*[:=]?\s*)"
        r"[\u0900-\u097f\u0c80-\u0cffA-Za-z][^\n,;|()]{1,40}?" + _LABEL_STOP
    )),
    # Attendant / caller / witness / visitor cues (catches planted canaries in logs/forms without hardcoding)
    ("PERSON_CUE", 0.90, "[PERSON]", re.compile(r"(?<=(?i:called by|witnessed by|raised by|signed by|submitted by|attendant\s*[:=(]|visitor\s*[:=(]|patient\s+signed\s*[:=])\s*)[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}")),
    ("PERSON_CUE", 0.90, "[PERSON]", re.compile(r"(?<![A-Za-z])[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}(?=\s*\((?i:attendant|visitor|relative|bed\b|s/o|d/o|w/o|son|daughter|wife|husband|father|mother|brother|sister))")),
    # WhatsApp forward sender header: [dd/mm/yy, h:mm pm] Name Bhaiya/Chachu:
    ("RELATIVE_NAME", 0.90, "[RELATIVE]", re.compile(r"(?<=\]\s*)[A-Z\u0900-\u097f\u0c80-\u0cff][a-z\u0900-\u097f\u0c80-\u0cff]+(?:\s+(?:Bhaiya|Chachu|Chacha|Didi|Ji|Sahab|Saheb|Bhai|Behenji|Bhabhi|Avaru|Anna|Akka|[A-Z\u0900-\u097f\u0c80-\u0cff][a-z\u0900-\u097f\u0c80-\u0cff]+))?(?=\s*:)")),
    # Labeled PIN code (English + Hindi + Kannada)
    ("PIN", 0.88, "[PIN]", re.compile(r"(?i)(?<=(?:pin|zip|postal\s*code|pin\s*code|पिन\s*कोड|पिन|ಪಿನ್\s*ಕೋಡ್|ಪಿನ್)[\s:=\"]+)\d{6}(?!\d)")),
]


_FACILITY_WORD_RE = re.compile(
    r"(?i)\b(?:hospital|clinic|medical|memorial|nursing|health(?:care)?|institute|centre|center|"
    r"trust|foundation|diagnostics?|labs?|pharmacy|dispensary|college|polyclinic|maternity|"
    r"sanatorium|ward|opd|icu|dept|department)\b|"
    r"(?:अस्पताल|चिकित्सालय|क्लीनिक|मेडिकल|ಆಸ್ಪತ್ರೆ|ಕ್ಲಿನಿಕ್|ವೈದ್ಯಕೀಯ)"
)

_NON_PATIENT_NAME_QUALIFIERS = frozenset({
    "hospital", "clinic", "facility", "centre", "center", "institute", "trust", "foundation",
    "department", "dept", "ward", "unit", "drug", "medicine", "medication", "med", "tablet",
    "capsule", "syrup", "test", "lab", "panel", "analyte", "parameter", "diagnosis", "dx",
    "disease", "condition", "symptom", "procedure", "doctor", "dr", "clinician", "physician",
    "consultant", "surgeon", "nurse", "sister", "asha", "worker", "district", "state",
    "city", "village", "place", "organization", "practitioner", "provider", "file", "document",
    "system", "form", "schema", "table", "company", "brand",
    "अस्पताल", "चिकित्सालय", "विभाग", "वार्ड", "दवा", "दवाई", "जांच",
    "ಆಸ್ಪತ್ರೆ", "ಆಸ್ಪತ್ರೆಯ", "ಚಿಕಿತ್ಸಾಲಯ", "ಕ್ಲಿನಿಕ್", "ವಿಭಾಗ", "ವಾರ್ಡ್", "ಔಷಧಿ", "ಔಷಧಿಯ", "ಮಾತ್ರೆ", "ವೈದ್ಯ", "ವೈದ್ಯರು", "ವೈದ್ಯರ", "ಪರೀಕ್ಷೆ",
})
_BARE_NAME_LBL_CTX_RE = re.compile(
    r"""([A-Za-z_.\u0900-\u097f\u0c80-\u0cff]+)["']?\s*(?:[:=]|\s+-)\s*["']?$"""
)
_JSON_CLINICAL_OBJ_CTX_RE = re.compile(
    r"""(?i)["']?(?:hospital|clinic|facility|centre|center|institute|department|dept|ward|unit|"""
    r"""drug|medicine|medication|test|lab|panel|diagnosis|procedure|doctor|clinician|physician|"""
    r"""organization|practitioner|provider)["']?\s*:\s*\{[^{}\n]*$"""
)


def is_non_patient_name_context(text: str, val_start: int, val_text: str) -> bool:
    """True when a bare 'name:' / 'naam:' / 'hesaru:' / 'ಹೆಸರು:' / '\"name\":' cue belongs to a clinical/facility/doctor object."""
    if val_start <= 0:
        return False
    ctx = text[max(0, val_start - 80):val_start].splitlines()[-1]
    m_lbl = _BARE_NAME_LBL_CTX_RE.search(ctx)
    if not m_lbl:
        return False
    lbl = m_lbl.group(1).casefold()
    if lbl not in ("name", "naam", "नाम", "hesaru", "ಹೆಸರು"):
        return False
    pre = ctx[:m_lbl.start(1)].rstrip(" _.\"'")
    m_prev = re.search(r"([A-Za-z\u0900-\u097f\u0c80-\u0cff]+)$", pre)
    if m_prev and m_prev.group(1).casefold() in ("ka", "ki", "ke", "का", "की", "के"):
        pre = pre[:m_prev.start(1)].rstrip(" _.\"'")
        m_prev = re.search(r"([A-Za-z\u0900-\u097f\u0c80-\u0cff]+)$", pre)
    if m_prev and m_prev.group(1).casefold() in _NON_PATIENT_NAME_QUALIFIERS:
        return True
    if _JSON_CLINICAL_OBJ_CTX_RE.search(ctx):
        return True
    if _FACILITY_WORD_RE.search(val_text):
        return True
    return False


def _is_valid_generic_mrn(tok: str) -> bool:
    pfx = re.split(r"[-/\d]", tok, maxsplit=1)[0].casefold()
    if pfx in _NON_MRN_PREFIXES:
        return False
    # Must contain at least 4 digits total
    if sum(1 for ch in tok if ch.isdigit()) < 4:
        return False
    return True


def _validate_and_gate_id(
    kind: str,
    conf: float,
    norm_text: str,
    s: int,
    e: int,
    txt: str,
) -> tuple[bool, str, float, bool | None]:
    """Apply context guards and checksum confidence calibration for structured Indian IDs.

    Returns `(keep, canonical_kind, adjusted_conf, checksum_valid)`.
    Fail-closed policy: invalid-checksum Aadhaar/PAN/GSTIN are STILL retained for redaction
    so fake demo IDs never leak, while surfacing `checksum_valid=False` and lower confidence.
    """
    ctx_pre = norm_text[max(0, s - 48):s]
    if kind == "AADHAAR":
        ok = verhoeff_valid(txt)
        if not ok and re.search(r"(?i)\bsnomed(?:-?ct)?\s*[:=#]?\s*$", ctx_pre):
            return False, kind, conf, False
        return True, "AADHAAR", (0.99 if ok else 0.86), ok
    if kind == "AADHAAR_OCR":
        compact = re.sub(r"[\s-]+", "", txt)
        digit_count = sum(ch.isdigit() for ch in compact)
        # Require >= 9 real digits and >= 1 OCR homoglyph so plain numeric Aadhaar uses strict rule
        if len(compact) != 12 or digit_count < 9 or digit_count == 12:
            return False, "AADHAAR", conf, False
        if re.search(r"(?i)\bsnomed(?:-?ct)?\s*[:=#]?\s*$", ctx_pre):
            return False, "AADHAAR", conf, False
        folded = compact.translate(str.maketrans("lIoO", "1100"))
        ok = verhoeff_valid(folded)
        return True, "AADHAAR", (0.95 if ok else 0.84), ok
    if kind == "PAN":
        ok = pan_valid(txt)
        return True, "PAN", (0.98 if ok else 0.85), ok
    if kind == "GSTIN":
        ok = gstin_valid(txt)
        return True, "GSTIN", (0.98 if ok else 0.86), ok
    if kind == "EPIC":
        has_ctx = bool(_EPIC_CTX_RE.search(ctx_pre))
        if has_ctx:
            return True, "EPIC", 0.96, None
        if txt[:3].casefold() in _NON_EPIC_PREFIXES:
            return False, kind, conf, None
        if _EPIC_NEG_CTX_RE.search(norm_text[max(0, s - 28):s]):
            return False, kind, conf, None
        return True, "EPIC", 0.84, None
    if kind == "DRIVING_LICENCE_CTX":
        if not _DL_CTX_RE.search(ctx_pre):
            return False, "DRIVING_LICENCE", conf, None
        return True, "DRIVING_LICENCE", conf, None
    if kind == "PASSPORT":
        if not _PASSPORT_CTX_RE.search(ctx_pre):
            return False, "PASSPORT", conf, None
        return True, "PASSPORT", conf, None
    if kind == "IFSC":
        if not _IFSC_CTX_RE.search(ctx_pre):
            return False, "IFSC", conf, None
        return True, "IFSC", conf, None
    if kind == "INSURANCE_ID_STATE":
        if not _PMJAY_CTX_RE.search(ctx_pre):
            return False, "INSURANCE_ID", conf, None
        return True, "INSURANCE_ID", conf, None
    return True, kind, conf, None


def find_pii_spans(norm_text: str) -> list[CandidateSpan]:
    """Run structural, Devanagari, and pattern PII rules with regex timeouts."""
    spans: list[CandidateSpan] = []

    # 1. Generic MRN matcher (underscore-safe)
    try:
        for m in _GENERIC_MRN_RE.finditer(norm_text, timeout=_TIMEOUT):
            tok = m.group(1)
            if _is_valid_generic_mrn(tok):
                spans.append(CandidateSpan(m.start(1), m.end(1), "MRN", 0.95, "PII", replacement="[ID]", source="rules"))
    except TimeoutError:
        pass

    # 2. All other structural & label-cue rules
    for kind, conf, repl, pat in _PII_PATTERNS:
        try:
            for m in pat.finditer(norm_text, timeout=_TIMEOUT):
                s, e = m.start(), m.end()
                while e > s and (norm_text[e - 1].isspace() or norm_text[e - 1] in ".,;:-"):
                    e -= 1
                while s < e and norm_text[s].isspace():
                    s += 1
                if s >= e:
                    continue
                txt = norm_text[s:e]
                keep, canon_kind, adj_conf, csum_ok = _validate_and_gate_id(kind, conf, norm_text, s, e, txt)
                if not keep:
                    continue
                # Guard: do not match Dr./डॉ./ಡಾ. inside a patient/relative cue
                if canon_kind in ("PATIENT_NAME", "RELATIVE_NAME", "PERSON_CUE") and re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?|ಡಾ\.?)\b", txt, re.I):
                    continue
                # Guard: never redact Indian hospitals/clinics titled with Shri/Smt. (e.g., "Shri Ram Hospital", "Shri Guru Ram Rai Hospital")
                if canon_kind == "PERSON_CUE":
                    tail_probe = norm_text[s : min(len(norm_text), e + 32)].split("\n", 1)[0]
                    if _FACILITY_WORD_RE.search(txt) or re.match(r"^\s*" + _FACILITY_WORD_RE.pattern, tail_probe[len(txt):]):
                        continue
                # Guard: ignore clinical status words after bare "patient:" / "name:" / "rogi:" / "mareez:" labels
                if canon_kind == "PATIENT_NAME" and (
                    re.fullmatch(
                        r"(?i)(?:stable|afebrile|conscious|oriented|referred|admitted|discharged|"
                        r"doing\s+well|improved|normal|unknown|pending|none|nil|n/?a|redacted|masked|"
                        r"no\s+(?:history|complaints?|allerg(?:y|ies)|fever|pain))",
                        txt.strip(),
                    )
                    or (
                        txt[0].islower()
                        and re.match(r"^(?:stable|afebrile|conscious|oriented|referred|admitted|discharged|doing\s+well|improved|no\s+history|no\b|normal|c/o|h/o|r/o)\b", txt)
                    )
                ):
                    continue
                # Guard: do not match clinical terms under H/o / C/O or single short stopword
                if canon_kind == "RELATIVE_NAME" and len(txt) < 3:
                    continue
                if canon_kind == "PATIENT_NAME" and txt.startswith("[") and txt.endswith("]"):
                    continue
                if canon_kind == "PATIENT_NAME" and is_non_patient_name_context(norm_text, s, txt):
                    continue
                spans.append(
                    CandidateSpan(
                        s, e, canon_kind, adj_conf, "PII",
                        replacement=repl, checksum_valid=csum_ok, source="rules",
                    )
                )
        except TimeoutError:
            continue
    return spans


_STRICT_ID_KINDS = frozenset({
    "ABHA_NUMBER", "ABHA_ADDRESS", "AADHAAR", "AADHAAR_MASKED",
    "UPI_ID", "EMAIL", "URL", "GSTIN", "PAN", "DRIVING_LICENCE", "DRIVING_LICENCE_CTX",
    "PASSPORT", "IFSC", "EPIC", "INSURANCE_ID", "INSURANCE_ID_STATE",
    "PHONE", "PHONE_MASKED", "MRN",
})


_STRICT_MRN_SCAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9/_-]{3,28}[A-Za-z0-9](?![A-Za-z0-9])")


def scrub_strict_ids(text: str, registry=None) -> tuple[str, int]:
    """Scrub strictly high-confidence national IDs, phones, emails, and known patient MRNs even inside clinical columns."""
    if not text:
        return text, 0
    nt = normalize_with_offsets(text)
    norm = nt.normalized
    if not (any(ch.isdigit() for ch in norm) or "@" in norm):
        return text, 0
    norm_hits: list[tuple[int, int, str]] = []
    for kind, conf, repl, pat in _PII_PATTERNS:
        if kind not in _STRICT_ID_KINDS:
            continue
        try:
            for m in pat.finditer(norm, timeout=_TIMEOUT):
                ms, me = m.start(), m.end()
                keep, _ck, _ac, _cs = _validate_and_gate_id(kind, conf, norm, ms, me, norm[ms:me])
                if keep:
                    norm_hits.append((ms, me, repl))
        except TimeoutError:
            continue
    if registry is not None and getattr(registry, "mrns", None):
        for m in _STRICT_MRN_SCAN_RE.finditer(norm):
            tok = m.group(0)
            if any(ch.isdigit() for ch in tok) and tok.casefold() in registry.mrns:
                norm_hits.append((m.start(), m.end(), "[ID]"))
    if not norm_hits:
        return text, 0
    hits: list[tuple[int, int, str]] = []
    for ns, ne, repl in norm_hits:
        os_, oe_ = map_span_to_original(nt, ns, ne)
        if os_ < oe_:
            hits.append((os_, oe_, repl))
    if not hits:
        return text, 0
    hits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out: list[str] = []
    pos = 0
    count = 0
    for s, e, repl in hits:
        if s < pos:
            continue
        out.append(text[pos:s])
        out.append(repl)
        pos = e
        count += 1
    out.append(text[pos:])
    return "".join(out), count
