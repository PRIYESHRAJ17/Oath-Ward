"""Value-profile-first column typing and date-order detection for CSV/TSV tables (Agent B)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import regex as re

from src.textnorm import fold_digits

# Strict structural value regexes (evaluated on digit-folded cell text)
_VAL_ABHA = re.compile(r"^91-\d{4}-\d{4}-\d{4}$")
_VAL_ABHA_ADDR = re.compile(r"^[A-Za-z0-9._-]{3,}@(?:abdm|sbx|ndhm)$", re.I)
_VAL_EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_VAL_PAN = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
_VAL_AADHAAR = re.compile(r"^[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}$")
_VAL_AADHAAR_MASKED = re.compile(r"^[xX*]{4}[\s-]?[xX*]{4}[\s-]?\d{4}$")
_VAL_INSURANCE = re.compile(r"^(?:PMJAY-[A-Z]{2}-\d{6,12}|POL/\d{2}/\d{6,10})$", re.I)
_VAL_PHONE = re.compile(r"^(?:\+?91[\s.-]?|0091[\s.-]?|\(0\)[\s.-]?|0)?[6-9](?:[\s.-]?\d){9}$")
_VAL_PIN = re.compile(r"^[1-9]\d{5}$")
_VAL_MRN = re.compile(
    r"^(?:[A-Z]{2,6}[-/]\d{2,4}[-/]\d{4,}|[A-Z]{2,6}[-/][A-Z]{2,4}[-/]\d{4,}|"
    r"[A-Z]{2,6}[-/]\d{5,}|[A-Z]{2,6}\d{4}[-/]\d{4,}|"
    r"(?:ADM|IPD|OPD|UHID|MRN|PAT|REG|PID|HID)[-_]?\d{4,})$",
    re.I,
)
_VAL_NON_MRN_CODE = re.compile(r"^(?:BILL|SMP|PKG|HBP|ICD|LOINC|TRIP|REF|LAB|BED|WARD|ROOM)[-_]?\d+", re.I)
_KN_MONTH_PAT = (
    r"(?:ಜನವರಿ|ಜನ\.?|ಫೆಬ್ರವರಿ|ಫೆಬ್ರುವರಿ|ಫೆಬ್ರ\.?|ಮಾರ್ಚ್|ಮಾರ್ಚ|ಮಾರ್\.?|ಏಪ್ರಿಲ್|ಏಪ್ರಿ\.?|"
    r"ಮೇ|ಜೂನ್|ಜುಲೈ|ಜು\.?|ಆಗಸ್ಟ್|ಆಗ\.?|ಸೆಪ್ಟೆಂಬರ್|ಸಪ್ಟೆಂಬರ್|ಸೆಪ್ಟೆಂ\.?|"
    r"ಅಕ್ಟೋಬರ್|ಅಕ್ಟೋ\.?|ನವೆಂಬರ್|ನವೆಂ\.?|ಡಿಸೆಂಬರ್|ಡಿಸೆಂಬರು|ಡಿಸೆಂ\.?)"
)
_HI_MONTH_PAT = (
    r"(?:जनवरी|जन\.?|फ़रवरी|फरवरी|फ़र\.?|फर\.?|मार्च|अप्रैल|अप्रै\.?|मई|जून|जुलाई|जुल\.?|अगस्त|अग\.?|"
    r"सितंबर|सितम्बर|सित\.?|अक्टूबर|अक्तूबर|अक्टू\.?|नवंबर|नवम्बर|नव\.?|दिसंबर|दिसम्बर|दिस\.?)"
)
_VAL_DATE = re.compile(
    rf"^(?:\d{{4}}[/-]\d{{1,2}}[/-]\d{{1,2}}(?:[T\s]\d{{2}}:\d{{2}}(?::\d{{2}})?(?:Z|[+-]\d{{2}}:?\d{{2}})?)?|"
    rf"\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}(?:\s+\d{{1,2}}:\d{{2}}(?::\d{{2}})?(?:\s*[ap]m)?)?|"
    rf"\d{{1,2}}\.\d{{1,2}}\.(?:19|20)\d{{2}}|"
    rf"\d{{1,2}}[\s-](?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s,-]+\d{{2,4}}|"
    rf"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{{1,2}},?\s+\d{{2,4}}|"
    rf"\d{{1,2}}[\s/-]+(?:{_HI_MONTH_PAT}|{_KN_MONTH_PAT})[\s,/-]+(?:19|20)\d{{2}})$",
    re.I,
)
_VAL_SEX = re.compile(
    r"^(?:m|f|o|male|female|other|transgender|पुरुष|महिला|अन्य|purush|mahila|"
    r"ಪುರುಷ|ಮಹಿಳೆ|ಇತರ|ಇತರೆ|ತೃತೀಯಲಿಂಗಿ|purusha|mahile)$",
    re.I,
)
_VAL_AGE = re.compile(
    r"^(?:(?:[0-9]|[1-9][0-9]|1[01][0-9]|120)(?:\s*(?:/\s*(?:[MF]|ಪು(?:ರುಷ)?|ಮ(?:ಹಿಳೆ)?|पुरुष|महिला)|"
    r"yrs?(?:\s*/\s*[MF])?|y(?:\s*/\s*[MF])?|"
    r"(?:वर्ष|साल)(?:\s*/\s*(?:पुरुष|महिला|[MF]))?|"
    r"ವರ್ಷ(?:\s*/\s*(?:ಪು(?:ರುಷ)?|ಮ(?:ಹಿಳೆ)?|[MF]))?|ತಿಂಗಳು))?)$",
    re.I,
)
_VAL_RELATION = re.compile(
    r"^(?:s/o|d/o|w/o|c/o|b/o|f/o|m/o|father|mother|husband|wife|son|daughter|guardian|spouse|"
    r"पिता|माता|पति|पत्नी|पुत्र|पुत्री|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪೋಷಕರು|ಸಹೋದರ|ಸಹೋದರಿ)$",
    re.I,
)
_VAL_DOCTOR = re.compile(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?|ಡಾ\.?|ವೈದ್ಯ\.?)\s+", re.I)
_VAL_NAME_LIKE = re.compile(r"^[A-Za-z\u0900-\u097f\u0c80-\u0cff][A-Za-z\u0900-\u097f\u0c80-\u0cff.,'\s-]{1,50}$")
_VAL_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")
_VAL_NUMERIC = re.compile(r"^[+-]?\d+(?:\.\d+)?$")

# Soft header cues (used ONLY to disambiguate ambiguous text/date/number columns, NEVER required for ID/phone/date)
# Complete English + Hindi (Devanagari/Hinglish) + Kannada (\u0c80-\u0cff) coverage
_HDR_CLINICAL = re.compile(
    r"(?i)(?:\bdrug\b|\bmedicine\b|\bstrength\b|\bform\b|\bcategory\b|\bschedule\b|\btest\b|\bloinc\b|"
    r"\bunit\b|ref(?:erence)?[_\s]*range|\bresult\b|\bdiagnosis\b|\bprocedure\b|package[_\s]*code|"
    r"amount|inr|\bstatus\b|\btrip\b|\bfrom\b|\bto\b|\btime\b|bill[_\s]*no|sample[_\s]*id|department|\bward\b|hospital|"
    r"औषध|दवा|जांच|परिणाम|निदान|रोग|अस्पताल|वार्ड|विभाग|राशि|"
    r"ಔಷಧ|ಮಾತ್ರೆ|ರೋಗನಿರ್ಣಯ|ಕಾಯಿಲೆ|ಪರೀಕ್ಷೆ|ಫಲಿತಾಂಶ|ಚಿಕಿತ್ಸೆ|ಶುಲ್ಕ|ಮೊತ್ತ|ಆಸ್ಪತ್ರೆ|ವಿಭಾಗ|ವಾರ್ಡ್)"
)
_HDR_DOCTOR = re.compile(
    r"(?i)(?:doctor|consultant|physician|ref_?doc|referred_?by|dr_?name|clinician|"
    r"डॉक्टर|चिकित्सक|ವೈದ್ಯ(?:ರು)?|ಡಾಕ್ಟರ್|ಸಲಹೆಗಾರ|ತಜ್ಞ)"
)
_HDR_DISTRICT = re.compile(r"(?i)(?:^district$|^jila$|^zila$|^dist\.?$|जिला|ಜಿಲ್ಲೆ|ಜಿಲ್ಲಾ)")
_HDR_TEHSIL = re.compile(r"(?i)(?:^tehsil$|^taluka$|^block$|^subdist|तहसील|ತಾಲೂಕು|ತಾಲ್ಲೂಕು|ತಹಶೀಲ್|ಹೋಬಳಿ)")
_HDR_VILLAGE = re.compile(
    r"(?i)(?:village|vill\.?|gaon|^gram$|^city$|mohalla|town|locality|kasba|tola|"
    r"ग्राम|गाँव|गांव|मोहल्ला|ಗ್ರಾಮ|ಹಳ್ಳಿ|ನಗರ|ಪಟ್ಟಣ|ಬಡಾವಣೆ|ಕಾಲೋನಿ|ಓಣಿ)"
)
_HDR_ADDRESS = re.compile(r"(?i)(?:^address$|^pata$|^street$|landmark|house|residen|पता|ವಿಳಾಸ|ಮನೆ\s*(?:ನಂ|ಸಂಖ್ಯೆ)|ರಸ್ತೆ)")
_HDR_REL = re.compile(
    r"(?i)(?:relative|guardian|abhibhavak|\bpita\b|\bpati\b|father|husband|mother|wife|attendant|next_?of_?kin|putra|putri|spouse|"
    r"पिता|माता|पति|पत्नी|पुत्र|पुत्री|अभिभावक|"
    r"ಪೋಷಕ(?:ರು)?|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಸಂಬಂಧಿಕ(?:ರು)?|ಸಹಾಯಕ(?:ರು)?)"
)
_HDR_REL_TYPE = re.compile(r"(?i)^(?:relation|relationship|sambandh|rel_?type|संबंध|ಸಂಬಂಧ(?:\s*ವಿಧ)?)$")
_HDR_NAME = re.compile(
    r"(?i)(?:patient[_\s]*name|rogi[_\s]*naam|^naam$|^name$|first[_\s]*name|last[_\s]*name|full[_\s]*name|"
    r"नाम|ರೋಗಿ(?:ಯ)?\s*ಹೆಸರು|ಪೂರ್ಣ\s*ಹೆಸರು|ಹೆಸರು)"
)
_HDR_FIRST_NAME = re.compile(r"(?i)(?:^first[_\s]*name$|^fname$|^given|पहला\s*नाम|ಮೊದಲ\s*ಹೆಸರು)")
_HDR_LAST_NAME = re.compile(r"(?i)(?:^last[_\s]*name$|^lname$|^surname$|^family|उपनाम|ಕೊನೆಯ\s*ಹೆಸರು|ಉಪನಾಮ|ಅಡ್ಡ\s*ಹೆಸರು|ಮನೆತನದ\s*ಹೆಸರು)")
_HDR_MRN = re.compile(
    r"(?i)(?:^uhid$|^mrn$|reg[_\s]*no|patient[_\s]*id|pat[_\s]*id|^ipd|hospital[_\s]*id|"
    r"पंजीकरण\s*(?:सं|संख्या)|रोगी\s*(?:आईडी|संख्या)|"
    r"ರೋಗಿ(?:ಯ)?\s*(?:ಸಂಖ್ಯೆ|ಐಡಿ|ಗುರುತು)|ನೋಂದಣಿ\s*(?:ಸಂಖ್ಯೆ|ನಂ)|ಯುಎಚ್ಐಡಿ|ಆಸ್ಪತ್ರೆ\s*(?:ಸಂಖ್ಯೆ|ಐಡಿ))"
)
_HDR_DOB = re.compile(r"(?i)(?:dob|janm|birth|जन्म|ಜನ್ಮ\s*(?:ದಿನಾಂಕ|ತಿಥಿ|ವರ್ಷ)|ಹುಟ್ಟಿದ\s*(?:ದಿನಾಂಕ|ದಿನ|ವರ್ಷ))")
_HDR_AGE = re.compile(r"(?i)(?:^age$|^umar$|age[_\s/]*sex|आयु|उम्र|ವಯಸ್ಸು|ವಯೋಮಿತಿ)")
_HDR_SEX = re.compile(r"(?i)(?:^sex$|^gender$|^ling$|लिंग|ಲಿಂಗ)")
_HDR_PIN = re.compile(r"(?i)(?:^pin$|pin[_\s]*code|^zip$|postal|पिन|ಪಿನ್(?:\s*ಕೋಡ್)?|ಪೋಸ್ಟಲ್(?:\s*ಕೋಡ್)?|ಅಂಚೆ\s*(?:ಸಂಖ್ಯೆ|ಸಂಕೇತ))")
_HDR_PHONE = re.compile(r"(?i)(?:mobile|phone|contact|sampark|tel|मोबाइल|फोन|संपर्क|ಮೊಬೈಲ್|ಮೊ\.?\s*ನಂ\.?|ಫೋನ್|ದೂರವಾಣಿ|ದೂ\.?\s*ಸಂ\.?|ಚರವಾಣಿ|ಸಂಪರ್ಕ(?:\s*ಸಂಖ್ಯೆ)?)")
_HDR_AADHAAR = re.compile(r"(?i)(?:aadha?r|uid|आधार|ಆಧಾರ್|ಆಧಾರ)")
_HDR_ABHA = re.compile(r"(?i)(?:abha|आभा|ಆಭಾ|ಅಭಾ)")
_HDR_PAN = re.compile(r"(?i)(?:\bpan\b|payer_?pan|पैन|ಪ್ಯಾನ್)")
_HDR_INS = re.compile(r"(?i)(?:pmjay|policy|insurance|बीमा|पॉलिसी|ವಿಮೆ|ಪಾಲಿಸಿ|ಆಯುಷ್ಮಾನ್|ಆರೋಗ್ಯ\s*ಕಾರ್ಡ್)")
_HDR_EMAIL = re.compile(r"(?i)(?:e-?mail|ईमेल|ಇ[- ]?ಮೇಲ್|ಮಿಂಚಂಚೆ)")
_HDR_DATE = re.compile(r"(?i)(?:date|collected|reported|registered|tithi|dinank|admission|discharge|तारीख|दिनांक|ದಿನಾಂಕ|ತಿಥಿ|ತಾರೀಖು)")
_HDR_NOTES = re.compile(r"(?i)(?:notes?|remarks?|comment|history|complaint|advice|summary|टिप्पणी|सलाह|ಟಿಪ್ಪಣಿ|ಸೂಚನೆ|ವಿವರಣೆ|ಇತಿಹಾಸ|ಸಮಸ್ಯೆ|ಸಲಹೆ|ಸಾರಾಂಶ)")
_HDR_DIAGNOSIS = re.compile(r"(?i)(?:diagnosis|\bdx\b|condition|disease|icd|निदान|रोग|व्याधि|ರೋಗನಿರ್ಣಯ|ಕಾಯಿಲೆ)")
_HDR_HOSPITAL = re.compile(r"(?i)(?:hospital|clinic|facility|\bphc\b|\bchc\b|अस्पताल|ಆಸ್ಪತ್ರೆ|ಚಿಕಿತ್ಸಾಲಯ)")
_OPAQUE_HEADER_RE = re.compile(r"(?i)^(?:col|column|field|f|var|v|x|c|attr|key)[_-]?\d+$|^unnamed:\s*\d+$")


@dataclass(frozen=True)
class ColumnProfile:
    header: str
    inferred_type: str
    non_empty_count: int
    unique_count: int
    uniqueness_ratio: float
    char_entropy: float
    value_entropy: float
    digit_ratio: float
    mean_len: float
    max_len: int
    is_opaque_header: bool
    risk_flag: str  # "empty" | "low_entropy_categorical" | "quasi_id_suspect" | "high_entropy_id_suspect" | "free_text"


def _shannon_entropy(items: list[str] | str) -> float:
    n = len(items)
    if n == 0:
        return 0.0
    counts: dict[str, int] = {}
    for ch in items:
        counts[ch] = counts.get(ch, 0) + 1
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        ent -= p * math.log2(p)
    return round(ent, 4)


def profile_column_entropy(values: list[str], header: str = "") -> ColumnProfile:
    """Profile entropy, uniqueness, and opaque-header re-identification risk for a single column."""
    clean_vals = [fold_digits(v.strip()) for v in values if v and v.strip()]
    h_clean = header.strip()
    is_opaque = bool(not h_clean or _OPAQUE_HEADER_RE.match(h_clean))
    n = len(clean_vals)
    if n == 0:
        return ColumnProfile(
            header=h_clean, inferred_type="free_text", non_empty_count=0, unique_count=0,
            uniqueness_ratio=0.0, char_entropy=0.0, value_entropy=0.0, digit_ratio=0.0,
            mean_len=0.0, max_len=0, is_opaque_header=is_opaque, risk_flag="empty",
        )
    uniq = len(set(clean_vals))
    uniq_ratio = round(uniq / n, 4)
    joined = "".join(clean_vals)
    c_ent = _shannon_entropy(joined)
    v_ent = _shannon_entropy(clean_vals)
    dig_cnt = sum(1 for ch in joined if "0" <= ch <= "9")
    dig_ratio = round(dig_cnt / max(1, len(joined)), 4)
    lens = [len(v) for v in clean_vals]
    mean_len = round(sum(lens) / n, 2)
    max_len = max(lens)

    if uniq_ratio >= 0.85 and n >= 3 and (c_ent >= 2.8 or (dig_ratio >= 0.6 and mean_len >= 6)):
        risk = "high_entropy_id_suspect"
    elif uniq_ratio >= 0.4 and n >= 3 and mean_len <= 40:
        risk = "quasi_id_suspect"
    elif uniq_ratio <= 0.25 or (uniq <= 5 and n >= 5):
        risk = "low_entropy_categorical"
    else:
        risk = "free_text"

    return ColumnProfile(
        header=h_clean, inferred_type="free_text", non_empty_count=n, unique_count=uniq,
        uniqueness_ratio=uniq_ratio, char_entropy=c_ent, value_entropy=v_ent, digit_ratio=dig_ratio,
        mean_len=mean_len, max_len=max_len, is_opaque_header=is_opaque, risk_flag=risk,
    )


def profile_columns(header: list[str], body_rows: list[list[str]]) -> list[ColumnProfile]:
    """Run both type classification and entropy/uniqueness profiling across all table columns."""
    types = classify_columns(header, body_rows)
    profiles: list[ColumnProfile] = []
    for ci, h in enumerate(header):
        vals = [r[ci] for r in body_rows if ci < len(r)]
        prof = profile_column_entropy(vals, h)
        profiles.append(
            ColumnProfile(
                header=prof.header,
                inferred_type=types[ci],
                non_empty_count=prof.non_empty_count,
                unique_count=prof.unique_count,
                uniqueness_ratio=prof.uniqueness_ratio,
                char_entropy=prof.char_entropy,
                value_entropy=prof.value_entropy,
                digit_ratio=prof.digit_ratio,
                mean_len=prof.mean_len,
                max_len=prof.max_len,
                is_opaque_header=prof.is_opaque_header,
                risk_flag=prof.risk_flag,
            )
        )
    return profiles


def _frac(vals: list[str], pat: re.Pattern[str]) -> float:
    if not vals:
        return 0.0
    return sum(1 for v in vals if pat.match(v)) / len(vals)


def detect_date_order_with_confidence(values: list[str], header: str = "") -> tuple[str, bool]:
    """Detect ('mdy'|'dmy', confident) from header cues and column date distribution."""
    hlow = header.casefold()
    if "mm/dd/yyyy" in hlow or "mm-dd-yyyy" in hlow or "mm/dd/yy" in hlow:
        return "mdy", True
    if "dd/mm/yyyy" in hlow or "dd-mm-yyyy" in hlow:
        return "dmy", True
    mdy_votes = 0
    dmy_votes = 0
    for raw in values[:100]:
        s = fold_digits(raw.strip())
        m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", s)
        if not m:
            continue
        p1, p2 = int(m.group(1)), int(m.group(2))
        if p1 <= 12 and p2 > 12:
            mdy_votes += 1
        elif p1 > 12 and p2 <= 12:
            dmy_votes += 1
    if mdy_votes > dmy_votes and mdy_votes >= 1:
        return "mdy", True
    if dmy_votes > mdy_votes and dmy_votes >= 1:
        return "dmy", True
    return "dmy", False


def detect_date_order(values: list[str], header: str = "") -> str:
    """Detect whether numeric slash/dash dates in a column are 'mdy' or 'dmy'."""
    order, _ = detect_date_order_with_confidence(values, header)
    return order


def _is_dob_by_values(values: list[str], header: str) -> bool:
    if _HDR_DOB.search(header):
        return True
    if _HDR_DATE.search(header) and not _HDR_DOB.search(header):
        return False
    years: list[int] = []
    for v in values[:60]:
        m = _VAL_YEAR_RE.search(v)
        if m:
            years.append(int(m.group(1)))
    if not years:
        return False
    years.sort()
    med = years[len(years) // 2]
    max_yr = years[-1]
    spread = max_yr - years[0]
    # Historical years (all <= 2015) are DOB even in small 1-2 row cohorts; wider cohorts tolerate young pediatric DOBs
    return max_yr <= 2015 or (med <= 2016 and spread >= 8)


def classify_columns(header: list[str], body_rows: list[list[str]]) -> list[str]:
    """Classify every table column primarily by VALUE profile, with header as soft evidence.

    Returns one of:
      'abha', 'abha_addr', 'email', 'pan', 'aadhaar', 'aadhaar_masked', 'insurance',
      'phone', 'pin', 'mrn', 'dob', 'date', 'age', 'sex', 'relation', 'doctor',
      'clinical', 'district', 'tehsil', 'village', 'address', 'relative',
      'first_name', 'last_name', 'name', 'free_text'
    """
    ncols = len(header)
    col_types: list[str] = ["free_text"] * ncols
    col_samples: list[list[str]] = []

    for ci in range(ncols):
        vals = [fold_digits(r[ci].strip()) for r in body_rows if ci < len(r) and r[ci].strip()]
        col_samples.append(vals[:60])

    # Pass 1: Unambiguous value-profile strong types (header-agnostic!)
    for ci in range(ncols):
        h = header[ci].strip()
        sample = col_samples[ci]

        # Explicit doctor column (values start with Dr. or header says doctor)
        if _HDR_DOCTOR.search(h) or (sample and _frac(sample, _VAL_DOCTOR) >= 0.5):
            col_types[ci] = "doctor"
            continue

        # Explicit safe clinical columns (unless values actually contain strong IDs/phones!)
        if sample:
            if _frac(sample, _VAL_ABHA) >= 0.4:
                col_types[ci] = "abha"
                continue
            if _frac(sample, _VAL_ABHA_ADDR) >= 0.4:
                col_types[ci] = "abha_addr"
                continue
            if _frac(sample, _VAL_EMAIL) >= 0.4:
                col_types[ci] = "email"
                continue
            if _frac(sample, _VAL_PAN) >= 0.4:
                col_types[ci] = "pan"
                continue
            if _frac(sample, _VAL_AADHAAR_MASKED) >= 0.4:
                col_types[ci] = "aadhaar_masked"
                continue
            if _frac(sample, _VAL_AADHAAR) >= 0.4:
                col_types[ci] = "aadhaar"
                continue
            if _frac(sample, _VAL_INSURANCE) >= 0.4:
                col_types[ci] = "insurance"
                continue
            if _frac(sample, _VAL_PHONE) >= 0.4:
                col_types[ci] = "phone"
                continue
            if _frac(sample, _VAL_DATE) >= 0.5:
                col_types[ci] = "dob" if _is_dob_by_values(sample, h) else "date"
                continue
            if _frac(sample, _VAL_SEX) >= 0.6:
                col_types[ci] = "sex"
                continue
            if _frac(sample, _VAL_RELATION) >= 0.5:
                col_types[ci] = "relation"
                continue
            # MRN by value profile (exclude BILL-/SMP-/PKG- clinical codes & clinical headers like bill_no/sample_id)
            if not _HDR_CLINICAL.search(h):
                mrn_hits = sum(1 for v in sample if _VAL_MRN.match(v) and not _VAL_NON_MRN_CODE.match(v))
                if mrn_hits / len(sample) >= 0.4:
                    col_types[ci] = "mrn"
                    continue
            # PIN (6 digits, not clinical amount)
            if _frac(sample, _VAL_PIN) >= 0.5 and not _HDR_CLINICAL.search(h):
                col_types[ci] = "pin"
                continue
            # Age (integers 0..120 or NN/M or Indic age units, not clinical result/amount)
            if _frac(sample, _VAL_AGE) >= 0.6 and not _HDR_CLINICAL.search(h):
                if _HDR_AGE.search(h) or any(
                    ("/" in v or "yr" in v.lower() or "ವರ್ಷ" in v or "ತಿಂಗಳು" in v or "वर्ष" in v or "साल" in v)
                    for v in sample
                ):
                    col_types[ci] = "age"
                    continue
                # Pure integers 0..120 with no header hint: check if column is small ints in plausible human age range
                nums = [int(v) for v in sample if v.isdigit()]
                if nums and len(nums) == len(sample) and max(nums) <= 110 and min(nums) >= 0 and not _HDR_CLINICAL.search(h):
                    if _HDR_AGE.search(h) or (len(set(nums)) >= 3 and any(10 <= x <= 95 for x in nums) and not re.search(r"(?i)(?:id|no|num|bed|ward|trip|dose|qty|count|amount)", h)):
                        col_types[ci] = "age"
                        continue

        # Pass 2: Soft header evidence (for text/semantic columns or empty columns)
        if _HDR_NOTES.search(h):
            col_types[ci] = "free_text"
        elif _HDR_MRN.search(h):
            col_types[ci] = "mrn"
        elif _HDR_CLINICAL.search(h) or _HDR_DIAGNOSIS.search(h) or _HDR_HOSPITAL.search(h):
            col_types[ci] = "clinical"
        elif _HDR_DISTRICT.search(h):
            col_types[ci] = "district"
        elif _HDR_TEHSIL.search(h):
            col_types[ci] = "tehsil"
        elif _HDR_REL_TYPE.search(h):
            col_types[ci] = "relation"
        elif _HDR_REL.search(h):
            col_types[ci] = "relative"
        elif _HDR_FIRST_NAME.search(h):
            col_types[ci] = "first_name"
        elif _HDR_LAST_NAME.search(h):
            col_types[ci] = "last_name"
        elif _HDR_NAME.search(h):
            col_types[ci] = "name"
        elif _HDR_PHONE.search(h):
            col_types[ci] = "phone"
        elif _HDR_AADHAAR.search(h):
            col_types[ci] = "aadhaar"
        elif _HDR_ABHA.search(h):
            col_types[ci] = "abha"
        elif _HDR_PAN.search(h):
            col_types[ci] = "pan"
        elif _HDR_INS.search(h):
            col_types[ci] = "insurance"
        elif _HDR_EMAIL.search(h):
            col_types[ci] = "email"
        elif _HDR_DOB.search(h):
            col_types[ci] = "dob"
        elif _HDR_AGE.search(h):
            col_types[ci] = "age"
        elif _HDR_SEX.search(h):
            col_types[ci] = "sex"
        elif _HDR_PIN.search(h):
            col_types[ci] = "pin"
        elif _HDR_VILLAGE.search(h):
            col_types[ci] = "village"
        elif _HDR_ADDRESS.search(h):
            col_types[ci] = "address"
        elif _HDR_DATE.search(h):
            col_types[ci] = "date"
        else:
            col_types[ci] = "free_text"

    # Pass 3: Value-profile inference for completely obfuscated text columns (e.g. col_0, f1)
    has_name_col = any(ct in ("name", "first_name", "last_name") for ct in col_types)
    has_rel_col = any(ct == "relative" for ct in col_types)
    for ci in range(ncols):
        if col_types[ci] != "free_text":
            continue
        sample = col_samples[ci]
        if not sample:
            continue
        # If immediately preceded by a 'relation' column (S/o, D/o, W/o) and looks like person names -> relative
        if not has_rel_col and ci > 0 and col_types[ci - 1] == "relation":
            if _frac(sample, _VAL_NAME_LIKE) >= 0.6:
                col_types[ci] = "relative"
                has_rel_col = True
                continue
        # If table has patient IDs/phones/dates, assign first 2-word Title-Case column to 'name', second to 'relative'
        if any(ct in ("mrn", "phone", "aadhaar", "abha", "dob") for ct in col_types):
            two_word_names = sum(
                1 for v in sample
                if _VAL_NAME_LIKE.match(v)
                and 2 <= len(v.replace(",", " ").split()) <= 4
                and not any(ch.isdigit() for ch in v)
                and all(w[0].isupper() or ord(w[0]) > 127 for w in v.replace(",", " ").split()[:2])
            )
            if two_word_names / len(sample) >= 0.6:
                if not has_name_col:
                    col_types[ci] = "name"
                    has_name_col = True
                    continue
                if not has_rel_col:
                    col_types[ci] = "relative"
                    has_rel_col = True
                    continue

    return col_types
