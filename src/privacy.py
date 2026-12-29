"""Clock-independent privacy transforms: per-patient date shifts, age bands, year DOB, address generalization."""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac

import regex as re

from src.textnorm import fold_digits
from src.translit import canonical_latin_name, has_devanagari

_ISO_DT_RE = re.compile(r"^(\d{4})([/-])(\d{1,2})\2(\d{1,2})((?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?)$")
_SLASH_DATE_FULL_RE = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{2,4})((?:\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?)?)$", re.I)

_EN_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_EN_MONTH_ABBR = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_EN_MONTH_FULL = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_HI_MONTHS: dict[str, int] = {
    "जनवरी": 1, "जन": 1,
    "फरवरी": 2, "फ़रवरी": 2, "फर": 2, "फ़र": 2,
    "मार्च": 3,
    "अप्रैल": 4, "अप्रै": 4,
    "मई": 5,
    "जून": 6,
    "जुलाई": 7, "जुल": 7,
    "अगस्त": 8, "अग": 8,
    "सितंबर": 9, "सितम्बर": 9, "सित": 9,
    "अक्टूबर": 10, "अक्तूबर": 10, "अक्टू": 10,
    "नवंबर": 11, "नवम्बर": 11, "नव": 11,
    "दिसंबर": 12, "दिसम्बर": 12, "दिस": 12,
}
_HI_MONTH_LIST = [
    "", "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
    "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर",
]
_KN_MONTHS: dict[str, int] = {
    "ಜನವರಿ": 1, "ಜನ": 1,
    "ಫೆಬ್ರವರಿ": 2, "ಫೆಬ್ರುವರಿ": 2, "ಫೆಬ್ರ": 2,
    "ಮಾರ್ಚ್": 3, "ಮಾರ್ಚ": 3,
    "ಏಪ್ರಿಲ್": 4, "ಏಪ್ರಿ": 4,
    "ಮೇ": 5,
    "ಜೂನ್": 6,
    "ಜುಲೈ": 7,
    "ಆಗಸ್ಟ್": 8, "ಆಗ": 8,
    "ಸೆಪ್ಟೆಂಬರ್": 9, "ಸಪ್ಟೆಂಬರ್": 9, "ಸೆಪ್ಟೆಂ": 9,
    "ಅಕ್ಟೋಬರ್": 10, "ಅಕ್ಟೋ": 10,
    "ನವೆಂಬರ್": 11, "ನವೆಂ": 11,
    "ಡಿಸೆಂಬರ್": 12, "ಡಿಸೆಂಬರು": 12, "ಡಿಸೆಂ": 12,
}
_KN_MONTH_LIST = [
    "", "ಜನವರಿ", "ಫೆಬ್ರವರಿ", "ಮಾರ್ಚ್", "ಏಪ್ರಿಲ್", "ಮೇ", "ಜೂನ್",
    "ಜುಲೈ", "ಆಗಸ್ಟ್", "ಸೆಪ್ಟೆಂಬರ್", "ಅಕ್ಟೋಬರ್", "ನವೆಂಬರ್", "ಡಿಸೆಂಬರ್",
]

_MONTH_PAT = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_HI_MONTH_PAT = r"(?:जनवरी|जन\.?|फ़रवरी|फरवरी|फ़र\.?|फर\.?|मार्च|अप्रैल|अप्रै\.?|मई|जून|जुलाई|जुल\.?|अगस्त|अग\.?|सितंबर|सितम्बर|सित\.?|अक्टूबर|अक्तूबर|अक्टू\.?|नवंबर|नवम्बर|नव\.?|दिसंबर|दिसम्बर|दिस\.?)"
_KN_MONTH_PAT = r"(?:ಜನವರಿ|ಜನ\.?|ಫೆಬ್ರವರಿ|ಫೆಬ್ರುವರಿ|ಫೆಬ್ರ\.?|ಮಾರ್ಚ್|ಮಾರ್ಚ|ಮಾರ್\.?|ಏಪ್ರಿಲ್|ಏಪ್ರಿ\.?|ಮೇ|ಜೂನ್|ಜುಲೈ|ಜು\.?|ಆಗಸ್ಟ್|ಆಗ\.?|ಸೆಪ್ಟೆಂಬರ್|ಸಪ್ಟೆಂಬರ್|ಸೆಪ್ಟೆಂ\.?|ಅಕ್ಟೋಬರ್|ಅಕ್ಟೋ\.?|ನವೆಂಬರ್|ನವೆಂ\.?|ಡಿಸೆಂಬರ್|ಡಿಸೆಂಬರು|ಡಿಸೆಂ\.?)"

_D = r"[0-9\u0966-\u096f\u0ce6-\u0cef]"
_Y4 = r"(?:(?:19|20|१९|२०|೧೯|೨೦)[0-9\u0966-\u096f\u0ce6-\u0cef]{2})"

# Standalone date patterns for free text (ASCII, Devanagari & Kannada digits; ISO, YYYY/MM/DD, DMY/MDY, DD.MM.YYYY; excludes BP, doses 1-0-1, versions)
_ISO_INLINE_RE = re.compile(rf"(?<!{_D})({_Y4})([/-])({_D}{{1,2}})\2({_D}{{1,2}})(?![-\d\u0966-\u096f\u0ce6-\u0cef])")
_SLASH_INLINE_RE = re.compile(
    rf"(?<![A-Za-z0-9\u0966-\u096f\u0ce6-\u0cef/-])(?<!{_D}\.)({_D}{{1,2}})([/.-])({_D}{{1,2}})\2({_Y4}|{_D}{{2}})(?![A-Za-z0-9\u0966-\u096f\u0ce6-\u0cef/-])(?!\.{_D})"
)
_DMY_MON_RE = re.compile(rf"(?<!{_D})({_D}{{1,2}})([\s-]+)({_MONTH_PAT})([\s,-]+)({_Y4})\b", re.I)
_MDY_MON_RE = re.compile(rf"\b({_MONTH_PAT})\s+({_D}{{1,2}}),?\s+({_Y4})\b", re.I)
_PARTIAL_MON_RE = re.compile(rf"(?<!{_D})({_D}{{1,2}})\s+({_MONTH_PAT})\b(?!\s*,?\s*{_Y4})", re.I)
_HI_DMY_MON_RE = re.compile(rf"(?<!{_D})({_D}{{1,2}})([\s/-]+)({_HI_MONTH_PAT})([\s,/-]+)({_Y4})(?!{_D})")
_KN_DMY_MON_RE = re.compile(rf"(?<!{_D})({_D}{{1,2}})([\s/-]+)({_KN_MONTH_PAT})([\s,/-]+)({_Y4})(?!{_D})")
_MODAL_VERB_AFTER_MAY_RE = re.compile(
    r"^\s+(?:be|have|need|require|develop|cause|show|indicate|occur|persist|continue|return|take|start|stop|increase|decrease|not|also|still|lead|result|present|ahead|forward|on|into|past|away|back)\b",
    re.I,
)

# Age banding regexes (carefully excludes illness durations like "x 12 yrs", "for 5 years", "since 3 yrs")
_DURATION_PRE_RE = re.compile(r"(?i)(?:\bx\s*|\bfor\s+|\bsince\s+|\bpast\s+|\blast\s+|\bover\s+|\babout\s+|\bapprox\.?\s*|\bnearly\s+|\bduration\s*[:=]?\s*)$")
_DURATION_POST_RE = re.compile(r"(?i)^\s*(?:ago|back|duration|history|h/o|old\s+history)\b")

_AGE_LABELED_RE = re.compile(
    r"(?i)(?<=(?:age\s*/\s*sex|age\s*/\s*gender|age|umar|vayassu|आयु|उम्र|ವಯಸ್ಸು|ಆಯು)\s*(?:[:=]\s*|\s+))"
    r"([0-9\u0966-\u096f\u0ce6-\u0cef]{1,3})(\s*(?:yrs?|years?|y|वर्ष|साल|saal|ವರ್ಷ)?(?:\s*/\s*(?:M|F|Male|Female|पुरुष|महिला|ಪುರುಷ|ಮಹಿಳೆ|ಪು|ಮ))?)"
)
_AGE_INLINE_SEX_RE = re.compile(
    r"(?<![A-Za-z0-9/.-])([0-9\u0966-\u096f\u0ce6-\u0cef]{1,3})(\s*(?:yrs?|years?|y|ವರ್ಷ|वर्ष)\s*/\s*(?:M|F|Male|Female|ಪುರುಷ|ಮಹಿಳೆ|ಪು|ಮ|पुरुष|महिला)|\s*/\s*(?:M|F)\b|\s*/\s*(?:ಪು(?:ರುಷ)?|ಮ(?:ಹಿಳೆ)?)(?=\s*(?:[,;)]|$))|[MF](?=\s*(?:[,;)]|\s+(?:W/o|S/o|D/o|F/H|C/O)\b|$)))",
    re.I,
)
_AGE_INLINE_YO_RE = re.compile(
    r"(?<![A-Za-z0-9/.-])([0-9\u0966-\u096f\u0ce6-\u0cef]{1,3})(\s*(?:-\s*year\s*-\s*old|years?\s+old|yrs?\s+old|y/?o\b|वर्षीय|ವರ್ಷದ))",
    re.I,
)
_AGE_HINDI_RE = re.compile(r"(?<=(?:आयु|उम्र)\s*[:=]?\s*)(\d{1,3})(?=\s*(?:वर्ष|साल|/))")

# District extraction for unstructured Address: / पता: / ವಿಳಾಸ: lines
_DIST_SEGMENT_RE = re.compile(
    r"(?i)\b(Dist(?:rict)?\.?\s*[:=]?\s*[A-Za-z][A-Za-z\s]{1,28}?)(?=\s*(?:[-,;|()]|\d{6}|$))|"
    r"(जिला\s*[:=]?\s*[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+)?)(?=\s*(?:[-,;|()]|\d{6}|$))|"
    r"((?:ಜಿಲ್ಲೆ|ಜಿಲ್ಲಾ)\s*[:=]?\s*[\u0c80-\u0cff]+(?:\s+[\u0c80-\u0cff]+)?)(?=\s*(?:[-,;|()]|[\d\u0ce6-\u0cef]{6}|$))"
)

# Rural hamlet / taluka / micro-location suppression (EN / HI / KN)
_RURAL_NEXT_KW_EN = (
    r"(?:hamlet|tola|majra|basti|dhani|khera|falia|wadi|taluka|tehsil|hobli|mandal|"
    r"grama?\s+panchayat|sub-?cent(?:re|er)|vill(?:age)?\.?|mohalla|ward|dist(?:rict)?\.?)\b"
)
_RURAL_LOC_RE = re.compile(
    rf"(?i)(?:\b(?:hamlet|tola|majra|basti|dhani|khera|falia|wadi|taluka|tehsil|hobli|mandal|"
    rf"grama?\s+panchayat|sub-?cent(?:re|er)|vill(?:age)?\.?|mohalla|ward\s*(?:no\.?)?)\s*[:=]?\s*"
    rf"[A-Za-z0-9][A-Za-z0-9.\s-]{{0,30}}?(?=\s*(?:[-,;|()]|\d{{6}}|{_RURAL_NEXT_KW_EN}|$))|"
    r"(?:टोला|मजरा|बस्ती|ढाणी|खेड़ा|तहसील|तालुका|ग्राम\s+पंचायत|ग्राम|गाँव|गांव|मोहल्ला|वार्ड(?:\s*नं\.?)?)\s*[:=]?\s*"
    r"[\u0900-\u097f0-9\u0966-\u096f]+(?:\s+(?!(?:जिला|तहसील|तालुका|ग्राम|गाँव|गांव|वार्ड))[\u0900-\u097f0-9\u0966-\u096f]+)?"
    r"(?=\s*(?:[-,;|()]|\d{6}|[\u0966-\u096f]{6}|$))|"
    r"(?:ಹಳ್ಳಿ|ಗ್ರಾಮ\s+ಪಂಚಾಯಿತಿ|ಗ್ರಾಮ|ತಾಲೂಕು|ತಾಲ್ಲೂಕು|ಹೋಬಳಿ|ಕಾಲೋನಿ|ಓಣಿ|ಬಡಾವಣೆ|ಮೊಹಲ್ಲಾ|ವಾರ್ಡ್(?:\s*ನಂ\.?)?)\s*[:=]?\s*"
    r"[\u0c80-\u0cff0-9\u0ce6-\u0cef]+(?:\s+(?!(?:ಜಿಲ್ಲೆ|ಜಿಲ್ಲಾ|ತಾಲೂಕು|ತಾಲ್ಲೂಕು|ಗ್ರಾಮ|ಹಳ್ಳಿ|ವಾರ್ಡ್))[\u0c80-\u0cff0-9\u0ce6-\u0cef]+)?"
    r"(?=\s*(?:[-,;|()]|\d{6}|[\u0ce6-\u0cef]{6}|$)))"
)


def is_sane_clinical_date(
    year: int,
    month: int = 1,
    day: int = 1,
    *,
    min_year: int = 2000,
    max_year: int = 2030,
    allow_historical_dob: bool = False,
) -> bool:
    """Clock-independent sanity guard rejecting pre-2000 or far-future clinical visit dates."""
    lo = 1900 if allow_historical_dob else min_year
    if not (lo <= year <= max_year):
        return False
    try:
        dt.date(year, month, day)
        return True
    except ValueError:
        return False


def suppress_rural_location(text: str, *, mode: str = "taluka_hamlet") -> tuple[str, int]:
    """Suppress rural hamlet, village, taluka/tehsil/hobli, ward, and gram panchayat segments (EN/HI/KN)."""
    if not text:
        return text, 0
    count = 0
    token = "[RURAL_LOC]" if mode == "taluka_hamlet" else "[LOCATION]"

    def _sub(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return token

    out = _RURAL_LOC_RE.sub(_sub, text)
    return out, count


def coarsen_for_regulation(
    age: int | None = None,
    pin: str | None = None,
    location: str | None = None,
    *,
    framework: str = "DPDP",
    population: int | None = None,
    min_population: int | None = None,
    known_districts: set[str] | None = None,
) -> dict[str, str]:
    """Apply regulation-aware coarsening (DPDP, HIPAA Safe Harbor, or ICMR) with population threshold checks."""
    fw = framework.strip().upper()
    out: dict[str, str] = {"framework": fw}
    if fw == "HIPAA":
        pop_thresh = min_population if min_population is not None else 20000
        if age is not None:
            # 45 CFR 164.514(b)(2)(i)(C): ages over 89 aggregated to 90+
            out["age"] = "90+" if age >= 90 else str(max(0, age))
        if pin is not None:
            if population is not None and population < pop_thresh:
                out["pin"] = "000***"
            else:
                out["pin"] = generalize_pin(pin, prefix_digits=3)
        if location is not None:
            if population is not None and population < pop_thresh:
                out["location"] = "[SUPPRESSED_LOW_POP]"
            else:
                out["location"] = generalize_address_line(location, known_districts=known_districts)
    elif fw == "ICMR":
        pop_thresh = min_population if min_population is not None else 50000
        if age is not None:
            out["age"] = band_age(age, width=5, elderly_open=80)
        if pin is not None:
            if population is not None and population < pop_thresh:
                out["pin"] = generalize_pin(pin, prefix_digits=2)
            else:
                out["pin"] = generalize_pin(pin, prefix_digits=3)
        if location is not None:
            gen_loc = generalize_address_line(location, known_districts=known_districts)
            cleaned, _ = suppress_rural_location(gen_loc)
            out["location"] = re.sub(r"(?<!\d)[1-9][0-9\u0966-\u096f\u0ce6-\u0cef]{5}(?!\d)", "[PIN]", cleaned)
    else:  # DPDP default
        pop_thresh = min_population if min_population is not None else 20000
        if age is not None:
            out["age"] = band_age(age, width=10, elderly_open=85)
        if pin is not None:
            if population is not None and population < pop_thresh:
                out["pin"] = generalize_pin(pin, prefix_digits=2)
            else:
                out["pin"] = generalize_pin(pin, prefix_digits=3)
        if location is not None:
            gen_loc = generalize_address_line(location, known_districts=known_districts)
            cleaned, _ = suppress_rural_location(gen_loc)
            out["location"] = re.sub(r"(?<!\d)[1-9][0-9\u0966-\u096f\u0ce6-\u0cef]{5}(?!\d)", "[PIN]", cleaned)
    return out


def shift_days_for_key(date_key: bytes, anchor: str, min_days: int = 30, max_days: int = 365) -> int:
    """Deterministic HMAC shift in [-max_days, -min_days] U [min_days, max_days] (never < min_days)."""
    span = max_days - min_days + 1
    d = hmac.new(date_key, b"shift|" + anchor.encode("utf-8"), hashlib.sha256).digest()
    sign = -1 if (d[0] & 1) else 1
    mag = min_days + (int.from_bytes(d[1:5], "big") % span)
    return sign * mag


def shift_iso_str(iso_val: str, days: int) -> str:
    """Shift an ISO / YYYY-MM-DD / YYYY/MM/DD date or timestamp by `days`."""
    s = fold_digits(iso_val.strip())
    m = _ISO_DT_RE.match(s)
    if not m:
        return iso_val
    sep = m.group(2)
    try:
        base = dt.date(int(m.group(1)), int(m.group(3)), int(m.group(4)))
    except ValueError:
        return iso_val
    shifted = base + dt.timedelta(days=days)
    suffix = m.group(5) or ""
    if sep == "/":
        return f"{shifted.year:04d}/{shifted.month:02d}/{shifted.day:02d}{suffix}"
    return shifted.isoformat() + suffix


def shift_date_token(token: str, days: int, order_hint: str = "dmy") -> str:
    """Clock-free format-preserving date shift for ISO, YYYY/MM/DD, DMY/MDY, DD.MM.YYYY, and month-name dates."""
    s = fold_digits(token.strip())
    if _ISO_DT_RE.match(s):
        return shift_iso_str(s, days)
    m = _SLASH_DATE_FULL_RE.match(s)
    if m:
        p1, sep, p2, y_str, time_sfx = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4), m.group(5) or ""
        # Guard against clinical triplets like 1-0-1 or 0-1-0 and version numbers like 1.2.18
        if p1 == 0 or p2 == 0:
            return token
        if sep == "." and len(y_str) != 4:
            return token
        y = int(y_str)
        if len(y_str) == 2:
            if y < 15 or y > 35:
                # 2-digit years in modern hospital dates are ~2015-2035 (exclude 1-0-1 etc.)
                if y > 35:
                    y += 1900
                else:
                    return token
            else:
                y += 2000
        if y < 1900 or y > 2050:
            return token
        if order_hint == "mdy" and p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        elif p2 <= 12 and p1 <= 31:
            d, mo = p1, p2
        elif p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        else:
            return token
        try:
            shifted = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return token
        ys = f"{shifted.year:04d}" if len(y_str) == 4 else f"{shifted.year % 100:02d}"
        if order_hint == "mdy":
            return f"{shifted.month:02d}{sep}{shifted.day:02d}{sep}{ys}{time_sfx}"
        return f"{shifted.day:02d}{sep}{shifted.month:02d}{sep}{ys}{time_sfx}"

    # Month-name full date: "12 Apr 2026" or "12-Apr-2026"
    mm = _DMY_MON_RE.fullmatch(s)
    if mm:
        d, sep1, mname, sep2, y = int(mm.group(1)), mm.group(2), mm.group(3), mm.group(4), int(mm.group(5))
        mo = _EN_MONTHS.get(mname.casefold())
        if mo:
            try:
                shifted = dt.date(y, mo, d) + dt.timedelta(days=days)
                out_m = _EN_MONTH_ABBR[shifted.month] if len(mname) <= 4 else _EN_MONTH_FULL[shifted.month]
                return f"{shifted.day:02d}{sep1}{out_m}{sep2}{shifted.year:04d}"
            except ValueError:
                pass
    mm2 = _MDY_MON_RE.fullmatch(s)
    if mm2:
        mname, d, y = mm2.group(1), int(mm2.group(2)), int(mm2.group(3))
        mo = _EN_MONTHS.get(mname.casefold())
        if mo:
            try:
                shifted = dt.date(y, mo, d) + dt.timedelta(days=days)
                out_m = _EN_MONTH_ABBR[shifted.month] if len(mname) <= 4 else _EN_MONTH_FULL[shifted.month]
                return f"{out_m} {shifted.day:02d}, {shifted.year:04d}"
            except ValueError:
                pass
    # Fallback: shift any embedded dates inside the string
    shifted_inline, changed = shift_dates_in_text(token, days, order_hint=order_hint)
    return shifted_inline if changed else token


def detect_text_date_order(text: str) -> str:
    """Detect MDY vs DMY date order from document-level numeric date evidence."""
    folded = fold_digits(text)
    if re.search(r"(?i)mm/dd/yyyy|mm-dd-yyyy", folded):
        return "mdy"
    mdy_votes = 0
    dmy_votes = 0
    for m in _SLASH_INLINE_RE.finditer(folded):
        if m.group(2) == "." and len(m.group(4)) != 4:
            continue
        p1, p2 = int(m.group(1)), int(m.group(3))
        if p1 == 0 or p2 == 0:
            continue
        if p1 <= 12 and p2 > 12 and p2 <= 31:
            mdy_votes += 1
        elif p1 > 12 and p1 <= 31 and p2 <= 12:
            dmy_votes += 1
    if mdy_votes > dmy_votes and mdy_votes >= 1:
        return "mdy"
    return "dmy"


def shift_dates_in_text(text: str, days: int, order_hint: str = "dmy") -> tuple[str, int]:
    """Shift all clinical/visit dates in free text while preserving doses, versions, IDs, and stay lengths."""
    if not text:
        return text, 0
    count = 0

    # 1. ISO & YYYY/MM/DD dates (ASCII and Devanagari digits)
    def _sub_iso(m: re.Match[str]) -> str:
        nonlocal count
        y = int(fold_digits(m.group(1)))
        sep = m.group(2)
        mo = int(fold_digits(m.group(3)))
        d = int(fold_digits(m.group(4)))
        if y < 1990 or y > 2040 or not (1 <= mo <= 12) or not (1 <= d <= 31):
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        if sep == "/":
            return f"{sh.year:04d}/{sh.month:02d}/{sh.day:02d}"
        return sh.isoformat()

    out = _ISO_INLINE_RE.sub(_sub_iso, text)

    # 2. Numeric DMY/MDY/DD.MM.YYYY dates (ASCII & Devanagari digits; skips doses 1-0-1 & versions)
    def _sub_slash(m: re.Match[str]) -> str:
        nonlocal count
        p1 = int(fold_digits(m.group(1)))
        sep = m.group(2)
        p2 = int(fold_digits(m.group(3)))
        y_str = fold_digits(m.group(4))
        # Skip 1-0-1 / 0-1-0 medication frequency triplets, invalid day/month 0, and dotted software versions
        if p1 == 0 or p2 == 0:
            return m.group(0)
        if sep == "-" and len(y_str) == 1:
            return m.group(0)
        if sep == "." and len(y_str) != 4:
            return m.group(0)
        y = int(y_str)
        if len(y_str) == 2:
            # 2-digit year: must be in plausible visit range 2015-2035 (excludes 1-0-1, 01-01-01 doses)
            if not (15 <= y <= 35):
                return m.group(0)
            y += 2000
        elif not (1990 <= y <= 2040):
            return m.group(0)
        if order_hint == "mdy" and p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        elif p2 <= 12 and p1 <= 31:
            d, mo = p1, p2
        elif p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        else:
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        ys = f"{sh.year:04d}" if len(y_str) == 4 else f"{sh.year % 100:02d}"
        if order_hint == "mdy":
            return f"{sh.month:02d}{sep}{sh.day:02d}{sep}{ys}"
        return f"{sh.day:02d}{sep}{sh.month:02d}{sep}{ys}"

    out = _SLASH_INLINE_RE.sub(_sub_slash, out)

    # 3. English month-name dates ("12 Apr 2026", "Apr 12, 2026")
    def _sub_dmy_mon(m: re.Match[str]) -> str:
        nonlocal count
        d = int(fold_digits(m.group(1)))
        sep1, mname, sep2 = m.group(2), m.group(3), m.group(4)
        y = int(fold_digits(m.group(5)))
        mo = _EN_MONTHS.get(mname.casefold())
        if not mo or not (1990 <= y <= 2040):
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        out_m = _EN_MONTH_ABBR[sh.month] if len(mname) <= 4 else _EN_MONTH_FULL[sh.month]
        return f"{sh.day:02d}{sep1}{out_m}{sep2}{sh.year:04d}"

    out = _DMY_MON_RE.sub(_sub_dmy_mon, out)

    def _sub_mdy_mon(m: re.Match[str]) -> str:
        nonlocal count
        mname = m.group(1)
        d = int(fold_digits(m.group(2)))
        y = int(fold_digits(m.group(3)))
        mo = _EN_MONTHS.get(mname.casefold())
        if not mo or not (1990 <= y <= 2040):
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        out_m = _EN_MONTH_ABBR[sh.month] if len(mname) <= 4 else _EN_MONTH_FULL[sh.month]
        return f"{out_m} {sh.day:02d}, {sh.year:04d}"

    out = _MDY_MON_RE.sub(_sub_mdy_mon, out)

    # 4. Partial English month dates ("5 September", "29 Feb") using fixed leap reference year 2024
    # Guard: never corrupt lowercase English verbs "may" / "march" (e.g. "5 may need insulin", "2 march forward")
    def _sub_partial_mon(m: re.Match[str]) -> str:
        nonlocal count
        d = int(fold_digits(m.group(1)))
        mname = m.group(2)
        if mname in ("may", "march"):
            return m.group(0)
        if mname.casefold() in ("may", "march") and _MODAL_VERB_AFTER_MAY_RE.match(out[m.end():m.end() + 25]):
            return m.group(0)
        mo = _EN_MONTHS.get(mname.casefold())
        if not mo or not (1 <= d <= 31):
            return m.group(0)
        try:
            sh = dt.date(2024, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        out_m = _EN_MONTH_ABBR[sh.month] if len(mname) <= 4 else _EN_MONTH_FULL[sh.month]
        return f"{sh.day} {out_m}"

    out = _PARTIAL_MON_RE.sub(_sub_partial_mon, out)

    # 5. Hindi month-name dates ("15 मार्च 2026", "15-मार्च-2026")
    def _sub_hi_mon(m: re.Match[str]) -> str:
        nonlocal count
        d = int(fold_digits(m.group(1)))
        sep1 = m.group(2)
        mname = m.group(3).rstrip(".")
        sep2 = m.group(4)
        y = int(fold_digits(m.group(5)))
        mo = _HI_MONTHS.get(mname)
        if not mo or not (1990 <= y <= 2040):
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        return f"{sh.day}{sep1}{_HI_MONTH_LIST[sh.month]}{sep2}{sh.year:04d}"

    out = _HI_DMY_MON_RE.sub(_sub_hi_mon, out)

    # 6. Kannada month-name dates ("15 ಮಾರ್ಚ್ 2026", "15-ಮಾರ್ಚ್-2026", "೧೫ ಮಾರ್ಚ್ ೨೦೨೬")
    def _sub_kn_mon(m: re.Match[str]) -> str:
        nonlocal count
        d = int(fold_digits(m.group(1)))
        sep1 = m.group(2)
        mname = m.group(3).rstrip(".")
        sep2 = m.group(4)
        y = int(fold_digits(m.group(5)))
        mo = _KN_MONTHS.get(mname)
        if not mo or not (1990 <= y <= 2040):
            return m.group(0)
        try:
            sh = dt.date(y, mo, d) + dt.timedelta(days=days)
        except ValueError:
            return m.group(0)
        count += 1
        return f"{sh.day}{sep1}{_KN_MONTH_LIST[sh.month]}{sep2}{sh.year:04d}"

    out = _KN_DMY_MON_RE.sub(_sub_kn_mon, out)
    return out, count


def band_age(age: int, width: int = 5, elderly_open: int = 85) -> str:
    """Return a disjoint age band that strictly contains `age` (R-127)."""
    if age < 0:
        return "[AGE]"
    if age >= elderly_open:
        return f"{elderly_open}+"
    lo = (age // width) * width
    hi = min(lo + width - 1, elderly_open - 1)
    return f"{lo}-{hi}"


def band_ages_in_text(text: str, width: int = 5, elderly_open: int = 85) -> tuple[str, int]:
    """Band exact ages in English, Hinglish, and Hindi text while NEVER banding illness durations."""
    if not text:
        return text, 0
    count = 0

    def _safe_band(val_str: str) -> str | None:
        v = int(fold_digits(val_str))
        if 0 <= v <= 120:
            return band_age(v, width=width, elderly_open=elderly_open)
        return None

    # 1. Explicit Age / Age/Sex / Umar / आयु / उम्र labeled values
    def _sub_labeled(m: re.Match[str]) -> str:
        nonlocal count
        # Skip if already banded (followed immediately by '-' or '+')
        end_pos = m.end(1)
        if end_pos < len(text) and text[end_pos] in "-+":
            return m.group(0)
        b = _safe_band(m.group(1))
        if b is None:
            return m.group(0)
        count += 1
        return b + m.group(2)

    out = _AGE_LABELED_RE.sub(_sub_labeled, text)

    # 2. Inline "45 Yrs/M", "45Y/F", "45/M", or compact "44F" / "44M" (guard against temps/catheters/BP)
    def _sub_inline_sex(m: re.Match[str]) -> str:
        nonlocal count
        pre = out[max(0, m.start() - 25):m.start()]
        post = out[m.end():m.end() + 20]
        suf = m.group(2)
        if "/" not in suf and "y" not in suf.casefold():
            if int(m.group(1)) >= 96 or re.search(r"(?i)(?:temp|fever|febrile|deg|°|foley|cath|catheter|fr\b)", pre + " " + post):
                return m.group(0)
        if _DURATION_PRE_RE.search(pre) or re.search(r"(?i)(?:bp|pulse|spo2|ward|bed|room)\s*[:=]?\s*$", pre):
            return m.group(0)
        # Skip already-banded like "45-49/M" (preceded by '-')
        if m.start() > 0 and out[m.start() - 1] == "-":
            return m.group(0)
        b = _safe_band(m.group(1))
        if b is None:
            return m.group(0)
        count += 1
        return b + m.group(2)

    out = _AGE_INLINE_SEX_RE.sub(_sub_inline_sex, out)

    # 3. Inline "45-year-old", "45 yrs old", "45 yo", "45 वर्षीय"
    def _sub_inline_yo(m: re.Match[str]) -> str:
        nonlocal count
        pre = out[max(0, m.start() - 25):m.start()]
        post = out[m.end():m.end() + 20]
        if _DURATION_PRE_RE.search(pre) or _DURATION_POST_RE.search(post):
            return m.group(0)
        if m.start() > 0 and out[m.start() - 1] == "-":
            return m.group(0)
        b = _safe_band(m.group(1))
        if b is None:
            return m.group(0)
        count += 1
        return b + m.group(2)

    out = _AGE_INLINE_YO_RE.sub(_sub_inline_yo, out)

    # 4. Hindi आयु/उम्र with Devanagari/ASCII digits
    if "आयु" in out or "उम्र" in out:
        def _sub_hi_age(m: re.Match[str]) -> str:
            nonlocal count
            b = _safe_band(m.group(1))
            if b is None:
                return m.group(0)
            count += 1
            return b

        out = re.sub(r"(?<=(?:आयु|उम्र)\s*[:=]?\s*)([0-9०-९]{1,3})(?=\s*(?:वर्ष|साल|/))", _sub_hi_age, out)

    # 5. Kannada ವಯಸ್ಸು/ವರ್ಷ with Kannada/ASCII digits
    if "ವಯಸ್ಸು" in out or "ವರ್ಷ" in out:
        def _sub_kn_age(m: re.Match[str]) -> str:
            nonlocal count
            b = _safe_band(m.group(1))
            if b is None:
                return m.group(0)
            count += 1
            return b

        out = re.sub(r"(?<=ವಯಸ್ಸು\s*[:=]?\s*)([0-9೦-೯]{1,3})(?=\s*(?:ವರ್ಷ|/))", _sub_kn_age, out)

    return out, count


def dob_to_year(dob_val: str) -> str:
    """Convert DOB string to 4-digit year YYYY per D-005 (valid FHIR R4, consistent with age band)."""
    s = fold_digits(dob_val)
    m = re.search(r"\b(19\d{2}|20[0-2]\d)\b", s)
    return m.group(1) if m else "[DOB]"


def generalize_pin(pin: str, prefix_digits: int = 3) -> str:
    """Coarsen 6-digit Indian PIN code to `prefix_digits` + ***."""
    dig = "".join(ch for ch in fold_digits(pin) if ch.isdigit())
    if len(dig) == 6:
        return dig[:prefix_digits] + "*" * (6 - prefix_digits)
    return "[PIN]"


def generalize_address_line(
    addr_val: str,
    known_districts: set[str] | None = None,
    known_districts_deva: set[str] | None = None,
) -> str:
    """Generalize an unstructured Address / पता value: remove house, ward, mohalla, landmark, village, tehsil, PIN; keep district."""
    val = addr_val.strip()
    if not val:
        return addr_val
    # 1. Explicit "Dist. <Name>" / "District <Name>" / "जिला <Name>" / "ಜಿಲ್ಲೆ <Name>" segment
    m = _DIST_SEGMENT_RE.search(val)
    if m:
        seg = (m.group(1) or m.group(2) or m.group(3) or "").strip(" ,;:-")
        if seg:
            return seg
    # 2. Match any known dataset district name inside comma-separated address parts
    if known_districts_deva and has_devanagari(val):
        for d in sorted(known_districts_deva, key=len, reverse=True):
            if d in val:
                return f"जिला {d}"
    if known_districts:
        parts = [p.strip(" ,;:-") for p in re.split(r"[,;\-]", val) if p.strip()]
        for part in reversed(parts):
            low = canonical_latin_name(part)
            if low in known_districts:
                return f"Dist. {part}"
            # Also check if a known district name is a standalone word inside the tail segment
            for d in sorted(known_districts, key=len, reverse=True):
                if re.search(r"(?<![a-z])" + re.escape(d) + r"(?![a-z])", low):
                    return f"Dist. {d.title()}"
    return "[ADDRESS]"
