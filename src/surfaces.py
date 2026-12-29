"""Hidden surface sanitization: paths/filenames, CSV headers, metadata fields, base64 attachments."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote

import regex as re

from src.textnorm import fold_digits
from src.translit import has_indic_script, strip_diacritics_latin, transliterate_to_latin

_PHONE_STEM_RE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")
_AADHAAR_STEM_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s_-]?\d{4}[\s_-]?\d{4})(?!\d)")
_TIMESTAMP_12_RE = re.compile(r"^20[12]\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{4}$")
_ABHA_STEM_RE = re.compile(r"(?<!\d)91-\d{4}-\d{4}-\d{4}(?!\d)")
_PAN_STEM_RE = re.compile(r"(?<!PSN-)(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")
_EMAIL_STEM_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[\w.+-]+@[\w-]+\.[\w.]+(?![A-Za-z0-9])")
_INS_STEM_RE = re.compile(r"(?<![A-Za-z0-9])(?:PMJAY-[A-Z]{2}-\d{6,12}|POL/\d{2}/\d{6,10})(?![A-Za-z0-9])", re.I)
# Underscore-safe generic MRN shapes (fixes \b-after-underscore bug + IP[-/]\d{2}[-/]\d{4,} + unseen prefixes)
_MRN_STEM_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Za-z]{2,6}[-/]\d{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/][A-Za-z]{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/]\d{5,}|"
    r"[A-Za-z]{2,6}\d{4}[-/]\d{4,}|"
    r"(?:ADM|IPD|OPD|UHID|MRN|PAT|REG|PID|HID)[-_]?\d{4,}"
    r")(?![A-Za-z0-9])",
    re.I,
)
_NON_MRN_STEM_PFX = frozenset({"icd", "loinc", "covid", "bill", "smp", "pkg", "hbp", "trip", "ref", "lab", "bed", "ward", "room", "psn", "rec"})
_PERSON_FILE_PREFIX_RE = re.compile(
    r"(?:^|_)(?:summary|report|patient|rx|ds|discharge|rogi|रोगी|मरीज|मरीज़|"
    r"ರೋಗಿ|ವರದಿ|ಪತ್ರ|ಚೀಟಿ|ವಿವರ|ದಾಖಲೆ|ಬಿಡುಗಡೆ|ಸಾರಾಂಶ)_"
    r"(?!index\b|lookup\b|notes?\b|list\b|data\b|summary\b|report\b|records?\b|bundle\b|form\b|"
    r"names?\b|ids?\b|refs?\b|info\b|details?\b|profile\b|age\b|sex\b|gender\b|dob\b|"
    r"ಪಟ್ಟಿ|ಡೇಟಾ|ಮಾಹಿತಿ|ನಮೂನೆ|ಸಂಖ್ಯೆ|ವರದಿ|ಪತ್ರ|ಚೀಟಿ|ವಿವರ|ದಾಖಲೆ|ಬಿಡುಗಡೆ|ಸಾರಾಂಶ|ರೋಗಿ|ವಾರ್ಡ್|ಚಿಕಿತ್ಸೆ|ಔಷಧ)"
    r"[A-Za-z\u0900-\u097f\u0c80-\u0cff]{2,}",
    re.I,
)
# Path segment with person-like words + ID digits (handles 2-4 words, dots like Md., hyphens)
_PATH_SEG_PII_RE = re.compile(
    r"(?:\\|/)([A-Za-z][A-Za-z.]{1,20}(?:_[A-Za-z][A-Za-z.]{1,20}){1,3}_[0-9A-Za-z-]{4,})(?=\\|/|$)"
)
_DOTTED_USER_RE = re.compile(r"^[a-z]{2,12}\.[a-z]{3,20}\.[a-z]{2,20}$", re.I)

_SAFE_SURFACE_WORDS = frozenset({
    "patient", "patients", "name", "first", "last", "full", "relative", "guardian", "father", "mother",
    "husband", "wife", "doctor", "hospital", "ward", "unit", "department", "district", "village", "city",
    "address", "pin", "code", "postal", "phone", "mobile", "contact", "email", "aadhaar", "aadhar", "abha",
    "mrn", "uhid", "pan", "pmjay", "policy", "insurance", "package", "amount", "inr", "date", "time",
    "birth", "dob", "age", "sex", "gender", "diagnosis", "medication", "procedure", "test", "lab",
    "result", "reference", "range", "unit", "vital", "vitals", "blood", "pressure", "heart", "rate",
    "pulse", "temp", "temperature", "spo2", "weight", "height", "discharge", "summary", "report",
    "notes", "note", "visitor", "log", "nursing", "clinical", "record", "records", "index", "lookup",
    "keys", "meta", "export", "source", "path", "dir", "folder", "bundle", "claim", "claims", "bill",
    "billing", "registered", "collected", "reported", "visit", "visits", "admission", "status", "trip",
    "asha", "workers", "protocol", "icd", "loinc", "legacy", "clean", "data", "file", "sheet", "card",
    "rogi", "naam", "ling", "umar", "janm", "dinank", "sambandh", "abhibhavak", "pata", "gram", "zila",
    "jila", "sampark", "gaon", "tehsil", "tithi", "reg", "no", "id", "mm", "dd", "yyyy", "dr",
})
_TITLE_PAIR_RE = re.compile(r"(?<![A-Za-z])([A-Z][a-z]{2,})[\s_.-]+([A-Z][a-z]{2,})(?![A-Za-z])")


def looks_like_person_label(text: str) -> bool:
    """Detect two consecutive Title-Case non-clinical words (e.g. canary/person names in paths/headers/keys)."""
    for m in _TITLE_PAIR_RE.finditer(text):
        w1, w2 = m.group(1).casefold(), m.group(2).casefold()
        if w1 not in _SAFE_SURFACE_WORDS and w2 not in _SAFE_SURFACE_WORDS:
            return True
    return False


def _has_generic_mrn(comp: str) -> bool:
    for m in _MRN_STEM_RE.finditer(comp):
        tok = m.group(1)
        pfx = re.split(r"[-/\d]", tok, maxsplit=1)[0].casefold()
        if pfx not in _NON_MRN_STEM_PFX and sum(1 for c in tok if c.isdigit()) >= 4:
            return True
    return False


def _hmac_comp(filename_key: bytes, comp: str, ext: str = "") -> str:
    h = hmac.new(filename_key, b"fname|" + comp.encode("utf-8"), hashlib.sha256).hexdigest()[:12]
    return f"rec_{h}{ext}"


def _has_aadhaar_stem(comp: str) -> bool:
    for m in _AADHAAR_STEM_RE.finditer(comp):
        digits = "".join(ch for ch in m.group(1) if ch.isdigit())
        if len(digits) == 12 and not _TIMESTAMP_12_RE.match(digits):
            return True
    return False


def component_has_pii(
    comp: str,
    extra_tokens: set[str] | None = None,
    mrns: set[str] | None = None,
) -> bool:
    """Check if a directory name, filename stem, header, or key embeds phone, direct ID, MRN, person-filename, or registry PII."""
    folded_comp = fold_digits(comp)
    if (
        _PHONE_STEM_RE.search(folded_comp)
        or _has_aadhaar_stem(folded_comp)
        or _ABHA_STEM_RE.search(folded_comp)
        or _PAN_STEM_RE.search(comp)
        or _EMAIL_STEM_RE.search(comp)
        or _INS_STEM_RE.search(comp)
        or _has_generic_mrn(comp)
        or _PERSON_FILE_PREFIX_RE.search(comp)
        or looks_like_person_label(comp)
    ):
        return True
    low = comp.casefold()
    if mrns and any(ch.isdigit() for ch in low):
        cand_mrns = set(re.findall(r"[a-z0-9][a-z0-9/-]{3,}[a-z0-9]", low))
        if any(c in mrns for c in cand_mrns):
            return True
        for seg in re.split(r"[_\s]+", low):
            if seg and seg in mrns:
                return True
    if extra_tokens:
        # O(|words in component|) check + Devanagari/Kannada transliteration + Latin diacritic folding + other Indic scripts
        search_low = (
            transliterate_to_latin(comp).casefold()
            if has_indic_script(comp)
            else strip_diacritics_latin(comp).casefold()
        )
        for w in re.findall(r"[a-z]{4,}", search_low):
            if w not in _SAFE_SURFACE_WORDS and w in extra_tokens:
                return True
        for ow in re.findall(r"(?:(?![\p{Latin}\p{Devanagari}\p{Kannada}])\p{L})(?:(?![\p{Latin}\p{Devanagari}\p{Kannada}])[\p{L}\p{M}]){1,40}", comp):
            if ow in extra_tokens:
                return True
        for knw in re.findall(r"[\u0c80-\u0cff]{2,}", comp):
            if knw in extra_tokens:
                return True
    return False


def sanitize_rel_path(
    rel_path: str,
    filename_key: bytes,
    used_paths: set[str],
    extra_tokens: set[str] | None = None,
    mrns: set[str] | None = None,
) -> tuple[str, bool]:
    """Rename only PII-bearing directory/file components to deterministic HMAC tokens (R-68)."""
    p = Path(rel_path)
    parts = list(p.parts)
    changed = False
    out_parts: list[str] = []
    for idx, comp in enumerate(parts):
        is_last = idx == len(parts) - 1
        stem = Path(comp).stem if is_last else comp
        ext = Path(comp).suffix if is_last else ""
        if component_has_pii(stem, extra_tokens=extra_tokens, mrns=mrns):
            changed = True
            out_parts.append(_hmac_comp(filename_key, "/".join(parts[: idx + 1]), ext))
        else:
            out_parts.append(comp)
    candidate = "/".join(out_parts)
    if candidate in used_paths:
        ext = Path(out_parts[-1]).suffix
        counter = 1
        while candidate in used_paths:
            out_parts[-1] = _hmac_comp(filename_key, f"{rel_path}#{counter}", ext)
            candidate = "/".join(out_parts)
            counter += 1
    used_paths.add(candidate)
    return candidate, changed


def sanitize_header(
    header: list[str],
    clean_fn: Callable[[str], tuple[str, int]],
    extra_tokens: set[str] | None = None,
    mrns: set[str] | None = None,
) -> tuple[list[str], int]:
    """Scrub CSV/TSV header cells if they contain ANY PII (replacing whole PII header cell cleanly with col_i)."""
    out: list[str] = []
    total_hits = 0
    for i, h in enumerate(header):
        cleaned, hits = clean_fn(h)
        if hits > 0 or component_has_pii(h, extra_tokens=extra_tokens, mrns=mrns):
            # Replace entire PII-bearing header (e.g., "<MRN> <FirstName>" or canary name) so no partial name survives
            out.append(f"col_{i}")
            total_hits += max(1, hits)
        else:
            out.append(h)
    return out, total_hits


def sanitize_metadata_str(
    val: str,
    clean_fn: Callable[[str], tuple[str, int]],
    extra_tokens: set[str] | None = None,
    mrns: set[str] | None = None,
) -> tuple[str, int]:
    """Scrub export paths, operator usernames, source identifiers, and name-like strings in metadata fields."""
    hits = 0
    work = val
    # 1. Scrub PII-bearing path segments BEFORE clean_fn so [PERSON] brackets don't mask trailing ID digits
    if _PATH_SEG_PII_RE.search(work):
        work = _PATH_SEG_PII_RE.sub(lambda m: m.group(0)[0] + "[REDACTED]", work)
        hits += 1
    if "/" in work or "\\" in work:
        segs = re.split(r"([\\/])", work)
        new_segs: list[str] = []
        for seg in segs:
            if seg in ("/", "\\") or not seg:
                new_segs.append(seg)
                continue
            # Also scrub any folder/file segment containing _<4+ digits> alongside letters (e.g. Name_064511)
            seg_is_id_folder = bool(re.search(r"[A-Za-z].*_\d{4,}$", seg) and not re.search(r"20\d{2}_\d{2}\.", seg))
            if seg_is_id_folder or component_has_pii(seg, extra_tokens=extra_tokens, mrns=mrns):
                new_segs.append("[REDACTED]")
                hits += 1
            else:
                new_segs.append(seg)
        work = "".join(new_segs)

    cleaned, ch = clean_fn(work)
    hits += ch

    if "/" in cleaned or "\\" in cleaned:
        # Final guard: if clean_fn replaced part of a path segment with [PERSON]/[ID], redact the entire segment
        segs = re.split(r"([\\/])", cleaned)
        new_segs = []
        for seg in segs:
            if seg in ("/", "\\") or not seg:
                new_segs.append(seg)
                continue
            if "[PERSON]" in seg or "[ID]" in seg or "[RELATIVE]" in seg:
                new_segs.append("[REDACTED]")
                hits += 1
            else:
                new_segs.append(seg)
        cleaned = "".join(new_segs)
    elif _DOTTED_USER_RE.match(cleaned.strip()):
        cleaned = "[OPERATOR]"
        hits += 1
    elif looks_like_person_label(cleaned) or component_has_pii(cleaned, extra_tokens=extra_tokens, mrns=mrns):
        cleaned = "[REDACTED]"
        hits += 1
    return cleaned, hits


_INNER_B64_RE = re.compile(r"^[A-Za-z0-9+/_-]{16,}={0,2}$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_HEX_DIGEST_LENGTHS = frozenset({32, 40, 56, 64, 96, 128})
_HEX_EVEN_RE = re.compile(r"^(?:[0-9a-fA-F]{2}){8,}$")
_PERCENT_ENC_RE = re.compile(r"%[0-9A-Fa-f]{2}")


def _is_uuid_or_hex_digest(compact: str) -> bool:
    if _UUID_RE.match(compact):
        return True
    if _HEX_DIGEST_RE.match(compact) and len(compact) in _HEX_DIGEST_LENGTHS:
        return True
    return False


def decode_and_sanitize_base64(
    b64_str: str,
    clean_fn: Callable[[str], tuple[str, int]],
    _depth: int = 0,
    _max_depth: int = 4,
) -> tuple[str, bool, int]:
    """Decode standard or URL-safe base64 UTF-8 text (including nested base64-in-base64), sanitize, and re-encode (R-66).

    Explicitly skips UUIDs and hex-encoded cryptographic digests (MD5/SHA-1/SHA-224/SHA-256/SHA-384/SHA-512)
    to avoid false-positive base64 peeling.
    """
    compact = "".join(b64_str.split())
    if len(compact) < 12 or _is_uuid_or_hex_digest(compact):
        return b64_str, False, 0
    is_urlsafe = ("-" in compact or "_" in compact) and ("+" not in compact and "/" not in compact)
    padded = compact + "=" * (-len(compact) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded) if is_urlsafe else base64.b64decode(padded, validate=True)
        txt = raw.decode("utf-8", errors="strict")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return b64_str, False, 0
    if not txt or sum(1 for ch in txt if ch.isprintable() or ch in "\r\n\t") / len(txt) < 0.9:
        return b64_str, False, 0
    enc = base64.urlsafe_b64encode if is_urlsafe else base64.b64encode
    inner_compact = "".join(txt.split())
    if _depth < _max_depth and len(inner_compact) >= 16 and _INNER_B64_RE.match(inner_compact) and not _is_uuid_or_hex_digest(inner_compact):
        inner_clean, inner_ok, inner_hits = decode_and_sanitize_base64(
            txt, clean_fn, _depth=_depth + 1, _max_depth=_max_depth
        )
        if inner_ok:
            re_enc = enc(inner_clean.encode("utf-8")).decode("ascii")
            return re_enc, True, inner_hits
    cleaned, hits = clean_fn(txt)
    re_enc = enc(cleaned.encode("utf-8")).decode("ascii")
    return re_enc, True, hits


def decode_and_sanitize_hex(
    hex_str: str,
    clean_fn: Callable[[str], tuple[str, int]],
) -> tuple[str, bool, int]:
    """Decode hex-encoded printable UTF-8 payloads, sanitize PII, and re-encode preserving hex casing.

    Skips UUIDs and random hex digests that do not decode to clean printable text.
    """
    compact = "".join(hex_str.split())
    if not _HEX_EVEN_RE.match(compact) or _UUID_RE.match(compact):
        return hex_str, False, 0
    try:
        raw = bytes.fromhex(compact)
        txt = raw.decode("utf-8", errors="strict")
    except (ValueError, UnicodeDecodeError):
        return hex_str, False, 0
    if not txt or not txt.strip() or sum(1 for ch in txt if ch.isprintable() or ch in "\r\n\t") / len(txt) < 0.9:
        return hex_str, False, 0
    # Avoid treating arbitrary ASCII-range SHA digests as hex text unless they look like real text (space/punct/HIT)
    is_upper = compact == compact.upper()
    cleaned, hits = clean_fn(txt)
    if hits == 0 and len(compact) in _HEX_DIGEST_LENGTHS and not any(ch in txt for ch in ":=,;-\n\t"):
        if not (" " in txt and any(ch.isalnum() for ch in txt)):
            return hex_str, False, 0
    re_hex = cleaned.encode("utf-8").hex()
    return (re_hex.upper() if is_upper else re_hex), True, hits


def decode_and_sanitize_percent(
    encoded: str,
    clean_fn: Callable[[str], tuple[str, int]],
    _depth: int = 0,
    _max_depth: int = 3,
) -> tuple[str, bool, int]:
    """Decode URL-percent-encoded surfaces (including nested double-encoding), sanitize, and re-encode."""
    if not encoded or not _PERCENT_ENC_RE.search(encoded):
        return encoded, False, 0
    decoded = unquote(encoded)
    if decoded == encoded:
        return encoded, False, 0
    if sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t") / max(1, len(decoded)) < 0.85:
        return encoded, False, 0
    if _depth < _max_depth and _PERCENT_ENC_RE.search(decoded):
        inner_clean, inner_ok, inner_hits = decode_and_sanitize_percent(
            decoded, clean_fn, _depth=_depth + 1, _max_depth=_max_depth
        )
        if inner_ok:
            return quote(inner_clean, safe=":/?&=#"), True, inner_hits
    cleaned, hits = clean_fn(decoded)
    return quote(cleaned, safe=":/?&=#"), True, hits


def peel_and_sanitize_surface(
    val: str,
    clean_fn: Callable[[str], tuple[str, int]],
    _depth: int = 0,
    _max_depth: int = 4,
) -> tuple[str, bool, int]:
    """Recursively peel URL-percent, hex, and base64 encodings (e.g. percent-encoded base64), sanitize, and re-encode."""
    if _depth >= _max_depth or not val:
        return val, False, 0

    def _recurse_clean(inner: str) -> tuple[str, int]:
        peeled, ok_inner, h_inner = peel_and_sanitize_surface(
            inner, clean_fn, _depth=_depth + 1, _max_depth=_max_depth
        )
        if ok_inner:
            return peeled, h_inner
        return clean_fn(inner)

    out, ok, hits = decode_and_sanitize_percent(val, _recurse_clean)
    if ok:
        return out, True, hits
    out, ok, hits = decode_and_sanitize_hex(val, _recurse_clean)
    if ok:
        return out, True, hits
    return decode_and_sanitize_base64(val, _recurse_clean)
