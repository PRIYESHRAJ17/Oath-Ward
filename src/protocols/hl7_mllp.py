"""Live Hospital HL7 v2 MLLP TCP Socket Interceptor & Sanitizer (Layer 1 — Protocol Shield).

Implements real HL7 v2.5.1 Minimal Lower Layer Protocol framing (0x0B VT ... 0x1C 0x0D FS+CR),
custom field separator & escaping (`^~\\&`) handling, segment-aware PHI sanitization across
PID, PD1, NK1, PV1, GT1, ORC, OBR, OBX, NTE, TXA, AL1, DG1, MRG, IN1 preserving clinical codes,
Unicode-safe EN/HI/KN name matching, HH:MM:SS timestamp coarsening, MSH/MSA ACK generation,
and a configurable ThreadingTCPServer MLLP listener (`max_frame_bytes`, `idle_timeout_s`).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import os
import secrets
import socket
import socketserver
import threading
from typing import Any

import regex as re

from src.detect.rules import scrub_strict_ids
from src.indic.contextual_firewall import compute_diri_uniqueness
from src.privacy import dob_to_year, shift_days_for_key
from src.protocols.iomt_defense import IoMTIntrusionGuard
from src.pseudonym import issue_psn
from src.sanitize.text import sanitize_text_doc
from src.secure import derive_keys
from src.security.prompt_firewall import scan_and_neutralize_text

MLLP_START = b"\x0b"
MLLP_END = b"\x1c\x0d"


def _hkdf_sha256(ikm: bytes, info: bytes, length: int = 32) -> bytes:
    prk = hmac.new(b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def _resolve_secret(
    secret_bytes: bytes | None = None,
    secret_key: bytes | str | None = None,
    *,
    purpose: str = "hl7-mllp",
) -> bytes:
    """Resolve explicit secret or derive via HKDF from env, else fresh CSPRNG (zero hardcoded literals)."""
    if secret_bytes is not None:
        return bytes(secret_bytes)
    if secret_key is not None:
        raw = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
        if not raw:
            raise ValueError("secret_key must not be empty.")
        return raw
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    env_raksha = os.environ.get("RAKSHA_SECRET", "").strip()
    base = (env_master or env_raksha).encode("utf-8") if (env_master or env_raksha) else None
    if base is not None:
        return _hkdf_sha256(base, f"OathWard-Protocol-{purpose}-v1".encode("utf-8"), length=32)
    return secrets.token_bytes(32)


def frame_mllp(hl7_message: str) -> bytes:
    """Wrap an HL7 v2 message in MLLP framing bytes."""
    norm = hl7_message.replace("\r\n", "\r").replace("\n", "\r").strip("\r")
    return MLLP_START + norm.encode("utf-8") + MLLP_END


def unframe_mllp(data: bytes) -> str:
    """Strip MLLP VT/FS/CR framing bytes and decode UTF-8 HL7 payload."""
    raw = data
    if raw.startswith(MLLP_START):
        raw = raw[1:]
    if raw.endswith(MLLP_END):
        raw = raw[:-2]
    elif raw.endswith(b"\x1c"):
        raw = raw[:-1]
    return raw.decode("utf-8", errors="replace")


def _parse_hl7_delimiters(segments: list[str]) -> tuple[str, str, str, str, str]:
    """Extract (field_sep, comp_sep, rep_sep, esc_char, subcomp_sep) from MSH per HL7 v2.5.1."""
    field_sep = "|"
    enc = "^~\\&"
    for seg in segments:
        if seg[:3].upper() == "MSH" and len(seg) >= 4 and not seg[3].isalnum() and not seg[3].isspace():
            field_sep = seg[3]
            rest = seg[4:].split(field_sep, 1)[0]
            if len(rest) >= 3:
                enc = rest
            break
    comp_sep = enc[0] if len(enc) >= 1 else "^"
    rep_sep = enc[1] if len(enc) >= 2 else "~"
    esc_char = enc[2] if len(enc) >= 3 else "\\"
    subcomp_sep = enc[3] if len(enc) >= 4 else "&"
    return field_sep, comp_sep, rep_sep, esc_char, subcomp_sep


_EXCLUDED_NAME_TOKENS = frozenset({
    "dr", "mr", "ms", "mrs", "miss", "prof", "jr", "sr", "ii", "iii", "iv", "md", "rn", "do",
})
_FREE_TEXT_HMS_RE = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d):([0-5]\d)(?:\.\d+)?(?=\b|[+-]\d{2}:?\d{2}|Z|\s|$)")


def _unescape_hl7_text(val: str, field_sep: str, comp_sep: str, rep_sep: str, esc_char: str, subcomp_sep: str) -> str:
    """Single-pass HL7 v2.5.1 escape decoder so `\\E\\F\\E\\` decodes cleanly to `\\F\\`."""
    if not val or esc_char not in val:
        return val
    e = re.escape(esc_char)
    tok_map = {
        "F": field_sep,
        "S": comp_sep,
        "R": rep_sep,
        "T": subcomp_sep,
        "E": esc_char,
        ".br": " ",
    }
    pat = re.compile(rf"{e}(F|S|R|T|E|\.br){e}", flags=re.IGNORECASE)

    def _sub(m: re.Match[str]) -> str:
        code = m.group(1)
        if code.lower() == ".br":
            return " "
        return tok_map.get(code.upper(), m.group(0))

    return pat.sub(_sub, val)


def _escape_hl7_text(val: str, field_sep: str, comp_sep: str, rep_sep: str, esc_char: str, subcomp_sep: str) -> str:
    """Re-escape HL7 v2.5.1 delimiter characters inside free-text fields after scrubbing."""
    if not val:
        return val
    out = val.replace(esc_char, f"{esc_char}E{esc_char}")
    out = out.replace(field_sep, f"{esc_char}F{esc_char}")
    out = out.replace(comp_sep, f"{esc_char}S{esc_char}")
    out = out.replace(rep_sep, f"{esc_char}R{esc_char}")
    out = out.replace(subcomp_sep, f"{esc_char}T{esc_char}")
    return out


def _shift_hl7_ts(ts_val: str, shift_days: int, *, coarsen_hms: bool = True) -> str:
    """Shift HL7 v2 timestamp date by `shift_days` and coarsen HH:MM:SS sub-hour precision."""
    s = ts_val.strip()
    if len(s) >= 8 and s[:8].isdigit():
        try:
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])) + dt.timedelta(days=shift_days)
        except ValueError:
            return ts_val
        date_part = d.strftime("%Y%m%d")
        tail = s[8:]
        if not tail or not coarsen_hms:
            return date_part + tail
        m_ts = re.match(r"^(\d{2})(\d{2})?(\d{2})?(?:\.\d+)?([+-]\d{4}|Z)?$", tail)
        if m_ts:
            hh = m_ts.group(1)
            has_ss = m_ts.group(3) is not None
            tz = m_ts.group(4) or ""
            return f"{date_part}{hh}{'0000' if has_ss else '00'}{tz}"
        return date_part + tail
    return ts_val


def _build_ack(
    msh_fields: list[str],
    ack_code: str = "AA",
    note: str = "OathWard MLLP sanitized",
    *,
    field_sep: str = "|",
    enc_chars: str = "^~\\&",
) -> str:
    now_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H0000")
    sending_app = msh_fields[2] if len(msh_fields) > 2 else "HIS"
    sending_fac = msh_fields[3] if len(msh_fields) > 3 else "HOSP"
    msg_ctrl_id = msh_fields[9] if len(msh_fields) > 9 else "0"
    version = msh_fields[11] if len(msh_fields) > 11 else "2.5.1"
    return (
        f"MSH{field_sep}{enc_chars}{field_sep}OATHWARD{field_sep}SHIELD{field_sep}"
        f"{sending_app}{field_sep}{sending_fac}{field_sep}{now_ts}{field_sep}{field_sep}"
        f"ACK{field_sep}{msg_ctrl_id}{field_sep}P{field_sep}{version}\r"
        f"MSA{field_sep}{ack_code}{field_sep}{msg_ctrl_id}{field_sep}{note}"
    )


def _collect_name_tokens(
    raw_field: str,
    known_names: set[str],
    field_sep: str,
    comp_sep: str,
    rep_sep: str,
    esc_char: str,
    subcomp_sep: str,
) -> None:
    if not raw_field:
        return
    unescaped = _unescape_hl7_text(raw_field, field_sep, comp_sep, rep_sep, esc_char, subcomp_sep)
    split_pat = (
        f"[{re.escape(comp_sep)}{re.escape(rep_sep)}{re.escape(subcomp_sep)},\\s]+"
    )
    for part in re.split(split_pat, unescaped):
        p = part.strip()
        if len(p) >= 2 and p.casefold().rstrip(".") not in _EXCLUDED_NAME_TOKENS:
            known_names.add(p)


def _scrub_known_names_unicode(text: str, known_names: set[str]) -> tuple[str, int]:
    """Unicode-safe name matching across EN / HI (Devanagari) / KN (Kannada) combining marks."""
    if not text or not known_names:
        return text, 0
    hits = 0
    out = text
    for nm in sorted(known_names, key=len, reverse=True):
        if len(nm) < 2:
            continue
        pat = re.compile(r"(?i)(?<![\p{L}\p{M}\p{N}])" + re.escape(nm) + r"(?![\p{L}\p{M}\p{N}])")
        if pat.search(out):
            out = pat.sub("[PERSON]", out)
            hits += 1
    return out, hits


def _scrub_free_text_field(
    raw_val: str,
    psn: str,
    shift_days: int,
    policy: dict[str, Any],
    known_names: set[str],
    delims: tuple[str, str, str, str, str],
    *,
    full_sanitize: bool = True,
) -> tuple[str, int, int]:
    field_sep, comp_sep, rep_sep, esc_char, subcomp_sep = delims
    unescaped = _unescape_hl7_text(raw_val, field_sep, comp_sep, rep_sep, esc_char, subcomp_sep)
    fw = scan_and_neutralize_text(unescaped)
    threats = fw.threats_detected
    scrubbed = 0
    if full_sanitize:
        cleaned, _, idents, gen = sanitize_text_doc(
            fw.sanitized_text, "hl7_obx.txt", psn, lambda _k: shift_days, policy
        )
        scrubbed += idents + gen
    else:
        cleaned, strict_hits = scrub_strict_ids(fw.sanitized_text)
        scrubbed += strict_hits

    cleaned, name_hits = _scrub_known_names_unicode(cleaned, known_names)
    scrubbed += name_hits
    cleaned = _FREE_TEXT_HMS_RE.sub(lambda m: f"{m.group(1)}:00:00", cleaned)
    diri = compute_diri_uniqueness(cleaned)
    scrubbed += diri.abstracted_count
    single_line = diri.sanitized_text.replace("\r", " ").replace("\n", " ")
    escaped = _escape_hl7_text(single_line, field_sep, comp_sep, rep_sep, esc_char, subcomp_sep)
    return escaped, scrubbed, threats


def sanitize_hl7_v2_message(
    hl7_raw: str,
    secret_bytes: bytes | None = None,
    policy: dict[str, Any] | None = None,
    *,
    secret_key: bytes | str | None = None,
) -> dict[str, Any]:
    """Parse and zero-PHI sanitize an HL7 v2.x message (ADT/ORU/ORM/MDM) preserving clinical utility."""
    resolved_secret = _resolve_secret(secret_bytes, secret_key, purpose="hl7-mllp-sanitize")
    keys = derive_keys(resolved_secret)
    eff_policy = dict(policy or {})
    segments = [seg for seg in hl7_raw.replace("\r\n", "\r").replace("\n", "\r").split("\r") if seg.strip()]
    if not segments:
        raise ValueError("Empty HL7 v2 message.")

    delims = _parse_hl7_delimiters(segments)
    field_sep, comp_sep, rep_sep, esc_char, subcomp_sep = delims
    enc_chars = f"{comp_sep}{rep_sep}{esc_char}{subcomp_sep}"

    # Pass 1: locate patient anchor & collect Unicode-safe patient/kin/guarantor/merge names
    anchor = "hl7-anon"
    msh_fields: list[str] = []
    known_names: set[str] = set()
    for seg in segments:
        fields = seg.split(field_sep)
        tag = fields[0].upper()
        if tag == "MSH":
            msh_fields = fields
        elif tag == "PID":
            pid3 = fields[3].split(comp_sep)[0].strip() if len(fields) > 3 and fields[3] else ""
            pid5 = fields[5].strip() if len(fields) > 5 and fields[5] else ""
            if anchor == "hl7-anon" and (pid3 or pid5):
                anchor = f"hl7:{pid3 or pid5}"
            for idx in (5, 6, 9):
                if len(fields) > idx and fields[idx]:
                    _collect_name_tokens(fields[idx], known_names, *delims)
        elif tag == "NK1":
            for idx in (2, 30):
                if len(fields) > idx and fields[idx]:
                    _collect_name_tokens(fields[idx], known_names, *delims)
        elif tag == "GT1":
            for idx in (3, 4):
                if len(fields) > idx and fields[idx]:
                    _collect_name_tokens(fields[idx], known_names, *delims)
        elif tag == "MRG":
            if len(fields) > 7 and fields[7]:
                _collect_name_tokens(fields[7], known_names, *delims)

    psn = issue_psn(
        keys.pseudonym,
        anchor,
        set(),
        prefix=str(eff_policy.get("psn_prefix", "PSN-")),
        n_chars=int(eff_policy.get("psn_chars", 10)),
    )
    shift_days = shift_days_for_key(keys.dateshift, anchor, min_days=30, max_days=365)

    out_segments: list[str] = []
    fields_scrubbed = 0
    dates_shifted = 0
    threats_blocked = 0

    for seg in segments:
        fields = seg.split(field_sep)
        tag = fields[0].upper()

        if tag == "MSH":
            if len(fields) > 6 and fields[6]:
                fields[6] = _shift_hl7_ts(fields[6], shift_days)
                dates_shifted += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "EVN":
            for idx in (2, 6):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "PID":
            for idx in (2, 3, 4, 18):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = psn
                    fields_scrubbed += 1
            if len(fields) > 19 and fields[19]:
                fields[19] = "[AADHAAR]"
                fields_scrubbed += 1
            for idx in (5, 6, 9):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[PERSON]"
                    fields_scrubbed += 1
            if len(fields) > 7 and fields[7]:
                fields[7] = dob_to_year(fields[7][:4]) if len(fields[7]) >= 4 else "[DOB]"
                fields_scrubbed += 1
            if len(fields) > 11 and fields[11]:
                parts = fields[11].split(comp_sep)
                city = parts[2] if len(parts) > 2 else ""
                state = parts[3] if len(parts) > 3 else ""
                fields[11] = (
                    f"{comp_sep}{comp_sep}{city}{comp_sep}{state}{comp_sep}{comp_sep}"
                    if (city or state)
                    else "[ADDRESS]"
                )
                fields_scrubbed += 1
            for idx in (13, 14):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[PHONE]"
                    fields_scrubbed += 1
            if len(fields) > 23 and fields[23]:
                fields[23] = "[BIRTHPLACE]"
                fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "PD1":
            if len(fields) > 3 and fields[3]:
                fields[3] = "[FACILITY_REDACTED]"
                fields_scrubbed += 1
            if len(fields) > 4 and fields[4]:
                cleaned_p, nh = _scrub_known_names_unicode(
                    _unescape_hl7_text(fields[4], *delims), known_names
                )
                fields[4] = _escape_hl7_text(cleaned_p, *delims)
                fields_scrubbed += nh
            for idx in (14, 18):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[REDACTED]"
                    fields_scrubbed += 1
            for idx in (13, 17):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "NK1":
            for idx in (2, 4, 5, 6, 13, 30, 31, 32, 33):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[REDACTED_KIN]"
                    fields_scrubbed += 1
            if len(fields) > 16 and fields[16]:
                fields[16] = dob_to_year(fields[16][:4]) if len(fields[16]) >= 4 else "[DOB]"
                fields_scrubbed += 1
            if len(fields) > 37 and fields[37]:
                fields[37] = "[AADHAAR]"
                fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "PV1":
            for idx in (44, 45):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            for idx in (19, 50):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = f"VIS-{psn}"
                    fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "GT1":
            if len(fields) > 2 and fields[2]:
                fields[2] = f"GUA-{psn}"
                fields_scrubbed += 1
            for idx in (3, 4):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[REDACTED_GUARANTOR]"
                    fields_scrubbed += 1
            if len(fields) > 5 and fields[5]:
                parts = fields[5].split(comp_sep)
                city = parts[2] if len(parts) > 2 else ""
                state = parts[3] if len(parts) > 3 else ""
                fields[5] = (
                    f"{comp_sep}{comp_sep}{city}{comp_sep}{state}{comp_sep}{comp_sep}"
                    if (city or state)
                    else "[ADDRESS]"
                )
                fields_scrubbed += 1
            for idx in (6, 7, 18):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[PHONE]"
                    fields_scrubbed += 1
            if len(fields) > 8 and fields[8]:
                fields[8] = dob_to_year(fields[8][:4]) if len(fields[8]) >= 4 else "[DOB]"
                fields_scrubbed += 1
            if len(fields) > 12 and fields[12]:
                fields[12] = "[AADHAAR]"
                fields_scrubbed += 1
            for idx in (13, 14):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            for idx in (16, 17, 19, 29):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[REDACTED_EMPLOYER]"
                    fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "ORC":
            for idx in (2, 3, 4):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = f"ORD-{psn}"
                    fields_scrubbed += 1
            for idx in (9, 15, 27):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            for idx in (10, 11, 12):
                if len(fields) > idx and fields[idx]:
                    cleaned_p, nh = _scrub_known_names_unicode(
                        _unescape_hl7_text(fields[idx], *delims), known_names
                    )
                    fields[idx] = _escape_hl7_text(cleaned_p, *delims)
                    fields_scrubbed += nh
            for idx in (14, 23):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[PHONE]"
                    fields_scrubbed += 1
            for idx in (22, 24):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[ADDRESS]"
                    fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "OBR":
            for idx in (2, 3):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = f"ORD-{psn}"
                    fields_scrubbed += 1
            for idx in (7, 8, 22):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            if len(fields) > 17 and fields[17]:
                fields[17] = "[PHONE]"
                fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag in ("OBX", "NTE"):
            text_idx = 5 if tag == "OBX" else 3
            if len(fields) > text_idx and fields[text_idx]:
                cleaned, sc_cnt, thr_cnt = _scrub_free_text_field(
                    fields[text_idx], psn, shift_days, eff_policy, known_names, delims, full_sanitize=True
                )
                fields[text_idx] = cleaned
                fields_scrubbed += sc_cnt
                threats_blocked += thr_cnt
            if tag == "OBX":
                for idx in (14, 19):
                    if len(fields) > idx and fields[idx]:
                        fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                        dates_shifted += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "TXA":
            for idx in (4, 6, 7, 8):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            for idx in (12, 13):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = f"DOC-{psn}"
                    fields_scrubbed += 1
            if len(fields) > 14 and fields[14]:
                fields[14] = f"ORD-{psn}"
                fields_scrubbed += 1
            if len(fields) > 16 and fields[16]:
                fields[16] = "[DOCUMENT_FILE]"
                fields_scrubbed += 1
            for idx in (5, 9, 10, 11, 22, 23):
                if len(fields) > idx and fields[idx]:
                    cleaned_p, nh = _scrub_known_names_unicode(
                        _unescape_hl7_text(fields[idx], *delims), known_names
                    )
                    fields[idx] = _escape_hl7_text(cleaned_p, *delims)
                    fields_scrubbed += nh
            out_segments.append(field_sep.join(fields))
        elif tag == "AL1":
            # Preserve clinical allergen (AL1-3) & severity (AL1-4) while scrubbing embedded PHI/names
            for idx in (3, 5):
                if len(fields) > idx and fields[idx]:
                    cleaned, sc_cnt, thr_cnt = _scrub_free_text_field(
                        fields[idx], psn, shift_days, eff_policy, known_names, delims, full_sanitize=False
                    )
                    fields[idx] = cleaned
                    fields_scrubbed += sc_cnt
                    threats_blocked += thr_cnt
            if len(fields) > 6 and fields[6]:
                fields[6] = _shift_hl7_ts(fields[6], shift_days)
                dates_shifted += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "DG1":
            # Preserve ICD-10 diagnosis code (DG1-3) while scrubbing free-text description (DG1-4)
            if len(fields) > 4 and fields[4]:
                cleaned, sc_cnt, thr_cnt = _scrub_free_text_field(
                    fields[4], psn, shift_days, eff_policy, known_names, delims, full_sanitize=True
                )
                fields[4] = cleaned
                fields_scrubbed += sc_cnt
                threats_blocked += thr_cnt
            for idx in (5, 19):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            if len(fields) > 16 and fields[16]:
                cleaned_p, nh = _scrub_known_names_unicode(
                    _unescape_hl7_text(fields[16], *delims), known_names
                )
                fields[16] = _escape_hl7_text(cleaned_p, *delims)
                fields_scrubbed += nh
            out_segments.append(field_sep.join(fields))
        elif tag == "MRG":
            for idx in (1, 2, 4):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = psn
                    fields_scrubbed += 1
            if len(fields) > 3 and fields[3]:
                fields[3] = f"ACCT-{psn}"
                fields_scrubbed += 1
            for idx in (5, 6):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = f"VIS-{psn}"
                    fields_scrubbed += 1
            if len(fields) > 7 and fields[7]:
                fields[7] = "[PERSON]"
                fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        elif tag == "IN1":
            for idx in (12, 13):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = _shift_hl7_ts(fields[idx], shift_days)
                    dates_shifted += 1
            if len(fields) > 18 and fields[18]:
                fields[18] = dob_to_year(fields[18][:4]) if len(fields[18]) >= 4 else "[DOB]"
                fields_scrubbed += 1
            for idx in (16, 17, 19, 36, 49):
                if len(fields) > idx and fields[idx]:
                    fields[idx] = "[INSURANCE_REDACTED]"
                    fields_scrubbed += 1
            out_segments.append(field_sep.join(fields))
        else:
            out_segments.append(field_sep.join(fields))

    sanitized_hl7 = "\r".join(out_segments)
    ack_hl7 = _build_ack(
        msh_fields,
        "AA",
        f"OathWard sanitized PSN={psn}",
        field_sep=field_sep,
        enc_chars=enc_chars,
    )
    return {
        "psn_assigned": psn,
        "sanitized_hl7": sanitized_hl7,
        "ack_hl7": ack_hl7,
        "segments_processed": len(out_segments),
        "fields_scrubbed": fields_scrubbed,
        "dates_shifted": dates_shifted,
        "prompt_threats_blocked": threats_blocked,
    }


def _has_valid_msh_header(raw_msg: str) -> bool:
    s = raw_msg.lstrip()
    return len(s) >= 4 and s[:3] == "MSH" and not s[3].isalnum() and not s[3].isspace()


class HL7MLLPServer:
    """Live TCP socket HL7 v2 MLLP listener sanitizing incoming hospital feeds in real time."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        secret_bytes: bytes | None = None,
        policy: dict[str, Any] | None = None,
        intrusion_guard: IoMTIntrusionGuard | None = None,
        *,
        secret_key: bytes | str | None = None,
        max_frame_bytes: int = 4 * 1024 * 1024,
        idle_timeout_s: float = 3.0,
    ) -> None:
        self.secret_bytes = _resolve_secret(secret_bytes, secret_key, purpose="hl7-mllp-server")
        self.policy = policy or {}
        self._owns_guard = intrusion_guard is None
        self.intrusion_guard = intrusion_guard if intrusion_guard is not None else IoMTIntrusionGuard()
        self.max_frame_bytes = max(1024, int(max_frame_bytes))
        self.idle_timeout_s = max(0.1, float(idle_timeout_s))
        self.intercepted: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                buf = bytearray()
                self.request.settimeout(parent.idle_timeout_s)
                client_ip = str(self.client_address[0]) if self.client_address else "unknown"
                try:
                    while True:
                        chunk = self.request.recv(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        if len(buf) > parent.max_frame_bytes:
                            parent.intrusion_guard.inspect_event(
                                client_id=client_ip,
                                protocol="hl7_mllp",
                                payload_text="\x00oversized",
                            )
                            rej_ack = _build_ack(["MSH"], "AR", "OathWard MLLP frame exceeds max_frame_bytes")
                            self.request.sendall(frame_mllp(rej_ack))
                            return
                        if MLLP_END in buf:
                            break
                except (socket.timeout, TimeoutError):
                    if not buf:
                        return
                    if MLLP_END not in buf:
                        rej_ack = _build_ack(["MSH"], "AR", "OathWard MLLP idle_timeout_s exceeded")
                        try:
                            self.request.sendall(frame_mllp(rej_ack))
                        except OSError:
                            pass
                        return
                except OSError:
                    return

                if not buf:
                    return
                raw_msg = unframe_mllp(bytes(buf))
                if not _has_valid_msh_header(raw_msg):
                    fuzz_res = parent.intrusion_guard.inspect_event(
                        client_id=client_ip,
                        protocol="hl7_mllp",
                        payload_text="\x00malformed_non_hl7",
                    )
                    rej_ack = _build_ack(
                        ["MSH"],
                        "AR",
                        f"OathWard AIIMS-Defense blocked: {fuzz_res.get('threat_type', 'MALFORMED_FUZZ_PDU')}",
                    )
                    self.request.sendall(frame_mllp(rej_ack))
                    return

                delims = _parse_hl7_delimiters(
                    [seg for seg in raw_msg.replace("\r\n", "\r").replace("\n", "\r").split("\r") if seg.strip()]
                )
                fsep = delims[0]
                echars = f"{delims[1]}{delims[2]}{delims[3]}{delims[4]}"
                guard_res = parent.intrusion_guard.inspect_event(
                    client_id=client_ip,
                    protocol="hl7_mllp",
                    payload_text=raw_msg,
                )
                if not guard_res["allowed"]:
                    msh_fields = raw_msg.split("\r", 1)[0].split(fsep) if raw_msg else ["MSH"]
                    rej_ack = _build_ack(
                        msh_fields,
                        "AR",
                        f"OathWard AIIMS-Defense blocked: {guard_res['threat_type']}",
                        field_sep=fsep,
                        enc_chars=echars,
                    )
                    self.request.sendall(frame_mllp(rej_ack))
                    return
                res = sanitize_hl7_v2_message(raw_msg, parent.secret_bytes, parent.policy)
                with parent._lock:
                    parent.intercepted.append(res)
                self.request.sendall(frame_mllp(res["ack_hl7"]))

        class _TCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        try:
            self._server = _TCPServer((host, port), _Handler)
        except Exception:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()
            raise
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        try:
            with self._lock:
                srv = self._server
                self._server = None
                th = self._thread
                self._thread = None
            if srv is not None:
                if th is not None:
                    srv.shutdown()
                    th.join(timeout=1.0)
                srv.server_close()
        finally:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> HL7MLLPServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def send_mllp_message(host: str, port: int, hl7_message: str, timeout: float = 5.0) -> str:
    """Client helper to transmit an MLLP-framed HL7 v2 message over TCP and receive the ACK."""
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(frame_mllp(hl7_message))
        buf = bytearray()
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
            if MLLP_END in buf:
                break
        return unframe_mllp(bytes(buf))
