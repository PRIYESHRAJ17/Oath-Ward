"""Format-preserving plain-text note sanitizer (R-67, R-89, R-114, Agents A & C)."""
from __future__ import annotations

from typing import Callable

import regex as re

from src.detect.arbitrate import clean_text_with_arbitration
from src.detect.registry import DatasetRegistry, extract_doc_local_names
from src.privacy import (
    band_ages_in_text,
    detect_text_date_order,
    dob_to_year,
    generalize_address_line,
    shift_dates_in_text,
)

_DOB_LINE_RE = re.compile(
    r"(?i)(?<=(?:dob|janm\s*tithi|janm\s*dinank|birth\s*date|date\s*of\s*birth|जन्म\s*तिथि|"
    r"ಜನ್ಮ\s*ದಿನಾಂಕ|ಜನ್ಮ\s*ತಿಥಿ|ಹುಟ್ಟಿದ\s*ದಿನಾಂಕ)\s*[:=]\s*)"
    r"([0-9\u0966-\u096f\u0ce6-\u0cef]{1,2}[/.-][0-9\u0966-\u096f\u0ce6-\u0cef]{1,2}[/.-][0-9\u0966-\u096f\u0ce6-\u0cef]{2,4}|"
    r"[0-9\u0966-\u096f\u0ce6-\u0cef]{4}[/-][0-9\u0966-\u096f\u0ce6-\u0cef]{1,2}[/-][0-9\u0966-\u096f\u0ce6-\u0cef]{1,2}|"
    r"[0-9\u0966-\u096f\u0ce6-\u0cef]{1,2}\s+(?:[A-Za-z]{3,9}|[\u0900-\u097f]{2,12}|[\u0c80-\u0cff]{2,14})\s+[0-9\u0966-\u096f\u0ce6-\u0cef]{4}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
)
_ADDRESS_LINE_RE = re.compile(
    r"^(\s*(?:Address|Addr|Residence|Res\.?\s*of|पता|ವಿಳಾಸ|ಮನೆ\s*ವಿಳಾಸ)(?:\s*\([^)]{1,30}\))?\s*[:=]\s*|"
    r"^\s*(?:R/o|Res\.?\s*of)\s+(?=(?:H\.?\s*No\.?|House|Makan|Vill(?:age)?|Mohalla|Ward|Tehsil|Dist(?:rict)?|ग्राम|मकान|ಮನೆ\s*ನಂ)\b))(.+)$",
    re.I,
)
_VILLAGE_LINE_RE = re.compile(r"^(\s*(?:ग्राम|गाँव|गांव|ಗ್ರಾಮ|ಹಳ್ಳಿ|Village|Vill\.?)\s*[:=]\s*)(.+)$", re.I)

_TBL_EXPLICIT_NAME_HDR_RE = re.compile(
    r"(?i)^(?:patient\s*name|pt\.?\s*name|patient|full\s*name|rogi(?:\s*naam)?|"
    r"मरीज़\s*का\s*नाम|मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|"
    r"ರೋಗಿ(?:ಯ)?\s*ಹೆಸರು|ಪೂರ್ಣ\s*ಹೆಸರು)$"
)
_TBL_BARE_NAME_HDR_RE = re.compile(r"(?i)^(?:name|naam|नाम|ಹೆಸರು)$")
_TBL_REL_HDR_RE = re.compile(
    r"(?i)^(?:relative|guardian|father|husband|f/h|attendant|parent|पिता|पति|अभिभावक|"
    r"ಪೋಷಕ(?:ರು)?|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಸಂಬಂಧಿಕ(?:ರು)?)(?:\s*(?:name|ಹೆಸರು))?$"
)
_TBL_ADDR_HDR_RE = re.compile(r"(?i)^(?:address|addr|pata|पता|ವಿಳಾಸ)$")
_TBL_VIL_HDR_RE = re.compile(r"(?i)^(?:village|vill\.?|gaon|gram|ग्राम|गाँव|गांव|ಗ್ರಾಮ|ಹಳ್ಳಿ)$")
_TBL_DOB_HDR_RE = re.compile(r"(?i)^(?:dob|birth\s*date|date\s*of\s*birth|जन्म\s*तिथि|ಜನ್ಮ\s*(?:ದಿನಾಂಕ|ತಿಥಿ)|ಹುಟ್ಟಿದ\s*ದಿನಾಂಕ)$")
_TBL_CLINICAL_ITEM_HDR_RE = re.compile(
    r"(?i)^(?:dose|dosage|freq|frequency|route|drug|medicine|medication|test|test\s*name|"
    r"result|value|unit|units|range|ref\.?\s*range|reference|normal(?:\s*range)?|"
    r"parameter|analyte|specimen|vital|vitals|qty|quantity|amount|rate|charge|cost|price|item|service|description|"
    r"ಔಷಧ|ಮಾತ್ರೆ|ಪ್ರಮಾಣ|ಪರೀಕ್ಷೆ|ಫಲಿತಾಂಶ|ಘಟಕ|ವಿವರ)$"
)
_TBL_PATIENT_CTX_HDR_RE = re.compile(
    r"(?i)^(?:uhid|mrn|ipd|opd|reg(?:\.?\s*no\.?)?|pat(?:ient)?\s*id|id|s\.?\s*no\.?|sr\.?\s*no\.?|"
    r"age(?:\s*/\s*sex)?|sex|gender|dob|birth\s*date|phone|mobile|mob(?:\.?\s*no\.?)?|contact|"
    r"address|addr|village|district|guardian|father|husband|f/h|relative|diagnosis|dx|ward|bed|doctor|complaint|"
    r"ವಯಸ್ಸು(?:\s*/\s*ಲಿಂಗ)?|ಲಿಂಗ|ಮೊಬೈಲ್|ಫೋನ್|ಸಂಪರ್ಕ|ವಿಳಾಸ|ಗ್ರಾಮ|ಜಿಲ್ಲೆ|ತಂದೆ|ಪತಿ|ಪೋಷಕ(?:ರು)?|ರೋಗನಿರ್ಣಯ|ವಾರ್ಡ್|ವೈದ್ಯ(?:ರು)?)$"
)


def _classify_table_header_cells(cells: list[str]) -> dict[int, str] | None:
    """Map PII column indices to roles; never misclassify medication/lab tables with a bare 'Name' column."""
    non_empty = [c for c in cells if c]
    if len(non_empty) < 3:
        return None
    if any(":" in c or "=" in c for c in non_empty):
        return None
    has_clin_item_hdr = any(_TBL_CLINICAL_ITEM_HDR_RE.match(c) for c in non_empty)
    has_pt_ctx_hdr = any(_TBL_PATIENT_CTX_HDR_RE.match(c) for c in non_empty)

    col_roles: dict[int, str] = {}
    for idx, hdr in enumerate(cells):
        if not hdr:
            continue
        if _TBL_EXPLICIT_NAME_HDR_RE.match(hdr):
            col_roles[idx] = "name"
        elif _TBL_BARE_NAME_HDR_RE.match(hdr):
            if not has_clin_item_hdr and has_pt_ctx_hdr:
                col_roles[idx] = "name"
        elif _TBL_REL_HDR_RE.match(hdr):
            col_roles[idx] = "relative"
        elif _TBL_ADDR_HDR_RE.match(hdr):
            col_roles[idx] = "address"
        elif _TBL_VIL_HDR_RE.match(hdr):
            col_roles[idx] = "village"
        elif _TBL_DOB_HDR_RE.match(hdr):
            col_roles[idx] = "dob"
    return col_roles if col_roles else None


def _detect_table_header(line: str) -> tuple[str, int, dict[int, str]] | None:
    """Detect pipe-delimited or multi-space/tab-aligned OPD table header lines."""
    if line.count("|") >= 2:
        cells = [c.strip() for c in line.split("|")]
        roles = _classify_table_header_cells(cells)
        if roles:
            return ("pipe", len(cells), roles)
    stripped = line.strip()
    if "\t" in stripped or "  " in stripped:
        cells = [c.strip() for c in re.split(r"\t|\s{2,}", stripped) if c.strip()]
        roles = _classify_table_header_cells(cells)
        if roles:
            return ("ws", len(cells), roles)
    return None


def sanitize_embedded_text(
    text: str,
    psn: str | None,
    sdays: int,
    policy: dict,
    registry: DatasetRegistry | None = None,
    insert_psn_header: bool = False,
    suppress_dob: bool = False,
    age_spec: tuple[int, int] | None = None,
) -> tuple[str, int, int]:
    """Sanitize plain text (or embedded base64/XHTML text) with full registry, intra-doc propagation,
    address generalization, age banding, and per-patient date shifting.
    """
    nl = "\r\n" if "\r\n" in text else "\n"
    width = age_spec[0] if age_spec else int(policy.get("age_band_years", 5))
    elderly = age_spec[1] if age_spec else int(policy.get("elderly_open_band", 85))
    order_hint = detect_text_date_order(text)
    local_deva, local_latin = extract_doc_local_names(text)
    known_d = registry.safe_districts if registry else None
    known_d_deva = registry.safe_districts_deva if registry else None

    ident_count = 0
    gen_count = 0
    out_lines: list[str] = []
    psn_inserted = False
    active_tbl_cols: tuple[str, int, dict[int, str]] | None = None

    for line in text.splitlines():
        # 0. Pipe-delimited or space/tab-aligned tabular OPD layout inside plain text
        if not line.strip():
            active_tbl_cols = None
            out_lines.append(line)
            continue
        hdr_info = _detect_table_header(line)
        if hdr_info is not None:
            active_tbl_cols = hdr_info
            out_lines.append(line)
            continue
        if active_tbl_cols is not None:
            tbl_mode, exp_ncols, col_roles = active_tbl_cols
            if tbl_mode == "pipe":
                raw_cells = line.split("|")
                ws_seps: list[str] = []
                lead_ws = ""
                trail_ws = ""
            else:
                if set(line.strip()) <= set("-=_ \t"):
                    out_lines.append(line)
                    continue
                m_lead = re.match(r"^(\s*)(.*?)(\s*)$", line)
                lead_ws = m_lead.group(1) if m_lead else ""
                core = m_lead.group(2) if m_lead else line.strip()
                trail_ws = m_lead.group(3) if m_lead else ""
                parts = re.split(r"(\t|\s{2,})", core)
                raw_cells = parts[0::2]
                ws_seps = parts[1::2]

            if len(raw_cells) == exp_ncols and not all(set(c.strip()) <= set("-=_ ") for c in raw_cells):
                out_cells: list[str] = []
                for ci, raw_c in enumerate(raw_cells):
                    role = col_roles.get(ci)
                    stripped = raw_c.strip()
                    if role and stripped and not re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?|ಡಾ\.?)\b", stripped, re.I):
                        pad = " " if tbl_mode == "pipe" else ""
                        if role == "name":
                            rep_tok = psn if (psn and not psn_inserted) else "[PERSON]"
                            if rep_tok == psn:
                                psn_inserted = True
                            out_cells.append(f"{pad}{rep_tok}{pad}")
                            ident_count += 1
                        elif role == "relative":
                            out_cells.append(f"{pad}[RELATIVE]{pad}")
                            ident_count += 1
                        elif role == "village":
                            out_cells.append(f"{pad}[VILLAGE]{pad}")
                            ident_count += 1
                        elif role == "address":
                            g_addr = generalize_address_line(stripped, known_districts=known_d, known_districts_deva=known_d_deva)
                            out_cells.append(f"{pad}{g_addr}{pad}")
                            ident_count += 1
                            gen_count += 1
                        elif role == "dob":
                            dob_tok = "[DOB]" if suppress_dob else dob_to_year(stripped)
                            out_cells.append(f"{pad}{dob_tok}{pad}")
                            ident_count += 1
                            gen_count += 1
                    else:
                        cc, ch = clean_text_with_arbitration(
                            raw_c, registry=registry, doc_local_deva=local_deva, doc_local_latin=local_latin
                        )
                        if psn and not psn_inserted and ("[PERSON]" in cc or "[ID]" in cc):
                            cc = cc.replace("[PERSON]", psn, 1) if "[PERSON]" in cc else cc.replace("[ID]", psn, 1)
                            psn_inserted = True
                        cc, na = band_ages_in_text(cc, width=width, elderly_open=elderly)
                        cc, nd = shift_dates_in_text(cc, sdays, order_hint=order_hint)
                        ident_count += ch
                        gen_count += na + nd
                        out_cells.append(cc)
                if tbl_mode == "pipe":
                    out_lines.append("|".join(out_cells))
                else:
                    rebuilt = [lead_ws]
                    for ci, cell_s in enumerate(out_cells):
                        rebuilt.append(cell_s)
                        if ci < len(ws_seps):
                            rebuilt.append(ws_seps[ci])
                    rebuilt.append(trail_ws)
                    out_lines.append("".join(rebuilt))
                continue
            elif len(raw_cells) != exp_ncols:
                active_tbl_cols = None

        # 1. Explicit unstructured Address: / पता: line -> remove house, ward, mohalla, village, PIN; keep district
        m_addr = _ADDRESS_LINE_RE.match(line)
        if m_addr:
            prefix, val = m_addr.group(1), m_addr.group(2)
            gen_addr = generalize_address_line(val, known_districts=known_d, known_districts_deva=known_d_deva)
            out_lines.append(prefix + gen_addr)
            ident_count += 1
            gen_count += 1
            continue

        # 2. Explicit Village / ग्राम: line -> [VILLAGE]
        m_vil = _VILLAGE_LINE_RE.match(line)
        if m_vil:
            prefix, val = m_vil.group(1), m_vil.group(2)
            # Preserve any trailing label on same line separated by 2+ spaces (e.g., "ग्राम: X   तारीख: ...")
            parts = re.split(r"(\s{2,}|\t)", val, maxsplit=1)
            if len(parts) == 3:
                rest, rh = clean_text_with_arbitration(parts[2], registry=registry, doc_local_deva=local_deva, doc_local_latin=local_latin)
                rest, n_age = band_ages_in_text(rest, width=width, elderly_open=elderly)
                rest, n_dt = shift_dates_in_text(rest, sdays, order_hint=order_hint)
                out_lines.append(prefix + "[VILLAGE]" + parts[1] + rest)
                ident_count += 1 + rh
                gen_count += n_age + n_dt
            else:
                out_lines.append(prefix + "[VILLAGE]")
                ident_count += 1
            continue

        # 3. Structural + Devanagari + DatasetRegistry + intra-doc propagation PII cleaning
        cleaned, hits = clean_text_with_arbitration(
            line,
            registry=registry,
            doc_local_deva=local_deva,
            doc_local_latin=local_latin,
        )
        ident_count += hits

        if psn and not psn_inserted and ("[PERSON]" in cleaned or "[ID]" in cleaned):
            cleaned = cleaned.replace("[PERSON]", psn, 1) if "[PERSON]" in cleaned else cleaned.replace("[ID]", psn, 1)
            psn_inserted = True

        # 4. Labeled DOB -> year-only YYYY (or [DOB] when cohort k-anonymity suppresses exact year)
        cleaned, n_dob = _DOB_LINE_RE.subn(
            lambda m: "[DOB]" if suppress_dob else dob_to_year(m.group(1)),
            cleaned,
        )
        gen_count += n_dob

        # 5. Band exact ages (English, Hinglish, Devanagari; skips illness durations)
        cleaned, n_age = band_ages_in_text(cleaned, width=width, elderly_open=elderly)
        gen_count += n_age

        # 6. Shift all visit/clinical dates preserving intervals & stay lengths exactly
        cleaned, n_dt = shift_dates_in_text(cleaned, sdays, order_hint=order_hint)
        gen_count += n_dt

        out_lines.append(cleaned)

    result = nl.join(out_lines) + (nl if text.endswith(("\n", "\r\n")) else "")
    if insert_psn_header and psn and not psn_inserted and psn not in result:
        result = f"Patient: {psn}{nl}{result}"
    return result, ident_count, gen_count


def sanitize_text_doc(
    text: str,
    rel_out: str,
    psn: str | None,
    shift_fn: Callable[[str], int],
    policy: dict,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    suppress_dob: bool = False,
    age_spec: tuple[int, int] | None = None,
) -> tuple[str, list[dict], int, int]:
    """Sanitize plain text preserving newline style and placing PSN inside record."""
    sdays = shift_fn(psn if psn else f"text|{rel_out}")
    result, ident_count, gen_count = sanitize_embedded_text(
        text, psn, sdays, policy, registry=registry, insert_psn_header=True,
        suppress_dob=suppress_dob, age_spec=age_spec,
    )
    records_out = [{"file": f"sanitized/{rel_out}", "loc": "doc", "patient": psn}]
    return result, records_out, ident_count, gen_count
