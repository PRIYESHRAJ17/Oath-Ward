"""Format-preserving CSV/TSV sanitizer using stdlib csv + value-profile column typing (Agents A, B, C)."""
from __future__ import annotations

import csv
import io
from typing import Callable

import regex as re

from src.detect.arbitrate import clean_text_with_arbitration
from src.detect.registry import DatasetRegistry
from src.detect.rules import scrub_strict_ids
from src.privacy import (
    band_age,
    band_ages_in_text,
    dob_to_year,
    generalize_address_line,
    generalize_pin,
    shift_date_token,
    shift_dates_in_text,
)
from src.schema_infer import classify_columns, detect_date_order_with_confidence
from src.surfaces import sanitize_header
from src.textnorm import fold_digits


def sanitize_csv_tsv(
    rows: list[list[str]],
    delimiter: str,
    rel_out: str,
    row_psns: dict[int, str | None],
    shift_fn: Callable[[str], int],
    policy: dict,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    suppress_dob_rows: set[int] | None = None,
    row_age_specs: dict[int, tuple[int, int]] | None = None,
) -> tuple[str, list[dict], int, int]:
    """Sanitize CSV/TSV preserving header, delimiter, column count, row count, and loc row:N."""
    if not rows:
        return "", [], 0, 0
    raw_header, body = rows[0], rows[1:]
    col_types = classify_columns(raw_header, body)
    col_order_info = [
        detect_date_order_with_confidence([r[ci] for r in body if ci < len(r)], raw_header[ci])
        for ci in range(len(raw_header))
    ]
    file_date_order = "mdy" if any(ord_ == "mdy" and conf for ord_, conf in col_order_info) else "dmy"
    col_date_orders = [ord_ if conf else file_date_order for ord_, conf in col_order_info]

    surf_tokens = (extra_tokens or set()) | (registry.surface_tokens if registry else set())
    reg_mrns = registry.mrns if registry else None
    known_d = registry.safe_districts if registry else None
    known_d_deva = registry.safe_districts_deva if registry else None

    cleaned_header, hdr_hits = sanitize_header(
        raw_header,
        lambda s: clean_text_with_arbitration(s, registry=registry),
        extra_tokens=surf_tokens,
        mrns=reg_mrns,
    )
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    writer.writerow(cleaned_header)

    records_out: list[dict] = []
    ident_count = hdr_hits
    gen_count = 0
    width = int(policy.get("age_band_years", 5))
    elderly = int(policy.get("elderly_open_band", 85))
    pin_pfx = int(policy.get("pin_prefix_digits", 3))

    for ri, row in enumerate(body):
        psn = row_psns.get(ri)
        sdays = shift_fn(psn if psn else f"csv|{rel_out}|row:{ri}")
        row_width, row_elderly = row_age_specs[ri] if (row_age_specs and ri in row_age_specs) else (width, elderly)
        out_row: list[str] = []
        psn_placed = False
        for ci, cell in enumerate(row):
            ctype = col_types[ci] if ci < len(col_types) else "free_text"
            val = cell.strip()
            if not val:
                out_row.append(cell)
                continue

            # Preserve safe clinical, doctor, district, sex, relation columns verbatim (zero clinical loss!)
            if ctype in ("doctor", "district", "sex", "relation"):
                out_row.append(cell)
            elif ctype == "clinical":
                sc_cell, sc_hits = scrub_strict_ids(cell, registry=registry)
                out_row.append(sc_cell)
                ident_count += sc_hits
            elif ctype in ("name", "first_name", "last_name", "mrn"):
                if psn and not psn_placed:
                    out_row.append(psn)
                    psn_placed = True
                elif psn and ctype == "mrn":
                    out_row.append(psn)
                else:
                    out_row.append("[ID]" if ctype == "mrn" else "[PERSON]")
                ident_count += 1
            elif ctype == "relative":
                out_row.append("[RELATIVE]")
                ident_count += 1
            elif ctype == "phone":
                out_row.append("[PHONE]")
                ident_count += 1
            elif ctype in ("aadhaar", "aadhaar_masked"):
                out_row.append("[AADHAAR]")
                ident_count += 1
            elif ctype == "abha":
                out_row.append("[ABHA]")
                ident_count += 1
            elif ctype == "abha_addr":
                out_row.append("[ABHA_ADDR]")
                ident_count += 1
            elif ctype == "pan":
                out_row.append("[PAN]")
                ident_count += 1
            elif ctype == "insurance":
                out_row.append("[INSURANCE_ID]")
                ident_count += 1
            elif ctype == "email":
                out_row.append("[EMAIL]")
                ident_count += 1
            elif ctype == "dob":
                out_row.append("[DOB]" if (suppress_dob_rows and ri in suppress_dob_rows) else dob_to_year(val))
                ident_count += 1
                gen_count += 1
            elif ctype == "age":
                fval = fold_digits(val)
                m_as = re.match(r"^(\d{1,3})\s*(?:yrs?|years?|y|वर्ष)?\s*(?:/\s*([MF]|Male|Female))?$", fval, re.I)
                if m_as:
                    b = band_age(int(m_as.group(1)), width=row_width, elderly_open=row_elderly)
                    sex_s = m_as.group(2)
                    out_row.append(f"{b}/{sex_s[0].upper()}" if sex_s else b)
                    gen_count += 1
                else:
                    banded, na = band_ages_in_text(cell, width=row_width, elderly_open=row_elderly)
                    out_row.append(banded)
                    gen_count += na
            elif ctype == "pin":
                out_row.append(generalize_pin(val, prefix_digits=pin_pfx))
                gen_count += 1
            elif ctype == "tehsil":
                out_row.append("[TEHSIL]")
                ident_count += 1
                gen_count += 1
            elif ctype == "village":
                out_row.append("[VILLAGE]")
                ident_count += 1
                gen_count += 1
            elif ctype == "address":
                out_row.append(generalize_address_line(val, known_districts=known_d, known_districts_deva=known_d_deva))
                ident_count += 1
                gen_count += 1
            elif ctype == "date":
                hint = col_date_orders[ci] if ci < len(col_date_orders) else "dmy"
                out_row.append(shift_date_token(val, sdays, order_hint=hint))
                gen_count += 1
            else:
                cleaned, h = clean_text_with_arbitration(cell, registry=registry)
                cleaned, na = band_ages_in_text(cleaned, width=row_width, elderly_open=row_elderly)
                cleaned, nd = shift_dates_in_text(cleaned, sdays, order_hint=file_date_order)
                out_row.append(cleaned)
                ident_count += h
                gen_count += na + nd
        writer.writerow(out_row)
        records_out.append({"file": f"sanitized/{rel_out}", "loc": f"row:{ri}", "patient": psn})

    return buf.getvalue(), records_out, ident_count, gen_count
