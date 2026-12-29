#!/usr/bin/env python3
"""Secret Wards CLI entrypoint (Knight Rebels — two-pass multilingual privacy firewall)."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

import regex as re
import yaml

from src.detect.registry import (
    _NON_MRN_PFX,
    _TXT_DIST_LBL_RE,
    _TXT_MRN_RE,
    _TXT_NAME_LBL_RE,
    _TXT_REL_LBL_RE,
    _TXT_VILLAGE_LBL_RE,
    build_dataset_registry,
)
from src.export import write_outputs
from src.ingest import IngestedFile, QuarantinedFile, discover_files, ingest_file
from src.kanon import compute_kanon_plan
from src.linkage import RecordProfile, build_strong_clusters
from src.privacy import shift_days_for_key
from src.pseudonym import issue_psn
from src.sanitize.csv_tsv import sanitize_csv_tsv
from src.sanitize.fhir import sanitize_fhir_bundle
from src.sanitize.json_tree import find_json_record_arrays, sanitize_json_doc
from src.sanitize.text import sanitize_text_doc
from src.schema_infer import classify_columns, detect_date_order
from src.secure import CounterLogger, MissingSecretError, derive_keys, install_safe_error_handlers, peak_rss_mb
from src.surfaces import sanitize_rel_path
from src.textnorm import fold_digits
from src.verify import verify_sanitized_file


class _InputValidationError(OSError):
    """Base marker for invalid --input errors (exit code 4)."""


class InputNotFoundError(_InputValidationError, FileNotFoundError):
    """Input directory does not exist."""


class InputNotDirectoryError(_InputValidationError, NotADirectoryError):
    """Input path exists but is not a directory."""


_REF_YEAR_DEFAULT = 2026
_EN_MON_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    # Devanagari months
    "जनवरी": 1, "फ़रवरी": 2, "फरवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6,
    "जुलाई": 7, "अगस्त": 8, "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "नवंबर": 11, "नवम्बर": 11, "दिसंबर": 12, "दिसम्बर": 12,
    # Kannada months
    "ಜನವರಿ": 1, "ಫೆಬ್ರವರಿ": 2, "ಮಾರ್ಚ್": 3, "ಏಪ್ರಿಲ್": 4, "ಮೇ": 5, "ಜೂನ್": 6,
    "ಜುಲೈ": 7, "ಆಗಸ್ಟ್": 8, "ಸೆಪ್ಟೆಂಬರ್": 9, "ಅಕ್ಟೋಬರ್": 10, "ನವೆಂಬರ್": 11, "ಡಿಸೆಂಬರ್": 12,
}
_TXT_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s.-]?|0091[\s.-]?|\(0\)[\s.-]?)?([6-9]\d{4}[\s.-]?\d{5})(?!\d)")
_TXT_AADHAAR_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_TXT_AADHAAR_MASKED_RE = re.compile(r"(?<![A-Za-z0-9])[xX*]{4}[\s-]?[xX*]{4}[\s-]?(\d{4})(?!\d)")
_TXT_ABHA_RE = re.compile(r"(?<!\d)(91-\d{4}-\d{4}-\d{4})(?!\d)")
_TXT_ABHA_ADDR_RE = re.compile(r"(?<![A-Za-z0-9._-])([A-Za-z0-9._-]{3,}@(?:abdm|sbx|ndhm))(?![A-Za-z0-9])", re.I)
_TXT_PAN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{5}\d{4}[A-Z])(?![A-Za-z0-9])")
_TXT_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])([\w.+-]+@[\w-]+\.[\w.]+)(?![A-Za-z0-9])")
_TXT_INS_RE = re.compile(r"(?<![A-Za-z0-9])(PMJAY-[A-Z]{2}-\d{6,12}|POL/\d{2}/\d{6,10})(?![A-Za-z0-9])", re.I)
_TXT_AGE_SEX_RE = re.compile(
    r"(?i)(?:age\s*/\s*sex|age\s*/\s*gender|age|umar|आयु|उम्र|ವಯಸ್ಸು)\s*[:=]\s*(\d{1,3})\s*(?:yrs?|years?|y|वर्ष|साल|ವರ್ಷ)?(?:\s*/\s*(M|F|Male|Female|पुरुष|महिला|ಪುರುಷ|ಮಹಿಳೆ))?|"
    r"(?<![A-Za-z0-9/.-])(\d{1,3})(?:\s*(?:yrs?|years?|y)?\s*/\s*(M|F)\b|([MF])(?=\s*(?:[,;)]|\s+(?:W/o|S/o|D/o|F/H|C/O)\b|$)))"
)
_TXT_DOB_RE = re.compile(
    r"(?i)(?:dob|janm\s*tithi|janm\s*dinank|birth\s*date|date\s*of\s*birth|जन्म\s*तिथि|ಹುಟ್ಟಿದ\s*ದಿನಾಂಕ)\s*[:=]\s*"
    r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}\s+[A-Za-z\u0900-\u097f\u0c80-\u0cff]{2,15}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
)
_TXT_SEX_ONLY_RE = re.compile(r"(?i)\b(?:sex|gender|लिंग|ಲಿಂಗ)\s*[:=]\s*(M|F|Male|Female|पुरुष|महिला|ಪುರುಷ|ಮಹಿಳೆ|purusha|mahile)\b|/\s*(पुरुष|महिला|ಪುರುಷ|ಮಹಿಳೆ)")


def _load_policy(path: Path) -> dict:
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _norm_sex(raw: str) -> str:
    s = raw.strip().casefold()
    if s in ("m", "male", "पुरुष", "ಪುರುಷ", "purusha"):
        return "M"
    if s in ("f", "female", "महिला", "ಮಹಿಳೆ", "mahile"):
        return "F"
    if s.startswith("m"):
        return "M"
    if s.startswith("f"):
        return "F"
    return ""


def _parse_dob(raw: str, order_hint: str = "dmy") -> tuple[str, int | None]:
    """Parse DOB into (YYYY-MM-DD or '', birth_year or None)."""
    s = fold_digits(raw.strip())
    if not s:
        return "", None
    m_iso = re.match(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})", s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return dt.date(y, mo, d).isoformat(), y
        except ValueError:
            return "", y
    m_sl = re.match(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", s)
    if m_sl:
        p1, p2, y = int(m_sl.group(1)), int(m_sl.group(2)), int(m_sl.group(3))
        if order_hint == "mdy" and p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        elif p2 <= 12 and p1 <= 31:
            d, mo = p1, p2
        elif p1 <= 12 and p2 <= 31:
            mo, d = p1, p2
        else:
            return "", y
        try:
            return dt.date(y, mo, d).isoformat(), y
        except ValueError:
            return "", y
    m_mon = re.match(r"^(\d{1,2})[\s-]+([A-Za-z\u0900-\u097f\u0c80-\u0cff]{2,15})[\s,-]+(\d{4})", s)
    if m_mon:
        d, mn, y = int(m_mon.group(1)), m_mon.group(2).casefold(), int(m_mon.group(3))
        mo = _EN_MON_MAP.get(mn)
        if mo:
            try:
                return dt.date(y, mo, d).isoformat(), y
            except ValueError:
                return "", y
    m_yr = re.search(r"\b(19\d{2}|20[0-2]\d)\b", s)
    return "", (int(m_yr.group(1)) if m_yr else None)


def _add_mrns_from_str(target: set[str], s: str) -> None:
    for m in _TXT_MRN_RE.finditer(fold_digits(s)):
        tok = m.group(1)
        pfx = re.split(r"[-/\d]", tok, maxsplit=1)[0].casefold()
        if pfx not in _NON_MRN_PFX and sum(1 for c in tok if c.isdigit()) >= 4:
            target.add(tok)


def _extract_profiles(ingested: list[IngestedFile]) -> list[RecordProfile]:
    """Extract rich RecordProfiles across ALL formats using value-profile typing (Agent B)."""
    profiles: list[RecordProfile] = []
    for inf in ingested:
        hosp = inf.rel_path.split("/")[0]

        # 1. CSV / TSV (value-profile-first column typing!)
        if inf.fmt in ("csv", "tsv") and inf.csv_rows and len(inf.csv_rows) >= 2:
            hdr, body = inf.csv_rows[0], inf.csv_rows[1:]
            col_types = classify_columns(hdr, body)
            col_orders = [detect_date_order([r[ci] for r in body if ci < len(r)], hdr[ci]) for ci in range(len(hdr))]
            has_patient_cols = any(
                ct in ("mrn", "name", "first_name", "last_name", "phone", "aadhaar", "abha", "pan", "dob")
                for ct in col_types
            )
            first_cols = [i for i, ct in enumerate(col_types) if ct == "first_name"]
            last_cols = [i for i, ct in enumerate(col_types) if ct == "last_name"]

            for ri, row in enumerate(body):
                p = RecordProfile(file_rel=inf.rel_path, loc=f"row:{ri}", hospital=hosp, is_non_patient=not has_patient_cols)
                if not has_patient_cols:
                    profiles.append(p)
                    continue
                if first_cols and last_cols:
                    fn = row[first_cols[0]].strip() if first_cols[0] < len(row) else ""
                    ln = row[last_cols[0]].strip() if last_cols[0] < len(row) else ""
                    if fn or ln:
                        p.name = f"{fn} {ln}".strip()
                for ci, val in enumerate(row):
                    if ci >= len(col_types):
                        continue
                    v = val.strip()
                    if not v:
                        continue
                    ct = col_types[ci]
                    fv = fold_digits(v)
                    if ct == "aadhaar":
                        dig = "".join(c for c in fv if c.isdigit())
                        if len(dig) == 12:
                            p.aadhaar = dig
                    elif ct == "aadhaar_masked":
                        m4 = re.search(r"(\d{4})$", fv)
                        if m4:
                            p.aadhaar_last4 = m4.group(1)
                    elif ct == "abha":
                        p.abha = fv
                    elif ct == "abha_addr":
                        p.abha_addr = fv
                    elif ct == "pan":
                        p.pan = fv.upper()
                    elif ct == "email":
                        p.email = fv
                    elif ct == "insurance":
                        p.insurance_id = fv
                    elif ct == "mrn":
                        p.mrns.add(fv)
                    elif ct == "phone":
                        p.phone = fv
                    elif ct == "name" and not p.name:
                        p.name = v
                    elif ct == "relative":
                        p.relative_name = v
                    elif ct == "sex":
                        p.sex = _norm_sex(v)
                    elif ct == "district":
                        p.district = v
                    elif ct == "village":
                        p.village = v
                    elif ct == "dob":
                        dob_iso, by = _parse_dob(v, order_hint=col_orders[ci])
                        if dob_iso:
                            p.dob_exact = dob_iso
                        if by is not None:
                            p.birth_year = by
                            p.birth_year_exact = True
                    elif ct == "age":
                        m_as = re.match(r"^(\d{1,3})\s*(?:yrs?|y|वर्ष)?(?:\s*/\s*([MF]|Male|Female))?", fv, re.I)
                        if m_as:
                            age_v = int(m_as.group(1))
                            if 0 <= age_v <= 120 and p.birth_year is None:
                                p.birth_year = _REF_YEAR_DEFAULT - age_v
                                p.birth_year_exact = False
                            if m_as.group(2) and not p.sex:
                                p.sex = _norm_sex(m_as.group(2))
                profiles.append(p)

        # 2. FHIR R4 Bundle (supports both single-patient loc='doc' and multi-patient loc='/entry/N')
        elif inf.fmt == "fhir" and isinstance(inf.parsed_json, dict):
            entries = inf.parsed_json.get("entry") or []
            pt_entries = [
                (idx, ent) for idx, ent in enumerate(entries)
                if isinstance(ent, dict) and isinstance(ent.get("resource"), dict) and ent["resource"].get("resourceType") == "Patient"
            ]
            is_multi = len(pt_entries) >= 2

            def _populate_fhir_patient(p_obj: RecordProfile, res: dict) -> None:
                if isinstance(res.get("gender"), str):
                    p_obj.sex = _norm_sex(res["gender"])
                if isinstance(res.get("birthDate"), str):
                    dob_iso, by = _parse_dob(res["birthDate"])
                    if dob_iso:
                        p_obj.dob_exact = dob_iso
                    if by is not None:
                        p_obj.birth_year = by
                        p_obj.birth_year_exact = True
                for nm in res.get("name") or []:
                    if isinstance(nm, dict):
                        if isinstance(nm.get("text"), str) and nm["text"].strip():
                            p_obj.name = nm["text"].strip()
                        else:
                            parts = [str(x) for x in (nm.get("given") or []) if x]
                            if isinstance(nm.get("family"), str) and nm["family"]:
                                parts.append(nm["family"])
                            if parts and not p_obj.name:
                                p_obj.name = " ".join(parts)
                for ct in res.get("contact") or []:
                    if isinstance(ct, dict) and isinstance(ct.get("name"), dict):
                        cn = ct["name"]
                        if isinstance(cn.get("text"), str) and cn["text"].strip():
                            p_obj.relative_name = cn["text"].strip()
                        else:
                            parts = [str(x) for x in (cn.get("given") or []) if x]
                            if isinstance(cn.get("family"), str) and cn["family"]:
                                parts.append(cn["family"])
                            if parts and not p_obj.relative_name:
                                p_obj.relative_name = " ".join(parts)
                for tc in res.get("telecom") or []:
                    if isinstance(tc, dict) and isinstance(tc.get("value"), str):
                        sys_t = str(tc.get("system", "")).casefold()
                        tv = tc["value"].strip()
                        if sys_t == "phone" or _TXT_PHONE_RE.search(fold_digits(tv)):
                            p_obj.phone = tv
                        elif sys_t == "email" or "@" in tv:
                            p_obj.email = tv
                for addr in res.get("address") or []:
                    if isinstance(addr, dict):
                        if isinstance(addr.get("district"), str) and addr["district"].strip():
                            p_obj.district = addr["district"].strip()
                        if isinstance(addr.get("city"), str) and addr["city"].strip():
                            p_obj.village = addr["city"].strip()
                for ident in res.get("identifier") or []:
                    if isinstance(ident, dict) and isinstance(ident.get("value"), str):
                        val = fold_digits(ident["value"].strip())
                        if re.fullmatch(r"91-\d{4}-\d{4}-\d{4}", val):
                            p_obj.abha = val
                        elif re.fullmatch(r"[2-9]\d{11}", val.replace(" ", "").replace("-", "")):
                            p_obj.aadhaar = val.replace(" ", "").replace("-", "")
                        elif re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", val):
                            p_obj.pan = val
                        elif "@" in val and val.casefold().endswith(("@abdm", "@sbx", "@ndhm")):
                            p_obj.abha_addr = val
                        elif val:
                            p_obj.mrns.add(val)

            def _fhir_human_name_text(nm_list: object) -> str:
                for nm in (nm_list or []) if isinstance(nm_list, list) else []:
                    if isinstance(nm, dict):
                        if isinstance(nm.get("text"), str) and nm["text"].strip():
                            return nm["text"].strip()
                        parts = [str(x) for x in (nm.get("given") or []) if x]
                        if isinstance(nm.get("family"), str) and nm["family"]:
                            parts.append(nm["family"])
                        if parts:
                            return " ".join(parts)
                return ""

            if is_multi:
                ref_to_prof: dict[str, RecordProfile] = {}
                pt_profs: list[RecordProfile] = []
                for idx, ent in pt_entries:
                    res = ent["resource"]
                    p_pt = RecordProfile(file_rel=inf.rel_path, loc=f"/entry/{idx}", hospital="fhir")
                    _populate_fhir_patient(p_pt, res)
                    if ent.get("fullUrl"):
                        ref_to_prof[str(ent["fullUrl"])] = p_pt
                    if res.get("id"):
                        ref_to_prof[f"Patient/{res['id']}"] = p_pt
                    for cres in res.get("contained") or []:
                        if isinstance(cres, dict) and cres.get("resourceType") == "Patient" and cres.get("id"):
                            ref_to_prof[f"#{str(cres['id']).lstrip('#')}"] = p_pt
                    pt_profs.append(p_pt)
                for ent in entries:
                    res = ent.get("resource") if isinstance(ent, dict) else None
                    if not isinstance(res, dict):
                        continue
                    rt_e = res.get("resourceType")
                    if rt_e == "Encounter":
                        sub_ref = (res.get("subject") or {}).get("reference") if isinstance(res.get("subject"), dict) else None
                        target_p = ref_to_prof.get(str(sub_ref)) if sub_ref else None
                        if target_p is not None:
                            for ident in res.get("identifier") or []:
                                if isinstance(ident, dict) and isinstance(ident.get("value"), str):
                                    _add_mrns_from_str(target_p.mrns, ident["value"])
                    elif rt_e == "RelatedPerson":
                        pt_ref = (res.get("patient") or {}).get("reference") if isinstance(res.get("patient"), dict) else None
                        target_p = ref_to_prof.get(str(pt_ref)) if pt_ref else None
                        if target_p is not None and not target_p.relative_name:
                            rname = _fhir_human_name_text(res.get("name"))
                            if rname:
                                target_p.relative_name = rname
                profiles.extend(pt_profs)
            else:
                p = RecordProfile(file_rel=inf.rel_path, loc="doc", hospital="fhir")
                _add_mrns_from_str(p.mrns, Path(inf.rel_path).stem)
                if isinstance(inf.parsed_json.get("meta"), dict) and isinstance(inf.parsed_json["meta"].get("source"), str):
                    _add_mrns_from_str(p.mrns, inf.parsed_json["meta"]["source"])
                has_patient = False
                for ent in entries:
                    res = ent.get("resource") if isinstance(ent, dict) else None
                    if not isinstance(res, dict):
                        continue
                    stack = [res] + [c for c in (res.get("contained") or []) if isinstance(c, dict)]
                    for item_res in stack:
                        rt = item_res.get("resourceType")
                        if rt == "Patient":
                            has_patient = True
                            _populate_fhir_patient(p, item_res)
                        elif rt == "RelatedPerson" and not p.relative_name:
                            rname = _fhir_human_name_text(item_res.get("name"))
                            if rname:
                                p.relative_name = rname
                        elif rt == "Encounter":
                            for ident in item_res.get("identifier") or []:
                                if isinstance(ident, dict) and isinstance(ident.get("value"), str):
                                    _add_mrns_from_str(p.mrns, ident["value"])
                p.is_non_patient = not has_patient
                profiles.append(p)

        # 3. Non-FHIR JSON (collections including top-level/nested arrays, and single-patient docs like lab/*_report_*.json)
        elif inf.fmt == "json" and isinstance(inf.parsed_json, (dict, list)):
            obj = inf.parsed_json
            rec_arrays = find_json_record_arrays(obj)
            if rec_arrays:
                col_profs: list[RecordProfile] = []
                for arr_path, items in rec_arrays:
                    pk_prefix = ("/" + "/".join(str(seg).replace("~", "~0").replace("/", "~1") for seg in arr_path)) if arr_path else ""
                    for idx, item in enumerate(items):
                        col_profs.append(_profile_from_json_record(inf.rel_path, f"{pk_prefix}/{idx}", hosp, item))
                if len(col_profs) == 1 and isinstance(obj, dict):
                    meta_node = obj.get("_export_meta") or obj.get("export_meta") or obj.get("meta")
                    if isinstance(meta_node, dict):
                        meta_str = " ".join(str(mv) for mv in meta_node.values() if isinstance(mv, str))
                        _add_mrns_from_str(col_profs[0].mrns, meta_str)
                        if col_profs[0].mrns:
                            col_profs[0].is_non_patient = False
                profiles.extend(col_profs)
            elif isinstance(obj, dict):
                p = _profile_from_json_record(inf.rel_path, "doc", hosp, obj)
                # Also grab phone / MRN embedded in filename (e.g. lab/<10-digit-mobile>_report_<n>.json)
                stem = Path(inf.rel_path).stem
                m_ph = _TXT_PHONE_RE.search(stem)
                if m_ph and not p.phone:
                    p.phone = m_ph.group(1)
                _add_mrns_from_str(p.mrns, stem)
                if p.mrns or p.phone or p.name or p.aadhaar or p.abha:
                    p.is_non_patient = False
                profiles.append(p)

        # 4. Plain-text documents (discharge, prescriptions, notes, lab whatsapp)
        elif inf.fmt == "text":
            p = _profile_from_text_doc(inf.rel_path, hosp, inf.text)
            profiles.append(p)

    return profiles


def _profile_from_json_record(file_rel: str, loc: str, hosp: str, item: dict) -> RecordProfile:
    p = RecordProfile(file_rel=file_rel, loc=loc, hospital=hosp)
    _skip_wrap = frozenset({
        "_export_meta", "export_meta", "meta", "metadata", "audit_header", "export_header",
        "file_header", "doc_header", "vitals", "labs", "panels", "facility", "results",
        "medications", "drugs", "tests", "procedures", "attachment", "address", "contact", "ids", "name", "guardian",
    })

    def _inspect(d: dict, depth: int = 0) -> None:
        if depth > 12:
            return
        # Check nested 'patient' dict (e.g. lab/*_report_*.json)
        if isinstance(d.get("patient"), dict):
            _inspect(d["patient"], depth + 1)
        for mk in ("uhid", "mrn", "patient_ref", "patient_id", "hospital_uhid", "reg_no", "pat_id"):
            if isinstance(d.get(mk), str) and d[mk].strip():
                p.mrns.add(fold_digits(d[mk].strip()))
        # Name (string or structured dict)
        nm = d.get("name") or d.get("patient_name") or d.get("full_name") or d.get("naam")
        if not nm and isinstance(d.get("patient"), str):
            nm = d.get("patient")
        if isinstance(nm, str) and nm.strip() and not p.name:
            p.name = nm.strip()
        elif isinstance(nm, dict) and not p.name:
            parts = [str(nm[k]).strip() for k in ("first", "middle", "last") if isinstance(nm.get(k), str) and nm[k].strip()]
            if parts:
                p.name = " ".join(parts)
            elif isinstance(nm.get("local"), str) and nm["local"].strip():
                p.name = nm["local"].strip()
        # Relative / guardian
        gd = d.get("guardian") or d.get("relative_name") or d.get("relative")
        if isinstance(gd, str) and gd.strip():
            p.relative_name = gd.strip()
        elif isinstance(gd, dict):
            for gk in ("name", "full_name"):
                if isinstance(gd.get(gk), str) and gd[gk].strip():
                    p.relative_name = gd[gk].strip()
        # Sex / Gender
        sx = d.get("gender") or d.get("sex") or d.get("ling")
        if isinstance(sx, str) and sx.strip():
            p.sex = _norm_sex(sx)
        # DOB & Age
        dob = d.get("dob") or d.get("birth_date") or d.get("birthDate")
        if isinstance(dob, str) and dob.strip():
            dob_iso, by = _parse_dob(dob)
            if dob_iso:
                p.dob_exact = dob_iso
            if by is not None:
                p.birth_year = by
                p.birth_year_exact = True
        age = d.get("age") or d.get("umar")
        if isinstance(age, int) and 0 <= age <= 120 and p.birth_year is None:
            p.birth_year = _REF_YEAR_DEFAULT - age
            p.birth_year_exact = False
        elif isinstance(age, str) and fold_digits(age.strip()).isdigit() and p.birth_year is None:
            av = int(fold_digits(age.strip()))
            if 0 <= av <= 120:
                p.birth_year = _REF_YEAR_DEFAULT - av
                p.birth_year_exact = False
        # Contact / phone / email
        ct = d.get("contact")
        if isinstance(ct, dict):
            for pk in ("phone", "mobile"):
                if ct.get(pk):
                    p.phone = fold_digits(str(ct[pk]))
            if isinstance(ct.get("email"), str) and "@" in ct["email"]:
                p.email = ct["email"].strip()
        for pk in ("phone", "mobile", "callback"):
            if d.get(pk) and not p.phone:
                p.phone = fold_digits(str(d[pk]))
        if isinstance(d.get("email"), str) and "@" in d["email"] and not p.email:
            p.email = d["email"].strip()
        # Address
        addr = d.get("address")
        if isinstance(addr, dict):
            if isinstance(addr.get("district"), str):
                p.district = addr["district"].strip()
            if isinstance(addr.get("village"), str):
                p.village = addr["village"].strip()
            elif isinstance(addr.get("city"), str):
                p.village = addr["city"].strip()
        # IDs dict
        ids = d.get("ids") if isinstance(d.get("ids"), dict) else {}
        for ak in ("aadhaar", "aadhar", "aadhar_no", "aadhaar_no"):
            val = ids.get(ak) or d.get(ak)
            if val is not None:
                dig = "".join(c for c in fold_digits(str(val)) if c.isdigit())
                if len(dig) == 12:
                    p.aadhaar = dig
        for abk in ("abha", "abha_no", "abha_id"):
            val = ids.get(abk) or d.get(abk)
            if isinstance(val, str) and val.strip():
                p.abha = fold_digits(val.strip())
        if isinstance(ids.get("abha_address"), str) and ids["abha_address"].strip():
            p.abha_addr = ids["abha_address"].strip()
        if isinstance(ids.get("pan"), str) and len(ids["pan"].strip()) == 10:
            p.pan = ids["pan"].strip().upper()
        # Also scan free-text notes/remarks for embedded MRNs (helps link OPD/lab notes)
        for tk in ("notes", "remarks"):
            if isinstance(d.get(tk), str):
                _add_mrns_from_str(p.mrns, d[tk])
        # Descend into arbitrary wrapper dicts for deeply nested single-patient JSONs
        if not (p.mrns or p.aadhaar or p.abha or p.pan or p.email or p.phone or p.name):
            for ck, cv in d.items():
                if isinstance(cv, dict) and isinstance(ck, str) and ck.casefold() not in _skip_wrap:
                    _inspect(cv, depth + 1)

    _inspect(item)
    # Mark non-patient if no identifying or demographic fields exist at all (e.g. ward_census.json, helpdesk tickets)
    if not (p.mrns or p.aadhaar or p.abha or p.pan or p.email or p.phone or p.name):
        p.is_non_patient = True
    return p


def _profile_from_text_doc(file_rel: str, hosp: str, text: str) -> RecordProfile:
    p = RecordProfile(file_rel=file_rel, loc="doc", hospital=hosp)
    folded = fold_digits(text)
    stem = Path(file_rel).stem

    # Filename MRN / phone (e.g. notes/nursing_<adm-code>.txt, discharge/*_<IP-YY-NNNNN>.txt)
    _add_mrns_from_str(p.mrns, stem)
    m_fph = _TXT_PHONE_RE.search(stem)
    if m_fph:
        p.phone = m_fph.group(1)

    # Body MRNs and strong national IDs
    _add_mrns_from_str(p.mrns, folded)
    m_aa = _TXT_AADHAAR_RE.search(folded)
    if m_aa:
        p.aadhaar = "".join(c for c in m_aa.group(1) if c.isdigit())
    m_aam = _TXT_AADHAAR_MASKED_RE.search(folded)
    if m_aam:
        p.aadhaar_last4 = m_aam.group(1)
    m_ab = _TXT_ABHA_RE.search(folded)
    if m_ab:
        p.abha = m_ab.group(1)
    m_aba = _TXT_ABHA_ADDR_RE.search(folded)
    if m_aba:
        p.abha_addr = m_aba.group(1)
    m_pan = _TXT_PAN_RE.search(folded)
    if m_pan:
        p.pan = m_pan.group(1)
    m_em = _TXT_EMAIL_RE.search(folded)
    if m_em:
        p.email = m_em.group(1)
    m_ins = _TXT_INS_RE.search(folded)
    if m_ins:
        p.insurance_id = m_ins.group(1)
    if not p.phone:
        m_ph = _TXT_PHONE_RE.search(folded)
        if m_ph:
            p.phone = m_ph.group(1)

    # Labeled patient name, relative name, village, district
    for m_nm in _TXT_NAME_LBL_RE.finditer(folded):
        cand = m_nm.group(1).strip(" .,;:-")
        if cand and not re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?)\b", cand, re.I):
            if cand[0].islower() and re.match(r"^(?:stable|afebrile|conscious|oriented|referred|admitted|discharged|doing\s+well|improved|no\s+history|no\b|normal|c/o|h/o|r/o|reviewed)\b", cand):
                continue
            p.name = cand
            break
    m_rel = _TXT_REL_LBL_RE.search(folded)
    if m_rel:
        cand = re.sub(r"^(?i)c/o\s+", "", m_rel.group(1).strip(" .,;:-")).strip()
        if cand and not re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?)\b", cand, re.I):
            p.relative_name = cand
    if not p.name:
        m_frag = re.search(r"(?m)^\s*([A-Z][a-z]{2,24}|[\u0900-\u097f]{2,20})\s*,\s*(?:S/o|D/o|W/o|B/o|F/o|M/o|C/o)\b", folded)
        if m_frag:
            p.name = m_frag.group(1)
        else:
            m_hon = re.search(
                r"(?m)^\s*(?!ASHA\b|Doctor\b|Nurse\b|Sister\b|Patient\b|Attendant\b|आशा\b)"
                r"([A-Z][a-z]{2,24}|[\u0900-\u097f]{2,20})\s+(?:ji|sahab|saheb|bhai|behenji|जी|साहब|भाई|बहनजी)\b",
                folded,
            )
            if m_hon:
                p.name = m_hon.group(1)
    m_vil = _TXT_VILLAGE_LBL_RE.search(folded)
    if m_vil and not re.match(r"(?i)mohalla\b", folded[max(0, m_vil.start() - 10):m_vil.start(1)].strip()):
        p.village = m_vil.group(1).strip(" .,;:-")
    m_dist = _TXT_DIST_LBL_RE.search(folded)
    if m_dist:
        p.district = m_dist.group(1).strip(" .,;:-")

    # DOB / Age / Sex
    m_dob = _TXT_DOB_RE.search(folded)
    if m_dob:
        dob_iso, by = _parse_dob(m_dob.group(1))
        if dob_iso:
            p.dob_exact = dob_iso
        if by is not None:
            p.birth_year = by
            p.birth_year_exact = True
    m_as = _TXT_AGE_SEX_RE.search(folded)
    if m_as:
        age_s = m_as.group(1) or m_as.group(3)
        sex_s = m_as.group(2) or m_as.group(4) or m_as.group(5)
        if age_s and p.birth_year is None:
            av = int(age_s)
            if 0 <= av <= 120:
                p.birth_year = _REF_YEAR_DEFAULT - av
                p.birth_year_exact = False
        if sex_s and not p.sex:
            p.sex = _norm_sex(sex_s)
    if not p.sex:
        m_sx = _TXT_SEX_ONLY_RE.search(folded)
        if m_sx:
            p.sex = _norm_sex(m_sx.group(1) or m_sx.group(2) or "")

    # Non-patient clinical protocols / logs (no patient ID, name, phone, or national ID)
    if not (p.mrns or p.aadhaar or p.abha or p.pan or p.phone or p.name):
        p.is_non_patient = True
    return p


def run_pipeline(inp_dir: Path, out_dir: Path, policy_path: Path | None = None) -> int:
    t0 = time.monotonic()
    install_safe_error_handlers()
    secret_raw = os.environ.get("RAKSHA_SECRET", "").encode("utf-8")
    keys = derive_keys(secret_raw)  # fails fast with MissingSecretError if empty
    if not inp_dir.exists():
        raise InputNotFoundError("input_not_found")
    if not inp_dir.is_dir():
        raise InputNotDirectoryError("input_not_directory")
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError("output_not_directory")
    policy = _load_policy(policy_path or (Path(__file__).resolve().parent / "config" / "policy.yaml"))
    counters = CounterLogger()

    discovered = discover_files(inp_dir, max_file_bytes=int(policy.get("max_file_bytes", 50 * 1024 * 1024)))
    max_depth = int(policy.get("max_json_depth", 100))

    ingested: list[IngestedFile] = []
    quarantined: dict[str, QuarantinedFile] = {}
    for df in discovered:
        res = ingest_file(df, max_json_depth=max_depth)
        if isinstance(res, QuarantinedFile):
            quarantined[df.rel_path] = res
            counters.inc("ingest", "quarantined")
        else:
            ingested.append(res)
            counters.inc("ingest", "sanitized")

    # PASS 1: Build deterministic dataset-wide registry + extract profiles + zero-false-merge linkage
    registry = build_dataset_registry(ingested)
    profiles = _extract_profiles(ingested)
    anchor_map = build_strong_clusters(profiles)
    kanon_plan = compute_kanon_plan(
        profiles, anchor_map, min_group_size=int(policy.get("min_group_size", 5))
    )
    suppress_dob_by_file: dict[str, set[str]] = {}
    for _frel, _sloc in kanon_plan.suppress_dob_locs:
        suppress_dob_by_file.setdefault(_frel, set()).add(_sloc)
    suppress_ft_dob_by_file: dict[str, set[str]] = {}
    for _frel, _sloc in kanon_plan.suppress_fhir_text_dob_locs:
        suppress_ft_dob_by_file.setdefault(_frel, set()).add(_sloc)
    age_specs_by_file: dict[str, dict[str, tuple[int, int]]] = {}
    for (_frel, _sloc), _spec in kanon_plan.age_spec_by_loc.items():
        age_specs_by_file.setdefault(_frel, {})[_sloc] = _spec
    used_psns: set[str] = set()
    anchor_to_psn: dict[str, str] = {}
    for anchor in sorted(set(anchor_map.values())):
        anchor_to_psn[anchor] = issue_psn(
            keys.pseudonym,
            anchor,
            used_psns,
            prefix=str(policy.get("psn_prefix", "PSN-")),
            n_chars=int(policy.get("psn_chars", 10)),
        )

    min_shift = int(policy.get("date_shift_min_days", 30))
    max_shift = int(policy.get("date_shift_max_days", 365))

    def shift_fn(key_str: str) -> int:
        return shift_days_for_key(keys.dateshift, key_str, min_days=min_shift, max_days=max_shift)

    # PASS 2: Format-preserving sanitization with registry, per-patient shifts, age bands, and address generalization
    used_out_paths: set[str] = set()
    sanitized_blobs: dict[str, str] = {}
    file_entries: list[dict] = []
    all_records: list[dict] = []
    total_idents = 0
    total_gen = 0

    ingested_by_rel = {inf.rel_path: inf for inf in ingested}
    psns_by_file: dict[str, dict[str, str]] = {}
    for (frel, loc), anchor in anchor_map.items():
        psns_by_file.setdefault(frel, {})[loc] = anchor_to_psn[anchor]

    for df in discovered:
        if df.rel_path in quarantined:
            qf = quarantined[df.rel_path]
            file_entries.append({"input_sha256": qf.sha256, "output": None, "status": "quarantined", "reason": qf.reason})
            continue

        inf = ingested_by_rel[df.rel_path]
        out_rel, _renamed = sanitize_rel_path(
            inf.rel_path,
            keys.filename,
            used_out_paths,
            extra_tokens=registry.surface_tokens,
            mrns=registry.mrns,
        )
        file_loc_psns = psns_by_file.get(inf.rel_path, {})
        try:
            if inf.fmt in ("csv", "tsv") and inf.csv_rows is not None:
                row_psns = {
                    ri: file_loc_psns[f"row:{ri}"]
                    for ri in range(len(inf.csv_rows) - 1)
                    if f"row:{ri}" in file_loc_psns
                }
                sup_locs = suppress_dob_by_file.get(inf.rel_path, set())
                sup_rows = {
                    ri for ri in range(len(inf.csv_rows) - 1)
                    if f"row:{ri}" in sup_locs
                }
                file_age_specs = age_specs_by_file.get(inf.rel_path, {})
                row_age_specs = {
                    ri: file_age_specs[f"row:{ri}"]
                    for ri in range(len(inf.csv_rows) - 1)
                    if f"row:{ri}" in file_age_specs
                }
                content, recs, idents, gen = sanitize_csv_tsv(
                    inf.csv_rows, inf.delimiter or ",", out_rel, row_psns, shift_fn, policy,
                    registry=registry, suppress_dob_rows=sup_rows, row_age_specs=row_age_specs,
                )
                exp_rows, exp_cols = len(inf.csv_rows), len(inf.csv_rows[0])
            elif inf.fmt == "fhir" and isinstance(inf.parsed_json, dict):
                psn = file_loc_psns.get("doc")
                content, recs, idents, gen = sanitize_fhir_bundle(
                    inf.parsed_json,
                    out_rel,
                    psn,
                    keys.pseudonym,
                    shift_fn,
                    policy,
                    registry=registry,
                    patient_psns=file_loc_psns,
                    suppress_dob_locs=suppress_ft_dob_by_file.get(inf.rel_path),
                    loc_age_specs=age_specs_by_file.get(inf.rel_path),
                )
                exp_rows = exp_cols = None
            elif inf.fmt == "json":
                sup_locs = suppress_dob_by_file.get(inf.rel_path)
                content, recs, idents, gen = sanitize_json_doc(
                    inf.parsed_json, out_rel, file_loc_psns, shift_fn, policy,
                    registry=registry, suppress_dob_locs=sup_locs,
                    loc_age_specs=age_specs_by_file.get(inf.rel_path),
                )
                exp_rows = exp_cols = None
            else:
                psn = file_loc_psns.get("doc")
                ft_sup = "doc" in suppress_ft_dob_by_file.get(inf.rel_path, set())
                doc_age_spec = age_specs_by_file.get(inf.rel_path, {}).get("doc")
                content, recs, idents, gen = sanitize_text_doc(
                    inf.text, out_rel, psn, shift_fn, policy, registry=registry,
                    suppress_dob=ft_sup, age_spec=doc_age_spec,
                )
                exp_rows = exp_cols = None

            ok, fail_reason = verify_sanitized_file(inf.fmt, inf.delimiter, exp_rows, exp_cols, out_rel, content, secret_raw)
            if not ok:
                file_entries.append({"input_sha256": inf.sha256, "output": None, "status": "quarantined", "reason": fail_reason or "verification_failed"})
                continue

            sanitized_blobs[out_rel] = content
            all_records.extend(recs)
            total_idents += idents
            total_gen += gen
            file_entries.append({"input_sha256": inf.sha256, "output": f"sanitized/{out_rel}", "status": "sanitized"})
        except Exception:
            file_entries.append({"input_sha256": inf.sha256, "output": None, "status": "quarantined", "reason": "malformed_structure"})

    counts = {
        "files_total": 0,
        "files_sanitized": 0,
        "files_quarantined": 0,
        "records_processed": 0,
        "identifiers_detected": total_idents,
        "records_linked": 0,
        "records_generalized": total_gen,
        "records_suppressed": 0,
        "records_quarantined": 0,
    }
    write_outputs(out_dir, sanitized_blobs, file_entries, all_records, counts, time.monotonic() - t0, peak_rss_mb())
    print(f"files {counts['files_total']} sanitized {counts['files_sanitized']} quarantined {counts['files_quarantined']} records {counts['records_processed']}")
    return 0


def _normalize_cli_path(raw: str) -> Path:
    """Handle POSIX shlex.quote single quotes when invoked via cmd.exe on Windows."""
    if os.name == "nt" and len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        unquoted = raw[1:-1]
        if not Path(raw).exists():
            return Path(unquoted)
    return Path(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description="Secret Wards privacy firewall (Knight Rebels)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    try:
        return run_pipeline(_normalize_cli_path(args.input), _normalize_cli_path(args.output))
    except MissingSecretError:
        sys.stderr.write("ERROR: RAKSHA_SECRET is missing or empty\n")
        return 3
    except _InputValidationError:
        sys.stderr.write("ERROR: Input directory does not exist or is not a directory\n")
        return 4
    except (PermissionError, IsADirectoryError, OSError) as exc:
        sys.stderr.write(f"ERROR: Filesystem error ({type(exc).__name__})\n")
        return 5
    except Exception as exc:
        sys.stderr.write(f"ERROR: {type(exc).__name__}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
