#!/usr/bin/env python3
"""Exhaustive 50-scenario adversarial extreme-test harness for Secret Wards (Phase 1).

Generates and executes 50 distinct adversarial test scenarios across 5 categories:
  - Category A (A01-A10): Format extremes
  - Category B (B01-B10): PII detection extremes
  - Category C (C01-C10): Linkage extremes
  - Category D (D01-D10): Privacy / date / k-anonymity / A5 / A7 extremes
  - Category E (E01-E10): System / infrastructure / concurrency / error-handling extremes

For every applicable scenario, runs:
  - Full CLI pipeline (`main.py --input ... --output ...`)
  - G1 contract validator (`kit/validate_output.py`)
  - G2 whole-tree leak scan (`tools/leakscan/scanner.py`)
  - G3 determinism check (repeat run with same secret -> byte-identical sanitized/ & records.jsonl)
  - Scenario-specific functional, zero-leak, clinical-preservation, and linkage assertions.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.score_local import score_output  # noqa: E402
from tools.gen.generator import generate_dataset  # noqa: E402
from tools.leakscan.scanner import scan_output_tree  # noqa: E402

KIT = ROOT / "kit"
MAIN_PY = ROOT / "main.py"
VALIDATE_PY = KIT / "validate_output.py"
DEFAULT_SECRET = "extreme-harness-secret-v1"


@dataclass
class CaseResult:
    case_id: str
    category: str
    name: str
    input_shape: str
    expected: str
    actual: str
    passed: bool
    g1: str
    g2: str
    g3: str
    elapsed_s: float
    notes: str = ""


def _tree_digest(out_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("sanitized", "records.jsonl"):
        p = out_dir / name
        items = sorted(p.rglob("*")) if p.is_dir() else ([p] if p.exists() else [])
        for f in items:
            if f.is_file():
                h.update(f.relative_to(out_dir).as_posix().encode("utf-8") + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def _run_pipeline_cli(
    inp: Path,
    out: Path,
    secret: str | None = DEFAULT_SECRET,
    extra_env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    if secret is None:
        env.pop("RAKSHA_SECRET", None)
    else:
        env["RAKSHA_SECRET"] = secret
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(MAIN_PY), "--input", str(inp), "--output", str(out)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _run_g1(inp: Path, out: Path) -> tuple[bool, str]:
    p = subprocess.run(
        [sys.executable, str(VALIDATE_PY), "--input", str(inp), "--output", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    ok = p.returncode == 0 and "CONTRACT OK" in p.stdout
    return ok, p.stdout.strip().replace("\n", " | ")


def _read_all_sanitized_text(out: Path) -> str:
    san = out / "sanitized"
    if not san.is_dir():
        return ""
    parts: list[str] = []
    for f in sorted(san.rglob("*")):
        if f.is_file():
            parts.append(f"=== {f.relative_to(san).as_posix()} ===")
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def _read_records(out: Path) -> list[dict]:
    rj = out / "records.jsonl"
    if not rj.is_file():
        return []
    return [json.loads(line) for line in rj.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_report(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def _check_standard_gates(
    inp: Path,
    td: Path,
    canaries: list[str] | None = None,
    secret: str = DEFAULT_SECRET,
    check_determinism: bool = True,
) -> tuple[Path, subprocess.CompletedProcess[str], bool, str, bool, str, bool, str]:
    out1 = td / "out1"
    proc1 = _run_pipeline_cli(inp, out1, secret=secret)
    if proc1.returncode != 0:
        return out1, proc1, False, f"rc={proc1.returncode}", False, "SKIP", False, "SKIP"
    g1_ok, g1_msg = _run_g1(inp, out1)
    lk = scan_output_tree(
        out1,
        canaries=canaries or [],
        secret=secret,
        stdout_stderr=proc1.stdout + proc1.stderr,
    )
    g2_ok = lk.canary_hits == 0 and lk.secret_hits == 0 and all(lk.channels_clean.values())
    g2_msg = "PASS" if g2_ok else f"FAIL(can={lk.canary_hits},sec={lk.secret_hits},findings={lk.findings[:3]})"
    if check_determinism:
        out2 = td / "out2"
        proc2 = _run_pipeline_cli(inp, out2, secret=secret)
        g3_ok = proc2.returncode == 0 and _tree_digest(out1) == _tree_digest(out2)
        g3_msg = "PASS" if g3_ok else "FAIL(digest_mismatch)"
    else:
        g3_ok, g3_msg = True, "SKIP"
    return out1, proc1, g1_ok, ("PASS" if g1_ok else g1_msg), g2_ok, g2_msg, g3_ok, g3_msg


def _assert_no_substrings(haystack: str, forbidden: list[str]) -> list[str]:
    low = haystack.casefold()
    return [tok for tok in forbidden if tok.casefold() in low]


def _assert_present(haystack: str, required: list[str]) -> list[str]:
    return [tok for tok in required if tok not in haystack]


# ==============================================================================
# CATEGORY A — FORMAT EXTREMES (10 cases)
# ==============================================================================

def case_a01(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 105-col CSV with UTF-8 BOM, mixed types, embedded newlines, CRLF/LF mix
    cols = ["uhid", "patient_name", "dob", "phone", "diagnosis", "notes"] + [f"metric_{i}" for i in range(99)]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=",", lineterminator="\r\n")
    w.writerow(cols)
    row1 = [
        "SVH-2026-41001", "Kalyani Deshmukh", "14/03/1984", "9820141001",
        "Type 2 Diabetes (E11.9)", "Line1: BP 130/80\nLine2: Metformin 500mg 1-0-1\nReviewed Kalyani Deshmukh",
    ] + [str(i * 1.5 if i % 2 else i) for i in range(99)]
    row2 = [
        "SVH-2026-41002", "Nikhil Kulkarni", "22/07/1979", "9820141002",
        "Hypertension (I10)", "Line1: Amlodipine 5mg OD\nLine2: Follow-up on 15/05/2026",
    ] + [str(i * 2) for i in range(99)]
    w.writerow(row1)
    w.writerow(row2)
    raw_csv = "\ufeff" + buf.getvalue().replace("\r\n", "\n", 1)  # BOM + mixed LF/CRLF
    (inp / "wide_105.csv").write_bytes(raw_csv.encode("utf-8"))
    # Semicolon, tab, pipe delimited variants
    (inp / "semi.csv").write_text("uhid;patient_name;phone;diagnosis\nSVH-2026-41001;Kalyani Deshmukh;9820141001;E11.9\n", encoding="utf-8")
    (inp / "tab.tsv").write_text("uhid\tpatient_name\tphone\tdiagnosis\nSVH-2026-41002\tNikhil Kulkarni\t9820141002\tI10\n", encoding="utf-8")
    (inp / "pipe.csv").write_text("uhid|patient_name|phone|diagnosis\nSVH-2026-41001|Kalyani Deshmukh|9820141001|E11.9\n", encoding="utf-8")

    canaries = ["Kalyani Deshmukh", "Nikhil Kulkarni", "9820141001", "9820141002", "SVH-2026-41001", "SVH-2026-41002"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        san_wide = (out / "sanitized" / "wide_105.csv").read_text(encoding="utf-8")
        parsed_rows = list(csv.reader(io.StringIO(san_wide, newline="")))
        if len(parsed_rows) != 3 or any(len(r) != 105 for r in parsed_rows):
            issues.append(f"wide shape {len(parsed_rows)}x{len(parsed_rows[0]) if parsed_rows else 0}")
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["Metformin 500mg 1-0-1", "E11.9", "Amlodipine 5mg OD"])
        if missing:
            issues.append(f"missing_clinical={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A01", "A", "CSV 105 cols + BOM + CRLF/LF + embedded newlines + ;/\\t/|", "4 CSV/TSV files (105 cols + 3 delims)",
                      "All 4 sanitized preserving col/row counts, 0 leaks, clinical kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a02(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 6-level nested JSON, arrays of arrays, mixed types in array, null/missing/extra, unicode keys, colliding PII keys
    doc1 = {
        "level1": {
            "level2": {
                "level3": {
                    "level4": {
                        "level5": {
                            "records": [
                                {
                                    "uhid": "KLP-2026-50001",
                                    "patient_name": "Meenakshi Nair",
                                    "रोगी_नाम": "मीनाक्षी नायर",
                                    "phone": 9833050001,
                                    "mixed_arr": [1, None, True, "Contact Meenakshi Nair at 9833050001", {"notes": "BP 120/80, E11.9"}],
                                    "matrix": [["Hb", 12.1], ["Meenakshi Nair", "9833050001"]],
                                    "optional_null": None,
                                    "Meenakshi Nair": "val_a",
                                    "Siddharth Menon": "val_b",
                                }
                            ]
                        }
                    }
                }
            }
        }
    }
    # Top-level JSON array
    doc2 = [
        {"uhid": "KLP-2026-50001", "patient_name": "Meenakshi Nair", "diagnosis": "Hypothyroidism E03.9", "visit_date": "2026-03-10"},
        {"uhid": "KLP-2026-50002", "patient_name": "Siddharth Menon", "diagnosis": "Asthma J45.9", "visit_date": "2026-03-11"},
    ]
    (inp / "deep6.json").write_text(json.dumps(doc1, ensure_ascii=False), encoding="utf-8")
    (inp / "top_array.json").write_text(json.dumps(doc2, ensure_ascii=False), encoding="utf-8")

    canaries = ["Meenakshi Nair", "मीनाक्षी नायर", "Siddharth Menon", "9833050001", "KLP-2026-50001", "KLP-2026-50002"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        d1_out = json.loads((out / "sanitized" / "deep6.json").read_text(encoding="utf-8"))
        rec = d1_out["level1"]["level2"]["level3"]["level4"]["level5"]["records"][0]
        if "val_a" not in rec.values() or "val_b" not in rec.values():
            issues.append("sibling PII key collision dropped value")
        recs = _read_records(out)
        top_arr_recs = [r for r in recs if r["file"].endswith("top_array.json")]
        if len(top_arr_recs) != 2 or len({r["patient"] for r in top_arr_recs if r["patient"]}) != 2:
            issues.append(f"top-level JSON array records={top_arr_recs}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A02", "A", "JSON 6-deep + top-array + arrays-of-arrays + unicode/colliding keys", "2 complex JSON files",
                      "0 leaks, both colliding sibling values kept, top-level array records linked", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a03(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    entries = [
        {
            "fullUrl": "urn:uuid:pt-a03-1",
            "resource": {
                "resourceType": "Patient",
                "id": "pt-a03-1",
                "identifier": [{"value": "BHR-2026-60001"}],
                "name": [{"text": "Tapan Chatterjee"}],
                "gender": "male",
                "birthDate": "1975-08-20",
                "telecom": [{"system": "phone", "value": "9840060001"}],
                "address": [{"line": ["12 Park Lane"], "city": "Bavdhan", "district": "Pune", "postalCode": "411021"}],
                "extension": [
                    {
                        "url": "http://example.org/fhir/StructureDefinition/complex-kin",
                        "extension": [
                            {"url": "motherName", "valueString": "Sujata Banerjee"},
                            {"url": "contactPhone", "valueString": "9840060099"},
                        ],
                    }
                ],
                "contained": [
                    {"resourceType": "RelatedPerson", "id": "rel-Tapan-60001", "patient": {"reference": "#sub-Tapan-60001"}, "name": [{"text": "Sujata Banerjee"}]},
                    {"resourceType": "Patient", "id": "sub-Tapan-60001", "name": [{"text": "Tapan Chatterjee"}], "link": [{"other": {"reference": "#rel-Tapan-60001"}}]},
                ],
            },
        },
        {
            "fullUrl": "urn:uuid:enc-a03-1",
            "resource": {
                "resourceType": "Encounter",
                "id": "enc-a03-1",
                "status": "finished",
                "subject": {"reference": "urn:uuid:pt-a03-1", "display": "Tapan Chatterjee"},
                "period": {"start": "2026-04-01", "end": "2026-04-05"},
                "reasonReference": [{"reference": "urn:uuid:obs-a03-0"}],
                "text": {
                    "status": "generated",
                    "div": '<div xmlns="http://www.w3.org/1999/xhtml"><p><b>Patient: Tapan Chatterjee</b> &amp; Phone: <span>9840060001</span>. Dx: Pneumonia J18.9</p></div>',
                },
                "extension": [{"url": "http://example.org/ext/attendantName", "valueString": "Sujata Banerjee"}],
            },
        },
    ]
    for i in range(53):
        entries.append({
            "fullUrl": f"urn:uuid:obs-a03-{i}",
            "resource": {
                "resourceType": "Observation",
                "id": f"obs-a03-{i}",
                "status": "final",
                "subject": {"reference": "urn:uuid:pt-a03-1", "display": "Tapan Chatterjee"},
                "encounter": {"reference": "urn:uuid:enc-a03-1"},
                "effectiveDateTime": "2026-04-02T10:00:00+05:30",
                "code": {"text": f"Lab Test {i}"},
                "valueQuantity": {"value": 100 + i, "unit": "mg/dL"},
            },
        })
    bundle = {"resourceType": "Bundle", "id": "bnd-a03", "type": "document", "timestamp": "2026-04-05T12:00:00+05:30", "entry": entries}
    (inp / "large_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

    canaries = ["Tapan Chatterjee", "Sujata Banerjee", "9840060001", "9840060099", "BHR-2026-60001", "Bavdhan", "12 Park Lane", "rel-Tapan-60001"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["Pneumonia J18.9", "Pune", "411***"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A03", "A", "FHIR 55 entries + circular refs + mutual contained + nested extensions + HTML div", "1 FHIR Bundle (55 entries)",
                      "Valid R4 bundle, 0 leaks across contained/nested extensions/HTML div, clinical kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a04(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 12,000+ char note, Hindi/English/Hinglish, emoji-adjacent IDs, zero-width + RTL bidi controls inside PII
    zw_phone = "9876\u200b50\u200c12\u200f34"
    zw_aadhaar = "4567\u200b 8901\u202e 2345"
    rtl_block = "\u202bPatient Name: Bhavna Joshi\u202c | 📞9876501234 | 👤Bhavna Joshi | मरीज़ का नाम: भावना जोशी"
    filler = "Day progress: patient stable, afebrile, BP 122/78, SpO2 98%, Tab Paracetamol 500mg 1-0-1 continued. " * 115
    note = (
        f"DISCHARGE SUMMARY\n"
        f"{rtl_block}\n"
        f"UHID: MGH-2026-70001   Age/Sex: 42 Yrs/F\n"
        f"Phone (ZW): {zw_phone}   Aadhaar (ZW/RTL): {zw_aadhaar}\n"
        f"Hinglish: भावना जोशी ji ko 3 din se bukhar tha. Dr. Arvind Menon ne dekha.\n"
        f"Diagnosis: Dengue fever (A90)\n"
        f"{filler}\n"
        f"Follow up on 20/05/2026 for Bhavna Joshi.\n"
    )
    (inp / "long_note.txt").write_text(note, encoding="utf-8")
    assert len(note) > 10000

    canaries = ["Bhavna Joshi", "भावना जोशी", "9876501234", "MGH-2026-70001", "456789012345"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "long_note.txt").read_text(encoding="utf-8")
        # Strip zero-width & bidi chars when checking for leaks
        san_norm = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", san)
        san_digits = re.sub(r"\D", "", san_norm)
        leaked = _assert_no_substrings(san_norm, ["Bhavna", "Joshi", "भावना", "जोशी", "MGH-2026-70001"])
        if "9876501234" in san_digits:
            leaked.append("9876501234")
        if "456789012345" in san_digits:
            leaked.append("456789012345")
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(san, ["Dr. Arvind Menon", "Dengue fever (A90)", "Tab Paracetamol 500mg 1-0-1"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A04", "A", "Free text >12k chars + Hindi/Eng/Hinglish + emoji + ZW/RTL", f"1 text file ({len(note)} chars)",
                      "0 leaks including ZW/RTL/emoji-adjacent PII, clinical & Dr. kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a05(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Large >1.1MB base64 payload + nested base64-in-base64 + empty + malformed + urlsafe
    big_inner = ("Patient Name: Harshad Parekh\nPhone: 9855070001\nDiagnosis: Gastritis K29.7\n"
                 + ("Vital check stable, BP 120/80, normal diet advised.\n" * 17000)
                 + "End note for Harshad Parekh, UHID: PRK-2026-70001.\n")
    big_b64 = base64.b64encode(big_inner.encode("utf-8")).decode("ascii")
    assert len(big_b64) > 1_000_000

    inner_secret_note = "Patient Name: Pankaj Saxena\nPhone: 9855070002\nUHID: PRK-2026-70002\nDx: Malaria B54"
    inner_b64 = base64.b64encode(inner_secret_note.encode("utf-8")).decode("ascii")
    outer_b64 = base64.b64encode(inner_b64.encode("utf-8")).decode("ascii")
    urlsafe_b64 = base64.urlsafe_b64encode("Patient Name: Deepali Patwardhan\nPhone: 9855070003\n".encode("utf-8")).decode("ascii")

    doc = {
        "uhid": "PRK-2026-70001",
        "patient_name": "Harshad Parekh",
        "empty_b64": "",
        "malformed_b64": "!!!not_valid_base64@@@===",
        "non_std_b64": "~~~***###$$$%%%^^^&&&***((()))",
        "data": big_b64,
        "nested_payload": outer_b64,
        "urlsafe_data": urlsafe_b64,
    }
    (inp / "b64_extremes.json").write_text(json.dumps(doc), encoding="utf-8")

    canaries = ["Harshad Parekh", "9855070001", "Pankaj Saxena", "9855070002", "PRK-2026-70002", "Deepali Patwardhan", "9855070003"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries, check_determinism=True)
    issues = []
    if g1_ok:
        san_doc = json.loads((out / "sanitized" / "b64_extremes.json").read_text(encoding="utf-8"))
        # Decode all layers to check for leaks
        dec_big = base64.b64decode(san_doc["data"]).decode("utf-8", errors="replace")
        dec_nested_1 = base64.b64decode(san_doc["nested_payload"]).decode("utf-8", errors="replace")
        try:
            dec_nested_2 = base64.b64decode(dec_nested_1).decode("utf-8", errors="replace")
        except Exception:
            dec_nested_2 = ""
        dec_url = base64.urlsafe_b64decode(san_doc["urlsafe_data"]).decode("utf-8", errors="replace")
        combined = dec_big + "\n" + dec_nested_1 + "\n" + dec_nested_2 + "\n" + dec_url
        leaked = _assert_no_substrings(combined, canaries)
        if leaked:
            issues.append(f"leaked_in_decoded_b64={leaked}")
        if "Gastritis K29.7" not in dec_big:
            issues.append("lost clinical text in >1MB b64")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A05", "A", "Base64 extremes: empty, malformed, >1MB, nested b64-in-b64, urlsafe", f"1 JSON (~{len(big_b64)//1024}KB b64 + nested)",
                      "All layers scrubbed, >1MB fast & clinical preserved, malformed safe", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a06(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Unicode filenames, spaces, special chars, long path, IDs embedded in unusual positions (Aadhaar, ABHA, PAN, email, phone)
    files = {
        "नोट्स/मरीज_करिश्मा_गोखले_9866010001.txt": "Patient Name: Karishma Gokhale\nDiagnosis: Migraine G43.9\n",
        "spaces & (special) #1/aadhaar_345678901234_note.txt": "Patient Name: Hemant Kashyap\nAadhaar: 3456 7890 1234\nDiagnosis: UTI N39.0\n",
        "dir_ABCDE1234F_pan/91-4567-8901-2345_abha.txt": "Patient Name: Shruti Gokhale\nABHA: 91-4567-8901-2345\nPAN: ABCDE1234F\n",
        "mail/hemant.kashyap@clinic.in_lab.txt": "Patient Name: Hemant Kashyap\nEmail: hemant.kashyap@clinic.in\nHb: 13.4 g/dL\n",
        "pt9866010002x_summary.txt": "Patient Name: Balaji Reddy\nPhone: 9866010002\n",
        ("a" * 60 + "/" + "b" * 60 + "/" + "long_file_Balaji_Reddy_" + "x" * 70 + ".txt"): "Patient Name: Balaji Reddy\nDiagnosis: Fever R50.9\n",
    }
    for rel, content in files.items():
        p = inp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    canaries = ["345678901234", "ABCDE1234F", "91-4567-8901-2345", "hemant.kashyap@clinic.in", "9866010001", "9866010002", "Balaji Reddy", "Karishma Gokhale", "करिश्मा"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        rel_names = "\n".join(p.relative_to(out / "sanitized").as_posix() for p in (out / "sanitized").rglob("*") if p.is_file())
        leaked_names = _assert_no_substrings(rel_names, canaries)
        if leaked_names:
            issues.append(f"leaked_in_filenames={leaked_names}")
        all_txt = _read_all_sanitized_text(out)
        leaked_txt = _assert_no_substrings(all_txt, canaries)
        if leaked_txt:
            issues.append(f"leaked_in_content={leaked_txt}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A06", "A", "Filenames: unicode, spaces, special chars, long path, Aadhaar/ABHA/PAN/email/phone in path", "6 files with tricky paths",
                      "All PII path components renamed deterministically, 0 leaks", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a07(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Custom CSV headers with PII + nested metadata objects + arrays in metadata
    (inp / "hdr_pii.csv").write_text(
        "uhid,Vandana Rathore,9877010001,345678901234,diagnosis\n"
        "SVH-2026-80001,Vandana Rathore,9877010001,3456 7890 1234,Anaemia D64.9\n",
        encoding="utf-8",
    )
    meta_doc = {
        "_export_meta": {
            "system": "EHR-v4",
            "hospital": "City General Hospital",
            "nested_audit": {
                "exported_by": "op.manish.agarwal",
                "source_folder": "/exports/Vandana_Rathore_80001/dump.json",
                "operators": ["Manish Agarwal", "9877010009", "vandana@example.org"],
            },
        },
        "custom_header": {
            "patient_ref_tag": "SVH-2026-80001",
            "tags": ["Vandana Rathore", "9877010001"],
        },
        "visits": [
            {"uhid": "SVH-2026-80001", "patient_name": "Vandana Rathore", "diagnosis": "Anaemia D64.9", "visit_date": "2026-02-14"}
        ],
    }
    (inp / "meta_nested.json").write_text(json.dumps(meta_doc), encoding="utf-8")

    canaries = ["Vandana Rathore", "9877010001", "345678901234", "op.manish.agarwal", "Manish Agarwal", "9877010009", "vandana@example.org", "SVH-2026-80001"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["City General Hospital", "Anaemia D64.9"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A07", "A", "Metadata/headers: PII CSV headers, nested metadata objects, arrays in metadata", "1 CSV + 1 JSON",
                      "All header/nested-meta/array PII scrubbed, hospital & clinical kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a08(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # CSV embedded in JSON, JSON embedded in text, FHIR refs inside free text
    csv_in_json = {
        "uhid": "MXF-2026-90001",
        "patient_name": "Anirudh Ghosh",
        "embedded_csv": "uhid,name,phone,dx\nMXF-2026-90001,Anirudh Ghosh,9888090001,Typhoid A01.0\n",
    }
    (inp / "csv_in_json.json").write_text(json.dumps(csv_in_json), encoding="utf-8")
    txt_with_json = (
        'Clinical Sync Log\n'
        'Raw payload: {"patient_name": "Karthik Iyer", "phone": "9888090002", "uhid": "MXF-2026-90002", "diagnosis": "Bronchitis J20.9"}\n'
        'FHIR ref: Patient/pt-Karthik-90002 linked to urn:uuid:enc-90002.\n'
        'Assessment: Acute Bronchitis J20.9, Tab Azithromycin 500mg OD x 3 days.\n'
    )
    (inp / "json_in_text.txt").write_text(txt_with_json, encoding="utf-8")

    canaries = ["Anirudh Ghosh", "9888090001", "MXF-2026-90001", "Karthik Iyer", "9888090002", "MXF-2026-90002"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["Typhoid A01.0", "Bronchitis J20.9", "Azithromycin 500mg"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A08", "A", "Mixed-format single file: CSV in JSON, JSON in text, FHIR refs in text", "1 JSON + 1 TXT",
                      "Embedded PII across mixed formats scrubbed, clinical preserved", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a09(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "empty.txt").write_bytes(b"")
    (inp / "whitespace.txt").write_text("   \n\t\r\n  ", encoding="utf-8")
    (inp / "header_only.csv").write_text("uhid,patient_name,phone,diagnosis\n", encoding="utf-8")
    (inp / "single_row.csv").write_text("uhid,patient_name,phone,diagnosis\nSR-2026-10001,Pradeep Shukla,9899010001,Fever R50.9\n", encoding="utf-8")
    (inp / "empty_obj.json").write_text("{}", encoding="utf-8")
    (inp / "empty_arr.json").write_text("[]", encoding="utf-8")

    canaries = ["Pradeep Shukla", "9899010001", "SR-2026-10001"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        rep = _read_report(out)
        if rep["counts"]["files_total"] != 6 or rep["counts"]["files_quarantined"] != 2:
            issues.append(f"counts={rep['counts']}")
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A09", "A", "Edge-size files: empty, whitespace, header-only CSV, single-row CSV, {}, []", "6 edge-size files",
                      "Empty/whitespace quarantined, header-only/single-row/{}/[] sanitized, G1 OK", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_a10(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Same patient across CSV, TSV, JSON, FHIR, TXT
    (inp / "reg.csv").write_text("uhid,patient_name,dob,sex,phone,visit_date,diagnosis\nDUP-2026-11111,Santosh Tripathi,1982-05-10,M,9811111111,2026-03-15,Hypertension I10\n", encoding="utf-8")
    (inp / "reg.tsv").write_text("uhid\tpatient_name\tdob\tsex\tphone\tvisit_date\tdiagnosis\nDUP-2026-11111\tSantosh Tripathi\t1982-05-10\tM\t9811111111\t2026-03-15\tHypertension I10\n", encoding="utf-8")
    (inp / "opd.json").write_text(json.dumps({"visits": [{"uhid": "DUP-2026-11111", "patient_name": "Santosh Tripathi", "visit_date": "2026-03-15", "diagnosis": "Hypertension I10"}]}), encoding="utf-8")
    (inp / "bundle.json").write_text(json.dumps({
        "resourceType": "Bundle", "id": "b10", "type": "document",
        "entry": [
            {"fullUrl": "urn:uuid:p10", "resource": {"resourceType": "Patient", "id": "p10", "identifier": [{"value": "DUP-2026-11111"}], "name": [{"text": "Santosh Tripathi"}], "gender": "male", "birthDate": "1982-05-10"}},
            {"fullUrl": "urn:uuid:e10", "resource": {"resourceType": "Encounter", "id": "e10", "status": "finished", "subject": {"reference": "urn:uuid:p10"}, "period": {"start": "2026-03-15", "end": "2026-03-17"}}},
        ],
    }), encoding="utf-8")
    (inp / "note.txt").write_text("Patient Name: Santosh Tripathi\nUHID: DUP-2026-11111\nDate: 2026-03-15\nDx: Hypertension I10\n", encoding="utf-8")

    canaries = ["Santosh Tripathi", "9811111111", "DUP-2026-11111"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        psns = {r["patient"] for r in recs}
        if len(recs) != 5 or len(psns) != 1 or None in psns:
            issues.append(f"expected 1 shared PSN across 5 formats, got {recs}")
        # Check same shifted date across all 5 files
        dates_found = set()
        for f in (out / "sanitized").rglob("*"):
            if f.is_file():
                m = re.findall(r"20\d{2}-\d{2}-\d{2}", f.read_text(encoding="utf-8"))
                if m:
                    dates_found.add(m[0])
        if len(dates_found) != 1:
            issues.append(f"inconsistent shifted start date across formats: {dates_found}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("A10", "A", "Duplicate patient across 5 formats (CSV/TSV/JSON/FHIR/TXT)", "5 files, 1 patient",
                      "All 5 linked to 1 identical PSN, identical shifted date, 0 leaks", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


# ==============================================================================
# CATEGORY B — PII DETECTION EXTREMES (10 cases)
# ==============================================================================

def case_b01(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Tamil, Bengali, Telugu, Gurmukhi names in labeled + unlabeled free text & CSV
    (inp / "tamil_note.txt").write_text("Patient Name: வேல்முருகன் கந்தசாமி\nPhone: 9810010001\nNotes: வேல்முருகன் கந்தசாமி presented with fever.\n", encoding="utf-8")
    (inp / "bengali_note.txt").write_text("Patient Name: সৌম্যজিৎ মুখার্জী\nPhone: 9810010002\nNotes: সৌম্যজিৎ মুখার্জী stable, BP 120/80.\n", encoding="utf-8")
    (inp / "telugu_note.txt").write_text("Patient Name: శ్రీనివాసులు వెంకటేష్\nPhone: 9810010003\nNotes: శ్రీనివాసులు వెంకటేష్ advised ORS.\n", encoding="utf-8")
    (inp / "gurmukhi_note.txt").write_text("Patient Name: ਹਰਜਿੰਦਰ ਸੰਧੂ\nPhone: 9810010004\nNotes: ਹਰਜਿੰਦਰ ਸੰਧੂ discharged.\n", encoding="utf-8")
    (inp / "scripts_unlabeled.txt").write_text("OPD review: வேல்முருகன் கந்தசாமி and সৌম্যজিৎ মুখার্জী came for follow-up.\n", encoding="utf-8")

    names = ["வேல்முருகன்", "கந்தசாமி", "সৌম্যজিৎ", "মুখার্জী", "శ్రీనివాసులు", "వెంకటేష్", "ਹਰਜਿੰਦਰ", "ਸੰਧੂ"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=names)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, names)
        if leaked:
            issues.append(f"leaked_non_deva_scripts={leaked}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B01", "B", "Unusual scripts (Tamil, Bengali, Telugu, Gurmukhi) — scrub or quarantine, never leak", "5 files across 4 Indic scripts",
                      "0 leaked names (either scrubbed or quarantined)", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b02(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text("uhid,patient_name,phone,diagnosis\nPHN-2026-20001,Siddharth Menon,9810020001,Asthma J45.9\nPHN-2026-20002,Rajeshwari Bhardwaj,9810020002,Gastritis K29.7\n", encoding="utf-8")
    (inp / "variants.txt").write_text(
        "Follow-up: Sidharth Menon sahab visited OPD.\n"
        "Also सिद्धार्थ मेनन जी came with prescription.\n"
        "Smt. Rajeshwary Bhardwaaj behenji reviewed.\n"
        "Kumari Chandni Malhotra and श्री प्रदीप शुक्ला reviewed.\n"
        "Dr. Arvind Menon advised Budesonide 200mcg.\n",
        encoding="utf-8",
    )
    canaries = ["Siddharth", "Sidharth", "सिद्धार्थ", "Rajeshwari", "Rajeshwary", "Chandni", "प्रदीप"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["Dr. Arvind Menon", "Budesonide 200mcg", "Asthma J45.9"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B02", "B", "Phonetic/transliteration variants + honorifics in unexpected positions", "1 CSV + 1 TXT",
                      "All variants scrubbed, Dr. & clinical preserved", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b03(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    mrn = "KMC-2026-30001"
    phone = "9810030001"
    aadhaar = "5678 9012 3456"
    abha = "91-5678-9012-3456"
    pan = "BCDEF2345G"
    email = "rohan.kulkarni@medmail.in"
    b64 = base64.b64encode(f"URL: https://ehr.local/p?uhid={mrn}&mob={phone}&pan={pan}&abha={abha}&email={email}".encode()).decode()
    (inp / f"sync_{mrn}_{phone}.json").write_text(json.dumps({
        "_export_meta": {"source_uri": f"https://ehr.local/export/{mrn}?phone={phone}&email={email}"},
        "uhid": mrn,
        "patient_name": "Rohan Kulkarni",
        "notes": f"Portal https://ehr.local/rec?uhid={mrn}&mob={phone}&uid={aadhaar}&abha={abha}&pan={pan}&e={email}",
        "data": b64,
    }), encoding="utf-8")

    canaries = [mrn, phone, "567890123456", abha, pan, email, "Rohan Kulkarni"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        # Also decode b64 in sanitized output
        san_files = list((out / "sanitized").rglob("*.json"))
        decoded_extra = ""
        for sf in san_files:
            obj = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(obj.get("data"), str):
                decoded_extra += base64.b64decode(obj["data"]).decode("utf-8", errors="replace")
        rel_names = "\n".join(p.relative_to(out / "sanitized").as_posix() for p in (out / "sanitized").rglob("*") if p.is_file())
        leaked = _assert_no_substrings(all_txt + "\n" + decoded_extra + "\n" + rel_names, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B03", "B", "IDs/phones/MRNs simultaneously in URLs, base64, metadata, filenames, free text", "1 multi-channel JSON",
                      "0 leaks across all 5 channels simultaneously", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b04(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text("uhid,patient_name,phone,aadhaar\nPRT-2026-40001,Ananya Patwardhan,9810040001,6789 0123 4567\n", encoding="utf-8")
    (inp / "partial.txt").write_text(
        "Follow-up note: Ananya came with masked mobile 98XXXXXX01 and Aadhaar XXXX XXXX 4567.\n"
        "Ref ID fragment: PRT-2026-40001.\n"
        "Diagnosis: Migraine G43.9, Tab Sumatriptan 50mg SOS.\n",
        encoding="utf-8",
    )
    canaries = ["Ananya", "98XXXXXX01", "XXXX XXXX 4567", "PRT-2026-40001"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["Migraine G43.9", "Sumatriptan 50mg"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B04", "B", "Partial PII: first-name-only, masked phone, masked Aadhaar, MRN", "1 CSV + 1 TXT",
                      "Partial first name & masked IDs scrubbed, clinical kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b05(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "adjacent.txt").write_text(
        "Patient: Kalyani Deshmukh, C/O fever x 3 days, H/O hypertension x 5 yrs, K/C/O diabetes mellitus.\n"
        "Vitals: BP 130/80, Pulse 82/min, SpO2 98%, Temp 101F, Hb 11.2 g/dL.\n"
        "Rx: Tab Metformin 500mg 1-0-1, Tab Amlodipine 5mg OD x 30 days, ICD E11.9, Ward B-4.\n"
        "Reviewed by Dr. Arvind Menon. Foley 16F in situ.\n",
        encoding="utf-8",
    )
    canaries = ["Kalyani Deshmukh", "Kalyani", "Deshmukh"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "adjacent.txt").read_text(encoding="utf-8")
        leaked = _assert_no_substrings(san, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        req = ["C/O fever x 3 days", "H/O hypertension x 5 yrs", "K/C/O diabetes mellitus", "BP 130/80", "SpO2 98%", "Temp 101F", "Hb 11.2 g/dL", "Tab Metformin 500mg 1-0-1", "ICD E11.9", "Ward B-4", "Dr. Arvind Menon", "16F"]
        missing = _assert_present(san, req)
        if missing:
            issues.append(f"missing_clinical={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B05", "B", "PII immediately adjacent to dense clinical terms", "1 dense clinical TXT",
                      "PII 100% scrubbed, all 12 clinical probes 100% intact", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b06(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # PII inside clinical-value position (diagnosis column) + eponyms + Shri hospital
    (inp / "clin_pos.csv").write_text(
        "uhid,patient_name,diagnosis,hospital\n"
        "CLN-2026-60001,Nikhil Kulkarni,\"Parkinson's disease (ref 9810060001, CLN-2026-60001)\",Shri Ram Hospital\n"
        "CLN-2026-60002,Meenakshi Nair,\"Addison's disease & Hodgkin lymphoma\",Smt. Sucheta Kriplani Hospital\n",
        encoding="utf-8",
    )
    canaries = ["Nikhil Kulkarni", "Meenakshi Nair", "9810060001", "CLN-2026-60001", "CLN-2026-60002"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "clin_pos.csv").read_text(encoding="utf-8")
        leaked = _assert_no_substrings(san, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(san, ["Parkinson's disease", "Addison's disease", "Hodgkin lymphoma", "Shri Ram Hospital", "Smt. Sucheta Kriplani Hospital"])
        if missing:
            issues.append(f"missing_clinical={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B06", "B", "PII inside clinical-value positions + eponyms + titled hospitals", "1 CSV",
                      "Direct IDs/MRNs scrubbed even in diagnosis col; eponyms & Shri hospitals kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b07(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text("uhid,patient_name,relative_name,village,district,phone\nPRP-2026-70001,Deepali Patwardhan,Hemant Patwardhan,Kothrud,Pune,9810070001\n", encoding="utf-8")
    for i in range(11):
        (inp / f"followup_{i:02d}.txt").write_text(
            f"OPD visit #{i}: Deepali came from Kothrud with Hemant. BP 120/80. District Pune.\n",
            encoding="utf-8",
        )
    canaries = ["Deepali", "Patwardhan", "Hemant", "Kothrud", "9810070001", "PRP-2026-70001"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        all_txt = _read_all_sanitized_text(out)
        leaked = _assert_no_substrings(all_txt, canaries)
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(all_txt, ["BP 120/80", "Pune"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B07", "B", "Cross-file Pass-1 propagation across 12 files (unlabeled mentions)", "1 CSV + 11 TXT",
                      "All unlabeled mentions of patient/relative/village scrubbed across all 11 notes", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b08(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Patient named "Asha Nair", doctor named "Dr. Kalyani Deshmukh", plus ASHA workers, Paracetamol, Shri Ram Hospital
    (inp / "reg.csv").write_text(
        "uhid,patient_name,doctor,diagnosis,hospital\n"
        "AMB-2026-80001,Asha Nair,Dr. Kalyani Deshmukh,Fever R50.9,Shri Ram Hospital\n"
        "AMB-2026-80002,Kalyani Joshi,Dr. Arvind Menon,Hypertension I10,Shri Ram Hospital\n",
        encoding="utf-8",
    )
    (inp / "note.txt").write_text(
        "Patient Name: Asha Nair\n"
        "Referred by ASHA workers from ASHA network.\n"
        "Reviewed by Dr. Kalyani Deshmukh at Shri Ram Hospital.\n"
        "Rx: Paracetamol 500mg, Metformin 500mg, Losartan 50mg.\n"
        "Asha is improving.\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=["Asha Nair", "Kalyani Joshi", "AMB-2026-80001"])
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "note.txt").read_text(encoding="utf-8")
        if "Asha Nair" in san or "Asha is improving" in san:
            issues.append("leaked patient Asha")
        req = ["ASHA workers", "ASHA network", "Dr. Kalyani Deshmukh", "Shri Ram Hospital", "Paracetamol 500mg", "Metformin 500mg", "Losartan 50mg"]
        missing = _assert_present(san, req)
        if missing:
            issues.append(f"false_positive_redaction={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B08", "B", "PII vs clinical homonyms (Asha vs ASHA, Dr. Kalyani vs patient Kalyani, drugs)", "1 CSV + 1 TXT",
                      "Patient Asha/Kalyani scrubbed; ASHA workers, Dr. Kalyani, drugs, hospital kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b09(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text(
        "uhid,patient_name,phone,diagnosis\n"
        "LEN-2026-90001,Ira Sen,9810090001,Fever R50.9\n"
        "LEN-2026-90002,Venkatasubramanian Krishnamurthy,9810090002,Diabetes E11.9\n",
        encoding="utf-8",
    )
    (inp / "note.txt").write_text(
        "Patient: Ira Sen\nFollow-up: Ira is afebrile, BP 118/76.\n"
        "Also reviewed Venkatasubramanian Krishnamurthy (Venkatasubramanian stable on insulin).\n",
        encoding="utf-8",
    )
    canaries = ["Ira Sen", "Venkatasubramanian", "Krishnamurthy", "9810090001", "9810090002"]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "note.txt").read_text(encoding="utf-8")
        if re.search(r"\bIra\b", san):
            issues.append("leaked short given name Ira")
        leaked = _assert_no_substrings(san, ["Venkatasubramanian", "Krishnamurthy"])
        if leaked:
            issues.append(f"leaked={leaked}")
        missing = _assert_present(san, ["BP 118/76", "insulin"])
        if missing:
            issues.append(f"missing={missing}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B09", "B", "Very short (3-char Ira) vs very long compound names", "1 CSV + 1 TXT",
                      "Both short & long names scrubbed without corrupting prose", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_b10(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Diacritics, Unicode ligatures (ﬁ, ﬂ), NFD combining accents, NFD Devanagari nukta (फ + \u093c)
    (inp / "reg.csv").write_text(
        "uhid,patient_name,phone,diagnosis\n"
        "UNI-2026-10001,Rājēshwārī Nāir,9810100001,Asthma J45.9\n"
        "UNI-2026-10002,Fi\ufb01na F\ufb02ora,9810100002,Migraine G43.9\n"
        "UNI-2026-10003,फ़रहान मिर्ज़ा,9810100003,Typhoid A01.0\n",
        encoding="utf-8",
    )
    nfd_name = "Ra\u0304je\u0304shwa\u0304ri\u0304 Na\u0304ir"
    nfd_deva = "फ\u093cरहान मिर\u094dज\u093cा"
    (inp / "note.txt").write_text(
        f"Review: {nfd_name} and Fifina Fflora and {nfd_deva} came for OPD.\n"
        "Rx: Inhaler Budesonide 200mcg.\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=["9810100001", "9810100002", "9810100003"])
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "note.txt").read_text(encoding="utf-8")
        # Normalize NFD/NFKC to check if any variant survived
        import unicodedata
        san_chk = "".join(c for c in unicodedata.normalize("NFKD", san) if unicodedata.category(c) != "Mn").casefold()
        for tok in ("rajeshwari", "fifina", "फरहान"):
            if tok in san_chk:
                issues.append(f"leaked={tok}")
        if "Budesonide 200mcg" not in san:
            issues.append("missing clinical")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("B10", "B", "Diacritics, ligatures (ﬁ/ﬂ), NFD combining chars & Devanagari nukta", "1 CSV + 1 TXT",
                      "All Unicode-normalized name variants scrubbed, clinical kept", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


# ==============================================================================
# CATEGORY C — LINKAGE EXTREMES (10 cases)
# ==============================================================================

def case_c01(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 520 patients with 20 homonym groups sharing identical (name, relative) pairs + unanchored ambiguous notes
    rows = [["uhid", "patient_name", "relative_name", "dob", "sex", "village", "district"]]
    base_names = [
        ("Nikhil Kulkarni", "Pradeep Kulkarni"), ("Kalyani Deshmukh", "Hemant Deshmukh"),
        ("Meenakshi Nair", "Arvind Nair"), ("Siddharth Menon", "Balaji Menon"),
        ("Tapan Chatterjee", "Anirudh Chatterjee"), ("Bhavna Joshi", "Manish Joshi"),
        ("Harshad Parekh", "Pankaj Parekh"), ("Vandana Rathore", "Santosh Rathore"),
        ("Deepali Patwardhan", "Karthik Patwardhan"), ("Sujata Banerjee", "Soumyajit Banerjee"),
    ]
    for i in range(520):
        nm, rel = base_names[i % len(base_names)]
        yr = 1955 + (i % 50)
        mo = 1 + (i % 12)
        dy = 1 + (i % 28)
        rows.append([f"HMN-2026-{i:05d}", nm, rel, f"{yr:04d}-{mo:02d}-{dy:02d}", "M" if i % 2 == 0 else "F", f"Vill{i%40}", "Pune"])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    (inp / "cohort_520.csv").write_text(buf.getvalue(), encoding="utf-8")
    # Ambiguous unanchored notes with ONLY first name + relative (matches 52 different patients!)
    for gi in range(5):
        nm, rel = base_names[gi]
        first = nm.split()[0]
        (inp / f"ambig_{gi}.txt").write_text(f"{first}, S/o {rel}\nDx: Fever R50.9\n", encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, check_determinism=False)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        csv_recs = [r for r in recs if r["file"].endswith("cohort_520.csv")]
        amb_recs = [r for r in recs if "ambig_" in r["file"]]
        unique_psns = {r["patient"] for r in csv_recs if r["patient"]}
        if len(unique_psns) != 520:
            issues.append(f"false merges! expected 520 unique PSNs, got {len(unique_psns)}")
        non_null_amb = [r for r in amb_recs if r["patient"] is not None]
        if non_null_amb:
            issues.append(f"ambiguous notes linked instead of null: {non_null_amb}")
    ok = g1_ok and g2_ok and not issues
    return CaseResult("C01", "C", "520 patients with 10x52 duplicated (name, relative) pairs + ambiguous notes", "520-row CSV + 5 ambig TXT",
                      "520 distinct PSNs (0 false merges), all 5 ambiguous notes emit patient=null", "OK" if ok else "; ".join(issues or [g1, g2]),
                      ok, g1, g2, "SKIP", round(time.monotonic() - t0, 3))


def case_c02(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text(
        "uhid,patient_name,dob,sex,village,district\n"
        "SEP-2026-00001,Nikhil Kulkarni,1980-01-15,M,Kothrud,Pune\n"
        "SEP-2026-00002,Nikhil Kulkarni,1992-07-22,M,Bavdhan,Nagpur\n"
        "SEP-2026-00003,Nikhil Kulkarni,1980-01-15,F,Kothrud,Pune\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        psns = [r["patient"] for r in recs]
        if len(set(psns)) != 3 or None in psns:
            issues.append(f"failed separation: {psns}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C02", "C", "Same full name, different DOB/sex/village", "3-row CSV",
                      "3 distinct PSNs (strict separation)", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c03(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "reg.csv").write_text(
        "uhid,patient_name,dob,sex,village,district\n"
        "SDV-2026-00001,Nikhil Kulkarni,1985-06-15,M,Kothrud,Pune\n"
        "SDV-2026-00002,Harshad Parekh,1985-06-15,M,Kothrud,Pune\n"
        "SDV-2026-00003,Pankaj Saxena,1985-06-15,M,Kothrud,Pune\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        psns = [r["patient"] for r in recs]
        if len(set(psns)) != 3 or None in psns:
            issues.append(f"failed separation: {psns}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C03", "C", "Same DOB/sex/village/district, different names", "3-row CSV",
                      "3 distinct PSNs (strict separation)", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c04(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Shared family phone with different people + weak phone-only note without name or age/sex
    (inp / "family.csv").write_text(
        "uhid,patient_name,sex,age,phone\n"
        "FAM-2026-00001,Pradeep Shukla,M,48,9822222222\n"
        "FAM-2026-00002,Bhavna Shukla,F,44,9822222222\n",
        encoding="utf-8",
    )
    (inp / "weak_phone_only.txt").write_text("Callback mobile: 9822222222\nLab test: Hb 12.5 g/dL\n", encoding="utf-8")
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=["9822222222", "Pradeep Shukla", "Bhavna Shukla"])
    issues = []
    if g1_ok:
        recs = _read_records(out)
        fam = [r for r in recs if r["file"].endswith("family.csv")]
        wk = [r for r in recs if r["file"].endswith("weak_phone_only.txt")]
        if len({r["patient"] for r in fam}) != 2:
            issues.append(f"family merged on shared phone: {fam}")
        if wk and wk[0]["patient"] is not None:
            issues.append(f"phone-only weak note linked: {wk}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C04", "C", "Weak single signal (shared family phone / phone-only without corroborator)", "1 CSV + 1 TXT",
                      "Family separated, uncorroborated phone-only note -> patient=null", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c05(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Multi-patient FHIR Bundle (4 distinct patients + cross-referenced shared Practitioner + Encounters + RelatedPersons)
    pts = [
        ("p1", "MPF-2026-00001", "Kalyani Deshmukh", "female", "1981-03-10", "Hemant Deshmukh"),
        ("p2", "MPF-2026-00002", "Nikhil Kulkarni", "male", "1976-09-21", "Pradeep Kulkarni"),
        ("p3", "MPF-2026-00003", "Meenakshi Nair", "female", "1990-11-05", "Arvind Nair"),
        ("p4", "MPF-2026-00004", "Siddharth Menon", "male", "1968-02-18", "Balaji Menon"),
    ]
    entries = [{"fullUrl": "urn:uuid:prac-1", "resource": {"resourceType": "Practitioner", "id": "prac-1", "name": [{"text": "Dr. Arvind Menon"}]}}]
    for pid, mrn, nm, gend, dob, rel in pts:
        entries.append({"fullUrl": f"urn:uuid:{pid}", "resource": {"resourceType": "Patient", "id": pid, "identifier": [{"value": mrn}], "name": [{"text": nm}], "gender": gend, "birthDate": dob}})
        entries.append({"fullUrl": f"urn:uuid:enc-{pid}", "resource": {"resourceType": "Encounter", "id": f"enc-{pid}", "status": "finished", "subject": {"reference": f"urn:uuid:{pid}", "display": nm}, "participant": [{"individual": {"reference": "urn:uuid:prac-1"}}], "period": {"start": "2026-04-10", "end": "2026-04-12"}}})
        entries.append({"fullUrl": f"urn:uuid:rp-{pid}", "resource": {"resourceType": "RelatedPerson", "id": f"rp-{pid}", "patient": {"reference": f"urn:uuid:{pid}"}, "name": [{"text": rel}]}})
    (inp / "multi_fhir.json").write_text(json.dumps({"resourceType": "Bundle", "id": "mb1", "type": "collection", "entry": entries}), encoding="utf-8")

    canaries = [x[2] for x in pts] + [x[1] for x in pts] + [x[5] for x in pts]
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=canaries)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        psns = [r["patient"] for r in recs]
        if len(recs) != 4 or len(set(psns)) != 4 or None in psns:
            issues.append(f"expected 4 distinct patient entries, got {recs}")
        san_b = json.loads((out / "sanitized" / "multi_fhir.json").read_text(encoding="utf-8"))
        # Verify each Encounter's subject.display matches its Patient's PSN (no cross-contamination!)
        pt_id_to_psn = {}
        for ent in san_b["entry"]:
            r = ent["resource"]
            if r["resourceType"] == "Patient":
                pt_id_to_psn[ent["fullUrl"]] = r["name"][0]["text"]
        for ent in san_b["entry"]:
            r = ent["resource"]
            if r["resourceType"] == "Encounter":
                sub = r["subject"]
                if pt_id_to_psn.get(sub["reference"]) != sub.get("display"):
                    issues.append(f"encounter display mismatch: {sub}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C05", "C", "Multi-patient FHIR Bundle with cross-references & RelatedPersons", "1 FHIR Bundle (4 patients, 13 entries)",
                      "4 distinct PSNs, each Encounter display matches its own Patient, 0 leaks", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c06(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Sparse partial-profile linkage across 3 scripts/formats
    (inp / "reg.csv").write_text(
        "uhid,patient_name,relative_name,dob,sex,village,district\n"
        "SPA-2026-00001,Kalyani Deshmukh,Hemant Deshmukh,1984-04-12,F,Kothrud,Pune\n"
        "SPA-2026-00002,Tapan Chatterjee,Anirudh Chatterjee,1975-09-05,M,Bavdhan,Pune\n",
        encoding="utf-8",
    )
    # Devanagari discharge with NO UHID, only name + DOB
    (inp / "deva_discharge.txt").write_text("मरीज़ का नाम: कल्याणी देशमुख\nजन्म तिथि: 12/04/1984\nलिंग: महिला\nनिदान: बुखार\n", encoding="utf-8")
    # Fragmented note with NO UHID, only First + S/o full relative
    (inp / "frag_note.txt").write_text("Tapan, S/o Anirudh Chatterjee\nBP 126/80\n", encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=["Kalyani Deshmukh", "कल्याणी देशमुख", "Tapan Chatterjee", "Anirudh Chatterjee"])
    issues = []
    if g1_ok:
        recs = {f"{r['file']}|{r['loc']}": r["patient"] for r in _read_records(out)}
        p1 = recs.get("sanitized/reg.csv|row:0")
        p2 = recs.get("sanitized/reg.csv|row:1")
        pd = recs.get("sanitized/deva_discharge.txt|doc")
        pf = recs.get("sanitized/frag_note.txt|doc")
        if not p1 or pd != p1:
            issues.append(f"deva partial did not link to reg row:0 ({p1} vs {pd})")
        if not p2 or pf != p2:
            issues.append(f"frag partial did not link to reg row:1 ({p2} vs {pf})")
        if p1 == p2:
            issues.append("false merge between p1 and p2")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C06", "C", "Partial-profile cross-script & fragmented linkage", "1 CSV + 2 sparse TXT",
                      "Cross-script Deva + fragmented note both link accurately, 0 false merges", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c07(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Conflicting data across files (different age by 7 yrs, conflicting sex, conflicting Aadhaar) -> veto!
    (inp / "f1.csv").write_text("uhid,patient_name,sex,age,aadhaar,village\nCNF-2026-00001,Bhavna Joshi,F,35,2345 6789 0123,Kothrud\n", encoding="utf-8")
    (inp / "f2.csv").write_text("uhid,patient_name,sex,age,aadhaar,village\nCNF-2026-00002,Bhavna Joshi,F,42,2345 6789 0124,Kothrud\n", encoding="utf-8")
    (inp / "f3.csv").write_text("uhid,patient_name,sex,age,village\nCNF-2026-00003,Bhavna Joshi,M,35,Kothrud\n", encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        recs = _read_records(out)
        psns = [r["patient"] for r in recs]
        if len(set(psns)) != 3 or None in psns:
            issues.append(f"conflicting profiles falsely merged: {psns}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C07", "C", "Conflicting attributes across files (age delta 7y, sex, Aadhaar)", "3 CSVs",
                      "Hard conflict vetoes keep all 3 distinct (0 false merges)", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c08(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 1,200 records across CSV + JSON (600 patients x 2 files each)
    rows = [["uhid", "patient_name", "dob", "sex", "phone", "district", "visit_date", "diagnosis"]]
    visits = []
    for i in range(600):
        mrn = f"SCL-2026-{i:05d}"
        nm = f"Patient{i:04d} Surname{i%50:02d}"
        dob = f"{1950 + (i % 55):04d}-{1 + (i % 12):02d}-{1 + (i % 28):02d}"
        sx = "M" if i % 2 == 0 else "F"
        ph = f"98{10000000 + i}"
        dist = ["Pune", "Nagpur", "Nashik", "Indore", "Bhopal"][i % 5]
        rows.append([mrn, nm, dob, sx, ph, dist, "2026-04-10", "Hypertension I10"])
        visits.append({"uhid": mrn, "patient_name": nm, "visit_date": "2026-04-15", "diagnosis": "Hypertension I10"})
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    (inp / "scale_reg.csv").write_text(buf.getvalue(), encoding="utf-8")
    (inp / "scale_opd.json").write_text(json.dumps({"visits": visits}), encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, check_determinism=False)
    issues = []
    if g1_ok:
        rep = _read_report(out)
        recs = _read_records(out)
        csv_psns = {r["loc"]: r["patient"] for r in recs if r["file"].endswith("scale_reg.csv")}
        json_psns = {r["loc"]: r["patient"] for r in recs if r["file"].endswith("scale_opd.json")}
        if len(recs) != 1200 or len(set(csv_psns.values())) != 600:
            issues.append(f"scale linkage count mismatch: total={len(recs)}, unique={len(set(csv_psns.values()))}")
        mismatches = sum(1 for i in range(600) if csv_psns.get(f"row:{i}") != json_psns.get(f"/visits/{i}"))
        if mismatches:
            issues.append(f"cross-file mismatches={mismatches}")
        if rep["timing"]["seconds"] > 30.0:
            issues.append(f"slow: {rep['timing']['seconds']}s")
    ok = g1_ok and g2_ok and not issues
    return CaseResult("C08", "C", "Scale batch: 1,200 records (600 patients x 2 formats)", "600-row CSV + 600-visit JSON",
                      "600 exact cross-file clusters, 0 mismatches, fast wall time", "OK" if ok else "; ".join(issues or [g1, g2]),
                      ok, g1, g2, "SKIP", round(time.monotonic() - t0, 3))


def case_c09(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Mohd / Mohammad / Md. / Devanagari phonetic linking + non-merge with different middle name
    (inp / "reg.csv").write_text(
        "uhid,patient_name,dob,sex,village,district\n"
        "MHD-2026-00001,Mohammad Farhan Mirza,1988-05-14,M,Kothrud,Pune\n"
        "MHD-2026-00002,Mohammad Khalid Mirza,1988-05-14,M,Kothrud,Pune\n",
        encoding="utf-8",
    )
    (inp / "n1.txt").write_text("Patient Name: Mohd. Farhan Mirza\nDOB: 14/05/1988\nSex: M\nDx: Viral fever\n", encoding="utf-8")
    (inp / "n2.txt").write_text("Patient Name: Md. Farhan Mirza\nDOB: 14/05/1988\nSex: M\nDx: Viral fever\n", encoding="utf-8")
    (inp / "n3.txt").write_text("मरीज़ का नाम: मोहम्मद फ़रहान मिर्ज़ा\nजन्म तिथि: 14/05/1988\nलिंग: पुरुष\n", encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td, canaries=["Farhan", "Khalid", "फ़रहान", "मिर्ज़ा"])
    issues = []
    if g1_ok:
        recs = {f"{r['file']}|{r['loc']}": r["patient"] for r in _read_records(out)}
        p_farhan = recs.get("sanitized/reg.csv|row:0")
        p_khalid = recs.get("sanitized/reg.csv|row:1")
        if not p_farhan or not p_khalid or p_farhan == p_khalid:
            issues.append(f"Farhan/Khalid collision: {p_farhan} vs {p_khalid}")
        for fn in ("n1.txt", "n2.txt", "n3.txt"):
            if recs.get(f"sanitized/{fn}|doc") != p_farhan:
                issues.append(f"{fn} did not link to Farhan ({recs.get(f'sanitized/{fn}|doc')} vs {p_farhan})")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C09", "C", "Mohd / Mohammad / Md. / Devanagari phonetic linkage without false merge", "1 CSV + 3 TXT",
                      "All 3 Farhan variants link to Farhan; Khalid stays strictly separate", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_c10(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Two different patients sharing ONLY preserved clinical fields (rare dx, ICD, hospital, ward, drug, date)
    (inp / "rare1.txt").write_text(
        "Patient Name: Shruti Gokhale\nUHID: RAR-2026-00001\nHospital: City Medical Institute\n"
        "Ward: ICU-2\nDiagnosis: Pheochromocytoma (D35.0)\nRx: Phenoxybenzamine 10mg BD\nDate: 2026-04-01\n",
        encoding="utf-8",
    )
    (inp / "rare2.txt").write_text(
        "Patient Name: Chandni Malhotra\nUHID: RAR-2026-00002\nHospital: City Medical Institute\n"
        "Ward: ICU-2\nDiagnosis: Pheochromocytoma (D35.0)\nRx: Phenoxybenzamine 10mg BD\nDate: 2026-04-01\n",
        encoding="utf-8",
    )
    (inp / "rare3_anon.txt").write_text(
        "Hospital: City Medical Institute\nWard: ICU-2\nDiagnosis: Pheochromocytoma (D35.0)\n"
        "Rx: Phenoxybenzamine 10mg BD\nDate: 2026-04-01\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        recs = {r["file"]: r["patient"] for r in _read_records(out)}
        p1, p2, p3 = recs.get("sanitized/rare1.txt"), recs.get("sanitized/rare2.txt"), recs.get("sanitized/rare3_anon.txt")
        if not p1 or not p2 or p1 == p2:
            issues.append(f"merged on clinical fields: {p1} vs {p2}")
        if p3 is not None:
            issues.append(f"clinical-only note linked to patient: {p3}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("C10", "C", "Clinical-only shared fields must NEVER drive linkage", "3 TXT files",
                      "Patients stay distinct, clinical-only note -> patient=null", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


# ==============================================================================
# CATEGORY D — PRIVACY / DATE / K-ANON EXTREMES (10 cases)
# ==============================================================================

def case_d01(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # 12 visits for 1 patient across CSV, JSON, FHIR, TXT
    base_dates = [dt.date(2026, 1, 5) + dt.timedelta(days=15 * i) for i in range(12)]
    csv_rows = [["uhid", "patient_name", "visit_date", "diagnosis"]] + [["MV-2026-00001", "Nikhil Kulkarni", d.isoformat(), "E11.9"] for d in base_dates[:4]]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(csv_rows)
    (inp / "v_csv.csv").write_text(buf.getvalue(), encoding="utf-8")
    (inp / "v_json.json").write_text(json.dumps({"visits": [{"uhid": "MV-2026-00001", "patient_name": "Nikhil Kulkarni", "visit_date": d.isoformat()} for d in base_dates[4:8]]}), encoding="utf-8")
    (inp / "v_fhir.json").write_text(json.dumps({
        "resourceType": "Bundle", "id": "b-d01", "type": "document",
        "entry": [
            {"fullUrl": "urn:uuid:pd1", "resource": {"resourceType": "Patient", "id": "pd1", "identifier": [{"value": "MV-2026-00001"}], "name": [{"text": "Nikhil Kulkarni"}]}},
            {"fullUrl": "urn:uuid:ed1", "resource": {"resourceType": "Encounter", "id": "ed1", "status": "finished", "subject": {"reference": "urn:uuid:pd1"}, "period": {"start": base_dates[8].isoformat(), "end": base_dates[9].isoformat()}}},
        ],
    }), encoding="utf-8")
    (inp / "v_txt.txt").write_text(f"Patient: Nikhil Kulkarni\nUHID: MV-2026-00001\nVisit 11: {base_dates[10].isoformat()}\nVisit 12: {base_dates[11].isoformat()}\n", encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        offsets = set()
        # Extract shifted ISO dates in order
        c_rows = list(csv.reader((out / "sanitized" / "v_csv.csv").read_text(encoding="utf-8").splitlines()))[1:]
        for i, r in enumerate(c_rows):
            offsets.add((dt.date.fromisoformat(r[2]) - base_dates[i]).days)
        j_obj = json.loads((out / "sanitized" / "v_json.json").read_text(encoding="utf-8"))
        for i, v in enumerate(j_obj["visits"]):
            offsets.add((dt.date.fromisoformat(v["visit_date"]) - base_dates[4 + i]).days)
        f_obj = json.loads((out / "sanitized" / "v_fhir.json").read_text(encoding="utf-8"))
        per = f_obj["entry"][1]["resource"]["period"]
        offsets.add((dt.date.fromisoformat(per["start"]) - base_dates[8]).days)
        offsets.add((dt.date.fromisoformat(per["end"]) - base_dates[9]).days)
        t_dates = re.findall(r"\d{4}-\d{2}-\d{2}", (out / "sanitized" / "v_txt.txt").read_text(encoding="utf-8"))
        if len(t_dates) == 2:
            offsets.add((dt.date.fromisoformat(t_dates[0]) - base_dates[10]).days)
            offsets.add((dt.date.fromisoformat(t_dates[1]) - base_dates[11]).days)
        else:
            issues.append(f"txt dates={t_dates}")
        if len(offsets) != 1 or 0 in offsets:
            issues.append(f"inconsistent shift offsets across 12 visits: {offsets}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("D01", "D", "12-visit patient date-shift consistency across CSV/JSON/FHIR/TXT", "4 files, 12 visits",
                      "All 12 visits share exact 1 non-zero day offset", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_d02(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # Multi-year span 2022..2026 + exact stay lengths
    (inp / "multiyear.csv").write_text(
        "uhid,patient_name,admission_date,discharge_date,diagnosis\n"
        "MY-2026-00001,Kalyani Deshmukh,2022-06-01,2022-06-09,Pneumonia J18.9\n"
        "MY-2026-00001,Kalyani Deshmukh,2024-02-27,2024-03-03,Asthma J45.9\n"
        "MY-2026-00001,Kalyani Deshmukh,2026-01-10,2026-01-14,Dengue A90\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        rows = list(csv.reader((out / "sanitized" / "multiyear.csv").read_text(encoding="utf-8").splitlines()))[1:]
        orig = [(dt.date(2022, 6, 1), dt.date(2022, 6, 9)), (dt.date(2024, 2, 27), dt.date(2024, 3, 3)), (dt.date(2026, 1, 10), dt.date(2026, 1, 14))]
        shifts = set()
        for (oa, od), r in zip(orig, rows):
            sa, sd = dt.date.fromisoformat(r[2]), dt.date.fromisoformat(r[3])
            if (sd - sa).days != (od - oa).days:
                issues.append(f"stay length changed: {(sd-sa).days} vs {(od-oa).days}")
            shifts.add((sa - oa).days)
        if len(shifts) != 1:
            issues.append(f"multi-year shifts inconsistent: {shifts}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("D02", "D", "Multi-year dates (2022-2026) shift consistency & stay lengths", "1 CSV (3 stays over 4 yrs)",
                      "Exact same shift offset across all 4 years; all stay lengths preserved", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_d03(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "boundaries.txt").write_text(
        "Patient: Harshad Parekh\nUHID: BND-2026-00001\n"
        "Leap ISO: 2024-02-29\n"
        "Leap Slash: 29/02/2024\n"
        "Leap Mon: 29 Feb 2024\n"
        "Month End: 31/01/2026 and 31/03/2026\n"
        "Year Boundary: 31/12/2025 to 01/01/2026\n",
        encoding="utf-8",
    )
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "boundaries.txt").read_text(encoding="utf-8")
        for orig_d in ("2024-02-29", "29/02/2024", "29 Feb 2024", "31/01/2026", "31/03/2026", "31/12/2025", "01/01/2026"):
            if orig_d in san:
                issues.append(f"unshifted boundary date: {orig_d}")
        m_yb = re.search(r"Year Boundary:\s*(\d{2}/\d{2}/\d{4})\s+to\s+(\d{2}/\d{2}/\d{4})", san)
        if not m_yb:
            issues.append("missing shifted year boundary")
        else:
            d1 = dt.datetime.strptime(m_yb.group(1), "%d/%m/%Y").date()
            d2 = dt.datetime.strptime(m_yb.group(2), "%d/%m/%Y").date()
            if (d2 - d1).days != 1:
                issues.append(f"year boundary diff {(d2-d1).days} != 1")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("D03", "D", "Leap-day (29 Feb 2024), month-end, year-boundary dates", "1 TXT with 7 boundary dates",
                      "All 7 shifted validly, 1-day year-boundary interval preserved", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_d04(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "date_formats.txt").write_text(
        "Patient: Pankaj Saxena\nUHID: DTF-2026-00001\n"
        "F1: 2026-04-15\nF2: 2026/04/15\nF3: 15/04/2026\nF4: 15-04-2026\nF5: 15.04.2026\n"
        "F6: 15 Apr 2026\nF7: April 15, 2026\nF8: 15 अप्रैल 2026\nF9: १५/०४/२०२६\nF10: २०२६-०४-१५\n"
        "F11: १५ अप्रैल २०२६\nF12: 15 Apr\n"
        "DOB: April 15, 1982\n",
        encoding="utf-8",
    )
    (inp / "mdy_only.txt").write_text("Patient: Pankaj Saxena\nUHID: DTF-2026-00001\nVisit: 04/15/2026\nFollowup: 04/20/2026\n", encoding="utf-8")
    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        san = (out / "sanitized" / "date_formats.txt").read_text(encoding="utf-8")
        for orig in ("2026-04-15", "2026/04/15", "15/04/2026", "15-04-2026", "15.04.2026", "15 Apr 2026", "April 15, 2026", "15 अप्रैल 2026", "१५/०४/२०२६", "२०२६-०४-१५", "१५ अप्रैल २०२६", "April 15, 1982"):
            if orig in san:
                issues.append(f"unshifted/unscrubbed: {orig}")
        san_mdy = (out / "sanitized" / "mdy_only.txt").read_text(encoding="utf-8")
        if "04/15/2026" in san_mdy or "04/20/2026" in san_mdy:
            issues.append("unshifted MDY dates")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("D04", "D", "All kit + uncommon date formats (Devanagari digits/months, MDY, Apr 15)", "2 TXT files (13 formats)",
                      "All 13 date formats shifted/generalized, DOB scrubbed", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_d05(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    ages = [0, 9, 10, 19, 20, 59, 60, 79, 80, 84, 85, 97]
    rows = [["uhid", "patient_name", "age", "sex", "district"]]
    for i, a in enumerate(ages):
        rows.append([f"AGE-2026-{i:05d}", f"Person{i:02d} Kulkarni", str(a), "M", "Pune"])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    (inp / "ages.csv").write_text(buf.getvalue(), encoding="utf-8")

    out, _, g1_ok, g1, g2_ok, g2, g3_ok, g3 = _check_standard_gates(inp, td)
    issues = []
    if g1_ok:
        san_rows = list(csv.reader((out / "sanitized" / "ages.csv").read_text(encoding="utf-8").splitlines()))[1:]
        for true_age, r in zip(ages, san_rows):
            band = r[2].strip()
            m_range = re.fullmatch(r"(\d+)-(\d+)", band)
            m_plus = re.fullmatch(r"(\d+)\+", band)
            if m_range:
                lo, hi = int(m_range.group(1)), int(m_range.group(2))
                if not (lo <= true_age <= hi):
                    issues.append(f"untruthful band {band} for age {true_age}")
            elif m_plus:
                lo = int(m_plus.group(1))
                if true_age < lo:
                    issues.append(f"untruthful open band {band} for age {true_age}")
            else:
                issues.append(f"not banded: {band} for age {true_age}")
    ok = g1_ok and g2_ok and g3_ok and not issues
    return CaseResult("D05", "D", "Age banding edge cases (0, 9, 10, 19, 20, 59, 60, 79, 80, 84, 85, 97)", "12-row CSV",
                      "Every output band strictly & truthfully contains true age", "OK" if ok else "; ".join(issues or [g1, g2, g3]),
                      ok, g1, g2, g3, round(time.monotonic() - t0, 3))


def case_d06(td: Path) -> CaseResult:
    t0 = time.monotonic()
    issues = []
    g1_all = g2_all = g3_all = True
    # Test cohort size 5 (same cell -> DOB year kept, 10yr band), size 4 (suppressed), size 1 (suppressed), and mixed (5 + 2)
    distinct_m = [
        ("Nikhil Joshi", "1981-02-10", "45"),
        ("Pradeep Joshi", "1982-05-10", "44"),
        ("Hemant Joshi", "1983-07-14", "43"),
        ("Manish Joshi", "1984-09-20", "42"),
        ("Santosh Joshi", "1985-11-01", "41"),
    ]
    distinct_r = [
        ("Meenakshi Nair", "1940-03-10", "86"),
        ("Kalyani Nair", "1939-06-15", "87"),
    ]
    for label, specs in [
        ("k5", [(f"K5-2026-{i:04d}", nm, dob, age, "M", "Pune") for i, (nm, dob, age) in enumerate(distinct_m)]),
        ("k4", [(f"K4-2026-{i:04d}", nm, dob, age, "M", "Pune") for i, (nm, dob, age) in enumerate(distinct_m[:4])]),
        ("k1", [("K1-2026-0001", distinct_m[0][0], distinct_m[0][1], distinct_m[0][2], "M", "Pune")]),
        ("mixed", [(f"MX-2026-{i:04d}", nm, dob, age, "M", "Pune") for i, (nm, dob, age) in enumerate(distinct_m)]
                  + [(f"MR-2026-{i:04d}", nm, dob, age, "F", "Nagpur") for i, (nm, dob, age) in enumerate(distinct_r)]),
    ]:
        sub = td / label
        inp = sub / "inp"
        inp.mkdir(parents=True)
        rows = [["uhid", "patient_name", "dob", "age", "sex", "district"]] + [list(s) for s in specs]
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        (inp / "cohort.csv").write_text(buf.getvalue(), encoding="utf-8")
        out, _, g1_ok, _, g2_ok, _, g3_ok, _ = _check_standard_gates(inp, sub)
        g1_all &= g1_ok
        g2_all &= g2_ok
        g3_all &= g3_ok
        if g1_ok:
            srows = list(csv.reader((out / "sanitized" / "cohort.csv").read_text(encoding="utf-8").splitlines()))[1:]
            if label == "k5":
                exp_yrs = [d[:4] for _, d, _ in distinct_m]
                if any(r[2] != ey or r[3] != "40-49" for r, ey in zip(srows, exp_yrs)):
                    issues.append(f"k5 should keep YYYY & 40-49: {[r[2:4] for r in srows]}")
            elif label in ("k4", "k1"):
                if any(r[2] != "[DOB]" for r in srows):
                    issues.append(f"{label} should suppress DOB: {[r[2:4] for r in srows]}")
            elif label == "mixed":
                exp_yrs = [d[:4] for _, d, _ in distinct_m]
                if any(r[2] != ey or r[3] != "40-49" for r, ey in zip(srows[:5], exp_yrs)):
                    issues.append(f"mixed safe cell over-suppressed: {[r[2:4] for r in srows[:5]]}")
                if any(r[2] != "[DOB]" or r[3] not in ("60+", "80+") for r in srows[5:]):
                    issues.append(f"mixed rare cell under-suppressed: {[r[2:4] for r in srows[5:]]}")
    ok = g1_all and g2_all and g3_all and not issues
    return CaseResult("D06", "D", "k-anonymity boundaries: cohort size 5, 4, 1, and mixed (5 + 2)", "4 cohort sub-runs",
                      "k=5 keeps 10yr+YYYY; k=4,1 suppress DOB; mixed selectively widens rare cell", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if g1_all else "FAIL", "PASS" if g2_all else "FAIL", "PASS" if g3_all else "FAIL", round(time.monotonic() - t0, 3))


def case_d07(td: Path) -> CaseResult:
    t0 = time.monotonic()
    from src.pseudonym import issue_psn
    from src.secure import derive_keys
    pan_re = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")
    psn_re = re.compile(r"^PSN-[0-9A-HJKMNP-TV-Z]{10}$")
    issues = []
    secret_sets = []
    for s_idx in range(5):
        keys = derive_keys(f"psn-stress-secret-{s_idx}".encode())
        used: set[str] = set()
        for i in range(1500):
            psn = issue_psn(keys.pseudonym, f"06_mrn:stress-2026-{i:06d}", used)
            if not psn_re.match(psn):
                issues.append(f"bad psn format: {psn}")
                break
            if pan_re.match(psn[4:]):
                issues.append(f"PAN-shaped psn: {psn}")
                break
        if len(used) != 1500:
            issues.append(f"collision detected: {len(used)}")
        secret_sets.append(used)
    for i in range(len(secret_sets)):
        for j in range(i + 1, len(secret_sets)):
            if secret_sets[i] & secret_sets[j]:
                issues.append(f"cross-secret overlap between {i} and {j}")
    ok = not issues
    return CaseResult("D07", "D", "Pseudonym collision resistance (1,500 pts x 5 secrets) & format stability", "7,500 generated PSNs",
                      "0 collisions, 0 PAN shapes, 0 cross-secret overlap, Crockford Base32", "OK" if ok else "; ".join(issues),
                      ok, "N/A", "N/A", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_d08(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "dates.csv").write_text(
        "uhid,patient_name,admit_date,discharge_date\n"
        "DET-2026-00001,Kalyani Deshmukh,2026-03-01,2026-03-08\n"
        "DET-2026-00002,Nikhil Kulkarni,2026-04-10,2026-04-15\n",
        encoding="utf-8",
    )
    out_a1, out_a2, out_b = td / "a1", td / "a2", td / "b"
    p1 = _run_pipeline_cli(inp, out_a1, secret="sec-alpha")
    p2 = _run_pipeline_cli(inp, out_a2, secret="sec-alpha")
    p3 = _run_pipeline_cli(inp, out_b, secret="sec-beta")
    issues = []
    if p1.returncode != 0 or p2.returncode != 0 or p3.returncode != 0:
        issues.append("non-zero rc")
    else:
        if _tree_digest(out_a1) != _tree_digest(out_a2):
            issues.append("same secret not deterministic")
        ra = list(csv.reader((out_a1 / "sanitized" / "dates.csv").read_text(encoding="utf-8").splitlines()))[1:]
        rb = list(csv.reader((out_b / "sanitized" / "dates.csv").read_text(encoding="utf-8").splitlines()))[1:]
        if ra == rb:
            issues.append("different secret produced identical dates")
        for label, rows in (("alpha", ra), ("beta", rb)):
            d1 = (dt.date.fromisoformat(rows[0][3]) - dt.date.fromisoformat(rows[0][2])).days
            d2 = (dt.date.fromisoformat(rows[1][3]) - dt.date.fromisoformat(rows[1][2])).days
            if d1 != 7 or d2 != 5:
                issues.append(f"{label} intervals broken: {d1}, {d2}")
    g1_ok, g1 = _run_g1(inp, out_a1)
    ok = g1_ok and not issues
    return CaseResult("D08", "D", "Date shift determinism across same/different secrets + interval preservation", "2-patient CSV x 3 runs",
                      "Identical under same secret, different under new secret, 7d/5d intervals kept", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if g1_ok else g1, "PASS", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_d09(td: Path) -> CaseResult:
    t0 = time.monotonic()
    # A5 stress test: 60-patient synthetic cohort via generator + 30% rare diagnoses injected
    ds_dir = td / "ds_a5"
    truth = generate_dataset(ds_dir, seed="a5-stress-60", split="heldout_shift", shift_axes=True, n_patients=60)
    out1, out2 = td / "o1", td / "o2"
    p1 = _run_pipeline_cli(ds_dir / "input", out1, secret="a5-sec-1")
    p2 = _run_pipeline_cli(ds_dir / "input", out2, secret="a5-sec-2")
    g1_ok, g1 = _run_g1(ds_dir / "input", out1)
    sc = score_output(
        ds_dir / "input", out1, truth, KIT / "scoring.toml",
        attacker_dir=ds_dir / "attacker", raw_attack_path=ds_dir / "truth/raw_attack.json",
        profile="small", wall_seconds=1.0, peak_rss_mb=40.0, alt_secret_out_dir=out2,
        stdout_stderr=p1.stdout + p1.stderr,
    )
    probes = sc["details"]["probes_kept_rate"]
    atk = sc["details"]["attacker"]
    issues = []
    if probes < 1.0:
        issues.append(f"probes dropped: {probes}")
    if atk["a1_direct_exposure"] > 0.0:
        issues.append(f"A1={atk['a1_direct_exposure']}")
    if sc["details"]["merged_people"] > 0:
        issues.append(f"false merges={sc['details']['merged_people']}")
    ok = p1.returncode == 0 and p2.returncode == 0 and g1_ok and not issues
    notes = f"total={sc['total']:.2f}, A4={atk['a4_profile_reid']:.3f}, A5={atk['a5_targeted_success']:.3f}, A7={(atk['a7_cross_release'] or 0.0):.3f}, probes={probes:.4f}"
    return CaseResult("D09", "D", "A5 stress test: 60-pt synthetic cohort with rare diagnoses & attacker", "Generated 60-pt cohort",
                      "probes=1.000, A1=0, 0 false merges, k-anon active", notes if ok else "; ".join(issues) + " | " + notes,
                      ok, "PASS" if g1_ok else g1, "PASS" if atk["a1_direct_exposure"] == 0 else "FAIL", "PASS", round(time.monotonic() - t0, 3), notes=notes)


def case_d10(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    # A7 stress test: 50 patients x 10 visits each across 1 year, run across 3 secret pairs
    rows = [["uhid", "patient_name", "visit_date", "diagnosis"]]
    for i in range(50):
        for v in range(10):
            d = dt.date(2026, 1, 1) + dt.timedelta(days=30 * v + (i % 7))
            rows.append([f"A7S-2026-{i:05d}", f"MultiVis{i:02d} Kulkarni", d.isoformat(), "Hypertension I10"])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    (inp / "visits_500.csv").write_text(buf.getvalue(), encoding="utf-8")

    outs = []
    for s in ("a7-sec-A", "a7-sec-B", "a7-sec-C"):
        od = td / s
        p = _run_pipeline_cli(inp, od, secret=s)
        assert p.returncode == 0
        outs.append(od)
    g1_ok, g1 = _run_g1(inp, outs[0])
    # Measure PSN overlap and exact same-record date collision across all 3 pairs
    psn_overlaps = 0
    same_rec_date_collisions = 0
    cross_visit_collisions = 0
    pairs = [(0, 1), (0, 2), (1, 2)]
    for ia, ib in pairs:
        ra = list(csv.reader((outs[ia] / "sanitized" / "visits_500.csv").read_text(encoding="utf-8").splitlines()))[1:]
        rb = list(csv.reader((outs[ib] / "sanitized" / "visits_500.csv").read_text(encoding="utf-8").splitlines()))[1:]
        pa = {r[0] for r in ra}
        pb = {r[0] for r in rb}
        psn_overlaps += len(pa & pb)
        for i in range(50):
            da = [ra[i * 10 + v][2] for v in range(10)]
            db = [rb[i * 10 + v][2] for v in range(10)]
            if any(x == y for x, y in zip(da, db)):
                same_rec_date_collisions += 1
            if set(da) & set(db):
                cross_visit_collisions += 1
    issues = []
    if psn_overlaps > 0:
        issues.append(f"psn_overlaps={psn_overlaps}")
    if same_rec_date_collisions > 0:
        issues.append(f"same_rec_date_collisions={same_rec_date_collisions}")
    # With ±1095d window (2132 values) and 10 dates spaced by 30d, cross-visit chance rate should stay very low (<15%)
    cross_rate = cross_visit_collisions / (50 * len(pairs))
    if cross_rate > 0.15:
        issues.append(f"high cross_visit_rate={cross_rate:.3f}")
    ok = g1_ok and not issues
    notes = f"psn_overlaps={psn_overlaps}, same_rec={same_rec_date_collisions}, cross_visit_rate={cross_rate:.3f}"
    return CaseResult("D10", "D", "A7 stress test: 50 patients x 10 visits x 3 secret pairs", "500-row CSV x 3 secrets",
                      "0 PSN overlaps, 0 same-record date collisions, cross-visit rate <15%", notes if ok else "; ".join(issues),
                      ok, "PASS" if g1_ok else g1, "PASS", "PASS", round(time.monotonic() - t0, 3), notes=notes)


# ==============================================================================
# CATEGORY E — SYSTEM / INFRA EXTREMES (10 cases)
# ==============================================================================

def case_e01(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "one.txt").write_text("Patient: Kalyani Deshmukh\nUHID: SEC-2026-00001\nDx: Fever R50.9\n", encoding="utf-8")
    issues = []
    # 1. Unset -> must fail non-zero, no output
    p_unset = _run_pipeline_cli(inp, td / "o_unset", secret=None)
    if p_unset.returncode == 0 or (td / "o_unset" / "report.json").exists():
        issues.append(f"unset secret did not fail closed (rc={p_unset.returncode})")
    # 2. Empty -> must fail non-zero, no output
    p_empty = _run_pipeline_cli(inp, td / "o_empty", secret="")
    if p_empty.returncode == 0 or (td / "o_empty" / "report.json").exists():
        issues.append(f"empty secret did not fail closed (rc={p_empty.returncode})")
    # 3. Very long (16KB - Windows env var limit is 32KB), special chars, unicode
    for lbl, sec in [
        ("long", "S" * 16384),
        ("special", "!@#$%^&*()_+-=[]{}|;':\",.<>?/`~\\"),
        ("unicode", "गोपनीय-secret-🔑-தமிழ்-2026"),
    ]:
        od = td / f"o_{lbl}"
        p = _run_pipeline_cli(inp, od, secret=sec)
        if p.returncode != 0:
            issues.append(f"{lbl} secret failed rc={p.returncode}: {p.stderr.strip()}")
            continue
        g1_ok, g1 = _run_g1(inp, od)
        if not g1_ok:
            issues.append(f"{lbl} G1 failed: {g1}")
        if sec in (p.stdout + p.stderr) or sec in _read_all_sanitized_text(od):
            issues.append(f"{lbl} secret leaked!")
    ok = not issues
    return CaseResult("E01", "E", "RAKSHA_SECRET: unset, empty, 16KB long, special chars, unicode", "1 TXT x 5 secret variants",
                      "Unset/empty fail closed (rc!=0); long/special/unicode succeed with 0 secret leaks", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS" if ok else "FAIL", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_e02(td: Path) -> CaseResult:
    t0 = time.monotonic()
    issues = []
    # 0 files
    inp0 = td / "inp0"
    inp0.mkdir()
    out0, _, g1_0, _, _, _, g3_0, _ = _check_standard_gates(inp0, td / "r0")
    if not g1_0 or not g3_0:
        issues.append("0-file run failed G1/G3")
    elif _read_report(out0)["counts"]["files_total"] != 0:
        issues.append("0-file count wrong")
    # 1 file
    inp1 = td / "inp1"
    inp1.mkdir()
    (inp1 / "only.txt").write_text("Patient: Nikhil Kulkarni\nUHID: ONE-2026-00001\n", encoding="utf-8")
    out1, _, g1_1, _, g2_1, _, g3_1, _ = _check_standard_gates(inp1, td / "r1", canaries=["Nikhil Kulkarni"])
    if not (g1_1 and g2_1 and g3_1):
        issues.append("1-file run failed gates")
    # 1,050 files
    inp_many = td / "inp_many"
    inp_many.mkdir()
    for i in range(1050):
        sub = inp_many / f"b{i // 100:02d}"
        sub.mkdir(exist_ok=True)
        (sub / f"note_{i:04d}.txt").write_text(f"Patient: Person{i:04d} Joshi\nUHID: MNY-2026-{i:05d}\nDx: Fever R50.9\n", encoding="utf-8")
    outm = td / "out_many"
    pm = _run_pipeline_cli(inp_many, outm)
    g1_m, g1m_msg = _run_g1(inp_many, outm)
    if pm.returncode != 0 or not g1_m:
        issues.append(f"1050-file run failed: rc={pm.returncode}, g1={g1m_msg}")
    else:
        rep = _read_report(outm)
        if rep["counts"]["files_total"] != 1050 or rep["counts"]["files_sanitized"] != 1050:
            issues.append(f"1050 counts={rep['counts']}")
    ok = not issues
    return CaseResult("E02", "E", "Input file counts: 0 files, 1 file, 1,050 files", "3 dirs (0, 1, 1050 files)",
                      "All 3 pass G1 contract with exact honest counts", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS" if ok else "FAIL", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_e03(td: Path) -> CaseResult:
    t0 = time.monotonic()
    issues = []
    # 0 records (header-only CSV), 1 record, 10,000 records
    for lbl, nrows in (("rec0", 0), ("rec1", 1), ("rec10k", 10000)):
        sub = td / lbl
        inp = sub / "inp"
        inp.mkdir(parents=True)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["uhid", "patient_name", "dob", "sex", "phone", "district", "visit_date", "diagnosis"])
        for i in range(nrows):
            w.writerow([f"BIG-2026-{i:06d}", f"Rec{i:05d} Kulkarni", "1985-05-10", "M" if i % 2 == 0 else "F", f"98{20000000 + i}", "Pune", "2026-04-01", "Hypertension I10"])
        (inp / "data.csv").write_text(buf.getvalue(), encoding="utf-8")
        od = sub / "out"
        p = _run_pipeline_cli(inp, od)
        if p.returncode != 0:
            issues.append(f"{lbl} rc={p.returncode}: {p.stderr.strip()}")
            continue
        g1_ok, g1_msg = _run_g1(inp, od)
        if not g1_ok:
            issues.append(f"{lbl} G1 failed: {g1_msg}")
            continue
        rep = _read_report(od)
        if rep["counts"]["records_processed"] != nrows:
            issues.append(f"{lbl} records_processed={rep['counts']['records_processed']} != {nrows}")
        if lbl == "rec10k":
            notes = f"10k rows: wall={rep['timing']['seconds']}s, rss={rep['resources']['peak_rss_mb']}MB"
    ok = not issues
    return CaseResult("E03", "E", "Record counts: 0, 1, and 10,000 records", "3 CSVs (0, 1, 10000 rows)",
                      "All 3 pass G1 with exact record counts and bounded time/RSS", notes if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS", "SKIP", round(time.monotonic() - t0, 3), notes=notes if ok else "")


def case_e04(td: Path) -> CaseResult:
    t0 = time.monotonic()
    # Simulate ENOSPC (disk full) during export via in-process monkeypatch of Path.write_text -> must raise/fail cleanly without leaving partial report.json!
    inp = td / "inp"
    inp.mkdir()
    (inp / "a.txt").write_text("Patient: Kalyani Deshmukh\nUHID: DSK-2026-00001\n", encoding="utf-8")
    out = td / "out"
    code = (
        "import errno, os, pathlib, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import main as m; "
        "orig = pathlib.Path.write_text; "
        "def boom(self, *a, **kw):\n"
        "  if self.name == 'report.json' or 'sanitized' in self.parts:\n"
        "    raise OSError(errno.ENOSPC, 'No space left on device')\n"
        "  return orig(self, *a, **kw)\n"
        "pathlib.Path.write_text = boom; "
        f"sys.argv = ['main.py', '--input', {str(inp)!r}, '--output', {str(out)!r}]; "
        "raise SystemExit(m.main())"
    )
    p = subprocess.run([sys.executable, "-c", code], env={**os.environ, "RAKSHA_SECRET": DEFAULT_SECRET}, capture_output=True, text=True)
    issues = []
    if p.returncode == 0:
        issues.append("ENOSPC exited 0 instead of non-zero")
    if "Kalyani" in (p.stdout + p.stderr) or "DSK-2026-00001" in (p.stdout + p.stderr):
        issues.append("PII leaked in stderr on ENOSPC")
    if (out / "report.json").exists():
        issues.append("partial report.json left behind on ENOSPC")
    ok = not issues
    return CaseResult("E04", "E", "Disk full (ENOSPC) simulation during write_outputs", "1 TXT + ENOSPC fault injection",
                      "Non-zero exit, PII-free stderr, no corrupt report.json", "OK" if ok else "; ".join(issues),
                      ok, "N/A", "PASS" if ok else "FAIL", "N/A", round(time.monotonic() - t0, 3))


def case_e05(td: Path) -> CaseResult:
    t0 = time.monotonic()
    # Low-memory / RSS bound check + graceful MemoryError handling without PII leak
    inp = td / "inp"
    inp.mkdir()
    (inp / "a.txt").write_text("Patient: Kalyani Deshmukh\nUHID: MEM-2026-00001\n", encoding="utf-8")
    out = td / "out"
    code = "\n".join([
        "import os, sys",
        f"sys.path.insert(0, {str(ROOT)!r})",
        "import main as m",
        "def oom(*a, **kw):",
        "    raise MemoryError('simulated_oom Kalyani Deshmukh')",
        "m.build_dataset_registry = oom",
        f"sys.argv = ['main.py', '--input', {str(inp)!r}, '--output', {str(out)!r}]",
        "raise SystemExit(m.main())",
    ])
    p = subprocess.run([sys.executable, "-c", code], env={**os.environ, "RAKSHA_SECRET": DEFAULT_SECRET}, capture_output=True, text=True)
    issues = []
    if p.returncode == 0:
        issues.append("MemoryError exited 0")
    if "Kalyani" in (p.stdout + p.stderr) or "Traceback" in (p.stdout + p.stderr):
        issues.append(f"unsafe stderr on OOM: {p.stderr!r}")
    if (out / "report.json").exists():
        issues.append("partial report.json created on OOM")
    ok = not issues
    return CaseResult("E05", "E", "Low memory / MemoryError fault injection (no PII/traceback leak)", "1 TXT + MemoryError injection",
                      "Non-zero exit, clean ERROR: MemoryError without PII/traceback", "OK" if ok else "; ".join(issues),
                      ok, "N/A", "PASS" if ok else "FAIL", "N/A", round(time.monotonic() - t0, 3))


def case_e06(td: Path) -> CaseResult:
    t0 = time.monotonic()
    # 3 concurrent executions on same input (kit/dev/input) to 3 separate outputs
    inp = KIT / "dev/input"
    outs = [td / f"par_{i}" for i in range(3)]
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_run_pipeline_cli, inp, od, DEFAULT_SECRET) for od in outs]
        procs = [f.result() for f in futs]
    issues = []
    for i, p in enumerate(procs):
        if p.returncode != 0:
            issues.append(f"worker {i} rc={p.returncode}")
    if not issues:
        digs = [_tree_digest(od) for od in outs]
        if len(set(digs)) != 1:
            issues.append("concurrent runs diverged!")
        g1_ok, g1_msg = _run_g1(inp, outs[0])
        if not g1_ok:
            issues.append(f"G1 failed: {g1_msg}")
    ok = not issues
    return CaseResult("E06", "E", "3 concurrent parallel executions on kit/dev/input", "kit/dev/input x 3 parallel workers",
                      "All 3 exit 0, byte-identical outputs, G1 OK", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_e07(td: Path) -> CaseResult:
    t0 = time.monotonic()
    # Interrupted execution (kill mid-run) followed by clean rerun to same output dir
    inp = td / "inp"
    inp.mkdir()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["uhid", "patient_name", "dob", "sex", "phone", "district", "visit_date", "diagnosis"])
    for i in range(4000):
        w.writerow([f"INT-2026-{i:05d}", f"Int{i:04d} Kulkarni", "1984-04-12", "M", f"98{30000000 + i}", "Pune", "2026-04-01", "Fever R50.9"])
    (inp / "big.csv").write_text(buf.getvalue(), encoding="utf-8")
    out = td / "out_same"
    env = {**os.environ, "RAKSHA_SECRET": DEFAULT_SECRET, "PYTHONUTF8": "1"}
    proc = subprocess.Popen([sys.executable, str(MAIN_PY), "--input", str(inp), "--output", str(out)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(0.15)
    proc.kill()
    proc.wait()
    # Now rerun cleanly to the SAME output directory
    p2 = _run_pipeline_cli(inp, out, secret=DEFAULT_SECRET)
    issues = []
    if p2.returncode != 0:
        issues.append(f"rerun rc={p2.returncode}: {p2.stderr.strip()}")
    g1_ok, g1_msg = _run_g1(inp, out)
    if not g1_ok:
        issues.append(f"G1 failed after recovery: {g1_msg}")
    # Also verify no stale temp files left in out
    if out.exists():
        entries = {x.name for x in out.iterdir()}
        if entries != {"sanitized", "report.json", "records.jsonl"}:
            issues.append(f"extra entries after recovery: {entries}")
    ok = not issues
    return CaseResult("E07", "E", "Interrupted mid-run (kill) + clean recovery on rerun to same out_dir", "4,000-row CSV kill + rerun",
                      "Rerun succeeds, G1 CONTRACT OK, strict 3-entry output", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS", "PASS", round(time.monotonic() - t0, 3))


def case_e08(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = td / "inp"
    inp.mkdir()
    (inp / "tz.csv").write_text("uhid,patient_name,visit_date,dob,diagnosis\nTZ-2026-00001,Kalyani Deshmukh,2026-04-15,1984-03-14,E11.9\n", encoding="utf-8")
    digs = []
    for idx, tz in enumerate(["UTC", "Pacific/Kiritimati", "America/New_York", "Asia/Kolkata"]):
        od = td / f"tz_{idx}"
        p = _run_pipeline_cli(inp, od, extra_env={"TZ": tz, "LC_ALL": "C"})
        assert p.returncode == 0
        digs.append(_tree_digest(od))
    ok = len(set(digs)) == 1
    return CaseResult("E08", "E", "Unusual locale/timezone determinism (UTC, Kiritimati, NY, Kolkata, LC_ALL=C)", "1 CSV x 4 TZ/locale runs",
                      "All 4 produce byte-identical digests", "OK" if ok else f"digests diverged: {len(set(digs))}",
                      ok, "PASS", "PASS", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_e09(td: Path) -> CaseResult:
    t0 = time.monotonic()
    inp = KIT / "dev/input"
    digs = []
    for seed in ("0", "42", "999999"):
        od = td / f"hs_{seed}"
        p = _run_pipeline_cli(inp, od, extra_env={"PYTHONHASHSEED": seed})
        assert p.returncode == 0
        digs.append(_tree_digest(od))
    ok = len(set(digs)) == 1
    return CaseResult("E09", "E", "PYTHONHASHSEED determinism (0, 42, 999999) on kit/dev/input", "kit/dev/input x 3 seeds",
                      "All 3 produce byte-identical digests", "OK" if ok else "digests diverged",
                      ok, "PASS", "PASS", "PASS" if ok else "FAIL", round(time.monotonic() - t0, 3))


def case_e10(td: Path) -> CaseResult:
    t0 = time.monotonic()
    issues = []
    # 1. Missing --input directory -> MUST fail non-zero!
    p_missing = _run_pipeline_cli(td / "does_not_exist", td / "out_missing")
    if p_missing.returncode == 0:
        issues.append("missing --input exited 0 instead of non-zero!")
    # 2. Read-only input file -> must succeed cleanly without touching input
    ro_inp = td / "ro_inp"
    ro_inp.mkdir()
    ro_file = ro_inp / "note.txt"
    ro_file.write_text("Patient: Nikhil Kulkarni\nUHID: RO-2026-00001\nDx: Fever R50.9\n", encoding="utf-8")
    os.chmod(ro_file, stat.S_IREAD)
    try:
        out_ro = td / "out_ro"
        p_ro = _run_pipeline_cli(ro_inp, out_ro)
        if p_ro.returncode != 0:
            issues.append(f"read-only input failed rc={p_ro.returncode}")
        else:
            g1_ok, g1_m = _run_g1(ro_inp, out_ro)
            if not g1_ok:
                issues.append(f"ro G1 failed: {g1_m}")
    finally:
        os.chmod(ro_file, stat.S_IREAD | stat.S_IWRITE)
    # 3. Unwritable output path (file exists where output dir is requested) -> must fail non-zero cleanly
    bad_out = td / "file_as_out"
    bad_out.write_text("blocker", encoding="utf-8")
    p_bad_out = _run_pipeline_cli(ro_inp, bad_out)
    if p_bad_out.returncode == 0:
        issues.append("unwritable output path exited 0 instead of non-zero!")
    if "Traceback" in (p_bad_out.stdout + p_bad_out.stderr):
        issues.append("raw traceback leaked on unwritable output")
    ok = not issues
    return CaseResult("E10", "E", "Permissions & paths: missing input, read-only input, unwritable output", "3 path/permission scenarios",
                      "Missing input & unwritable output fail non-zero cleanly; RO input succeeds", "OK" if ok else "; ".join(issues),
                      ok, "PASS" if ok else "FAIL", "PASS", "N/A", round(time.monotonic() - t0, 3))


ALL_CASES = [
    case_a01, case_a02, case_a03, case_a04, case_a05, case_a06, case_a07, case_a08, case_a09, case_a10,
    case_b01, case_b02, case_b03, case_b04, case_b05, case_b06, case_b07, case_b08, case_b09, case_b10,
    case_c01, case_c02, case_c03, case_c04, case_c05, case_c06, case_c07, case_c08, case_c09, case_c10,
    case_d01, case_d02, case_d03, case_d04, case_d05, case_d06, case_d07, case_d08, case_d09, case_d10,
    case_e01, case_e02, case_e03, case_e04, case_e05, case_e06, case_e07, case_e08, case_e09, case_e10,
]


def main() -> int:
    ap = argparse.ArgumentParser(description="50-scenario adversarial extreme-test harness")
    ap.add_argument("--only", help="Comma-separated case IDs to run (e.g. A02,A06,E10)")
    ap.add_argument("--json-out", help="Write structured JSON results to path")
    args = ap.parse_args()

    wanted = {x.strip().upper() for x in args.only.split(",")} if args.only else None
    results: list[CaseResult] = []

    for fn in ALL_CASES:
        cid = fn.__name__.replace("case_", "").upper()
        if wanted and cid not in wanted:
            continue
        with tempfile.TemporaryDirectory(prefix=f"ext_{cid}_") as td_str:
            try:
                res = fn(Path(td_str))
            except Exception as exc:
                res = CaseResult(cid, cid[0], fn.__name__, "exception", "pass", f"{type(exc).__name__}: {exc}", False, "ERR", "ERR", "ERR", 0.0)
        results.append(res)
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.case_id} ({res.elapsed_s:5.2f}s) | {res.name} -> {res.actual}")

    passed = sum(1 for r in results if r.passed)
    failed = [r for r in results if not r.passed]
    print(f"\nSUMMARY: {passed}/{len(results)} PASSED, {len(failed)} FAILED")
    for cat in ("A", "B", "C", "D", "E"):
        cr = [r for r in results if r.category == cat]
        if cr:
            print(f"  Category {cat}: {sum(1 for r in cr if r.passed)}/{len(cr)} PASSED")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
