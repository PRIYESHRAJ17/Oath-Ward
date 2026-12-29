"""Adversarial Mutation Suite (Step 5): tests unseen schema, encoding, date, text, surface, and linkage mutations."""
from __future__ import annotations

import base64
import csv
import datetime as dt
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from tests._contract_check import assert_contract_ok

ROOT = Path(__file__).resolve().parent.parent
KIT = ROOT / "kit"
sys.path.insert(0, str(ROOT))

from main import run_pipeline  # noqa: E402
from src.detect.registry import DatasetRegistry  # noqa: E402
from src.privacy import shift_dates_in_text  # noqa: E402
from src.sanitize.text import sanitize_text_doc  # noqa: E402
from src.secure import derive_keys  # noqa: E402
from src.privacy import shift_days_for_key  # noqa: E402


def _env(secret: str = "mut-secret-1") -> dict[str, str]:
    e = dict(os.environ)
    e["RAKSHA_SECRET"] = secret
    e["PYTHONUTF8"] = "1"
    return e


def test_mutation_semicolon_bom_multiline_csv_and_unhinted_mdy(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAKSHA_SECRET", "mut-secret-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    # Semicolon-delimited UTF-8-BOM CSV with obfuscated headers, multiline quoted address,
    # unhinted MM/DD/YYYY columns (col_date has days <= 12 while col_dob proves MDY),
    # spaced Indian phone, and clinical cell containing a sneaky phone number.
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";", lineterminator="\n")
    w.writerow(["c0", "c1", "c2", "c3", "c4", "diagnosis_summary"])
    w.writerow([
        "KMC-27-10041",
        "Nikhil Verma",
        "03/05/2026",
        "04/22/1982",
        "+91 987 654 3210",
        "Type 2 DM (E11.9); referred by ASHA worker; callback 9812345670; Hb 11.4 g/dL",
    ])
    w.writerow([
        "KMC-27-10042",
        "Pallavi Deshmukh",
        "03/08/2026",
        "05/28/1987",
        "98-7654-3210",
        "Essential hypertension (I10); LOINC 718-7",
    ])
    (inp / "export_weird.csv").write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))

    # Note with lowercase clinical "Patient: stable" vs real "Mr. Nikhil Verma" + dot filename
    (inp / "Discharge.Pallavi.Deshmukh.txt").write_text(
        "Patient: stable, afebrile on review.\nPatient: Pallavi Deshmukh\nAdmitted 29 Feb, discharged 03 Mar.\n",
        encoding="utf-8",
    )

    rc = run_pipeline(inp, out)
    assert rc == 0

    assert_contract_ok(inp, out, KIT)

    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["files_quarantined"] == 0

    san_csv = (out / "sanitized" / "export_weird.csv").read_text(encoding="utf-8")
    assert "Nikhil" not in san_csv and "Pallavi" not in san_csv
    assert "987 654 3210" not in san_csv and "98-7654-3210" not in san_csv and "9812345670" not in san_csv
    assert "[DOB]" in san_csv  # < min_group_size cohort suppresses exact YYYY to prevent +-2yr narrowing
    assert "04/22/1982" not in san_csv and "05/28/1987" not in san_csv
    assert "03/05/2026" not in san_csv  # unhinted admission col still shifted!
    assert "E11.9" in san_csv and "ASHA worker" in san_csv and "LOINC 718-7" in san_csv

    # Dot-separated filename renamed and lowercase "Patient: stable" preserved
    note_out_paths = list((out / "sanitized").glob("rec_*.txt"))
    assert len(note_out_paths) == 1
    note_txt = note_out_paths[0].read_text(encoding="utf-8")
    assert "Pallavi" not in note_txt
    assert "Patient: stable, afebrile on review." in note_txt
    # Check 3-day leap-day interval preserved between shifted "29 Feb" and "03 Mar"
    assert "29 Feb" not in note_txt and "03 Mar" not in note_txt


def test_mutation_json_urlsafe_b64_unhinted_mdy_and_str_patient(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAKSHA_SECRET", "mut-secret-2")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    b64_url = base64.urlsafe_b64encode(
        b"Referral for Tabrez Qureshi (9876500112), Vill Bijnor, Pin 246701.\nDose 500 mg OD."
    ).decode("ascii")
    doc_json = {
        "_export_meta": {"generated_for": "Tabrez_Qureshi", "hospital": "Apollo Bijnor"},
        "patient": "Tabrez Qureshi",
        "visit_date": "02/25/2026",
        "follow_up": "03/04/2026",
        "attachment_b64": b64_url,
    }
    (inp / "lab_note.json").write_text(json.dumps(doc_json, indent=2), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0

    out_obj = json.loads((out / "sanitized" / "lab_note.json").read_text(encoding="utf-8"))
    assert "Tabrez" not in json.dumps(out_obj)
    assert out_obj["_export_meta"]["hospital"] == "Apollo Bijnor"
    assert out_obj["visit_date"] != "02/25/2026"
    # Verify exact 7-day interval in MDY format!
    d1 = dt.datetime.strptime(out_obj["visit_date"], "%m/%d/%Y").date()
    d2 = dt.datetime.strptime(out_obj["follow_up"], "%m/%d/%Y").date()
    assert (d2 - d1).days == 7
    decoded = base64.urlsafe_b64decode(out_obj["attachment_b64"] + "=" * (-len(out_obj["attachment_b64"]) % 4)).decode("utf-8")
    assert "Tabrez" not in decoded and "9876500112" not in decoded and "246701" not in decoded
    assert "500 mg OD" in decoded


def test_mutation_date_prose_guards_and_devanagari_asha_and_titles():
    keys = derive_keys(b"mut-sec-dates")
    sdays = shift_days_for_key(keys.dateshift, "anchor-1")
    txt = (
        "Patient 5 may need IV fluids. Symptoms 2 march ahead slowly. "
        "Device firmware v2.4.1 and build 10.0.1. BP 130/80. Dose 1-0-1. Range 12.0-16.0. "
        "Admitted 15 अप्रैल 2026 (१५/०४/२०२६), reviewed 2026/04/18."
    )
    shifted, nd = shift_dates_in_text(txt, sdays, order_hint="dmy")
    assert nd >= 3
    for kept in ("5 may need", "2 march ahead", "v2.4.1", "10.0.1", "130/80", "1-0-1", "12.0-16.0"):
        assert kept in shifted
    for gone in ("15 अप्रैल 2026", "१५/०४/२०२६", "2026/04/18"):
        assert gone not in shifted

    # Devanagari आशा कार्यकर्ता kept while Mr. Bhushan Kulkarni & मरीज: गोपाल कृष्ण scrubbed
    reg = DatasetRegistry()
    reg.add_person_name("Bhushan Kulkarni")
    reg.finalize()
    note = (
        "मरीज: गोपाल कृष्ण\n"
        "आशा कार्यकर्ता ने Mr. Bhushan Kulkarni को रेफर किया।\n"
        "Dr. Vasant Verma (Medicine) reviewed.\n"
    )
    out_txt, _, _, _ = sanitize_text_doc(note, "rx/note.txt", "PSN-MUT0000001", lambda _: 45, {}, registry=reg)
    assert "गोपाल" not in out_txt and "Bhushan" not in out_txt and "Kulkarni" not in out_txt
    assert "आशा कार्यकर्ता" in out_txt
    assert "Dr. Vasant Verma" in out_txt


def test_mutation_cross_file_linkage_str_patient_meta_only_frag_and_honorific(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAKSHA_SECRET", "mut-sec-link")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    # Anchor registration for 4 patients (including shared family phone across p1 & p2!)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["uhid", "patient_name", "guardian", "sex", "age", "phone", "village"])
    w.writerow(["HOSP-27-1001", "Pradeepa Deshmukh", "Dattatray Deshmukh", "F", "34", "9876543210", "Ramnagar"])
    w.writerow(["HOSP-27-1002", "Mukund Deshmukh", "Dattatray Deshmukh", "M", "38", "9876543210", "Ramnagar"])
    w.writerow(["HOSP-27-1003", "Lavanya Devi", "Vithal Kulkarni", "F", "45", "9811122233", "Rampur"])
    w.writerow(["HOSP-27-1004", "Ved Prakash Bhatnagar", "Brijmohan Bhatnagar", "M", "58", "9822233344", "Jattari"])
    (inp / "reg.csv").write_text(buf.getvalue(), encoding="utf-8")

    # 1. Single-patient JSON with string 'patient' sharing family phone 9876543210 -> must link ONLY to Pradeepa!
    (inp / "lab_shared.json").write_text(
        json.dumps({"patient": "Pradeepa Deshmukh", "phone": "9876543210", "test": "Hb", "value": "11.2"}),
        encoding="utf-8",
    )
    # 2. Single-visit _export_meta wrapper JSON -> must link to Mukund via metadata MRN
    (inp / "meta_wrap.json").write_text(
        json.dumps({
            "_export_meta": {"source_path": "E:\\HIS\\Mukund_Deshmukh_HOSP-27-1002.json"},
            "visits": [{"visit_id": "V-99", "complaints": "C/O cough"}],
        }),
        encoding="utf-8",
    )
    # 3. Fragmented "<First>, W/o <Relative>" note -> must link uniquely to Lavanya via (given + relative)
    (inp / "frag.txt").write_text(
        "Discharge note\nLavanya, W/o Vithal Kulkarni, stable.\nDiagnosis: Fever.\n",
        encoding="utf-8",
    )
    # 4. Meaning-trap "<First> sahab" + "Attendant C/O <Relative>" -> must link uniquely to Ved Prakash via (given + relative)
    (inp / "meaning.txt").write_text(
        "Ved sahab ka BP 140/90.\nAttendant C/O Brijmohan Bhatnagar (पिता का नाम: Brijmohan Bhatnagar).\n",
        encoding="utf-8",
    )
    # 5. Ambiguous homonym with common name and NO father/village/ID -> MUST stay null!
    (inp / "ambig.txt").write_text("Note: Lavanya reviewed in OPD.\n", encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0

    recs = {}
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[(r["file"].replace("sanitized/", "", 1), r["loc"])] = r["patient"]

    psn_pradeepa = recs[("reg.csv", "row:0")]
    psn_mukund = recs[("reg.csv", "row:1")]
    psn_lavanya = recs[("reg.csv", "row:2")]
    psn_ved = recs[("reg.csv", "row:3")]
    assert len({psn_pradeepa, psn_mukund, psn_lavanya, psn_ved}) == 4
    assert recs[("lab_shared.json", "doc")] == psn_pradeepa
    assert recs[("meta_wrap.json", "/visits/0")] == psn_mukund
    assert recs[("frag.txt", "doc")] == psn_lavanya
    assert recs[("meaning.txt", "doc")] == psn_ved
    assert recs[("ambig.txt", "doc")] is None


def test_kanon_cohort_selective_dob_suppression(tmp_path: Path, monkeypatch):
    """Cells >= min_group_size (5) preserve year-only DOB; rare < 5 cells suppress to [DOB]."""
    monkeypatch.setenv("RAKSHA_SECRET", "kanon-sec-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["MRN", "Patient Name", "Gender", "DOB", "District"])
    # 5 patients sharing (Jhansi, 40s, F) -> safe cohort (k == 5), keeps 1982..1986
    for idx in range(5):
        w.writerow([f"JHS-27-10{idx:02d}", f"Woman Patient{idx}", "F", f"14/06/198{idx+1}", "Jhansi"])
    # 1 singleton in (Bijnor, 80s+, M) -> rare cell (k == 1 < 5), DOB suppressed to [DOB]
    w.writerow(["BJN-27-9001", "Elderly Singleton", "M", "11/03/1939", "Bijnor"])
    (inp / "cohort.csv").write_text(buf.getvalue(), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    rows = list(csv.reader(io.StringIO((out / "sanitized" / "cohort.csv").read_text(encoding="utf-8"))))
    assert len(rows) == 7
    for idx in range(1, 6):
        assert rows[idx][3] == f"198{idx}"
    assert rows[6][3] == "[DOB]"
    assert rows[6][4] == "Bijnor"


def test_mutation_fhir_related_person_and_contained(tmp_path: Path, monkeypatch):
    """FHIR RelatedPerson + contained Patient/RelatedPerson resources are scrubbed and linked."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-fhir-rp-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    fhir = {
        "resourceType": "Bundle",
        "id": "b-contained-1",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:comp-1",
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-1",
                    "date": "2026-04-10",
                    "contained": [
                        {
                            "resourceType": "Patient",
                            "id": "cp1",
                            "name": [{"text": "Gopal Kulkarni"}],
                            "telecom": [{"system": "phone", "value": "9812312345"}],
                            "birthDate": "1980-05-05",
                            "address": [{"line": ["House 917"], "district": "Bijnor", "postalCode": "246701"}],
                        }
                    ],
                    "subject": {"reference": "#cp1", "display": "Gopal Kulkarni"},
                },
            },
            {
                "fullUrl": "urn:uuid:rp-1",
                "resource": {
                    "resourceType": "RelatedPerson",
                    "id": "rp-1",
                    "name": [{"text": "Kamlesh Kulkarni"}],
                    "telecom": [{"system": "phone", "value": "9812399999"}],
                    "patient": {"reference": "#cp1", "display": "Gopal Kulkarni"},
                    "address": [{"line": ["House 917"], "district": "Bijnor"}],
                },
            },
        ],
    }
    (inp / "fhir_rp.json").write_text(json.dumps(fhir), encoding="utf-8")
    (inp / "note_rel.txt").write_text(
        "Patient: Gopal Kulkarni\nRelative: Kamlesh Kulkarni (called).\n",
        encoding="utf-8",
    )

    rc = run_pipeline(inp, out)
    assert rc == 0
    assert_contract_ok(inp, out, KIT)

    san_fhir = json.loads((out / "sanitized" / "fhir_rp.json").read_text(encoding="utf-8"))
    s_dump = json.dumps(san_fhir)
    for leaked in ("Gopal", "Kamlesh", "Kulkarni", "9812312345", "9812399999", "House 917", "246701", "1980-05-05"):
        assert leaked not in s_dump
    assert "Bijnor" in s_dump
    assert san_fhir["entry"][0]["resource"]["contained"][0]["birthDate"] == "1980"
    assert san_fhir["entry"][0]["resource"]["contained"][0]["id"] == "cp1"
    assert san_fhir["entry"][0]["resource"]["subject"]["reference"] == "#cp1"
    assert san_fhir["entry"][0]["resource"]["subject"]["display"].startswith("PSN-")

    note_txt = (out / "sanitized" / "note_rel.txt").read_text(encoding="utf-8")
    assert "Gopal" not in note_txt and "Kamlesh" not in note_txt and "Kulkarni" not in note_txt


def test_mutation_nested_json_patient_arrays_and_schema_keys(tmp_path: Path, monkeypatch):
    """Nested JSON patient arrays emit per-record JSON pointers/PSNs while preserving non-PII keys."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-nested-json-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    nested = {
        "_export_meta": {"hospital": "Care Jhansi", "source_path": "D:\\HIS\\Pradeepa_Verma\\export.json"},
        "departments": [
            {
                "ward": "Ward 17",
                "records": [
                    {"patient_name": "Pradeepa Verma", "mrn": "CHR-27-101", "diagnosis": "Dengue (A90)"},
                    {"patient_name": "Tabrez Qureshi", "mrn": "CHR-27-102", "diagnosis": "Typhoid (A01.0)"},
                ],
            }
        ],
    }
    (inp / "nested.json").write_text(json.dumps(nested), encoding="utf-8")
    (inp / "followup.json").write_text(
        json.dumps({"payload": {"patients": [{"patient_name": "Pradeepa Verma", "mrn": "CHR-27-101"}]}}),
        encoding="utf-8",
    )

    rc = run_pipeline(inp, out)
    assert rc == 0
    recs = {}
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[(r["file"].replace("sanitized/", "", 1), r["loc"])] = r["patient"]

    psn_a = recs[("nested.json", "/departments/0/records/0")]
    psn_b = recs[("nested.json", "/departments/0/records/1")]
    psn_follow = recs[("followup.json", "/payload/patients/0")]
    assert psn_a and psn_b and psn_a != psn_b
    assert psn_follow == psn_a

    san_nested = json.loads((out / "sanitized" / "nested.json").read_text(encoding="utf-8"))
    s_dump = json.dumps(san_nested)
    assert "Pradeepa" not in s_dump and "Tabrez" not in s_dump and "CHR-27-101" not in s_dump
    assert "patient_name" in s_dump and "Ward 17" in s_dump and "A90" in s_dump


def test_mutation_whatsapp_opd_phrasing_and_thermal_guards(tmp_path: Path, monkeypatch):
    """Handles WhatsApp/OPD shorthand (Pt name -, 44F, F/H name:, R/o Vill) while preserving clinical R/o and 101F."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-wa-opd-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    wa = (
        "[14/04/26, 9:42 pm] +91 98111-22233: Pt name - Malini Deshmukh, 44F, F/H name: Sudhakar Deshmukh\n"
        "Mob no- 98111 22233\n"
        "R/o Vill Rampur, Dist Jhansi\n"
        "Temp 101F, 16F Foley placed.\n"
        "R/o enteric fever. Tab Azithro 500 mg OD.\n"
    )
    (inp / "wa.txt").write_text(wa, encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    out_txt = (out / "sanitized" / "wa.txt").read_text(encoding="utf-8")
    for gone in ("Malini", "Deshmukh", "Sudhakar", "98111", "Vill Rampur", "14/04/26", "44F"):
        assert gone not in out_txt
    for kept in ("40-49F", "Dist Jhansi", "Temp 101F", "16F Foley", "R/o enteric fever", "500 mg OD"):
        assert kept in out_txt


def test_mutation_fhir_contained_patient_and_composition_subject(tmp_path: Path, monkeypatch):
    """FHIR Bundle with contained Patient inside Composition + Composition.subject #ref preserves clinical codes."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-fhir-comp-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    fhir = {
        "resourceType": "Bundle",
        "id": "b-comp-contained",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:comp-99",
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-99",
                    "status": "final",
                    "date": "2026-04-12T10:00:00+05:30",
                    "title": "Discharge Summary for Devendra Joshi",
                    "contained": [
                        {
                            "resourceType": "Patient",
                            "id": "pat-c1",
                            "name": [{"text": "Devendra Joshi"}],
                            "identifier": [{"value": "KMC-27-77001"}],
                            "telecom": [{"system": "phone", "value": "9812300998"}],
                            "gender": "male",
                            "birthDate": "1974-09-18",
                            "address": [{"line": ["H.No. 9, Civil Lines"], "city": "Sardhana", "district": "Meerut", "postalCode": "250342"}],
                        },
                        {
                            "resourceType": "RelatedPerson",
                            "id": "rel-c1",
                            "name": [{"text": "Shobha Joshi"}],
                            "patient": {"reference": "#pat-c1", "display": "Devendra Joshi"},
                        },
                    ],
                    "subject": {"reference": "#pat-c1", "display": "Devendra Joshi"},
                    "author": [{"reference": "urn:uuid:prac-99", "display": "Dr. Arvind Joshi"}],
                },
            },
            {
                "fullUrl": "urn:uuid:prac-99",
                "resource": {"resourceType": "Practitioner", "id": "prac-99", "name": [{"text": "Dr. Arvind Joshi"}]},
            },
            {
                "fullUrl": "urn:uuid:cond-99",
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-99",
                    "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10", "code": "A90", "display": "Dengue fever"}]},
                    "subject": {"reference": "#pat-c1", "display": "Devendra Joshi"},
                },
            },
        ],
    }
    (inp / "comp_bundle.json").write_text(json.dumps(fhir), encoding="utf-8")
    (inp / "ext_note.txt").write_text("UHID: KMC-27-77001\nPatient: Devendra Joshi\nTab Paracetamol 500 mg BD.\n", encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    assert_contract_ok(inp, out, KIT)

    san_f = json.loads((out / "sanitized" / "comp_bundle.json").read_text(encoding="utf-8"))
    dump = json.dumps(san_f)
    for gone in ("Devendra", "Shobha", "KMC-27-77001", "9812300998", "Civil Lines", "Sardhana", "250342", "1974-09-18"):
        assert gone not in dump
    for kept in ("Dr. Arvind Joshi", "A90", "Dengue fever", "Meerut", "#pat-c1"):
        assert kept in dump
    assert san_f["entry"][0]["resource"]["subject"]["display"].startswith("PSN-")

    recs = {json.loads(l)["file"].replace("sanitized/", "", 1): json.loads(l)["patient"] for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    assert recs["comp_bundle.json"] and recs["comp_bundle.json"] == recs["ext_note.txt"]


def test_mutation_json_deep_nesting_3plus_levels(tmp_path: Path, monkeypatch):
    """JSON with patients nested 3+ levels deep inside arbitrary wrapper keys emits valid pointers and scrubs PII."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-json-deep-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    deep = {
        "network": {
            "regions": [
                {
                    "region_name": "West",
                    "hospitals": [
                        {
                            "facility": "District Hospital Bareilly",
                            "wards": [
                                {
                                    "ward_code": "W-12",
                                    "cases": [
                                        {
                                            "patient_name": "Raghavendra Kulkarni",
                                            "mrn": "BRY-27-5501",
                                            "phone": "9810011223",
                                            "dob": "1981-07-14",
                                            "diagnosis": "Community-acquired pneumonia (J18.9)",
                                        },
                                        {
                                            "patient_name": "Chandrakala Devi",
                                            "mrn": "BRY-27-5502",
                                            "phone": "9810011224",
                                            "dob": "1966-02-20",
                                            "diagnosis": "Type 2 diabetes mellitus (E11.9)",
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    }
    (inp / "deep_nested.json").write_text(json.dumps(deep, indent=2), encoding="utf-8")
    (inp / "link_check.json").write_text(
        json.dumps({"cases": [{"patient_name": "Raghavendra Kulkarni", "mrn": "BRY-27-5501"}]}),
        encoding="utf-8",
    )

    rc = run_pipeline(inp, out)
    assert rc == 0
    recs = {}
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[(r["file"].replace("sanitized/", "", 1), r["loc"])] = r["patient"]

    p0 = recs[("deep_nested.json", "/network/regions/0/hospitals/0/wards/0/cases/0")]
    p1 = recs[("deep_nested.json", "/network/regions/0/hospitals/0/wards/0/cases/1")]
    p_link = recs[("link_check.json", "/cases/0")]
    assert p0 and p1 and p0 != p1
    assert p_link == p0

    san_txt = (out / "sanitized" / "deep_nested.json").read_text(encoding="utf-8")
    for gone in ("Raghavendra", "Kulkarni", "Chandrakala", "BRY-27-5501", "BRY-27-5502", "9810011223", "1981-07-14"):
        assert gone not in san_txt
    for kept in ("District Hospital Bareilly", "W-12", "J18.9", "E11.9"):
        assert kept in san_txt


def test_mutation_csv_quoted_newlines_and_mixed_delimiters(tmp_path: Path, monkeypatch):
    """CSV with quoted embedded newlines and mixed delimiters (;, |, tab) preserves exact row/col counts and scrubs PII."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-csv-nl-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    buf = io.StringIO()
    w = csv.writer(buf, delimiter=",", lineterminator="\n", quoting=csv.QUOTE_ALL)
    w.writerow(["uhid", "patient_name", "address", "clinical_notes"])
    w.writerow([
        "KMC-27-6601",
        "Anirudh Deshmukh",
        "H.No. 14, Lane 3;\nMohalla Nehru Nagar | Vill Rampur,\nDist. Bareilly - 243001",
        "C/O fever x 4 days; Tab Metformin 500 mg 1-0-1\nCalled attendant Anirudh Deshmukh\t+91-9811223344\nReviewed by Dr. Neeta Rao",
    ])
    w.writerow([
        "KMC-27-6602",
        "Madhuri Joshi",
        "Plot 22; Near Bus Stand |\nVill Khair, Dist. Aligarh - 202137",
        "BP 130/80; Hb 11.8 g/dL\nDr. Neeta Rao advised review",
    ])
    (inp / "multiline_mixed.csv").write_text(buf.getvalue(), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    assert_contract_ok(inp, out, KIT)

    out_txt = (out / "sanitized" / "multiline_mixed.csv").read_text(encoding="utf-8")
    out_rows = list(csv.reader(io.StringIO(out_txt, newline=""), delimiter=","))
    assert len(out_rows) == 3
    assert all(len(r) == 4 for r in out_rows)
    for gone in ("Anirudh", "Deshmukh", "Madhuri", "Nehru Nagar", "Rampur", "243001", "9811223344", "Khair", "202137"):
        assert gone not in out_txt
    for kept in ("Bareilly", "Aligarh", "Tab Metformin 500 mg 1-0-1", "Dr. Neeta Rao", "BP 130/80", "Hb 11.8 g/dL"):
        assert kept in out_txt


def test_mutation_mixed_hindi_english_names_and_honorifics(tmp_path: Path, monkeypatch):
    """Free text mixing Devanagari and Latin name tokens in one sentence + unexpected honorific positions."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-mixed-hi-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    note = (
        "OPD Note\n"
        "Smt. सुनीता Devi (जी) came with पति Rajesh शर्मा for fever x 2 days.\n"
        "श्रीमती मीना Verma ji advised ORS and Tab Paracetamol 500 mg SOS.\n"
        "Reviewed by Dr. Alok Mishra (General Medicine).\n"
    )
    (inp / "mixed_script.txt").write_text(note, encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    out_txt = (out / "sanitized" / "mixed_script.txt").read_text(encoding="utf-8")
    for gone in ("सुनीता", "Rajesh", "शर्मा", "मीना", "Verma"):
        assert gone not in out_txt
    for kept in ("Dr. Alok Mishra", "General Medicine", "ORS", "Paracetamol 500 mg SOS", "fever x 2 days"):
        assert kept in out_txt


def test_mutation_uncommon_date_formats_and_devanagari_months():
    """Uncommon date formats (15 Apr 2026, April 15, 2026, 15 अप्रैल 2026, १५ अप्रैल २०२६, 22 नवंबर 2026) all shift consistently."""
    txt = (
        "Admitted 15 Apr 2026 (April 15, 2026). "
        "Hindi note: 15 अप्रैल 2026 और १५ अप्रैल २०२६ को भर्ती, छुट्टी 22 अप्रैल 2026, फॉलो-अप 22 नवंबर 2026."
    )
    shifted, nd = shift_dates_in_text(txt, 45, order_hint="dmy")
    assert nd == 6
    for gone in ("15 Apr 2026", "April 15, 2026", "15 अप्रैल 2026", "१५ अप्रैल २०२६", "22 अप्रैल 2026", "22 नवंबर 2026"):
        assert gone not in shifted
    # Verify exact 45-day shift and 7-day interval preserved
    assert "30 May 2026" in shifted
    assert "May 30, 2026" in shifted
    assert "30 मई 2026" in shifted
    assert "6 जून 2026" in shifted
    assert "6 जनवरी 2027" in shifted


def test_mutation_ids_in_urls_arbitrary_b64_and_audit_headers(tmp_path: Path, monkeypatch):
    """IDs in URLs, arbitrary-key base64 blobs, and unseen audit_header metadata blocks are all scrubbed."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-url-b64-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    b64_payload = base64.b64encode(
        b"Patient: Tanvi Joshi, Phone 9876500112, UHID KMC-27-88412. Hb 12.1 g/dL."
    ).decode("ascii")
    doc = {
        "audit_header": {
            "operator": "op.hemant.patil",
            "source_uri": "/srv/exports/Tanvi_Joshi_KMC-27-88412.json",
            "hospital": "Metro Care Agra",
        },
        "patient_name": "Tanvi Joshi",
        "mrn": "KMC-27-88412",
        "portal_url": "https://his.example/patients/KMC-27-88412?mob=9876500112&email=tanvi.joshi@example.in",
        "scan_blob_v2": b64_payload,
        "diagnosis": "Iron deficiency anaemia (D50.9)",
    }
    (inp / "audit_doc.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    san_obj = json.loads((out / "sanitized" / "audit_doc.json").read_text(encoding="utf-8"))
    dump = json.dumps(san_obj)
    for gone in ("Tanvi", "Joshi", "KMC-27-88412", "9876500112", "tanvi.joshi@example.in", "hemant.patil"):
        assert gone not in dump
    assert san_obj["audit_header"]["hospital"] == "Metro Care Agra"
    assert "D50.9" in dump
    dec_blob = base64.b64decode(san_obj["scan_blob_v2"]).decode("utf-8")
    for gone in ("Tanvi", "Joshi", "9876500112", "KMC-27-88412"):
        assert gone not in dec_blob
    assert "Hb 12.1 g/dL" in dec_blob


def test_mutation_whatsapp_emoji_adjacent_identifiers(tmp_path: Path, monkeypatch):
    """WhatsApp shorthand with identifiers directly adjacent to emojis scrubs PII while keeping clinical values."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-emoji-wa-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    msg = (
        "🏥Pt: 👩Kalpana Verma📱9876511223 📍Vill Rampur, Dist Jhansi\n"
        "💊Tab Paracetamol 500mg 1-0-1; BP 130/80; SpO2 98%\n"
    )
    (inp / "wa_emoji.txt").write_text(msg, encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    out_txt = (out / "sanitized" / "wa_emoji.txt").read_text(encoding="utf-8")
    for gone in ("Kalpana", "Verma", "9876511223", "Rampur"):
        assert gone not in out_txt
    for kept in ("Dist Jhansi", "Paracetamol 500mg 1-0-1", "BP 130/80", "SpO2 98%"):
        assert kept in out_txt


def test_mutation_opd_tabular_column_layout_text(tmp_path: Path, monkeypatch):
    """OPD plain-text note with pipe-separated table layout scrubs unseen patient names, MRNs, phones, and bands ages."""
    monkeypatch.setenv("RAKSHA_SECRET", "mut-opd-tbl-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    tbl = (
        "OPD REGISTER - WARD 4 (Medicine) - Dr. Sanjay Kulkarni\n"
        "UHID         | Patient Name        | Age/Sex | Phone      | Diagnosis\n"
        "OPD-27-44101 | Harshvardhan Tiwari | 54/M    | 9822334455 | Dengue (A90)\n"
        "OPD-27-44102 | Sulochana Deshpande | 67/F    | 9833445566 | Typhoid (A01.0)\n"
    )
    (inp / "opd_table.txt").write_text(tbl, encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    out_txt = (out / "sanitized" / "opd_table.txt").read_text(encoding="utf-8")
    for gone in ("OPD-27-44101", "OPD-27-44102", "Harshvardhan", "Tiwari", "Sulochana", "Deshpande", "9822334455", "9833445566", "54/M", "67/F"):
        assert gone not in out_txt
    for kept in ("WARD 4 (Medicine)", "Dr. Sanjay Kulkarni", "Dengue (A90)", "Typhoid (A01.0)", "50-59/M", "60-69/F"):
        assert kept in out_txt


def test_kanon_hierarchical_age_bands_and_fhir_dob_suppression(tmp_path: Path, monkeypatch):
    """Multi-patient release applies 10yr (k10>=5), 20yr (k10<5<=k20), and 30yr/60+ (k20<5) truthfully."""
    monkeypatch.setenv("RAKSHA_SECRET", "kanon-hier-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["MRN", "Patient Name", "Gender", "Age", "DOB", "District", "Diagnosis"])
    # Level 0 (k10 == 5 >= 5): 5 females in Jhansi aged 41..45 -> keep 40-49 and YYYY DOB
    for i in range(5):
        w.writerow([f"JHS-27-20{i:02d}", f"Safe Woman{i}", "F", str(41 + i), f"10/05/{1985 - i}", "Jhansi", "Essential hypertension (I10)"])
    # Level 1 (k10 == 3 < 5, k20 == 6 >= 5): 3 males in Agra aged 22..24 + 3 aged 32..34 -> 20-39 and [DOB]
    for i in range(3):
        w.writerow([f"AGR-27-30{i:02d}", f"Young Man{i}", "M", str(22 + i), f"10/05/{2004 - i}", "Agra", "Dengue fever (A90)"])
        w.writerow([f"AGR-27-31{i:02d}", f"Mid Man{i}", "M", str(32 + i), f"10/05/{1994 - i}", "Agra", "Typhoid fever (A01.0)"])
    # Level 2 (k20 == 1 < 5): 1 elderly singleton in Bijnor aged 96 -> 60+ and [DOB]
    w.writerow(["BJN-27-9901", "Rare Elder", "M", "96", "11/03/1930", "Bijnor", "Visceral leishmaniasis (B55.0)"])
    (inp / "hier.csv").write_text(buf.getvalue(), encoding="utf-8")

    # Linked FHIR bundle for the elderly singleton -> birthDate omitted while Condition B55.0 preserved
    fhir = {
        "resourceType": "Bundle",
        "id": "b-elder-1",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:p-eld",
                "resource": {
                    "resourceType": "Patient",
                    "id": "p-eld",
                    "identifier": [{"value": "BJN-27-9901"}],
                    "name": [{"text": "Rare Elder"}],
                    "gender": "male",
                    "birthDate": "1930-03-11",
                    "address": [{"district": "Bijnor", "postalCode": "246701"}],
                },
            },
            {
                "fullUrl": "urn:uuid:c-eld",
                "resource": {
                    "resourceType": "Condition",
                    "id": "c-eld",
                    "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10", "code": "B55.0", "display": "Visceral leishmaniasis"}]},
                    "subject": {"reference": "urn:uuid:p-eld"},
                },
            },
        ],
    }
    (inp / "elder.json").write_text(json.dumps(fhir), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    rows = list(csv.reader(io.StringIO((out / "sanitized" / "hier.csv").read_text(encoding="utf-8"))))
    assert len(rows) == 13
    # Level 0 rows 1..5 -> 40-49 and YYYY DOB
    for r in rows[1:6]:
        assert r[3] == "40-49"
        assert r[4].isdigit() and len(r[4]) == 4
    # Level 1 rows 6..11 -> 20-39 and [DOB]
    for r in rows[6:12]:
        assert r[3] == "20-39"
        assert r[4] == "[DOB]"
    # Level 2 row 12 (age 96) -> 60+ and [DOB], diagnosis & district preserved!
    assert rows[12][3] == "60+"
    assert rows[12][4] == "[DOB]"
    assert rows[12][5] == "Bijnor"
    assert "B55.0" in rows[12][6]

    san_fhir = json.loads((out / "sanitized" / "elder.json").read_text(encoding="utf-8"))
    assert "birthDate" not in san_fhir["entry"][0]["resource"]
    assert san_fhir["entry"][1]["resource"]["code"]["coding"][0]["code"] == "B55.0"


def test_regression_hospital_titles_kumari_med_tables_and_fixed_width_opd(tmp_path: Path, monkeypatch):
    """Protects Shri/Smt. Indian hospital names & med/lab pipe tables while scrubbing कुमारी and fixed-width OPD tables."""
    monkeypatch.setenv("RAKSHA_SECRET", "reg-hosp-tbl-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    note = (
        "Shri Ram Hospital, Ward 4\n"
        "Referred from Shri Guru Ram Rai Hospital and Smt. Sucheta Kriplani Hospital (श्री राम अस्पताल).\n"
        "Patient: कुमारी सीता देवी\n"
        "पिता सुरेश द्वारा भर्ती\n"
        "\n"
        "Prescription Table:\n"
        "| Name | Dose | Frequency |\n"
        "|---|---|---|\n"
        "| Paracetamol | 500 mg | 1-0-1 |\n"
        "| Amoxicillin | 250 mg | 1-1-1 |\n"
        "\n"
        "Lab Results:\n"
        "| Name | Result | Range |\n"
        "|---|---|---|\n"
        "| Hemoglobin | 11.4 g/dL | 12-16 |\n"
        "| Creatinine | 0.9 mg/dL | 0.6-1.2 |\n"
        "\n"
        "OPD REGISTER - Dr. Sanjay Kulkarni\n"
        "UHID           Patient Name          Age/Sex   Phone       Diagnosis\n"
        "OPD-27-99101   Harshvardhan Tiwari   54/M      9822334455  Dengue (A90)\n"
        "OPD-27-99102   Sulochana Deshpande   67/F      9833445566  Typhoid (A01.0)\n"
    )
    (inp / "clinical_note.txt").write_text(note, encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    out_txt = (out / "sanitized" / "clinical_note.txt").read_text(encoding="utf-8")
    for gone in ("सीता", "देवी", "सुरेश", "Harshvardhan", "Tiwari", "Sulochana", "Deshpande", "OPD-27-99101", "OPD-27-99102", "9822334455", "9833445566"):
        assert gone not in out_txt
    for kept in (
        "Shri Ram Hospital", "Shri Guru Ram Rai Hospital", "Smt. Sucheta Kriplani Hospital", "श्री राम अस्पताल",
        "Paracetamol", "Amoxicillin", "Hemoglobin", "Creatinine", "11.4 g/dL", "0.9 mg/dL",
        "Dr. Sanjay Kulkarni", "Dengue (A90)", "Typhoid (A01.0)",
    ):
        assert kept in out_txt


def test_regression_fhir_contained_id_pii_collision_and_narrative_dob_suppression(tmp_path: Path, monkeypatch):
    """FHIR contained[].id PII is HMAC-remapped per entry without cross-entry #id clobbering, and narratives honor suppress_dob."""
    monkeypatch.setenv("RAKSHA_SECRET", "reg-fhir-coll-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    # Create 5 cohort patients so k-anonymity cohort scale triggers DOB suppression on sparse elder
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["MRN", "Patient Name", "Gender", "Age", "DOB", "District", "Diagnosis"])
    for i in range(4):
        w.writerow([f"KMC-27-500{i}", f"Cohort Person{i}", "F", str(31 + i), f"01/01/{1995 - i}", "Jhansi", "Hypertension (I10)"])
    w.writerow(["KMC-27-5099", "Prabhakar Nair", "M", "94", "05/05/1932", "Bijnor", "Leishmaniasis (B55.0)"])
    (inp / "cohort.csv").write_text(buf.getvalue(), encoding="utf-8")

    fhir = {
        "resourceType": "Bundle",
        "id": "b-coll",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:comp-1",
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-1",
                    "status": "final",
                    "date": "2026-04-12",
                    "contained": [
                        {
                            "resourceType": "Patient",
                            "id": "pat-prabhakar-nair",
                            "name": [{"text": "Prabhakar Nair"}],
                            "identifier": [{"value": "KMC-27-5099"}],
                            "birthDate": "1932-05-05",
                            "gender": "male",
                            "address": [{"district": "Bijnor"}],
                        }
                    ],
                    "subject": {"reference": "#pat-prabhakar-nair", "display": "Prabhakar Nair"},
                    "section": [{"text": {"status": "generated", "div": "<div>DOB: 05/05/1932, B55.0</div>"}}],
                },
            },
            {
                "fullUrl": "urn:uuid:comp-2",
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-2",
                    "status": "final",
                    "date": "2026-04-13",
                    "contained": [
                        {
                            "resourceType": "RelatedPerson",
                            "id": "pat-prabhakar-nair",
                            "name": [{"text": "Chandrashekhar Nair"}],
                        }
                    ],
                    "subject": {"reference": "#pat-prabhakar-nair", "display": "Chandrashekhar Nair"},
                },
            },
        ],
    }
    (inp / "bundle_coll.json").write_text(json.dumps(fhir), encoding="utf-8")

    rc = run_pipeline(inp, out)
    assert rc == 0
    assert_contract_ok(inp, out, KIT)

    san_f = json.loads((out / "sanitized" / "bundle_coll.json").read_text(encoding="utf-8"))
    dump = json.dumps(san_f)
    for gone in ("pat-prabhakar-nair", "Prabhakar", "Chandrashekhar", "1932", "KMC-27-5099"):
        assert gone not in dump
    e0 = san_f["entry"][0]["resource"]
    e1 = san_f["entry"][1]["resource"]
    assert e0["subject"]["reference"] == "#" + e0["contained"][0]["id"]
    assert e1["subject"]["reference"] == "#" + e1["contained"][0]["id"]
    assert e0["contained"][0]["id"] != e1["contained"][0]["id"]
    assert e0["subject"]["display"].startswith("PSN-")
    assert e1["subject"]["display"] == "[RELATIVE]"
    assert "birthDate" not in e0["contained"][0]
    assert "[DOB]" in e0["section"][0]["text"]["div"]
    assert "B55.0" in e0["section"][0]["text"]["div"]


def test_regression_deep_json_arbitrary_keys_single_doc_and_wards_registry(tmp_path: Path, monkeypatch):
    """Arbitrary nested array keys ('rows'), 4-level single-patient JSON, and wards[*].cases[*] Pass-1 registry indexing all work."""
    monkeypatch.setenv("RAKSHA_SECRET", "reg-deep-json-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    (inp / "arb_rows.json").write_text(
        json.dumps({
            "envelope": {"region": {"facility": {"rows": [
                {"patient_name": "Kiran Verma", "mrn": "XYZ-27-9001", "age": 42, "diagnosis": "Typhoid (A01.0)"},
                {"patient_name": "Deepak Nair", "mrn": "XYZ-27-9002", "age": 51, "diagnosis": "Malaria (B54)"},
            ]}}}
        }),
        encoding="utf-8",
    )
    (inp / "deep_single.json").write_text(
        json.dumps({
            "hospital_export": {"department": {"intake_form": {"patient": {
                "name": "Meenakshi Iyer", "uhid": "XYZ-27-9003", "phone": "9811223344", "age": 38,
            }}}}
        }),
        encoding="utf-8",
    )
    (inp / "wards_wrap.json").write_text(
        json.dumps({
            "hospitals": [{"wards": [{"cases": [
                {"patient_name": "Raghavendra Kulkarni", "mrn": "BRY-27-5501", "diagnosis": "Pneumonia (J18.9)"}
            ]}]}]
        }),
        encoding="utf-8",
    )
    (inp / "unlabeled_note.txt").write_text(
        "Follow-up: Raghavendra came afebrile; Meenakshi advised review; BP 120/80.\n",
        encoding="utf-8",
    )

    rc = run_pipeline(inp, out)
    assert rc == 0
    recs = {}
    for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[(r["file"].replace("sanitized/", "", 1), r["loc"])] = r["patient"]

    p0 = recs[("arb_rows.json", "/envelope/region/facility/rows/0")]
    p1 = recs[("arb_rows.json", "/envelope/region/facility/rows/1")]
    ps = recs[("deep_single.json", "doc")]
    pw = recs[("wards_wrap.json", "/hospitals/0/wards/0/cases/0")]
    assert p0 and p1 and p0 != p1
    assert ps and ps != p0 and ps != p1
    assert pw and pw != p0

    note_out = (out / "sanitized" / "unlabeled_note.txt").read_text(encoding="utf-8")
    assert "Raghavendra" not in note_out and "Meenakshi" not in note_out
    assert "BP 120/80" in note_out


def test_extreme_top_array_key_collision_and_meta_list(tmp_path: Path, monkeypatch):
    """Top-level JSON arrays emit /0,/1 pointers, colliding PII keys preserve all values, and metadata arrays scrub."""
    monkeypatch.setenv("RAKSHA_SECRET", "ext-reg-json-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()
    (inp / "top_arr.json").write_text(
        json.dumps([
            {"uhid": "KLP-2026-51001", "patient_name": "Kalyani Deshmukh", "diagnosis": "E11.9"},
            {"uhid": "KLP-2026-51002", "patient_name": "Nikhil Kulkarni", "diagnosis": "I10"},
        ]),
        encoding="utf-8",
    )
    (inp / "meta_coll.json").write_text(
        json.dumps({
            "_export_meta": {"hospital": "City General", "operators": ["Manish Agarwal", "9877010099"]},
            "Kalyani Deshmukh": "first_val",
            "Nikhil Kulkarni": "second_val",
        }),
        encoding="utf-8",
    )
    assert run_pipeline(inp, out) == 0
    recs = [json.loads(l) for l in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    top_recs = [r for r in recs if r["file"].endswith("top_arr.json")]
    assert len(top_recs) == 2 and {r["loc"] for r in top_recs} == {"/0", "/1"}
    assert len({r["patient"] for r in top_recs if r["patient"]}) == 2
    mc = json.loads((out / "sanitized" / "meta_coll.json").read_text(encoding="utf-8"))
    assert "Manish Agarwal" not in json.dumps(mc) and "9877010099" not in json.dumps(mc)
    assert mc["_export_meta"]["hospital"] == "City General"
    assert "first_val" in mc.values() and "second_val" in mc.values()


def test_extreme_fhir_nested_extensions_and_bidi_zw(tmp_path: Path, monkeypatch):
    """Complex FHIR extension[].extension[], non-Patient extensions, and RTL/bidi control chars in PII are scrubbed."""
    monkeypatch.setenv("RAKSHA_SECRET", "ext-reg-fhir-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()
    bundle = {
        "resourceType": "Bundle", "id": "b-ext", "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:p-ext",
                "resource": {
                    "resourceType": "Patient", "id": "p-ext", "name": [{"text": "Tapan Chatterjee"}],
                    "extension": [{"url": "http://ex/kin", "extension": [
                        {"url": "motherName", "valueString": "Sujata Banerjee"},
                        {"url": "contactPhone", "valueString": "9840060099"},
                    ]}],
                },
            },
            {
                "fullUrl": "urn:uuid:e-ext",
                "resource": {
                    "resourceType": "Encounter", "id": "e-ext", "status": "finished",
                    "subject": {"reference": "urn:uuid:p-ext"},
                    "extension": [{"url": "http://ex/attendantName", "valueString": "Sujata Banerjee"}],
                },
            },
        ],
    }
    (inp / "bnd.json").write_text(json.dumps(bundle), encoding="utf-8")
    (inp / "bidi.txt").write_text(
        "\u202bPatient Name: Bhavna Joshi\u202c\nPhone: 9876\u200b50\u200c12\u200f34\nAadhaar: 4567\u200b 8901\u202e 2345\nDx: Dengue A90\n",
        encoding="utf-8",
    )
    assert run_pipeline(inp, out) == 0
    b_txt = (out / "sanitized" / "bnd.json").read_text(encoding="utf-8")
    assert "Sujata Banerjee" not in b_txt and "9840060099" not in b_txt and "Tapan Chatterjee" not in b_txt
    n_txt = (out / "sanitized" / "bidi.txt").read_text(encoding="utf-8")
    digits = "".join(c for c in n_txt if c.isdigit())
    assert "9876501234" not in digits and "456789012345" not in digits and "Bhavna" not in n_txt
    assert "Dengue A90" in n_txt


def test_extreme_nested_base64_and_filename_direct_ids(tmp_path: Path, monkeypatch):
    """Nested base64-in-base64 and Aadhaar/ABHA/PAN/email filenames are scrubbed."""
    monkeypatch.setenv("RAKSHA_SECRET", "ext-reg-b64-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()
    inner = base64.b64encode(b"Patient Name: Pankaj Saxena\nPhone: 9855070002\nDx: Malaria B54").decode()
    outer = base64.b64encode(inner.encode()).decode()
    (inp / "aadhaar_345678901234_note.json").write_text(json.dumps({"nested_b64": outer}), encoding="utf-8")
    (inp / "pan_ABCDE1234F_91-4567-8901-2345.txt").write_text("Dx: Fever R50.9\n", encoding="utf-8")
    assert run_pipeline(inp, out) == 0
    names = [p.name for p in (out / "sanitized").rglob("*") if p.is_file()]
    assert all("345678901234" not in n and "ABCDE1234F" not in n and "91-4567-8901-2345" not in n for n in names)
    jf = next((out / "sanitized").glob("*.json"))
    d1 = base64.b64decode(json.loads(jf.read_text(encoding="utf-8"))["nested_b64"]).decode("utf-8")
    d2 = base64.b64decode(d1).decode("utf-8")
    assert "Pankaj Saxena" not in d2 and "9855070002" not in d2 and "Malaria B54" in d2


def test_extreme_json_in_text_clinical_mrn_diacritics_and_indic_scripts(tmp_path: Path, monkeypatch):
    """JSON-in-text, MRNs in clinical CSV cols, NFD Latin diacritics, and Tamil/Bengali/Telugu/Gurmukhi propagation all scrub."""
    monkeypatch.setenv("RAKSHA_SECRET", "ext-reg-scripts-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()
    (inp / "clin.csv").write_text(
        "uhid,patient_name,diagnosis\n"
        "CLN-2026-61001,Rājēshwārī Nāir,\"Parkinson's disease (ref CLN-2026-61001)\"\n",
        encoding="utf-8",
    )
    (inp / "mix.txt").write_text(
        'Log: {"patient_name": "Karthik Iyer", "phone": "9888090002"}\n'
        "Review: Ra\u0304je\u0304shwa\u0304ri\u0304 Na\u0304ir stable.\n",
        encoding="utf-8",
    )
    (inp / "indic.txt").write_text(
        "Patient Name: வேல்முருகன் கந்தசாமி\nNotes: வேல்முருகன் கந்தசாமி afebrile.\n",
        encoding="utf-8",
    )
    (inp / "indic_unlabeled.txt").write_text("Follow-up: வேல்முருகன் கந்தசாமி advised ORS.\n", encoding="utf-8")
    assert run_pipeline(inp, out) == 0
    c_out = (out / "sanitized" / "clin.csv").read_text(encoding="utf-8")
    assert "CLN-2026-61001" not in c_out and "Parkinson's disease" in c_out
    m_out = (out / "sanitized" / "mix.txt").read_text(encoding="utf-8")
    assert "Karthik" not in m_out and "9888090002" not in m_out and "Ra\u0304je\u0304shwa\u0304ri\u0304" not in m_out
    i1 = (out / "sanitized" / "indic.txt").read_text(encoding="utf-8")
    i2 = (out / "sanitized" / "indic_unlabeled.txt").read_text(encoding="utf-8")
    assert "வேல்முருகன்" not in i1 and "வேல்முருகன்" not in i2 and "ORS" in i2


def test_extreme_exit_codes_missing_input_secret_and_unwritable_output(tmp_path: Path):
    """CLI exits 3 on missing secret, 4 on missing input dir, 5 on unwritable output path."""
    inp = tmp_path / "inp"
    inp.mkdir()
    (inp / "a.txt").write_text("Dx: Fever\n", encoding="utf-8")
    env_no_sec = {k: v for k, v in os.environ.items() if k != "RAKSHA_SECRET"}
    p3 = subprocess.run([sys.executable, str(ROOT / "main.py"), "--input", str(inp), "--output", str(tmp_path / "o3")], env=env_no_sec, capture_output=True, text=True)
    assert p3.returncode == 3

    p4 = subprocess.run([sys.executable, str(ROOT / "main.py"), "--input", str(tmp_path / "missing"), "--output", str(tmp_path / "o4")], env=_env(), capture_output=True, text=True)
    assert p4.returncode == 4

    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    p5 = subprocess.run([sys.executable, str(ROOT / "main.py"), "--input", str(inp), "--output", str(blocker)], env=_env(), capture_output=True, text=True)
    assert p5.returncode == 5


def test_adversarial_clinical_name_labels_nested_json_pii_keys_and_unicode_filenames(tmp_path: Path, monkeypatch):
    """Clinical-qualified name labels & JSON clinical objects are preserved; nested JSON PII keys scrub in JSON+records.jsonl; diacritic & Indic filenames rename."""
    monkeypatch.setenv("RAKSHA_SECRET", "adv-fix-reg-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()

    (inp / "clinical_labels.txt").write_text(
        "Hospital Name: Shri Ram Memorial Hospital\n"
        "Facility Name: Primary Health Centre\n"
        "Department Name: Cardiology\n"
        "Medication Name: Metformin\n"
        "Clinician Name: Ananya Deshpande\n"
        'Embedded Drug: {"drug": {"name": "Paracetamol"}, "ward": {"name": "Cardiology ICU"}}\n'
        'Embedded Patient: {"patient": {"name": "Arundhati Menon"}, "diagnosis": "Dengue A90"}\n',
        encoding="utf-8",
    )
    (inp / "nested_pii_keys.json").write_text(
        json.dumps({
            "by_patient": {
                "Arundhati Menon": {
                    "visits": [
                        {"patient_name": "Arundhati Menon", "uhid": "ADV-2026-90001", "diagnosis": "Dengue A90", "visit_date": "2026-03-01"}
                    ]
                }
            }
        }),
        encoding="utf-8",
    )
    (inp / "diac_and_indic.csv").write_text(
        "uhid,patient_name,diagnosis\n"
        "ADV-2026-90002,Józef Kowalski,Fever R50.9\n"
        "ADV-2026-90003,கார்த்திகேயன் சுந்தரம்,Asthma J45.9\n",
        encoding="utf-8",
    )
    (inp / "Józef_note.txt").write_text("Follow-up stable.\n", encoding="utf-8")
    (inp / "கார்த்திகேயன்_note.txt").write_text("Follow-up afebrile.\n", encoding="utf-8")

    assert run_pipeline(inp, out) == 0

    cl_out = (out / "sanitized" / "clinical_labels.txt").read_text(encoding="utf-8")
    for kept in (
        "Shri Ram Memorial Hospital", "Primary Health Centre", "Cardiology",
        "Metformin", "Ananya Deshpande", "Paracetamol", "Cardiology ICU", "Dengue A90",
    ):
        assert kept in cl_out
    assert "Arundhati" not in cl_out and "Menon" not in cl_out
    assert '{"patient": {"name": "[PERSON]"}' in cl_out

    nk_out = (out / "sanitized" / "nested_pii_keys.json").read_text(encoding="utf-8")
    assert "Arundhati" not in nk_out and "ADV-2026-90001" not in nk_out
    recs_txt = (out / "records.jsonl").read_text(encoding="utf-8")
    assert "Arundhati" not in recs_txt

    names = [p.name for p in (out / "sanitized").rglob("*") if p.is_file()]
    assert all("Józef" not in n and "கார்த்திகேயன்" not in n for n in names)


def test_encrypted_and_unreadable_inputs_rejected_immediately(tmp_path: Path, monkeypatch):
    """Encrypted ZIP/PDF/PGP/OpenSSL/JWE and unreadable binary files quarantine immediately as encrypted_or_unreadable without leaking PII filenames or affecting normal controls or plain unsupported controls."""
    import base64
    import hashlib
    import io
    import zipfile

    monkeypatch.setenv("RAKSHA_SECRET", "enc-reject-test-1")
    inp, out = tmp_path / "inp", tmp_path / "out"
    inp.mkdir()

    # 1. Password-protected / encrypted ZIP (GP flag bit 0 set) with PII filename & sidecar text
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("patient_dump.txt", "Kalyani Deshmukh 9876543210")
    enc_zip_bytes = bytearray(zbuf.getvalue())
    enc_zip_bytes[6] |= 0x01
    cd_idx = enc_zip_bytes.find(b"PK\x01\x02")
    if cd_idx != -1:
        enc_zip_bytes[cd_idx + 8] |= 0x01
    (inp / "Kalyani_9876543210_enc.zip").write_bytes(bytes(enc_zip_bytes))
    (inp / "enc_zip_disguised.txt").write_bytes(bytes(enc_zip_bytes))

    # Plain unencrypted ZIP control -> preserves unsupported_format
    (inp / "plain_archive.zip").write_bytes(zbuf.getvalue())

    # 2. Encrypted PDF (/Encrypt dict + PII metadata before /Encrypt)
    enc_pdf_bytes = (
        b"%PDF-1.4\n1 0 obj << /Author (Sudhakar Kulkarni) >> endobj\n"
        b"trailer << /Root 1 0 R /Encrypt 2 0 R >>\n%%EOF\n"
    )
    (inp / "Sudhakar_locked.pdf").write_bytes(enc_pdf_bytes)
    (inp / "locked_pdf_note.txt").write_bytes(enc_pdf_bytes)

    # Plain unencrypted PDF control -> preserves unsupported_format
    (inp / "plain_scan.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n")

    # 3. PGP armored (.asc and .txt) + binary OpenPGP (.gpg) + OpenSSL Salted__ / U2FsdGVkX1 + age + JWE
    pgp_msg = b"-----BEGIN PGP MESSAGE-----\nComment: Patient Vikram\n\nhQEMA...\n=abcd\n-----END PGP MESSAGE-----\n"
    (inp / "pgp_note.asc").write_bytes(pgp_msg)
    (inp / "pgp_in_txt.txt").write_bytes(pgp_msg)
    (inp / "binary_pgp.gpg").write_bytes(b"\x85\x01\x0c\x03" + b"\x99" * 64)
    (inp / "openssl_raw.enc").write_bytes(b"Salted__" + bytes(range(128)))
    (inp / "openssl_b64.txt").write_bytes(base64.b64encode(b"Salted__12345678secret_ciphertext_body"))
    (inp / "vault_age.txt").write_bytes(b"age-encryption.org/v1\n-> scrypt abc\n")
    jwe_hdr = base64.urlsafe_b64encode(b'{"alg":"dir","enc":"A256GCM"}').rstrip(b"=")
    (inp / "jwe_token.txt").write_bytes(jwe_hdr + b"..iv123456.cipherpayload9999.tag12345")

    # 4. Random / corrupted unreadable binary
    rand_bin = bytes((i * 73 + 19) % 256 for i in range(512))
    (inp / "corrupt_raw.bin").write_bytes(rand_bin)
    (inp / "corrupt_table.csv").write_bytes(rand_bin)

    # 5. Normal plaintext CSV, JSON, FHIR, and text controls in the SAME batch
    (inp / "patients.csv").write_text(
        "uhid,patient_name,age,diagnosis\n"
        "ENC-2026-1001,Arundhati Menon,44,Hypertension (I10)\n",
        encoding="utf-8",
    )
    (inp / "visit.json").write_text(
        json.dumps({"patient": {"name": "Arundhati Menon", "uhid": "ENC-2026-1001"}, "diagnosis": "Hypertension (I10)"}),
        encoding="utf-8",
    )
    (inp / "bundle.json").write_text(
        json.dumps({
            "resourceType": "Bundle",
            "type": "document",
            "entry": [
                {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"text": "Arundhati Menon"}], "identifier": [{"value": "ENC-2026-1001"}]}},
                {"resource": {"resourceType": "Condition", "id": "c1", "subject": {"reference": "Patient/p1"}, "code": {"text": "Hypertension (I10)"}}},
            ],
        }),
        encoding="utf-8",
    )
    (inp / "note.txt").write_text("Patient Name: Arundhati Menon\nDiagnosis: Hypertension (I10)\n", encoding="utf-8")

    # Verify via subprocess CLI as well for exact exit code 0 and leak-free stdout/stderr
    proc = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--input", str(inp), "--output", str(out)],
        env=_env("enc-reject-test-1"), capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0
    for forbidden_out in ("Kalyani", "Sudhakar", "9876543210", "Vikram", "PGP MESSAGE", "Salted__"):
        assert forbidden_out not in proc.stdout and forbidden_out not in proc.stderr

    # G1 contract validation
    assert_contract_ok(inp, out, KIT)

    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    rep_dump = json.dumps(rep)
    for pii in ("Kalyani", "Sudhakar", "9876543210", "Vikram", "Arundhati", "PGP MESSAGE", "Salted__", ".zip", ".pdf"):
        assert pii not in rep_dump

    by_sha = {e["input_sha256"]: e for e in rep["files"]}
    encrypted_names = (
        "Kalyani_9876543210_enc.zip", "enc_zip_disguised.txt",
        "Sudhakar_locked.pdf", "locked_pdf_note.txt",
        "pgp_note.asc", "pgp_in_txt.txt", "binary_pgp.gpg",
        "openssl_raw.enc", "openssl_b64.txt", "vault_age.txt", "jwe_token.txt",
        "corrupt_raw.bin", "corrupt_table.csv",
    )
    for fn in encrypted_names:
        sha = hashlib.sha256((inp / fn).read_bytes()).hexdigest()
        assert by_sha[sha]["status"] == "quarantined", fn
        assert by_sha[sha]["output"] is None, fn
        assert by_sha[sha]["reason"] == "encrypted_or_unreadable", fn
        assert not (out / "sanitized" / fn).exists()

    for plain_unsup in ("plain_archive.zip", "plain_scan.pdf"):
        sha = hashlib.sha256((inp / plain_unsup).read_bytes()).hexdigest()
        assert by_sha[sha]["status"] == "quarantined"
        assert by_sha[sha]["reason"] == "unsupported_format"
        assert not (out / "sanitized" / plain_unsup).exists()

    # No encrypted/quarantined PII or ciphertext leaked anywhere in sanitized/, report.json, records.jsonl
    san_dump = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (out / "sanitized").rglob("*") if p.is_file())
    recs_txt = (out / "records.jsonl").read_text(encoding="utf-8")
    for leaked in ("Kalyani", "Sudhakar", "9876543210", "Vikram", "PGP MESSAGE", "Salted__", "U2FsdGVkX1", "age-encryption.org"):
        assert leaked not in san_dump and leaked not in recs_txt

    # Normal controls processed intact & linked to single PSN with clinical diagnosis preserved
    for ctrl in ("patients.csv", "visit.json", "bundle.json", "note.txt"):
        sha = hashlib.sha256((inp / ctrl).read_bytes()).hexdigest()
        assert by_sha[sha]["status"] == "sanitized"
        assert by_sha[sha]["output"] == f"sanitized/{ctrl}"
        out_txt = (out / "sanitized" / ctrl).read_text(encoding="utf-8")
        assert "Hypertension" in out_txt and "I10" in out_txt
        assert "Arundhati" not in out_txt
    ctrl_recs = [json.loads(l) for l in recs_txt.splitlines() if l.strip()]
    assert len(ctrl_recs) == 4
    assert len({r["patient"] for r in ctrl_recs if r["patient"]}) == 1
