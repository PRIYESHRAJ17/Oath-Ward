"""Comprehensive unit and edge-case tests for Agents A, B, C, and D modules (no hardcoded dev data)."""
from __future__ import annotations

import base64
import datetime as dt
import json
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag

from src.detect.arbitrate import clean_text_with_arbitration
from src.detect.registry import DatasetRegistry
from src.ingest import DiscoveredFile, IngestedFile, ingest_file
from src.linkage import RecordProfile, build_strong_clusters
from src.privacy import (
    band_age,
    band_ages_in_text,
    detect_text_date_order,
    dob_to_year,
    generalize_address_line,
    shift_date_token,
    shift_dates_in_text,
    shift_days_for_key,
)
from src.sanitize.csv_tsv import sanitize_csv_tsv
from src.sanitize.fhir import sanitize_fhir_bundle
from src.sanitize.json_tree import sanitize_json_doc
from src.sanitize.text import sanitize_text_doc
from src.schema_infer import classify_columns, detect_date_order
from src.secure import EncryptedScratchSpill, derive_keys
from src.surfaces import component_has_pii, decode_and_sanitize_base64, sanitize_header, sanitize_metadata_str, sanitize_rel_path
from src.translit import full_names_match, phonetic_key, tokens_match_phonetic, transliterate_to_latin


# ---------------------------------------------------------------------------
# Agent D: AES-256-GCM Encrypted Scratch Spill Unit Tests
# ---------------------------------------------------------------------------
def test_aesgcm_spill_roundtrip_tamper_wrong_key_and_cleanup():
    keys1 = derive_keys(b"secret-key-alpha")
    keys2 = derive_keys(b"secret-key-beta")

    with pytest.raises(ValueError):
        EncryptedScratchSpill(b"too-short")

    spill = EncryptedScratchSpill(keys1.scratch)
    payloads = [b"", b"Sensitive patient note: Aarav Kulkarni 9876543210", b"\x00\xff" * 4096]
    tokens = [spill.put(p) for p in payloads]

    spill_dir = spill._dir
    assert spill_dir is not None and spill_dir.is_dir()

    # Ciphertext on disk must never contain plaintext
    for tok, plain in zip(tokens, payloads):
        fp, nonce = spill._files[tok]
        ct = fp.read_bytes()
        if len(plain) > 8:
            assert plain not in ct
            assert b"Aarav" not in ct
            assert b"9876543210" not in ct
        assert spill.get(tok) == plain

    # Wrong key must reject decryption (InvalidTag)
    wrong_spill = EncryptedScratchSpill(keys2.scratch)
    wrong_spill._files[tokens[1]] = spill._files[tokens[1]]
    with pytest.raises(InvalidTag):
        wrong_spill.get(tokens[1])

    # Tampered ciphertext byte must reject decryption (InvalidTag)
    fp1, _ = spill._files[tokens[1]]
    corrupted = bytearray(fp1.read_bytes())
    corrupted[0] ^= 0xFF
    fp1.write_bytes(bytes(corrupted))
    with pytest.raises(InvalidTag):
        spill.get(tokens[1])

    # Cleanup must remove all temp files and temp directory
    spill.cleanup()
    assert not spill_dir.exists()


# ---------------------------------------------------------------------------
# Agent A: Leaks, MRN Underscore Bug, Devanagari, Registry, ASHA, Address, FHIR, Base64
# ---------------------------------------------------------------------------
def test_mrn_underscore_filename_and_generic_shapes():
    keys = derive_keys(b"test-secret-mrn")
    used: set[str] = set()
    # Underscore before MRN (previously failed \b) and unseen hospital prefixes
    for rel in [
        "notes/nursing_ip-27-09921.txt",
        "notes/nursing_adm000999.txt",
        "discharge/summary_xyz-2026-88412.txt",
        "discharge/ds_abc-ipd-44120.txt",
    ]:
        out_rel, renamed = sanitize_rel_path(rel, keys.filename, used)
        assert renamed is True, f"Expected rename for {rel}"
        assert "09921" not in out_rel and "000999" not in out_rel and "88412" not in out_rel and "44120" not in out_rel

    # Clean non-PII filenames must stay untouched
    for safe_rel in ["clean/drug_formulary.csv", "clean/ward_census.json", "notes/visitor_log_ward19.txt"]:
        out_rel, renamed = sanitize_rel_path(safe_rel, keys.filename, used)
        assert renamed is False and out_rel == safe_rel


def test_asha_clinical_allowlist_vs_patient_named_asha():
    reg = DatasetRegistry()
    reg.add_person_name("Asha Kulkarni")
    reg.finalize()

    # Clinical public-health acronym ASHA must be preserved
    clin_text = "Referred by ASHA workers under NVBDCP dengue protocol; follow-up via ASHA."
    cleaned_clin, _ = clean_text_with_arbitration(clin_text, registry=reg)
    assert "ASHA workers" in cleaned_clin
    assert "via ASHA" in cleaned_clin

    # Hindi ASHA worker phrase preserved
    hi_clin = "आशा कार्यकर्ता द्वारा रेफर किया गया।"
    cleaned_hi, _ = clean_text_with_arbitration(hi_clin, registry=reg)
    assert "आशा कार्यकर्ता" in cleaned_hi

    # Patient named Asha MUST be redacted (both labeled and prose)
    pt_text = "Patient Name: Asha Kulkarni\nAsha presented with fever x 3 days. Asha advised ORS."
    cleaned_pt, _ = clean_text_with_arbitration(pt_text, registry=reg)
    assert "Asha" not in cleaned_pt
    assert "Kulkarni" not in cleaned_pt
    assert "fever" in cleaned_pt and "ORS" in cleaned_pt


def test_devanagari_cues_and_intradoc_propagation():
    doc = (
        "नाम: वेंकटेश नायडू   आयु: ६३ वर्ष\n"
        "पिता का नाम: गोपाल नायडू\n"
        "ग्राम: रामनगर\n"
        "पता: मकान नं. 42, शास्त्री नगर, ग्राम रामनगर, तहसील सदर, जिला अलीगढ़ - 202001\n"
        "तारीख: 15/03/2026\n"
        "वेंकटेश नायडू को 3 दिन से बुखार है। वेंकटेश जी को पैरासिटामोल दी गई।\n"
    )
    keys = derive_keys(b"deva-secret")
    out, _, _, _ = sanitize_text_doc(
        doc, "rx/deva.txt", "PSN-TEST123456",
        lambda k: shift_days_for_key(keys.dateshift, k),
        {"age_band_years": 10, "elderly_open_band": 85},
    )
    assert "वेंकटेश" not in out
    assert "नायडू" not in out
    assert "गोपाल" not in out
    assert "रामनगर" not in out
    assert "मकान" not in out and "202001" not in out
    assert "जिला अलीगढ़" in out  # district kept!
    assert "60-69" in out  # 63 banded!
    assert "15/03/2026" not in out  # date shifted!


def test_registry_fuzzy_phonetic_honorifics_and_mohd_variants():
    reg = DatasetRegistry()
    reg.add_person_name("Mohammad Tabrez Qureshi")
    reg.add_person_name("Pradeepa Deshmukh")
    reg.finalize()

    txt = "Md. Tabrez sahab came with chest pain. Pradipa behenji advised Tab Metformin 500 mg BD. Dr. Vasant Verma reviewed."
    out, hits = clean_text_with_arbitration(txt, registry=reg)
    assert hits >= 2
    assert "Tabrez" not in out
    assert "Pradipa" not in out
    assert "Dr. Vasant Verma" in out
    assert "500 mg BD" in out
    assert "chest pain" in out


def test_address_line_generalization_and_clinical_ward_preservation():
    reg = DatasetRegistry()
    reg.add_district("Aligarh")
    reg.finalize()

    doc = (
        "Ward/Bed: Ward 17 (Medicine) / Bed 12\n"
        "Address: House 88, Ward 14, Mohalla Shastri Nagar, near Water Tank, Vill Jattari, Tehsil Khair, Dist. Aligarh - 202137\n"
    )
    keys = derive_keys(b"addr-secret")
    out, _, _, _ = sanitize_text_doc(
        doc, "ds/test.txt", "PSN-ADDR000001",
        lambda k: shift_days_for_key(keys.dateshift, k),
        {"age_band_years": 10, "elderly_open_band": 85},
        registry=reg,
    )
    assert "Ward 17 (Medicine)" in out
    assert "Dist. Aligarh" in out
    for forbidden in ("House 88", "Ward 14", "Shastri Nagar", "Water Tank", "Jattari", "Khair", "202137"):
        assert forbidden not in out


def test_metadata_headers_fhir_contact_and_base64():
    reg = DatasetRegistry()
    reg.add_person_name("Bhubaneshwar Upadhyay")
    reg.add_person_name("Tamilselvi Upadhyay", is_relative=True)
    reg.add_mrn("KMC-26-100000")
    reg.finalize()

    # 1. Header scrubbing
    hdr_out, hits = sanitize_header(
        ["time", "KMC-26-100000 Bhubaneshwar"],
        lambda s: clean_text_with_arbitration(s, registry=reg),
        extra_tokens=reg.surface_tokens,
        mrns=reg.mrns,
    )
    assert hdr_out == ["time", "col_1"] and hits >= 1

    # 2. _export_meta scrubbing (source_path + exported_by + custom meta key)
    meta_doc = {
        "_export_meta": {
            "system": "HIS-v2",
            "hospital": "Kashi Medical",
            "exported_by": "op.ravi.kulkarni",
            "source_path": r"D:\HIS\exports\opd\Bhubaneshwar_Upadhyay_100000\opd_2026_05.json",
            "operator_note": "Prepared for Bhubaneshwar Upadhyay",
        },
        "visits": [
            {"patient_ref": "KMC-26-100000", "visit_date": "2026-04-10", "notes": "Bhubaneshwar ji stable"}
        ],
    }
    keys = derive_keys(b"meta-secret")
    jout, _, _, _ = sanitize_json_doc(
        meta_doc, "opd/test.json", {"/visits/0": "PSN-META000001"},
        lambda k: shift_days_for_key(keys.dateshift, k),
        {"age_band_years": 10, "elderly_open_band": 85, "pin_prefix_digits": 3},
        registry=reg,
    )
    assert "Bhubaneshwar" not in jout and "Upadhyay" not in jout and "100000" not in jout and "ravi.kulkarni" not in jout
    assert "Kashi Medical" in jout

    # 3. FHIR Patient.contact + extension + Composition.section.text.div + DocumentReference base64
    raw_att = "Discharge copy for Bhubaneshwar Upadhyay (47 Yrs/M) admitted 10/04/2026."
    b64_att = base64.b64encode(raw_att.encode("utf-8")).decode("ascii")
    bundle = {
        "resourceType": "Bundle",
        "id": "b-1",
        "type": "document",
        "entry": [
            {
                "fullUrl": "urn:uuid:comp-1",
                "resource": {
                    "resourceType": "Composition",
                    "id": "comp-1",
                    "date": "2026-04-12",
                    "subject": {"reference": "urn:uuid:pat-1", "display": "Bhubaneshwar Upadhyay"},
                    "section": [{"title": "Notes", "text": {"status": "generated", "div": '<div xmlns="http://www.w3.org/1999/xhtml">Bhubaneshwar ji reviewed on 2026-04-12</div>'}}],
                },
            },
            {
                "fullUrl": "urn:uuid:pat-1",
                "resource": {
                    "resourceType": "Patient",
                    "id": "pat-1",
                    "name": [{"text": "Bhubaneshwar Upadhyay"}],
                    "birthDate": "1979-04-12",
                    "contact": [{"relationship": [{"text": "Father"}], "name": {"text": "Tamilselvi Upadhyay"}}],
                    "extension": [{"url": "http://example.org/fhir/StructureDefinition/guardian-name", "valueString": "Tamilselvi Upadhyay"}],
                },
            },
            {
                "fullUrl": "urn:uuid:doc-1",
                "resource": {
                    "resourceType": "DocumentReference",
                    "id": "doc-1",
                    "subject": {"reference": "urn:uuid:pat-1"},
                    "content": [{"attachment": {"contentType": "text/plain", "data": b64_att}}],
                },
            },
        ],
    }
    fout, _, _, _ = sanitize_fhir_bundle(
        bundle, "fhir/b1.json", "PSN-FHIR000001", keys.pseudonym,
        lambda k: shift_days_for_key(keys.dateshift, k),
        {"age_band_years": 10, "elderly_open_band": 85, "pin_prefix_digits": 3},
        registry=reg,
    )
    assert "Bhubaneshwar" not in fout and "Tamilselvi" not in fout and "Upadhyay" not in fout
    parsed = json.loads(fout)
    att_b64 = parsed["entry"][2]["resource"]["content"][0]["attachment"]["data"]
    att_dec = base64.b64decode(att_b64).decode("utf-8")
    assert "Bhubaneshwar" not in att_dec and "Upadhyay" not in att_dec
    assert "40-49" in att_dec  # age banded inside base64!
    assert "10/04/2026" not in att_dec  # date shifted inside base64!


# ---------------------------------------------------------------------------
# Agent B: Value-Profile Column Typing, Pipe-CSV Ingestion, and Zero-False-Merge Linkage
# ---------------------------------------------------------------------------
def test_pipe_csv_sniff_and_obfuscated_header_value_typing():
    pipe_csv = (
        "c0|c1|c2|c3|c4|c5|c6|c7\n"
        "KMC-26-100001|Upadhyay, Bhubaneshwar|M|47|1979-04-12|2026-03-26|+91 95513 32334|547741622922\n"
        "KMC-26-100002|Naidu, Venkatesh|M|63|1963-08-19|2026-04-01|+91 76402 18131|647741622933\n"
        "KMC-26-100003|Kulkarni, Meenakshi|F|31|1995-01-05|2026-04-10|+91 88123 45678|747741622944\n"
    ).encode("utf-8")
    df = DiscoveredFile("registration/shifted.csv", Path("shifted.csv"), "0" * 64, raw_bytes=pipe_csv)
    inf = ingest_file(df)
    assert isinstance(inf, IngestedFile)
    assert inf.delimiter == "|"
    ctypes = classify_columns(inf.csv_rows[0], inf.csv_rows[1:])
    assert ctypes[0] == "mrn"
    assert ctypes[1] == "name"
    assert ctypes[2] == "sex"
    assert ctypes[3] == "age"
    assert ctypes[4] == "dob"
    assert ctypes[5] == "date"
    assert ctypes[6] == "phone"
    assert ctypes[7] == "aadhaar"


def test_linkage_zero_false_merges_twins_homonyms_family_phone_and_cross_script():
    # 1. Twins: same surname, exact DOB, phone, relative, village — DIFFERENT given names -> MUST NOT MERGE
    p_twin1 = RecordProfile("reg.csv", "row:0", mrns={"H-26-00001"}, name="Aarav Deshmukh", dob_exact="2010-05-12", birth_year=2010, birth_year_exact=True, sex="M", phone="9876543210", relative_name="Dattatray Deshmukh", village="Jattari")
    p_twin2 = RecordProfile("reg.csv", "row:1", mrns={"H-26-00002"}, name="Arjun Deshmukh", dob_exact="2010-05-12", birth_year=2010, birth_year_exact=True, sex="M", phone="9876543210", relative_name="Dattatray Deshmukh", village="Jattari")

    # 2. Homonyms: SAME full name, same sex, similar age, DIFFERENT fathers -> MUST NOT MERGE
    p_hom1 = RecordProfile("reg.csv", "row:2", mrns={"H-26-00003"}, name="Santosh Kulkarni", dob_exact="1980-01-10", birth_year=1980, birth_year_exact=True, sex="M", relative_name="Gopal Kulkarni", district="Aligarh")
    p_hom2 = RecordProfile("reg.csv", "row:3", mrns={"H-26-00004"}, name="Santosh Kulkarni", dob_exact="1980-06-22", birth_year=1980, birth_year_exact=True, sex="M", relative_name="Vithal Kulkarni", district="Aligarh")
    # Ambiguous note with only homonym name + age (no father/phone/ID) -> MUST stay null!
    p_hom_ambig = RecordProfile("rx/ambig.txt", "doc", name="Santosh Kulkarni", birth_year=1980, birth_year_exact=False, sex="M")

    # 3. Family phone: spouse sharing phone, different name & sex -> MUST NOT MERGE
    p_spouse = RecordProfile("reg.csv", "row:4", mrns={"H-26-00005"}, name="Pallavi Deshmukh", dob_exact="1982-09-01", birth_year=1982, birth_year_exact=True, sex="F", phone="9876543210")

    # 4. Cross-script match: Latin registration + Devanagari prescription (same phonetic name + village + age) -> MUST MERGE!
    p_lat = RecordProfile("reg.csv", "row:5", mrns={"H-26-00006"}, name="Venkatesh Naidu", dob_exact="1963-08-19", birth_year=1963, birth_year_exact=True, sex="M", village="Ramnagar")
    p_deva = RecordProfile("rx/deva.txt", "doc", name="वेंकटेश नायडू", birth_year=1963, birth_year_exact=False, village="रामनगर")

    amap = build_strong_clusters([p_twin1, p_twin2, p_hom1, p_hom2, p_hom_ambig, p_spouse, p_lat, p_deva])
    assert amap[("reg.csv", "row:0")] != amap[("reg.csv", "row:1")]  # twins kept separate
    assert amap[("reg.csv", "row:2")] != amap[("reg.csv", "row:3")]  # homonyms kept separate
    assert ("rx/ambig.txt", "doc") not in amap  # ambiguous homonym -> null!
    assert amap[("reg.csv", "row:4")] != amap[("reg.csv", "row:0")]  # family phone spouse separate
    assert amap[("reg.csv", "row:5")] == amap[("rx/deva.txt", "doc")]  # cross-script merged!


# ---------------------------------------------------------------------------
# Agent C: Date Shifting (LOS preservation, MDY, non-dates), Age Banding, DOB
# ---------------------------------------------------------------------------
def test_date_shifting_preserves_los_handles_mdy_and_ignores_doses_versions():
    # Stay length preserved exactly across formats
    days = 117
    adm_s = shift_date_token("10/03/2026", days, order_hint="dmy")
    dis_s = shift_date_token("15/03/2026", days, order_hint="dmy")
    d1 = dt.datetime.strptime(adm_s, "%d/%m/%Y").date()
    d2 = dt.datetime.strptime(dis_s, "%d/%m/%Y").date()
    assert (d2 - d1).days == 5

    # MDY hospital dates (MM/DD/YYYY) detected and preserved in MDY format
    mdy_vals = ["04/12/2026", "10/31/2026", "02/25/2026"]
    assert detect_date_order(mdy_vals) == "mdy"
    mdy_shifted = shift_date_token("10/31/2026", 45, order_hint="mdy")
    assert mdy_shifted == "12/15/2026"

    # Space-separated ISO timestamps shifted
    assert shift_date_token("2026-04-12 08:30", 10) == "2026-04-22 08:30"

    # Month-name dates & Hindi month dates shifted; doses, BP, versions, ICD untouched
    txt = "Visit on 12 Apr 2026 (15 मार्च 2026). Rx: Tab Paracetamol 500 mg 1-0-1 x 5 days. BP 120/80. ICD-10 A90. Schema v1.2."
    out, cnt = shift_dates_in_text(txt, 40, order_hint="dmy")
    assert cnt == 2
    assert "12 Apr 2026" not in out and "15 मार्च 2026" not in out
    assert "500 mg 1-0-1 x 5 days" in out
    assert "BP 120/80" in out
    assert "ICD-10 A90" in out
    assert "v1.2" in out


def test_age_banding_disjoint_and_ignores_durations():
    for age in range(0, 105):
        b = band_age(age, width=10, elderly_open=85)
        if age >= 85:
            assert b == "85+"
        else:
            lo, hi = (int(x) for x in b.split("-"))
            assert lo <= age <= hi
            assert hi < 85

    txt = "Age/Sex: 52 Yrs/M, K/C/O HTN x 12 yrs, DM for 5 years. BP 130/80."
    out, n = band_ages_in_text(txt, width=10, elderly_open=85)
    assert n == 1
    assert "50-59 Yrs/M" in out
    assert "x 12 yrs" in out
    assert "for 5 years" in out
    assert "BP 130/80" in out
    assert dob_to_year("12 Apr 1974") == "1974"


# ---------------------------------------------------------------------------
# Review-Round Adversarial Regressions (PAN-PSN collision, Devanagari/dot dates,
# modal "may", Address (Attendant), linkage vetoes, multi-patient FHIR)
# ---------------------------------------------------------------------------
def test_psn_never_collides_with_pan_regex_and_verify_passes():
    import regex as re
    from src.pseudonym import issue_psn
    from src.verify import verify_sanitized_file

    pan_re = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
    keys = derive_keys(b"scale-secret-1")
    used: set[str] = set()
    # Includes the exact anchor that previously produced PAN-shaped PSN-NTXZV8247P
    for anchor in ["01_aadhaar:429885718072"] + [f"01_aadhaar:40000000{i:04d}" for i in range(1200)]:
        psn = issue_psn(keys.pseudonym, anchor, used)
        assert not pan_re.search(psn), f"PSN matched PAN regex: {psn}"

    # Verify explicitly allows PSN- tokens even if synthetic PAN-shaped text is prefixed with PSN-
    ok, reason = verify_sanitized_file("csv", "|", 2, 2, "reg.csv", "col0|col1\nPSN-NTXZV8247P|ok\n", b"sec")
    assert ok and reason is None


def test_devanagari_dot_slash_dates_modal_may_and_leap_day():
    # Devanagari digits must NOT corrupt into mixed half-shifted strings
    txt_hi = "तारीख: १५/०४/२०२६ और २०२६-०४-१५ को भर्ती।"
    out_hi, n_hi = shift_dates_in_text(txt_hi, 45, order_hint="dmy")
    assert n_hi == 2
    assert "30/05/2026" in out_hi
    assert "2026-05-30" in out_hi
    assert "२६" not in out_hi and "२०" not in out_hi

    # Dot dates (DD.MM.YYYY) and YYYY/MM/DD must shift while software versions v1.2.18 stay intact
    txt_fmt = "Visit: 19.08.2026 and 2026/04/15; software v1.2.18."
    out_fmt, n_fmt = shift_dates_in_text(txt_fmt, 45, order_hint="dmy")
    assert n_fmt == 2
    assert "03.10.2026" in out_fmt
    assert "2026/05/30" in out_fmt
    assert "v1.2.18" in out_fmt

    # Lowercase English modal verb "may" must NEVER be corrupted into a shifted month
    txt_may = "Patient 5 may need insulin; follow up after 2 may be scheduled; seen 5 May."
    out_may, n_may = shift_dates_in_text(txt_may, 45, order_hint="dmy")
    assert n_may == 1
    assert "5 may need insulin" in out_may
    assert "2 may be scheduled" in out_may
    assert "19 Jun." in out_may

    # Leap day 29 Feb shifts consistently with 03 Mar preserving 3-day stay length
    txt_leap = "Admitted on 29 Feb and discharged 03 Mar."
    out_leap, n_leap = shift_dates_in_text(txt_leap, 45, order_hint="dmy")
    assert n_leap == 2
    assert "14 Apr" in out_leap and "17 Apr" in out_leap


def test_address_attendant_generalized_and_district_regex_and_deva_filename():
    from src.detect.registry import _TXT_DIST_LBL_RE

    reg = DatasetRegistry()
    reg.add_person_name("Rajesh Kumar")
    reg.add_district("Jhansi")
    reg.finalize()

    note = "District Hospital Bijnor\nAdmitted to Ward 23.\nAddress (Attendant): C/o Rajesh Kumar, Ward 25\n"
    out, _, _, _ = sanitize_text_doc(note, "discharge/test.txt", "PSN-TEST000001", lambda _: 30, {}, registry=reg)
    assert "Admitted to Ward 23." in out
    assert "Address (Attendant): [ADDRESS]" in out
    assert "Rajesh" not in out

    # District regex fixes: Distt. Jhansi -> Jhansi, District Hospital Bijnor -> not matched as district
    m1 = _TXT_DIST_LBL_RE.search("Distt. Jhansi, UP")
    assert m1 and m1.group(1).strip() == "Jhansi"
    assert _TXT_DIST_LBL_RE.search("District Hospital Bijnor") is None

    # Devanagari filename detected by component_has_pii
    assert component_has_pii("patient_राजेश_कुमार", extra_tokens={"rajesh"})
    assert component_has_pii("नोट_राजेश", extra_tokens={"rajesh"})

    # CSV diagnosis_notes classified as free_text (sanitized), not verbatim clinical
    hdr = ["uhid", "patient_name", "diagnosis_notes", "from_date"]
    body = [["UH-2026-0001", "Asha Verma", "Fever; called Nikhil Verma 9876543210", "12.04.2026"]]
    ctypes = classify_columns(hdr, body)
    assert ctypes[2] == "free_text"
    assert ctypes[3] == "date"


def test_linkage_mrn_surname_veto_village_veto_and_abha_addr_anchor():
    # Reused local MRN across two hospitals with different first names (same surname) -> MUST NOT MERGE
    p1 = RecordProfile("hosp_a/r1.csv", "row:0", hospital="hosp_a", name="Nikhil Kumar", mrns={"OPD-00101"}, sex="M", birth_year=1980)
    p2 = RecordProfile("hosp_b/r1.csv", "row:0", hospital="hosp_b", name="Mukund Kumar", mrns={"OPD-00101"}, sex="M", birth_year=1980)
    m_mrn = build_strong_clusters([p1, p2])
    assert m_mrn[("hosp_a/r1.csv", "row:0")] != m_mrn[("hosp_b/r1.csv", "row:0")]

    # Conflicting home village vetoes Tier-4 homonym merge
    p3 = RecordProfile("hosp_a/r1.csv", "row:0", hospital="hosp_a", name="Lavanya Devi", mrns={"DH-2026-0001"}, sex="F", birth_year=1985, village="Rampur")
    p4 = RecordProfile("hosp_b/note1.txt", "doc", hospital="hosp_b", name="Lavanya Devi", sex="F", birth_year=1986, village="Jhansi")
    m_vil = build_strong_clusters([p3, p4])
    assert ("hosp_b/note1.txt", "doc") not in m_vil

    # abha_addr-only patient gets a valid anchor (not silently dropped)
    p5 = RecordProfile("hosp_a/r1.csv", "row:0", hospital="hosp_a", name="Meera Nair", abha_addr="meera.nair@abdm", sex="F", birth_year=1990)
    m_abha = build_strong_clusters([p5])
    assert ("hosp_a/r1.csv", "row:0") in m_abha


def test_multi_patient_fhir_bundle_distinct_psns_and_shifts():
    from src.verify import verify_sanitized_file

    bundle = {
        "resourceType": "Bundle",
        "id": "b-multi-1",
        "type": "collection",
        "entry": [
            {"fullUrl": "urn:uuid:p1", "resource": {"resourceType": "Patient", "id": "p1", "name": [{"text": "Arjun Mehta"}], "birthDate": "1980-05-12"}},
            {"fullUrl": "urn:uuid:e1", "resource": {"resourceType": "Encounter", "id": "e1", "subject": {"reference": "urn:uuid:p1", "display": "Arjun Mehta"}, "period": {"start": "2026-04-10", "end": "2026-04-13"}}},
            {"fullUrl": "urn:uuid:p2", "resource": {"resourceType": "Patient", "id": "p2", "name": [{"text": "Kavya Nair"}], "birthDate": "1992-11-04"}},
            {"fullUrl": "urn:uuid:e2", "resource": {"resourceType": "Encounter", "id": "e2", "subject": {"reference": "urn:uuid:p2", "display": "Kavya Nair"}, "period": {"start": "2026-04-10", "end": "2026-04-14"}}},
        ],
    }
    pt_psns = {"/entry/0": "PSN-PT11111111", "/entry/2": "PSN-PT22222222"}
    out_s, recs, _, _ = sanitize_fhir_bundle(
        bundle,
        "fhir/multi.json",
        None,
        b"0" * 32,
        lambda k: 30 if "PT11111111" in k else 90,
        {},
        patient_psns=pt_psns,
    )
    ok, reason = verify_sanitized_file("fhir", None, None, None, "fhir/multi.json", out_s, b"sec")
    assert ok and reason is None
    parsed = json.loads(out_s)
    assert parsed["entry"][0]["resource"]["name"] == [{"text": "PSN-PT11111111"}]
    assert parsed["entry"][1]["resource"]["subject"]["display"] == "PSN-PT11111111"
    assert parsed["entry"][1]["resource"]["period"] == {"start": "2026-05-10", "end": "2026-05-13"}
    assert parsed["entry"][2]["resource"]["name"] == [{"text": "PSN-PT22222222"}]
    assert parsed["entry"][3]["resource"]["subject"]["display"] == "PSN-PT22222222"
    assert parsed["entry"][3]["resource"]["period"] == {"start": "2026-07-09", "end": "2026-07-13"}
    assert recs == [
        {"file": "sanitized/fhir/multi.json", "loc": "/entry/0", "patient": "PSN-PT11111111"},
        {"file": "sanitized/fhir/multi.json", "loc": "/entry/2", "patient": "PSN-PT22222222"},
    ]
