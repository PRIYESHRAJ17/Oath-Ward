"""Wave 4 comprehensive tests:
  - F40 L2+: Offline Indian Clinical Ontology (150+ entries, EN/HI/KN synonyms for all conditions, zero name false matches)
  - F41 L2+: Clinical Safety Gate (OD/BD/1-0-1/q8h frequencies, insulin U abbreviation guard, HI/KN negation swap,
             route & EN/HI/KN laterality guards, enforce_clinical_safety_release wrapper)
  - F44 L3: Exporters critical fixes (unknown sex -> 0 not 8532, no fake 2026-06-15, no fake 4548-4 HbA1c,
            DuckDB apostrophe/space path safety, evidence-driven CDSCO booleans), full Croissant 1.0 RecordSet/Field,
            offline FHIR+OMOP DQD validator, XSS-safe self-contained CDSCO HTML dossier,
            and oathward_verify.verify_omop_output(..., strict=True) compatibility.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import oathward_verify
from src.clinical_ai.exporters import (
    export_abdm_nrces_fhir_bundle,
    export_omop_cdm_parquet,
    generate_cdsco_samd_and_ropa_dossier,
    generate_croissant_and_aikosh_cards,
    render_cdsco_samd_html_dossier,
    validate_fhir_and_omop_dqd,
)
from src.clinical_ai.ontology import (
    CONDITION_ONTOLOGY,
    DRUG_RXNORM_ONTOLOGY,
    LAB_LOINC_ONTOLOGY,
    _CONDITION_CATALOG,
    _DRUG_CATALOG,
    _LAB_CATALOG,
    get_ontology_coverage_stats,
    normalize_clinical_concepts,
)
from src.clinical_ai.safety_gate import (
    ClinicalSafetyHoldError,
    enforce_clinical_safety_release,
    verify_clinical_safety_invariants,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# F40 L2+: Offline Indian Clinical Ontology
# ---------------------------------------------------------------------------

def test_ontology_150_plus_entries_and_multilingual_coverage() -> None:
    stats = get_ontology_coverage_stats()
    assert stats["total_canonical_entries"] >= 150
    assert stats["unique_icd10_conditions"] >= 80
    assert stats["unique_loinc_labs"] >= 35
    assert stats["unique_nlem_drugs"] >= 60

    # Every single condition MUST have EN + Hindi (Devanagari & Hinglish) + Kannada (ಕನ್ನಡ & Kanglish)
    for icd, _snomed, disp, _rare, _cat, terms in _CONDITION_CATALOG:
        has_dev = any(any("\u0900" <= ch <= "\u097f" for ch in t) for t in terms)
        has_kn = any(any("\u0c80" <= ch <= "\u0cff" for ch in t) for t in terms)
        ascii_terms = [t for t in terms if t.isascii()]
        assert has_dev, f"Condition {icd} ({disp}) missing Hindi Devanagari synonym"
        assert has_kn, f"Condition {icd} ({disp}) missing Kannada script synonym"
        assert len(ascii_terms) >= 2, f"Condition {icd} ({disp}) missing Hinglish/Kanglish synonyms: {ascii_terms}"

        for term in terms:
            res = normalize_clinical_concepts(f"Diagnosis: {term}.")
            found_icds = {c["icd10"] for c in res["conditions"]}
            assert icd in found_icds, f"Term {term!r} failed to resolve to {icd} (got {found_icds})"

    # Verify drugs have ATC + unitless_name and labs have unit + reference_range
    for _rx, atc, _disp, unitless, _nlem, terms in _DRUG_CATALOG:
        assert atc and unitless
        meta = DRUG_RXNORM_ONTOLOGY[terms[0]]
        assert meta["atc"] == atc
        assert meta["unitless_name"] == unitless

    for _loinc, _disp, unit, ref, terms in _LAB_CATALOG:
        assert unit and ref
        meta = LAB_LOINC_ONTOLOGY[terms[0]]
        assert meta["unit"] == unit
        assert meta["reference_range"] == ref

    # Verify condition ontology maps directly
    assert CONDITION_ONTOLOGY["मधुमेह"]["icd10"] == "E11.9"
    assert CONDITION_ONTOLOGY["ಸಕ್ಕರೆ ಕಾಯಿಲೆ"]["icd10"] == "E11.9"
    assert CONDITION_ONTOLOGY["ಲಕವಾ" if "ಲಕವಾ" in CONDITION_ONTOLOGY else "ಪಾರ್ಶ್ವವಾಯು"]["icd10"] == "I63.9"


def test_ontology_zero_false_matches_on_patient_names_and_vitamin_b12() -> None:
    names = [
        "Patient Name: Ramesh Rao, Priya Sharma, Arvind Kumar, Kavitha Nair, Suresh Hegde.",
        "Basavaraju Gowda, Mohammed Ali, Sunita Devi, Vikram Singh, Deepak Verma, Meera Krishnan.",
        "Ananya Iyer, Karthik Reddy, Pooja Patel, Sanjay Mishra, Neha Gupta, Rohit Joshi.",
        "Damanpreet Kaur, Kamal Hassan, Mala Sinha, Ravi Shankar, Sneha Deshmukh.",
        "ರಮೇಶ್ ರಾವ್, ಪ್ರಿಯಾ ಶರ್ಮಾ, ಬಸವರಾಜು ಗೌಡ, ಕವಿತಾ ನಾಯರ್.",
        "रमेश राव, प्रिया शर्मा, अरविंद कुमार, कविता नायर, सुनीता देवी.",
    ]
    for sample in names:
        out = normalize_clinical_concepts(sample)
        assert out["conditions"] == [], f"False condition match in {sample!r}: {out['conditions']}"
        assert out["labs"] == [], f"False lab match in {sample!r}: {out['labs']}"
        assert out["medications"] == [], f"False drug match in {sample!r}: {out['medications']}"

    vit_out = normalize_clinical_concepts("Prescribed Vitamin B12 supplement.")
    assert all(c["icd10"] != "B12" for c in vit_out["conditions"])

    # Common abbreviations, non-ZWNJ Kannada, and Devanagari nukta normalization
    hb_out = normalize_clinical_concepts("Hb 6.2 g/dL, ಪ್ಲೇಟ್ಲೆಟ್ 45000, ಎಚ್ಬಿಎ1ಸಿ 8.2%, टाइफ़ाइड.")
    assert "718-7" in {l["loinc"] for l in hb_out["labs"]}
    assert "777-3" in {l["loinc"] for l in hb_out["labs"]}
    assert "4548-4" in {l["loinc"] for l in hb_out["labs"]}
    assert "A01.0" in {c["icd10"] for c in hb_out["conditions"]}


# ---------------------------------------------------------------------------
# F41 L2+: Clinical Safety Gate Upgrades
# ---------------------------------------------------------------------------

def test_safety_gate_dosing_frequencies_all_patterns() -> None:
    # Alteration & dropping across OD, BD, TDS, QID, HS, PRN, SOS, STAT, 1-0-1, 1-1-1, 0-0-1, q6h, q8h, q12h
    bad_pairs = [
        ("Tab Metformin 500 mg OD.", "Tab Metformin 500 mg BD."),
        ("Tab Paracetamol 500 mg TDS.", "Tab Paracetamol 500 mg QID."),
        ("Tab Atorvastatin 10 mg HS.", "Tab Atorvastatin 10 mg."),
        ("Tab Ondansetron 4 mg PRN SOS.", "Tab Ondansetron 4 mg."),
        ("Inj Adrenaline 0.5 mg STAT.", "Inj Adrenaline 0.5 mg."),
        ("Tab Paracetamol 500 mg 1-0-1.", "Tab Paracetamol 500 mg 1-1-1."),
        ("Tab Pantoprazole 40 mg 0-0-1.", "Tab Pantoprazole 40 mg 1-0-1."),
        ("Inj Ceftriaxone 1 g q6h.", "Inj Ceftriaxone 1 g q8h."),
        ("Inj Meropenem 1 g q8h.", "Inj Meropenem 1 g q12h."),
        ("Tab Paracetamol 500 mg O.D.", "Tab Paracetamol 500 mg B.D."),
        ("Tab Cefixime 200 mg B.D.", "Tab Cefixime 200 mg T.D.S."),
    ]
    for raw, san in bad_pairs:
        res = verify_clinical_safety_invariants(raw, san)
        assert res["verdict"] == "HARD_HOLD", f"Expected HARD_HOLD for {raw!r} -> {san!r}"
        assert any(v["code"] == "FREQUENCY_ALTERED_OR_DROPPED" for v in res["violations"])
        assert res["badge"]["invariants"]["dosing_frequencies_preserved"] is False

    # Verbatim preservation & dotted <-> undotted equivalence pass
    ok_text = "Tab A 500 mg OD, Tab B 1-0-1 HS, Tab C PRN, Inj D q8h STAT."
    ok = verify_clinical_safety_invariants(ok_text, ok_text)
    assert ok["verdict"] == "CLINICAL_SAFETY_PASS"
    assert ok["badge"]["counts"]["frequencies_preserved"] == ok["badge"]["counts"]["frequencies_detected"]
    eq_dot = verify_clinical_safety_invariants("Tab Paracetamol 500 mg O.D.", "Tab Paracetamol 500 mg OD.")
    assert eq_dot["verdict"] == "CLINICAL_SAFETY_PASS"


def test_safety_gate_insulin_unit_preservation_and_abbreviation_guard() -> None:
    # Unsafe mutations caught
    for raw, san in [
        ("Inj Insulin 10 U SC OD.", "Inj Insulin 100 SC OD."),
        ("Inj Insulin 10 U SC OD.", "Inj Insulin 100 U SC OD."),
        ("Inj Insulin 10 U SC OD.", "Inj Insulin 10 SC OD."),
        ("Inj Insulin 10 U SC OD.", "Inj Insulin SC OD."),
        ("Insulin 10 units SC.", "Insulin 10 SC."),
        ("Insulin 10 U SC.", "Insulin 10 U 100 SC."),
        ("Inj Actrapid 10 U SC.", "Inj Actrapid 100 SC."),
    ]:
        res = verify_clinical_safety_invariants(raw, san)
        assert res["verdict"] == "HARD_HOLD", f"Expected HARD_HOLD for {raw!r} -> {san!r}"
        assert any(v["code"] == "INSULIN_UNIT_ALTERED_OR_DROPPED" for v in res["violations"])
        assert res["badge"]["invariants"]["insulin_units_preserved"] is False

    # Expanding '10 U' -> '10 units' preserves dose and records abbreviation guard telemetry
    exp = verify_clinical_safety_invariants("Inj Insulin 10 U SC OD.", "Inj Insulin 10 units SC OD.")
    assert exp["verdict"] == "CLINICAL_SAFETY_PASS"
    assert exp["badge"]["insulin_abbreviation_guard"]["raw_short_u_used"] is True
    assert exp["badge"]["insulin_abbreviation_guard"]["sanitized_short_u_used"] is False

    # No false positives on benign numbers in same insulin clause (e.g. 'type 2 DM', 'at 8 pm')
    for benign in (
        "Insulin 10 units SC for type 2 DM.",
        "Insulin 10 units SC at 8 pm daily.",
    ):
        res_ok = verify_clinical_safety_invariants(benign, benign)
        assert res_ok["verdict"] == "CLINICAL_SAFETY_PASS", f"False positive on {benign!r}: {res_ok['violations']}"


def test_safety_gate_hindi_and_kannada_negation_target_swap() -> None:
    swaps = [
        # Exact Hindi prompt scenario + contrastive लेकिन + बिना ... के
        ("पेनिसिलिन से एलर्जी नहीं, बुखार है।", "बुखार नहीं, पेनिसिलिन एलर्जी है।"),
        ("बुखार है लेकिन पेनिसिलिन एलर्जी नहीं।", "पेनिसिलिन एलर्जी है लेकिन बुखार नहीं।"),
        ("बिना बुखार के खांसी है।", "बुखार है बिना खांसी के।"),
        ("बिना पेनिसिलिन एलर्जी के बुखार है।", "बिना बुखार के पेनिसिलिन एलर्जी है।"),
        # Kannada scenarios (ಇಲ್ಲ, ಅಲ್ಲದೆ, and contrastive ಆದರೆ)
        ("ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ, ಜ್ವರ ಇದೆ.", "ಜ್ವರ ಇಲ್ಲ, ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇದೆ."),
        ("ಜ್ವರ ಅಲ್ಲದೆ ಕೆಮ್ಮು ಇದೆ.", "ಕೆಮ್ಮು ಅಲ್ಲದೆ ಜ್ವರ ಇದೆ."),
        ("ಜ್ವರ ಇದೆ ಆದರೆ ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ.", "ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇದೆ ಆದರೆ ಜ್ವರ ಇಲ್ಲ."),
        # English contrastive 'but'
        ("Fever present but no penicillin allergy.", "Penicillin allergy present but no fever."),
    ]
    for raw, san in swaps:
        res = verify_clinical_safety_invariants(raw, san)
        assert res["verdict"] == "HARD_HOLD", f"Failed to catch swap: {raw!r} -> {san!r}"
        assert any(v["code"] in ("NEGATION_SCOPE_SWAP", "NEGATION_FLIP") for v in res["violations"])
        assert res["badge"]["invariants"]["negation_polarity_preserved"] is False

    # Legitimate redaction of patient name inside a negated Hindi/Kannada clause MUST PASS
    ok_hi = verify_clinical_safety_invariants("मरीज रमेश को बुखार नहीं है।", "मरीज [PERSON] को बुखार नहीं है।")
    assert ok_hi["verdict"] == "CLINICAL_SAFETY_PASS"
    ok_kn = verify_clinical_safety_invariants("ರೋಗಿ ಬಸವರಾಜು ಅವರಿಗೆ ಜ್ವರ ಇಲ್ಲ.", "ರೋಗಿ [PERSON] ಅವರಿಗೆ ಜ್ವರ ಇಲ್ಲ.")
    assert ok_kn["verdict"] == "CLINICAL_SAFETY_PASS"


def test_safety_gate_route_and_laterality_guards_en_hi_kn() -> None:
    route_swaps = [
        ("Inj Ceftriaxone 1 g IV OD.", "Inj Ceftriaxone 1 g PO OD."),
        ("Inj Heparin 5000 IU SC.", "Inj Heparin 5000 IU IM."),
        ("Topical Mupirocin cream.", "Mupirocin cream."),
        ("Inhaled Salbutamol 2 puffs.", "Salbutamol 2 puffs."),
    ]
    for raw, san in route_swaps:
        res = verify_clinical_safety_invariants(raw, san)
        assert res["verdict"] == "HARD_HOLD", f"Route swap missed: {raw!r} -> {san!r}"
        assert any(v["code"] == "ROUTE_ALTERED_OR_DROPPED" for v in res["violations"])
        assert res["badge"]["invariants"]["routes_preserved"] is False

    lat_swaps = [
        ("Left eye cataract, bilateral pedal edema.", "Right eye cataract, bilateral pedal edema."),
        ("Right femur fracture.", "Left femur fracture."),
        ("Bilateral pleural effusion.", "Pleural effusion."),
        ("बायाँ घुटने में दर्द।", "दायाँ घुटने में दर्द।"),
        ("बायां आंख में सूजन।", "दायां आंख में सूजन।"),
        ("ಎಡ ಕಣ್ಣು ನೋವು.", "ಬಲ ಕಣ್ಣು ನೋವು."),
    ]
    for raw, san in lat_swaps:
        res = verify_clinical_safety_invariants(raw, san)
        assert res["verdict"] == "HARD_HOLD", f"Laterality swap missed: {raw!r} -> {san!r}"
        assert any(v["code"] == "LATERALITY_ALTERED_OR_DROPPED" for v in res["violations"])
        assert res["badge"]["invariants"]["laterality_preserved"] is False


def test_enforce_clinical_safety_release_wrapper_zero_phi_audit_log() -> None:
    audit_log: list[dict] = []
    ok = enforce_clinical_safety_release(
        "Patient Name: Ramesh Rao. No penicillin allergy. Tab Paracetamol 500 mg OD.",
        "Patient Name: [PERSON]. No penicillin allergy. Tab Paracetamol 500 mg OD.",
        source_transform="ocr_redaction",
        audit_log=audit_log,
    )
    assert ok["allowed"] is True
    assert ok["release_decision"] == "RELEASED"
    assert ok["reason_codes"] == []
    assert ok["signature_verified"] is True

    raw_bad = "Patient Name: Secret Person. No penicillin allergy. Tab Metformin 500 mg OD."
    san_bad = "Patient Name: [PERSON]. Penicillin allergy. Tab Metformin 50 mg BD."
    blocked = enforce_clinical_safety_release(
        raw_bad,
        san_bad,
        source_transform="ocr_redaction",
        raise_on_hold=False,
        audit_log=audit_log,
    )
    assert blocked["allowed"] is False
    assert blocked["release_decision"] == "BLOCKED_HARD_HOLD"
    assert {"NEGATION_FLIP", "DOSE_ALTERED_OR_DROPPED", "FREQUENCY_ALTERED_OR_DROPPED"}.issubset(set(blocked["reason_codes"]))
    assert "Secret Person" not in json.dumps(blocked["audit_event"])
    assert len(audit_log) == 2

    with pytest.raises(ClinicalSafetyHoldError) as exc_info:
        enforce_clinical_safety_release(raw_bad, san_bad, raise_on_hold=True)
    assert "NEGATION_FLIP" in exc_info.value.reason_codes


# ---------------------------------------------------------------------------
# F44 L3: Exporters Critical Fixes + L3 Upgrades
# ---------------------------------------------------------------------------

def test_omop_critical_fixes_unknown_sex_no_fake_date_no_fake_hba1c_and_windows_path(tmp_path: Path) -> None:
    # Include apostrophe + space in directory name to test DuckDB path safety on Windows
    omop_dir = tmp_path / "O'Brien's Clinic omop export"
    records = [
        {
            "psn": "PSN-M1",
            "sex": "M",
            "age_band": "40-44",
            "district": "Mysuru",
            "diagnosis": "Dengue fever (A90)",
            "medication": "Paracetamol",
            "visit_date_shifted": "2026-04-10",
            "los_days": 4,
            "lab_name": "Platelet count",
            "lab_value": 85.0,
        },
        {
            "psn": "PSN-U1",
            "sex": "unknown",
            "age_band": "30-34",
            "district": "Lucknow",
            "diagnosis": "Typhoid fever (A01.0)",
            "medication": "Azithromycin",
            # No visit_date_shifted, no los_days -> must NOT invent 2026-06-15!
            # Unknown lab with no loinc_code -> must NOT invent 4548-4 (HbA1c)!
            "lab_name": "Novel proprietary biomarker XYZ",
            "lab_value": 12.3,
        },
        {
            "psn": "PSN-F1",
            "sex": "O",
            "age_band": "50-54",
            "district": "Hubballi",
            "diagnosis": "Type 2 diabetes (E11.9)",
            "visit_start_date_shifted": "2026-05-01",
            "visit_end_date_shifted": "2026-05-07",
            "lab_value": 42.0,  # No lab_name, no loinc_code -> must NOT invent 4548-4!
        },
        {
            "psn": "PSN-REALF",
            "sex": "F",
            "age_band": "25-29",
            "district": "Bengaluru",
            "diagnosis": "Iron deficiency anemia (D50.9)",
            "visit_date_shifted": "2026-05-10",
            "los_days": 2,
            "loinc_code": "718-7",
            "lab_unit": "g/dL",
            "lab_value": 9.8,
        },
    ]

    omop = export_omop_cdm_parquet(records, omop_dir)
    assert omop["duckdb_verified"] is True
    assert omop["quality_counters"]["unknown_gender_concept_count"] == 2
    assert omop["quality_counters"]["missing_visit_start_date_count"] == 1
    assert omop["quality_counters"]["unmapped_loinc_count"] == 2

    persons = {r["person_source_value"]: r for r in pq.read_table(omop_dir / "person.parquet").to_pylist()}
    assert persons["PSN-M1"]["gender_concept_id"] == 8507
    assert persons["PSN-U1"]["gender_concept_id"] == 0  # MUST be 0, NOT 8532!
    assert persons["PSN-F1"]["gender_concept_id"] == 0  # 'O' MUST be 0, NOT 8532!
    assert persons["PSN-REALF"]["gender_concept_id"] == 8532

    visits = pq.read_table(omop_dir / "visit_occurrence.parquet").to_pylist()
    assert visits[0]["visit_start_date_shifted"] == "2026-04-10"
    assert visits[0]["visit_end_date_shifted"] == "2026-04-14"
    assert visits[0]["length_of_stay_days"] == 4
    assert visits[1]["visit_start_date_shifted"] is None  # NO invented "2026-06-15"!
    assert visits[1]["visit_start_date"] is None
    assert visits[1]["visit_end_date_shifted"] is None
    assert visits[2]["visit_start_date_shifted"] == "2026-05-01"
    assert visits[2]["visit_end_date_shifted"] == "2026-05-07"
    assert visits[2]["length_of_stay_days"] == 6

    meas = pq.read_table(omop_dir / "measurement.parquet").to_pylist()
    assert meas[0]["loinc_code"] == "777-3"  # Resolved Platelet via ontology
    assert meas[0]["loinc_unmapped"] is False
    assert meas[1]["loinc_code"] == "0"  # NO fake 4548-4 HbA1c!
    assert meas[1]["measurement_concept_id"] == 0
    assert meas[1]["loinc_unmapped"] is True
    assert meas[1]["unit_source_value"] == ""
    assert meas[2]["loinc_code"] == "0"  # NO fake 4548-4 HbA1c!
    assert meas[2]["loinc_unmapped"] is True
    assert meas[3]["loinc_code"] == "718-7"

    # Also verify FHIR Observation doesn't invent 4548-4 for unmapped labs & Patient gender doesn't prefix-collide
    bundle = export_abdm_nrces_fhir_bundle(records)
    obs = [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "Observation"]
    obs_by_id = {o["id"]: o for o in obs}
    assert obs_by_id["obs-PSN-U1"]["code"]["coding"][0]["code"] == "0"
    assert obs_by_id["obs-PSN-F1"]["code"]["coding"][0]["code"] == "0"
    assert obs_by_id["obs-PSN-M1"]["code"]["coding"][0]["code"] == "777-3"

    fhir_sex_check = export_abdm_nrces_fhir_bundle([
        {"psn": "P-MISS", "sex": "missing"},
        {"psn": "P-FOO", "sex": "foobar"},
        {"psn": "P-OBS", "sex": "obscure"},
        {"psn": "P-OTH", "sex": "other"},
    ])
    genders = {e["resource"]["id"]: e["resource"]["gender"] for e in fhir_sex_check["entry"]}
    assert genders == {"P-MISS": "unknown", "P-FOO": "unknown", "P-OBS": "unknown", "P-OTH": "other"}

    # DuckDB SQL injection-like path with semicolon + apostrophe + spaces
    inj_dir = tmp_path / "O'Brien; DROP TABLE x; --" / "omop export"
    omop_inj = export_omop_cdm_parquet(records[:1], inj_dir)
    assert omop_inj["duckdb_verified"] is True

    # Compatibility with oathward_verify.verify_omop_output(..., strict=True) BEFORE adding card JSONs
    ver = oathward_verify.verify_omop_output(omop_dir, strict=True)
    assert ver["verified"] is True, f"oathward_verify failed: {ver}"


def test_croissant_1_0_full_recordsets_and_cdsco_evidence_driven_booleans_and_html_xss(tmp_path: Path) -> None:
    omop_dir = tmp_path / "omop_full"
    rows = [
        {
            "psn": "PSN-001",
            "sex": "M",
            "age_band": "45-49",
            "district": "Mysuru",
            "diagnosis": "Dengue fever (A90)",
            "medication": "Paracetamol",
            "visit_date_shifted": "2026-04-01",
            "los_days": 3,
            "loinc_code": "777-3",
            "lab_unit": "10*3/uL",
            "lab_value": 95.0,
        },
        {
            "psn": "PSN-002",
            "sex": "F",
            "age_band": "50-54",
            "district": "Lucknow",
            "diagnosis": "Type 2 diabetes (E11.9)",
            "medication": "Metformin",
            "visit_date_shifted": "2026-04-05",
            "los_days": 1,
            "loinc_code": "4548-4",
            "lab_unit": "%",
            "lab_value": 7.8,
        },
    ]
    omop = export_omop_cdm_parquet(rows, omop_dir)
    cards = generate_croissant_and_aikosh_cards(
        "IndicClinAI-L3",
        omop,
        {"k_min": 5, "epsilon": 1.2, "data_residency": "IN", "pii_leakage_verified": 0},
        out_dir=omop_dir,
    )
    cr = cards["croissant"]
    assert cr["@type"] == "sc:Dataset"
    assert cr["conformsTo"] == "http://mlcommons.org/croissant/1.0"
    assert len(cr["distribution"]) == 5
    assert all(d["@type"] == "cr:FileObject" for d in cr["distribution"])
    assert len(cr["recordSet"]) == 5
    rs_names = {rs["name"] for rs in cr["recordSet"]}
    assert rs_names == {"person", "visit_occurrence", "condition_occurrence", "measurement", "drug_exposure"}
    for rs in cr["recordSet"]:
        assert rs["@type"] == "cr:RecordSet"
        assert len(rs["field"]) >= 4
        for fld in rs["field"]:
            assert fld["@type"] == "cr:Field"
            assert fld["dataType"].startswith("sc:")
            assert "fileObject" in fld["source"] and "extract" in fld["source"]
    assert cr["dct:provenance"]["duckdb_verified"] is True
    assert cards["aikosh_bodh_datacard"]["data_residency"] == "IN"
    assert cards["aikosh_bodh_datacard"]["pii_leakage_verified"] == 0

    # 1. Default unverified CDSCO dossier MUST NOT hardcode True!
    unver = generate_cdsco_samd_and_ropa_dossier(
        "IndicClinAI-L3",
        "KMC Mysuru",
        "clinical_ai_training",
        {"k_min": 5},
    )
    samd_u = unver["cdsco_samd_dossier"]
    assert samd_u["data_provenance"]["air_gapped_processing"] is False
    assert samd_u["cybersecurity_and_privacy"]["cert_in_and_dpdp_365d_india_logs"] is False
    assert samd_u["cybersecurity_and_privacy"]["post_quantum_signatures_verified"] is False
    assert samd_u["compliance_summary"]["overall_release_ready"] is False
    assert samd_u["compliance_summary"]["fairness_passed"] is None

    # 2. Failing audit flags produce honest False
    failing = generate_cdsco_samd_and_ropa_dossier(
        "IndicClinAI-Fail",
        "Test Hospital",
        "research",
        {"pii_leakage_verified": 3, "data_residency": "US", "audit_log_retention_days": 90},
        fairness_audit={"a13_fairness_passed": False},
        causal_audit={"a16_causal_integrity_passed": True},
        air_gapped_verified=False,
        pq_signature_verified=False,
        dqd_report={"overall_passed": False, "summary": {"zero_pii_passed": False}},
        safety_gate_result={"safe_to_release": False},
    )
    cs_f = failing["cdsco_samd_dossier"]["compliance_summary"]
    assert cs_f["air_gapped_processing"] is False
    assert cs_f["cert_in_and_dpdp_365d_india_logs"] is False
    assert cs_f["pii_zero_verified"] is False
    assert cs_f["fairness_passed"] is False
    assert cs_f["dqd_passed"] is False
    assert cs_f["safety_gate_passed"] is False
    assert cs_f["overall_release_ready"] is False

    # 2b. String "false" in privacy_guarantees MUST NOT coerce to True
    str_false = generate_cdsco_samd_and_ropa_dossier(
        "IndicClinAI-StrFalse",
        "Test Hospital",
        "research",
        {"air_gapped_processing": "false", "pq_signature_verified": "false", "pii_leakage_verified": 0},
    )
    assert str_false["cdsco_samd_dossier"]["data_provenance"]["air_gapped_processing"] is False
    assert str_false["cdsco_samd_dossier"]["cybersecurity_and_privacy"]["post_quantum_signatures_verified"] is False

    # 3. Real passing audits produce True & printable XSS-safe self-contained HTML dossier
    fhir_bundle = export_abdm_nrces_fhir_bundle(rows)
    dqd_ok = validate_fhir_and_omop_dqd(fhir_bundle=fhir_bundle, omop_dir=omop_dir)
    assert dqd_ok["overall_passed"] is True

    xss_name = 'Indic<script>alert("xss")</script>Dataset'
    xss_fac = 'Clinic" onmouseover="alert(1)'
    passing = generate_cdsco_samd_and_ropa_dossier(
        xss_name,
        xss_fac,
        "clinical_ai_training",
        {"k_min": 5, "pii_leakage_verified": 0},
        fairness_audit={"a13_fairness_passed": True},
        causal_audit={"a16_causal_integrity_passed": True},
        air_gapped_verified=True,
        audit_log_retention_days=365,
        data_residency="IN",
        dqd_report=dqd_ok,
        safety_gate_result={"safe_to_release": True},
        pq_signature_verified=True,
        consent_manager_audit_retention_years=7,
    )
    assert passing["cdsco_samd_dossier"]["compliance_summary"]["overall_release_ready"] is True

    html_path = tmp_path / "cdsco_dossier.html"
    html_out = render_cdsco_samd_html_dossier(passing, out_path=html_path)
    assert html_path.is_file()
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert 'onmouseover="alert(1)"' not in html_out
    assert "http://" not in html_out and "https://" not in html_out
    assert "RELEASE READY" in html_out

    html_fail = render_cdsco_samd_html_dossier(failing)
    assert "NOT RELEASE READY" in html_fail
    assert '<span class="badge fail">FAIL</span>' in html_fail


def test_dqd_validator_catches_conformance_completeness_plausibility_and_pii(tmp_path: Path) -> None:
    bad_dir = tmp_path / "omop_bad"
    bad_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist([
            {"person_id": 1, "person_source_value": "PSN-1", "gender_concept_id": 9999, "age_band": "-5-0", "location_district": "9845012345"},
        ]),
        bad_dir / "person.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {
                "visit_occurrence_id": 1,
                "person_id": 42,  # orphan FK!
                "visit_concept_id": 9202,
                "visit_start_date_shifted": "2026-05-10",
                "visit_end_date_shifted": "2026-05-01",  # end < start!
                "length_of_stay_days": -9,  # negative LOS!
            },
        ]),
        bad_dir / "visit_occurrence.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {
                "condition_occurrence_id": 1,
                "person_id": 99,  # orphan FK!
                "condition_concept_id": -1,  # negative concept_id!
                "icd10_source_value": "",
                "snomed_concept_code": "",
                "condition_display": "12345678901234",  # unspaced 14-digit ABHA!
                "is_rare_disease": False,
            },
        ]),
        bad_dir / "condition_occurrence.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {"measurement_id": 1, "person_id": 1, "loinc_code": "0", "loinc_unmapped": True, "value_as_number": float("nan"), "unit_source_value": ""},
        ]),
        bad_dir / "measurement.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist([
            {"drug_exposure_id": 1, "person_id": 88, "rxnorm_code": "", "drug_display": "email test@example.org"},
        ]),
        bad_dir / "drug_exposure.parquet",
    )

    bad_fhir = {
        "resourceType": "Bundle",
        "entry": [
            {"resource": {"resourceType": "Patient", "gender": "invalid_gender", "id": "P-1"}},
            {"resource": {"resourceType": "Observation", "code": {"coding": [{"code": "0"}]}, "valueQuantity": {"value": float("inf")}}},
        ],
    }

    report = validate_fhir_and_omop_dqd(fhir_bundle=bad_fhir, omop_dir=bad_dir, max_unmapped_ratio=0.25)
    assert report["overall_passed"] is False
    assert report["summary"]["conformance_passed"] is False
    assert report["summary"]["completeness_passed"] is False
    assert report["summary"]["plausibility_passed"] is False
    assert report["summary"]["zero_pii_passed"] is False
    assert "9845012345" not in json.dumps(report)  # zero raw PHI echoed!
    assert "test@example.org" not in json.dumps(report)
    assert "12345678901234" not in json.dumps(report)
    assert "abha_unspaced" in report["omop_stats"]["pii_categories"]

    failed_names = {c["check"] for c in report["checks"] if not c["passed"]}
    assert {
        "fhir_patient_gender_valid",
        "fhir_observation_values_finite",
        "omop_gender_concept_id_valid",
        "omop_age_plausible",
        "omop_visit_end_after_start",
        "omop_length_of_stay_non_negative",
        "omop_visit_person_fk_valid",
        "omop_condition_person_fk_valid",
        "omop_drug_person_fk_valid",
        "omop_concept_ids_non_negative",
        "omop_measurement_values_finite",
        "omop_zero_pii_detected",
        "unmapped_concept_ratio_within_threshold",
    }.issubset(failed_names)


def test_lazy_imports_no_pyarrow_or_duckdb_on_module_load() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import src.clinical_ai.ontology, src.clinical_ai.safety_gate, src.clinical_ai.exporters; "
            "bad = [m for m in ('pyarrow', 'duckdb') if m in sys.modules]; "
            "assert not bad, f'Eagerly imported heavy deps: {bad}'"
        ),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout
