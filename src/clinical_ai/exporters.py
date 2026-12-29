"""Clinical AI Dataset Exporters (Layer 3 + Add-on #7 — F44 L3):
  - ABDM NRCeS FHIR R4 Bundles (profile-tagged, zero-PHI, honest LOINC mapping)
  - OHDSI OMOP CDM v5.4 Parquet Tables (`person`, `visit_occurrence`, `condition_occurrence`,
    `measurement`, `drug_exposure`) written via lazy PyArrow & DuckDB-verified with parameterized paths
  - Full MLCommons Croissant 1.0 (`croissant.json`) with typed `cr:RecordSet` & `cr:Field` definitions
  - AIKosh / ICMR MIDAS / BODH Indian Clinical AI Data Card
  - Offline FHIR R4 + OMOP v5.4 Data Quality Dashboard (DQD) validator (`validate_fhir_and_omop_dqd`)
  - Add-on #7: CDSCO SaMD (MDR 2017) Regulatory Dossier (evidence-driven booleans, zero hardcoded True),
    Printable XSS-Safe Self-Contained HTML Dossier (`render_cdsco_samd_html_dossier`),
    & Automated DPDP/GDPR ROPA Export
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import math
import re
from pathlib import Path
from typing import Any

from src.clinical_ai.ontology import IST, normalize_clinical_concepts

# Valid OHDSI OMOP v5.4 concept IDs (0 = No matching concept / Unknown)
_VALID_GENDER_CONCEPTS = frozenset({0, 8507, 8532})
_VALID_VISIT_CONCEPTS = frozenset({0, 262, 9201, 9202, 9203})

_LOINC_CODE_RE = re.compile(r"^\d{1,7}-\d$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_AGE_BAND_RE = re.compile(r"^\s*(-?\d+)\s*(?:-\s*(-?\d+)|\+)?\s*$")

_OMOP_REQUIRED_TABLES: dict[str, set[str]] = {
    "person": {"person_id", "person_source_value", "gender_concept_id", "age_band", "location_district"},
    "visit_occurrence": {
        "visit_occurrence_id",
        "person_id",
        "visit_concept_id",
        "visit_start_date_shifted",
        "length_of_stay_days",
    },
    "condition_occurrence": {
        "condition_occurrence_id",
        "person_id",
        "icd10_source_value",
        "snomed_concept_code",
        "condition_display",
        "is_rare_disease",
    },
    "measurement": {"measurement_id", "person_id", "loinc_code", "value_as_number", "unit_source_value"},
    "drug_exposure": {"drug_exposure_id", "person_id", "rxnorm_code", "drug_display"},
}

_OMOP_FORBIDDEN_PII_COLUMNS = frozenset({
    "patient_name",
    "full_name",
    "first_name",
    "last_name",
    "given_name",
    "family_name",
    "aadhaar",
    "aadhar",
    "abha",
    "mobile",
    "phone",
    "telephone",
    "email",
    "pan_number",
    "pan_card",
    "ssn",
    "address",
    "street",
    "pincode",
    "dob",
    "date_of_birth",
    "birth_date",
    "mrn",
    "uhid",
    "guardian_name",
    "father_name",
    "mother_name",
})

# PII scan patterns (bounded to avoid false positives on hex digests)
_DQD_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abha_id", re.compile(r"(?<![A-Za-z0-9])\d{2}-\d{4}-\d{4}-\d{4}(?![A-Za-z0-9])")),
    ("abha_unspaced", re.compile(r"(?<![A-Za-z0-9])\d{14}(?![A-Za-z0-9])")),
    ("aadhaar", re.compile(r"(?<![A-Za-z0-9])[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?![A-Za-z0-9])")),
    ("mobile_in", re.compile(r"(?<![A-Za-z0-9])(?:\+91[\s-]?)?[6-9]\d{9}(?![A-Za-z0-9])")),
    ("pan_card", re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")),
    ("email", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")),
)

# Croissant 1.0 typed field specifications matching OMOP CDM v5.4 Parquet schemas
_CROISSANT_FIELD_SPECS: dict[str, list[tuple[str, str, str]]] = {
    "person": [
        ("person_id", "sc:Integer", "Deterministic surrogate integer identifier (zero raw PHI)."),
        ("person_source_value", "sc:Text", "Pseudonymized patient token (PSN)."),
        ("gender_concept_id", "sc:Integer", "OMOP gender concept ID (8507=Male, 8532=Female, 0=Unknown)."),
        ("age_band", "sc:Text", "Generalized 5-year age band for k-anonymity."),
        ("location_district", "sc:Text", "Generalized Indian administrative district."),
    ],
    "visit_occurrence": [
        ("visit_occurrence_id", "sc:Integer", "Unique surrogate visit identifier."),
        ("person_id", "sc:Integer", "Foreign key referencing person.person_id."),
        ("visit_concept_id", "sc:Integer", "OMOP visit concept ID (9201=Inpatient, 9202=Outpatient, 9203=ER, 0=Unknown)."),
        ("visit_start_date_shifted", "sc:Date", "IST interval-preserving shifted visit start date (nullable when absent)."),
        ("visit_start_date", "sc:Date", "OMOP v5.4 shifted visit start date alias (nullable when absent)."),
        ("visit_end_date_shifted", "sc:Date", "IST interval-preserving shifted visit end date derived from LOS or source end date."),
        ("visit_end_date", "sc:Date", "OMOP v5.4 shifted visit end date alias (nullable when absent)."),
        ("length_of_stay_days", "sc:Integer", "Preserved inpatient/visit length of stay in calendar days (nullable when absent)."),
    ],
    "condition_occurrence": [
        ("condition_occurrence_id", "sc:Integer", "Unique surrogate condition occurrence identifier."),
        ("person_id", "sc:Integer", "Foreign key referencing person.person_id."),
        ("condition_concept_id", "sc:Integer", "OMOP standard condition concept ID (0 when unmapped to OHDSI concept integer)."),
        ("icd10_source_value", "sc:Text", "Normalized ICD-10 diagnosis code."),
        ("snomed_concept_code", "sc:Text", "Mapped SNOMED-CT concept code."),
        ("condition_display", "sc:Text", "Canonical clinical condition display label."),
        ("is_rare_disease", "sc:Boolean", "Flag indicating rare disease / orphan condition requiring fairness monitoring."),
    ],
    "measurement": [
        ("measurement_id", "sc:Integer", "Unique surrogate measurement identifier."),
        ("person_id", "sc:Integer", "Foreign key referencing person.person_id."),
        ("measurement_concept_id", "sc:Integer", "OMOP standard measurement concept ID (0 when unmapped)."),
        ("loinc_code", "sc:Text", "Mapped LOINC code, or '0' when unmapped (never arbitrarily defaulted)."),
        ("loinc_unmapped", "sc:Boolean", "Explicit flag indicating the measurement lacks a verified LOINC mapping."),
        ("value_as_number", "sc:Float", "Numeric laboratory or vital sign measurement value."),
        ("unit_source_value", "sc:Text", "Canonical or source unit of measurement (empty if unavailable)."),
    ],
    "drug_exposure": [
        ("drug_exposure_id", "sc:Integer", "Unique surrogate drug exposure identifier."),
        ("person_id", "sc:Integer", "Foreign key referencing person.person_id."),
        ("drug_concept_id", "sc:Integer", "OMOP standard drug concept ID (0 when unmapped to OHDSI concept integer)."),
        ("rxnorm_code", "sc:Text", "Normalized RxNorm concept code."),
        ("atc_code", "sc:Text", "WHO ATC pharmacological classification code."),
        ("drug_display", "sc:Text", "Canonical unitless medication display name."),
    ],
}


def _map_biological_sex_to_omop(raw_sex: Any) -> int:
    """Map biological sex to OMOP v5.4 gender_concept_id: 8507=Male, 8532=Female, 0=Unknown."""
    s = str(raw_sex or "").strip().upper()
    if s in ("M", "MALE", "MAN", "BOY"):
        return 8507
    if s in ("F", "FEMALE", "WOMAN", "GIRL"):
        return 8532
    return 0


def _map_visit_concept_id(rec: dict[str, Any]) -> int:
    """Validate and map OMOP v5.4 visit_concept_id; invalid values map to 0 (Unknown)."""
    raw_vcid = rec.get("visit_concept_id")
    if raw_vcid is not None and raw_vcid != "" and not isinstance(raw_vcid, bool):
        try:
            vcid = int(raw_vcid)
            return vcid if vcid in _VALID_VISIT_CONCEPTS else 0
        except (TypeError, ValueError):
            return 0
    vtype = str(rec.get("visit_type") or "").strip().lower()
    if vtype in ("inpatient", "ipd", "admitted"):
        return 9201
    if vtype in ("emergency", "er", "ed", "casualty"):
        return 9203
    if vtype in ("outpatient", "opd", "ambulatory"):
        return 9202
    if vtype:
        return 0
    return 9202


def _parse_iso_date(raw: Any) -> dt.date | None:
    """Parse strict ISO calendar date (YYYY-MM-DD) or ISO timestamp prefix; return None when absent/invalid."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    date_part = s[:10]
    m = _ISO_DATE_RE.match(date_part)
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _resolve_visit_dates_and_los(
    rec: dict[str, Any],
    *,
    cohort_baseline_date: str | None = None,
) -> tuple[str | None, str | None, int | None]:
    """Derive (visit_start_date, visit_end_date, length_of_stay_days) without inventing fallback dates."""
    start_dt = (
        _parse_iso_date(rec.get("visit_start_date_shifted"))
        or _parse_iso_date(rec.get("visit_date_shifted"))
        or _parse_iso_date(rec.get("visit_start_date"))
        or _parse_iso_date(cohort_baseline_date)
    )
    end_dt = (
        _parse_iso_date(rec.get("visit_end_date_shifted"))
        or _parse_iso_date(rec.get("visit_end_date"))
    )
    raw_los = rec.get("los_days") if rec.get("los_days") is not None else rec.get("length_of_stay_days")
    los_days: int | None = None
    if raw_los is not None and raw_los != "" and not isinstance(raw_los, bool):
        try:
            los_days = int(raw_los)
        except (TypeError, ValueError):
            los_days = None

    if start_dt is not None and end_dt is not None:
        computed_los = (end_dt - start_dt).days
        if los_days is None:
            los_days = computed_los
    elif start_dt is not None and los_days is not None and los_days >= 0:
        end_dt = start_dt + dt.timedelta(days=los_days)
    elif end_dt is not None and los_days is not None and los_days >= 0:
        start_dt = end_dt - dt.timedelta(days=los_days)

    return (
        start_dt.isoformat() if start_dt is not None else None,
        end_dt.isoformat() if end_dt is not None else None,
        los_days,
    )


def _resolve_loinc_mapping(rec: dict[str, Any]) -> tuple[str, str, bool]:
    """Resolve (loinc_code, unit_source_value, is_unmapped) honestly without defaulting to HbA1c 4548-4."""
    explicit_loinc = str(rec.get("loinc_code") or "").strip()
    explicit_unit = str(rec.get("lab_unit") or "").strip()
    if explicit_loinc and explicit_loinc != "0" and _LOINC_CODE_RE.match(explicit_loinc):
        return explicit_loinc, explicit_unit, False

    lab_name = str(rec.get("lab_name") or "").strip()
    if lab_name:
        lab_concepts = normalize_clinical_concepts(lab_name).get("labs") or []
        if lab_concepts:
            matched = lab_concepts[0]
            return str(matched["loinc"]), explicit_unit or str(matched.get("unit") or ""), False

    return "0", explicit_unit, True


def _validate_positive_int_concept(raw_val: Any) -> int:
    """Validate an OMOP concept_id integer; return 0 (Unknown/Unmapped) when absent or invalid."""
    if raw_val is None or raw_val == "" or isinstance(raw_val, bool):
        return 0
    try:
        cid = int(raw_val)
        return cid if cid > 0 else 0
    except (TypeError, ValueError):
        return 0


def _table_from_pylist_typed(rows: list[dict[str, Any]], pa_mod: Any) -> Any:
    """Build a PyArrow table ensuring all-None columns still carry concrete Arrow types."""
    schema_fields: list[Any] = []
    keys = list(rows[0].keys()) if rows else []
    for k in keys:
        non_null = [r[k] for r in rows if r.get(k) is not None]
        if not non_null:
            if k.endswith("_id") or k.endswith("_days"):
                schema_fields.append(pa_mod.field(k, pa_mod.int64()))
            elif k.startswith("is_") or k.endswith("_unmapped"):
                schema_fields.append(pa_mod.field(k, pa_mod.bool_()))
            elif k == "value_as_number":
                schema_fields.append(pa_mod.field(k, pa_mod.float64()))
            else:
                schema_fields.append(pa_mod.field(k, pa_mod.string()))
        elif all(isinstance(v, bool) for v in non_null):
            schema_fields.append(pa_mod.field(k, pa_mod.bool_()))
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
            schema_fields.append(pa_mod.field(k, pa_mod.int64()))
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
            schema_fields.append(pa_mod.field(k, pa_mod.float64()))
        else:
            schema_fields.append(pa_mod.field(k, pa_mod.string()))
    return pa_mod.Table.from_pylist(rows, schema=pa_mod.schema(schema_fields))


def _map_biological_sex_to_fhir(raw_sex: Any) -> str:
    """Map biological sex strictly to FHIR R4 administrative gender without prefix collisions."""
    s = str(raw_sex or "").strip().upper()
    if s in ("M", "MALE", "MAN", "BOY"):
        return "male"
    if s in ("F", "FEMALE", "WOMAN", "GIRL"):
        return "female"
    if s in ("O", "OTHER"):
        return "other"
    return "unknown"


def export_abdm_nrces_fhir_bundle(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert sanitized clinical cohort records into a zero-PHI ABDM NRCeS FHIR R4 Bundle."""
    entries: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        psn = str(rec.get("psn") or f"PSN-ROW-{idx + 1}")
        gender = _map_biological_sex_to_fhir(rec.get("sex"))
        age_band = str(rec.get("age_band") or "unknown")
        district = str(rec.get("district") or "Unknown")

        entries.append(
            {
                "fullUrl": f"urn:uuid:patient-{psn}",
                "resource": {
                    "resourceType": "Patient",
                    "id": psn,
                    "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient"]},
                    "identifier": [{"system": "https://oathward.in/psn", "value": psn}],
                    "gender": gender,
                    "address": [{"district": district, "country": "IN"}],
                    "extension": [
                        {"url": "https://oathward.in/fhir/age-band", "valueString": age_band}
                    ],
                },
            }
        )

        # Normalize diagnosis/medications/labs into FHIR Condition/Observation resources
        diag_text = str(rec.get("diagnosis") or rec.get("icd10") or "")
        concepts = normalize_clinical_concepts(diag_text + " " + str(rec.get("medication") or ""))
        for c_idx, cond in enumerate(concepts["conditions"]):
            entries.append(
                {
                    "fullUrl": f"urn:uuid:cond-{psn}-{c_idx}",
                    "resource": {
                        "resourceType": "Condition",
                        "id": f"cond-{psn}-{c_idx}",
                        "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/Condition"]},
                        "subject": {"reference": f"Patient/{psn}"},
                        "code": {
                            "coding": [
                                {"system": "http://hl7.org/fhir/sid/icd-10", "code": cond["icd10"], "display": cond["display"]}
                            ]
                        },
                    },
                }
            )
        if rec.get("lab_value") is not None:
            loinc_code, lab_unit, loinc_unmapped = _resolve_loinc_mapping(rec)
            obs_resource: dict[str, Any] = {
                "resourceType": "Observation",
                "id": f"obs-{psn}",
                "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation"]},
                "status": "final",
                "subject": {"reference": f"Patient/{psn}"},
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": loinc_code,
                            "display": str(rec.get("lab_name") or ("Unmapped Clinical Lab" if loinc_unmapped else "Clinical Lab")),
                        }
                    ]
                },
                "valueQuantity": {"value": float(rec["lab_value"]), "unit": lab_unit},
            }
            if loinc_unmapped:
                obs_resource["extension"] = [
                    {"url": "https://oathward.in/fhir/loinc-unmapped", "valueBoolean": True}
                ]
            entries.append({"fullUrl": f"urn:uuid:obs-{psn}", "resource": obs_resource})

    return {
        "resourceType": "Bundle",
        "id": "oathward-abdm-nrces-bundle",
        "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentBundle"]},
        "type": "collection",
        "timestamp": dt.datetime.now(IST).isoformat(),
        "total": len(entries),
        "entry": entries,
    }


def export_omop_cdm_parquet(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    cohort_baseline_date: str | None = None,
) -> dict[str, Any]:
    """Export sanitized clinical cohort to OHDSI OMOP CDM v5.4 Parquet tables & verify with DuckDB."""
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    person_rows: list[dict[str, Any]] = []
    visit_rows: list[dict[str, Any]] = []
    cond_rows: list[dict[str, Any]] = []
    meas_rows: list[dict[str, Any]] = []
    drug_rows: list[dict[str, Any]] = []

    unmapped_loinc_count = 0
    unknown_sex_count = 0
    missing_visit_date_count = 0

    for i, rec in enumerate(records, start=1):
        psn = str(rec.get("psn") or f"PSN-{i}")
        # Deterministic integer surrogate person_id from PSN (zero raw PHI)
        pid = int(hashlib.sha256(psn.encode("utf-8")).hexdigest()[:12], 16) % (2**31 - 1)
        sex_code = _map_biological_sex_to_omop(rec.get("sex"))
        if sex_code == 0:
            unknown_sex_count += 1
        person_rows.append(
            {
                "person_id": pid,
                "person_source_value": psn,
                "gender_concept_id": sex_code,
                "age_band": str(rec.get("age_band") or "unknown"),
                "location_district": str(rec.get("district") or "Unknown"),
            }
        )

        v_start, v_end, los_days = _resolve_visit_dates_and_los(
            rec, cohort_baseline_date=cohort_baseline_date
        )
        if v_start is None:
            missing_visit_date_count += 1
        visit_rows.append(
            {
                "visit_occurrence_id": i,
                "person_id": pid,
                "visit_concept_id": _map_visit_concept_id(rec),
                "visit_start_date_shifted": v_start,
                "visit_start_date": v_start,
                "visit_end_date_shifted": v_end,
                "visit_end_date": v_end,
                "length_of_stay_days": los_days,
            }
        )

        concepts = normalize_clinical_concepts(
            str(rec.get("diagnosis") or "") + " " + str(rec.get("medication") or "")
        )
        for cond in concepts["conditions"]:
            cond_rows.append(
                {
                    "condition_occurrence_id": len(cond_rows) + 1,
                    "person_id": pid,
                    "condition_concept_id": _validate_positive_int_concept(rec.get("condition_concept_id")),
                    "icd10_source_value": cond["icd10"],
                    "snomed_concept_code": cond["snomed_ct"],
                    "condition_display": cond["display"],
                    "is_rare_disease": bool(cond["is_rare_disease"]),
                }
            )
        if rec.get("lab_value") is not None:
            loinc_code, lab_unit, loinc_unmapped = _resolve_loinc_mapping(rec)
            if loinc_unmapped:
                unmapped_loinc_count += 1
            meas_rows.append(
                {
                    "measurement_id": len(meas_rows) + 1,
                    "person_id": pid,
                    "measurement_concept_id": (
                        0 if loinc_unmapped else _validate_positive_int_concept(rec.get("measurement_concept_id"))
                    ),
                    "loinc_code": loinc_code,
                    "loinc_unmapped": loinc_unmapped,
                    "value_as_number": float(rec["lab_value"]),
                    "unit_source_value": lab_unit,
                }
            )
        for drg in concepts["medications"]:
            drug_rows.append(
                {
                    "drug_exposure_id": len(drug_rows) + 1,
                    "person_id": pid,
                    "drug_concept_id": _validate_positive_int_concept(rec.get("drug_concept_id")),
                    "rxnorm_code": drg["rxnorm"],
                    "atc_code": drg.get("atc", ""),
                    "drug_display": drg["display"],
                }
            )

    tables_spec: dict[str, list[dict[str, Any]]] = {
        "person.parquet": person_rows or [
            {"person_id": 0, "person_source_value": "", "gender_concept_id": 0, "age_band": "", "location_district": ""}
        ],
        "visit_occurrence.parquet": visit_rows or [
            {
                "visit_occurrence_id": 0,
                "person_id": 0,
                "visit_concept_id": 0,
                "visit_start_date_shifted": None,
                "visit_start_date": None,
                "visit_end_date_shifted": None,
                "visit_end_date": None,
                "length_of_stay_days": None,
            }
        ],
        "condition_occurrence.parquet": cond_rows or [
            {
                "condition_occurrence_id": 0,
                "person_id": 0,
                "condition_concept_id": 0,
                "icd10_source_value": "",
                "snomed_concept_code": "",
                "condition_display": "",
                "is_rare_disease": False,
            }
        ],
        "measurement.parquet": meas_rows or [
            {
                "measurement_id": 0,
                "person_id": 0,
                "measurement_concept_id": 0,
                "loinc_code": "0",
                "loinc_unmapped": True,
                "value_as_number": 0.0,
                "unit_source_value": "",
            }
        ],
        "drug_exposure.parquet": drug_rows or [
            {
                "drug_exposure_id": 0,
                "person_id": 0,
                "drug_concept_id": 0,
                "rxnorm_code": "",
                "atc_code": "",
                "drug_display": "",
            }
        ],
    }

    written: dict[str, dict[str, Any]] = {}
    con = duckdb.connect(":memory:")
    try:
        for fname, rows in tables_spec.items():
            tbl = _table_from_pylist_typed(rows, pa)
            fpath = out_dir / fname
            path_str = fpath.as_posix()
            if "\x00" in path_str:
                raise ValueError(f"Invalid NUL byte in Parquet output path: {fname}")
            pq.write_table(tbl, fpath, compression="snappy")
            cnt = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [path_str]).fetchone()[0]
            written[fname] = {
                "path": str(fpath),
                "rows": int(cnt),
                "bytes": fpath.stat().st_size,
                "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
                "columns": list(tbl.column_names),
            }
    finally:
        con.close()

    return {
        "omop_cdm_version": "5.4",
        "tables": written,
        "duckdb_verified": True,
        "quality_counters": {
            "unknown_gender_concept_count": unknown_sex_count,
            "missing_visit_start_date_count": missing_visit_date_count,
            "unmapped_loinc_count": unmapped_loinc_count,
        },
    }


def generate_croissant_and_aikosh_cards(
    dataset_name: str,
    omop_export: dict[str, Any],
    privacy_guarantees: dict[str, Any],
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate full MLCommons Croissant 1.0 (`RecordSet` + typed `Field`) + AIKosh/ICMR MIDAS/BODH Data Card."""
    now_ist = dt.datetime.now(IST).isoformat()
    distribution: list[dict[str, Any]] = []
    record_sets: list[dict[str, Any]] = []

    for fname, meta in (omop_export.get("tables") or {}).items():
        distribution.append(
            {
                "@type": "cr:FileObject",
                "@id": fname,
                "name": fname,
                "contentUrl": fname,
                "encodingFormat": "application/vnd.apache.parquet",
                "sha256": meta.get("sha256", ""),
                "contentSize": f"{meta.get('bytes', 0)} B",
            }
        )
        stem = fname[:-8] if fname.endswith(".parquet") else Path(fname).stem
        field_specs = _CROISSANT_FIELD_SPECS.get(stem, [])
        cols_present = set(meta.get("columns") or [])
        fields: list[dict[str, Any]] = []
        for col_name, dtype, desc in field_specs:
            if cols_present and col_name not in cols_present:
                continue
            fields.append(
                {
                    "@type": "cr:Field",
                    "@id": f"{stem}/{col_name}",
                    "name": col_name,
                    "description": desc,
                    "dataType": dtype,
                    "source": {
                        "fileObject": {"@id": fname},
                        "extract": {"column": col_name},
                    },
                }
            )
        if fields:
            record_sets.append(
                {
                    "@type": "cr:RecordSet",
                    "@id": stem,
                    "name": stem,
                    "description": f"OHDSI OMOP CDM v5.4 `{stem}` table exported by OathWard.",
                    "field": fields,
                }
            )

    croissant = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "sc": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "dct": "http://purl.org/dc/terms/",
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "dct:conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": dataset_name,
        "description": "Zero-PHI Indian trilingual (EN/HI/KN) clinical AI dataset sanitized by OathWard.",
        "datePublished": now_ist,
        "inLanguage": ["en", "hi", "kn"],
        "license": "https://oathward.in/licenses/icmr-research-zero-phi-v1",
        "dct:provenance": {
            "generator": "OathWard Clinical AI Exporter",
            "generated_at_ist": now_ist,
            "timezone": "IST (+05:30)",
            "omop_cdm_version": str(omop_export.get("omop_cdm_version") or "5.4"),
            "standards": ["OHDSI OMOP CDM 5.4", "ABDM NRCeS FHIR R4", "ICD-10", "SNOMED-CT", "LOINC", "RxNorm", "WHO ATC"],
            "duckdb_verified": bool(omop_export.get("duckdb_verified", False)),
        },
        "distribution": distribution,
        "recordSet": record_sets,
        "oathward:privacyGuarantees": privacy_guarantees,
    }

    pii_verified = privacy_guarantees.get("pii_leakage_verified")
    aikosh_bodh_card = {
        "schema": "india-ai.aikosh-midas-bodh.datacard/v1",
        "dataset_name": dataset_name,
        "generated_at_ist": now_ist,
        "regulatory_alignment": [
            "DPDP Act 2023 & DPDP Rules 2025 (G.S.R. 846(E))",
            "ABDM Health Data Management Policy & NRCeS FHIR R4",
            "ICMR National Ethical Guidelines & MIDAS/BODH Readiness",
            "IndiaAI AIKosh Sovereign Dataset Standard",
        ],
        "provenance": {
            "source_pipeline": "OathWard Clinical AI Exporter",
            "croissant_conforms_to": "http://mlcommons.org/croissant/1.0",
            "croissant_record_sets": [rs["name"] for rs in record_sets],
            "omop_cdm_version": str(omop_export.get("omop_cdm_version") or "5.4"),
        },
        "languages_covered": ["en", "hi", "kn"],
        "data_residency": str(privacy_guarantees.get("data_residency") or "UNSPECIFIED"),
        "pii_leakage_verified": pii_verified,
        "privacy_envelope": privacy_guarantees,
        "omop_tables": list((omop_export.get("tables") or {}).keys()),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "croissant.json").write_text(json.dumps(croissant, indent=2), encoding="utf-8")
        (out_dir / "aikosh_bodh_datacard.json").write_text(json.dumps(aikosh_bodh_card, indent=2), encoding="utf-8")

    return {"croissant": croissant, "aikosh_bodh_datacard": aikosh_bodh_card}


def _scan_text_for_pii_dqd(text: str) -> list[str]:
    """Return sorted PII category names matched (never echoes raw PHI values)."""
    hits: set[str] = set()
    for cat, pat in _DQD_PII_PATTERNS:
        if pat.search(text):
            hits.add(cat)
    return sorted(hits)


def _age_band_bounds(raw_band: Any) -> tuple[int, int] | None:
    if raw_band is None:
        return None
    s = str(raw_band).strip()
    if not s or s.lower() == "unknown":
        return None
    m = _AGE_BAND_RE.match(s)
    if not m:
        return None
    low = int(m.group(1))
    high = int(m.group(2)) if m.group(2) is not None else low
    return (low, high)


def validate_fhir_and_omop_dqd(
    fhir_bundle: dict[str, Any] | None = None,
    omop_dir: str | Path | None = None,
    *,
    max_unmapped_ratio: float = 0.25,
) -> dict[str, Any]:
    """Offline FHIR R4 + OMOP v5.4 Data Quality Dashboard (DQD) validator.

    Checks conformance, completeness, plausibility (negative ages, visit_end < visit_start,
    unmapped concept ratios, non-finite values, orphan foreign keys), and zero-PII guarantees.
    """
    checks: list[dict[str, Any]] = []
    fhir_stats: dict[str, Any] = {"evaluated": False}
    omop_stats: dict[str, Any] = {"evaluated": False}
    total_concepts = 0
    unmapped_concepts = 0

    def _add(category: str, name: str, passed: bool, failed_count: int = 0, details: str = "") -> None:
        checks.append(
            {
                "category": category,
                "check": name,
                "passed": bool(passed),
                "failed_count": int(failed_count),
                "details": details,
            }
        )

    if fhir_bundle is None and omop_dir is None:
        _add("conformance", "input_provided", False, 1, "Neither fhir_bundle nor omop_dir was provided.")

    # --- FHIR R4 validation ---
    if fhir_bundle is not None:
        fhir_stats["evaluated"] = True
        is_bundle = isinstance(fhir_bundle, dict) and fhir_bundle.get("resourceType") == "Bundle"
        _add("conformance", "fhir_bundle_resource_type", is_bundle, 0 if is_bundle else 1, "Expected resourceType=Bundle")
        entries = fhir_bundle.get("entry") if isinstance(fhir_bundle, dict) and isinstance(fhir_bundle.get("entry"), list) else []
        fhir_stats["entry_count"] = len(entries)

        bad_gender = 0
        bad_obs_val = 0
        missing_rtype = 0
        fhir_obs_total = 0
        fhir_obs_unmapped = 0
        fhir_pii_cats: set[str] = set()

        for ent in entries:
            res = ent.get("resource") if isinstance(ent, dict) else None
            if not isinstance(res, dict) or not res.get("resourceType"):
                missing_rtype += 1
                continue
            rtype = res["resourceType"]
            if rtype == "Patient":
                g = str(res.get("gender") or "")
                if g not in ("male", "female", "other", "unknown"):
                    bad_gender += 1
            elif rtype == "Observation":
                fhir_obs_total += 1
                codings = (res.get("code") or {}).get("coding") or []
                code_str = str(codings[0].get("code") or "") if codings and isinstance(codings[0], dict) else ""
                if not code_str or code_str == "0" or not _LOINC_CODE_RE.match(code_str):
                    fhir_obs_unmapped += 1
                vq = res.get("valueQuantity") or {}
                if "value" in vq:
                    try:
                        fv = float(vq["value"])
                        if not math.isfinite(fv):
                            bad_obs_val += 1
                    except (TypeError, ValueError):
                        bad_obs_val += 1

        total_concepts += fhir_obs_total
        unmapped_concepts += fhir_obs_unmapped
        fhir_pii_cats.update(_scan_text_for_pii_dqd(json.dumps(fhir_bundle, ensure_ascii=False)))

        _add("conformance", "fhir_entries_have_resource_type", missing_rtype == 0, missing_rtype)
        _add("conformance", "fhir_patient_gender_valid", bad_gender == 0, bad_gender)
        _add("plausibility", "fhir_observation_values_finite", bad_obs_val == 0, bad_obs_val)
        _add(
            "zero_pii",
            "fhir_zero_pii_detected",
            len(fhir_pii_cats) == 0,
            len(fhir_pii_cats),
            ",".join(sorted(fhir_pii_cats)),
        )
        fhir_stats["observations_total"] = fhir_obs_total
        fhir_stats["observations_unmapped"] = fhir_obs_unmapped
        fhir_stats["pii_categories"] = sorted(fhir_pii_cats)

    # --- OMOP CDM v5.4 Parquet validation (lazy PyArrow) ---
    if omop_dir is not None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        omop_stats["evaluated"] = True
        pdir = Path(omop_dir)
        if not pdir.is_dir():
            _add("conformance", "omop_directory_exists", False, 1, f"Missing directory: {pdir.name}")
        else:
            loaded_tables: dict[str, list[dict[str, Any]]] = {}
            forbidden_found: list[str] = []
            missing_cols: list[str] = []
            omop_pii_cats: set[str] = set()

            for tname, req_cols in _OMOP_REQUIRED_TABLES.items():
                fp = pdir / f"{tname}.parquet"
                if not fp.is_file():
                    _add("conformance", f"omop_table_{tname}_present", False, 1, f"Missing {tname}.parquet")
                    continue
                tbl = pq.read_table(fp)
                cols = set(tbl.column_names)
                miss = sorted(req_cols - cols)
                if miss:
                    missing_cols.append(f"{tname}:{','.join(miss)}")
                bad = sorted(c for c in cols if c.lower() in _OMOP_FORBIDDEN_PII_COLUMNS)
                for c in bad:
                    forbidden_found.append(f"{tname}.{c}")

                # Zero-PII scan over string columns
                for field in tbl.schema:
                    if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                        vals = [str(v) for v in tbl.column(field.name).to_pylist() if v is not None]
                        if vals:
                            omop_pii_cats.update(_scan_text_for_pii_dqd(" | ".join(vals)))

                loaded_tables[tname] = tbl.to_pylist()

            _add("conformance", "omop_required_tables_present", len(loaded_tables) == len(_OMOP_REQUIRED_TABLES), len(_OMOP_REQUIRED_TABLES) - len(loaded_tables))
            _add("conformance", "omop_required_columns_present", len(missing_cols) == 0, len(missing_cols), "; ".join(missing_cols))
            _add("zero_pii", "omop_no_forbidden_pii_columns", len(forbidden_found) == 0, len(forbidden_found), "; ".join(forbidden_found))
            _add("zero_pii", "omop_zero_pii_detected", len(omop_pii_cats) == 0, len(omop_pii_cats), ",".join(sorted(omop_pii_cats)))

            # Person checks: valid gender_concept_id, plausible ages, missing PSN
            persons = loaded_tables.get("person", [])
            valid_pids = {r.get("person_id") for r in persons if r.get("person_id") is not None}
            bad_gcid = sum(1 for r in persons if r.get("gender_concept_id") not in _VALID_GENDER_CONCEPTS)
            missing_psn = sum(1 for r in persons if not str(r.get("person_source_value") or "").strip())
            bad_age = 0
            for r in persons:
                age_val = r.get("age")
                if age_val is not None:
                    try:
                        av = float(age_val)
                        if av < 0 or av > 125:
                            bad_age += 1
                            continue
                    except (TypeError, ValueError):
                        bad_age += 1
                        continue
                bounds = _age_band_bounds(r.get("age_band"))
                if bounds is not None and (bounds[0] < 0 or bounds[1] > 125 or bounds[0] > bounds[1]):
                    bad_age += 1

            _add("conformance", "omop_gender_concept_id_valid", bad_gcid == 0, bad_gcid)
            _add("completeness", "omop_person_source_value_present", missing_psn == 0, missing_psn)
            _add("plausibility", "omop_age_plausible", bad_age == 0, bad_age)

            # Visit checks: valid visit_concept_id, visit_end >= visit_start, negative LOS, orphan FK
            visits = loaded_tables.get("visit_occurrence", [])
            bad_vcid = sum(1 for r in visits if r.get("visit_concept_id") not in _VALID_VISIT_CONCEPTS)
            bad_visit_order = 0
            bad_los = 0
            missing_vstart = 0
            orphan_visits = 0
            for r in visits:
                if persons and r.get("person_id") not in valid_pids:
                    orphan_visits += 1
                vs = _parse_iso_date(r.get("visit_start_date_shifted") or r.get("visit_start_date"))
                ve = _parse_iso_date(r.get("visit_end_date_shifted") or r.get("visit_end_date"))
                if vs is None:
                    missing_vstart += 1
                if vs is not None and ve is not None and ve < vs:
                    bad_visit_order += 1
                los = r.get("length_of_stay_days")
                if los is not None:
                    try:
                        if int(los) < 0:
                            bad_los += 1
                    except (TypeError, ValueError):
                        bad_los += 1

            _add("conformance", "omop_visit_concept_id_valid", bad_vcid == 0, bad_vcid)
            _add("plausibility", "omop_visit_end_after_start", bad_visit_order == 0, bad_visit_order)
            _add("plausibility", "omop_length_of_stay_non_negative", bad_los == 0, bad_los)
            _add("completeness", "omop_visit_start_date_complete", missing_vstart == 0, missing_vstart)
            _add("plausibility", "omop_visit_person_fk_valid", orphan_visits == 0, orphan_visits)

            # Measurement checks: finite values, unmapped LOINC ratio, orphan FK
            meas = loaded_tables.get("measurement", [])
            meas_unmapped = 0
            bad_meas_val = 0
            orphan_meas = 0
            for r in meas:
                if persons and r.get("person_id") not in valid_pids:
                    orphan_meas += 1
                lc = str(r.get("loinc_code") or "").strip()
                if not lc or lc == "0" or not _LOINC_CODE_RE.match(lc) or bool(r.get("loinc_unmapped")):
                    meas_unmapped += 1
                val = r.get("value_as_number")
                if val is not None:
                    try:
                        if not math.isfinite(float(val)):
                            bad_meas_val += 1
                    except (TypeError, ValueError):
                        bad_meas_val += 1
            total_concepts += len(meas)
            unmapped_concepts += meas_unmapped
            _add("plausibility", "omop_measurement_values_finite", bad_meas_val == 0, bad_meas_val)
            _add("plausibility", "omop_measurement_person_fk_valid", orphan_meas == 0, orphan_meas)

            # Condition & drug orphan FK, concept_id non-negativity, and mapping completeness
            conds = loaded_tables.get("condition_occurrence", [])
            drugs = loaded_tables.get("drug_exposure", [])
            orphan_conds = sum(1 for r in conds if persons and r.get("person_id") not in valid_pids)
            orphan_drugs = sum(1 for r in drugs if persons and r.get("person_id") not in valid_pids)

            bad_concept_ids = 0
            for tbl_rows, cid_col in (
                (conds, "condition_concept_id"),
                (meas, "measurement_concept_id"),
                (drugs, "drug_concept_id"),
            ):
                for r in tbl_rows:
                    if cid_col not in r or r.get(cid_col) is None:
                        continue
                    raw_cid = r.get(cid_col)
                    if isinstance(raw_cid, bool):
                        bad_concept_ids += 1
                        continue
                    try:
                        if int(raw_cid) < 0:
                            bad_concept_ids += 1
                    except (TypeError, ValueError):
                        bad_concept_ids += 1

            cond_unmapped = sum(1 for r in conds if not str(r.get("icd10_source_value") or "").strip())
            drug_unmapped = sum(1 for r in drugs if not str(r.get("rxnorm_code") or "").strip())
            total_concepts += len(conds) + len(drugs)
            unmapped_concepts += cond_unmapped + drug_unmapped

            _add("plausibility", "omop_condition_person_fk_valid", orphan_conds == 0, orphan_conds)
            _add("plausibility", "omop_drug_person_fk_valid", orphan_drugs == 0, orphan_drugs)
            _add("conformance", "omop_concept_ids_non_negative", bad_concept_ids == 0, bad_concept_ids)

            omop_stats.update({
                "tables_loaded": sorted(loaded_tables.keys()),
                "person_rows": len(persons),
                "visit_rows": len(visits),
                "condition_rows": len(conds),
                "measurement_rows": len(meas),
                "drug_rows": len(drugs),
                "measurement_unmapped_loinc": meas_unmapped,
                "pii_categories": sorted(omop_pii_cats),
            })

    unmapped_ratio = round(unmapped_concepts / total_concepts, 4) if total_concepts > 0 else 0.0
    _add(
        "completeness",
        "unmapped_concept_ratio_within_threshold",
        unmapped_ratio <= max_unmapped_ratio,
        unmapped_concepts,
        f"ratio={unmapped_ratio:.4f} threshold={max_unmapped_ratio:.4f} ({unmapped_concepts}/{total_concepts})",
    )

    def _cat_ok(cat: str) -> bool:
        c_items = [c for c in checks if c["category"] == cat]
        return all(c["passed"] for c in c_items) if c_items else True

    overall_passed = bool(checks) and all(c["passed"] for c in checks)
    return {
        "schema": "oathward.dqd-report/v1",
        "checked_at_ist": dt.datetime.now(IST).isoformat(),
        "overall_passed": overall_passed,
        "summary": {
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["passed"]),
            "failed_checks": sum(1 for c in checks if not c["passed"]),
            "conformance_passed": _cat_ok("conformance"),
            "completeness_passed": _cat_ok("completeness"),
            "plausibility_passed": _cat_ok("plausibility"),
            "zero_pii_passed": _cat_ok("zero_pii"),
            "unmapped_concept_ratio": unmapped_ratio,
            "total_concepts_evaluated": total_concepts,
            "unmapped_concepts_count": unmapped_concepts,
        },
        "checks": checks,
        "fhir_stats": fhir_stats,
        "omop_stats": omop_stats,
    }


def _extract_optional_bool(mapping: dict[str, Any] | None, key: str) -> bool | None:
    if not isinstance(mapping, dict) or key not in mapping:
        return None
    val = mapping.get(key)
    return bool(val) if isinstance(val, bool) else None


def generate_cdsco_samd_and_ropa_dossier(
    dataset_name: str,
    facility_name: str,
    purpose: str,
    privacy_guarantees: dict[str, Any],
    fairness_audit: dict[str, Any] | None = None,
    causal_audit: dict[str, Any] | None = None,
    *,
    air_gapped_verified: bool | None = None,
    audit_log_retention_days: int | None = None,
    data_residency: str | None = None,
    dqd_report: dict[str, Any] | None = None,
    safety_gate_result: dict[str, Any] | None = None,
    pq_signature_verified: bool | None = None,
    consent_manager_audit_retention_years: int | None = None,
) -> dict[str, Any]:
    """Add-on #7: CDSCO SaMD (MDR 2017) Regulatory Dossier & Automated ROPA.

    All compliance booleans in `cdsco_samd_dossier` are derived strictly from passed-in
    evaluated audit metrics and flags — never hardcoded to True.
    """
    now_ist = dt.datetime.now(IST).isoformat()
    pg = privacy_guarantees if isinstance(privacy_guarantees, dict) else {}

    eff_air_gapped = (
        bool(air_gapped_verified)
        if air_gapped_verified is not None
        else pg.get("air_gapped_processing") is True
    )
    eff_retention_raw = (
        audit_log_retention_days
        if audit_log_retention_days is not None
        else pg.get("audit_log_retention_days", pg.get("worm_audit_log_retention_days"))
    )
    try:
        eff_retention_days = int(eff_retention_raw) if eff_retention_raw is not None and not isinstance(eff_retention_raw, bool) else 0
    except (TypeError, ValueError):
        eff_retention_days = 0
    eff_residency = str(data_residency if data_residency is not None else pg.get("data_residency") or "").strip().upper()
    eff_365d_in_logs = bool(eff_retention_days >= 365 and eff_residency == "IN")

    eff_pq_verified = (
        bool(pq_signature_verified)
        if pq_signature_verified is not None
        else pg.get("pq_signature_verified") is True
    )
    eff_cm_years_raw = (
        consent_manager_audit_retention_years
        if consent_manager_audit_retention_years is not None
        else pg.get("consent_manager_audit_retention_years")
    )
    try:
        eff_cm_years = int(eff_cm_years_raw) if eff_cm_years_raw is not None and not isinstance(eff_cm_years_raw, bool) else 0
    except (TypeError, ValueError):
        eff_cm_years = 0

    fairness_passed = _extract_optional_bool(fairness_audit, "a13_fairness_passed")
    causal_passed = _extract_optional_bool(causal_audit, "a16_causal_integrity_passed")
    dqd_passed = _extract_optional_bool(dqd_report, "overall_passed")
    safety_passed = _extract_optional_bool(safety_gate_result, "safe_to_release")

    if "pii_leakage_verified" in pg and pg.get("pii_leakage_verified") is not None:
        try:
            pii_zero_verified = int(pg["pii_leakage_verified"]) == 0 and not isinstance(pg["pii_leakage_verified"], bool)
        except (TypeError, ValueError):
            pii_zero_verified = False
    elif isinstance(dqd_report, dict) and isinstance(dqd_report.get("summary"), dict):
        pii_zero_verified = bool(dqd_report["summary"].get("zero_pii_passed", False))
    else:
        pii_zero_verified = False

    evaluated_checks = {
        "air_gapped_processing": eff_air_gapped,
        "cert_in_and_dpdp_365d_india_logs": eff_365d_in_logs,
        "post_quantum_signatures_verified": eff_pq_verified,
        "pii_zero_verified": pii_zero_verified,
        "fairness_passed": fairness_passed,
        "causal_integrity_passed": causal_passed,
        "dqd_passed": dqd_passed,
        "safety_gate_passed": safety_passed,
    }
    overall_release_ready = all(
        v is True for v in evaluated_checks.values()
    )

    cdsco_samd = {
        "standard": "CDSCO Medical Devices Rules 2017 (SaMD Clinical Evaluation Dossier)",
        "product_name": f"OathWard Privacy-Safe Training Pipeline — {dataset_name}",
        "device_class_guidance": "Class B/C Clinical Decision Support Data Pipeline",
        "generated_at_ist": now_ist,
        "data_provenance": {
            "source_facility": facility_name,
            "air_gapped_processing": eff_air_gapped,
            "data_residency": eff_residency or "UNSPECIFIED",
            "ontology_standards": ["ICD-10", "SNOMED-CT", "LOINC", "RxNorm", "WHO ATC", "ABDM NRCeS FHIR R4", "OHDSI OMOP CDM 5.4"],
        },
        "analytical_validity": {
            "causal_ate_audit": causal_audit or {"status": "not_run"},
            "subgroup_fairness_audit": fairness_audit or {"status": "not_run"},
            "dqd_validation": dqd_report or {"status": "not_run"},
            "clinical_safety_gate": safety_gate_result or {"status": "not_run"},
        },
        "cybersecurity_and_privacy": {
            "post_quantum_signatures": "NIST FIPS 204 ML-DSA-65 + Ed25519",
            "post_quantum_signatures_verified": eff_pq_verified,
            "privacy_envelope": pg,
            "pii_zero_verified": pii_zero_verified,
            "audit_log_retention_days": eff_retention_days,
            "cert_in_and_dpdp_365d_india_logs": eff_365d_in_logs,
            "consent_manager_audit_retention_years": eff_cm_years,
            "legal_gazette_ref": "G.S.R. 846(E)",
        },
        "compliance_summary": {
            **evaluated_checks,
            "overall_release_ready": overall_release_ready,
        },
    }

    ropa = {
        "standard": "DPDP Act 2023 / DPDP Rules 2025 & GDPR Article 30 ROPA",
        "generated_at_ist": now_ist,
        "data_fiduciary": facility_name,
        "dpo_contact_role": "Designated Data Protection Officer (SDF)",
        "processing_activity": {
            "dataset": dataset_name,
            "purpose_limitation": purpose,
            "lawful_basis": "Explicit Consent (DPDP Sec 6) / Verifiable Parental Consent (Sec 9) / Clinical Research Exemption",
            "categories_of_data_principals": ["Adult Hospital Patients", "Pediatric Patients (Rule 10/12 Gated)"],
            "categories_of_personal_data_stripped": [
                "Names (EN/HI/KN)", "Aadhaar/ABHA/PAN/UHID", "Phone/Email",
                "Exact Address/PIN", "Exact DOB", "Biometric Faces/Voices/CXR-ECG Micro-Signatures",
            ],
            "retention_schedule": {
                "raw_phi_retention": "0 seconds (RAM-only zeroized arena)",
                "cert_in_min_retention_days": 180,
                "dpdp_min_retention_days": 365,
                "worm_audit_log_retention_days": 365,
                "consent_manager_audit_retention_days": 2555,
                "consent_manager_audit_retention_years": 7,
                "legal_gazette_ref": "G.S.R. 846(E)",
                "residency": "India (IN)",
            },
            "security_safeguards": [
                "TaintedPHI runtime isolation",
                "Hybrid ML-KEM-768 + X25519 / ML-DSA-65 + Ed25519",
                "Shamir 2-of-3 Break-Glass Recall Vault",
                "Dual-Clock CERT-In 6h + DPDP Rule 7 72h Breach Circuit Breaker",
            ],
        },
    }
    return {"cdsco_samd_dossier": cdsco_samd, "ropa_record": ropa}


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _status_badge_html(flag: bool | None) -> str:
    if flag is True:
        return '<span class="badge pass">PASS</span>'
    if flag is False:
        return '<span class="badge fail">FAIL</span>'
    return '<span class="badge pending">NOT EVALUATED</span>'


def render_cdsco_samd_html_dossier(
    dossier: dict[str, Any],
    out_path: str | Path | None = None,
) -> str:
    """Render a self-contained, printable, XSS-escaped CDSCO SaMD HTML dossier with zero external URLs."""
    samd = dossier.get("cdsco_samd_dossier") if isinstance(dossier.get("cdsco_samd_dossier"), dict) else dossier
    ropa = dossier.get("ropa_record") if isinstance(dossier.get("ropa_record"), dict) else {}
    prov = samd.get("data_provenance") or {}
    cyber = samd.get("cybersecurity_and_privacy") or {}
    summary = samd.get("compliance_summary") or {}
    overall = summary.get("overall_release_ready") is True

    check_rows = [
        ("Air-Gapped Processing Verified", summary.get("air_gapped_processing", prov.get("air_gapped_processing"))),
        ("CERT-In + DPDP 365-Day India Logs", summary.get("cert_in_and_dpdp_365d_india_logs", cyber.get("cert_in_and_dpdp_365d_india_logs"))),
        ("Post-Quantum Signatures Verified", summary.get("post_quantum_signatures_verified", cyber.get("post_quantum_signatures_verified"))),
        ("Zero PII Leakage Verified", summary.get("pii_zero_verified", cyber.get("pii_zero_verified"))),
        ("A13 Subgroup Fairness Audit", summary.get("fairness_passed")),
        ("A16 Causal ATE Integrity Audit", summary.get("causal_integrity_passed")),
        ("FHIR R4 / OMOP v5.4 DQD Validation", summary.get("dqd_passed")),
        ("Clinical Safety Gate Release Check", summary.get("safety_gate_passed")),
    ]
    rows_html = "\n".join(
        f"<tr><td>{_esc(label)}</td><td>{_status_badge_html(val if isinstance(val, bool) else None)}</td></tr>"
        for label, val in check_rows
    )

    standards_str = ", ".join(str(s) for s in (prov.get("ontology_standards") or []))
    purpose_str = ((ropa.get("processing_activity") or {}).get("purpose_limitation")) or "Not specified"
    overall_cls = "pass" if overall else "fail"
    overall_label = "RELEASE READY (ALL AUDITS PASSED)" if overall else "NOT RELEASE READY (PENDING OR FAILED AUDITS)"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc(samd.get("product_name") or "CDSCO SaMD Dossier")}</title>
<style>
  body {{ font-family: Arial, Helvetica, sans-serif; color: #111827; margin: 24px; line-height: 1.45; background: #ffffff; }}
  h1 {{ font-size: 20px; margin: 0 0 6px 0; border-bottom: 2px solid #1f2937; padding-bottom: 8px; }}
  h2 {{ font-size: 15px; margin: 20px 0 8px 0; color: #1f2937; }}
  .meta {{ font-size: 12px; color: #374151; margin-bottom: 14px; }}
  .banner {{ padding: 10px 14px; border-radius: 4px; font-weight: bold; font-size: 13px; margin: 12px 0; }}
  .banner.pass {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .banner.fail {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f3f4f6; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 3px; font-size: 11px; font-weight: bold; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .badge.pending {{ background: #fef3c7; color: #92400e; }}
  @media print {{ body {{ margin: 12mm; }} .banner {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style>
</head>
<body>
  <h1>{_esc(samd.get("product_name") or "OathWard CDSCO SaMD Dossier")}</h1>
  <div class="meta">
    Standard: {_esc(samd.get("standard"))} |
    Generated (IST): {_esc(samd.get("generated_at_ist"))} |
    Gazette Ref: {_esc(cyber.get("legal_gazette_ref") or "G.S.R. 846(E)")}
  </div>
  <div class="banner {overall_cls}">Overall Status: {_esc(overall_label)}</div>

  <h2>1. Provenance &amp; Scope</h2>
  <table>
    <tr><th>Field</th><th>Value</th></tr>
    <tr><td>Source Facility</td><td>{_esc(prov.get("source_facility") or "Unknown")}</td></tr>
    <tr><td>Purpose Limitation</td><td>{_esc(purpose_str)}</td></tr>
    <tr><td>Device Class Guidance</td><td>{_esc(samd.get("device_class_guidance"))}</td></tr>
    <tr><td>Data Residency</td><td>{_esc(prov.get("data_residency") or "UNSPECIFIED")}</td></tr>
    <tr><td>Ontology Standards</td><td>{_esc(standards_str)}</td></tr>
    <tr><td>Audit Log Retention (Days)</td><td>{_esc(cyber.get("audit_log_retention_days", 0))}</td></tr>
    <tr><td>Consent Manager Audit Retention (Years)</td><td>{_esc(cyber.get("consent_manager_audit_retention_years", 0))}</td></tr>
  </table>

  <h2>2. Evaluated Compliance &amp; Audit Matrix</h2>
  <table>
    <tr><th>Audit Control</th><th>Status</th></tr>
    {rows_html}
  </table>

  <h2>3. Cryptographic &amp; Privacy Envelope</h2>
  <table>
    <tr><th>Parameter</th><th>Value</th></tr>
    <tr><td>Post-Quantum Signatures</td><td>{_esc(cyber.get("post_quantum_signatures"))}</td></tr>
    <tr><td>Privacy Envelope JSON</td><td><pre style="margin:0;white-space:pre-wrap;font-size:12px;">{_esc(json.dumps(cyber.get("privacy_envelope") or {}, ensure_ascii=False, indent=2))}</pre></td></tr>
  </table>
</body>
</html>
"""
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html_doc, encoding="utf-8")
    return html_doc
