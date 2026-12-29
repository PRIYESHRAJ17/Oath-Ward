"""Zero-PHI NHCX Insurance Claim Privacy & Fraud/STG Auto-Adjudication Shield.

Processes NHCX `ClaimBundle` / `PreAuthBundle` (FHIR R4 JSON) payloads to:
  1. Strip ALL patient PII into unlinkable keyed claim tokens (`CLM-TOK-...`) so TPAs/insurers
     never receive raw patient names, phones, Aadhaar/ABHA/PAN, exact DOB, street addresses,
     or rural village / small-district identifiers.
  2. Detect cross-insurer duplicate-claim fraud using REAL ECDH-OPRF over NIST P-256
     (`src.surveillance.psi_dedup`) across a 3-month rolling window with optional SQLite WAL
     token persistence (`db_path` / `state_dir`).
  3. Validate `PreAuthBundle` required structure (`validate_preauth_bundle`) and catch billing
     fraud & PM-JAY HBP-2022 Standard Treatment Guideline (STG) violations across 60+ packages:
     - Upcoding (high-severity/ICU package billed for mild uncomplicated diagnosis)
     - Inflated pharmacy / implant charges (exceeding configurable STG ceilings)
     - LOS-vs-severity mismatch (length of stay outside STG bounds)
     - Unbundled procedures (evaluated strictly over `positive_items`, matching ceiling symmetry)
     - Negative credit-offset evasion & cross-insurer duplicate claim submission
  4. Sign the zero-PHI adjudication dossier with Hybrid ML-DSA-65 + Ed25519.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    get_default_pq_signer,
    verify_hybrid_json_signature,
)
from src.privacy import (
    dob_to_year,
    generalize_pin,
    shift_days_for_key,
    shift_iso_str,
    suppress_rural_location,
)
from src.sanitize.text import sanitize_text_doc
from src.secure import derive_keys
from src.security.prompt_firewall import scan_and_neutralize_text
from src.surveillance.psi_dedup import ec_mul, hash_to_p256_point, trilingual_salted_key

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
_RURAL_DISTRICT_POP_THRESHOLD = 1_000_000
_OPRF_ROLLING_WINDOW_DAYS = 93.0  # ~3-month rolling window

_ALL_INCLUSIVE_PKG_PREFIXES = ("PMJAY_", "HBP_", "NHCX_PKG_", "BUNDLE_")


def _pkg(
    label: str,
    specialty: str,
    hbp_code: str,
    severity: str,
    min_los: int,
    max_los: int,
    max_pharm: float,
    max_implant: float,
    disallowed: list[str] | None = None,
    bundled: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "label": label,
        "specialty": specialty,
        "hbp_code": hbp_code,
        "severity": severity,
        "min_los_days": min_los,
        "max_los_days": max_los,
        "max_pharmacy_inr": max_pharm,
        "max_implant_inr": max_implant,
        "disallowed_upcode_packages": list(disallowed or []),
        "bundled_components": list(bundled or []),
    }


# Expanded PM-JAY HBP-2022 STG reference schedule (62 clinical packages across specialties, INR ceilings)
DEFAULT_STG_SCHEDULE: dict[str, dict[str, Any]] = {
    # --- Infectious Diseases & General Medicine (17) ---
    "A90": _pkg("Uncomplicated Dengue Fever", "General Medicine", "MG001A", "mild", 1, 5, 8000.0, 0.0,
                ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG", "ORGAN_FAIL_TIER3"],
                ["CBC", "DENGUE_NS1", "IV_FLUIDS", "OPD_CONSULT", "BED_CHARGE"]),
    "A01.0": _pkg("Typhoid Fever (Uncomplicated)", "General Medicine", "MG002A", "mild", 1, 5, 6500.0, 0.0,
                  ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG"], ["CBC", "WIDAL", "IV_FLUIDS", "BED_CHARGE"]),
    "A09": _pkg("Acute Gastroenteritis", "General Medicine", "MG003A", "mild", 0, 3, 4000.0, 0.0,
                ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG"], ["IV_FLUIDS", "ELECTROLYTES", "STOOL_TEST", "BED_CHARGE"]),
    "A15.0": _pkg("Pulmonary Tuberculosis (DOTS/Complicated)", "Pulmonology", "MG004A", "moderate", 2, 10, 14000.0, 0.0,
                  ["ICU_VENT_SEV"], ["SPUTUM_AFB", "CXR", "CBC", "BED_CHARGE"]),
    "B50.9": _pkg("Falciparum Malaria", "General Medicine", "MG005A", "moderate", 1, 5, 9500.0, 0.0,
                  ["ICU_VENT_SEV", "ORGAN_FAIL_TIER3"], ["CBC", "MALARIA_RDK", "IV_FLUIDS", "BED_CHARGE"]),
    "B51.9": _pkg("Vivax Malaria (Uncomplicated)", "General Medicine", "MG005B", "mild", 0, 3, 4500.0, 0.0,
                  ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG"], ["CBC", "MALARIA_RDK", "IV_FLUIDS"]),
    "J06.9": _pkg("Acute Upper Respiratory Infection", "General Medicine", "MG006A", "mild", 0, 2, 2500.0, 0.0,
                  ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG", "ARDS_TIER3"], ["CBC", "OPD_CONSULT", "NEBULIZATION"]),
    "J18.9": _pkg("Community Acquired Pneumonia", "Pulmonology", "MG007A", "moderate", 2, 7, 16000.0, 0.0,
                  ["ORGAN_FAIL_TIER3"], ["CBC", "CXR", "IV_FLUIDS", "OXYGEN_LOW_FLOW", "BED_CHARGE"]),
    "J20.9": _pkg("Acute Bronchitis", "Pulmonology", "MG008A", "mild", 0, 3, 3500.0, 0.0,
                  ["ICU_VENT_SEV", "ARDS_TIER3"], ["CBC", "NEBULIZATION", "OPD_CONSULT"]),
    "J45.9": _pkg("Acute Asthma Exacerbation", "Pulmonology", "MG009A", "moderate", 1, 4, 8500.0, 0.0,
                  ["ORGAN_FAIL_TIER3"], ["NEBULIZATION", "SPO2_MONITOR", "IV_FLUIDS", "BED_CHARGE"]),
    "A41.9": _pkg("Sepsis with Organ Support", "Critical Care", "MC001A", "critical", 3, 14, 55000.0, 0.0,
                  [], ["CBC", "BLOOD_CULTURE", "LACTATE", "IV_FLUIDS", "MONITORING"]),
    "R50.9": _pkg("Acute Undifferentiated Fever", "General Medicine", "MG010A", "mild", 0, 3, 4000.0, 0.0,
                  ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG"], ["CBC", "OPD_CONSULT", "IV_FLUIDS"]),
    "K70.3": _pkg("Alcoholic Cirrhosis with Ascites", "Gastroenterology", "MG011A", "major", 2, 8, 22000.0, 0.0,
                  [], ["LFT", "CBC", "IV_FLUIDS", "PARACENTESIS_KIT"]),
    "E11.9": _pkg("Type 2 Diabetes (Uncomplicated)", "Endocrinology", "MG012A", "moderate", 0, 4, 12000.0, 0.0,
                  ["ICU_VENT_SEV", "DKA_CRIT_TIER3"], ["HBA1C", "FBS", "RBS", "OPD_CONSULT"]),
    "E10.1": _pkg("Diabetic Ketoacidosis (DKA)", "Critical Care", "MC002A", "critical", 2, 7, 26000.0, 0.0,
                  [], ["ABG", "ELECTROLYTES", "RBS_SERIAL", "IV_FLUIDS"]),
    "E03.9": _pkg("Hypothyroidism (Medical Mgmt)", "Endocrinology", "MG013A", "mild", 0, 2, 3000.0, 0.0,
                  ["ICU_VENT_SEV"], ["TSH", "OPD_CONSULT"]),
    "D50.9": _pkg("Severe Iron Deficiency Anemia", "General Medicine", "MG014A", "moderate", 1, 4, 9000.0, 0.0,
                  ["ICU_VENT_SEV"], ["CBC", "FERRITIN", "IV_FLUIDS"]),
    "I10": _pkg("Hypertensive Urgency", "General Medicine", "MG015A", "mild", 0, 3, 5500.0, 0.0,
                ["ICU_VENT_SEV", "CATH_PCI_TIER3"], ["ECG_SERIAL", "RFT", "OPD_CONSULT"]),
    # --- Cardiology & CTVS (6) ---
    "I21.9": _pkg("Acute Myocardial Infarction (PTCA Stent)", "Cardiology", "MC006A", "critical", 2, 8, 45000.0, 40000.0,
                  [], ["CATH_CONSUMABLES", "ECG_SERIAL", "TROPONIN_PANEL"]),
    "I20.0": _pkg("Unstable Angina (CAG/Medical)", "Cardiology", "MC007A", "major", 1, 5, 22000.0, 15000.0,
                  [], ["ECG_SERIAL", "TROPONIN_PANEL", "IV_FLUIDS"]),
    "I50.9": _pkg("Congestive Heart Failure", "Cardiology", "MC008A", "major", 2, 7, 24000.0, 0.0,
                  [], ["ECHO", "BNP", "ECG_SERIAL", "IV_FLUIDS", "BED_CHARGE"]),
    "I48.9": _pkg("Atrial Fibrillation (Acute Rate Control)", "Cardiology", "MC009A", "moderate", 1, 4, 15000.0, 0.0,
                  ["CABG_PKG"], ["ECG_SERIAL", "ELECTROLYTES", "ECHO"]),
    "I35.0": _pkg("Aortic Stenosis (AVR Replacement)", "CTVS", "SV001A", "critical", 5, 14, 65000.0, 95000.0,
                  [], ["PERFUSION_KIT", "OT_CONSUMABLES", "ANESTHESIA", "ICU_POSTOP_24H"]),
    "I49.5": _pkg("Sick Sinus Syndrome (Pacemaker)", "Cardiology", "MC010A", "major", 2, 6, 30000.0, 85000.0,
                  [], ["CATH_CONSUMABLES", "ECG_SERIAL", "ANESTHESIA"]),
    # --- Orthopaedics (6) ---
    "M17.1": _pkg("Primary Knee Arthroplasty", "Orthopaedics", "SB001A", "major", 2, 7, 35000.0, 70000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "PHYSIO_INIT", "IV_FLUIDS"]),
    "M16.1": _pkg("Total Hip Arthroplasty", "Orthopaedics", "SB002A", "major", 3, 8, 38000.0, 75000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "PHYSIO_INIT", "IV_FLUIDS"]),
    "S72.0": _pkg("Fracture Neck of Femur (Bipolar/ORIF)", "Orthopaedics", "SB003A", "major", 3, 9, 28000.0, 32000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "XRAY_POSTOP", "IV_FLUIDS"]),
    "S52.5": _pkg("Distal Radius Fracture (ORIF/Cast)", "Orthopaedics", "SB004A", "moderate", 0, 3, 10000.0, 12000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "CAST_MATERIAL", "XRAY_POSTOP"]),
    "S82.2": _pkg("Tibial Shaft Fracture (IM Nail)", "Orthopaedics", "SB005A", "moderate", 2, 6, 18000.0, 22000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "XRAY_POSTOP"]),
    "M51.1": _pkg("Lumbar Disc Herniation (Discectomy)", "Orthopaedics", "SB006A", "major", 2, 6, 26000.0, 25000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "PHYSIO_INIT"]),
    # --- General Surgery & Gastroenterology (8) ---
    "K35.8": _pkg("Acute Appendicitis", "General Surgery", "SG001A", "moderate", 1, 5, 22000.0, 5000.0,
                  ["ICU_VENT_SEV", "MAJOR_ONCO_RESECT"],
                  ["ANESTHESIA", "INCISION_CLOSURE", "OT_CONSUMABLES", "CBC", "IV_FLUIDS"]),
    "K40.9": _pkg("Inguinal Hernia Repair (Mesh)", "General Surgery", "SG002A", "moderate", 1, 4, 15000.0, 8000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "INCISION_CLOSURE"]),
    "K80.2": _pkg("Laparoscopic Cholecystectomy", "General Surgery", "SG003A", "moderate", 1, 4, 18000.0, 6000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS", "CBC"]),
    "K64.9": _pkg("Haemorrhoidectomy (Grade III/IV)", "General Surgery", "SG004A", "mild", 0, 3, 10000.0, 5000.0,
                  ["ICU_VENT_SEV", "MAJOR_ONCO_RESECT"], ["ANESTHESIA", "OT_CONSUMABLES", "DRESSING"]),
    "K56.6": _pkg("Intestinal Obstruction (Laparotomy)", "General Surgery", "SG005A", "major", 3, 10, 32000.0, 8000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS", "NG_TUBE"]),
    "K25.9": _pkg("Peptic Ulcer (Endoscopy/Medical)", "Gastroenterology", "MG020A", "moderate", 1, 4, 12000.0, 0.0,
                  ["ICU_VENT_SEV"], ["UGI_SCOPE_CONSUMABLE", "PPI_IV", "CBC"]),
    "K92.2": _pkg("Upper GI Bleed (Variceal Banding)", "Gastroenterology", "MG021A", "major", 2, 6, 26000.0, 12000.0,
                  [], ["BAND_KIT", "CBC", "IV_FLUIDS"]),
    "K85.9": _pkg("Acute Pancreatitis (Moderate)", "Gastroenterology", "MG022A", "major", 2, 8, 28000.0, 0.0,
                  [], ["AMYLASE_LIPASE", "IV_FLUIDS", "CBC", "BED_CHARGE"]),
    # --- Obstetrics & Gynaecology (6) ---
    "O80": _pkg("Normal Vaginal Delivery", "OBGYN", "SO001A", "mild", 1, 3, 6000.0, 0.0,
                ["ICU_VENT_SEV", "LSCS_COMPLICATED"], ["DELIVERY_KIT", "CBC", "NEWBORN_INIT", "BED_CHARGE"]),
    "O82": _pkg("Caesarean Section (LSCS)", "OBGYN", "SO002A", "moderate", 2, 5, 16000.0, 0.0,
                ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "NEWBORN_INIT", "IV_FLUIDS"]),
    "O14.9": _pkg("Pre-eclampsia (Obstetric Mgmt)", "OBGYN", "SO003A", "major", 2, 7, 20000.0, 0.0,
                  [], ["BP_MONITOR", "URINE_PROTEIN", "MGSO4", "CBC"]),
    "O00.9": _pkg("Ectopic Pregnancy (Salpingectomy)", "OBGYN", "SO004A", "major", 2, 5, 18000.0, 0.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS", "CBC"]),
    "D25.9": _pkg("Uterine Fibroid (Hysterectomy)", "OBGYN", "SO005A", "moderate", 2, 6, 20000.0, 0.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS", "HPE_BASIC"]),
    "N80.9": _pkg("Endometriosis (Laparoscopic Excision)", "OBGYN", "SO006A", "moderate", 1, 4, 18000.0, 0.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS"]),
    # --- Paediatrics & Neonatology (4) ---
    "P07.3": _pkg("Preterm Low Birth Weight (NICU Basic)", "Neonatology", "SN001A", "major", 3, 14, 30000.0, 0.0,
                  [], ["INCUBATOR", "SPO2_MONITOR", "IV_FLUIDS", "PHOTOTHERAPY"]),
    "P59.9": _pkg("Neonatal Jaundice (Phototherapy)", "Neonatology", "SN002A", "mild", 1, 4, 6000.0, 0.0,
                  ["ICU_VENT_SEV", "SEPSIS_SHOCK_PKG"], ["PHOTOTHERAPY", "BILIRUBIN_SERIAL", "BED_CHARGE"]),
    "P36.9": _pkg("Neonatal Sepsis (SNCU/NICU)", "Neonatology", "SN003A", "critical", 4, 14, 42000.0, 0.0,
                  [], ["BLOOD_CULTURE", "CBC", "IV_FLUIDS", "MONITORING"]),
    "J21.9": _pkg("Acute Bronchiolitis (Paediatric)", "Paediatrics", "MP001A", "moderate", 1, 5, 8500.0, 0.0,
                  ["ICU_VENT_SEV"], ["OXYGEN_LOW_FLOW", "NEBULIZATION", "IV_FLUIDS"]),
    # --- Nephrology & Urology (4) ---
    "N17.9": _pkg("Acute Kidney Injury (Conservative/HD)", "Nephrology", "MN001A", "major", 2, 8, 25000.0, 0.0,
                  [], ["RFT", "ELECTROLYTES", "IV_FLUIDS", "BED_CHARGE"]),
    "N18.5": _pkg("CKD Stage 5 (Haemodialysis Session)", "Nephrology", "MN002A", "moderate", 0, 1, 3500.0, 0.0,
                  ["ICU_VENT_SEV"], ["DIALYZER_CONSUMABLE", "TUBING", "SALINE"]),
    "N20.0": _pkg("Renal Calculus (URSL / PCNL)", "Urology", "SU001A", "moderate", 1, 4, 18000.0, 10000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "DJ_STENT_BASIC"]),
    "N40.0": _pkg("Benign Prostatic Hyperplasia (TURP)", "Urology", "SU002A", "moderate", 2, 5, 20000.0, 5000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "IRRIGATION_FLUID"]),
    # --- Neurology & Neurosurgery (3) ---
    "I63.9": _pkg("Acute Ischaemic Stroke (Thrombolysis/Ward)", "Neurology", "MR001A", "critical", 3, 10, 48000.0, 0.0,
                  [], ["CT_HEAD", "MONITORING", "PHYSIO_INIT", "IV_FLUIDS"]),
    "G40.9": _pkg("Status Epilepticus / Acute Seizure", "Neurology", "MR002A", "moderate", 1, 5, 14000.0, 0.0,
                  ["MAJOR_ONCO_RESECT"], ["ELECTROLYTES", "CBC", "MONITORING"]),
    "S06.5": _pkg("Subdural Haemorrhage (Burr Hole/Craniotomy)", "Neurosurgery", "SN101A", "critical", 4, 14, 52000.0, 22000.0,
                  [], ["ANESTHESIA", "OT_CONSUMABLES", "ICU_POSTOP_24H"]),
    # --- Oncology (3) ---
    "C50.9": _pkg("Breast Carcinoma (Chemo Cycle / MRM)", "Oncology", "ON001A", "major", 1, 6, 40000.0, 0.0,
                  [], ["CHEMO_DAYCARE_KIT", "CBC", "ANTIEMETIC_SUPPORT"]),
    "C53.9": _pkg("Cervical Carcinoma (Radiation/Chemo)", "Oncology", "ON002A", "major", 1, 5, 35000.0, 0.0,
                  [], ["RAD_PLANNING", "CBC", "OPD_CONSULT"]),
    "C34.9": _pkg("Lung Carcinoma (Palliative/Chemo Cycle)", "Oncology", "ON003A", "major", 1, 6, 45000.0, 0.0,
                  [], ["CHEMO_DAYCARE_KIT", "CBC", "OXYGEN_LOW_FLOW"]),
    # --- Ophthalmology, ENT & Burns (4) ---
    "H25.9": _pkg("Senile Cataract (Phaco + IOL)", "Ophthalmology", "SE001A", "mild", 0, 1, 6000.0, 9000.0,
                  ["ICU_VENT_SEV", "MAJOR_ONCO_RESECT"], ["ANESTHESIA", "OT_CONSUMABLES", "VISCOELASTIC"]),
    "H40.9": _pkg("Glaucoma (Trabeculectomy)", "Ophthalmology", "SE002A", "moderate", 0, 2, 8500.0, 4000.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES"]),
    "J35.1": _pkg("Tonsillectomy (Chronic Tonsillitis)", "ENT", "SL001A", "mild", 0, 2, 9500.0, 0.0,
                  ["ICU_VENT_SEV"], ["ANESTHESIA", "OT_CONSUMABLES", "IV_FLUIDS"]),
    "T20.2": _pkg("Second-Degree Burns (15-30% TBSA)", "Burns & Plastics", "SB101A", "major", 3, 14, 38000.0, 0.0,
                  [], ["BURN_DRESSING", "IV_FLUIDS", "CBC", "ANALGESIA"]),
}


class NHCXOPRFStore:
    """Thread-safe SQLite WAL store for 3-month rolling ECDH-OPRF duplicate-claim tokens."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oprf_tokens (
                    oprf_token TEXT PRIMARY KEY,
                    episode_bucket TEXT NOT NULL,
                    claim_token_hash TEXT NOT NULL,
                    seen_ts REAL NOT NULL,
                    expires_ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_oprf_expires ON oprf_tokens (expires_ts)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "NHCXOPRFStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def check_and_record(
        self,
        primary_token: str,
        window_tokens: list[str],
        episode_bucket: str,
        claim_token: str,
        *,
        ttl_days: float = _OPRF_ROLLING_WINDOW_DAYS,
    ) -> bool:
        """Prune expired entries, check if any window token exists, and persist primary token."""
        now_ts = time.time()
        expires_ts = now_ts + max(1.0, float(ttl_days)) * 86400.0
        claim_hash = hashlib.sha256(claim_token.encode("utf-8")).hexdigest()[:24]
        with self._lock:
            self._conn.execute("DELETE FROM oprf_tokens WHERE expires_ts <= ?", (now_ts,))
            placeholders = ",".join("?" for _ in window_tokens)
            row = self._conn.execute(
                f"SELECT 1 FROM oprf_tokens WHERE oprf_token IN ({placeholders}) LIMIT 1",
                tuple(window_tokens),
            ).fetchone()
            matched = row is not None
            self._conn.execute(
                """
                INSERT OR REPLACE INTO oprf_tokens
                    (oprf_token, episode_bucket, claim_token_hash, seen_ts, expires_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (primary_token, episode_bucket, claim_hash, now_ts, expires_ts),
            )
            self._conn.commit()
            return matched

    def count_active(self) -> int:
        now_ts = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM oprf_tokens WHERE expires_ts <= ?", (now_ts,))
            self._conn.commit()
            return int(self._conn.execute("SELECT COUNT(*) FROM oprf_tokens").fetchone()[0])


def _resolve_oprf_store_path(
    db_path: str | Path | None,
    state_dir: str | Path | None,
) -> Path | None:
    if db_path is not None:
        return Path(db_path)
    if state_dir is not None:
        return Path(state_dir) / "nhcx_oprf.sqlite"
    return None


def _coarsen_district_name(raw_name: str) -> tuple[str, bool]:
    """Keep large metro/urban districts (>= 1M pop); coarsen rural/small/unknown districts to `[RURAL_DISTRICT]`."""
    clean = str(raw_name or "").strip()
    if not clean:
        return "", False
    # Lazy import avoids cold-boot census load penalty
    from src.indic.contextual_firewall import lookup_district_population  # noqa: PLC0415

    match = lookup_district_population(clean)
    if match is not None and int(match.get("population") or 0) >= _RURAL_DISTRICT_POP_THRESHOLD:
        return str(match.get("district") or clean), False
    return "[RURAL_DISTRICT]", True


def _extract_bundle_resources(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    roots = (
        [
            e["resource"]
            for e in bundle["entry"]
            if isinstance(e, dict) and isinstance(e.get("resource"), dict)
        ]
        if bundle.get("resourceType") == "Bundle" and isinstance(bundle.get("entry"), list)
        else [bundle]
    )
    for res in roots:
        collected.append(res)
        contained = res.get("contained")
        if isinstance(contained, list):
            for c_res in contained:
                if isinstance(c_res, dict):
                    collected.append(c_res)
    return collected


def _add_name_tokens(pii_tokens: set[str], raw_name: str) -> None:
    s = str(raw_name or "").strip()
    if len(s) >= 2:
        pii_tokens.add(s)
    for part in re.split(r"[\s,]+", s):
        ps = part.strip()
        if len(ps) >= 3:
            pii_tokens.add(ps)


def _extract_patient_identity(resources: list[dict[str, Any]]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "name": "",
        "sex": "",
        "dob": "",
        "anchor": "nhcx-anon",
        "known_pii_tokens": [],
    }
    pii_tokens: set[str] = set()
    for res in resources:
        rtype = res.get("resourceType", "")
        if rtype == "Patient":
            names = res.get("name") or []
            if isinstance(names, list) and names and isinstance(names[0], dict):
                n0 = names[0]
                if n0.get("text"):
                    info["name"] = str(n0["text"])
                else:
                    given = " ".join(str(x) for x in (n0.get("given") or []))
                    fam = str(n0.get("family") or "")
                    info["name"] = f"{given} {fam}".strip()
                _add_name_tokens(pii_tokens, info["name"])
            for tel in res.get("telecom") or []:
                if isinstance(tel, dict) and tel.get("value"):
                    val = str(tel["value"]).strip()
                    if len(val) >= 5:
                        pii_tokens.add(val)
            for ident in res.get("identifier") or []:
                if isinstance(ident, dict) and ident.get("value"):
                    val = str(ident["value"]).strip()
                    if len(val) >= 5:
                        pii_tokens.add(val)
            for addr in res.get("address") or []:
                if isinstance(addr, dict):
                    if addr.get("text"):
                        at = str(addr["text"]).strip()
                        if len(at) >= 5:
                            pii_tokens.add(at)
                    for line in addr.get("line") or []:
                        ls = str(line).strip()
                        if len(ls) >= 5:
                            pii_tokens.add(ls)
                    if addr.get("postalCode"):
                        pc = str(addr["postalCode"]).strip()
                        if len(pc) >= 5:
                            pii_tokens.add(pc)
                    for loc_k in ("district", "city", "town", "village"):
                        lv = str(addr.get(loc_k) or "").strip()
                        if len(lv) >= 3:
                            _, is_rural = _coarsen_district_name(lv)
                            if is_rural:
                                pii_tokens.add(lv)
            if res.get("birthDate"):
                bd = str(res["birthDate"]).strip()
                if len(bd) >= 8:
                    pii_tokens.add(bd)
                info["dob"] = bd
            info["sex"] = str(res.get("gender") or "")
            ids = res.get("identifier") or []
            if isinstance(ids, list) and ids and isinstance(ids[0], dict) and ids[0].get("value"):
                info["anchor"] = str(ids[0]["value"])
            elif res.get("id"):
                info["anchor"] = str(res["id"])
        elif rtype == "RelatedPerson":
            for n_item in res.get("name") or []:
                if isinstance(n_item, dict):
                    _add_name_tokens(pii_tokens, str(n_item.get("text") or " ".join(n_item.get("given") or [])))
            for tel in res.get("telecom") or []:
                if isinstance(tel, dict) and tel.get("value"):
                    pii_tokens.add(str(tel["value"]).strip())
        elif rtype == "Coverage":
            sub_id = str(res.get("subscriberId") or "").strip()
            if len(sub_id) >= 5:
                pii_tokens.add(sub_id)
        elif rtype == "Claim":
            pat_ref = res.get("patient")
            if isinstance(pat_ref, dict) and pat_ref.get("display"):
                _add_name_tokens(pii_tokens, str(pat_ref["display"]))
        elif rtype == "Location":
            loc_addr = res.get("address")
            if isinstance(loc_addr, dict):
                for loc_k in ("district", "city", "town", "village"):
                    lv = str(loc_addr.get(loc_k) or "").strip()
                    if len(lv) >= 3:
                        _, is_rural = _coarsen_district_name(lv)
                        if is_rural:
                            pii_tokens.add(lv)
    info["known_pii_tokens"] = sorted((t for t in pii_tokens if t), key=len, reverse=True)
    return info


def _compute_oprf_claim_token(
    patient_info: dict[str, Any],
    icd10: str,
    episode_bucket: str,
    oprf_secret_scalar: int,
    network_salt: bytes,
) -> str:
    """Compute unlinkable NIST P-256 ECDH-OPRF duplicate-claim detection token."""
    pat_key = trilingual_salted_key(
        {"name": patient_info["name"] or patient_info["anchor"], "sex": patient_info["sex"], "dob": patient_info["dob"]},
        network_salt=network_salt,
    )
    composite = pat_key + f"|{icd10.upper()}|{episode_bucket}".encode("utf-8")
    pt = hash_to_p256_point(composite)
    tok_pt = ec_mul(oprf_secret_scalar, pt)
    assert tok_pt is not None
    return hashlib.sha256(f"{tok_pt[0]:064x}{tok_pt[1]:064x}".encode("ascii")).hexdigest()


def _shift_year_month(year: int, month: int, delta_months: int) -> str:
    idx = (year * 12 + (month - 1)) + delta_months
    y, m0 = divmod(idx, 12)
    return f"{y:04d}-{m0 + 1:02d}"


def _episode_window_buckets(episode_date: str) -> list[str]:
    """Return symmetric 3-month rolling window buckets `[m0, m-1, m-2, m+1, m+2]`."""
    try:
        d = dt.date.fromisoformat(episode_date[:10])
    except ValueError:
        return [episode_date[:7] if len(episode_date) >= 7 else "unknown"]
    return [
        _shift_year_month(d.year, d.month, 0),
        _shift_year_month(d.year, d.month, -1),
        _shift_year_month(d.year, d.month, -2),
        _shift_year_month(d.year, d.month, 1),
        _shift_year_month(d.year, d.month, 2),
    ]


def _extract_primary_icd10(resources: list[dict[str, Any]]) -> str:
    for res in resources:
        if res.get("resourceType") in ("Condition", "Claim"):
            if res.get("resourceType") == "Condition":
                codings = (res.get("code") or {}).get("coding") or []
                for c in codings:
                    code = str(c.get("code") or "").strip().upper()
                    if re.match(r"^[A-Z]\d{2}(?:\.\d+)?$", code):
                        return code
            if res.get("resourceType") == "Claim":
                for diag in res.get("diagnosis") or []:
                    codings = (diag.get("diagnosisCodeableConcept") or {}).get("coding") or []
                    for c in codings:
                        code = str(c.get("code") or "").strip().upper()
                        if re.match(r"^[A-Z]\d{2}(?:\.\d+)?$", code):
                            return code
    return "UNKNOWN"


def _extract_los_days(resources: list[dict[str, Any]]) -> tuple[int, str]:
    for res in resources:
        if res.get("resourceType") == "Encounter":
            per = res.get("period") or {}
            start_s = str(per.get("start") or "")
            end_s = str(per.get("end") or "")
            if start_s and end_s:
                try:
                    d0 = dt.datetime.fromisoformat(start_s.replace("Z", "+00:00"))
                    d1 = dt.datetime.fromisoformat(end_s.replace("Z", "+00:00"))
                    return max(0, (d1.date() - d0.date()).days), start_s[:10]
                except ValueError:
                    pass
            if start_s:
                return 1, start_s[:10]
        if res.get("resourceType") == "Claim":
            bp = res.get("billablePeriod") or {}
            s0 = str(bp.get("start") or "")
            s1 = str(bp.get("end") or "")
            if s0 and s1:
                try:
                    d0 = dt.date.fromisoformat(s0[:10])
                    d1 = dt.date.fromisoformat(s1[:10])
                    return max(0, (d1 - d0).days), s0[:10]
                except ValueError:
                    pass
            if res.get("created"):
                return 1, str(res["created"])[:10]
    return 1, dt.date.today().isoformat()


def _extract_claim_items(resources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for res in resources:
        if res.get("resourceType") == "Claim":
            for it in res.get("item") or []:
                if not isinstance(it, dict):
                    continue
                code = ""
                display = ""
                codings = (it.get("productOrService") or {}).get("coding") or []
                if codings and isinstance(codings[0], dict):
                    code = str(codings[0].get("code") or "").upper()
                    display = str(codings[0].get("display") or "")
                cat = ""
                cat_codings = (it.get("category") or {}).get("coding") or []
                if cat_codings and isinstance(cat_codings[0], dict):
                    cat = str(cat_codings[0].get("code") or "").lower()
                amt = 0.0
                currency = "INR"
                if isinstance(it.get("net"), dict) and it["net"].get("value") is not None:
                    amt = float(it["net"]["value"])
                    currency = str(it["net"].get("currency") or "INR").upper()
                elif isinstance(it.get("unitPrice"), dict) and it["unitPrice"].get("value") is not None:
                    qty = float((it.get("quantity") or {}).get("value") or 1.0)
                    amt = float(it["unitPrice"]["value"]) * qty
                    currency = str(it["unitPrice"].get("currency") or "INR").upper()
                items.append(
                    {
                        "code": code,
                        "display": display,
                        "category": cat,
                        "amount_inr": amt,
                        "currency": currency,
                    }
                )
    return items


def is_preauth_bundle(bundle: dict[str, Any], resources: list[dict[str, Any]] | None = None) -> bool:
    """Detect whether a FHIR R4 bundle is an NHCX `PreAuthBundle`."""
    if str(bundle.get("bundleType") or "").strip().lower() == "preauthbundle":
        return True
    meta = bundle.get("meta")
    if isinstance(meta, dict):
        profiles = meta.get("profile") or []
        if any("preauth" in str(p).lower() for p in profiles):
            return True
    res_list = resources if resources is not None else _extract_bundle_resources(bundle)
    for res in res_list:
        if res.get("resourceType") == "Claim" and str(res.get("use") or "").strip().lower() == "preauthorization":
            return True
    return False


def validate_preauth_bundle(
    bundle: dict[str, Any],
    *,
    stg_schedule: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate an NHCX `PreAuthBundle` against mandatory pre-authorization FHIR R4 rules."""
    resources = _extract_bundle_resources(bundle)
    schedule = stg_schedule or DEFAULT_STG_SCHEDULE
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    has_patient = any(r.get("resourceType") == "Patient" for r in resources)
    claims = [r for r in resources if r.get("resourceType") == "Claim"]
    has_coverage = any(r.get("resourceType") == "Coverage" for r in resources) or any(
        isinstance(c.get("insurance"), list) and len(c["insurance"]) > 0 for c in claims
    )
    icd10 = _extract_primary_icd10(resources)
    items = _extract_claim_items(resources)
    has_period = any(
        (r.get("resourceType") == "Encounter" and isinstance(r.get("period"), dict) and r["period"].get("start"))
        or (
            r.get("resourceType") == "Claim"
            and (
                (isinstance(r.get("billablePeriod"), dict) and r["billablePeriod"].get("start"))
                or bool(r.get("created"))
            )
        )
        for r in resources
    )
    has_supporting = any(
        isinstance(c.get("supportingInfo"), list) and len(c["supportingInfo"]) > 0 for c in claims
    )

    if not has_patient:
        errors.append({
            "rule": "PREAUTH_MISSING_PATIENT",
            "severity": "HIGH",
            "risk_points": 25,
            "detail": "PreAuthBundle must include a Patient resource (top-level or contained).",
        })
    if not has_coverage:
        errors.append({
            "rule": "PREAUTH_MISSING_COVERAGE",
            "severity": "HIGH",
            "risk_points": 25,
            "detail": "PreAuthBundle must include a Coverage resource or Claim.insurance reference.",
        })
    if icd10 == "UNKNOWN":
        errors.append({
            "rule": "PREAUTH_MISSING_DIAGNOSIS_ICD10",
            "severity": "HIGH",
            "risk_points": 25,
            "detail": "PreAuthBundle must specify a valid ICD-10 diagnosis code.",
        })
    if not items:
        errors.append({
            "rule": "PREAUTH_MISSING_CLAIM_ITEMS",
            "severity": "HIGH",
            "risk_points": 25,
            "detail": "PreAuthBundle must include at least one itemized procedure/package estimate.",
        })
    if not has_period:
        errors.append({
            "rule": "PREAUTH_MISSING_PERIOD",
            "severity": "MEDIUM",
            "risk_points": 15,
            "detail": "PreAuthBundle must include billablePeriod.start, Encounter.period.start, or Claim.created.",
        })

    non_inr = [it["currency"] for it in items if it.get("currency") and it["currency"] != "INR"]
    if non_inr:
        errors.append({
            "rule": "PREAUTH_INVALID_CURRENCY",
            "severity": "HIGH",
            "risk_points": 20,
            "detail": f"NHCX PreAuthBundle amounts must use INR; found {sorted(set(non_inr))}.",
        })

    non_pos = [it["code"] or "<unnamed>" for it in items if it["amount_inr"] <= 0.0]
    if non_pos:
        errors.append({
            "rule": "PREAUTH_NON_POSITIVE_ESTIMATE",
            "severity": "HIGH",
            "risk_points": 20,
            "detail": f"PreAuthBundle item estimates must be positive; check {non_pos}.",
        })

    total_est = sum(it["amount_inr"] for it in items if it["amount_inr"] > 0.0)
    stg = schedule.get(icd10) or schedule.get(icd10.split(".")[0])
    if (total_est >= 50000.0 or (stg is not None and stg["severity"] in ("major", "critical"))) and not has_supporting:
        warnings.append({
            "rule": "PREAUTH_MISSING_SUPPORTING_DOCS",
            "severity": "MEDIUM",
            "risk_points": 15,
            "detail": "High-value or major/critical PreAuthBundle lacks supportingInfo clinical attachments/notes.",
        })

    return {
        "is_preauth": True,
        "valid": len(errors) == 0,
        "errors_count": len(errors),
        "warnings_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def _strip_bundle_to_zero_phi(
    bundle: dict[str, Any],
    claim_token: str,
    keys: Any,
    shift_days: int,
    policy: dict[str, Any] | None,
    known_pii_tokens: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Strip all PII into unlinkable claim token while coarsening rural districts/villages."""
    out = copy.deepcopy(bundle)
    resources = _extract_bundle_resources(out)
    scrubbed = 0
    entity_list = [t for t in (known_pii_tokens or []) if len(t) >= 3]

    def _scrub_str(val: str) -> str:
        nonlocal scrubbed
        fw = scan_and_neutralize_text(val)
        cleaned, _, _, _ = sanitize_text_doc(
            fw.sanitized_text, "nhcx.txt", claim_token, lambda _k: shift_days, policy or {}
        )
        cleaned, rural_hits = suppress_rural_location(cleaned)
        scrubbed += rural_hits
        for tok in entity_list:
            if any("\u0900" <= ch <= "\u0cff" for ch in tok) or re.search(r"[\s\-/]", tok):
                pat = re.compile(r"(?i)" + re.escape(tok))
            else:
                pat = re.compile(r"(?i)(?<![A-Za-z0-9])" + re.escape(tok) + r"(?![A-Za-z0-9])")
            if pat.search(cleaned):
                cleaned = pat.sub("[REDACTED_PHI]", cleaned)
                scrubbed += 1
        return cleaned

    for res in resources:
        rtype = res.get("resourceType", "")
        if rtype == "Patient":
            res["id"] = claim_token
            if "name" in res:
                res["name"] = [{"text": "[UNLINKABLE_CLAIM_BENEFICIARY]"}]
                scrubbed += 1
            for drop_k in ("telecom", "contact", "photo"):
                if drop_k in res:
                    del res[drop_k]
                    scrubbed += 1
            if "birthDate" in res:
                res["birthDate"] = dob_to_year(str(res["birthDate"]))
                scrubbed += 1
            if "identifier" in res:
                res["identifier"] = [{"system": "https://oathward.in/nhcx-claim-token", "value": claim_token}]
                scrubbed += 1
            if isinstance(res.get("address"), list):
                gen_addrs = []
                for addr in res["address"]:
                    if not isinstance(addr, dict):
                        continue
                    g: dict[str, Any] = {}
                    raw_dist = str(addr.get("district") or addr.get("city") or "").strip()
                    if raw_dist:
                        coarsened_dist, was_rural = _coarsen_district_name(raw_dist)
                        g["district"] = coarsened_dist
                        if was_rural:
                            scrubbed += 1
                    if addr.get("state"):
                        g["state"] = addr["state"]
                    if addr.get("postalCode"):
                        g["postalCode"] = generalize_pin(str(addr["postalCode"]))
                    gen_addrs.append(g)
                res["address"] = gen_addrs
                scrubbed += 1
        elif rtype == "RelatedPerson":
            res["id"] = f"REL-{claim_token}"
            if "name" in res:
                res["name"] = [{"text": "[REDACTED_KIN]"}]
                scrubbed += 1
            for drop_k in ("telecom", "address", "photo", "birthDate", "identifier"):
                if drop_k in res:
                    del res[drop_k]
                    scrubbed += 1
        elif rtype == "Coverage":
            res["id"] = f"COV-{claim_token}"
            for k in ("subscriberId", "identifier"):
                if k in res:
                    res[k] = (
                        [{"system": "https://oathward.in/nhcx-coverage", "value": f"COV-{claim_token}"}]
                        if k == "identifier"
                        else f"COV-{claim_token}"
                    )
                    scrubbed += 1
            if "beneficiary" in res:
                res["beneficiary"] = {"reference": f"Patient/{claim_token}"}
            if "subscriber" in res:
                res["subscriber"] = {"reference": f"Patient/{claim_token}"}
        elif rtype == "Location":
            loc_addr = res.get("address")
            if isinstance(loc_addr, dict):
                g_loc: dict[str, Any] = {}
                raw_dist = str(loc_addr.get("district") or loc_addr.get("city") or "").strip()
                if raw_dist:
                    coarsened_dist, was_rural = _coarsen_district_name(raw_dist)
                    g_loc["district"] = coarsened_dist
                    if was_rural:
                        scrubbed += 1
                if loc_addr.get("state"):
                    g_loc["state"] = loc_addr["state"]
                if loc_addr.get("postalCode"):
                    g_loc["postalCode"] = generalize_pin(str(loc_addr["postalCode"]))
                res["address"] = g_loc
                scrubbed += 1
        elif rtype == "Claim":
            res["id"] = claim_token
            res["identifier"] = [{"system": "https://oathward.in/nhcx-claim-token", "value": claim_token}]
            scrubbed += 1
            res["patient"] = {"reference": f"Patient/{claim_token}"}
            if isinstance(res.get("insurance"), list):
                for ins in res["insurance"]:
                    if isinstance(ins, dict):
                        ins["coverage"] = {"reference": f"Coverage/COV-{claim_token}"}
                        if "preAuthRef" in ins:
                            ins["preAuthRef"] = [f"PRE-{claim_token}"]
                        scrubbed += 1
            if isinstance(res.get("supportingInfo"), list):
                for si in res["supportingInfo"]:
                    if isinstance(si, dict) and isinstance(si.get("valueString"), str):
                        si["valueString"] = _scrub_str(si["valueString"])
                        scrubbed += 1

        for ref_k in ("subject", "patient", "beneficiary"):
            if isinstance(res.get(ref_k), dict) and ("reference" in res[ref_k] or "display" in res[ref_k]):
                res[ref_k] = {"reference": f"Patient/{claim_token}"}
        for dk in ("effectiveDateTime", "onsetDateTime", "issued", "created", "recordedDate"):
            if isinstance(res.get(dk), str) and res[dk]:
                res[dk] = shift_iso_str(res[dk], shift_days)
        for pk in ("period", "billablePeriod"):
            if isinstance(res.get(pk), dict):
                for end_k in ("start", "end"):
                    if isinstance(res[pk].get(end_k), str):
                        res[pk][end_k] = shift_iso_str(res[pk][end_k], shift_days)
        if isinstance(res.get("text"), dict) and isinstance(res["text"].get("div"), str):
            res["text"]["div"] = _scrub_str(res["text"]["div"])
            scrubbed += 1
        if isinstance(res.get("note"), list):
            for nt in res["note"]:
                if isinstance(nt, dict) and isinstance(nt.get("text"), str):
                    nt["text"] = _scrub_str(nt["text"])
                    scrubbed += 1

    return out, scrubbed


def adjudicate_nhcx_claim_shield(
    claim_bundle: dict[str, Any],
    secret_bytes: bytes,
    *,
    prior_oprf_tokens: list[str] | set[str] | None = None,
    oprf_secret_scalar: int | None = None,
    stg_schedule: dict[str, dict[str, Any]] | None = None,
    policy: dict[str, Any] | None = None,
    signer: HybridSigningKeypair | None = None,
    db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Strip PII into unlinkable NHCX claim tokens & run PreAuth/STG/Fraud/ECDH-OPRF adjudication."""
    if not isinstance(claim_bundle, dict):
        raise ValueError("claim_bundle must be a FHIR R4 JSON object.")
    if not secret_bytes:
        raise ValueError("secret_bytes required for NHCX claim tokenization.")

    active_signer = signer or get_default_pq_signer()
    keys = derive_keys(secret_bytes)
    resources = _extract_bundle_resources(claim_bundle)
    pat_info = _extract_patient_identity(resources)
    icd10 = _extract_primary_icd10(resources)
    los_days, episode_date = _extract_los_days(resources)
    items = _extract_claim_items(resources)

    # Unlinkable per-claim token (fresh CSPRNG nonce + HMAC so separate claims cannot be trivially linked)
    nonce_hex = secrets.token_hex(8)
    claim_token = "CLM-TOK-" + hmac.new(
        keys.pseudonym,
        f"nhcx-unlinkable|{pat_info['anchor']}|{nonce_hex}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:14].upper()

    shift_days = shift_days_for_key(keys.dateshift, f"nhcx:{claim_token}", min_days=30, max_days=365)

    # Real NIST P-256 ECDH-OPRF duplicate-claim token (3-month rolling window)
    if oprf_secret_scalar is None:
        _n_p256 = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
        oprf_scalar = (
            int.from_bytes(hmac.new(keys.pseudonym, b"nhcx-oprf-scalar-v1", hashlib.sha256).digest(), "big")
            % (_n_p256 - 2)
        ) + 1
    else:
        oprf_scalar = oprf_secret_scalar
    oprf_salt = hashlib.sha256(keys.pseudonym + b"|nhcx-oprf-salt-v1").digest()
    window_buckets = _episode_window_buckets(episode_date)
    oprf_window_tokens = [
        _compute_oprf_claim_token(pat_info, icd10, bkt, oprf_scalar, oprf_salt)
        for bkt in window_buckets
    ]
    oprf_token = oprf_window_tokens[0]

    # Zero-PHI FHIR sanitization (incl. rural district/village coarsening)
    zero_phi_bundle, fields_scrubbed = _strip_bundle_to_zero_phi(
        claim_bundle,
        claim_token,
        keys,
        shift_days,
        policy,
        known_pii_tokens=pat_info.get("known_pii_tokens") or [],
    )

    # Strict leak check: verify ZERO declared name/phone/ID/DOB/address/PIN/subscriber/rural-district tokens survived!
    bundle_blob = json.dumps(zero_phi_bundle, ensure_ascii=False).casefold()
    leaked_pii_tokens = [
        t for t in (pat_info.get("known_pii_tokens") or [])
        if len(t) >= 3 and t.casefold() in bundle_blob
    ]

    # PreAuthBundle validation (when applicable)
    schedule = stg_schedule or DEFAULT_STG_SCHEDULE
    preauth_report: dict[str, Any] | None = None
    violations: list[dict[str, Any]] = []
    if is_preauth_bundle(claim_bundle, resources):
        preauth_report = validate_preauth_bundle(claim_bundle, stg_schedule=schedule)
        violations.extend(preauth_report["errors"])
        violations.extend(preauth_report["warnings"])

    # STG Fraud Adjudication
    stg = schedule.get(icd10) or schedule.get(icd10.split(".")[0])
    excess_inr = 0.0
    for it in items:
        if it["amount_inr"] != it["amount_inr"] or abs(it["amount_inr"]) > 1e10:
            raise ValueError("Claim line item amount must be a finite number.")
    negative_items = [it for it in items if it["amount_inr"] < 0.0]
    positive_items = [it for it in items if it["amount_inr"] >= 0.0]
    total_billed_inr = sum(it["amount_inr"] for it in items)

    if negative_items:
        neg_sum = sum(abs(it["amount_inr"]) for it in negative_items)
        violations.append(
            {
                "rule": "NEGATIVE_LINE_ITEM_CREDIT_OFFSET",
                "severity": "HIGH",
                "risk_points": 35,
                "detail": "Negative credit-offset line items detected; potential pharmacy/implant ceiling evasion.",
                "estimated_excess_inr": round(neg_sum, 2),
            }
        )
        excess_inr += neg_sum

    # 1. Cross-insurer duplicate claim via ECDH-OPRF (caller list + optional SQLite WAL 3-month store)
    if prior_oprf_tokens is not None:
        prior_list = []
        for tok in prior_oprf_tokens:
            if not isinstance(tok, str):
                raise ValueError("prior_oprf_tokens entries must be strings.")
            prior_list.append(tok)
        prior_set = set(prior_list)
    else:
        prior_set = set()

    duplicate_detected = any(t in prior_set for t in oprf_window_tokens)
    oprf_store_path = _resolve_oprf_store_path(db_path, state_dir)
    oprf_persisted = False
    if oprf_store_path is not None:
        store = NHCXOPRFStore(oprf_store_path)
        try:
            db_dup = store.check_and_record(
                oprf_token,
                oprf_window_tokens,
                window_buckets[0],
                claim_token,
            )
            duplicate_detected = duplicate_detected or db_dup
            oprf_persisted = True
        finally:
            store.close()

    if duplicate_detected:
        violations.append(
            {
                "rule": "DUPLICATE_CROSS_INSURER_CLAIM",
                "severity": "CRITICAL",
                "risk_points": 55,
                "detail": "ECDH-OPRF blinded token matches an existing claim within the 3-month rolling window.",
                "estimated_excess_inr": round(max(0.0, total_billed_inr), 2),
            }
        )
        excess_inr += max(0.0, total_billed_inr)

    if stg is not None:
        item_codes = [it["code"] for it in positive_items]
        has_all_inclusive_pkg = any(c.startswith(_ALL_INCLUSIVE_PKG_PREFIXES) for c in item_codes)

        # 2. Upcoding detection
        disallowed_up = set(stg.get("disallowed_upcode_packages") or ())
        for it in positive_items:
            if it["code"] in disallowed_up or (
                stg["severity"] == "mild"
                and any(k in it["display"].lower() for k in ("ventilator", "icu level 3", "septic shock"))
            ):
                violations.append(
                    {
                        "rule": "UPCODING_SEVERITY_MISMATCH",
                        "severity": "HIGH",
                        "risk_points": 35,
                        "item_code": it["code"],
                        "detail": f"Billed high-acuity package '{it['code']}' conflicts with STG severity '{stg['severity']}' for {icd10}.",
                        "estimated_excess_inr": round(it["amount_inr"] * 0.7, 2),
                    }
                )
                excess_inr += it["amount_inr"] * 0.7

        # 3. Inflated pharmacy / implant charges (strictly over positive_items)
        pharm_total = sum(
            it["amount_inr"]
            for it in positive_items
            if it["category"] in ("pharmacy", "medication", "drug")
            or "PHARM" in it["code"]
            or "DRUG" in it["code"]
        )
        implant_total = sum(
            it["amount_inr"]
            for it in positive_items
            if it["category"] in ("implant", "device", "prosthesis")
            or "IMPLANT" in it["code"]
            or "STENT" in it["code"]
        )
        max_pharm = float(stg["max_pharmacy_inr"])
        max_implant = float(stg["max_implant_inr"])
        if pharm_total > max_pharm * 1.25:
            diff = pharm_total - max_pharm
            violations.append(
                {
                    "rule": "INFLATED_PHARMACY_CHARGE",
                    "severity": "HIGH",
                    "risk_points": 25,
                    "billed_inr": round(pharm_total, 2),
                    "stg_ceiling_inr": round(max_pharm, 2),
                    "estimated_excess_inr": round(diff, 2),
                }
            )
            excess_inr += diff
        if implant_total > max_implant + 1.0:
            diff = implant_total - max_implant
            violations.append(
                {
                    "rule": "INFLATED_IMPLANT_CHARGE",
                    "severity": "HIGH",
                    "risk_points": 30,
                    "billed_inr": round(implant_total, 2),
                    "stg_ceiling_inr": round(max_implant, 2),
                    "estimated_excess_inr": round(diff, 2),
                }
            )
            excess_inr += diff

        # 4. LOS-vs-severity mismatch
        if los_days > int(stg["max_los_days"]):
            extra_d = los_days - int(stg["max_los_days"])
            violations.append(
                {
                    "rule": "LOS_EXCEEDS_STG_MAX",
                    "severity": "MEDIUM",
                    "risk_points": 20,
                    "billed_los_days": los_days,
                    "stg_max_los_days": int(stg["max_los_days"]),
                    "excess_days": extra_d,
                }
            )
        elif los_days < int(stg["min_los_days"]):
            violations.append(
                {
                    "rule": "LOS_BELOW_STG_MIN",
                    "severity": "MEDIUM",
                    "risk_points": 15,
                    "billed_los_days": los_days,
                    "stg_min_los_days": int(stg["min_los_days"]),
                }
            )

        # 5. Unbundled procedures billed alongside an all-inclusive package (symmetric over positive_items)
        if has_all_inclusive_pkg:
            bundled = set(stg.get("bundled_components") or ())
            unbundled_hits = [it for it in positive_items if it["code"] in bundled]
            if unbundled_hits:
                unb_amt = sum(it["amount_inr"] for it in unbundled_hits)
                violations.append(
                    {
                        "rule": "UNBUNDLED_PROCEDURES",
                        "severity": "MEDIUM",
                        "risk_points": 25,
                        "unbundled_codes": [it["code"] for it in unbundled_hits],
                        "estimated_excess_inr": round(unb_amt, 2),
                    }
                )
                excess_inr += unb_amt

    risk_score = min(100, sum(int(v["risk_points"]) for v in violations))
    if duplicate_detected or risk_score >= 55:
        decision = "REJECT_FRAUD_SUSPECTED"
    elif violations:
        decision = "HOLD_FOR_STG_REVIEW"
    else:
        decision = "AUTO_APPROVE_ZERO_PHI"

    summary_payload: dict[str, Any] = {
        "schema": "oathward.nhcx.zero-phi-adjudication/v1",
        "claim_token": claim_token,
        "oprf_duplicate_token": oprf_token,
        "oprf_window_tokens": oprf_window_tokens,
        "oprf_window_buckets": window_buckets,
        "oprf_persisted": oprf_persisted,
        "icd10_primary": icd10,
        "stg_package_code": stg["hbp_code"] if stg is not None else None,
        "stg_specialty": stg["specialty"] if stg is not None else None,
        "billed_los_days": los_days,
        "total_billed_inr": round(total_billed_inr, 2),
        "estimated_excess_inr": round(excess_inr, 2),
        "risk_score": risk_score,
        "adjudication_decision": decision,
        "duplicate_claim_detected": duplicate_detected,
        "violations_count": len(violations),
        "violations": violations,
        "zero_phi_verified": len(leaked_pii_tokens) == 0,
        "leaked_pii_count": len(leaked_pii_tokens),
        "fields_scrubbed": fields_scrubbed,
        "adjudicated_at_ist": dt.datetime.now(IST).isoformat(),
    }
    if preauth_report is not None:
        summary_payload["preauth_validation"] = preauth_report
    sig = active_signer.sign_json(summary_payload)
    return {
        **summary_payload,
        "zero_phi_claim_bundle": zero_phi_bundle,
        "signature": sig,
        "signature_verified": verify_hybrid_json_signature(summary_payload, sig)["verified"],
    }
