"""Block 4.6–4.9 Brutal Adversarial Test Suite for all 6 Integrated MVPs + G.S.R. 846(E).

Covers:
  1. Zero-PHI NHCX Insurance Claim Privacy & Fraud/STG Auto-Adjudication Shield
     - clean claim AUTO_APPROVE_ZERO_PHI, zero raw PII, unlinkable per-claim tokens
     - upcoding, inflated pharmacy/implant, LOS mismatch, unbundling, and cross-insurer ECDH-OPRF duplicate fraud
     - tampered/invalid inputs & PQ signature verification
  2. Clinical Safety Invariant Gate ('First, Do No Harm')
     - EN / HI (Devanagari + Hinglish) / KN (Kannada + Kanglish) negation flip detection
     - drug dose/unit mutation (500 mg -> 50 mg) & dropped dose
     - critical allergy drop (NKDA, sulfa, penicillin) & panic lab drop/mutation (K+ 6.4, Platelet 18,000, SpO2 84%)
     - wired into POST /api/v2/sanitize/trilingual (badge + optional HTTP 422 hold)
  3. 3-Hospital Privacy-Safe Federated ML Trainer + DLG Gradient-Leakage Defense (A19)
     - Bengaluru_KN, Lucknow_HI, Mumbai_EN real DP-SGD logistic regression
     - poisoned hospital defeats naive FedAvg while Byzantine Coordinate-Wise Median retains AUROC >= 0.80
     - live DLG gradient-matching attack inverts unprotected single-sample gradient & FAILS against OathWard DP-SGD update
  4. AIIMS-Defense HL7/DICOM Honeytoken Trap & IoMT Protocol Intrusion Tripwire
     - honeytoken canary trap triggers auto-isolation + Dual-Clock CERT-In 6h / DPDP 72h (365d log retention) + WORM entry
     - scraping burst rate, malformed fuzz PDU, unauthorized AE title (`A-ASSOCIATE-RJ` 0x03)
     - live TCP `HL7MLLPServer`, `DICOMCStoreServer`, and HTTP `ABDMFHIRProxyServer` enforcement
  5. DPDP Rules 2025 (G.S.R. 846(E)) Exact Legal Upgrade + Cascade Erasure Orchestrator
     - max(CERT-In 180d, DPDP 365d) = 365 days security logs; 7 years (2555 days) Consent Manager audit logs
     - REAL PyArrow/DuckDB OMOP CDM v5.4 Parquet purge & zero-residue check
     - AI cohort always purged even under statutory retention carve-out (medico-legal / CEA 3y IPD)
     - exact ML model unlearning + MIAU certificate + trilingual (EN/HI/KN) PQ-signed receipt
  6. Patient-Facing Trilingual 'My Privacy Passport' (EN/HI/KN) + Real Scannable QR PNG
     - OpenCV QRCodeDetector round-trip decode matches passport QR payload & PQ proof hash
     - pediatric Section 9 minor auto-locks AI training opt-out & protection badge
  7. One-Click 5-Act Stage Orchestrator (`POST /api/v2/demo/run-act`) using real `demo_pack/` assets
  8. Full End-to-End HTTP Integration across all 7 new endpoints + strict error contracts + AST hygiene + <2.0s boot
"""
from __future__ import annotations

import ast
import base64
import json
import socket
import struct
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import api_server
from src.clinical_ai.exporters import export_omop_cdm_parquet
from src.clinical_ai.federated_ml import train_federated_3hospital_dp_ml
from src.clinical_ai.safety_gate import verify_clinical_safety_invariants
from src.governance.dpdp_engine import (
    POLICY_PRESETS,
    cascade_erasure_orchestrator,
)
from src.governance.pq_crypto import verify_hybrid_json_signature
from src.governance.privacy_passport import generate_privacy_passport
from src.governance.worm_ledger import PQWormAuditLedger
from src.multimodal.medical_imaging import synthesize_test_dicom
from src.privacy_engine.formal_privacy import EpsilonBank
from src.protocols.abdm_fhir_proxy import ABDMFHIRProxyServer
from src.protocols.hl7_mllp import HL7MLLPServer, send_mllp_message
from src.protocols.iomt_defense import IoMTIntrusionGuard
from src.protocols.nhcx_shield import adjudicate_nhcx_claim_shield
from src.protocols.orthanc_dicom import DICOMCStoreServer, PDU_ASSOC_RJ, PDU_ASSOC_RQ, _pack_pdu, _recv_exact
from src.redteam.suite import run_single_attack
from src.security.breach import generate_dual_clock_breach_packets

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def _build_nhcx_bundle(
    *,
    name: str = "Suresh Hegde",
    icd10: str = "A90",
    start: str = "2026-04-01",
    end: str = "2026-04-03",
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    claim_items = items or [
        {"productOrService": {"coding": [{"code": "PMJAY_BM001", "display": "Dengue Package"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 15000}},
    ]
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "PAT-9001",
                    "name": [{"text": name}],
                    "gender": "male",
                    "birthDate": "1983-07-12",
                    "telecom": [{"system": "phone", "value": "9845099887"}],
                    "identifier": [{"system": "https://abdm.gov.in/abha", "value": "14-9988-7766-5544"}],
                    "address": [{"line": ["42 Temple Road"], "district": "Mysuru", "state": "Karnataka", "postalCode": "570001"}],
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10", "code": icd10, "display": "Dengue fever"}]},
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "period": {"start": start, "end": end},
                }
            },
            {
                "resource": {
                    "resourceType": "Coverage",
                    "subscriberId": "POL-SECRET-771122",
                    "beneficiary": {"reference": "Patient/PAT-9001"},
                }
            },
            {
                "resource": {
                    "resourceType": "Claim",
                    "id": "CLM-RAW-55",
                    "patient": {"reference": "Patient/PAT-9001"},
                    "note": [{"text": f"Beneficiary {name}, mobile 9845099887 admitted"}],
                    "item": claim_items,
                }
            },
        ],
    }


# ---------------------------------------------------------------------------
# MVP 1: Zero-PHI NHCX Insurance Claim Privacy & Fraud/STG Auto-Adjudication
# ---------------------------------------------------------------------------

def test_nhcx_shield_clean_unlinkable_and_all_fraud_rules() -> None:
    secret = b"oathward-nhcx-test-secret-32byte"

    # 1. Clean claim -> AUTO_APPROVE_ZERO_PHI, zero raw PII, unlinkable claim tokens across calls
    clean_bundle = _build_nhcx_bundle()
    r1 = adjudicate_nhcx_claim_shield(clean_bundle, secret)
    r2 = adjudicate_nhcx_claim_shield(clean_bundle, secret)
    assert r1["adjudication_decision"] == "AUTO_APPROVE_ZERO_PHI"
    assert r1["zero_phi_verified"] is True
    assert r1["signature_verified"] is True
    assert r1["violations_count"] == 0
    assert r1["claim_token"] != r2["claim_token"]  # unlinkable per-claim tokens!
    assert r1["oprf_duplicate_token"] == r2["oprf_duplicate_token"]  # ECDH-OPRF catches repeat across insurers!

    san_blob = json.dumps(r1["zero_phi_claim_bundle"], ensure_ascii=False)
    for secret_str in ("Suresh", "Hegde", "9845099887", "14-9988-7766-5544", "42 Temple Road", "POL-SECRET-771122"):
        assert secret_str not in san_blob

    # 2. Fraud bundle catching ALL 4 STG rules + cross-insurer duplicate fraud simultaneously!
    fraud_bundle = _build_nhcx_bundle(
        name="Suresh Hegde",
        icd10="A90",
        start="2026-04-01",
        end="2026-04-12",  # 11 days > STG max 5 days
        items=[
            {"productOrService": {"coding": [{"code": "PMJAY_BM001", "display": "All-inclusive Dengue Package"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 15000}},
            {"productOrService": {"coding": [{"code": "ICU_VENT_SEV", "display": "ICU Level 3 Ventilator"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 45000}},
            {"productOrService": {"coding": [{"code": "PHARM_01", "display": "High-cost drugs"}]}, "category": {"coding": [{"code": "pharmacy"}]}, "net": {"value": 28000}},
            {"productOrService": {"coding": [{"code": "IMPLANT_X", "display": "Unneeded implant"}]}, "category": {"coding": [{"code": "implant"}]}, "net": {"value": 9000}},
            {"productOrService": {"coding": [{"code": "CBC", "display": "CBC Lab"}]}, "category": {"coding": [{"code": "lab"}]}, "net": {"value": 1200}},
        ],
    )
    rf = adjudicate_nhcx_claim_shield(fraud_bundle, secret, prior_oprf_tokens=[r1["oprf_duplicate_token"]])
    rules = {v["rule"] for v in rf["violations"]}
    assert rf["adjudication_decision"] == "REJECT_FRAUD_SUSPECTED"
    assert rf["zero_phi_verified"] is True
    assert rf["duplicate_claim_detected"] is True
    assert {
        "DUPLICATE_CROSS_INSURER_CLAIM",
        "UPCODING_SEVERITY_MISMATCH",
        "INFLATED_PHARMACY_CHARGE",
        "INFLATED_IMPLANT_CHARGE",
        "LOS_EXCEEDS_STG_MAX",
        "UNBUNDLED_PROCEDURES",
    }.issubset(rules)
    assert rf["estimated_excess_inr"] > 50000.0

    # 3. Devanagari (Hindi) & Kannada cross-resource NHCX scrubbing + empty bundle safety
    for loc_name, loc_note in [
        ("ಬಸವರಾಜು ಗೌಡ", "Patient ಬಸವರಾಜು ಗೌಡ admitted for Dengue A90"),
        ("अरविंद शर्मा", "मरीज अरविंद शर्मा को डेंगू है"),
    ]:
        loc_bundle = _build_nhcx_bundle(name=loc_name)
        loc_bundle["entry"][-1]["resource"]["note"] = [{"text": loc_note}]
        rl = adjudicate_nhcx_claim_shield(loc_bundle, secret)
        assert rl["zero_phi_verified"] is True and rl["leaked_pii_count"] == 0
    r_empty = adjudicate_nhcx_claim_shield({"resourceType": "Bundle", "entry": []}, secret)
    assert r_empty["adjudication_decision"] == "AUTO_APPROVE_ZERO_PHI" and r_empty["zero_phi_verified"] is True


# ---------------------------------------------------------------------------
# MVP 2: Clinical Safety Invariant Gate (EN / HI / KN)
# ---------------------------------------------------------------------------

def test_clinical_safety_invariant_gate_multilingual_pass_and_hard_hold() -> None:
    # 1. Clean trilingual preservation -> CLINICAL_SAFETY_PASS
    raw_ok = (
        "Patient Name: Ramesh Rao, Phone: 9845012345. No penicillin allergy. NKDA. "
        "पेनिसिलिन से कोई एलर्जी नहीं। ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ. "
        "Tab Paracetamol 500 mg OD, Insulin 10 IU. K+ 6.4 mEq/L, Platelet 18,000, SpO2 86%."
    )
    san_ok = (
        "Patient Name: [PERSON], Phone: [PHONE]. No penicillin allergy. NKDA. "
        "पेनिसिलिन से कोई एलर्जी नहीं। ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ. "
        "Tab Paracetamol 500 mg OD, Insulin 10 IU. K+ 6.4 mEq/L, Platelet 18000, SpO2 86%."
    )
    ok_res = verify_clinical_safety_invariants(raw_ok, san_ok, source_transform="unit_ok")
    assert ok_res["verdict"] == "CLINICAL_SAFETY_PASS"
    assert ok_res["safe_to_release"] is True
    assert ok_res["signature_verified"] is True
    assert ok_res["badge"]["counts"]["panic_labs_preserved"] == 3

    # 2. Negation flip in EN + HI + KN -> HARD_HOLD
    for raw_n, bad_n in [
        ("No penicillin allergy.", "Penicillin allergy."),
        ("पेनिसिलिन से कोई एलर्जी नहीं है।", "पेनिसिलिन से एलर्जी है।"),
        ("ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ.", "ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ."),
    ]:
        res_n = verify_clinical_safety_invariants(raw_n, bad_n)
        assert res_n["verdict"] == "HARD_HOLD"
        assert res_n["safe_to_release"] is False
        assert any(v["code"] == "NEGATION_FLIP" for v in res_n["violations"])

    # 3. Altered drug dose (500 mg -> 50 mg) -> HARD_HOLD
    res_d = verify_clinical_safety_invariants(
        "Tab Metformin 500 mg BD.",
        "Tab Metformin 50 mg BD.",
    )
    assert res_d["verdict"] == "HARD_HOLD"
    assert any(v["code"] == "DOSE_ALTERED_OR_DROPPED" for v in res_d["violations"])

    # 4. Dropped critical allergy (sulfa) & panic lab (K+ 6.4 -> 4.4, Platelet 18000 -> 180000) -> HARD_HOLD
    res_a = verify_clinical_safety_invariants(
        "Allergy: sulfa. NKDA. K+ 6.4 mEq/L. Platelet 18000.",
        "K+ 4.4 mEq/L. Platelet 180000.",
    )
    assert res_a["verdict"] == "HARD_HOLD"
    codes = {v["code"] for v in res_a["violations"]}
    assert "CRITICAL_ALLERGY_DROPPED" in codes
    assert "PANIC_LAB_ALTERED_OR_DROPPED" in codes
    assert res_a["badge"]["invariants"]["panic_labs_preserved"] is False

    # 5. Real end-to-end sanitize_text_doc + Safety Gate across EN/EN-INIT/EN-SMT/EN-MR-INIT/HI-Danda/KN
    from src.sanitize.text import sanitize_text_doc

    for label, raw, leaked_toks in [
        ("EN", "Patient Name: Ramesh Rao. No penicillin allergy. Tab Paracetamol 500 mg OD. K+ 6.4 mEq/L, Platelet 18000.", ["Ramesh", "Rao"]),
        ("EN-INIT", "Patient Name: A. K. Sharma. No penicillin allergy. Tab Metformin 500 mg BD.", ["Sharma"]),
        ("EN-SMT", "Patient Name: Smt. Kavitha Rao. Dx: A90. No sulfa allergy.", ["Kavitha", "Rao"]),
        ("EN-MR-INIT", "Patient Name: Mr. R. K. Nair. No sulfa allergy.", ["Nair"]),
        ("HI", "मरीज का नाम: अरविंद शर्मा। पेनिसिलिन से कोई एलर्जी नहीं। Tab Paracetamol 500 mg OD। K+ 6.4 mEq/L.", ["अरविंद", "शर्मा"]),
        ("KN", "ರೋಗಿಯ ಹೆಸರು: ಬಸವರಾಜು ಗೌಡ. ಪೆನಿಸಿಲಿನ್ ಅಲರ್ಜಿ ಇಲ್ಲ. Tab Paracetamol 500 mg OD. K+ 6.4 mEq/L.", ["ಬಸವರಾಜು", "ಗೌಡ"]),
    ]:
        san, _, _, _ = sanitize_text_doc(raw, f"{label}.txt", "PSN-SG", lambda _k: 65, {})
        for tok in leaked_toks:
            assert tok not in san, f"{label} leaked {tok!r} in {san!r}"
        sg = verify_clinical_safety_invariants(raw, san, source_transform=f"e2e_{label}")
        assert sg["verdict"] == "CLINICAL_SAFETY_PASS", f"{label} failed safety gate: {sg['violations']}"


# ---------------------------------------------------------------------------
# MVP 3: 3-Hospital Federated ML Trainer + Live DLG Defense (A19)
# ---------------------------------------------------------------------------

def test_federated_3hospital_dp_ml_and_a19_dlg_redteam() -> None:
    res = train_federated_3hospital_dp_ml(rounds=12, include_poisoned_hospital=True, seed=2026)
    assert res["hospitals"] == ["Bengaluru_KN", "Lucknow_HI", "Mumbai_EN"]
    assert res["aggregation_comparison"]["byzantine_defended"] is True
    assert res["aggregation_comparison"]["auroc_byzantine_median"] >= 0.80
    assert res["aggregation_comparison"]["byzantine_defense_gain"] >= 0.25
    assert res["dlg_gradient_leakage_a19"]["unprotected_raw_gradient"]["patient_inverted"] is True
    assert res["dlg_gradient_leakage_a19"]["oathward_dp_sgd_defended"]["patient_inverted"] is False
    assert res["dlg_gradient_leakage_a19"]["a19_dlg_defended"] is True
    assert res["signature_verified"] is True

    rt_a19 = run_single_attack("A19")
    assert rt_a19["defended"] is True and rt_a19["verdict"] == "DEFENDED"


# ---------------------------------------------------------------------------
# MVP 4: AIIMS-Defense Honeytoken Trap & IoMT Protocol Intrusion Tripwire
# ---------------------------------------------------------------------------

def test_aiims_defense_iomt_guard_and_live_servers() -> None:
    worm = PQWormAuditLedger()
    guard = IoMTIntrusionGuard(burst_limit=4, burst_window_sec=10.0, allowed_ae_titles={"TRUSTED_SCU"}, worm_ledger=worm)
    try:
        trap = guard.plant_honeytoken(label="CM-SYNTH-TRAP")

        # 1. Honeytoken hit -> auto-isolate + CERT-In 6h / DPDP 72h (365d retention) + WORM entry
        hit = guard.inspect_event(client_id="c-honey", protocol="hl7_mllp", payload_text=f"PID|1||{trap['token']}||X")
        assert hit["allowed"] is False and hit["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED"
        assert guard.is_isolated("c-honey") is True
        pkts = hit["incident"]["breach_packets"]
        assert pkts["cert_in_6h_packet"]["sla_hours"] == 6
        assert pkts["cert_in_6h_packet"]["log_retention_days"] == 365
        assert pkts["dpdp_rule7_72h_packet"]["sla_hours"] == 72
        assert worm.verify_integrity()["verified"] is True

        # Subsequent clean call from isolated client MUST still be dropped!
        blocked = guard.inspect_event(client_id="c-honey", protocol="hl7_mllp", payload_text="PID|1||NORMAL||Y")
        assert blocked["allowed"] is False and blocked["threat_type"] == "CLIENT_ISOLATED"

        # Authorized DPO release works & rejects empty justification
        with pytest.raises(ValueError):
            guard.release_client("c-honey", "no")
        assert guard.release_client("c-honey", "Verified maintenance drill completed") is True
        assert guard.is_isolated("c-honey") is False

        # 2. Scraping burst detection
        for i in range(4):
            assert guard.inspect_event(client_id="c-burst", protocol="abdm_fhir", payload_text=f"ok-{i}")["allowed"] is True
        burst_res = guard.inspect_event(client_id="c-burst", protocol="abdm_fhir", payload_text="ok-5")
        assert burst_res["allowed"] is False and burst_res["threat_type"] == "SCRAPING_BURST_DETECTED"

        # 3. Malformed fuzz PDU & embedded NUL bytes
        assert guard.inspect_event(client_id="c-fuzz1", protocol="dicom_cstore", dicom_pdu_type=0xFF)["threat_type"] == "MALFORMED_FUZZ_PDU"
        assert guard.inspect_event(client_id="c-fuzz2", protocol="hl7_mllp", payload_text="MSH|bad\x00byte")["threat_type"] == "MALFORMED_FUZZ_PDU"
    finally:
        guard.close()

    # 4. Live HL7 MLLP server blocks honeytoken & sends MSA|AR reject ACK
    with IoMTIntrusionGuard(worm_ledger=worm) as hl7_guard:
        hl7_trap = hl7_guard.plant_honeytoken(label="HL7-LIVE-TRAP")
        hl7_srv = HL7MLLPServer(intrusion_guard=hl7_guard)
        hl7_srv.start()
        try:
            ack = send_mllp_message(
                hl7_srv.host, hl7_srv.port,
                f"MSH|^~\\&|EXT|H|O|O|20261227||ADT^A01|M77|P|2.5\rPID|1||{hl7_trap['token']}||Trap",
            )
            assert "MSA|AR|" in ack and "HONEYTOKEN_CANARY_TRIGGERED" in ack
        finally:
            hl7_srv.stop()

    # 5. Live DICOM C-STORE server rejects unauthorized AE Title with A-ASSOCIATE-RJ (0x03)
    with IoMTIntrusionGuard(allowed_ae_titles={"AUTHORIZED_CT"}, worm_ledger=worm) as dcm_guard:
        dcm_srv = DICOMCStoreServer(intrusion_guard=dcm_guard)
        dcm_srv.start()
        try:
            with socket.create_connection((dcm_srv.host, dcm_srv.port), timeout=5.0) as sock:
                assoc_rq = struct.pack(">HH", 1, 0) + b"ROGUE_SCU".ljust(16, b" ")
                sock.sendall(_pack_pdu(PDU_ASSOC_RQ, assoc_rq))
                hdr = _recv_exact(sock, 6)
                pdu_type, _, pdu_len = struct.unpack(">BBI", hdr)
                _ = _recv_exact(sock, pdu_len)
                assert pdu_type == PDU_ASSOC_RJ
        finally:
            dcm_srv.stop()

    # 6. Live ABDM FHIR Proxy returns HTTP 403 on honeytoken hit
    with IoMTIntrusionGuard(worm_ledger=worm) as fhir_guard:
        fhir_trap = fhir_guard.plant_honeytoken(label="FHIR-LIVE-TRAP")
        fhir_srv = ABDMFHIRProxyServer(intrusion_guard=fhir_guard)
        fhir_srv.start()
        try:
            code, resp = _http(
                f"http://{fhir_srv.host}:{fhir_srv.port}/Patient",
                "POST",
                {"resourceType": "Patient", "id": fhir_trap["token"]},
            )
            assert code == 403 and resp["blocked_by"] == "aiims_defense_iomt_tripwire"
        finally:
            fhir_srv.stop()


# ---------------------------------------------------------------------------
# MVP 5: DPDP Rules 2025 (G.S.R. 846(E)) + Cascade Erasure Orchestrator
# ---------------------------------------------------------------------------

def test_gsr_846e_retention_and_cascade_erasure_with_real_omop_parquet(tmp_path: Path) -> None:
    # 1. Exact legal retention upgrade: max(180, 365) = 365d & 7y (2555d) Consent Manager audit
    preset = POLICY_PRESETS["DPDP_2025"]
    assert preset["legal_gazette_ref"] == "G.S.R. 846(E)"
    assert preset["cert_in_log_retention_days"] == 180
    assert preset["dpdp_log_retention_days"] == 365
    assert preset["worm_log_retention_days"] == 365
    assert preset["consent_manager_audit_retention_days"] == 2555
    assert preset["consent_manager_audit_retention_years"] == 7

    breach = generate_dual_clock_breach_packets("canary_leak:raw", "b-gsr", 2, "deadbeef")
    assert breach["cert_in_6h_packet"]["log_retention_days"] == 365
    assert breach["dpdp_rule7_72h_packet"]["consent_manager_audit_retention_days"] == 2555

    # 2. Export real OMOP CDM v5.4 Parquet tables containing target PSN + another patient
    omop_dir = tmp_path / "omop_cascade"
    cohort_rows = [
        {"psn": "PSN-ERASE-ME", "sex": "M", "age_band": "45-49", "district": "Mysuru", "diagnosis": "Dengue A90", "medication": "Paracetamol", "lab_value": 8.1},
        {"psn": "PSN-KEEP-ME", "sex": "F", "age_band": "50-54", "district": "Lucknow", "diagnosis": "Diabetes E11.9", "medication": "Metformin", "lab_value": 7.2},
    ]
    export_omop_cdm_parquet(cohort_rows, omop_dir)

    # 3. Execute Cascade Erasure WITH statutory medical-record carve-out
    res = cascade_erasure_orchestrator(
        target_psn="PSN-ERASE-ME",
        primary_records=[{"psn": "PSN-ERASE-ME", "dx": "A90"}, {"psn": "PSN-KEEP-ME", "dx": "E11.9"}],
        ai_cohort_records=[{"psn": "PSN-ERASE-ME", "dx": "A90"}, {"psn": "PSN-KEEP-ME", "dx": "E11.9"}],
        omop_dir=omop_dir,
        statutory_retention_hold="medico_legal_case",
    )
    assert res["signature_verified"] is True
    rec = res["receipt"]
    assert rec["status"] == "ERASURE_WITH_STATUTORY_RETENTION_HOLD"
    assert rec["retention_policy"]["effective_security_log_retention_days"] == 365
    assert rec["retention_policy"]["consent_manager_audit_retention_days"] == 2555

    # AI cohort ALWAYS purged even with medico-legal hold; primary record locked for legal obligation only
    assert len(res["updated_ai_cohort_records"]) == 1
    assert res["updated_ai_cohort_records"][0]["psn"] == "PSN-KEEP-ME"
    locked = [r for r in res["updated_primary_records"] if r["psn"] == "PSN-ERASE-ME"]
    assert len(locked) == 1 and locked[0]["ai_processing_blocked"] is True

    # Real DuckDB check on rewritten OMOP Parquet files -> ZERO residual target rows!
    omop_audit = rec["store_propagation"]["omop_parquet_export"]
    assert omop_audit["executed"] is True
    assert omop_audit["zero_residual_verified"] is True
    assert omop_audit["tables"]["person.parquet"]["rows_before"] == 2
    assert omop_audit["tables"]["person.parquet"]["rows_after"] == 1
    assert omop_audit["tables"]["condition_occurrence.parquet"]["rows_erased"] == 1

    # Trilingual EN/HI/KN verifiable receipt
    assert set(rec["trilingual_receipt"].keys()) == {"en", "hi", "kn"}
    assert "365" in rec["trilingual_receipt"]["en"]
    assert "365" in rec["trilingual_receipt"]["hi"]
    assert "365" in rec["trilingual_receipt"]["kn"]
    assert rec["store_propagation"]["ml_model_miau"]["indistinguishable_from_nonmember"] is True


# ---------------------------------------------------------------------------
# MVP 6: Trilingual Privacy Passport (EN/HI/KN + Scannable QR PNG)
# ---------------------------------------------------------------------------

def test_trilingual_privacy_passport_and_scannable_qr_roundtrip() -> None:
    # Adult passport
    p = generate_privacy_passport(
        patient_psn="PSN-PASS-01",
        patient_age=42,
        active_consents=[{"artifact_id": "C-101", "purpose": "clinical_care", "abdm_hi_types": ["OPConsultation"], "expires_at": "2027-12-31"}],
        access_log=[{"accessor_role": "Attending Physician", "facility": "KMC Mysuru", "purpose": "clinical_care"}],
        ai_training_opted_out=True,
    )
    assert p["signature_verified"] is True
    assert set(p["passport"]["languages"].keys()) == {"en", "hi", "kn"}
    assert p["qr_data_uri"].startswith("data:image/png;base64,")
    assert verify_hybrid_json_signature(p["passport"], p["signature"])["verified"] is True

    # Real OpenCV round-trip QR scan decode MUST exactly match qr_payload!
    png_bytes = base64.b64decode(p["qr_png_base64"])
    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert decoded == p["qr_payload"]
    assert p["pq_proof_hash_sha256"][:24] in decoded

    # Minor passport auto-enforces Section 9 protection even if caller sets ai_training_opted_out=False!
    pm = generate_privacy_passport("PSN-CHILD-09", patient_age=11, ai_training_opted_out=False)
    assert pm["passport"]["pediatric_section9"]["status"] == "MINOR_PROTECTED_HARD_BLOCK"
    assert pm["passport"]["ai_training_opted_out"] is True
    assert pm["passport"]["pediatric_section9"]["behavioral_tracking_prohibited"] is True


# ---------------------------------------------------------------------------
# End-to-End HTTP Integration for All 7 New Endpoints + 5-Act Stage Orchestrator
# ---------------------------------------------------------------------------

def test_block46_49_all_7_new_http_endpoints_and_5act_orchestrator(tmp_path: Path, monkeypatch) -> None:
    from src import api_v2

    monkeypatch.setenv("RAKSHA_SECRET", "oathward-block46-49-e2e-secret!!")
    monkeypatch.setattr(api_server, "RUNS_DIR", tmp_path / "runs")
    bank = EpsilonBank(tmp_path / "b46_eps.sqlite")
    monkeypatch.setattr(api_v2, "_GLOBAL_EPSILON_BANK", bank)

    srv = api_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/v2/health reports 19 redteam attacks, G.S.R. 846(E), and all 6 new MVPs active
        code, h = _http(f"{base}/api/v2/health")
        assert code == 200
        assert h["redteam_attacks_count"] == 19
        assert all(h["block_4_6_to_4_9_mvps_active"].values())
        assert h["legal_compliance"]["effective_security_log_retention_days"] == 365
        assert h["legal_compliance"]["consent_manager_audit_retention_days"] == 2555

        # 2. /api/v2/sanitize/trilingual embeds clinical_safety_gate badge
        code, s = _http(
            f"{base}/api/v2/sanitize/trilingual",
            "POST",
            {"text": "Patient Name: Ramesh Rao. No penicillin allergy. Tab Paracetamol 500 mg OD. K+ 6.4 mEq/L."},
        )
        assert code == 200
        assert s["clinical_safety_gate"]["verdict"] == "CLINICAL_SAFETY_PASS"

        # 3. /api/v2/clinical/safety-gate returns HTTP 422 on HARD_HOLD when enforce_hard_hold=true
        code, sg_bad = _http(
            f"{base}/api/v2/clinical/safety-gate",
            "POST",
            {"raw_text": "No penicillin allergy. 500 mg.", "sanitized_text": "Penicillin allergy. 50 mg.", "enforce_hard_hold": True},
        )
        assert code == 422 and sg_bad["verdict"] == "HARD_HOLD"

        # 4. /api/v2/protocols/nhcx-shield
        code, nhcx = _http(f"{base}/api/v2/protocols/nhcx-shield", "POST", {"claim_bundle": _build_nhcx_bundle()})
        assert code == 200 and nhcx["zero_phi_verified"] is True and nhcx["adjudication_decision"] == "AUTO_APPROVE_ZERO_PHI"
        code, nhcx_bad = _http(f"{base}/api/v2/protocols/nhcx-shield", "POST", {})
        assert code == 400

        # 5. /api/v2/clinical/federated-ml
        code, fml = _http(f"{base}/api/v2/clinical/federated-ml", "POST", {"rounds": 10, "include_poisoned_hospital": True})
        assert code == 200 and fml["all_defenses_passed"] is True

        # 6. /api/v2/protocols/iomt-defense
        code, tok_r = _http(f"{base}/api/v2/protocols/iomt-defense", "POST", {"action": "plant_honeytoken", "label": "HTTP-TRAP"})
        assert code == 200
        trap_tok = tok_r["honeytoken"]["token"]
        code, trip = _http(
            f"{base}/api/v2/protocols/iomt-defense",
            "POST",
            {"action": "inspect", "client_id": "http-rogue-1", "protocol": "hl7_mllp", "payload_text": f"PID|1||{trap_tok}"},
        )
        assert code == 403 and trip["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED"
        code, rel = _http(
            f"{base}/api/v2/protocols/iomt-defense",
            "POST",
            {"action": "unisolate", "client_id": "http-rogue-1", "dpo_justification": "Stage test reset after review"},
        )
        assert code == 200 and rel["released"] is True

        # 7. /api/v2/governance/cascade-erasure
        code, ce = _http(
            f"{base}/api/v2/governance/cascade-erasure",
            "POST",
            {"target_psn": "PSN-HTTP-E1", "primary_records": [{"psn": "PSN-HTTP-E1"}], "ai_cohort_records": [{"psn": "PSN-HTTP-E1"}]},
        )
        assert code == 200 and ce["signature_verified"] is True and ce["updated_ai_cohort_records"] == []
        code, ce_bad = _http(f"{base}/api/v2/governance/cascade-erasure", "POST", {"target_psn": "PSN-X", "statutory_retention_hold": "invalid_hold"})
        assert code == 400

        # 8. /api/v2/governance/privacy-passport
        code, pp = _http(f"{base}/api/v2/governance/privacy-passport", "POST", {"patient_psn": "PSN-HTTP-P1", "patient_age": 32})
        assert code == 200 and pp["signature_verified"] is True and set(pp["passport"]["languages"].keys()) == {"en", "hi", "kn"}

        # 9. /api/v2/demo/run-act across ALL 5 REAL stage acts!
        code, bad_act = _http(f"{base}/api/v2/demo/run-act", "POST", {"act": 99})
        assert code == 400
        for act_num in (1, 2, 3, 4, 5):
            code, act_res = _http(f"{base}/api/v2/demo/run-act", "POST", {"act": act_num}, timeout=90.0)
            assert code == 200, f"Act {act_num} failed with HTTP {code}: {act_res}"
            assert act_res["act_passed"] is True, f"Act {act_num} failed checks: {act_res}"
            if act_num == 3:
                assert act_res["ihip_alert_signed"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        bank.close()


def test_hygiene_no_bare_except_no_print_no_tools_import_in_src() -> None:
    bare_excepts: list[str] = []
    print_calls: list[str] = []
    tools_imports: list[str] = []
    for py_file in (REPO_ROOT / "src").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = str(py_file.relative_to(REPO_ROOT))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bare_excepts.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                print_calls.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "tools" or alias.name.startswith("tools."):
                        tools_imports.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module and (node.module == "tools" or node.module.startswith("tools.")):
                tools_imports.append(f"{rel}:{node.lineno}")

    assert bare_excepts == [], f"Bare except found: {bare_excepts}"
    assert print_calls == [], f"print() found in src/: {print_calls}"
    assert tools_imports == [], f"tools import found in src/: {tools_imports}"


def test_adversarial_regressions_nhcx_safety_fedml_iomt_erasure_passport(tmp_path: Path) -> None:
    """Regression suite covering every real defect found during strict adversarial review."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pydicom
    import io
    from src.multimodal.medical_imaging import synthesize_test_dicom
    from src.protocols.orthanc_dicom import DICOMCStoreServer, send_dicom_cstore
    from src.protocols.hl7_mllp import HL7MLLPServer, send_mllp_message

    sec = b"oathward-adv-reg-secret-32-byte!"

    # 1. NHCX contained Patient + DOB/street/PIN in Claim.note + negative credit offset + cross-month duplicate
    contained = {
        "resourceType": "Claim",
        "id": "CLM-C1",
        "contained": [
            {
                "resourceType": "Patient",
                "id": "pat1",
                "name": [{"text": "Priya Nair"}],
                "telecom": [{"value": "9845077777"}],
                "birthDate": "1990-05-12",
            }
        ],
        "patient": {"reference": "#pat1", "display": "Priya Nair"},
        "diagnosis": [{"diagnosisCodeableConcept": {"coding": [{"code": "A90"}]}}],
        "item": [{"productOrService": {"coding": [{"code": "OPD_CONSULT"}]}, "net": {"value": 500}}],
    }
    rc = adjudicate_nhcx_claim_shield(contained, sec)
    assert rc["zero_phi_verified"] is True and rc["leaked_pii_count"] == 0
    blob_c = json.dumps(rc["zero_phi_claim_bundle"])
    assert "Priya" not in blob_c and "9845077777" not in blob_c and "1990-05-12" not in blob_c

    dob_note = {
        "resourceType": "Bundle",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "P1",
                    "name": [{"text": "Amit Verma"}],
                    "birthDate": "1985-08-19",
                    "address": [{"text": "42 MG Road Indiranagar", "postalCode": "560038", "city": "Bengaluru", "state": "Karnataka"}],
                }
            },
            {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
            {
                "resource": {
                    "resourceType": "Claim",
                    "note": [{"text": "Verify DOB 1985-08-19 at 42 MG Road Indiranagar PIN 560038"}],
                    "item": [{"productOrService": {"coding": [{"code": "OPD"}]}, "net": {"value": 1000}}],
                }
            },
        ],
    }
    rd = adjudicate_nhcx_claim_shield(dob_note, sec)
    blob_d = json.dumps(rd["zero_phi_claim_bundle"])
    assert rd["zero_phi_verified"] is True and "1985-08-19" not in blob_d and "42 MG Road" not in blob_d and "560038" not in blob_d

    neg_claim = {
        "resourceType": "Bundle",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "P2", "name": [{"text": "Ravi Kumar"}], "gender": "male", "birthDate": "1980-01-01"}},
            {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
            {
                "resource": {
                    "resourceType": "Claim",
                    "item": [
                        {"productOrService": {"coding": [{"code": "PHARM_A"}]}, "category": {"coding": [{"code": "pharmacy"}]}, "net": {"value": 50000}},
                        {"productOrService": {"coding": [{"code": "PHARM_CREDIT"}]}, "category": {"coding": [{"code": "pharmacy"}]}, "net": {"value": -48000}},
                    ],
                }
            },
        ],
    }
    rn = adjudicate_nhcx_claim_shield(neg_claim, sec)
    neg_rules = {v["rule"] for v in rn["violations"]}
    assert rn["adjudication_decision"] == "REJECT_FRAUD_SUSPECTED"
    assert "NEGATIVE_LINE_ITEM_CREDIT_OFFSET" in neg_rules
    assert "INFLATED_PHARMACY_CHARGE" in neg_rules

    def _dated(d: str) -> dict[str, Any]:
        return {
            "resourceType": "Bundle",
            "entry": [
                {"resource": {"resourceType": "Patient", "id": "P3", "name": [{"text": "Kiran Rao"}], "gender": "male", "birthDate": "1979-03-03"}},
                {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
                {"resource": {"resourceType": "Encounter", "period": {"start": d, "end": d}}},
                {"resource": {"resourceType": "Claim", "item": [{"productOrService": {"coding": [{"code": "OPD"}]}, "net": {"value": 2000}}]}},
            ],
        }

    m1 = adjudicate_nhcx_claim_shield(_dated("2026-04-30"), sec)
    m2 = adjudicate_nhcx_claim_shield(_dated("2026-05-01"), sec, prior_oprf_tokens=[m1["oprf_duplicate_token"]])
    assert m2["duplicate_claim_detected"] is True
    with pytest.raises(ValueError):
        adjudicate_nhcx_claim_shield(_dated("2026-05-01"), sec, prior_oprf_tokens=[{"bad": 1}])  # type: ignore[list-item]

    # 2. Clinical Safety Gate: filler labs, ratio doses, Greek mu, negation scope swap, Hinglish/Kanglish
    assert verify_clinical_safety_invariants("Platelet count 18,000", "Platelet count 180,000")["verdict"] == "HARD_HOLD"
    assert verify_clinical_safety_invariants("Syrup Paracetamol 250 mg/5 mL", "Syrup Paracetamol 250 mg/10 mL")["verdict"] == "HARD_HOLD"
    assert verify_clinical_safety_invariants("Levothyroxine 50 μg OD", "Levothyroxine 500 μg OD")["verdict"] == "HARD_HOLD"
    assert verify_clinical_safety_invariants("No fever, has headache.", "Fever, no headache.")["verdict"] == "HARD_HOLD"
    assert verify_clinical_safety_invariants("Penicillin allergy nahi hai.", "Penicillin allergy hai.")["verdict"] == "HARD_HOLD"
    assert verify_clinical_safety_invariants("Drug allergy illa.", "Drug allergy.")["verdict"] == "HARD_HOLD"

    # 3. Federated ML: honest epsilon_pld <= 2.0 (add/remove adjacency) + NaN poison resilience
    fm = train_federated_3hospital_dp_ml(rounds=12, include_poisoned_hospital=True, seed=0)
    assert fm["dp_sgd"]["adjacency"] == "add_remove"
    assert fm["dp_sgd"]["epsilon_pld"] <= 2.0
    assert fm["all_defenses_passed"] is True
    fm_nan = train_federated_3hospital_dp_ml(rounds=5, include_poisoned_hospital=True, poison_scale=float("nan"), seed=2026)
    assert fm_nan["nonfinite_updates_rejected"] == 5 and fm_nan["aggregation_comparison"]["auroc_byzantine_median"] >= 0.90

    # 4. IoMT Defense: valid large DICOM (>40 P-DATA-TF chunks) NOT self-isolated, non-HL7 rejected, escaped honeytoken caught
    base_dcm = synthesize_test_dicom()
    ds = pydicom.dcmread(io.BytesIO(base_dcm), force=True)
    big_px = np.zeros((640, 640), dtype=np.uint16)
    ds.Rows, ds.Columns = 640, 640
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelData = big_px.tobytes()
    out_buf = io.BytesIO()
    ds.save_as(out_buf, enforce_file_format=True)
    large_valid_dcm = out_buf.getvalue()
    assert len(large_valid_dcm) > 700_000

    with IoMTIntrusionGuard(burst_limit=10, burst_window_sec=10.0) as dcm_guard:
        dsrv = DICOMCStoreServer(intrusion_guard=dcm_guard)
        dsrv.start()
        try:
            tx = send_dicom_cstore(dsrv.host, dsrv.port, large_valid_dcm, calling_ae="CT_LARGE_01")
            assert tx["accepted"] is True and tx["released"] is True
            assert dcm_guard.is_isolated("127.0.0.1") is False
        finally:
            dsrv.stop()

    with IoMTIntrusionGuard() as hl7_guard:
        hsrv = HL7MLLPServer(intrusion_guard=hl7_guard)
        hsrv.start()
        try:
            ack = send_mllp_message(hsrv.host, hsrv.port, "FUZZ_GARBAGE_NO_MSH")
            assert "MSA|AR|" in ack
        finally:
            hsrv.stop()

    with IoMTIntrusionGuard() as esc_guard:
        tok = esc_guard.plant_honeytoken(label="ESC", custom_token="HONEY-MRN-ZZ99")["token"]
        esc_res = esc_guard.inspect_event(client_id="c-esc", protocol="abdm_fhir", payload_text='{"id":"\\u0048' + tok[1:] + '"}')
        assert esc_res["allowed"] is False and esc_res["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED"

    # 5. Cascade erasure NULL person_id + apostrophe path
    ap_dir = tmp_path / "obrien's_omop"
    ap_dir.mkdir()
    pq.write_table(
        pa.table({"person_id": pa.array([None, 12345], type=pa.int64()), "person_source_value": ["PSN-NULL", "PSN-TARGET"]}),
        ap_dir / "person.parquet",
    )
    ce = cascade_erasure_orchestrator("PSN-TARGET", omop_dir=str(ap_dir))
    assert ce["receipt"]["store_propagation"]["omop_parquet_export"]["zero_residual_verified"] is True
    assert ce["receipt"]["status"] == "CASCADE_ERASURE_COMPLETE"

    # 6. Privacy Passport strict validation
    with pytest.raises(ValueError):
        generate_privacy_passport("PSN|INJECT|FAKE", patient_age=30)
    with pytest.raises(ValueError):
        generate_privacy_passport("PSN-OK", patient_age=-5)


def test_concurrency_12_threads_and_demo_run_act_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """12-thread stress test across new Block 4.6-4.9 endpoints + HTTP POST act='all' check."""
    import concurrent.futures
    import os
    import api_server
    from src.privacy_engine.formal_privacy import EpsilonBank
    from src.api_v2 import handle_v2_post

    monkeypatch.setenv("RAKSHA_SECRET", "oathward-conc-test-secret-32b!!")
    eps_conc = EpsilonBank(tmp_path / "eps_conc.sqlite")
    try:
        monkeypatch.setattr(api_server, "_GLOBAL_EPSILON_BANK", eps_conc, raising=False)

        # Strict validation checks (no uncaught exceptions / bool coercion / arbitrary path traversal)
        assert handle_v2_post("/api/v2/protocols/iomt-defense", {"action": "inspect", "dicom_pdu_type": "abc"}, {})[0] == 400
        assert handle_v2_post("/api/v2/protocols/iomt-defense", {"action": "inspect", "dicom_pdu_type": True}, {})[0] == 400
        assert handle_v2_post("/api/v2/clinical/federated-ml", {"rounds": True}, {})[0] == 400
        assert handle_v2_post("/api/v2/governance/cascade-erasure", {"target_psn": "PSN-1", "omop_dir": "C:\\Windows\\System32"}, {})[0] == 400

        sample_claim = {
            "resourceType": "Bundle",
            "entry": [
                {"resource": {"resourceType": "Patient", "id": "P1", "name": [{"text": "Conc Patient"}], "gender": "male", "birthDate": "1990-01-01"}},
                {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
                {"resource": {"resourceType": "Claim", "item": [{"productOrService": {"coding": [{"code": "OPD_CONSULT"}]}, "net": {"value": 800}}]}},
            ],
        }

        def _worker(i: int) -> tuple[int, int, int]:
            st1, _ = handle_v2_post("/api/v2/protocols/nhcx-shield", {"claim_bundle": sample_claim}, {})
            st2, _ = handle_v2_post("/api/v2/protocols/iomt-defense", {"action": "inspect", "client_id": f"conc-{i}", "protocol": "abdm_fhir", "payload_text": "normal"}, {})
            st3, _ = handle_v2_post("/api/v2/governance/cascade-erasure", {"target_psn": f"PSN-CONC-{i}"}, {})
            return st1, st2, st3

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(_worker, range(12)))
        assert all(r == (200, 200, 200) for r in results), f"Concurrent failure: {results}"

        # Verify act="all" end-to-end
        st_all, res_all = handle_v2_post("/api/v2/demo/run-act", {"act": "all"}, {})
        assert st_all == 200 and res_all["ok"] is True and res_all["acts_passed"] == 5 and res_all["all_acts_passed"] is True
    finally:
        eps_conc.close()
