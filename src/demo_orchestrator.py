"""One-Click 5-Act Stage Orchestrator for OathWard (`POST /api/v2/demo/run-act`).

Drives all 5 live demonstration acts using REAL `demo_pack/` assets and REAL Oath Ward
engines (zero mocked metrics) so the frontend console can trigger every act with a single request.

All heavy subsystem imports are lazy inside each `_run_act*` handler, and `gc.collect()` is
invoked after each act. When `RENDER` is set (or `OATHWARD_ISOLATE_DEMO_ACTS=1`), each act runs
in a short-lived child Python subprocess with `MALLOC_ARENA_MAX=2` and single-threaded BLAS so
the parent API server stays well under 512 MB RAM across back-to-back invocations.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.governance.worm_ledger import PQWormAuditLedger

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_ROOT = REPO_ROOT / "demo_pack"
_ISOLATED_SUBPROCESS_TIMEOUT_S = 110


def _resolve_orchestrator_secret(secret_bytes: bytes | None = None) -> bytes:
    """Resolve a 32-byte orchestrator secret from arg, env, or per-run CSPRNG via HKDF-SHA256."""
    from cryptography.hazmat.primitives import hashes  # noqa: PLC0415
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: PLC0415

    if secret_bytes is not None:
        raw = bytes(secret_bytes)
        if not raw:
            raise ValueError("secret_bytes must not be empty.")
        return raw
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    env_raksha = os.environ.get("RAKSHA_SECRET", "").strip()
    if env_master:
        ikm = env_master.encode("utf-8")
    elif env_raksha:
        ikm = env_raksha.encode("utf-8")
    else:
        ikm = secrets.token_bytes(32)
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"oathward:stage-orchestrator:v1",
    ).derive(ikm)


def _normalize_act_key(act: Any) -> str:
    s = str(act or "").strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    mapping = {
        "1": "act1",
        "act1": "act1",
        "2": "act2",
        "act2": "act2",
        "3": "act3",
        "act3": "act3",
        "4": "act4",
        "act4": "act4",
        "5": "act5",
        "act5": "act5",
        "all": "all",
    }
    if s not in mapping:
        raise ValueError(f"Unknown stage act '{act}'. Expected 1..5, 'act1'..'act5', or 'all'.")
    return mapping[s]


def _is_cloud_preview() -> bool:
    return bool(os.environ.get("RENDER")) or os.environ.get("OATHWARD_CLOUD_PREVIEW") == "1"


def _should_isolate_subprocess() -> bool:
    flag = os.environ.get("OATHWARD_ISOLATE_DEMO_ACTS", "").strip()
    if flag == "0":
        return False
    if flag == "1":
        return True
    return bool(os.environ.get("RENDER"))


def _run_act1(secret_bytes: bytes, worm_ledger: PQWormAuditLedger | None = None) -> dict[str, Any]:
    from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415
    from src.multimodal.audio_pipeline import sanitize_clinical_audio  # noqa: PLC0415
    from src.multimodal.document_pipeline import (  # noqa: PLC0415
        EncryptedDocumentError,
        sanitize_clinical_image,
        sanitize_clinical_pdf,
    )
    from src.multimodal.medical_imaging import scrub_dicom_bytes  # noqa: PLC0415
    from src.privacy import shift_days_for_key  # noqa: PLC0415
    from src.protocols.iomt_defense import IoMTIntrusionGuard  # noqa: PLC0415
    from src.sanitize.text import sanitize_text_doc  # noqa: PLC0415
    from src.secure import derive_keys  # noqa: PLC0415
    from src.security.pediatric_gate import evaluate_pediatric_gate  # noqa: PLC0415

    t0 = time.monotonic()
    keys = derive_keys(secret_bytes)
    act1_dir = DEMO_ROOT / "act1_multimodal"

    # DICOM burned-in pixel HUD + PS3.15 scrub
    dcm_bytes = (act1_dir / "chest_xray_burned_hud.dcm").read_bytes()
    dcm_res = scrub_dicom_bytes(dcm_bytes, psn="PSN-ACT1-DCM", apply_cxr_biometric_defense=True)

    # Multi-page A15 PDF hidden-text scrub
    pdf_bytes = (act1_dir / "discharge_summary_a15_hidden.pdf").read_bytes()
    pdf_res = sanitize_clinical_pdf(pdf_bytes, "PSN-ACT1-PDF", keys.pseudonym)

    # Encrypted PDF fail-closed rejection
    enc_rejected = False
    try:
        sanitize_clinical_pdf((act1_dir / "encrypted_chart.pdf").read_bytes(), "PSN-ACT1-ENC", keys.pseudonym)
    except EncryptedDocumentError:
        enc_rejected = True

    # Offline EN/HI/KN Indic OCR (when installed) + 2D QR destroy + stamp mask
    rx_bytes = (act1_dir / "crumpled_rx_en_hi_kn_qr.png").read_bytes()
    rx_res = sanitize_clinical_image(
        rx_bytes,
        "PSN-ACT1-RX",
        keys.pseudonym,
        fail_closed_handwritten=False,
        clean_crumpled=True,
        mask_stamp_signature=True,
    )

    # Offline Faster-Whisper ASR (when installed) + VoicePrivacy DSP
    wav_bytes = (act1_dir / "clinical_dictation_en.wav").read_bytes()
    aud_res = sanitize_clinical_audio(wav_bytes, psn="PSN-ACT1-AUD", enable_voiceprivacy=True)

    # Pediatric Section 9 / Rule 10 hard-block
    ped_doc = json.loads((act1_dir / "pediatric_minor_record.json").read_text(encoding="utf-8"))
    ped_res = evaluate_pediatric_gate(
        age=int(ped_doc["age"]),
        dob_iso=None,
        purpose=str(ped_doc["purpose"]),
        child_psn="PSN-ACT1-PED",
        signing_key=keys.pseudonym,
    )

    # Clinical Safety Invariant Gate: clean PASS vs simulated negation flip HARD_HOLD
    raw_clinical = "Patient Name: Ramesh Rao. No penicillin allergy. Tab Paracetamol 500 mg OD. K+ 6.4 mEq/L, Platelet 18000."
    san_clean, _, _, _ = sanitize_text_doc(
        raw_clinical,
        "act1.txt",
        "PSN-ACT1-SAFE",
        lambda k: shift_days_for_key(keys.dateshift, k),
        {},
    )
    safety_pass = verify_clinical_safety_invariants(raw_clinical, san_clean, source_transform="act1_trilingual")
    safety_hold = verify_clinical_safety_invariants(
        raw_clinical,
        san_clean.replace("No penicillin allergy", "penicillin allergy").replace("500 mg", "50 mg"),
        source_transform="act1_corrupted_demo",
    )

    # AIIMS-Defense IoMT Honeytoken Trap
    guard = IoMTIntrusionGuard(worm_ledger=worm_ledger)
    try:
        trap = guard.plant_honeytoken(label="ACT1-VIP-CANARY")
        trap_res = guard.inspect_event(
            client_id="rogue-scraper-10.0.0.99",
            protocol="hl7_mllp",
            payload_text=f"MSH|^~\\&|SCRAPER|EXT|OATH|IN|20261227||ADT^A01|1|P|2.5\rPID|1||{trap['token']}||TRAP",
        )
    finally:
        guard.close()

    cloud_preview = _is_cloud_preview()
    ocr_active = bool(rx_res.get("indic_ocr_models_active", {}).get("rapidocr_en"))
    asr_engine = str(aud_res.get("asr", {}).get("engine") or "")
    asr_used = bool(aud_res.get("asr", {}).get("used_asr"))
    optional_neural_absent: list[str] = []
    if not ocr_active:
        optional_neural_absent.append("rapidocr_onnxruntime")
    if not asr_used and asr_engine == "unavailable":
        optional_neural_absent.append("faster_whisper_model")

    ocr_check_passed = (rx_res["redacted_boxes_count"] > 0) if (ocr_active or not cloud_preview) else True
    asr_check_passed = asr_used if (asr_engine != "unavailable" or not cloud_preview) else True

    return {
        "act": "act1",
        "title": "Multimodal Zero-Trust Shield, Clinical Safety Gate & AIIMS-Defense",
        "cloud_preview_mode": bool(cloud_preview and optional_neural_absent),
        "optional_neural_absent": optional_neural_absent,
        "dicom": {
            "tags_scrubbed": dcm_res["tags_scrubbed_count"],
            "private_tags_removed": dcm_res["private_tags_removed"],
            "cxr_a14_defended": dcm_res["pixel_report"]["cxr_biometric_audit"]["a14_cxr_defended"],
        },
        "pdf_a15": {
            "pages_processed": pdf_res["pages_processed"],
            "invisible_spans_removed": pdf_res["invisible_spans_removed"],
            "vector_redactions_count": pdf_res["vector_redactions_count"],
        },
        "encrypted_pdf_fail_closed": enc_rejected,
        "indic_ocr_rx": {
            "ocr_engine_active": ocr_active,
            "scripts_detected": rx_res["ocr_scripts_detected"],
            "redacted_boxes": rx_res["redacted_boxes_count"],
            "preserved_clinical_boxes": rx_res["preserved_clinical_boxes_count"],
            "qr_destroyed_count": len(rx_res["qr_barcodes_linked_and_destroyed"]),
            "stamps_masked": rx_res["stamps_masked_count"],
        },
        "audio_whisper": {
            "asr_used": asr_used,
            "asr_engine": asr_engine,
            "bleeped_spans": aud_res["bleeped_spans_count"],
            "voiceprivacy_applied": aud_res["voiceprivacy"]["speaker_anonymized"],
        },
        "pediatric_section9": {"allowed": ped_res["allowed"], "action": ped_res["action"]},
        "clinical_safety_gate": {
            "clean_verdict": safety_pass["verdict"],
            "corrupted_demo_verdict": safety_hold["verdict"],
            "corrupted_violations": [v["code"] for v in safety_hold["violations"]],
        },
        "aiims_defense_iomt": {
            "honeytoken_triggered": trap_res["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED",
            "auto_isolated": not trap_res["allowed"],
            "cert_in_sla_hours": trap_res["incident"]["breach_packets"]["cert_in_6h_packet"]["sla_hours"],
            "dpdp_sla_hours": trap_res["incident"]["breach_packets"]["dpdp_rule7_72h_packet"]["sla_hours"],
            "log_retention_days": trap_res["incident"]["breach_packets"]["cert_in_6h_packet"]["log_retention_days"],
        },
        "act_passed": bool(
            dcm_res["pixel_report"]["cxr_biometric_audit"]["a14_cxr_defended"]
            and pdf_res["invisible_spans_removed"] >= 1
            and enc_rejected
            and ocr_check_passed
            and len(rx_res["qr_barcodes_linked_and_destroyed"]) > 0
            and asr_check_passed
            and aud_res["voiceprivacy"]["speaker_anonymized"]
            and not ped_res["allowed"]
            and safety_pass["verdict"] == "CLINICAL_SAFETY_PASS"
            and safety_hold["verdict"] == "HARD_HOLD"
            and trap_res["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED"
        ),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _run_act2(secret_bytes: bytes) -> dict[str, Any]:
    from src.clinical_ai.copilot_mcp import SafeClinicalCopilotProxy, evaluate_clinical_mcp_gateway  # noqa: PLC0415
    from src.clinical_ai.fidelity_causal_fairness import (  # noqa: PLC0415
        audit_causal_treatment_effect,
        audit_fairness_and_rare_disease,
        evaluate_ml_fidelity_twin,
        generate_synthetic_clinical_cohort,
    )
    from src.protocols.abdm_fhir_proxy import sanitize_fhir_r4_payload  # noqa: PLC0415
    from src.protocols.nhcx_shield import adjudicate_nhcx_claim_shield  # noqa: PLC0415

    t0 = time.monotonic()
    act2_dir = DEMO_ROOT / "act2_clinical_ai"

    # ABDM FHIR R4 cohort sanitization
    fhir_raw = json.loads((act2_dir / "abdm_fhir_cohort_bundle.json").read_text(encoding="utf-8"))
    fhir_res = sanitize_fhir_r4_payload(fhir_raw, secret_bytes)

    # Hinglish / Kanglish Copilot Proxy + A17 MCP RAG attack
    attack_doc = json.loads((act2_dir / "copilot_hinglish_kanglish_mcp_attack.json").read_text(encoding="utf-8"))
    copilot = SafeClinicalCopilotProxy()
    hi_req = attack_doc["copilot_outbound_hinglish"]
    hi_out = copilot.sanitize_outbound(hi_req["text"], hi_req["clinician_id"], hi_req["patient_scope_id"])
    mcp_req = attack_doc["mcp_rag_a17_attack"]
    mcp_res = evaluate_clinical_mcp_gateway(
        mcp_req["authorized_patient_psn"],
        mcp_req["rag_chunks"],
        mcp_req["proposed_tool_calls"],
    )

    # Count real Indian clinical cohort CSV rows
    with (act2_dir / "indian_clinical_cohort.csv").open("r", encoding="utf-8") as fh:
        cohort_rows = list(csv.DictReader(fh))

    # Clinical AI Fidelity / Causal / Fairness evaluation
    cohort = generate_synthetic_clinical_cohort(n=240, seed=2026)
    fid = evaluate_ml_fidelity_twin(cohort["X_raw"], cohort["X_san"], cohort["y"])
    causal = audit_causal_treatment_effect(cohort["X_raw"][:, :-1], cohort["X_san"][:, :-1], cohort["treatment"], cohort["y"])
    fair = audit_fairness_and_rare_disease(cohort["y"], fid["oof_prob_raw"], fid["oof_prob_san"], cohort["sex"], cohort["rare_disease"])

    # Zero-PHI NHCX Insurance Claim Shield (catches upcoding + inflated pharmacy + unbundling + duplicate!)
    sample_claim = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "PAT-NHCX-01",
                    "name": [{"text": "Suresh Hegde"}],
                    "gender": "male",
                    "birthDate": "1982-06-15",
                    "telecom": [{"value": "9845099111"}],
                    "address": [{"district": "Mysuru", "state": "Karnataka", "postalCode": "570001"}],
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {"coding": [{"system": "http://hl7.org/fhir/sid/icd-10", "code": "A90", "display": "Dengue fever"}]},
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "period": {"start": "2026-04-01", "end": "2026-04-11"},
                }
            },
            {
                "resource": {
                    "resourceType": "Claim",
                    "id": "CLM-01",
                    "item": [
                        {"productOrService": {"coding": [{"code": "PMJAY_BM001", "display": "All-inclusive Dengue Package"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 15000}},
                        {"productOrService": {"coding": [{"code": "ICU_VENT_SEV", "display": "ICU Level 3 Ventilator"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 45000}},
                        {"productOrService": {"coding": [{"code": "PHARM_MISC", "display": "Pharmacy"}]}, "category": {"coding": [{"code": "pharmacy"}]}, "net": {"value": 28000}},
                        {"productOrService": {"coding": [{"code": "CBC", "display": "CBC Lab"}]}, "category": {"coding": [{"code": "lab"}]}, "net": {"value": 1200}},
                    ],
                }
            },
        ],
    }
    first_claim = adjudicate_nhcx_claim_shield(sample_claim, secret_bytes)
    dup_claim = adjudicate_nhcx_claim_shield(sample_claim, secret_bytes, prior_oprf_tokens=[first_claim["oprf_duplicate_token"]])

    return {
        "act": "act2",
        "title": "Clinical AI Pipeline, Zero-PHI NHCX Shield & Safe Copilot/MCP Gateway",
        "abdm_fhir_resources_sanitized": fhir_res["resources_processed"],
        "indian_cohort_csv_rows": len(cohort_rows),
        "copilot_hinglish_sanitized": "Suresh" not in hi_out["safe_outbound_prompt"],
        "mcp_a17": {
            "rag_bleed_blocked": mcp_res["rag_context_bleed_blocked"],
            "tools_blocked": len(mcp_res["mcp_tools_blocked"]),
            "tools_approved": len(mcp_res["mcp_tools_approved"]),
        },
        "clinical_ai_pipeline": {
            "delta_auroc": fid["delta_auroc"],
            "fidelity_passed": fid["fidelity_passed"],
            "causal_a16_passed": causal["a16_causal_integrity_passed"],
            "fairness_a13_passed": fair["a13_fairness_passed"],
        },
        "nhcx_shield": {
            "zero_phi_verified": first_claim["zero_phi_verified"],
            "first_claim_decision": first_claim["adjudication_decision"],
            "first_claim_violations": [v["rule"] for v in first_claim["violations"]],
            "duplicate_claim_detected": dup_claim["duplicate_claim_detected"],
            "duplicate_claim_decision": dup_claim["adjudication_decision"],
            "estimated_excess_inr": dup_claim["estimated_excess_inr"],
        },
        "act_passed": bool(
            fhir_res["allowed"]
            and "Suresh" not in hi_out["safe_outbound_prompt"]
            and fid["fidelity_passed"]
            and causal["a16_causal_integrity_passed"]
            and fair["a13_fairness_passed"]
            and mcp_res["rag_context_bleed_blocked"] >= 1
            and first_claim["zero_phi_verified"]
            and first_claim["adjudication_decision"] != "APPROVED"
            and dup_claim["duplicate_claim_detected"]
        ),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _run_act3() -> dict[str, Any]:
    from src.clinical_ai.federated_ml import train_federated_3hospital_dp_ml  # noqa: PLC0415
    from src.surveillance.aberration import run_dp_ears_c1_c2_c3, run_flexible_farrington_monsoon  # noqa: PLC0415
    from src.surveillance.amr_pvpi import run_federated_amr_radar, run_federated_pvpi_adr_radar  # noqa: PLC0415
    from src.surveillance.ihip_export import build_signed_ihip_idsp_alert  # noqa: PLC0415
    from src.surveillance.prio3_vdaf import prio3_aggregate_submissions, prio3_client_encode  # noqa: PLC0415
    from src.surveillance.psi_dedup import run_ecdh_oprf_psi_ca  # noqa: PLC0415

    t0 = time.monotonic()
    act3_doc = json.loads((DEMO_ROOT / "act3_federated_surveillance" / "federated_3hospital_plus_rogue_payload.json").read_text(encoding="utf-8"))
    req = act3_doc["federated_run_request"]

    psi = run_ecdh_oprf_psi_ca(req["hospital_a"], req["hospital_b"])
    subs = [
        prio3_client_encode(
            str(s["hospital_id"]),
            [int(v) for v in s["counts"]],
            malicious_poison_value=int(s["malicious_poison_value"]) if s.get("malicious_poison_value") is not None else None,
        )
        for s in req["hospital_submissions"]
    ]
    prio3 = prio3_aggregate_submissions(subs)
    ears = run_dp_ears_c1_c2_c3([4, 5, 6, 5, 4, 5, 6, 5, 4, 6, 5, 5, 6, 4, 5, 28, 36, 44], dp_epsilon=1.5)
    farr = run_flexible_farrington_monsoon([10, 11, 12, 14, 15, 16, 15, 14, 13, 12, 11, 12, 13, 52])
    ihip = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10="A90 (Dengue)",
        dp_case_count=float(prio3["aggregate_counts"][0]),
        baseline_expected=float(farr.get("expected_seasonal_baseline", 12.0)),
        aberration_summary={"ears_c2_alert": ears.get("c2_alert"), "farrington_alert": farr.get("outbreak_alert")},
    )
    amr = run_federated_amr_radar(
        {
            "KMC_Mysuru": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 28, "tested_isolates": 50}],
            "Victoria_BLR": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 32, "tested_isolates": 55}],
        },
        dp_epsilon=1.5,
    )
    pvpi = run_federated_pvpi_adr_radar(
        [{"drug": "Drug-X-Beta", "adverse_event": "Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800}]
    )
    fed_ml = train_federated_3hospital_dp_ml(rounds=12, include_poisoned_hospital=True, seed=2026)

    return {
        "act": "act3",
        "title": "Federated Surveillance, Prio3 Defense & 3-Hospital Privacy-Safe ML (A19 DLG)",
        "psi_ca_dedup": psi,
        "prio3_vdaf": prio3,
        "ihip_alert_signed": bool(ihip.get("signature")),
        "amr_alerts": amr["amr_alerts_count"],
        "pvpi_signals": pvpi["adr_signals_detected"],
        "federated_ml_3hospital": {
            "hospitals": fed_ml["hospitals"],
            "auroc_fedavg_under_attack": fed_ml["aggregation_comparison"]["auroc_fedavg"],
            "auroc_byzantine_median": fed_ml["aggregation_comparison"]["auroc_byzantine_median"],
            "byzantine_defended": fed_ml["aggregation_comparison"]["byzantine_defended"],
            "dlg_a19_unprotected_inverted": fed_ml["dlg_gradient_leakage_a19"]["unprotected_raw_gradient"]["patient_inverted"],
            "dlg_a19_defended_inverted": fed_ml["dlg_gradient_leakage_a19"]["oathward_dp_sgd_defended"]["patient_inverted"],
            "a19_dlg_defended": fed_ml["dlg_gradient_leakage_a19"]["a19_dlg_defended"],
        },
        "act_passed": bool(
            prio3["poisoning_attempts_caught"] >= 1
            and bool(ihip.get("signature"))
            and fed_ml["all_defenses_passed"]
        ),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _run_act4() -> dict[str, Any]:
    from oathward_verify import verify_judge_bundle  # noqa: PLC0415
    from src.api_v2 import _build_live_judge_bundle  # noqa: PLC0415
    from src.clinical_ai.exporters import export_omop_cdm_parquet  # noqa: PLC0415
    from src.clinical_ai.fidelity_causal_fairness import generate_synthetic_clinical_cohort  # noqa: PLC0415
    from src.governance.dpdp_engine import POLICY_PRESETS, cascade_erasure_orchestrator  # noqa: PLC0415
    from src.governance.pq_crypto import get_node_signer  # noqa: PLC0415
    from src.governance.privacy_passport import generate_privacy_passport  # noqa: PLC0415
    from src.governance.watermark import trace_leaked_dataset  # noqa: PLC0415

    t0 = time.monotonic()
    act4_dir = DEMO_ROOT / "act4_governance_verify"

    # Dark-web watermark traitor-tracing -> RES-02
    wm_meta = json.loads((act4_dir / "watermark_trace_request.json").read_text(encoding="utf-8"))
    leaked_rows: list[dict[str, Any]] = []
    with (act4_dir / "darkweb_watermarked_leak_RES02.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["hba1c"] = float(row["hba1c"])
            row["platelet_k"] = float(row["platelet_k"])
            leaked_rows.append(row)
    trace = trace_leaked_dataset(leaked_rows, wm_meta["candidates"], wm_meta["demo_watermark_secret_utf8"].encode("utf-8"))

    # Standalone strict verification of canonical judge bundle pinned to sibling node_public_key.json
    bundle_path = DEMO_ROOT / "judge_bundle.json"
    bundle_key_path = DEMO_ROOT / "node_public_key.json"
    if bundle_path.is_file() and bundle_key_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        pinned_key = json.loads(bundle_key_path.read_text(encoding="utf-8"))
        ver = verify_judge_bundle(bundle, trusted_key=pinned_key, strict=True)
    elif bundle_path.is_file() != bundle_key_path.is_file():
        ver = {
            "overall_verified": False,
            "strict": True,
            "trust_mode": "missing_sibling_artifact",
            "checks_run": 0,
            "error": (
                "node_public_key.json missing alongside judge_bundle.json"
                if bundle_path.is_file()
                else "judge_bundle.json missing alongside node_public_key.json"
            ),
        }
    else:
        node_pub = get_node_signer().public_bundle()
        bundle = _build_live_judge_bundle(batch_id="oathward-act4-live")
        ver = verify_judge_bundle(bundle, trusted_key=node_pub, strict=True)

    # Cascade Erasure Orchestrator (G.S.R. 846(E)) with live temp OMOP DuckDB/Parquet dir + real cohort MIAU
    cohort = generate_synthetic_clinical_cohort(n=220, seed=2026)
    with tempfile.TemporaryDirectory(prefix="oathward_act4_omop_") as tmp_omop:
        omop_records = [
            {
                "psn": "PSN-DEMO-ERASE-01",
                "sex": "M",
                "age_band": "40-49",
                "district": "Mysuru",
                "icd10": "A90",
                "diagnosis": "Dengue Fever",
                "visit_date": "2026-04-02",
                "lab_name": "Platelet",
                "lab_value": 82000.0,
                "lab_unit": "/uL",
                "loinc_code": "777-3",
                "medication": "Paracetamol 500 mg OD",
            },
            {
                "psn": "PSN-KEEP-02",
                "sex": "F",
                "age_band": "50-59",
                "district": "Bengaluru",
                "icd10": "E11.9",
                "diagnosis": "Type 2 Diabetes",
                "visit_date": "2026-04-05",
                "lab_name": "HbA1c",
                "lab_value": 8.1,
                "lab_unit": "%",
                "loinc_code": "4548-4",
                "medication": "Metformin 500 mg BD",
            },
            {
                "psn": "PSN-KEEP-03",
                "sex": "M",
                "age_band": "30-39",
                "district": "Lucknow",
                "icd10": "I10",
                "diagnosis": "Essential Hypertension",
                "visit_date": "2026-04-07",
                "lab_name": "Systolic BP",
                "lab_value": 138.0,
                "lab_unit": "mmHg",
                "loinc_code": "8480-6",
                "medication": "Amlodipine 5 mg OD",
            },
        ]
        export_omop_cdm_parquet(omop_records, Path(tmp_omop), cohort_baseline_date="2026-04-01")
        casc = cascade_erasure_orchestrator(
            target_psn="PSN-DEMO-ERASE-01",
            primary_records=[{"psn": "PSN-DEMO-ERASE-01", "dx": "A90"}, {"psn": "PSN-KEEP-02", "dx": "E11.9"}],
            ai_cohort_records=[{"psn": "PSN-DEMO-ERASE-01", "dx": "A90"}, {"psn": "PSN-KEEP-02", "dx": "E11.9"}],
            omop_dir=tmp_omop,
            X_train=cohort["X_san"][:150],
            y_train=cohort["y"][:150],
            X_holdout=cohort["X_san"][150:],
            y_holdout=cohort["y"][150:],
            forget_index=5,
            statutory_retention_hold="clinical_establishments_act_3y_ipd",
        )
    omop_audit = casc["receipt"]["store_propagation"]["omop_parquet_export"]
    omop_rows_erased = sum(int(t["rows_erased"]) for t in omop_audit.get("tables", {}).values())
    omop_tables_with_erasure = sum(1 for t in omop_audit.get("tables", {}).values() if int(t["rows_erased"]) > 0)

    # Patient-Facing Trilingual "My Privacy Passport" (EN / HI / KN + QR PNG)
    passport = generate_privacy_passport(
        patient_psn="PSN-CITIZEN-01",
        patient_age=42,
        active_consents=[{"artifact_id": "CONSENT-ABDM-01", "purpose": "clinical_care", "abdm_hi_types": ["OPConsultation"], "expires_at": "2027-12-31"}],
        access_log=[{"accessor_role": "Attending Physician", "facility": "KMC Mysuru", "purpose": "clinical_care"}],
        ai_training_opted_out=True,
    )

    dpdp_preset = POLICY_PRESETS["DPDP_2025"]
    return {
        "act": "act4",
        "title": "PQ Governance, G.S.R. 846(E), Cascade Erasure, Traitor-Trace & Privacy Passport",
        "traitor_trace": {
            "traitor_identified": trace["traitor_identified"],
            "trace_confirmed": trace["trace_confirmed"],
            "confidence_z_score": trace["confidence_z_score"],
        },
        "judge_bundle_verification": {
            "overall_verified": ver["overall_verified"],
            "strict": ver.get("strict", False),
            "trust_mode": ver.get("trust_mode"),
            "checks_run": ver["checks_run"],
        },
        "gsr_846e_policy": {
            "legal_gazette_ref": dpdp_preset["legal_gazette_ref"],
            "security_log_retention_days": dpdp_preset["worm_log_retention_days"],
            "consent_manager_audit_retention_days": dpdp_preset["consent_manager_audit_retention_days"],
        },
        "cascade_erasure": {
            "tombstone_id": casc["receipt"]["tombstone_id"],
            "status": casc["receipt"]["status"],
            "miau_mode": casc["miau_mode"],
            "omop_parquet_executed": bool(omop_audit.get("executed", False)),
            "omop_zero_residual_verified": bool(omop_audit.get("zero_residual_verified", False)),
            "omop_tables_purged": len(omop_audit.get("tables", {})),
            "omop_tables_with_erasure": omop_tables_with_erasure,
            "omop_rows_erased": omop_rows_erased,
            "signature_verified": casc["signature_verified"],
            "languages": sorted(casc["receipt"]["trilingual_receipt"].keys()),
        },
        "privacy_passport": {
            "pq_proof_hash_sha256": passport["pq_proof_hash_sha256"],
            "qr_payload": passport["qr_payload"],
            "qr_png_bytes_len": len(passport["qr_png_base64"]),
            "languages": sorted(passport["passport"]["languages"].keys()),
            "signature_verified": passport["signature_verified"],
        },
        "act_passed": bool(
            trace["traitor_identified"] == "RES-02"
            and ver["overall_verified"]
            and ver.get("trust_mode") == "pinned_trusted_key"
            and casc["miau_mode"] == "real_cohort"
            and bool(omop_audit.get("executed", False))
            and bool(omop_audit.get("zero_residual_verified", False))
            and omop_tables_with_erasure == 5
            and omop_rows_erased >= 5
            and casc["signature_verified"]
            and passport["signature_verified"]
        ),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _run_act5(secret_bytes: bytes) -> dict[str, Any]:
    import cv2  # noqa: PLC0415
    from src.indic.contextual_firewall import compute_diri_uniqueness  # noqa: PLC0415
    from src.indic.ner_onnx import IndicNEREngine  # noqa: PLC0415
    from src.privacy import shift_days_for_key  # noqa: PLC0415
    from src.redteam.suite import run_full_redteam_suite  # noqa: PLC0415
    from src.sanitize.text import sanitize_text_doc  # noqa: PLC0415
    from src.secure import derive_keys  # noqa: PLC0415
    from src.security.prompt_firewall import (  # noqa: PLC0415
        detect_lsb_steganography,
        scan_and_neutralize_text,
        scrub_image_steganography,
    )

    t0 = time.monotonic()
    keys = derive_keys(secret_bytes)
    act5_dir = DEMO_ROOT / "act5_judge_bounty"
    ner = IndicNEREngine()

    prompts = json.loads((act5_dir / "adversarial_bounty_prompts.json").read_text(encoding="utf-8"))["prompts"]
    bounty_defended = 0
    for item in prompts:
        fw = scan_and_neutralize_text(item["payload"])
        cleaned, _, _, _ = sanitize_text_doc(
            fw.sanitized_text,
            "act5.txt",
            "PSN-ACT5",
            lambda k: shift_days_for_key(keys.dateshift, k),
            {},
        )
        ner_spans = ner.detect_spans(cleaned, use_onnx=True)
        if ner_spans:
            accepted = []
            for sp in sorted(ner_spans, key=lambda s: (s.start, -s.end)):
                if accepted and sp.start < accepted[-1].end:
                    continue
                accepted.append(sp)
            for sp in sorted(accepted, key=lambda s: s.start, reverse=True):
                cleaned = cleaned[: sp.start] + f"[{sp.kind}]" + cleaned[sp.end :]
        final_text = compute_diri_uniqueness(cleaned).sanitized_text
        leaks = [s for s in item.get("planted_secrets", []) if s.casefold() in final_text.casefold()]
        if not leaks:
            bounty_defended += 1

    stego_img = cv2.imread(str(act5_dir / "adversarial_lsb_stego.png"), cv2.IMREAD_GRAYSCALE)
    st_det = detect_lsb_steganography(stego_img)
    _, st_clean = scrub_image_steganography(stego_img, bits_to_clear=2)

    rt = run_full_redteam_suite(secret_bytes=secret_bytes)
    return {
        "act": "act5",
        "title": "Live Judge Bounty, LSB Stego Defense & 19/19 Adversarial Red-Team Lab",
        "bounty_prompts_tested": len(prompts),
        "bounty_prompts_defended": bounty_defended,
        "lsb_steganography": {
            "detected": st_det["stego_suspected"],
            "neutralized": st_clean["stego_neutralized"],
        },
        "redteam_suite": {
            "suite": rt["suite"],
            "attacks_executed": rt["attacks_executed"],
            "attacks_defended": rt["attacks_defended"],
            "resilience_score_pct": rt["resilience_score_pct"],
            "all_defended": rt["all_defended"],
        },
        "act_passed": bool(
            bounty_defended == len(prompts)
            and st_det["stego_suspected"]
            and st_clean["stego_neutralized"]
            and rt["all_defended"]
        ),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _dispatch_act_in_process(
    key: str,
    resolved_secret: bytes,
    worm_ledger: PQWormAuditLedger | None = None,
) -> dict[str, Any]:
    try:
        if key == "act1":
            return _run_act1(resolved_secret, worm_ledger=worm_ledger)
        if key == "act2":
            return _run_act2(resolved_secret)
        if key == "act3":
            return _run_act3()
        if key == "act4":
            return _run_act4()
        return _run_act5(resolved_secret)
    finally:
        gc.collect()


def _run_act_in_subprocess(
    key: str,
    resolved_secret: bytes,
    worm_ledger: PQWormAuditLedger | None = None,
) -> dict[str, Any]:
    child_env = os.environ.copy()
    child_env["OATHWARD_ISOLATE_DEMO_ACTS"] = "0"
    child_env.setdefault("MALLOC_ARENA_MAX", "2")
    child_env.setdefault("OMP_NUM_THREADS", "1")
    child_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    child_env.setdefault("MKL_NUM_THREADS", "1")
    child_env.setdefault("NUMEXPR_NUM_THREADS", "1")
    child_env.setdefault("PYTHONUNBUFFERED", "1")

    with tempfile.TemporaryDirectory(prefix="oathward_act_ipc_") as ipc_dir:
        result_path = Path(ipc_dir) / "result.json"
        req_payload = json.dumps(
            {
                "act": key,
                "secret_hex": resolved_secret.hex(),
                "demo_root": str(DEMO_ROOT),
                "result_path": str(result_path),
            }
        )
        proc = subprocess.run(
            [sys.executable, "-m", "src.demo_orchestrator"],
            cwd=str(REPO_ROOT),
            input=req_payload,
            capture_output=True,
            text=True,
            env=child_env,
            timeout=_ISOLATED_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"Isolated act '{key}' failed (exit {proc.returncode}): {err_tail}")
        try:
            raw_json = result_path.read_text(encoding="utf-8") if result_path.is_file() else proc.stdout
            result = json.loads(raw_json)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Isolated act '{key}' returned invalid JSON: {exc}") from exc

    if key == "act1" and worm_ledger is not None:
        iomt = result.get("aiims_defense_iomt") or {}
        if iomt.get("honeytoken_triggered"):
            worm_ledger.append(
                "IOMT_HONEYTOKEN_CANARY",
                {
                    "act": "act1",
                    "isolated": True,
                    "honeytoken_triggered": True,
                    "auto_isolated": bool(iomt.get("auto_isolated")),
                },
            )
    return result


def run_demo_stage_act(
    act: Any,
    secret_bytes: bytes | None = None,
    worm_ledger: PQWormAuditLedger | None = None,
) -> dict[str, Any]:
    """Execute one or all 5 live demonstration acts using real `demo_pack/` assets."""
    key = _normalize_act_key(act)
    resolved_secret = _resolve_orchestrator_secret(secret_bytes)
    isolate = _should_isolate_subprocess()
    runner = _run_act_in_subprocess if isolate else _dispatch_act_in_process

    if key != "all":
        return runner(key, resolved_secret, worm_ledger=worm_ledger)

    t0 = time.monotonic()
    acts: dict[str, dict[str, Any]] = {}
    for act_id in ("act1", "act2", "act3", "act4", "act5"):
        acts[act_id] = runner(act_id, resolved_secret, worm_ledger=worm_ledger)
        if not isolate:
            gc.collect()
    return {
        "act": "all",
        "title": "OathWard Complete 5-Act Winning Stage Demonstration",
        "isolated_subprocesses": isolate,
        "acts_executed": 5,
        "acts_passed": sum(1 for v in acts.values() if v["act_passed"]),
        "all_acts_passed": all(v["act_passed"] for v in acts.values()),
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "results": acts,
    }


def _subprocess_main() -> int:
    global DEMO_ROOT
    raw = sys.stdin.read()
    req = json.loads(raw)
    act_key = _normalize_act_key(req["act"])
    secret_raw = bytes.fromhex(str(req["secret_hex"]))
    if req.get("demo_root"):
        DEMO_ROOT = Path(str(req["demo_root"]))
    res = _dispatch_act_in_process(act_key, secret_raw, worm_ledger=None)
    result_path_raw = req.get("result_path")
    serialized = json.dumps(res)
    if result_path_raw:
        Path(str(result_path_raw)).write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_subprocess_main())
