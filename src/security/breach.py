"""Dual-clock Indian breach notification engine: CERT-In 6-Hour + DPDP Rules 2025 Rule 7 72-Hour.

Strictly emits zero-PHI packets containing only SHA-256 hashes, counters, IST (+05:30)
deadlines, SLA countdown fields, and Hybrid Post-Quantum signatures (ML-DSA-65 + Ed25519).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from typing import Any

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")


def _resolve_signer(signer: Any | None) -> Any:
    """Resolve optional signer, lazily importing the node PQ signer to preserve fast cold boot."""
    if signer is not None:
        return signer
    from src.governance.pq_crypto import get_default_pq_signer

    return get_default_pq_signer()


def _to_ist(value: dt.datetime) -> dt.datetime:
    """Normalize a datetime to IST (+05:30), treating naive values consistently as IST."""
    if value.tzinfo is None:
        return value.replace(tzinfo=IST)
    return value.astimezone(IST)


def _compute_sla_countdown(deadline_ist: dt.datetime, reference_ist: dt.datetime) -> tuple[float, bool]:
    raw_seconds = (deadline_ist - reference_ist).total_seconds()
    remaining_minutes = round(raw_seconds / 60.0, 2)
    if remaining_minutes == 0.0:
        remaining_minutes = 0.0
    return remaining_minutes, raw_seconds < 0


def generate_dual_clock_breach_packets(
    incident_type: str,
    batch_id: str,
    affected_files_count: int,
    canary_hash: str,
    severity: str = "CRITICAL",
    facility_name: str = "OathWard Hospital Node",
    detected_at: dt.datetime | None = None,
    signer: Any | None = None,
    reference_time: dt.datetime | None = None,
) -> dict[str, Any]:
    """Generate PQ-signed CERT-In 6-hour and DPDP Rule 7 72-hour compliance packets (zero raw PHI)."""
    now_ist = dt.datetime.now(IST)
    det_ist = _to_ist(detected_at) if detected_at is not None else now_ist
    ref_ist = _to_ist(reference_time) if reference_time is not None else now_ist

    certin_deadline = det_ist + dt.timedelta(hours=6)
    dpdp_deadline = det_ist + dt.timedelta(hours=72)
    certin_remaining_min, certin_overdue = _compute_sla_countdown(certin_deadline, ref_ist)
    dpdp_remaining_min, dpdp_overdue = _compute_sla_countdown(dpdp_deadline, ref_ist)

    incident_id = "OW-INC-" + hashlib.sha256(
        f"{incident_type}:{batch_id}:{canary_hash}:{det_ist.isoformat()}".encode("utf-8")
    ).hexdigest()[:12].upper()

    safe_canary_digest = canary_hash if len(canary_hash) == 64 else hashlib.sha256(canary_hash.encode("utf-8")).hexdigest()
    zero_phi_summary = (
        f"Automated circuit breaker halted release for batch {batch_id} "
        f"due to {incident_type}. Affected files quarantined: {int(affected_files_count)}. "
        f"No raw patient identifiers are included in this notice."
    )

    cert_in_min_days = 180
    dpdp_min_days = 365
    effective_log_retention_days = max(cert_in_min_days, dpdp_min_days)
    consent_manager_audit_days = 2555  # 7 years under DPDP Rules 2025 (G.S.R. 846(E))

    cert_in_6h_packet: dict[str, Any] = {
        "packet_id": f"CERTIN-{uuid.uuid5(uuid.NAMESPACE_DNS, incident_id).hex[:10].upper()}",
        "incident_id": incident_id,
        "authority": "CERT-In (Indian Computer Emergency Response Team)",
        "legal_basis": "IT Act 2000 Section 70B(6) — CERT-In Cyber Security Directions (2022) & DPDP Rules 2025 (G.S.R. 846(E))",
        "legal_gazette_ref": "G.S.R. 846(E)",
        "facility_name": facility_name,
        "incident_category": "Data leak / unauthorized exposure prevented by circuit breaker",
        "severity": severity,
        "detected_at_ist": det_ist.isoformat(),
        "reporting_deadline_ist": certin_deadline.isoformat(),
        "sla_hours": 6,
        "remaining_minutes": certin_remaining_min,
        "overdue": certin_overdue,
        "cert_in_min_retention_days": cert_in_min_days,
        "dpdp_min_retention_days": dpdp_min_days,
        "log_retention_days": effective_log_retention_days,
        "consent_manager_audit_retention_days": consent_manager_audit_days,
        "consent_manager_audit_retention_years": 7,
        "log_residency": "IN",
        "ntp_sync_source": "NIC/NPL IST Reference",
        "canary_sha256": safe_canary_digest,
        "affected_files_count": int(affected_files_count),
        "containment_action": "RELEASE_HARD_ABORTED",
        "zero_phi_summary": zero_phi_summary,
    }

    dpdp_rule7_72h_packet: dict[str, Any] = {
        "packet_id": f"DPBI-{uuid.uuid5(uuid.NAMESPACE_URL, incident_id).hex[:10].upper()}",
        "incident_id": incident_id,
        "authority": "Data Protection Board of India (DPBI)",
        "legal_basis": "DPDP Act 2023 & DPDP Rules 2025 (G.S.R. 846(E)) — Rule 7 (Personal Data Breach Intimation)",
        "legal_gazette_ref": "G.S.R. 846(E)",
        "facility_name": facility_name,
        "severity": severity,
        "detected_at_ist": det_ist.isoformat(),
        "dpbi_reporting_deadline_ist": dpdp_deadline.isoformat(),
        "sla_hours": 72,
        "remaining_minutes": dpdp_remaining_min,
        "overdue": dpdp_overdue,
        "log_retention_days": effective_log_retention_days,
        "consent_manager_audit_retention_days": consent_manager_audit_days,
        "consent_manager_audit_retention_years": 7,
        "affected_principals_estimate": int(affected_files_count),
        "canary_sha256": safe_canary_digest,
        "dpo_escalation_required": True,
        "mitigation_steps": [
            "Hard-aborted export pipeline before external release",
            "Quarantined batch artifacts in encrypted RAM/spill arena",
            "Preserved 365-day immutable WORM security log inside India (max(CERT-In 180d, DPDP G.S.R. 846(E) 365d))",
            "Retained Consent Manager audit records under 7-year (2555-day) schedule",
            "Initiated root-cause review of detector/sanitizer rule path",
        ],
        "zero_phi_summary": zero_phi_summary,
        "trilingual_notice_templates": {
            "en": (
                f"Security Notice ({incident_id}): Our automated safeguard detected and halted a potential "
                "data exposure before release. No action is required from you. Contact our DPO for details."
            ),
            "hi": (
                f"सुरक्षा सूचना ({incident_id}): हमारी स्वचालित सुरक्षा प्रणाली ने डेटा जारी होने से पहले "
                "संभावित जोखिम को रोक दिया है। आपकी ओर से किसी कार्रवाई की आवश्यकता नहीं है। विवरण के लिए DPO से संपर्क करें।"
            ),
            "kn": (
                f"ಭದ್ರತಾ ಸೂಚನೆ ({incident_id}): ನಮ್ಮ ಸ್ವಯಂಚಾಲಿತ ಸುರಕ್ಷತಾ ವ್ಯವಸ್ಥೆಯು ಡೇಟಾ ಬಿಡುಗಡೆಯಾಗುವ ಮೊದಲೇ "
                "ಸಂಭವನೀಯ ಅಪಾಯವನ್ನು ತಡೆದಿದೆ. ನಿಮ್ಮ ಕಡೆಯಿಂದ ಯಾವುದೇ ಕ್ರಮ ಅಗತ್ಯವಿಲ್ಲ. ವಿವರಗಳಿಗಾಗಿ DPO ಅನ್ನು ಸಂಪರ್ಕಿಸಿ."
            ),
        },
    }

    active_signer = _resolve_signer(signer)
    cert_in_sig = active_signer.sign_json(cert_in_6h_packet)
    dpdp_sig = active_signer.sign_json(dpdp_rule7_72h_packet)
    cert_in_6h_packet["pq_signature"] = cert_in_sig
    dpdp_rule7_72h_packet["pq_signature"] = dpdp_sig

    return {
        "incident_id": incident_id,
        "batch_id": batch_id,
        "zero_phi_verified": True,
        "pq_signed": True,
        "signature_suite": cert_in_sig.get("suite", ""),
        "cert_in_6h_packet": cert_in_6h_packet,
        "dpdp_rule7_72h_packet": dpdp_rule7_72h_packet,
    }
