"""Signed Zero-PII IHIP / IDSP District Outbreak Alert Export (Layer 5 — Pillar #2).

Formats national-standard Integrated Health Information Platform (IHIP) / Integrated Disease
Surveillance Programme (IDSP) S/P/L-form district outbreak packets:
  - Dynamically scans emitted payloads for Indian PII patterns (Aadhaar, ABHA number/address,
    Indian mobile, email, PAN) — NEVER hardcodes `zero_raw_patient_pii: True`!
  - Dynamically reflects actual protocol flags (`vdaf_verified`, `dp_applied`, `dleq_verified`).
  - Signs packets with Hybrid Post-Quantum `ML-DSA-65 + Ed25519`.
  - Companion CSV and XML exporters matching IDSP S/P/L surveillance form structure.
  - Optional WORM ledger persistence hook (`worm_ledger`).
  - Printable, self-contained, XSS-escaped EN / HI / KN District Magistrate / IDSP HTML bulletin
    with optional embedded PQ verification QR (data URI via OpenCV/`qrcode` or inline SVG fallback,
    strictly zero external URLs).
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import html
import io
import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    get_default_pq_signer,
    verify_hybrid_json_signature,
)

logger = logging.getLogger(__name__)

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")

_VALID_IDSP_FORMS = {"S", "P", "L"}

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abha_address", re.compile(r"\b[A-Za-z0-9._-]+@(?:abdm|sbx|ndhm)\b", re.IGNORECASE)),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("abha_number", re.compile(r"(?<![0-9A-Za-z-])\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}(?![0-9A-Za-z-])")),
    ("aadhaar", re.compile(r"(?<![0-9A-Za-z-])[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?![0-9A-Za-z-])")),
    (
        "indian_mobile",
        re.compile(r"(?<![0-9A-Za-z])(?:\+91[\s-]?|0)?(?:[6-9]\d{9}|[6-9]\d{4}[\s-]\d{5}|[6-9]\d{2}[\s-]\d{3}[\s-]\d{4})(?![0-9A-Za-z])"),
    ),
    ("pan", re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")),
)

_BULLETIN_I18N: dict[str, dict[str, str]] = {
    "en": {
        "title": "IDSP / IHIP District Outbreak Surveillance Bulletin",
        "subtitle": "Office of the District Magistrate & District Surveillance Unit (MoHFW)",
        "alert_id": "Alert ID",
        "form_type": "IDSP Form",
        "generated_at": "Generated (IST)",
        "location": "Reporting Unit",
        "hospitals": "Contributing Hospitals",
        "signal_section": "Epidemiological Signal Summary",
        "syndrome": "Syndrome / ICD-10",
        "cases": "Aggregated Cases",
        "baseline": "Seasonal Baseline Expected",
        "alert_level": "Alert Level",
        "metrics": "Aberration Metrics",
        "privacy_section": "Privacy & Cryptographic Protocol Attestation",
        "pii_status": "Zero Raw Patient PII Verified",
        "pii_clean": "PASS — Zero PII Detected",
        "pii_flagged": "FAIL — Potential PII Detected",
        "protocol": "Active Protocols",
        "pq_section": "Post-Quantum Signature Verification",
        "qr_caption": "Offline PQ Verification Manifest",
        "yes": "YES",
        "no": "NO",
        "footer": "Self-contained printable bulletin · Zero external resources · DPDP Rules 2025 / G.S.R. 846(E)",
    },
    "hi": {
        "title": "आईडीएसपी / आईएचआईपी जिला प्रकोप निगरानी बुलेटिन",
        "subtitle": "जिला मजिस्ट्रेट एवं जिला निगरानी इकाई कार्यालय (स्वास्थ्य एवं परिवार कल्याण मंत्रालय)",
        "alert_id": "अलर्ट आईडी",
        "form_type": "आईडीएसपी प्रपत्र",
        "generated_at": "जारी समय (IST)",
        "location": "रिपोर्टिंग इकाई",
        "hospitals": "योगदान देने वाले अस्पताल",
        "signal_section": "महामारी विज्ञान संकेत सारांश",
        "syndrome": "लक्षण / ICD-10",
        "cases": "समेकित मामले",
        "baseline": "अपेक्षित मौसमी आधाररेखा",
        "alert_level": "चेतावनी स्तर",
        "metrics": "विचलन संकेतक",
        "privacy_section": "गोपनीयता एवं क्रिप्टोग्राफिक प्रोटोकॉल सत्यापन",
        "pii_status": "शून्य कच्चा रोगी PII सत्यापित",
        "pii_clean": "सफल — कोई PII नहीं मिला",
        "pii_flagged": "विफल — संभावित PII मिला",
        "protocol": "सक्रिय प्रोटोकॉल",
        "pq_section": "पोस्ट-क्वांटम डिजिटल हस्ताक्षर सत्यापन",
        "qr_caption": "ऑफ़लाइन PQ सत्यापन मैनिफ़ेस्ट",
        "yes": "हाँ",
        "no": "नहीं",
        "footer": "स्व-निहित मुद्रण योग्य बुलेटिन · कोई बाहरी संसाधन नहीं · DPDP नियम 2025 / G.S.R. 846(E)",
    },
    "kn": {
        "title": "ಐಡಿಎಸ್‌ಪಿ / ಐಎಚ್‌ಐಪಿ ಜಿಲ್ಲಾ ಸಾಂಕ್ರಾಮಿಕ ನಿಗಾ ಬುಲೆಟಿನ್",
        "subtitle": "ಜಿಲ್ಲಾಧಿಕಾರಿ ಮತ್ತು ಜಿಲ್ಲಾ ನಿಗಾ ಘಟಕದ ಕಚೇರಿ (ಆರೋಗ್ಯ ಮತ್ತು ಕುಟುಂಬ ಕಲ್ಯಾಣ ಸಚಿವಾಲಯ)",
        "alert_id": "ಎಚ್ಚರಿಕೆ ಐಡಿ",
        "form_type": "ಐಡಿಎಸ್‌ಪಿ ನಮೂನೆ",
        "generated_at": "ರಚಿಸಿದ ಸಮಯ (IST)",
        "location": "ವರದಿ ಘಟಕ",
        "hospitals": "ಭಾಗವಹಿಸಿದ ಆಸ್ಪತ್ರೆಗಳು",
        "signal_section": "ಸಾಂಕ್ರಾಮಿಕ ರೋಗಶಾಸ್ತ್ರೀಯ ಸಂಕೇತ ಸಾರಾಂಶ",
        "syndrome": "ಲಕ್ಷಣ / ICD-10",
        "cases": "ಸಮಗ್ರ ಪ್ರಕರಣಗಳು",
        "baseline": "ನಿರೀಕ್ಷಿತ ಋತುಮಾನದ ಮೂಲಮಟ್ಟ",
        "alert_level": "ಎಚ್ಚರಿಕೆ ಮಟ್ಟ",
        "metrics": "ವ್ಯತ್ಯಯ ಮಾಪಕಗಳು",
        "privacy_section": "ಗೌಪ್ಯತೆ ಮತ್ತು ಕ್ರಿಪ್ಟೋಗ್ರಾಫಿಕ್ ಪ್ರೋಟೋಕಾಲ್ ದೃಢೀಕರಣ",
        "pii_status": "ಶೂನ್ಯ ಕಚ್ಚಾ ರೋಗಿ PII ದೃಢೀಕರಣ",
        "pii_clean": "ಉತ್ತೀರ್ಣ — ಯಾವುದೇ PII ಪತ್ತೆಯಾಗಿಲ್ಲ",
        "pii_flagged": "ವಿಫಲ — ಸಂಭಾವ್ಯ PII ಪತ್ತೆಯಾಗಿದೆ",
        "protocol": "ಸಕ್ರಿಯ ಪ್ರೋಟೋಕಾಲ್‌ಗಳು",
        "pq_section": "ಪೋಸ್ಟ್-ಕ್ವಾಂಟಮ್ ಸಹಿ ದೃಢೀಕರಣ",
        "qr_caption": "ಆಫ್‌ಲೈನ್ PQ ದೃಢೀಕರಣ ಮ್ಯಾನಿಫೆಸ್ಟ್",
        "yes": "ಹೌದು",
        "no": "ಇಲ್ಲ",
        "footer": "ಸ್ವಯಂ-ಒಳಗೊಂಡ ಮುದ್ರಣೀಯ ಬುಲೆಟಿನ್ · ಬಾಹ್ಯ ಸಂಪನ್ಮೂಲಗಳಿಲ್ಲ · DPDP ನಿಯಮಗಳು 2025 / G.S.R. 846(E)",
    },
}


def _collect_strings(obj: Any, path: str = "$") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((path, obj))
    elif isinstance(obj, int) and not isinstance(obj, bool):
        out.append((path, str(obj)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            out.append((f"{path}.<key:{k_str}>", k_str))
            out.extend(_collect_strings(v, f"{path}.{k_str}"))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            out.extend(_collect_strings(item, f"{path}[{idx}]"))
    return out


def scan_payload_for_pii(payload: Any) -> dict[str, Any]:
    """Dynamically scan a JSON-like payload for Indian PII patterns (never returns raw matched secrets)."""
    findings: list[dict[str, str]] = []
    matched_types: set[str] = set()
    for path, text in _collect_strings(payload):
        if not text:
            continue
        for pii_type, pat in _PII_PATTERNS:
            if pat.search(text):
                # Avoid double-counting an ABHA address as generic email only if already flagged on same path
                if pii_type == "email" and any(f["path"] == path and f["type"] == "abha_address" for f in findings):
                    continue
                findings.append({"type": pii_type, "path": path})
                matched_types.add(pii_type)
    return {
        "clean": len(findings) == 0,
        "findings_count": len(findings),
        "finding_types": sorted(matched_types),
        "findings": findings,
        "patterns_checked": [name for name, _ in _PII_PATTERNS],
    }


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _csv_safe(value: Any) -> str:
    s = str(value)
    stripped = s.lstrip()
    if (s and s[0] in ("=", "+", "-", "@", "\t", "\r")) or (
        stripped and stripped[0] in ("=", "+", "-", "@")
    ):
        return "'" + s
    return s


def _normalize_form_type(form_type: str) -> str:
    ft = str(form_type or "P").strip().upper()
    if ft not in _VALID_IDSP_FORMS:
        raise ValueError(f"form_type must be one of {sorted(_VALID_IDSP_FORMS)} (got {form_type!r}).")
    return ft


def build_signed_ihip_idsp_alert(
    state: str,
    district: str,
    syndrome_or_icd10: str,
    dp_case_count: float,
    baseline_expected: float,
    aberration_summary: dict[str, Any],
    *,
    hospitals_contributing: int = 3,
    alert_level: str = "ORANGE_OUTBREAK_WATCH",
    form_type: str = "P",
    vdaf_verified: bool | None = None,
    dp_applied: bool | None = None,
    dleq_verified: bool | None = None,
    dp_epsilon: float | None = None,
    protocol_attestation: dict[str, Any] | None = None,
    worm_ledger: Any | None = None,
    strict_pii_reject: bool = False,
    signer: HybridSigningKeypair | None = None,
) -> dict[str, Any]:
    """Create and hybrid PQ-sign an IHIP/IDSP district outbreak alert with dynamic PII & protocol checks."""
    ft = _normalize_form_type(form_type)
    active_signer = signer or get_default_pq_signer()
    now_ist = dt.datetime.now(IST).isoformat()
    alert_id = "IHIP-IDSP-" + hashlib.sha256(
        f"{state}|{district}|{syndrome_or_icd10}|{ft}|{now_ist}".encode("utf-8")
    ).hexdigest()[:12].upper()

    summary = aberration_summary if isinstance(aberration_summary, dict) else {"value": aberration_summary}
    proto_extra = protocol_attestation if isinstance(protocol_attestation, dict) else {}

    # Derive protocol verification flags dynamically (NEVER assume/hardcode unverified claims!)
    actual_vdaf = (
        bool(vdaf_verified)
        if vdaf_verified is not None
        else bool(proto_extra.get("vdaf_verified", summary.get("vdaf_verified", False)))
    )
    actual_dleq = (
        bool(dleq_verified)
        if dleq_verified is not None
        else bool(proto_extra.get("dleq_verified", summary.get("dleq_verified", False)))
    )
    actual_eps = dp_epsilon if dp_epsilon is not None else proto_extra.get("dp_epsilon", summary.get("dp_epsilon"))
    actual_dp = (
        bool(dp_applied)
        if dp_applied is not None
        else bool(
            proto_extra.get("dp_applied")
            or summary.get("dp_applied")
            or (isinstance(actual_eps, (int, float)) and not isinstance(actual_eps, bool) and actual_eps > 0)
        )
    )

    proto_parts: list[str] = []
    if actual_vdaf:
        proto_parts.append("IETF-Prio3-VDAF+SNIP")
    if actual_dleq:
        proto_parts.append("ECDH-OPRF-PSI-CA+DLEQ")
    if actual_dp:
        proto_parts.append("DP")
    protocol_label = " + ".join(proto_parts) if proto_parts else "UNATTESTED_AGGREGATE"

    candidate_payload: dict[str, Any] = {
        "schema": "mohfw.ihip-idsp.district-outbreak-alert/v2",
        "form_type": ft,
        "alert_id": alert_id,
        "generated_at_ist": now_ist,
        "reporting_unit": {
            "state": state,
            "district": district,
            "country": "IN",
            "hospitals_contributing": int(hospitals_contributing),
        },
        "epidemiological_signal": {
            "syndrome_or_icd10": syndrome_or_icd10,
            "dp_aggregated_cases": round(float(dp_case_count), 2),
            "seasonal_baseline_expected": round(float(baseline_expected), 2),
            "alert_level": alert_level,
            "aberration_metrics": summary,
        },
    }

    # Dynamic PII scan across the actual emitted content (never hardcoded True!)
    pii_scan = scan_payload_for_pii(candidate_payload)
    if strict_pii_reject and not pii_scan["clean"]:
        raise ValueError(
            f"IHIP/IDSP export blocked: PII detected in payload ({pii_scan['finding_types']})."
        )

    payload = {
        **candidate_payload,
        "privacy_attestation": {
            "zero_raw_patient_pii": bool(pii_scan["clean"]),
            "pii_scan_passed": bool(pii_scan["clean"]),
            "pii_findings_count": int(pii_scan["findings_count"]),
            "pii_finding_types": pii_scan["finding_types"],
            "vdaf_verified": actual_vdaf,
            "dleq_verified": actual_dleq,
            "dp_applied": actual_dp,
            "dp_epsilon": float(actual_eps) if isinstance(actual_eps, (int, float)) and not isinstance(actual_eps, bool) else None,
            "aggregation_protocol": protocol_label,
            "residency": "IN",
        },
    }

    signature = active_signer.sign_json(payload)
    result: dict[str, Any] = {"payload": payload, "signature": signature}

    if worm_ledger is not None:
        worm_entry = worm_ledger.append(
            "IHIP_IDSP_ALERT_EXPORT",
            {
                "alert_id": alert_id,
                "form_type": ft,
                "state": state,
                "district": district,
                "alert_level": alert_level,
                "zero_raw_patient_pii": bool(pii_scan["clean"]),
                "pii_findings_count": int(pii_scan["findings_count"]),
                "vdaf_verified": actual_vdaf,
                "dleq_verified": actual_dleq,
                "dp_applied": actual_dp,
                "payload_sha256": _canonical_sha256(payload),
            },
        )
        result["worm_entry_hash"] = worm_entry.get("entry_hash")
        rec = worm_entry.get("record")
        result["worm_seq"] = rec.get("seq") if isinstance(rec, dict) else None

    return result


def verify_ihip_idsp_alert(signed_alert: dict[str, Any]) -> dict[str, Any]:
    sig_res = verify_hybrid_json_signature(signed_alert["payload"], signed_alert["signature"])
    payload = signed_alert["payload"]
    pii_scan = scan_payload_for_pii(payload)
    return {
        **sig_res,
        "pii_scan_clean": bool(pii_scan["clean"]),
        "pii_finding_types": pii_scan["finding_types"],
    }


def export_ihip_idsp_csv(signed_alert: dict[str, Any], *, form_type: str | None = None) -> str:
    """Export a signed IHIP/IDSP alert as an IDSP S/P/L-form CSV string (formula-injection safe)."""
    payload = signed_alert["payload"]
    sig = signed_alert.get("signature", {})
    unit = payload.get("reporting_unit", {})
    signal = payload.get("epidemiological_signal", {})
    priv = payload.get("privacy_attestation", {})
    ft = _normalize_form_type(form_type if form_type is not None else payload.get("form_type", "P"))

    columns = [
        "form_type",
        "alert_id",
        "generated_at_ist",
        "state",
        "district",
        "country",
        "hospitals_contributing",
        "syndrome_or_icd10",
        "dp_aggregated_cases",
        "seasonal_baseline_expected",
        "alert_level",
        "zero_raw_patient_pii",
        "pii_finding_types",
        "vdaf_verified",
        "dleq_verified",
        "dp_applied",
        "aggregation_protocol",
        "mldsa65_algorithm",
        "ed25519_algorithm",
        "payload_sha256",
    ]
    row = [
        ft,
        payload.get("alert_id", ""),
        payload.get("generated_at_ist", ""),
        unit.get("state", ""),
        unit.get("district", ""),
        unit.get("country", "IN"),
        unit.get("hospitals_contributing", ""),
        signal.get("syndrome_or_icd10", ""),
        signal.get("dp_aggregated_cases", ""),
        signal.get("seasonal_baseline_expected", ""),
        signal.get("alert_level", ""),
        priv.get("zero_raw_patient_pii", False),
        ";".join(priv.get("pii_finding_types", [])),
        priv.get("vdaf_verified", False),
        priv.get("dleq_verified", False),
        priv.get("dp_applied", False),
        priv.get("aggregation_protocol", ""),
        sig.get("mldsa65", {}).get("algorithm", sig.get("algorithm", "ML-DSA-65")),
        sig.get("ed25519", {}).get("algorithm", "Ed25519"),
        _canonical_sha256(payload),
    ]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    writer.writerow([_csv_safe(v) for v in row])
    return buf.getvalue()


def export_ihip_idsp_xml(signed_alert: dict[str, Any], *, form_type: str | None = None) -> str:
    """Export a signed IHIP/IDSP alert as an IDSP S/P/L-form XML document."""
    payload = signed_alert["payload"]
    sig = signed_alert.get("signature", {})
    unit = payload.get("reporting_unit", {})
    signal = payload.get("epidemiological_signal", {})
    priv = payload.get("privacy_attestation", {})
    ft = _normalize_form_type(form_type if form_type is not None else payload.get("form_type", "P"))

    root = ET.Element(
        "IDSPOutbreakAlert",
        {
            "formType": ft,
            "schema": str(payload.get("schema", "mohfw.ihip-idsp.district-outbreak-alert/v2")),
            "alertId": str(payload.get("alert_id", "")),
            "generatedAtIST": str(payload.get("generated_at_ist", "")),
        },
    )

    ru = ET.SubElement(root, "ReportingUnit")
    ET.SubElement(ru, "State").text = str(unit.get("state", ""))
    ET.SubElement(ru, "District").text = str(unit.get("district", ""))
    ET.SubElement(ru, "Country").text = str(unit.get("country", "IN"))
    ET.SubElement(ru, "HospitalsContributing").text = str(unit.get("hospitals_contributing", ""))

    es = ET.SubElement(root, "EpidemiologicalSignal")
    ET.SubElement(es, "SyndromeOrICD10").text = str(signal.get("syndrome_or_icd10", ""))
    ET.SubElement(es, "AggregatedCases").text = str(signal.get("dp_aggregated_cases", ""))
    ET.SubElement(es, "SeasonalBaselineExpected").text = str(signal.get("seasonal_baseline_expected", ""))
    ET.SubElement(es, "AlertLevel").text = str(signal.get("alert_level", ""))
    metrics_el = ET.SubElement(es, "AberrationMetrics")
    metrics = signal.get("aberration_metrics", {})
    if isinstance(metrics, dict):
        for mk, mv in sorted(metrics.items()):
            item = ET.SubElement(metrics_el, "Metric", {"name": str(mk)})
            item.text = json.dumps(mv, ensure_ascii=False) if isinstance(mv, (dict, list)) else str(mv)

    pa = ET.SubElement(root, "PrivacyAttestation")
    ET.SubElement(pa, "ZeroRawPatientPII").text = str(bool(priv.get("zero_raw_patient_pii", False))).lower()
    ET.SubElement(pa, "PIIFindingsCount").text = str(int(priv.get("pii_findings_count", 0)))
    ET.SubElement(pa, "VDAFVerified").text = str(bool(priv.get("vdaf_verified", False))).lower()
    ET.SubElement(pa, "DLEQVerified").text = str(bool(priv.get("dleq_verified", False))).lower()
    ET.SubElement(pa, "DPApplied").text = str(bool(priv.get("dp_applied", False))).lower()
    ET.SubElement(pa, "AggregationProtocol").text = str(priv.get("aggregation_protocol", ""))
    ET.SubElement(pa, "Residency").text = str(priv.get("residency", "IN"))

    pq = ET.SubElement(root, "PQSignature")
    ET.SubElement(pq, "PayloadSHA256").text = _canonical_sha256(payload)
    ET.SubElement(pq, "Scheme").text = "ML-DSA-65+Ed25519"
    ET.SubElement(pq, "SignatureJSON").text = json.dumps(sig, sort_keys=True, ensure_ascii=False)

    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def _build_qr_or_svg_markup(manifest_text: str) -> str:
    """Build an embedded data-URI QR image via local OpenCV/`qrcode`, else deterministic inline SVG."""
    # 1. Try existing OpenCV helper in src.governance.privacy_passport at crisp scan resolution
    try:
        from src.governance.privacy_passport import _generate_qr_png_b64  # noqa: PLC0415

        b64_png = _generate_qr_png_b64(manifest_text, size_px=400)
        return (
            f'<img class="qr" alt="PQ verification QR" width="160" height="160" '
            f'src="data:image/png;base64,{html.escape(b64_png, quote=True)}" />'
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("OpenCV QR generation unavailable; falling back: %s", exc)

    # 2. Try qrcode package if installed
    try:
        import qrcode  # type: ignore[import-not-found]  # noqa: PLC0415

        img = qrcode.make(manifest_text)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
        return (
            f'<img class="qr" alt="PQ verification QR" width="160" height="160" '
            f'src="data:image/png;base64,{html.escape(b64_png, quote=True)}" />'
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("qrcode PNG generation unavailable; falling back to inline SVG: %s", exc)

    # 3. Deterministic inline SVG verification matrix badge (zero external URLs)
    digest = hashlib.sha256(manifest_text.encode("utf-8")).digest()
    cells: list[str] = []
    size = 8
    cell = 16
    for r in range(size):
        for c in range(size):
            bit_idx = r * size + c
            byte = digest[bit_idx // 8]
            if (byte >> (bit_idx % 8)) & 1:
                cells.append(f'<rect x="{16 + c * cell}" y="{16 + r * cell}" width="{cell}" height="{cell}" fill="#0f172a"/>')
    return (
        '<svg class="qr" xmlns="http://www.w3.org/2000/svg" width="160" height="160" '
        'viewBox="0 0 160 160" role="img" aria-label="PQ verification digest matrix">'
        '<rect width="160" height="160" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
        + "".join(cells)
        + "</svg>"
    )


def render_idsp_html_bulletin(
    signed_alert: dict[str, Any],
    *,
    lang: str = "en",
    include_qr: bool = True,
) -> str:
    """Render a printable, self-contained, XSS-escaped EN/HI/KN District Magistrate / IDSP HTML bulletin."""
    lang_code = str(lang or "en").strip().lower()
    if lang_code not in _BULLETIN_I18N:
        raise ValueError(f"Unsupported lang {lang!r}; expected one of {sorted(_BULLETIN_I18N)}.")
    t = _BULLETIN_I18N[lang_code]

    payload = signed_alert["payload"]
    sig_check = verify_ihip_idsp_alert(signed_alert)
    unit = payload.get("reporting_unit", {})
    signal = payload.get("epidemiological_signal", {})
    priv = payload.get("privacy_attestation", {})
    payload_hash = _canonical_sha256(payload)

    esc = lambda v: html.escape(str(v), quote=True)  # noqa: E731
    yes_no = lambda b: t["yes"] if bool(b) else t["no"]  # noqa: E731

    pii_ok = bool(priv.get("zero_raw_patient_pii", False)) and bool(sig_check.get("pii_scan_clean", False))
    pii_badge_cls = "badge-ok" if pii_ok else "badge-fail"
    pii_badge_txt = t["pii_clean"] if pii_ok else t["pii_flagged"]

    metrics = signal.get("aberration_metrics", {})
    metrics_rows = ""
    if isinstance(metrics, dict) and metrics:
        rows = []
        for mk, mv in sorted(metrics.items()):
            mv_str = json.dumps(mv, ensure_ascii=False) if isinstance(mv, (dict, list)) else str(mv)
            rows.append(f"<tr><th>{esc(mk)}</th><td>{esc(mv_str)}</td></tr>")
        metrics_rows = "".join(rows)
    else:
        metrics_rows = "<tr><td colspan=\"2\">—</td></tr>"

    qr_block = ""
    if include_qr:
        manifest = json.dumps(
            {
                "alert_id": payload.get("alert_id", ""),
                "sha256": payload_hash,
                "verified": bool(sig_check.get("verified", False)),
                "mldsa65": bool(sig_check.get("mldsa65_verified", False)),
                "ed25519": bool(sig_check.get("ed25519_verified", False)),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        qr_svg_or_img = _build_qr_or_svg_markup(manifest)
        qr_block = (
            f'<div class="qr-box">{qr_svg_or_img}'
            f'<div class="qr-cap">{esc(t["qr_caption"])}</div>'
            f'<div class="mono">{esc(payload_hash[:24])}…</div></div>'
        )

    location_str = f"{unit.get('district', '')}, {unit.get('state', '')} ({unit.get('country', 'IN')})"

    return f"""<!DOCTYPE html>
<html lang="{esc(lang_code)}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc(t["title"])} — {esc(payload.get("alert_id", ""))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Noto Sans", "Noto Sans Devanagari", "Noto Sans Kannada", sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.45; }}
  .sheet {{ max-width: 820px; margin: 0 auto; background: #ffffff; border: 2px solid #0f172a; border-radius: 6px; padding: 24px 28px; }}
  header {{ border-bottom: 3px solid #0f172a; padding-bottom: 12px; margin-bottom: 18px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px 0; }}
  .subtitle {{ font-size: 13px; color: #334155; margin: 0; }}
  h2 {{ font-size: 15px; margin: 18px 0 8px 0; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; vertical-align: top; word-break: break-word; }}
  th {{ background: #f1f5f9; width: 38%; }}
  .badge-ok {{ display: inline-block; padding: 2px 8px; background: #dcfce7; color: #166534; border: 1px solid #166534; border-radius: 4px; font-weight: 600; }}
  .badge-fail {{ display: inline-block; padding: 2px 8px; background: #fee2e2; color: #991b1b; border: 1px solid #991b1b; border-radius: 4px; font-weight: 600; }}
  .flex {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
  .qr-box {{ text-align: center; border: 1px solid #cbd5e1; padding: 8px; border-radius: 4px; min-width: 176px; }}
  .qr-cap {{ font-size: 11px; color: #334155; margin-top: 4px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #475569; }}
  footer {{ margin-top: 18px; padding-top: 8px; border-top: 1px solid #cbd5e1; font-size: 11px; color: #475569; }}
  @media print {{ body {{ background: #ffffff; padding: 0; }} .sheet {{ border: 1px solid #0f172a; border-radius: 0; max-width: none; }} }}
</style>
</head>
<body>
<div class="sheet">
  <header>
    <h1>{esc(t["title"])}</h1>
    <p class="subtitle">{esc(t["subtitle"])}</p>
  </header>

  <table>
    <tr><th>{esc(t["alert_id"])}</th><td class="mono">{esc(payload.get("alert_id", ""))}</td></tr>
    <tr><th>{esc(t["form_type"])}</th><td>{esc(payload.get("form_type", "P"))}</td></tr>
    <tr><th>{esc(t["generated_at"])}</th><td>{esc(payload.get("generated_at_ist", ""))}</td></tr>
    <tr><th>{esc(t["location"])}</th><td>{esc(location_str)}</td></tr>
    <tr><th>{esc(t["hospitals"])}</th><td>{esc(unit.get("hospitals_contributing", ""))}</td></tr>
  </table>

  <h2>{esc(t["signal_section"])}</h2>
  <table>
    <tr><th>{esc(t["syndrome"])}</th><td>{esc(signal.get("syndrome_or_icd10", ""))}</td></tr>
    <tr><th>{esc(t["cases"])}</th><td>{esc(signal.get("dp_aggregated_cases", ""))}</td></tr>
    <tr><th>{esc(t["baseline"])}</th><td>{esc(signal.get("seasonal_baseline_expected", ""))}</td></tr>
    <tr><th>{esc(t["alert_level"])}</th><td><strong>{esc(signal.get("alert_level", ""))}</strong></td></tr>
  </table>

  <h2>{esc(t["metrics"])}</h2>
  <table>{metrics_rows}</table>

  <h2>{esc(t["privacy_section"])}</h2>
  <table>
    <tr><th>{esc(t["pii_status"])}</th><td><span class="{pii_badge_cls}">{esc(pii_badge_txt)}</span></td></tr>
    <tr><th>{esc(t["protocol"])}</th><td>{esc(priv.get("aggregation_protocol", "UNATTESTED_AGGREGATE"))}</td></tr>
    <tr><th>VDAF / DLEQ / DP</th><td>VDAF: {esc(yes_no(priv.get("vdaf_verified", False)))} · DLEQ: {esc(yes_no(priv.get("dleq_verified", False)))} · DP: {esc(yes_no(priv.get("dp_applied", False)))}</td></tr>
  </table>

  <h2>{esc(t["pq_section"])}</h2>
  <div class="flex">
    <table>
      <tr><th>ML-DSA-65 + Ed25519</th><td>{esc(yes_no(sig_check.get("verified", False)))} (ML-DSA-65: {esc(yes_no(sig_check.get("mldsa65_verified", False)))}, Ed25519: {esc(yes_no(sig_check.get("ed25519_verified", False)))})</td></tr>
      <tr><th>SHA-256</th><td class="mono">{esc(payload_hash)}</td></tr>
    </table>
    {qr_block}
  </div>

  <footer>{esc(t["footer"])}</footer>
</div>
</body>
</html>
"""
