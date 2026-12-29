"""DPDP Act 2023 Section 9 + Rules 2025 Rule 10 & Rule 12 (Fourth Schedule) Pediatric Smart Gate.

Enforces India's exact statutory distinction for minors (age < 18):
- Clinical care / emergency processing is permitted under Rule 12 / Fourth Schedule healthcare exemption
  (with behavioral tracking prohibited).
- AI training, research, commercial, or secondary analytics require a valid HMAC-signed Rule 10
  verifiable parental/guardian consent token; otherwise export is hard-blocked.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import math
import re
from typing import Any

EXEMPT_CLINICAL_PURPOSES = frozenset({"clinical_care", "emergency"})
GATED_SECONDARY_PURPOSES = frozenset({"ai_training", "research", "commercial", "secondary_analytics"})
FAIL_CLOSED_UNKNOWN_AGE_PURPOSES = frozenset({"ai_training", "commercial"})

_AGE_BAND_RANGE_RE = re.compile(r"^(\d{1,3})\s*(?:[-–—]|to)\s*(\d{1,3})$", re.IGNORECASE)
_AGE_BAND_LT_RE = re.compile(r"^(<=?)\s*(\d{1,3})$")
_AGE_BAND_PLUS_RE = re.compile(r"^(\d{1,3})\s*\+$")
_FLOAT_AGE_RE = re.compile(r"^\d{1,3}\.\d+$")


class PediatricConsentViolation(PermissionError):
    """Raised when a minor's record is exported for a gated purpose without Rule 10 consent."""


def _canonical_token_payload(token_body: dict[str, Any]) -> bytes:
    return json.dumps(token_body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def mint_parental_consent_token(
    signing_key: bytes,
    child_psn: str,
    guardian_id_hash: str,
    purpose: str,
    expires_at_iso: str,
    issuer: str = "ABDM-DigiLocker-Rule10-Verifier",
) -> dict[str, Any]:
    """Create an HMAC-SHA256 signed Rule 10 verifiable parental consent artifact."""
    if not signing_key:
        raise ValueError("signing_key is required")
    body = {
        "schema": "dpdp-rule10-parental-consent/1",
        "child_psn": str(child_psn),
        "guardian_id_hash": str(guardian_id_hash),
        "purpose": str(purpose).strip().lower(),
        "expires_at_iso": str(expires_at_iso),
        "issuer": str(issuer),
        "adult_verification_method": "digilocker_or_verified_identity_token",
    }
    sig = hmac.new(signing_key, _canonical_token_payload(body), hashlib.sha256).hexdigest()
    return {**body, "signature": sig}


def verify_parental_consent_token(
    signing_key: bytes,
    token: dict[str, Any] | None,
    child_psn: str,
    purpose: str,
    now_utc: dt.datetime | None = None,
) -> tuple[bool, str]:
    """Verify signature, subject PSN, purpose binding, and expiry of a Rule 10 consent token."""
    if not isinstance(token, dict):
        return False, "missing_token"
    sig = token.get("signature")
    if not isinstance(sig, str) or not sig:
        return False, "missing_signature"
    body = {k: v for k, v in token.items() if k != "signature"}
    if body.get("schema") != "dpdp-rule10-parental-consent/1":
        return False, "invalid_schema"
    expected_sig = hmac.new(signing_key, _canonical_token_payload(body), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return False, "invalid_signature"
    if str(body.get("child_psn")) != str(child_psn):
        return False, "psn_mismatch"
    if str(body.get("purpose", "")).strip().lower() != str(purpose).strip().lower():
        return False, "purpose_mismatch"
    exp_raw = body.get("expires_at_iso")
    if not isinstance(exp_raw, str):
        return False, "missing_expiry"
    try:
        exp_dt = dt.datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return False, "invalid_expiry"
    cur = now_utc or dt.datetime.now(dt.timezone.utc)
    if cur.tzinfo is None:
        cur = cur.replace(tzinfo=dt.timezone.utc)
    if exp_dt <= cur:
        return False, "token_expired"
    return True, "valid"


def _compute_age(age: int | float | str | None, dob_iso: str | None, ref_date: dt.date | None = None) -> int | None:
    if isinstance(age, bool):
        age = None
    if isinstance(age, int):
        return int(age)
    if isinstance(age, float) and math.isfinite(age):
        return int(math.floor(age))
    if isinstance(age, str):
        s = age.strip()
        if s.isdigit():
            return int(s)
        if _FLOAT_AGE_RE.match(s):
            return int(math.floor(float(s)))
    if dob_iso:
        try:
            dob = dt.date.fromisoformat(dob_iso.strip()[:10])
            ref = ref_date or dt.date.today()
            return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))
        except ValueError:
            return None
    return None


def _parse_age_band(raw_band: str | None) -> tuple[bool, bool, str | None]:
    """Parse an age-band string into (is_minor_possible, overlaps_minor_and_adult, normalized_band)."""
    if not raw_band:
        return False, False, None
    s = raw_band.strip()
    m_range = _AGE_BAND_RANGE_RE.match(s)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        if lo <= hi:
            norm = f"{lo}-{hi}"
            if hi < 18:
                return True, False, norm
            if lo < 18 <= hi:
                # Overlapping band (e.g., "10-19"): conservatively treat as minor-possible.
                return True, True, norm
            return False, False, norm
    m_lt = _AGE_BAND_LT_RE.match(s)
    if m_lt:
        op = m_lt.group(1)
        bound = int(m_lt.group(2))
        is_strict_minor = bound <= 18 if op == "<" else bound < 18
        if is_strict_minor:
            return True, False, f"{op}{bound}"
        return True, True, f"{op}{bound}"
    m_plus = _AGE_BAND_PLUS_RE.match(s)
    if m_plus:
        bound = int(m_plus.group(1))
        if bound < 18:
            return True, True, f"{bound}+"
        return False, False, f"{bound}+"
    return False, False, None


def evaluate_pediatric_gate(
    age: int | float | str | None,
    dob_iso: str | None,
    purpose: str,
    child_psn: str,
    signing_key: bytes,
    parental_consent_token: dict[str, Any] | None = None,
    ref_date: dt.date | None = None,
    now_utc: dt.datetime | None = None,
    *,
    fail_closed_on_unknown_age: bool = True,
    age_band: str | None = None,
) -> dict[str, Any]:
    """Evaluate DPDP Section 9 pediatric processing legality for a record."""
    norm_purpose = str(purpose or "research").strip().lower()
    computed_age = _compute_age(age, dob_iso, ref_date=ref_date)

    raw_band = (
        age_band
        if age_band is not None
        else (age if isinstance(age, str) and not age.strip().isdigit() and not _FLOAT_AGE_RE.match(age.strip()) else None)
    )
    band_minor_possible, band_overlaps_minor, norm_band = _parse_age_band(raw_band)

    if computed_age is not None:
        # Exact age or valid DOB overrides a coarse overlapping age band (e.g., verified 19 in "10-19").
        is_minor = computed_age < 18
        is_unknown_age = False
        overlaps_minor = False
    elif norm_band is not None:
        is_minor = band_minor_possible
        is_unknown_age = False
        overlaps_minor = band_overlaps_minor
    else:
        is_minor = False
        is_unknown_age = True
        overlaps_minor = False

    if is_unknown_age and fail_closed_on_unknown_age and norm_purpose in FAIL_CLOSED_UNKNOWN_AGE_PURPOSES:
        return {
            "allowed": False,
            "is_minor": None,
            "computed_age": None,
            "purpose": norm_purpose,
            "action": "BLOCK_UNKNOWN_AGE_REVIEW",
            "legal_basis": "DPDP Act 2023 Section 9 / Rules 2025 Rule 10 (Fail-Closed Age Verification)",
            "behavioral_tracking_prohibited": True,
            "ai_export_permitted": False,
            "age_verification_required": True,
            "reason": "unknown_age_fail_closed",
        }

    if not is_minor:
        res: dict[str, Any] = {
            "allowed": True,
            "is_minor": False,
            "computed_age": computed_age,
            "purpose": norm_purpose,
            "action": "ALLOW",
            "legal_basis": "Standard DPDP Adult Processing",
            "behavioral_tracking_prohibited": False,
            "ai_export_permitted": True,
            "reason": "adult_or_age_unbounded",
        }
        if norm_band is not None:
            res["age_band"] = norm_band
        return res

    if norm_purpose in EXEMPT_CLINICAL_PURPOSES:
        res = {
            "allowed": True,
            "is_minor": True,
            "computed_age": computed_age,
            "purpose": norm_purpose,
            "action": "ALLOW_CLINICAL_ONLY",
            "legal_basis": "DPDP Rules 2025 Rule 12 / Fourth Schedule (Healthcare Exemption)",
            "behavioral_tracking_prohibited": True,
            "ai_export_permitted": False,
            "reason": "fourth_schedule_clinical_exemption",
        }
        if norm_band is not None:
            res["age_band"] = norm_band
            res["age_band_overlaps_minor"] = overlaps_minor
        return res

    ok, status = verify_parental_consent_token(
        signing_key, parental_consent_token, child_psn, norm_purpose, now_utc=now_utc
    )
    if ok:
        res = {
            "allowed": True,
            "is_minor": True,
            "computed_age": computed_age,
            "purpose": norm_purpose,
            "action": "ALLOW_WITH_RULE10_CONSENT",
            "legal_basis": "DPDP Act 2023 Section 9 + Rules 2025 Rule 10 (Verifiable Parental Consent)",
            "behavioral_tracking_prohibited": True,
            "ai_export_permitted": True,
            "reason": "valid_parental_consent_token",
        }
        if norm_band is not None:
            res["age_band"] = norm_band
            res["age_band_overlaps_minor"] = overlaps_minor
        return res

    res = {
        "allowed": False,
        "is_minor": True,
        "computed_age": computed_age,
        "purpose": norm_purpose,
        "action": "HARD_BLOCK",
        "legal_basis": "DPDP Act 2023 Section 9 / Rules 2025 Rule 10",
        "behavioral_tracking_prohibited": True,
        "ai_export_permitted": False,
        "reason": "pediatric_parental_consent_required",
        "token_status": status,
    }
    if norm_band is not None:
        res["age_band"] = norm_band
        res["age_band_overlaps_minor"] = overlaps_minor
    return res
