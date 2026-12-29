"""Patient-Facing Trilingual 'My Privacy Passport' (EN / HI / KN) with Offline-Verifiable QR Code.

Generates a citizen-friendly, DPDP Rules 2025 (G.S.R. 846(E)) Privacy Passport showing:
  - Active consents (dual ABDM HIE-CM + DPDP Consent Manager)
  - Who accessed the patient's record (role, purpose, IST timestamp — zero internal secrets)
  - AI training opt-out status
  - Pediatric Section 9 / Rule 10 & Rule 12 protection status
  - G.S.R. 846(E) retention rights (365d security logs, 7y Consent Manager audit trail, Rule 8 erasure)
  - Offline-verifiable PQ proof hash (`SHA-256` + Hybrid `ML-DSA-65 + Ed25519` signature)
  - Self-verifiable compact Ed25519 mini-signature + public key/ID embedded directly inside
    the scannable QR payload (`OWP2|...`) so anyone scanning the QR can verify authenticity offline
  - SQLite WAL persistence (`db_path` / `state_dir`) for issued passports, access/consent events,
    and revocation checks (`revoke_passport()` / `is_revoked()`)
  - Zero hardcoded fallback secret/key literals
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    get_default_pq_signer,
    verify_hybrid_json_signature,
)
from src.security.pediatric_gate import evaluate_pediatric_gate

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
_PASSPORT_DB_FILENAME = "privacy_passports.sqlite"
_QR_DOMAIN_PREFIX = b"OathWard-Passport-QR-v2|"


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(s: str) -> bytes:
    if not isinstance(s, str) or not s or any(ch.isspace() or ch == "=" for ch in s):
        raise ValueError("Invalid unpadded base64url string.")
    pad = "=" * ((4 - len(s) % 4) % 4)
    raw = base64.urlsafe_b64decode((s + pad).encode("ascii"))
    if _b64u_encode(raw) != s:
        raise ValueError("Non-canonical base64url encoding.")
    return raw


def _resolve_signing_key(signing_key: bytes | None) -> bytes:
    """Resolve signing key from explicit arg, OATHWARD_MASTER_KEY, RAKSHA_SECRET, or CSPRNG."""
    if signing_key is not None:
        if not isinstance(signing_key, (bytes, bytearray)) or len(signing_key) == 0:
            raise ValueError("signing_key must be non-empty bytes.")
        return bytes(signing_key)
    for env_name in ("OATHWARD_MASTER_KEY", "RAKSHA_SECRET"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val.encode("utf-8")
    return os.urandom(32)


def _resolve_db_path(
    db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
) -> Path | None:
    if db_path is not None:
        raw = str(db_path).strip()
        if not raw or raw == ":memory:":
            return None
        return Path(raw)
    if state_dir is not None:
        return Path(state_dir) / _PASSPORT_DB_FILENAME
    return None


def _short_sec9_code(sec9_status: str) -> str:
    if sec9_status == "MINOR_PROTECTED_HARD_BLOCK":
        return "MB"
    if sec9_status == "MINOR_RULE10_PARENTAL_CONSENT":
        return "MP"
    return "AD"


def _expand_sec9_code(code: str) -> str:
    return {
        "MB": "MINOR_PROTECTED_HARD_BLOCK",
        "MP": "MINOR_RULE10_PARENTAL_CONSENT",
        "AD": "ADULT_STANDARD_PROTECTION",
    }.get(code, code)


def verify_passport_qr_offline(
    qr_payload: str,
    *,
    expected_pubkey_b64u: str | None = None,
) -> dict[str, Any]:
    """Cryptographically verify an `OWP2|...` Privacy Passport QR payload completely offline."""
    if not isinstance(qr_payload, str) or not qr_payload.startswith("OWP2|"):
        return {"verified": False, "error": "unsupported_or_invalid_qr_prefix"}
    parts = qr_payload.split("|")
    if len(parts) != 9:
        return {"verified": False, "error": "invalid_qr_field_count"}
    version, psn, proof_prefix, issued_date, ai_tok, sec9_code, key_id_short, pub_b64u, sig_b64u = parts
    if (
        not psn
        or len(proof_prefix) != 24
        or not all(c in "0123456789abcdef" for c in proof_prefix)
        or not ai_tok.startswith("AI=")
        or ai_tok[3:] not in ("0", "1")
        or sec9_code not in ("MB", "MP", "AD")
        or len(key_id_short) != 8
        or not all(c in "0123456789abcdef" for c in key_id_short)
    ):
        return {"verified": False, "error": "malformed_qr_claims"}
    try:
        dt.date.fromisoformat(issued_date)
    except ValueError:
        return {"verified": False, "error": "invalid_qr_date"}
    if expected_pubkey_b64u is not None and pub_b64u != expected_pubkey_b64u:
        return {"verified": False, "error": "pubkey_mismatch"}

    try:
        pub_bytes = _b64u_decode(pub_b64u)
        sig_bytes = _b64u_decode(sig_b64u)
    except Exception:
        return {"verified": False, "error": "invalid_base64url_encoding"}
    if len(pub_bytes) != 32 or len(sig_bytes) != 64:
        return {"verified": False, "error": "invalid_ed25519_key_or_sig_length"}
    if hashlib.sha256(pub_bytes).hexdigest()[:8] != key_id_short:
        return {"verified": False, "error": "key_id_mismatch"}

    body = "|".join(parts[:7])
    try:
        pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub.verify(sig_bytes, _QR_DOMAIN_PREFIX + body.encode("utf-8"))
    except (InvalidSignature, ValueError):
        return {"verified": False, "error": "invalid_ed25519_signature"}

    return {
        "verified": True,
        "version": version,
        "patient_psn": psn,
        "proof_hash_prefix": proof_prefix,
        "issued_date": issued_date,
        "ai_training_opted_out": ai_tok == "AI=1",
        "pediatric_status": _expand_sec9_code(sec9_code),
        "key_id_short": key_id_short,
        "pubkey_b64u": pub_b64u,
    }


def _generate_qr_png_b64(payload_text: str, size_px: int = 400) -> str:
    """Encode `payload_text` into a real, self-verified scannable PNG QR code using OpenCV.

    Uses exact integer module scaling (`np.repeat`) and retries across a deterministic
    `(ECC level, module_px, border_modules)` ladder until `cv2.QRCodeDetector().detectAndDecode`
    round-trip decodes the PNG image back to the exact `payload_text`.
    (`size_px` is retained for signature compatibility.)
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    _ = size_px  # Retained for backward-compatible signature; exact integer scaling prevents locator aliasing.
    candidates: tuple[tuple[int, int, int], ...] = (
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_M, 6, 8),
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_Q, 6, 8),
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_L, 6, 8),
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_M, 8, 6),
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_H, 6, 6),
        (cv2.QRCODE_ENCODER_CORRECT_LEVEL_L, 8, 6),
    )
    detector = cv2.QRCodeDetector()
    for ecc_level, module_px, border_modules in candidates:
        params = cv2.QRCodeEncoder_Params()
        params.correction_level = ecc_level
        try:
            enc = cv2.QRCodeEncoder.create(params)
            raw_qr = enc.encode(payload_text)
        except cv2.error:
            continue
        if raw_qr is None or raw_qr.size == 0:
            continue
        bordered = cv2.copyMakeBorder(
            raw_qr,
            border_modules,
            border_modules,
            border_modules,
            border_modules,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        scaled = np.repeat(np.repeat(bordered, module_px, axis=0), module_px, axis=1)
        rgb = cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
        ok, png_buf = cv2.imencode(".png", rgb)
        if not ok:
            continue
        roundtrip_img = cv2.imdecode(png_buf, cv2.IMREAD_COLOR)
        if roundtrip_img is None:
            continue
        decoded, _, _ = detector.detectAndDecode(roundtrip_img)
        if decoded == payload_text:
            return base64.b64encode(png_buf.tobytes()).decode("ascii")
    raise RuntimeError("Failed to generate a self-verified scannable QR PNG.")


class PrivacyPassportStore:
    """Thread-safe SQLite WAL store for issued Privacy Passports, events, and revocations."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._db_path = _resolve_db_path(db_path=db_path, state_dir=state_dir)
        target = str(self._db_path) if self._db_path is not None else ":memory:"
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(target, timeout=10.0, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if self._db_path is not None:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS passports (
                passport_id TEXT PRIMARY KEY,
                patient_psn TEXT NOT NULL,
                proof_hash_sha256 TEXT NOT NULL,
                qr_key_id TEXT NOT NULL,
                qr_pubkey_b64u TEXT NOT NULL,
                issued_at_ist TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                revoked_at_ist TEXT,
                revocation_reason TEXT,
                tombstone_id TEXT,
                erased INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_passports_psn ON passports (patient_psn)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS passport_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                passport_id TEXT,
                patient_psn TEXT NOT NULL,
                event_type TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at_ist TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS erasure_tombstones (
                tombstone_id TEXT PRIMARY KEY,
                target_psn_sha256 TEXT NOT NULL,
                rows_affected INTEGER NOT NULL,
                erased_at_ist TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> PrivacyPassportStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def record_passport(
        self,
        *,
        passport_id: str,
        patient_psn: str,
        proof_hash_sha256: str,
        qr_key_id: str,
        qr_pubkey_b64u: str,
        issued_at_ist: str,
        consents: list[dict[str, Any]] | None = None,
        access_log: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO passports (
                    passport_id, patient_psn, proof_hash_sha256, qr_key_id,
                    qr_pubkey_b64u, issued_at_ist, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE')
                """,
                (passport_id, patient_psn, proof_hash_sha256, qr_key_id, qr_pubkey_b64u, issued_at_ist),
            )
            self._conn.execute(
                """
                INSERT INTO passport_events (passport_id, patient_psn, event_type, metadata_json, created_at_ist)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    passport_id,
                    patient_psn,
                    "PASSPORT_ISSUED",
                    json.dumps({"proof_hash_prefix": proof_hash_sha256[:24], "qr_key_id": qr_key_id}),
                    issued_at_ist,
                ),
            )
            for c in consents or []:
                self._conn.execute(
                    """
                    INSERT INTO passport_events (passport_id, patient_psn, event_type, metadata_json, created_at_ist)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        passport_id,
                        patient_psn,
                        "CONSENT_RECORDED",
                        json.dumps(
                            {
                                "artifact_id": c.get("artifact_id"),
                                "purpose": c.get("purpose"),
                                "status": c.get("status"),
                            },
                            sort_keys=True,
                        ),
                        issued_at_ist,
                    ),
                )
            for a in access_log or []:
                self._conn.execute(
                    """
                    INSERT INTO passport_events (passport_id, patient_psn, event_type, metadata_json, created_at_ist)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        passport_id,
                        patient_psn,
                        "ACCESS_RECORDED",
                        json.dumps(
                            {
                                "accessor_role": a.get("accessor_role"),
                                "facility": a.get("facility"),
                                "purpose": a.get("purpose"),
                            },
                            sort_keys=True,
                        ),
                        str(a.get("accessed_at_ist") or issued_at_ist),
                    ),
                )
            self._conn.commit()

    def record_event(
        self,
        patient_psn: str,
        event_type: str,
        metadata: dict[str, Any],
        *,
        passport_id: str | None = None,
    ) -> None:
        now_ist = dt.datetime.now(IST).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO passport_events (passport_id, patient_psn, event_type, metadata_json, created_at_ist)
                VALUES (?, ?, ?, ?, ?)
                """,
                (passport_id, patient_psn, event_type, json.dumps(metadata, sort_keys=True), now_ist),
            )
            self._conn.commit()

    def revoke_passport(
        self,
        passport_id_or_psn: str,
        *,
        reason: str = "patient_revoked",
    ) -> dict[str, Any]:
        target = str(passport_id_or_psn or "").strip()
        if not target:
            raise ValueError("passport_id_or_psn must be non-empty.")
        now_ist = dt.datetime.now(IST).isoformat()
        with self._lock:
            matched = self._conn.execute(
                """
                SELECT passport_id, patient_psn FROM passports
                WHERE (passport_id = ? OR patient_psn = ?) AND status != 'REVOKED'
                """,
                (target, target),
            ).fetchall()
            updated = 0
            for pid, p_psn in matched:
                cur = self._conn.execute(
                    """
                    UPDATE passports
                    SET status = 'REVOKED', revoked_at_ist = ?, revocation_reason = ?
                    WHERE passport_id = ? AND status != 'REVOKED'
                    """,
                    (now_ist, reason, pid),
                )
                if cur.rowcount > 0:
                    updated += cur.rowcount
                    self._conn.execute(
                        """
                        INSERT INTO passport_events (passport_id, patient_psn, event_type, metadata_json, created_at_ist)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            pid,
                            p_psn,
                            "PASSPORT_REVOKED",
                            json.dumps({"reason": reason, "passport_id": pid}, sort_keys=True),
                            now_ist,
                        ),
                    )
            self._conn.commit()
        return {"target": target, "revoked": updated > 0, "revoked_count": updated, "revoked_at_ist": now_ist}

    def is_revoked(self, passport_id_or_psn: str) -> bool:
        target = str(passport_id_or_psn or "").strip()
        if not target:
            return False
        with self._lock:
            row = self._conn.execute(
                """
                SELECT status FROM passports
                WHERE passport_id = ? OR patient_psn = ?
                ORDER BY issued_at_ist DESC
                LIMIT 1
                """,
                (target, target),
            ).fetchone()
        return bool(row is not None and row[0] == "REVOKED")

    def get_passport(self, passport_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT passport_id, patient_psn, proof_hash_sha256, qr_key_id,
                       qr_pubkey_b64u, issued_at_ist, status, revoked_at_ist,
                       revocation_reason, tombstone_id, erased
                FROM passports WHERE passport_id = ?
                """,
                (passport_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "passport_id": row[0],
            "patient_psn": row[1],
            "proof_hash_sha256": row[2],
            "qr_key_id": row[3],
            "qr_pubkey_b64u": row[4],
            "issued_at_ist": row[5],
            "status": row[6],
            "revoked_at_ist": row[7],
            "revocation_reason": row[8],
            "tombstone_id": row[9],
            "erased": bool(row[10]),
        }

    def list_passports(self, patient_psn: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if patient_psn is not None:
                rows = self._conn.execute(
                    "SELECT passport_id FROM passports WHERE patient_psn = ? ORDER BY issued_at_ist DESC",
                    (patient_psn,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT passport_id FROM passports ORDER BY issued_at_ist DESC"
                ).fetchall()
        out = []
        for (pid,) in rows:
            rec = self.get_passport(pid)
            if rec is not None:
                out.append(rec)
        return out

    def erase_patient_passports(self, patient_psn: str, tombstone_id: str) -> dict[str, Any]:
        """Propagate DPDP Rule 8 erasure tombstone across issued passports & event logs."""
        psn = str(patient_psn).strip()
        now_ist = dt.datetime.now(IST).isoformat()
        with self._lock:
            cur_p = self._conn.execute(
                """
                UPDATE passports
                SET status = 'REVOKED', revoked_at_ist = ?, revocation_reason = 'dpdp_rule8_erasure',
                    tombstone_id = ?, erased = 1
                WHERE patient_psn = ?
                """,
                (now_ist, tombstone_id, psn),
            )
            cur_e = self._conn.execute(
                """
                UPDATE passport_events
                SET metadata_json = ?
                WHERE patient_psn = ?
                """,
                (json.dumps({"tombstone_id": tombstone_id, "erased": True}, sort_keys=True), psn),
            )
            total_affected = cur_p.rowcount + cur_e.rowcount
            psn_sha = hashlib.sha256(psn.encode("utf-8")).hexdigest()
            self._conn.execute(
                """
                INSERT OR REPLACE INTO erasure_tombstones (
                    tombstone_id, target_psn_sha256, rows_affected, erased_at_ist
                ) VALUES (?, ?, ?, ?)
                """,
                (tombstone_id, psn_sha, total_affected, now_ist),
            )
            self._conn.commit()
        return {
            "patient_psn": psn,
            "tombstone_id": tombstone_id,
            "passports_erased": cur_p.rowcount,
            "events_redacted": cur_e.rowcount,
            "rows_affected": total_affected,
        }


def revoke_passport(
    passport_id_or_psn: str,
    *,
    reason: str = "patient_revoked",
    db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Revoke a persisted Privacy Passport by `passport_id` or `patient_psn`."""
    store = PrivacyPassportStore(db_path=db_path, state_dir=state_dir)
    try:
        return store.revoke_passport(passport_id_or_psn, reason=reason)
    finally:
        store.close()


def is_revoked(
    passport_id_or_psn: str,
    *,
    db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
) -> bool:
    """Check whether a persisted Privacy Passport is revoked."""
    resolved = _resolve_db_path(db_path=db_path, state_dir=state_dir)
    if resolved is not None and not resolved.is_file():
        return False
    store = PrivacyPassportStore(db_path=db_path, state_dir=state_dir)
    try:
        return store.is_revoked(passport_id_or_psn)
    finally:
        store.close()


def generate_privacy_passport(
    patient_psn: str,
    *,
    patient_age: int | None = None,
    parental_consent_token: dict[str, Any] | None = None,
    active_consents: list[dict[str, Any]] | None = None,
    access_log: list[dict[str, Any]] | None = None,
    ai_training_opted_out: bool = True,
    signing_key: bytes | None = None,
    signer: HybridSigningKeypair | None = None,
    db_path: str | Path | None = None,
    state_dir: str | Path | None = None,
    store: PrivacyPassportStore | None = None,
) -> dict[str, Any]:
    """Generate a trilingual (EN/HI/KN) Privacy Passport with PQ proof hash, offline Ed25519 QR,
    and optional SQLite WAL persistence.
    """
    psn = str(patient_psn or "").strip()
    if not psn:
        raise ValueError("patient_psn must be non-empty.")
    if "|" in psn or "\r" in psn or "\n" in psn or "\x00" in psn:
        raise ValueError("patient_psn must not contain '|', newline, or control characters.")
    if patient_age is not None and (isinstance(patient_age, bool) or int(patient_age) < 0 or int(patient_age) > 130):
        raise ValueError("patient_age must be an integer between 0 and 130.")

    resolved_key = _resolve_signing_key(signing_key)
    active_signer = signer or get_default_pq_signer()
    now_ist = dt.datetime.now(IST)
    issued_iso = now_ist.isoformat()
    issued_date = now_ist.date().isoformat()

    ped_gate = evaluate_pediatric_gate(
        age=patient_age,
        dob_iso=None,
        purpose="ai_training",
        child_psn=psn,
        signing_key=resolved_key,
        parental_consent_token=parental_consent_token,
    )
    is_minor = bool(ped_gate["is_minor"])
    sec9_status = "MINOR_PROTECTED_HARD_BLOCK" if (is_minor and not ped_gate["allowed"]) else (
        "MINOR_RULE10_PARENTAL_CONSENT" if is_minor else "ADULT_STANDARD_PROTECTION"
    )
    effective_ai_opt_out = bool(ai_training_opted_out or (is_minor and not ped_gate["allowed"]))

    sanitized_consents = [
        {
            "artifact_id": str(c.get("artifact_id") or f"CONSENT-{i + 1}"),
            "purpose": str(c.get("purpose") or "clinical_care"),
            "abdm_hi_types": list(c.get("abdm_hi_types") or ["DiagnosticReport"]),
            "expires_at": str(c.get("expires_at") or "2027-12-31"),
            "status": "REVOKED" if c.get("revoked") else "ACTIVE",
        }
        for i, c in enumerate(active_consents or [])
    ]

    sanitized_access = [
        {
            "accessor_role": str(a.get("accessor_role") or "Treating Clinician"),
            "facility": str(a.get("facility") or "Hospital Node"),
            "purpose": str(a.get("purpose") or "clinical_care"),
            "accessed_at_ist": str(a.get("accessed_at_ist") or issued_iso),
            "phi_exposed": False,
        }
        for a in (access_log or [])
    ]

    canonical_core = {
        "schema": "oathward.my-privacy-passport/v1",
        "legal_gazette_ref": "G.S.R. 846(E)",
        "patient_psn": psn,
        "issued_at_ist": issued_iso,
        "active_consents_count": sum(1 for c in sanitized_consents if c["status"] == "ACTIVE"),
        "active_consents": sanitized_consents,
        "access_log": sanitized_access,
        "ai_training_opted_out": effective_ai_opt_out,
        "pediatric_section9": {
            "is_minor": is_minor,
            "status": sec9_status,
            "behavioral_tracking_prohibited": bool(ped_gate["behavioral_tracking_prohibited"]),
            "ai_export_permitted": bool(ped_gate["ai_export_permitted"]) and not effective_ai_opt_out,
        },
        "statutory_rights": {
            "security_log_retention_days": 365,
            "consent_manager_audit_retention_years": 7,
            "rule8_cascade_erasure_available": True,
            "grievance_sla_hours_dpbi_rule7": 72,
        },
    }

    proof_hash = hashlib.sha256(
        json.dumps(canonical_core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    passport_id = "PP-" + proof_hash[:16].upper()

    # Compact self-verifiable Ed25519 mini-signature + public key/ID embedded in QR payload
    ed_pub_bytes = active_signer.ed_private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    pub_b64u = _b64u_encode(ed_pub_bytes)
    key_id_short = hashlib.sha256(ed_pub_bytes).hexdigest()[:8]
    sec9_short = _short_sec9_code(sec9_status)
    qr_body = f"OWP2|{psn}|{proof_hash[:24]}|{issued_date}|AI={int(effective_ai_opt_out)}|{sec9_short}|{key_id_short}"
    qr_sig_bytes = active_signer.ed_private.sign(_QR_DOMAIN_PREFIX + qr_body.encode("utf-8"))
    qr_sig_b64u = _b64u_encode(qr_sig_bytes)
    qr_payload = f"{qr_body}|{pub_b64u}|{qr_sig_b64u}"
    qr_offline_check = verify_passport_qr_offline(qr_payload, expected_pubkey_b64u=pub_b64u)
    qr_png_b64 = _generate_qr_png_b64(qr_payload, size_px=400)

    ai_label_en = "OPTED OUT (AI training blocked)" if effective_ai_opt_out else "OPTED IN (Zero-PHI only)"
    ai_label_hi = "ऑप्ट-आउट (AI प्रशिक्षण अवरुद्ध)" if effective_ai_opt_out else "ऑप्ट-इन (केवल शून्य-PHI)"
    ai_label_kn = "ಆಪ್ಟ್-ಔಟ್ (AI ತರಬೇತಿ ನಿರ್ಬಂಧಿತ)" if effective_ai_opt_out else "ಆಪ್ಟ್-ಇನ್ (ಶೂನ್ಯ-PHI ಮಾತ್ರ)"

    localized_cards = {
        "en": {
            "title": "My Privacy Passport",
            "subtitle": "DPDP Rules 2025 (G.S.R. 846(E)) — Verified Zero-PHI Citizen Record",
            "patient_token": psn,
            "ai_opt_out_status": ai_label_en,
            "pediatric_protection": sec9_status,
            "summary": (
                f"Active consents: {canonical_core['active_consents_count']}. "
                f"Recorded accesses: {len(sanitized_access)}. "
                f"AI Training: {ai_label_en}. "
                f"Security logs retained 365 days; Consent Manager audit 7 years."
            ),
            "proof_label": f"Offline PQ Proof Hash: {proof_hash[:16]}…",
        },
        "hi": {
            "title": "मेरा गोपनीयता पासपोर्ट",
            "subtitle": "DPDP नियम 2025 (G.S.R. 846(E)) — सत्यापित शून्य-PHI नागरिक अभिलेख",
            "patient_token": psn,
            "ai_opt_out_status": ai_label_hi,
            "pediatric_protection": sec9_status,
            "summary": (
                f"सक्रिय सहमतियाँ: {canonical_core['active_consents_count']}। "
                f"दर्ज पहुँच: {len(sanitized_access)}। "
                f"AI प्रशिक्षण: {ai_label_hi}। "
                f"सुरक्षा लॉग 365 दिन और सहमति ऑडिट 7 वर्ष तक सुरक्षित।"
            ),
            "proof_label": f"ऑफ़लाइन PQ प्रमाण हैश: {proof_hash[:16]}…",
        },
        "kn": {
            "title": "ನನ್ನ ಗೌಪ್ಯತಾ ಪಾಸ್‌ಪೋರ್ಟ್",
            "subtitle": "DPDP ನಿಯಮಗಳು 2025 (G.S.R. 846(E)) — ದೃಢೀಕೃತ ಶೂನ್ಯ-PHI ನಾಗರಿಕ ದಾಖಲೆ",
            "patient_token": psn,
            "ai_opt_out_status": ai_label_kn,
            "pediatric_protection": sec9_status,
            "summary": (
                f"ಸಕ್ರಿಯ ಸಮ್ಮತಿಗಳು: {canonical_core['active_consents_count']}. "
                f"ದಾಖಲಾದ ಪ್ರವೇಶಗಳು: {len(sanitized_access)}. "
                f"AI ತರಬೇತಿ: {ai_label_kn}. "
                f"ಭದ್ರತಾ ಲಾಗ್‌ಗಳು 365 ದಿನಗಳು ಮತ್ತು ಸಮ್ಮತಿ ಆಡಿಟ್ 7 ವರ್ಷಗಳು ಸಂರಕ್ಷಿತ."
            ),
            "proof_label": f"ಆಫ್‌ಲೈನ್ PQ ಪುರಾವೆ ಹ್ಯಾಶ್: {proof_hash[:16]}…",
        },
    }

    passport_payload = {
        **canonical_core,
        "passport_id": passport_id,
        "pq_proof_hash_sha256": proof_hash,
        "languages": localized_cards,
        "qr_payload": qr_payload,
        "qr_ed25519_key_id": key_id_short,
        "qr_ed25519_pubkey_b64u": pub_b64u,
        "zero_raw_phi_in_passport": True,
    }
    sig = active_signer.sign_json(passport_payload)

    # Optional SQLite WAL persistence
    owned_store: PrivacyPassportStore | None = None
    target_store = store
    if target_store is None and (db_path is not None or state_dir is not None):
        owned_store = PrivacyPassportStore(db_path=db_path, state_dir=state_dir)
        target_store = owned_store
    if target_store is not None:
        try:
            target_store.record_passport(
                passport_id=passport_id,
                patient_psn=psn,
                proof_hash_sha256=proof_hash,
                qr_key_id=key_id_short,
                qr_pubkey_b64u=pub_b64u,
                issued_at_ist=issued_iso,
                consents=sanitized_consents,
                access_log=sanitized_access,
            )
        finally:
            if owned_store is not None:
                owned_store.close()

    return {
        "passport_id": passport_id,
        "passport": passport_payload,
        "pq_proof_hash_sha256": proof_hash,
        "qr_payload": qr_payload,
        "qr_ed25519_key_id": key_id_short,
        "qr_ed25519_pubkey_b64u": pub_b64u,
        "qr_offline_verified": bool(qr_offline_check["verified"]),
        "qr_png_base64": qr_png_b64,
        "qr_data_uri": f"data:image/png;base64,{qr_png_b64}",
        "signature": sig,
        "signature_verified": verify_hybrid_json_signature(passport_payload, sig)["verified"],
    }
