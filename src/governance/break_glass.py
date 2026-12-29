"""Shamir 2-of-3 Post-Quantum Break-Glass Recall Vault (Layer 6).

Allows emergency single-patient clinical recall (e.g., incidental lethal finding / blood-bank
recall) ONLY when 2 of 3 independent hospital custodians (`CMO`, `DPO`, `Ethics_Board`)
co-authorize the unlock:
  - Real Shamir (2-of-3) Secret Sharing over 256-bit prime field GF(p), p = 2^256 - 189.
  - Per-patient scoped envelope: each patient's encrypted recall record is sealed under a
    PSN-derived key HKDF(master_secret, psn) AND wrapped in Hybrid PQ `ML-KEM-768 + X25519`.
  - Distinct Ed25519 custodian challenge-response signatures over `(request_id, psn,
    challenge_nonce, timestamp)` with nonce-replay and timestamp-skew rejection (prevents
    single-insider spoofing).
  - SQLite WAL persistence (`db_path` / `state_dir`) storing ONLY encrypted envelopes,
    encrypted shares, public keys, nonces, and zero-PHI audit logs (never raw plaintext MRN
    or unencrypted shares).
  - Append every unlock attempt (BOTH success AND denied) to supplied `worm_ledger` or
    optional `_GLOBAL_WORM` hook.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from src.governance.pq_crypto import (
    HybridKEMKeypair,
    HybridSigningKeypair,
    get_default_pq_signer,
    hybrid_kem_encrypt,
)
from src.security.taint import zeroize_bytearray

# 256-bit prime field for Shamir Secret Sharing: p = 2^256 - 189 (verified prime)
SHAMIR_P = (1 << 256) - 189
CUSTODIANS = ("CMO", "DPO", "Ethics_Board")
IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
DEFAULT_CHALLENGE_MAX_SKEW_SEC = 300.0
_BREAK_GLASS_DB_FILENAME = "break_glass_vault.sqlite"

_GLOBAL_WORM: Any | None = None


def set_global_worm_ledger(ledger: Any | None) -> None:
    """Register or clear the optional process-wide WORM audit ledger hook."""
    global _GLOBAL_WORM
    _GLOBAL_WORM = ledger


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
        return Path(state_dir) / _BREAK_GLASS_DB_FILENAME
    return None


def _challenge_canonical_bytes(
    request_id: str,
    psn: str,
    challenge_nonce: str,
    timestamp: str,
) -> bytes:
    payload = {
        "challenge_nonce": str(challenge_nonce),
        "psn": str(psn),
        "request_id": str(request_id),
        "timestamp": str(timestamp),
    }
    return b"OathWard-BreakGlass-Challenge-v1|" + json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sign_custodian_approval(
    private_key: ed25519.Ed25519PrivateKey,
    request_id: str,
    psn: str,
    challenge_nonce: str,
    timestamp: str,
) -> str:
    """Produce a base64 Ed25519 custodian approval signature over challenge-response fields."""
    msg = _challenge_canonical_bytes(request_id, psn, challenge_nonce, timestamp)
    return base64.b64encode(private_key.sign(msg)).decode("ascii")


def _verify_ed25519_sig(
    public_key: ed25519.Ed25519PublicKey,
    sig_b64: str,
    request_id: str,
    psn: str,
    challenge_nonce: str,
    timestamp: str,
) -> bool:
    if not isinstance(sig_b64, str) or not sig_b64.strip():
        return False
    try:
        raw_sig = base64.b64decode(sig_b64.strip(), validate=True)
        msg = _challenge_canonical_bytes(request_id, psn, challenge_nonce, timestamp)
        public_key.verify(raw_sig, msg)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def _parse_iso_utc(raw: str) -> dt.datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = dt.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def _ed_pub_to_b64(pub: ed25519.Ed25519PublicKey) -> str:
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return base64.b64encode(raw).decode("ascii")


def _ed_pub_from_b64(b64: str) -> ed25519.Ed25519PublicKey:
    return ed25519.Ed25519PublicKey.from_public_bytes(base64.b64decode(b64, validate=True))


def shamir_split_2_of_3(secret_bytes_32: bytes) -> list[dict[str, Any]]:
    """Split a 32-byte secret into 3 shares (threshold t=2) over GF(SHAMIR_P)."""
    if len(secret_bytes_32) != 32:
        raise ValueError("Secret must be exactly 32 bytes.")
    s = int.from_bytes(secret_bytes_32, "big")
    if s >= SHAMIR_P:
        raise ValueError("Secret integer must be strictly less than SHAMIR_P (2^256 - 189).")
    # Degree-1 polynomial f(x) = s + a1*x mod SHAMIR_P
    a1 = secrets.randbelow(SHAMIR_P - 1) + 1
    shares: list[dict[str, Any]] = []
    for idx, role in enumerate(CUSTODIANS, start=1):
        y = (s + a1 * idx) % SHAMIR_P
        shares.append({"x": idx, "custodian": role, "y_hex": f"{y:064x}"})
    return shares


def shamir_reconstruct_2_of_3(shares: list[dict[str, Any]]) -> bytes:
    """Lagrange interpolation at x=0 over GF(SHAMIR_P) from any 2 distinct custodian shares."""
    if len(shares) < 2:
        raise ValueError("At least 2 custodian shares are required for 2-of-3 quorum unlock.")
    pts = [(int(sh["x"]), int(sh["y_hex"], 16)) for sh in shares[:2]]
    if pts[0][0] == pts[1][0]:
        raise ValueError("Duplicate custodian shares cannot form a quorum.")

    x0, y0 = pts[0]
    x1, y1 = pts[1]
    l0 = ((-x1) * pow((x0 - x1) % SHAMIR_P, -1, SHAMIR_P)) % SHAMIR_P
    l1 = ((-x0) * pow((x1 - x0) % SHAMIR_P, -1, SHAMIR_P)) % SHAMIR_P
    secret_int = (y0 * l0 + y1 * l1) % SHAMIR_P
    return secret_int.to_bytes(32, "big")


class PQBreakGlassVault:
    """Single-patient scoped Shamir 2-of-3 + Hybrid ML-KEM-768/X25519 Break-Glass Recall Vault."""

    def __init__(
        self,
        signer: HybridSigningKeypair | None = None,
        *,
        worm_ledger: Any | None = None,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
        custodian_ed25519_public_keys: dict[str, ed25519.Ed25519PublicKey] | None = None,
        custodian_kems: dict[str, HybridKEMKeypair] | None = None,
        challenge_max_skew_sec: float = DEFAULT_CHALLENGE_MAX_SKEW_SEC,
        vault_id: str = "default-break-glass-vault",
    ) -> None:
        self._signer = signer or get_default_pq_signer()
        self._worm_ledger = worm_ledger
        self._vault_id = str(vault_id)
        self._challenge_max_skew_sec = max(5.0, float(challenge_max_skew_sec))
        self._lock = threading.Lock()
        self._db_path = _resolve_db_path(db_path=db_path, state_dir=state_dir)
        self._conn: sqlite3.Connection | None = None
        if self._db_path is not None:
            self._conn = self._open_db(self._db_path)

        try:
            self._used_nonces: set[str] = set()
            self._explicit_ed_keys_configured = custodian_ed25519_public_keys is not None
            self._custodian_ed_privs: dict[str, ed25519.Ed25519PrivateKey] = {}
            self._custodian_ed_pubs: dict[str, ed25519.Ed25519PublicKey] = {}
            self._custodian_kems: dict[str, HybridKEMKeypair] = {}
            self._sealed_shares: dict[str, dict[str, Any]] = {}
            self._patient_vault: dict[str, dict[str, Any]] = {}
            self._master_fingerprint = ""
            self._ephem_master = bytearray()
            self._zeroized = False
            self.unlock_audit_log: list[dict[str, Any]] = []

            if self._conn is not None and self._load_from_db():
                # Reloaded existing persisted vault metadata, encrypted shares, and ciphertext records.
                if custodian_kems is not None:
                    for role in CUSTODIANS:
                        if role not in custodian_kems:
                            raise ValueError(f"Missing HybridKEMKeypair for custodian '{role}'.")
                    self._custodian_kems = dict(custodian_kems)
                if custodian_ed25519_public_keys is not None:
                    persisted_pubs = self.custodian_public_keys()
                    self._set_validated_ed_pubkeys(custodian_ed25519_public_keys)
                    supplied_pubs = self.custodian_public_keys()
                    if supplied_pubs != persisted_pubs:
                        # Restore persisted keys before failing closed
                        self._set_validated_ed_pubkeys(
                            {r: _ed_pub_from_b64(b) for r, b in persisted_pubs.items()}
                        )
                        raise ValueError(
                            "Supplied custodian Ed25519 public keys do not match persisted vault metadata."
                        )
                    self._explicit_ed_keys_configured = True
                return

            # Fresh vault initialization
            if custodian_kems is not None:
                for role in CUSTODIANS:
                    if role not in custodian_kems:
                        raise ValueError(f"Missing HybridKEMKeypair for custodian '{role}'.")
                self._custodian_kems = dict(custodian_kems)
            else:
                self._custodian_kems = {
                    role: HybridKEMKeypair.generate(key_id=f"custodian-{role.lower()}")
                    for role in CUSTODIANS
                }

            if custodian_ed25519_public_keys is not None:
                self._set_validated_ed_pubkeys(custodian_ed25519_public_keys)
            else:
                for role in CUSTODIANS:
                    priv = ed25519.Ed25519PrivateKey.generate()
                    self._custodian_ed_privs[role] = priv
                    self._custodian_ed_pubs[role] = priv.public_key()

            # Master 32-byte vault key is immediately split and wrapped per custodian
            master = bytearray(os.urandom(32))
            while int.from_bytes(master, "big") >= SHAMIR_P:
                master[:] = os.urandom(32)
            raw_shares = shamir_split_2_of_3(bytes(master))

            # Wrap each custodian's Shamir share under their own Hybrid ML-KEM-768 + X25519 key
            self._sealed_shares = {}
            for sh in raw_shares:
                role = sh["custodian"]
                env = hybrid_kem_encrypt(
                    self._custodian_kems[role].public_bundle(),
                    json.dumps(sh).encode("utf-8"),
                    aad=role.encode("utf-8"),
                )
                self._sealed_shares[role] = env

            self._master_fingerprint = hashlib.sha256(bytes(master)).hexdigest()[:16]
            self._ephem_master = master
            self._zeroized = False
            self._persist_initial_state()
        except Exception:
            self.close()
            raise

    def _set_validated_ed_pubkeys(
        self, pubkeys: dict[str, ed25519.Ed25519PublicKey]
    ) -> None:
        seen_raw: set[bytes] = set()
        validated: dict[str, ed25519.Ed25519PublicKey] = {}
        for role in CUSTODIANS:
            if role not in pubkeys:
                raise ValueError(f"Missing Ed25519 public key for custodian '{role}'.")
            pub = pubkeys[role]
            if not isinstance(pub, ed25519.Ed25519PublicKey):
                raise ValueError(f"Custodian '{role}' key must be an Ed25519PublicKey.")
            raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
            if raw in seen_raw:
                raise ValueError(
                    "Each custodian must have a distinct Ed25519 public key to prevent single-insider spoofing."
                )
            seen_raw.add(raw)
            validated[role] = pub
        self._custodian_ed_pubs = validated

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    @property
    def is_zeroized(self) -> bool:
        return self._zeroized

    def custodian_public_keys(self) -> dict[str, str]:
        """Return base64-encoded Ed25519 public keys for each custodian."""
        return {role: _ed_pub_to_b64(pub) for role, pub in self._custodian_ed_pubs.items()}

    def _open_db(self, db_path: Path) -> sqlite3.Connection:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
        try:
            conn.execute("PRAGMA busy_timeout = 10000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vault_meta (
                    vault_id TEXT PRIMARY KEY,
                    master_fingerprint TEXT NOT NULL,
                    zeroized INTEGER NOT NULL DEFAULT 0,
                    require_ed25519_signatures INTEGER NOT NULL DEFAULT 0,
                    created_at_ist TEXT NOT NULL,
                    custodian_ed25519_pubs_json TEXT NOT NULL,
                    custodian_kem_pubs_json TEXT NOT NULL
                )
                """
            )
            # Safe forward migration for pre-existing vault_meta tables without the column
            cols = {row[1] for row in conn.execute("PRAGMA table_info(vault_meta)").fetchall()}
            if "require_ed25519_signatures" not in cols:
                conn.execute(
                    "ALTER TABLE vault_meta ADD COLUMN require_ed25519_signatures INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sealed_shares (
                    role TEXT PRIMARY KEY,
                    envelope_json TEXT NOT NULL,
                    updated_at_ist TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS patient_vault (
                    psn TEXT PRIMARY KEY,
                    nonce_b64 TEXT NOT NULL,
                    ct_b64 TEXT NOT NULL,
                    tombstone_id TEXT,
                    erased INTEGER NOT NULL DEFAULT 0,
                    updated_at_ist TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unlock_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    psn_sha256 TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reason TEXT,
                    audit_json TEXT NOT NULL,
                    created_at_ist TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS used_nonces (
                    nonce TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    used_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS erasure_tombstones (
                    tombstone_id TEXT PRIMARY KEY,
                    target_psn_sha256 TEXT NOT NULL,
                    rows_affected INTEGER NOT NULL,
                    erased_at_ist TEXT NOT NULL
                )
                """
            )
            conn.commit()
            return conn
        except Exception:
            conn.close()
            raise

    def _load_from_db(self) -> bool:
        assert self._conn is not None
        row = self._conn.execute(
            """
            SELECT master_fingerprint, zeroized, require_ed25519_signatures, custodian_ed25519_pubs_json
            FROM vault_meta WHERE vault_id = ?
            """,
            (self._vault_id,),
        ).fetchone()
        if row is None:
            return False
        self._master_fingerprint = str(row[0])
        self._zeroized = bool(row[1])
        self._explicit_ed_keys_configured = bool(row[2])
        self._ephem_master = bytearray()
        pubs_map = json.loads(row[3])
        parsed_pubs = {role: _ed_pub_from_b64(b64) for role, b64 in pubs_map.items()}
        self._set_validated_ed_pubkeys(parsed_pubs)

        for role, env_json in self._conn.execute("SELECT role, envelope_json FROM sealed_shares").fetchall():
            self._sealed_shares[str(role)] = json.loads(env_json)

        for psn, nonce_b64, ct_b64, tombstone_id, erased in self._conn.execute(
            "SELECT psn, nonce_b64, ct_b64, tombstone_id, erased FROM patient_vault"
        ).fetchall():
            self._patient_vault[str(psn)] = {
                "nonce_b64": str(nonce_b64),
                "ct_b64": str(ct_b64),
                "tombstone_id": tombstone_id,
                "erased": bool(erased),
            }

        for (nonce,) in self._conn.execute("SELECT nonce FROM used_nonces").fetchall():
            self._used_nonces.add(str(nonce))

        for (audit_json,) in self._conn.execute("SELECT audit_json FROM unlock_audit ORDER BY id ASC").fetchall():
            try:
                self.unlock_audit_log.append(json.loads(audit_json))
            except ValueError:
                continue
        return True

    def _persist_initial_state(self) -> None:
        if self._conn is None:
            return
        now_ist = dt.datetime.now(IST).isoformat()
        ed_pubs_json = json.dumps(self.custodian_public_keys(), sort_keys=True)
        kem_pubs_json = json.dumps(
            {role: kem.public_bundle() for role, kem in self._custodian_kems.items()},
            sort_keys=True,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO vault_meta (
                    vault_id, master_fingerprint, zeroized, require_ed25519_signatures,
                    created_at_ist, custodian_ed25519_pubs_json, custodian_kem_pubs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self._vault_id,
                    self._master_fingerprint,
                    int(self._zeroized),
                    int(self._explicit_ed_keys_configured),
                    now_ist,
                    ed_pubs_json,
                    kem_pubs_json,
                ),
            )
            for role, env in self._sealed_shares.items():
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO sealed_shares (role, envelope_json, updated_at_ist)
                    VALUES (?, ?, ?)
                    """,
                    (role, json.dumps(env, sort_keys=True), now_ist),
                )
            self._conn.commit()

    def _append_worm(self, event_type: str, summary: dict[str, Any]) -> None:
        ledger = self._worm_ledger if self._worm_ledger is not None else _GLOBAL_WORM
        if ledger is not None and hasattr(ledger, "append"):
            ledger.append(event_type, summary)

    def _record_audit_and_worm(
        self,
        *,
        psn: str,
        outcome: str,
        reason: str,
        approving_custodians: list[str],
        justification: str,
        request_id: str | None,
        custodian_challenge_verified: bool,
        auth_mode: str,
        append_to_unlock_log: bool,
    ) -> dict[str, Any]:
        now_ist = dt.datetime.now(IST).isoformat()
        psn_sha = hashlib.sha256(psn.encode("utf-8")).hexdigest()
        event_name = (
            "BREAK_GLASS_SINGLE_PATIENT_UNLOCK"
            if outcome == "UNLOCKED"
            else "BREAK_GLASS_UNLOCK_DENIED"
        )
        audit_event = {
            "event": event_name,
            "outcome": outcome,
            "reason": reason,
            "psn_unlocked": psn if outcome == "UNLOCKED" else None,
            "psn_sha256": psn_sha,
            "other_patients_exposed": 0,
            "approving_custodians": list(approving_custodians),
            "justification_sha256": hashlib.sha256(justification.strip().encode("utf-8")).hexdigest(),
            "justification": justification.strip() if outcome == "UNLOCKED" else None,
            "request_id": request_id,
            "custodian_challenge_verified": custodian_challenge_verified,
            "auth_mode": auth_mode,
            "sealing_key_zeroized_in_ram": self._zeroized,
            "recorded_at_ist": now_ist,
            "unlocked_at_ist": now_ist if outcome == "UNLOCKED" else None,
            "vault_master_fingerprint": self._master_fingerprint,
        }
        signed_audit = {
            "event": audit_event,
            "signature": self._signer.sign_json(audit_event),
        }
        if append_to_unlock_log:
            self.unlock_audit_log.append(signed_audit)

        if self._conn is not None:
            with self._lock:
                self._conn.execute(
                    """
                    INSERT INTO unlock_audit (psn_sha256, outcome, reason, audit_json, created_at_ist)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (psn_sha, outcome, reason, json.dumps(signed_audit, sort_keys=True), now_ist),
                )
                self._conn.commit()

        self._append_worm(
            event_name,
            {
                "vault_id": self._vault_id,
                "outcome": outcome,
                "reason": reason,
                "psn_sha256": psn_sha,
                "approving_custodians": list(approving_custodians),
                "request_id": request_id,
                "custodian_challenge_verified": custodian_challenge_verified,
                "auth_mode": auth_mode,
                "vault_master_fingerprint": self._master_fingerprint,
                "other_patients_exposed": 0,
            },
        )
        return signed_audit

    def close(self) -> None:
        """Close the SQLite WAL connection if opened."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> PQBreakGlassVault:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def issue_unlock_challenge(
        self,
        psn: str,
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Issue a fresh challenge payload for custodians to sign with distinct Ed25519 keys."""
        if not psn or not str(psn).strip():
            raise ValueError("psn must be non-empty.")
        rid = str(request_id or ("BG-REQ-" + secrets.token_hex(8).upper()))
        nonce = secrets.token_hex(16)
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        return {
            "request_id": rid,
            "psn": str(psn),
            "challenge_nonce": nonce,
            "timestamp": ts,
        }

    def seal_patient_record(self, psn: str, recall_payload: dict[str, Any]) -> dict[str, Any]:
        """Seal a single patient's recall mapping under a PSN-scoped AES-256-GCM key."""
        if not psn or not str(psn).strip():
            raise ValueError("psn must be non-empty.")
        psn_str = str(psn)
        with self._lock:
            if self._zeroized or len(self._ephem_master) != 32:
                raise RuntimeError(
                    "Master sealing key has been zeroized in RAM; refusing to seal with a wiped key."
                )
            patient_key = HKDF(
                algorithm=hashes.SHA256(),
                length=32,
                salt=None,
                info=b"OathWard-BreakGlass-PSN|" + psn_str.encode("utf-8"),
            ).derive(bytes(self._ephem_master))
            nonce = os.urandom(12)
            pt = json.dumps(recall_payload, ensure_ascii=False).encode("utf-8")
            ct = AESGCM(patient_key).encrypt(nonce, pt, psn_str.encode("utf-8"))
            nonce_b64 = base64.b64encode(nonce).decode("ascii")
            ct_b64 = base64.b64encode(ct).decode("ascii")
            self._patient_vault[psn_str] = {
                "nonce_b64": nonce_b64,
                "ct_b64": ct_b64,
                "tombstone_id": None,
                "erased": False,
            }
            if self._conn is not None:
                now_ist = dt.datetime.now(IST).isoformat()
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO patient_vault (
                        psn, nonce_b64, ct_b64, tombstone_id, erased, updated_at_ist
                    ) VALUES (?, ?, ?, NULL, 0, ?)
                    """,
                    (psn_str, nonce_b64, ct_b64, now_ist),
                )
                self._conn.commit()
        return {
            "psn": psn_str,
            "sealed": True,
            "vault_suite": "Shamir-2-of-3 + ML-KEM-768+X25519 + AES-256-GCM",
            "custodians_required": 2,
            "custodians_total": 3,
        }

    def zeroize_sealing_key(self) -> None:
        """Zeroize master sealing key in RAM so ONLY 2-of-3 custodian PQ decryption can recover it."""
        with self._lock:
            zeroize_bytearray(self._ephem_master)
            self._zeroized = True
            if self._conn is not None:
                self._conn.execute(
                    "UPDATE vault_meta SET zeroized = 1 WHERE vault_id = ?",
                    (self._vault_id,),
                )
                self._conn.commit()

    def erase_patient_record(self, psn: str, tombstone_id: str) -> dict[str, Any]:
        """Cryptographically erase a single patient's sealed envelope and persist its tombstone."""
        psn_str = str(psn)
        now_ist = dt.datetime.now(IST).isoformat()
        rows_affected = 0
        with self._lock:
            existed = psn_str in self._patient_vault
            if existed:
                self._patient_vault[psn_str] = {
                    "nonce_b64": "",
                    "ct_b64": "",
                    "tombstone_id": tombstone_id,
                    "erased": True,
                }
            if self._conn is not None:
                cur = self._conn.execute(
                    """
                    UPDATE patient_vault
                    SET nonce_b64 = '', ct_b64 = '', tombstone_id = ?, erased = 1, updated_at_ist = ?
                    WHERE psn = ?
                    """,
                    (tombstone_id, now_ist, psn_str),
                )
                rows_affected = cur.rowcount
                psn_sha = hashlib.sha256(psn_str.encode("utf-8")).hexdigest()
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO erasure_tombstones (
                        tombstone_id, target_psn_sha256, rows_affected, erased_at_ist
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (tombstone_id, psn_sha, rows_affected, now_ist),
                )
                self._conn.commit()
            elif existed:
                rows_affected = 1
        return {
            "psn": psn_str,
            "tombstone_id": tombstone_id,
            "erased": bool(existed or rows_affected > 0),
            "rows_affected": rows_affected,
        }

    def _deny(
        self,
        *,
        psn: str,
        error: str,
        reason: str,
        approving_custodians: list[str],
        justification: str,
        request_id: str | None = None,
        signature_verified: bool | None = None,
        auth_mode: str = "legacy_quorum_only",
    ) -> dict[str, Any]:
        signed_audit = self._record_audit_and_worm(
            psn=psn,
            outcome="DENIED",
            reason=reason,
            approving_custodians=approving_custodians,
            justification=justification,
            request_id=request_id,
            custodian_challenge_verified=False,
            auth_mode=auth_mode,
            append_to_unlock_log=False,
        )
        out: dict[str, Any] = {
            "unlocked": False,
            "error": error,
            "reason": reason,
            "signed_audit_receipt": signed_audit,
        }
        if signature_verified is not None:
            out["signature_verified"] = signature_verified
        return out

    def unlock_single_patient(
        self,
        psn: str,
        approving_custodians: list[str],
        justification: str,
        *,
        custodian_signatures: dict[str, str] | None = None,
        request_id: str | None = None,
        challenge_nonce: str | None = None,
        timestamp: str | None = None,
        require_signatures: bool | None = None,
    ) -> dict[str, Any]:
        """Execute audited 2-of-3 PQ break-glass unlock for ONE specific `psn` only.

        NOTE: Zeroizing the RAM sealing key (`zeroize_sealing_key()`) prevents further
        `seal_patient_record()` calls and never touches `_ephem_master` during unlock; recovery
        strictly requires 2-of-3 custodian Hybrid ML-KEM-768+X25519 share decapsulation and
        zeroizes the reconstructed master bytearray in `finally`.
        """
        unique_roles = [r for r in dict.fromkeys(approving_custodians) if r in self._sealed_shares]
        sig_params_supplied = any(
            v is not None for v in (custodian_signatures, request_id, challenge_nonce, timestamp)
        )
        enforce_sigs = bool(
            self._explicit_ed_keys_configured or sig_params_supplied or require_signatures
        )
        auth_mode = "ed25519_challenge_response" if enforce_sigs else "legacy_quorum_only"

        if len(unique_roles) < 2:
            return self._deny(
                psn=psn,
                error=f"Quorum not met: need at least 2 distinct custodians from {CUSTODIANS}.",
                reason="quorum_not_met",
                approving_custodians=unique_roles,
                justification=justification or "",
                request_id=request_id,
                signature_verified=False if enforce_sigs else None,
                auth_mode=auth_mode,
            )

        if psn not in self._patient_vault:
            return self._deny(
                psn=psn,
                error=f"Unknown PSN '{psn}' in break-glass vault.",
                reason="unknown_psn",
                approving_custodians=unique_roles[:2],
                justification=justification or "",
                request_id=request_id,
                signature_verified=False if enforce_sigs else None,
                auth_mode=auth_mode,
            )

        if self._patient_vault[psn].get("erased"):
            return self._deny(
                psn=psn,
                error=f"Record for PSN '{psn}' has been erased (tombstone={self._patient_vault[psn].get('tombstone_id')}).",
                reason="record_erased",
                approving_custodians=unique_roles[:2],
                justification=justification or "",
                request_id=request_id,
                signature_verified=False if enforce_sigs else None,
                auth_mode=auth_mode,
            )

        if not justification or len(justification.strip()) < 8:
            return self._deny(
                psn=psn,
                error="Clinical emergency justification required (min 8 chars).",
                reason="invalid_justification",
                approving_custodians=unique_roles[:2],
                justification=justification or "",
                request_id=request_id,
                signature_verified=False if enforce_sigs else None,
                auth_mode=auth_mode,
            )

        verified_roles: list[str] = unique_roles[:2]
        custodian_challenge_verified = False
        if enforce_sigs:
            if not (
                isinstance(request_id, str) and request_id.strip()
                and isinstance(challenge_nonce, str) and challenge_nonce.strip()
                and isinstance(timestamp, str) and timestamp.strip()
                and isinstance(custodian_signatures, dict)
            ):
                return self._deny(
                    psn=psn,
                    error="Ed25519 custodian challenge-response requires request_id, challenge_nonce, timestamp, and custodian_signatures.",
                    reason="missing_challenge_fields",
                    approving_custodians=unique_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=False,
                    auth_mode=auth_mode,
                )
            ts_utc = _parse_iso_utc(timestamp)
            if ts_utc is None:
                return self._deny(
                    psn=psn,
                    error="Invalid ISO-8601 challenge timestamp.",
                    reason="invalid_challenge_timestamp",
                    approving_custodians=unique_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=False,
                    auth_mode=auth_mode,
                )
            skew = abs((dt.datetime.now(dt.timezone.utc) - ts_utc).total_seconds())
            if skew > self._challenge_max_skew_sec:
                return self._deny(
                    psn=psn,
                    error=f"Challenge timestamp outside allowed skew window ({int(skew)}s > {int(self._challenge_max_skew_sec)}s).",
                    reason="challenge_timestamp_expired",
                    approving_custodians=unique_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=False,
                    auth_mode=auth_mode,
                )
            nonce_str = challenge_nonce.strip()
            good_roles: list[str] = []
            for role in unique_roles:
                sig_b64 = custodian_signatures.get(role)
                pub = self._custodian_ed_pubs.get(role)
                if pub is None or not isinstance(sig_b64, str):
                    continue
                if _verify_ed25519_sig(pub, sig_b64, request_id, psn, nonce_str, timestamp):
                    good_roles.append(role)
            if len(good_roles) < 2:
                return self._deny(
                    psn=psn,
                    error="Insufficient valid Ed25519 custodian challenge-response signatures (need 2 distinct custodians).",
                    reason="invalid_custodian_signature",
                    approving_custodians=unique_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=False,
                    auth_mode=auth_mode,
                )

            # Check-and-consume nonce atomically (both in-memory and in SQLite UNIQUE PK)
            replayed = False
            with self._lock:
                if nonce_str in self._used_nonces:
                    replayed = True
                elif self._conn is not None:
                    try:
                        self._conn.execute(
                            "INSERT INTO used_nonces (nonce, request_id, used_at_utc) VALUES (?, ?, ?)",
                            (nonce_str, request_id, dt.datetime.now(dt.timezone.utc).isoformat()),
                        )
                        self._conn.commit()
                        self._used_nonces.add(nonce_str)
                    except sqlite3.IntegrityError:
                        self._used_nonces.add(nonce_str)
                        replayed = True
                else:
                    self._used_nonces.add(nonce_str)
            if replayed:
                return self._deny(
                    psn=psn,
                    error="Challenge nonce replay detected.",
                    reason="challenge_nonce_replay",
                    approving_custodians=unique_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=False,
                    auth_mode=auth_mode,
                )
            verified_roles = good_roles[:2]
            custodian_challenge_verified = True

        # Ensure custodian KEM private keys exist (reloaded vaults without KEMs cannot decrypt shares)
        for role in verified_roles:
            if role not in self._custodian_kems:
                return self._deny(
                    psn=psn,
                    error=f"Custodian KEM private key unavailable for '{role}' on reloaded vault.",
                    reason="missing_custodian_kem",
                    approving_custodians=verified_roles,
                    justification=justification,
                    request_id=request_id,
                    signature_verified=custodian_challenge_verified if enforce_sigs else None,
                    auth_mode=auth_mode,
                )

        # Each approving custodian decapsulates their Hybrid ML-KEM-768 + X25519 share
        try:
            decrypted_shares = []
            for role in verified_roles:
                sh_bytes = self._custodian_kems[role].decapsulate_and_decrypt(
                    self._sealed_shares[role], aad=role.encode("utf-8")
                )
                decrypted_shares.append(json.loads(sh_bytes.decode("utf-8")))

            recovered_master = bytearray(shamir_reconstruct_2_of_3(decrypted_shares))
            try:
                patient_key = HKDF(
                    algorithm=hashes.SHA256(),
                    length=32,
                    salt=None,
                    info=b"OathWard-BreakGlass-PSN|" + psn.encode("utf-8"),
                ).derive(bytes(recovered_master))
                with self._lock:
                    rec = dict(self._patient_vault[psn])
                if rec.get("erased"):
                    return self._deny(
                        psn=psn,
                        error=f"Record for PSN '{psn}' has been erased (tombstone={rec.get('tombstone_id')}).",
                        reason="record_erased",
                        approving_custodians=verified_roles,
                        justification=justification,
                        request_id=request_id,
                        signature_verified=custodian_challenge_verified if enforce_sigs else None,
                        auth_mode=auth_mode,
                    )
                pt = AESGCM(patient_key).decrypt(
                    base64.b64decode(rec["nonce_b64"]),
                    base64.b64decode(rec["ct_b64"]),
                    psn.encode("utf-8"),
                )
                recall_data = json.loads(pt.decode("utf-8"))
            finally:
                zeroize_bytearray(recovered_master)
        except Exception as exc:
            return self._deny(
                psn=psn,
                error=f"Failed to decrypt sealed vault record or custodian share ({type(exc).__name__}).",
                reason="decryption_failed",
                approving_custodians=verified_roles,
                justification=justification,
                request_id=request_id,
                signature_verified=custodian_challenge_verified if enforce_sigs else None,
                auth_mode=auth_mode,
            )

        signed_audit = self._record_audit_and_worm(
            psn=psn,
            outcome="UNLOCKED",
            reason="quorum_and_signature_verified" if custodian_challenge_verified else "legacy_quorum_verified",
            approving_custodians=verified_roles,
            justification=justification,
            request_id=request_id,
            custodian_challenge_verified=custodian_challenge_verified,
            auth_mode=auth_mode,
            append_to_unlock_log=True,
        )

        return {
            "unlocked": True,
            "psn": psn,
            "recalled_record": recall_data,
            "scoped_single_patient_only": True,
            "custodian_challenge_verified": custodian_challenge_verified,
            "auth_mode": auth_mode,
            "signed_audit_receipt": signed_audit,
        }
