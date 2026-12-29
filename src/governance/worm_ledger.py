"""PQ-Signed Hash-Chained WORM Audit Ledger & TEE/TPM 2.0 Attestation Interface (Layer 6).

Features:
  - Append-only Write-Once-Read-Many (WORM) hash-chained ledger where every entry is linked
    by SHA-256 `prev_hash -> entry_hash` AND signed with Hybrid `ML-DSA-65 + Ed25519`.
  - Records 365-day India residency metadata (max(CERT-In 180d, DPDP G.S.R. 846(E) 365d)),
    7-year Consent Manager audit schedule, and NIC/NPL IST NTP sync attestation.
  - Tampering with any entry, deleting an entry, or reordering entries breaks cryptographic
    chain + PQ signature verification deterministically.
  - Honest TEE / TPM 2.0 Attestation Interface: computes real SHA-256 PCR extend chain over
    code/policy measurements and reports `hardware_tee_present` honestly (never fakes SGX/SEV).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import sqlite3
import threading
from pathlib import Path
from typing import Any

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    KeyLifecycleManager,
    get_default_pq_signer,
    get_node_signer,
    verify_hybrid_json_signature,
)

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORM_DB_FILENAME = "worm_ledger.db"


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _compute_merkle_root(entries: list[dict[str, Any]]) -> str:
    if not entries:
        return "0" * 64
    level = [e["entry_hash"] for e in entries]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        nxt = []
        for i in range(0, len(level), 2):
            nxt.append(hashlib.sha256((level[i] + level[i + 1]).encode("ascii")).hexdigest())
        level = nxt
    return level[0]


def _verify_entries(
    entries: list[dict[str, Any]],
    trusted_pub: dict[str, Any],
    *,
    lifecycle_mgr: KeyLifecycleManager | None = None,
) -> dict[str, Any]:
    """Verify hash-chain continuity, entry hashes, and pinned PQ signatures (fail-closed)."""
    prev = "0" * 64
    pinned_kid = str(trusted_pub.get("key_id") or "")
    for idx, env in enumerate(entries, start=1):
        rec = env.get("record") or {}
        if not isinstance(rec, dict) or rec.get("seq") != idx or rec.get("prev_hash") != prev:
            return {"verified": False, "failed_at_seq": idx, "reason": "hash_chain_broken"}
        calc_hash = hashlib.sha256(_canonical_json(rec)).hexdigest()
        if calc_hash != env.get("entry_hash"):
            return {"verified": False, "failed_at_seq": idx, "reason": "entry_hash_mismatch"}
        sig = env.get("pq_signature")
        if not isinstance(sig, dict) or not sig:
            return {"verified": False, "failed_at_seq": idx, "reason": "pq_signature_missing"}

        entry_pub = trusted_pub
        sig_kid = str(sig.get("key_id") or "")
        if (
            lifecycle_mgr is not None
            and sig_kid
            and pinned_kid
            and sig_kid != pinned_kid
        ):
            hist_rec = lifecycle_mgr.get_key_record(sig_kid)
            if (
                hist_rec is not None
                and hist_rec.get("status") == "rotated"
                and not lifecycle_mgr.is_revoked(sig_kid)
            ):
                hist_pub = lifecycle_mgr.get_public_bundle(sig_kid)
                if hist_pub is not None:
                    entry_pub = hist_pub

        sig_chk = verify_hybrid_json_signature(
            {"entry_hash": calc_hash, "record": rec},
            sig,
            public_bundle=entry_pub,
            require_trusted_pub=True,
        )
        if not sig_chk["verified"]:
            return {"verified": False, "failed_at_seq": idx, "reason": "pq_signature_invalid"}
        prev = calc_hash
    return {"verified": True, "entries_verified": len(entries)}


def compute_src_digest_sha256(src_dir: str | Path | None = None) -> dict[str, Any]:
    """Compute a deterministic SHA-256 digest of Python files under `src/` directly from file bytes."""
    root = Path(src_dir) if src_dir is not None else (_REPO_ROOT / "src")
    if not root.is_dir():
        return {"sha256": hashlib.sha256(b"").hexdigest(), "file_count": 0, "dir_exists": False}

    resolved = root.resolve()
    hasher = hashlib.sha256()
    file_count = 0
    for path in sorted(resolved.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        rel = path.relative_to(resolved).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(hashlib.sha256(data).digest())
        hasher.update(b"\n")
        file_count += 1

    return {"sha256": hasher.hexdigest(), "file_count": file_count, "dir_exists": True}


def compute_policy_sha256(policy_path: str | Path | None = None) -> str | None:
    """Compute SHA-256 hex digest of `config/policy.yaml` directly from file bytes if present."""
    target = Path(policy_path) if policy_path is not None else (_REPO_ROOT / "config" / "policy.yaml")
    if not target.is_file():
        return None
    try:
        return hashlib.sha256(target.resolve().read_bytes()).hexdigest()
    except OSError:
        return None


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
        return Path(state_dir) / _WORM_DB_FILENAME
    env_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / _WORM_DB_FILENAME
    return None


class PQWormAuditLedger:
    """Hybrid ML-DSA-65 + Ed25519 Signed Hash-Chained WORM Audit Ledger."""

    def __init__(
        self,
        signer: HybridSigningKeypair | None = None,
        node_id: str = "OathWard-IN-Node-1",
        *,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self._explicit_signer = signer is not None
        env_state_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
        if state_dir is not None:
            self._lifecycle_state_dir: Path | None = Path(state_dir)
        elif env_state_dir:
            self._lifecycle_state_dir = Path(env_state_dir)
        else:
            self._lifecycle_state_dir = None

        if signer is not None:
            self._signer = signer
        elif state_dir is not None:
            self._signer = get_node_signer(state_dir=state_dir)
        else:
            self._signer = get_default_pq_signer()

        self.node_id = node_id
        self._lock = threading.Lock()
        self._db_path: Path | None = _resolve_db_path(db_path=db_path, state_dir=state_dir)
        self._entries: list[dict[str, Any]] = []
        if self._db_path is not None and self._db_path.is_file():
            self._load_and_verify_from_db()

    def _get_lifecycle_manager(self) -> KeyLifecycleManager | None:
        if self._explicit_signer or self._lifecycle_state_dir is None:
            return None
        registry_path = self._lifecycle_state_dir / "key_lifecycle_registry.json"
        if not registry_path.is_file():
            return None
        return KeyLifecycleManager(self._lifecycle_state_dir)

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def _connect_and_init_schema(self) -> sqlite3.Connection:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        try:
            conn.execute("PRAGMA busy_timeout = 10000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS worm_entries (
                    seq INTEGER PRIMARY KEY CHECK (seq >= 1),
                    entry_hash TEXT NOT NULL UNIQUE,
                    prev_hash TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    pq_signature_json TEXT NOT NULL,
                    created_at_ist TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS worm_no_update
                BEFORE UPDATE ON worm_entries
                BEGIN
                    SELECT RAISE(ABORT, 'worm_ledger is append-only');
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS worm_no_delete
                BEFORE DELETE ON worm_entries
                BEGIN
                    SELECT RAISE(ABORT, 'worm_ledger is append-only');
                END
                """
            )
            conn.commit()
            return conn
        except Exception:
            conn.close()
            raise

    def _load_and_verify_from_db(self) -> None:
        if self._db_path is None or not self._db_path.is_file():
            return
        conn = self._connect_and_init_schema()
        try:
            rows = conn.execute(
                """
                SELECT seq, entry_hash, prev_hash, record_json, pq_signature_json, created_at_ist
                FROM worm_entries
                ORDER BY seq ASC
                """
            ).fetchall()
        finally:
            conn.close()

        loaded: list[dict[str, Any]] = []
        for row_seq, row_entry_hash, row_prev_hash, record_json, sig_json, row_created_at_ist in rows:
            try:
                record = json.loads(record_json)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"WORM ledger reload failed at seq {row_seq}: corrupt record_json"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"WORM ledger reload failed at seq {row_seq}: record is not an object")
            if (
                record.get("seq") != row_seq
                or record.get("prev_hash") != row_prev_hash
                or record.get("timestamp_ist") != row_created_at_ist
            ):
                raise ValueError(
                    f"WORM ledger reload failed at seq {row_seq}: column/record metadata mismatch"
                )
            if not sig_json or not str(sig_json).strip():
                raise ValueError(f"WORM ledger reload failed at seq {row_seq}: pq_signature_missing")
            try:
                pq_sig = json.loads(sig_json)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"WORM ledger reload failed at seq {row_seq}: corrupt pq_signature_json"
                ) from exc
            if not isinstance(pq_sig, dict) or not pq_sig:
                raise ValueError(f"WORM ledger reload failed at seq {row_seq}: pq_signature_missing")
            loaded.append(
                {
                    "record": record,
                    "entry_hash": row_entry_hash,
                    "pq_signature": pq_sig,
                }
            )

        check = _verify_entries(
            loaded,
            self._signer.public_bundle(),
            lifecycle_mgr=self._get_lifecycle_manager(),
        )
        if not check["verified"]:
            raise ValueError(
                f"WORM ledger reload verification failed at seq {check.get('failed_at_seq')}: {check.get('reason')}"
            )
        self._entries = loaded

    def reload(self) -> dict[str, Any]:
        """Reload entries from SQLite WAL store and run full hash-chain + PQ-signature verification."""
        with self._lock:
            if self._db_path is None:
                return {"reloaded": False, "reason": "in_memory_only", "entries_verified": len(self._entries)}
            if not self._db_path.is_file():
                self._entries = []
                return {"reloaded": True, "entries_verified": 0, "merkle_root": "0" * 64}
            self._load_and_verify_from_db()
            return {
                "reloaded": True,
                "entries_verified": len(self._entries),
                "merkle_root": _compute_merkle_root(self._entries),
                "signer_key_id": self._signer.key_id,
            }

    def _persist_entry(self, envelope: dict[str, Any]) -> None:
        if self._db_path is None:
            return
        rec = envelope["record"]
        conn = self._connect_and_init_schema()
        try:
            conn.execute(
                """
                INSERT INTO worm_entries (
                    seq, entry_hash, prev_hash, record_json, pq_signature_json, created_at_ist
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["seq"],
                    envelope["entry_hash"],
                    rec["prev_hash"],
                    json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                    json.dumps(envelope["pq_signature"], sort_keys=True, separators=(",", ":"), ensure_ascii=False),
                    rec["timestamp_ist"],
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def append(self, event_type: str, payload_summary: dict[str, Any]) -> dict[str, Any]:
        """Append a zero-PHI audit event to the immutable WORM hash chain with PQ signature."""
        with self._lock:
            seq = len(self._entries) + 1
            prev_hash = self._entries[-1]["entry_hash"] if self._entries else "0" * 64
            now_ist = dt.datetime.now(IST).isoformat()

            record = {
                "seq": seq,
                "node_id": self.node_id,
                "event_type": event_type,
                "timestamp_ist": now_ist,
                "ntp_reference": "NIC/NPL IST Stratum-1 Reference",
                "log_retention_days": 365,
                "cert_in_min_retention_days": 180,
                "dpdp_min_retention_days": 365,
                "consent_manager_audit_retention_days": 2555,
                "legal_gazette_ref": "G.S.R. 846(E)",
                "residency": "IN",
                "prev_hash": prev_hash,
                "payload_summary": payload_summary,
            }
            entry_hash = hashlib.sha256(_canonical_json(record)).hexdigest()
            envelope = {
                "record": record,
                "entry_hash": entry_hash,
                "pq_signature": self._signer.sign_json({"entry_hash": entry_hash, "record": record}),
            }
            self._persist_entry(envelope)
            self._entries.append(envelope)
            return envelope

    def export_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries)

    def merkle_root(self) -> str:
        with self._lock:
            entries = list(self._entries)
        return _compute_merkle_root(entries)

    def export_checkpoint(self) -> dict[str, Any]:
        """Export a PQ-signed Merkle root checkpoint over the current WORM ledger state."""
        with self._lock:
            entries = list(self._entries)
        entry_count = len(entries)
        head_hash = entries[-1]["entry_hash"] if entries else "0" * 64
        root = _compute_merkle_root(entries)
        now_ist = dt.datetime.now(IST).isoformat()
        checkpoint_body = {
            "schema": "oathward.worm.checkpoint/v1",
            "node_id": self.node_id,
            "merkle_root_sha256": root,
            "entry_count": entry_count,
            "head_hash": head_hash,
            "key_id": self._signer.key_id,
            "timestamp_ist": now_ist,
        }
        sig = self._signer.sign_json(checkpoint_body)
        return {
            **checkpoint_body,
            "pq_signature": sig,
        }

    def verify_integrity(self) -> dict[str, Any]:
        """Verify hash chain continuity AND pinned Hybrid ML-DSA-65 + Ed25519 signature of every entry."""
        with self._lock:
            entries = list(self._entries)
        trusted_pub = self._signer.public_bundle()
        check = _verify_entries(
            entries,
            trusted_pub,
            lifecycle_mgr=self._get_lifecycle_manager(),
        )
        if not check["verified"]:
            return check

        return {
            "verified": True,
            "entries_verified": len(entries),
            "merkle_root": _compute_merkle_root(entries),
            "signature_suite": "HYBRID-ML-DSA-65+Ed25519",
            "signer_key_id": trusted_pub["key_id"],
            "retention_days": 365,
            "cert_in_min_retention_days": 180,
            "dpdp_min_retention_days": 365,
            "consent_manager_audit_retention_days": 2555,
            "legal_gazette_ref": "G.S.R. 846(E)",
            "residency": "IN",
        }


def generate_tee_tpm_attestation_quote(
    policy_bytes: bytes | None = None,
    code_digest_hex: str | None = None,
    nonce_hex: str = "",
    *,
    signer: HybridSigningKeypair | None = None,
    src_dir: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a structured TPM 2.0 / Confidential-Compute PCR measurement quote.

    Computes live SHA-256 measurements of `src/` Python files (PCR4) and `config/policy.yaml`
    (PCR7) directly from file bytes, combined with any caller-supplied digest/policy bytes.
    Explicitly reports `hardware_tee_present: False` on non-SGX/SEV developer workstations.
    """
    active_signer = signer or get_default_pq_signer()

    def _pcr_extend(old_hex: str, data: bytes) -> str:
        return hashlib.sha256(bytes.fromhex(old_hex) + hashlib.sha256(data).digest()).hexdigest()

    live_src = compute_src_digest_sha256(src_dir)
    live_policy_sha = compute_policy_sha256(policy_path)
    policy_ref = str(policy_path) if policy_path is not None else "config/policy.yaml"

    zero_pcr = "00" * 32
    pcr0_runtime = _pcr_extend(
        zero_pcr,
        f"{platform.system()}|{platform.machine()}|python-{platform.python_version()}".encode("utf-8"),
    )

    pcr4_code = _pcr_extend(zero_pcr, live_src["sha256"].encode("ascii"))
    if code_digest_hex:
        pcr4_code = _pcr_extend(pcr4_code, code_digest_hex.encode("ascii"))

    pcr7_policy = zero_pcr
    if live_policy_sha is not None:
        pcr7_policy = _pcr_extend(pcr7_policy, live_policy_sha.encode("ascii"))
    if policy_bytes:
        pcr7_policy = _pcr_extend(pcr7_policy, policy_bytes)

    quote_body = {
        "schema": "oathward.attestation.tpm2-tee-quote/v1",
        "attestation_mode": "SOFTWARE_TPM_PCR_EMULATION_WITH_PQ_SIGNING",
        "hardware_tee_present": False,
        "supported_production_enclaves": ["AMD-SEV-SNP", "Intel-TDX", "TPM-2.0-Hardware-PCR"],
        "nonce_hex": nonce_hex,
        "generated_at_ist": dt.datetime.now(IST).isoformat(),
        "key_id": active_signer.key_id,
        "measurements": {
            "src_sha256": live_src["sha256"],
            "src_files_measured": live_src["file_count"],
            "policy_sha256": live_policy_sha,
            "policy_path": policy_ref,
        },
        "pcrs_sha256": {
            "PCR0_runtime_env": pcr0_runtime,
            "PCR4_oathward_code": pcr4_code,
            "PCR7_privacy_policy": pcr7_policy,
        },
    }
    sig = active_signer.sign_json(quote_body)
    return {"quote": quote_body, "pq_signature": sig}
