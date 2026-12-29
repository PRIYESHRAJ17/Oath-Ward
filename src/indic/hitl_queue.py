"""Fail-closed Human-in-the-Loop (HITL) Uncertainty Review Queue.

Any span whose detection confidence falls in [0.45, 0.85] defaults to MASKED in output
and emits a lightweight 1-click DPO review card with zero raw PHI exposed in metadata.

Supports:
  - SQLite WAL persistence (via `db_path`, `state_dir`, or `OATHWARD_STATE_DIR` env var),
    defaulting to isolated in-memory storage when none is configured.
  - `batch_id` filtering and `limit`/`offset` pagination.
  - Atomic `batch_resolve(...)`.
  - SLA age tracking (`age_seconds`, `sla_warning`, `sla_breached`, configurable thresholds).
  - Zero-PHI WORM audit ledger append hook on every resolution event.
  - AES-256-GCM encrypted patch-offset storage (never raw PHI in plaintext SQLite) for
    `release_clinical()` and PQ-signed `export_re_signed_artifact()`.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import stat
import threading
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_SLA_WARNING_SECONDS = 24 * 3600.0
DEFAULT_SLA_CRITICAL_SECONDS = 72 * 3600.0

_GLOBAL_WORM: Any | None = None


def set_global_worm_ledger(ledger: Any | None) -> None:
    """Register or clear the optional process-wide WORM audit ledger hook."""
    global _GLOBAL_WORM
    _GLOBAL_WORM = ledger


def _ensure_restrictive_permissions(path: Path) -> None:
    """Best-effort POSIX 0600 permissions for local patch keyfiles."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def _load_or_create_db_key(db_path: str) -> bytes:
    """Load or atomically create a CSPRNG 32-byte keyfile beside a persistent SQLite DB."""
    db_file = Path(db_path)
    key_path = db_file.parent / f".{db_file.name}.key"
    if key_path.is_file():
        raw = key_path.read_bytes().strip()
        try:
            decoded = base64.b64decode(raw, validate=True)
        except ValueError as exc:
            raise ValueError(f"Corrupt HITL patch keyfile at {key_path}") from exc
        if len(decoded) != 32:
            raise ValueError(f"Invalid HITL patch key length in {key_path}")
        return decoded

    key_path.parent.mkdir(parents=True, exist_ok=True)
    raw_key = os.urandom(32)
    encoded = base64.b64encode(raw_key)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(str(key_path), flags, 0o600)
    except FileExistsError:
        return _load_or_create_db_key(db_path)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        _ensure_restrictive_permissions(key_path)
    return raw_key


def _derive_patch_key(key_material: bytes | None, *, db_path: str = ":memory:") -> bytes:
    """Derive a 256-bit AES-GCM key via HKDF-SHA256 without any hardcoded secret."""
    if key_material is not None:
        if not isinstance(key_material, (bytes, bytearray)) or len(key_material) == 0:
            raise ValueError("encryption_key must be non-empty bytes")
        raw = bytes(key_material)
    else:
        env_secret = os.environ.get("RAKSHA_SECRET", "").strip()
        env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
        if env_secret:
            raw = env_secret.encode("utf-8")
        elif env_master:
            raw = env_master.encode("utf-8")
        elif db_path != ":memory:":
            raw = _load_or_create_db_key(db_path)
        else:
            raw = os.urandom(32)

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"OathWard-HITL-PatchKey-v1",
    ).derive(raw)


def _encrypt_patch(key: bytes, payload: dict[str, Any], aad: bytes) -> tuple[str, str]:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(12)
    pt = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ct = AESGCM(key).encrypt(nonce, pt, aad)
    return base64.b64encode(nonce).decode("ascii"), base64.b64encode(ct).decode("ascii")


def _decrypt_patch(key: bytes, nonce_b64: str, ct_b64: str, aad: bytes) -> dict[str, Any]:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = base64.b64decode(nonce_b64.encode("ascii"))
    ct = base64.b64decode(ct_b64.encode("ascii"))
    pt = AESGCM(key).decrypt(nonce, ct, aad)
    data = json.loads(pt.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Corrupted HITL encrypted patch payload")
    return data


def _parse_iso_utc(raw: str | None) -> dt.datetime | None:
    if not raw:
        return None
    try:
        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def _resolve_db_path(db_path: str | Path | None, state_dir: str | Path | None) -> str:
    if db_path is not None:
        raw = str(db_path).strip()
        return raw if raw else ":memory:"
    if state_dir is not None:
        return str(Path(state_dir) / "hitl_queue.db")
    env_state_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
    if env_state_dir:
        return str(Path(env_state_dir) / "hitl_queue.db")
    return ":memory:"


@dataclass
class HITLReviewCard:
    review_id: str
    batch_id: str
    span_kind: str
    confidence: float
    language: str
    masked_excerpt: str
    span_sha256: str
    status: Literal["pending_masked", "approved_mask", "released_clinical"] = "pending_masked"
    created_at_utc: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())
    resolved_at_utc: str | None = None
    reviewer_role: str | None = None
    decision_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HITLReviewQueue:
    """Thread-safe SQLite-WAL-backed fail-closed review queue for uncertain spans."""

    def __init__(
        self,
        low_conf: float = 0.45,
        high_conf: float = 0.85,
        *,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
        sla_warning_seconds: float = DEFAULT_SLA_WARNING_SECONDS,
        sla_critical_seconds: float = DEFAULT_SLA_CRITICAL_SECONDS,
        worm_ledger: Any | None = None,
        encryption_key: bytes | None = None,
    ) -> None:
        if isinstance(sla_warning_seconds, bool) or sla_warning_seconds < 0:
            raise ValueError("sla_warning_seconds must be a non-negative number")
        if isinstance(sla_critical_seconds, bool) or sla_critical_seconds < sla_warning_seconds:
            raise ValueError("sla_critical_seconds must be >= sla_warning_seconds")
        self.low_conf = low_conf
        self.high_conf = high_conf
        self.sla_warning_seconds = float(sla_warning_seconds)
        self.sla_critical_seconds = float(sla_critical_seconds)
        self._worm_ledger = worm_ledger
        self._patch_key_override = encryption_key
        self._patch_key: bytes | None = None
        self._db_path = _resolve_db_path(db_path, state_dir)
        self._lock = threading.Lock()
        self._conn = self._open_db(self._db_path)

    @property
    def db_path(self) -> str:
        return self._db_path

    def _get_patch_key(self) -> bytes:
        if self._patch_key is None:
            self._patch_key = _derive_patch_key(self._patch_key_override, db_path=self._db_path)
        return self._patch_key

    def _active_worm(self) -> Any | None:
        return self._worm_ledger if self._worm_ledger is not None else _GLOBAL_WORM

    @staticmethod
    def _open_db(db_path: str) -> sqlite3.Connection:
        if db_path != ":memory:":
            parent = Path(db_path).parent
            parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hitl_cards (
                review_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                span_kind TEXT NOT NULL,
                confidence REAL NOT NULL,
                language TEXT NOT NULL,
                masked_excerpt TEXT NOT NULL,
                span_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                resolved_at_utc TEXT,
                reviewer_role TEXT,
                decision_note TEXT,
                patch_nonce_b64 TEXT,
                patch_ct_b64 TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_hitl_cards_status_batch "
            "ON hitl_cards(status, batch_id, created_at_utc)"
        )
        conn.commit()
        return conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "HITLReviewQueue":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def should_queue(self, confidence: float) -> bool:
        return self.low_conf <= confidence <= self.high_conf

    def _enrich_card_dict(self, row: sqlite3.Row, now_utc: dt.datetime | None = None) -> dict[str, Any]:
        status = str(row["status"])
        created_at = str(row["created_at_utc"])
        resolved_at = row["resolved_at_utc"]
        created_dt = _parse_iso_utc(created_at)
        ref_dt = (
            _parse_iso_utc(str(resolved_at))
            if status != "pending_masked" and resolved_at
            else (now_utc or dt.datetime.now(dt.timezone.utc))
        )
        if ref_dt is not None and ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=dt.timezone.utc)
        age_seconds = 0.0
        if created_dt is not None and ref_dt is not None:
            age_seconds = round(max(0.0, (ref_dt - created_dt).total_seconds()), 3)

        is_pending = status == "pending_masked"
        sla_warning = is_pending and age_seconds >= self.sla_warning_seconds
        sla_breached = is_pending and age_seconds >= self.sla_critical_seconds
        if not is_pending:
            sla_level = "resolved"
        elif sla_breached:
            sla_level = "critical"
        elif sla_warning:
            sla_level = "warning"
        else:
            sla_level = "ok"

        return {
            "review_id": str(row["review_id"]),
            "batch_id": str(row["batch_id"]),
            "span_kind": str(row["span_kind"]),
            "confidence": float(row["confidence"]),
            "language": str(row["language"]),
            "masked_excerpt": str(row["masked_excerpt"]),
            "span_sha256": str(row["span_sha256"]),
            "status": status,
            "created_at_utc": created_at,
            "resolved_at_utc": resolved_at,
            "reviewer_role": row["reviewer_role"],
            "decision_note": row["decision_note"],
            "age_seconds": age_seconds,
            "sla_warning": sla_warning,
            "sla_breached": sla_breached,
            "sla_level": sla_level,
            "has_encrypted_patch": bool(row["patch_nonce_b64"] and row["patch_ct_b64"]),
        }

    def enqueue(
        self,
        batch_id: str,
        span_kind: str,
        confidence: float,
        language: str,
        raw_span_text: str,
        masked_excerpt: str,
        *,
        start_offset: int | None = None,
        end_offset: int | None = None,
        source_doc_sha256: str | None = None,
        created_at_utc: str | None = None,
    ) -> HITLReviewCard:
        if (start_offset is None) != (end_offset is None):
            raise ValueError("start_offset and end_offset must both be provided or both be None")
        if start_offset is not None and end_offset is not None:
            if (
                isinstance(start_offset, bool)
                or isinstance(end_offset, bool)
                or not isinstance(start_offset, int)
                or not isinstance(end_offset, int)
            ):
                raise ValueError("start_offset and end_offset must be integers")
            if start_offset < 0 or end_offset < start_offset:
                raise ValueError("Offsets must satisfy 0 <= start_offset <= end_offset")

        review_id = f"HITL-{uuid.uuid4().hex[:10].upper()}"
        digest = hashlib.sha256(raw_span_text.encode("utf-8")).hexdigest()
        # Ensure raw span never leaks inside masked_excerpt
        if raw_span_text:
            safe_excerpt = masked_excerpt.replace(raw_span_text, f"[{span_kind}:PENDING_REVIEW]")
        else:
            safe_excerpt = masked_excerpt
        created_ts = created_at_utc or dt.datetime.now(dt.timezone.utc).isoformat()
        card = HITLReviewCard(
            review_id=review_id,
            batch_id=batch_id,
            span_kind=span_kind,
            confidence=round(float(confidence), 3),
            language=language,
            masked_excerpt=safe_excerpt[:240],
            span_sha256=digest,
            created_at_utc=created_ts,
        )

        # Store raw span and offsets strictly encrypted via AES-256-GCM (zero raw PHI in plaintext SQLite)
        patch_payload = {
            "review_id": review_id,
            "batch_id": batch_id,
            "span_kind": span_kind,
            "span_sha256": digest,
            "raw_span_text": raw_span_text,
            "start_offset": int(start_offset) if start_offset is not None else None,
            "end_offset": int(end_offset) if end_offset is not None else None,
            "source_doc_sha256": source_doc_sha256,
        }
        aad = f"{review_id}|{batch_id}|{digest}".encode("utf-8")
        nonce_b64, ct_b64 = _encrypt_patch(self._get_patch_key(), patch_payload, aad)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hitl_cards (
                    review_id, batch_id, span_kind, confidence, language,
                    masked_excerpt, span_sha256, status, created_at_utc,
                    resolved_at_utc, reviewer_role, decision_note,
                    patch_nonce_b64, patch_ct_b64
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card.review_id,
                    card.batch_id,
                    card.span_kind,
                    card.confidence,
                    card.language,
                    card.masked_excerpt,
                    card.span_sha256,
                    card.status,
                    card.created_at_utc,
                    None,
                    None,
                    None,
                    nonce_b64,
                    ct_b64,
                ),
            )
            self._conn.commit()
        return card

    @staticmethod
    def _validate_pagination(limit: int | None, offset: int) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")

    def list_all(
        self,
        batch_id: str | None = None,
        status: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        *,
        now_utc: dt.datetime | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_pagination(limit, offset)
        if limit == 0:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if batch_id is not None:
            clauses.append("batch_id = ?")
            params.append(batch_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM hitl_cards {where_sql} ORDER BY created_at_utc ASC, rowid ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            sql += " LIMIT -1 OFFSET ?"
            params.append(offset)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._enrich_card_dict(r, now_utc=now_utc) for r in rows]

    def list_pending(
        self,
        batch_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        *,
        now_utc: dt.datetime | None = None,
    ) -> list[dict[str, Any]]:
        return self.list_all(
            batch_id=batch_id,
            status="pending_masked",
            limit=limit,
            offset=offset,
            now_utc=now_utc,
        )

    def _append_worm_resolution(self, card_dict: dict[str, Any], decision: str) -> None:
        worm = self._active_worm()
        if worm is None:
            return
        note_text = str(card_dict.get("decision_note") or "")
        summary = {
            "review_id": card_dict["review_id"],
            "batch_id": card_dict["batch_id"],
            "span_kind": card_dict["span_kind"],
            "span_sha256": card_dict["span_sha256"],
            "decision": decision,
            "status": card_dict["status"],
            "reviewer_role": card_dict["reviewer_role"],
            "resolved_at_utc": card_dict["resolved_at_utc"],
            "has_decision_note": bool(note_text),
            "decision_note_sha256": hashlib.sha256(note_text.encode("utf-8")).hexdigest() if note_text else None,
        }
        worm.append("HITL_REVIEW_RESOLVED", summary)

    def resolve(
        self,
        review_id: str,
        decision: Literal["approve_mask", "release_clinical"],
        reviewer_role: str = "DPO",
        note: str = "",
    ) -> dict[str, Any] | None:
        if decision not in ("approve_mask", "release_clinical"):
            raise ValueError("decision must be 'approve_mask' or 'release_clinical'")
        new_status = "approved_mask" if decision == "approve_mask" else "released_clinical"
        resolved_at = dt.datetime.now(dt.timezone.utc).isoformat()
        clean_note = note[:200]
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE hitl_cards
                SET status = ?, resolved_at_utc = ?, reviewer_role = ?, decision_note = ?
                WHERE review_id = ?
                """,
                (new_status, resolved_at, reviewer_role, clean_note, review_id),
            )
            if cur.rowcount == 0:
                return None
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM hitl_cards WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if row is None:
            return None
        card_dict = self._enrich_card_dict(row)
        self._append_worm_resolution(card_dict, decision)
        return card_dict

    def batch_resolve(
        self,
        item_ids: Sequence[str],
        decision: Literal["approve_mask", "release_clinical"],
        reviewer: str = "DPO",
        note: str = "",
        *,
        reviewer_role: str | None = None,
    ) -> dict[str, Any]:
        """Atomically resolve multiple HITL review items and record each in WORM ledger."""
        if isinstance(item_ids, (str, bytes)):
            raise TypeError("item_ids must be a sequence of review ID strings, not str or bytes")
        if decision not in ("approve_mask", "release_clinical"):
            raise ValueError("decision must be 'approve_mask' or 'release_clinical'")
        effective_reviewer = reviewer_role if reviewer_role is not None else reviewer
        new_status = "approved_mask" if decision == "approve_mask" else "released_clinical"
        resolved_at = dt.datetime.now(dt.timezone.utc).isoformat()
        clean_note = note[:200]
        unique_ids = list(dict.fromkeys(str(i) for i in item_ids))

        resolved_dicts: list[dict[str, Any]] = []
        not_found: list[str] = []
        with self._lock:
            try:
                for rid in unique_ids:
                    cur = self._conn.execute(
                        """
                        UPDATE hitl_cards
                        SET status = ?, resolved_at_utc = ?, reviewer_role = ?, decision_note = ?
                        WHERE review_id = ?
                        """,
                        (new_status, resolved_at, effective_reviewer, clean_note, rid),
                    )
                    if cur.rowcount == 0:
                        not_found.append(rid)
                        continue
                    row = self._conn.execute(
                        "SELECT * FROM hitl_cards WHERE review_id = ?",
                        (rid,),
                    ).fetchone()
                    if row is not None:
                        resolved_dicts.append(self._enrich_card_dict(row))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        for card_dict in resolved_dicts:
            self._append_worm_resolution(card_dict, decision)

        return {
            "decision": decision,
            "reviewer_role": effective_reviewer,
            "resolved_count": len(resolved_dicts),
            "resolved": resolved_dicts,
            "not_found": not_found,
        }

    def release_clinical(
        self,
        review_id: str,
        reviewer_role: str = "DPO",
        note: str = "",
        *,
        base_text: str | None = None,
        signer: Any | None = None,
    ) -> dict[str, Any] | None:
        """Resolve a card as released_clinical and optionally emit a PQ-signed updated artifact."""
        resolved = self.resolve(review_id, "release_clinical", reviewer_role=reviewer_role, note=note)
        if resolved is None:
            return None
        if base_text is not None:
            artifact = self.export_re_signed_artifact(
                resolved["batch_id"],
                masked_text=base_text,
                signer=signer,
            )
            resolved["artifact"] = artifact
            resolved["updated_text"] = artifact.get("updated_text")
        return resolved

    def _decrypt_row_patch(self, row: sqlite3.Row) -> dict[str, Any] | None:
        nonce_b64 = row["patch_nonce_b64"]
        ct_b64 = row["patch_ct_b64"]
        if not nonce_b64 or not ct_b64:
            return None
        aad = f"{row['review_id']}|{row['batch_id']}|{row['span_sha256']}".encode("utf-8")
        return _decrypt_patch(self._get_patch_key(), str(nonce_b64), str(ct_b64), aad)

    def get_patch_record(self, review_id: str, *, allow_pending: bool = False) -> dict[str, Any] | None:
        """Decrypt the stored patch-offset record (fails closed unless released_clinical)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM hitl_cards WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if row is None:
            return None
        if not allow_pending and str(row["status"]) != "released_clinical":
            raise PermissionError("Patch record cannot be decrypted before clinical release approval")
        return self._decrypt_row_patch(row)

    def export_re_signed_artifact(
        self,
        batch_id: str,
        masked_text: str | None = None,
        *,
        signer: Any | None = None,
    ) -> dict[str, Any]:
        """Re-apply approved span decisions using encrypted patches and emit a PQ-signed artifact."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM hitl_cards WHERE batch_id = ? ORDER BY created_at_utc ASC, rowid ASC",
                (batch_id,),
            ).fetchall()

        released_ids: list[str] = []
        approved_mask_ids: list[str] = []
        pending_ids: list[str] = []
        patch_summary: list[dict[str, Any]] = []
        offset_ops: list[tuple[int, int, str, str, str, str]] = []
        fallback_released: list[tuple[str, str, str, int]] = []
        entries: list[dict[str, Any]] = []

        for idx, row in enumerate(rows):
            rid = str(row["review_id"])
            status = str(row["status"])
            kind = str(row["span_kind"])
            if status == "released_clinical":
                released_ids.append(rid)
            elif status == "approved_mask":
                approved_mask_ids.append(rid)
            else:
                pending_ids.append(rid)

            patch = self._decrypt_row_patch(row)
            if patch is None:
                patch_summary.append({"review_id": rid, "status": status, "applied": False, "method": "no_patch"})
                continue

            raw_span = str(patch.get("raw_span_text", ""))
            start_off = patch.get("start_offset")
            end_off = patch.get("end_offset")
            has_offsets = isinstance(start_off, int) and isinstance(end_off, int) and 0 <= start_off <= end_off
            entries.append({
                "idx": idx,
                "rid": rid,
                "status": status,
                "kind": kind,
                "raw_span": raw_span,
                "start_off": start_off if has_offsets else None,
                "end_off": end_off if has_offsets else None,
                "has_offsets": has_offsets,
            })

        # Compute per-kind occurrence index in document order (offsets first, then creation order)
        # so fallback placeholder substitution NEVER unmasks an earlier masked span of the same kind.
        by_kind: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            by_kind.setdefault(entry["kind"], []).append(entry)
        kind_occ_index: dict[str, int] = {}
        for kind_entries in by_kind.values():
            kind_entries.sort(
                key=lambda e: (
                    0 if e["has_offsets"] else 1,
                    e["start_off"] if e["has_offsets"] else 0,
                    e["end_off"] if e["has_offsets"] else 0,
                    e["idx"],
                )
            )
            for occ, e in enumerate(kind_entries):
                kind_occ_index[e["rid"]] = occ

        for entry in entries:
            rid = entry["rid"]
            status = entry["status"]
            kind = entry["kind"]
            raw_span = entry["raw_span"]
            if entry["has_offsets"]:
                offset_ops.append((entry["start_off"], entry["end_off"], rid, status, kind, raw_span))
            elif status == "released_clinical":
                fallback_released.append((rid, kind, raw_span, kind_occ_index[rid]))
            else:
                patch_summary.append({"review_id": rid, "status": status, "applied": False, "method": "kept_masked"})

        updated_text: str | None = masked_text
        applied_count = 0
        if updated_text is not None:
            # Track exact offset ops already applied on updated_text so we only adjust fallback indices
            # for spans whose placeholders were already removed by exact offset replacement.
            offset_applied_by_kind_occ: dict[str, set[int]] = {}
            offset_ops.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for start_off, end_off, rid, status, kind, raw_span in offset_ops:
                pending_ph = f"[{kind}:PENDING_REVIEW]"
                mask_ph = f"[{kind}]"
                target_ph = pending_ph if status == "pending_masked" else mask_ph
                in_bounds = end_off <= len(updated_text)
                cur_slice = updated_text[start_off:end_off] if in_bounds else None
                if status == "released_clinical":
                    if cur_slice in (raw_span, pending_ph, mask_ph):
                        updated_text = updated_text[:start_off] + raw_span + updated_text[end_off:]
                        applied_count += 1
                        offset_applied_by_kind_occ.setdefault(kind, set()).add(kind_occ_index[rid])
                        patch_summary.append({
                            "review_id": rid,
                            "status": status,
                            "applied": True,
                            "method": "offset",
                            "start_offset": start_off,
                            "end_offset": end_off,
                        })
                    else:
                        fallback_released.append((rid, kind, raw_span, kind_occ_index[rid]))
                else:
                    # Fail-closed: if caller passed unmasked text, re-mask pending/approved_mask spans.
                    if cur_slice == raw_span and raw_span:
                        updated_text = updated_text[:start_off] + target_ph + updated_text[end_off:]
                        applied_count += 1
                        patch_summary.append({
                            "review_id": rid,
                            "status": status,
                            "applied": True,
                            "method": "offset_remasked",
                            "start_offset": start_off,
                            "end_offset": end_off,
                        })
                    else:
                        patch_summary.append({
                            "review_id": rid,
                            "status": status,
                            "applied": False,
                            "method": "kept_masked",
                        })

            # Apply fallback placeholder replacements in descending occurrence order so earlier
            # occurrence indices stay stable and masked siblings are never hijacked.
            fallback_released.sort(key=lambda item: item[3], reverse=True)
            for rid, kind, raw_span, orig_occ in fallback_released:
                removed_before = sum(
                    1 for i in offset_applied_by_kind_occ.get(kind, set()) if i < orig_occ
                )
                target_occ = orig_occ - removed_before
                pat = re.compile(rf"\[{re.escape(kind)}(?::PENDING_REVIEW)?\]")
                matches = list(pat.finditer(updated_text))
                if 0 <= target_occ < len(matches):
                    m = matches[target_occ]
                    method = "placeholder_pending" if ":PENDING_REVIEW]" in m.group(0) else "placeholder"
                    updated_text = updated_text[: m.start()] + raw_span + updated_text[m.end() :]
                    applied_count += 1
                    patch_summary.append({"review_id": rid, "status": "released_clinical", "applied": True, "method": method})
                else:
                    patch_summary.append({"review_id": rid, "status": "released_clinical", "applied": False, "method": "unapplied"})
        else:
            for start_off, end_off, rid, status, _kind, _raw_span in offset_ops:
                patch_summary.append({
                    "review_id": rid,
                    "status": status,
                    "applied": False,
                    "method": "metadata_only",
                    "start_offset": start_off,
                    "end_offset": end_off,
                })
            for rid, _kind, _raw_span, _occ in fallback_released:
                patch_summary.append({"review_id": rid, "status": "released_clinical", "applied": False, "method": "metadata_only"})

        if signer is None:
            from src.governance.pq_crypto import get_default_pq_signer

            active_signer = get_default_pq_signer()
        else:
            active_signer = signer

        metadata = {
            "schema": "oathward.hitl.resigned-artifact/v1",
            "batch_id": batch_id,
            "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "updated_text_sha256": (
                hashlib.sha256(updated_text.encode("utf-8")).hexdigest()
                if updated_text is not None
                else None
            ),
            "total_cards": len(rows),
            "released_review_ids": released_ids,
            "approved_mask_review_ids": approved_mask_ids,
            "pending_review_ids": pending_ids,
            "patches_applied_count": applied_count,
            "zero_phi_metadata": True,
        }
        pq_signature = active_signer.sign_json(metadata)

        worm = self._active_worm()
        if worm is not None:
            worm.append("HITL_ARTIFACT_RESIGNED", {
                "batch_id": batch_id,
                "updated_text_sha256": metadata["updated_text_sha256"],
                "released_count": len(released_ids),
                "approved_mask_count": len(approved_mask_ids),
                "pending_count": len(pending_ids),
                "patches_applied_count": applied_count,
            })

        result: dict[str, Any] = {
            "metadata": metadata,
            "pq_signature": pq_signature,
            "patch_summary": patch_summary,
        }
        if updated_text is not None:
            result["updated_text"] = updated_text
        return result

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM hitl_cards")
            self._conn.commit()


def create_persistent_hitl_queue(db_path: str | Path, **kwargs: Any) -> HITLReviewQueue:
    """Create a SQLite-WAL-backed HITLReviewQueue at the specified path."""
    return HITLReviewQueue(db_path=db_path, **kwargs)
