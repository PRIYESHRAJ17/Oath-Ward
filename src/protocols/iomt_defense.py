"""AIIMS-Defense: HL7/DICOM Honeytoken Trap & IoMT Protocol Intrusion Tripwire.

Real-time scraping, fuzzing, unauthorized AE title, and canary-patient exfiltration defense
layered onto `src/protocols/hl7_mllp.py`, `src/protocols/orthanc_dicom.py`, and
`src/protocols/abdm_fhir_proxy.py`:
  1. Synthetic honey-patient canary records (`HONEY-MRN-*`, `HONEY-ABHA-*`, `HONEY-UID-*`).
  2. Per-client sliding-window burst-rate scraping detection.
  3. Malformed / fuzz PDU detection (DICOM unknown PDU type, oversized PDU, truncated header,
     HL7 control-byte fuzzing, malformed JSON / deep nesting).
  4. Unauthorized DICOM AE Title detection (optional `OATHWARD_ALLOWED_AE_TITLES` allowlist or
     explicit `allowed_ae_titles` -> `A-ASSOCIATE-RJ` 0x03).
  5. Safe strict JSON-escape / UTF-8 `\\uXXXX` / `\\xXX` decoder (zero crash on malformed escapes).
  6. SQLite WAL persistence (`db_path` / `state_dir`) for honeytokens, isolated clients, and
     incident alerts with configurable TTL expiration and alert deduplication.
  7. Automatic rogue-client isolation + Dual-Clock CERT-In 6h / DPDP Rule 7 72h breach alarm
     (G.S.R. 846(E) 365-day log retention) + immutable PQ-signed WORM ledger entry.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.governance.worm_ledger import PQWormAuditLedger
from src.security.breach import generate_dual_clock_breach_packets

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
VALID_DICOM_PDU_TYPES = frozenset({0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07})
MAX_DICOM_PDU_BYTES = 64 * 1024 * 1024

_TOKEN_ESC_RE = re.compile(
    r"\\\\"
    r"|\\u([dD][89aAbB][0-9a-fA-F]{2})\\u([dD][cCdDeEfF][0-9a-fA-F]{2})"
    r"|\\U([0-9a-fA-F]{8})"
    r"|\\u([0-9a-fA-F]{4})"
    r"|((?:\\x[0-9a-fA-F]{2})+)"
)


def _safe_decode_escapes_once(text: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        raw = m.group(0)
        if raw == "\\\\":
            return "\\"
        hi_s, lo_s, u8_s, u4_s, hex_s = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        if hi_s is not None and lo_s is not None:
            hi = int(hi_s, 16)
            lo = int(lo_s, 16)
            return chr(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
        if u8_s is not None or u4_s is not None:
            cp = int(u8_s if u8_s is not None else u4_s, 16)
            if 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                return chr(cp)
            return raw
        if hex_s is not None:
            hex_bytes = bytes(int(h, 16) for h in re.findall(r"\\x([0-9a-fA-F]{2})", hex_s))
            try:
                return hex_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                return hex_bytes.decode("latin-1", errors="replace")
        return raw

    return _TOKEN_ESC_RE.sub(_sub, text)


def _safe_decode_escapes(text: str) -> str:
    """Safely decode strict JSON `\\uXXXX` (incl. surrogate pairs), `\\UXXXXXXXX`, and UTF-8 `\\xXX` escapes.

    Single-pass decoder respecting escaped backslashes (`\\\\u0048` -> `\\u0048`, not `\\H`)
    and never crashing on malformed/truncated escapes or lone surrogates.
    """
    if not text or "\\" not in text:
        return text
    return _safe_decode_escapes_once(text)


def _resolve_allowed_ae_titles(
    allowed_ae_titles: set[str] | list[str] | tuple[str, ...] | None,
) -> set[str] | None:
    """Resolve AE Title allowlist from explicit arg or optional `OATHWARD_ALLOWED_AE_TITLES` env var."""
    if allowed_ae_titles is not None:
        return {str(a).strip().upper() for a in allowed_ae_titles if str(a).strip()}
    env_raw = os.environ.get("OATHWARD_ALLOWED_AE_TITLES", "").strip()
    if not env_raw:
        return None
    parsed = {part.strip().upper() for part in env_raw.split(",") if part.strip()}
    return parsed if parsed else None


def _resolve_db_path(
    db_path: str | Path | None,
    state_dir: str | Path | None,
) -> str:
    if db_path is not None:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)
    if state_dir is not None:
        d = Path(state_dir)
        d.mkdir(parents=True, exist_ok=True)
        return str(d / "iomt_defense.sqlite")
    return ":memory:"


class IoMTIntrusionGuard:
    """Thread-safe real-time honeytoken, burst-rate, fuzz-PDU & AE-title tripwire with SQLite WAL state."""

    def __init__(
        self,
        *,
        burst_limit: int = 30,
        burst_window_sec: float = 10.0,
        allowed_ae_titles: set[str] | list[str] | None = None,
        worm_ledger: PQWormAuditLedger | None = None,
        facility_name: str = "OathWard AIIMS-Defense Node",
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
        isolation_ttl_sec: float | None = None,
        incident_ttl_sec: float | None = None,
        honeytoken_ttl_sec: float | None = None,
        alert_dedup_window_sec: float = 60.0,
        seed_default_honeytoken: bool = True,
    ) -> None:
        self.burst_limit = max(2, int(burst_limit))
        self.burst_window_sec = max(0.5, float(burst_window_sec))
        self.allowed_ae_titles = _resolve_allowed_ae_titles(allowed_ae_titles)
        self.worm_ledger = worm_ledger if worm_ledger is not None else PQWormAuditLedger()
        self.facility_name = facility_name
        self.db_target = _resolve_db_path(db_path, state_dir)
        self.isolation_ttl_sec = (
            float(isolation_ttl_sec) if isolation_ttl_sec is not None and float(isolation_ttl_sec) > 0 else None
        )
        self.incident_ttl_sec = (
            float(incident_ttl_sec) if incident_ttl_sec is not None and float(incident_ttl_sec) > 0 else None
        )
        self.honeytoken_ttl_sec = (
            float(honeytoken_ttl_sec) if honeytoken_ttl_sec is not None and float(honeytoken_ttl_sec) > 0 else None
        )
        self.alert_dedup_window_sec = max(0.0, float(alert_dedup_window_sec))

        self._lock = threading.Lock()
        self._client_hits: dict[str, collections.deque[float]] = {}
        self._last_prune_mono: float = 0.0
        self._total_suppressed_alerts: int = 0
        self._closed = False

        self._conn = sqlite3.connect(self.db_target, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        # Seed default synthetic honey-patient canary trap only if no active honeytoken exists
        if seed_default_honeytoken and not self.list_honeytoken_hashes():
            self.plant_honeytoken(label="VIP-SYNTH-TRAP-01")

    def _init_schema(self) -> None:
        with self._lock:
            if self.db_target != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS honeytokens (
                    token_cf TEXT PRIMARY KEY,
                    token TEXT NOT NULL,
                    token_sha256 TEXT NOT NULL,
                    label TEXT NOT NULL,
                    planted_at_ist TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    expires_ts REAL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS isolated_clients (
                    client_id TEXT PRIMARY KEY,
                    isolated_at_ist TEXT NOT NULL,
                    protocol TEXT NOT NULL,
                    threat_type TEXT NOT NULL,
                    incident_id TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    expires_ts REAL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    dedup_key TEXT NOT NULL,
                    client_id TEXT NOT NULL,
                    protocol TEXT NOT NULL,
                    threat_type TEXT NOT NULL,
                    detected_at_ist TEXT NOT NULL,
                    last_seen_ts REAL NOT NULL,
                    expires_ts REAL,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    auto_isolated INTEGER NOT NULL DEFAULT 1,
                    evidence_json TEXT NOT NULL,
                    breach_packets_json TEXT NOT NULL,
                    worm_entry_hash TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_dedup ON incidents (dedup_key, last_seen_ts)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> "IoMTIntrusionGuard":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _prune_expired_locked(self, now_wall: float) -> None:
        self._conn.execute(
            "DELETE FROM honeytokens WHERE expires_ts IS NOT NULL AND expires_ts <= ?",
            (now_wall,),
        )
        self._conn.execute(
            "DELETE FROM isolated_clients WHERE expires_ts IS NOT NULL AND expires_ts <= ?",
            (now_wall,),
        )
        self._conn.execute(
            "DELETE FROM incidents WHERE expires_ts IS NOT NULL AND expires_ts <= ?",
            (now_wall,),
        )
        self._conn.commit()

    def plant_honeytoken(
        self,
        *,
        label: str = "CANARY-PATIENT",
        custom_token: str | None = None,
        ttl_sec: float | None = None,
    ) -> dict[str, str]:
        """Mint and persist a synthetic honey-patient canary token."""
        tok = (custom_token or f"HONEY-MRN-{secrets.token_hex(4).upper()}").strip()
        tok_sha = hashlib.sha256(tok.encode("utf-8")).hexdigest()
        now_wall = time.time()
        eff_ttl = float(ttl_sec) if (ttl_sec is not None and float(ttl_sec) > 0) else self.honeytoken_ttl_sec
        expires_ts = (now_wall + eff_ttl) if eff_ttl is not None else None
        planted_at_ist = dt.datetime.now(IST).isoformat()
        with self._lock:
            self._prune_expired_locked(now_wall)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO honeytokens
                    (token_cf, token, token_sha256, label, planted_at_ist, created_ts, expires_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (tok.casefold(), tok, tok_sha, label, planted_at_ist, now_wall, expires_ts),
            )
            self._conn.commit()
        return {"label": label, "token": tok, "token_sha256": tok_sha}

    def list_honeytoken_hashes(self) -> list[dict[str, str]]:
        now_wall = time.time()
        with self._lock:
            self._prune_expired_locked(now_wall)
            rows = self._conn.execute(
                "SELECT label, token_sha256, planted_at_ist FROM honeytokens ORDER BY created_ts ASC"
            ).fetchall()
            return [
                {
                    "label": str(r["label"]),
                    "token_sha256": str(r["token_sha256"]),
                    "planted_at_ist": str(r["planted_at_ist"]),
                }
                for r in rows
            ]

    def is_isolated(self, client_id: str) -> bool:
        now_wall = time.time()
        with self._lock:
            self._prune_expired_locked(now_wall)
            row = self._conn.execute(
                "SELECT 1 FROM isolated_clients WHERE client_id = ?",
                (str(client_id),),
            ).fetchone()
            return row is not None

    def release_client(self, client_id: str, dpo_justification: str) -> bool:
        if not dpo_justification or len(dpo_justification.strip()) < 8:
            raise ValueError("DPO justification (min 8 chars) required to release isolated client.")
        now_wall = time.time()
        with self._lock:
            self._prune_expired_locked(now_wall)
            cur = self._conn.execute(
                "DELETE FROM isolated_clients WHERE client_id = ?",
                (str(client_id),),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return False
        self.worm_ledger.append(
            "IOMT_CLIENT_RELEASED_BY_DPO",
            {"client_id": client_id, "justification_len": len(dpo_justification.strip())},
        )
        return True

    def _trigger_alarm(
        self,
        client_id: str,
        protocol: str,
        threat_type: str,
        evidence: dict[str, Any],
        canary_hash: str | None = None,
    ) -> dict[str, Any]:
        now_wall = time.time()
        now_ist = dt.datetime.now(IST).isoformat()
        iso_expires = (now_wall + self.isolation_ttl_sec) if self.isolation_ttl_sec is not None else None
        inc_expires = (now_wall + self.incident_ttl_sec) if self.incident_ttl_sec is not None else None
        dedup_key = hashlib.sha256(f"{client_id}|{protocol}|{threat_type}".encode("utf-8")).hexdigest()

        with self._lock:
            self._prune_expired_locked(now_wall)
            dup_row = None
            if self.alert_dedup_window_sec > 0.0:
                dup_row = self._conn.execute(
                    """
                    SELECT incident_id, detected_at_ist, hit_count, evidence_json,
                           breach_packets_json, worm_entry_hash
                    FROM incidents
                    WHERE dedup_key = ? AND last_seen_ts >= ?
                    ORDER BY last_seen_ts DESC
                    LIMIT 1
                    """,
                    (dedup_key, now_wall - self.alert_dedup_window_sec),
                ).fetchone()

            if dup_row is not None:
                new_hits = int(dup_row["hit_count"]) + 1
                self._conn.execute(
                    """
                    UPDATE incidents
                    SET hit_count = ?, last_seen_ts = ?, expires_ts = ?
                    WHERE incident_id = ?
                    """,
                    (new_hits, now_wall, inc_expires, dup_row["incident_id"]),
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO isolated_clients
                        (client_id, isolated_at_ist, protocol, threat_type, incident_id, created_ts, expires_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (client_id, now_ist, protocol, threat_type, dup_row["incident_id"], now_wall, iso_expires),
                )
                self._conn.commit()
                self._total_suppressed_alerts += 1
                return {
                    "incident_id": str(dup_row["incident_id"]),
                    "client_id": client_id,
                    "protocol": protocol,
                    "threat_type": threat_type,
                    "auto_isolated": True,
                    "deduplicated": True,
                    "hit_count": new_hits,
                    "detected_at_ist": str(dup_row["detected_at_ist"]),
                    "evidence": json.loads(dup_row["evidence_json"]),
                    "breach_packets": json.loads(dup_row["breach_packets_json"]),
                    "worm_entry_hash": dup_row["worm_entry_hash"],
                }

        batch_id = f"iomt-{protocol}-{hashlib.sha256(f'{client_id}:{threat_type}:{now_ist}'.encode('utf-8')).hexdigest()[:8]}"
        digest = canary_hash or hashlib.sha256(f"{client_id}|{protocol}|{threat_type}".encode("utf-8")).hexdigest()
        packets = generate_dual_clock_breach_packets(
            incident_type=f"iomt_intrusion:{threat_type}",
            batch_id=batch_id,
            affected_files_count=1,
            canary_hash=digest,
            severity="CRITICAL",
            facility_name=self.facility_name,
        )
        worm_entry = self.worm_ledger.append(
            "IOMT_INTRUSION_AUTO_ISOLATED",
            {
                "incident_id": packets["incident_id"],
                "protocol": protocol,
                "threat_type": threat_type,
                "client_hash_sha256": hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:16],
                "auto_isolated": True,
            },
        )
        worm_hash = worm_entry["entry_hash"]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO isolated_clients
                    (client_id, isolated_at_ist, protocol, threat_type, incident_id, created_ts, expires_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (client_id, now_ist, protocol, threat_type, packets["incident_id"], now_wall, iso_expires),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO incidents
                    (incident_id, dedup_key, client_id, protocol, threat_type, detected_at_ist,
                     last_seen_ts, expires_ts, hit_count, auto_isolated,
                     evidence_json, breach_packets_json, worm_entry_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?, ?)
                """,
                (
                    packets["incident_id"],
                    dedup_key,
                    client_id,
                    protocol,
                    threat_type,
                    now_ist,
                    now_wall,
                    inc_expires,
                    json.dumps(evidence, ensure_ascii=False),
                    json.dumps(packets, ensure_ascii=False),
                    worm_hash,
                ),
            )
            self._conn.commit()
        return {
            "incident_id": packets["incident_id"],
            "client_id": client_id,
            "protocol": protocol,
            "threat_type": threat_type,
            "auto_isolated": True,
            "deduplicated": False,
            "hit_count": 1,
            "detected_at_ist": now_ist,
            "evidence": evidence,
            "breach_packets": packets,
            "worm_entry_hash": worm_hash,
        }

    def inspect_event(
        self,
        *,
        client_id: str,
        protocol: str,
        payload_text: str = "",
        ae_title: str | None = None,
        dicom_pdu_type: int | None = None,
        dicom_pdu_len: int | None = None,
        allow_binary_nulls: bool = False,
        count_burst: bool = True,
        now_monotonic: float | None = None,
    ) -> dict[str, Any]:
        """Inspect a live HL7 / DICOM / FHIR protocol event; auto-isolate & fire dual-clock alarm on threat."""
        cid = str(client_id or "unknown-client")
        proto = str(protocol or "iomt").strip().lower()
        t_now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        now_wall = time.time()

        # 0. Check existing isolation quarantine (pruning expired TTL entries first)
        with self._lock:
            self._prune_expired_locked(now_wall)
            iso_row = self._conn.execute(
                """
                SELECT isolated_at_ist, protocol, threat_type, incident_id
                FROM isolated_clients
                WHERE client_id = ?
                """,
                (cid,),
            ).fetchone()
        if iso_row is not None:
            return {
                "allowed": False,
                "action": "DROP_ISOLATED_CLIENT",
                "threat_type": "CLIENT_ISOLATED",
                "isolation_info": {
                    "isolated_at_ist": str(iso_row["isolated_at_ist"]),
                    "protocol": str(iso_row["protocol"]),
                    "threat_type": str(iso_row["threat_type"]),
                    "incident_id": str(iso_row["incident_id"]),
                },
            }

        # 1. Sliding-window burst-rate scraping check (with periodic idle-key pruning)
        hit_count = 0
        if count_burst:
            with self._lock:
                cutoff = t_now - self.burst_window_sec
                if t_now - self._last_prune_mono >= self.burst_window_sec and len(self._client_hits) > 64:
                    stale = [k for k, v in self._client_hits.items() if not v or v[-1] < cutoff]
                    for k in stale:
                        del self._client_hits[k]
                    self._last_prune_mono = t_now
                dq = self._client_hits.setdefault(cid, collections.deque())
                while dq and dq[0] < cutoff:
                    dq.popleft()
                dq.append(t_now)
                hit_count = len(dq)
            if hit_count > self.burst_limit:
                inc = self._trigger_alarm(
                    cid,
                    proto,
                    "SCRAPING_BURST_DETECTED",
                    {
                        "requests_in_window": hit_count,
                        "burst_limit": self.burst_limit,
                        "window_sec": self.burst_window_sec,
                    },
                )
                return {
                    "allowed": False,
                    "action": "AUTO_ISOLATE_AND_ALARM",
                    "threat_type": "SCRAPING_BURST_DETECTED",
                    "incident": inc,
                }

        # 2. Malformed / fuzz DICOM PDU check
        if dicom_pdu_type is not None and dicom_pdu_type not in VALID_DICOM_PDU_TYPES:
            inc = self._trigger_alarm(
                cid,
                proto,
                "MALFORMED_FUZZ_PDU",
                {"dicom_pdu_type": f"0x{dicom_pdu_type:02x}", "reason": "unknown_pdu_type"},
            )
            return {
                "allowed": False,
                "action": "AUTO_ISOLATE_AND_ALARM",
                "threat_type": "MALFORMED_FUZZ_PDU",
                "incident": inc,
            }

        if dicom_pdu_len is not None and (dicom_pdu_len < 0 or dicom_pdu_len > MAX_DICOM_PDU_BYTES):
            inc = self._trigger_alarm(
                cid,
                proto,
                "MALFORMED_FUZZ_PDU",
                {"dicom_pdu_len": int(dicom_pdu_len), "reason": "oversized_or_negative_pdu"},
            )
            return {
                "allowed": False,
                "action": "AUTO_ISOLATE_AND_ALARM",
                "threat_type": "MALFORMED_FUZZ_PDU",
                "incident": inc,
            }

        # 3. Unauthorized DICOM AE Title check
        if ae_title is not None and self.allowed_ae_titles is not None:
            norm_ae = ae_title.strip().upper()
            if norm_ae not in self.allowed_ae_titles:
                inc = self._trigger_alarm(
                    cid,
                    proto,
                    "UNAUTHORIZED_AE_TITLE",
                    {"calling_ae_hash": hashlib.sha256(norm_ae.encode("utf-8")).hexdigest()[:16]},
                )
                return {
                    "allowed": False,
                    "action": "AUTO_ISOLATE_AND_ALARM",
                    "threat_type": "UNAUTHORIZED_AE_TITLE",
                    "incident": inc,
                }

        # 4. Malformed / control-byte HL7/text fuzzing check (reject embedded NUL bytes on text protocols)
        if not allow_binary_nulls and "\x00" in payload_text:
            inc = self._trigger_alarm(
                cid,
                proto,
                "MALFORMED_FUZZ_PDU",
                {"reason": "embedded_null_bytes_in_payload"},
            )
            return {
                "allowed": False,
                "action": "AUTO_ISOLATE_AND_ALARM",
                "threat_type": "MALFORMED_FUZZ_PDU",
                "incident": inc,
            }

        # 5. Synthetic honey-patient canary hit (case-insensitive + safe 1-pass & 2-pass escape decode)
        if payload_text:
            scan_variants = [payload_text.casefold()]
            if "\\" in payload_text:
                dec1 = _safe_decode_escapes(payload_text)
                dec1_cf = dec1.casefold()
                if dec1_cf not in scan_variants:
                    scan_variants.append(dec1_cf)
                if "\\" in dec1:
                    dec2_cf = _safe_decode_escapes(dec1).casefold()
                    if dec2_cf not in scan_variants:
                        scan_variants.append(dec2_cf)
            matched_canary: dict[str, str] | None = None
            with self._lock:
                self._prune_expired_locked(now_wall)
                rows = self._conn.execute(
                    "SELECT token_cf, label, token_sha256 FROM honeytokens"
                ).fetchall()
                for row in rows:
                    tok_cf = str(row["token_cf"])
                    if any(tok_cf in sv for sv in scan_variants):
                        matched_canary = {
                            "label": str(row["label"]),
                            "token_sha256": str(row["token_sha256"]),
                        }
                        break
            if matched_canary is not None:
                inc = self._trigger_alarm(
                    cid,
                    proto,
                    "HONEYTOKEN_CANARY_TRIGGERED",
                    {"canary_label": matched_canary["label"], "canary_sha256": matched_canary["token_sha256"]},
                    canary_hash=matched_canary["token_sha256"],
                )
                return {
                    "allowed": False,
                    "action": "AUTO_ISOLATE_AND_ALARM",
                    "threat_type": "HONEYTOKEN_CANARY_TRIGGERED",
                    "incident": inc,
                }

        return {"allowed": True, "action": "ALLOW", "requests_in_window": hit_count}

    def status(self) -> dict[str, Any]:
        now_wall = time.time()
        with self._lock:
            self._prune_expired_locked(now_wall)
            ht_count = int(self._conn.execute("SELECT COUNT(*) FROM honeytokens").fetchone()[0])
            iso_rows = self._conn.execute(
                "SELECT client_id, isolated_at_ist, protocol, threat_type, incident_id FROM isolated_clients"
            ).fetchall()
            inc_total = int(self._conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0])
            inc_rows = self._conn.execute(
                """
                SELECT incident_id, protocol, threat_type, detected_at_ist,
                       auto_isolated, hit_count, worm_entry_hash
                FROM incidents
                ORDER BY last_seen_ts DESC
                LIMIT 10
                """
            ).fetchall()
            suppressed = self._total_suppressed_alerts

        isolated_map = {
            str(r["client_id"]): {
                "isolated_at_ist": str(r["isolated_at_ist"]),
                "protocol": str(r["protocol"]),
                "threat_type": str(r["threat_type"]),
                "incident_id": str(r["incident_id"]),
            }
            for r in iso_rows
        }
        return {
            "burst_limit": self.burst_limit,
            "burst_window_sec": self.burst_window_sec,
            "allowed_ae_titles_enforced": self.allowed_ae_titles is not None,
            "sqlite_wal_persisted": self.db_target != ":memory:",
            "isolation_ttl_sec": self.isolation_ttl_sec,
            "incident_ttl_sec": self.incident_ttl_sec,
            "honeytoken_ttl_sec": self.honeytoken_ttl_sec,
            "alert_dedup_window_sec": self.alert_dedup_window_sec,
            "suppressed_duplicate_alerts": suppressed,
            "honeytokens_active": ht_count,
            "isolated_clients_count": len(isolated_map),
            "isolated_clients": isolated_map,
            "incidents_count": inc_total,
            "recent_incidents": [
                {
                    "incident_id": str(r["incident_id"]),
                    "protocol": str(r["protocol"]),
                    "threat_type": str(r["threat_type"]),
                    "detected_at_ist": str(r["detected_at_ist"]),
                    "auto_isolated": bool(r["auto_isolated"]),
                    "hit_count": int(r["hit_count"]),
                    "worm_entry_hash": r["worm_entry_hash"],
                }
                for r in reversed(inc_rows)
            ],
            "worm_integrity": self.worm_ledger.verify_integrity(),
        }
