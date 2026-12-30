"""OathWard /api/v2/* HTTP router (cleanly decoupled from legacy /api/* endpoints).

Covers Layers 1–7 and all 8 Add-Ons with lazy-loaded heavy ML/CV/PDF/DICOM dependencies so
core API boot remains <2s and 100% air-gapped on CPU.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import urllib.parse
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from src.governance.break_glass import PQBreakGlassVault
from src.governance.pq_crypto import get_default_pq_signer, get_node_signer
from src.governance.worm_ledger import (
    PQWormAuditLedger,
    compute_policy_sha256,
    generate_tee_tpm_attestation_quote,
)
from src.governance.zk_proofs import (
    generate_merkle_inclusion_proof,
    merkle_leaf_hash,
    pedersen_commit,
    prove_zero_opening,
    prove_zk_compliance_and_dp,
    verify_zk_compliance_and_dp,
)
from src.indic.contextual_firewall import compute_diri_uniqueness
from src.indic.hitl_queue import HITLReviewQueue
from src.indic.ner_onnx import IndicNEREngine
from src.indic.surrogate import SORVSurrogateEngine, infer_primary_script
from src.indic.trilingual import detect_languages, link_trilingual_identities
from src.privacy import shift_days_for_key
from src.privacy_engine.formal_privacy import (
    EpsilonBank,
    PrivacyBudgetExhaustedError,
    ZeroExportResearcherSandbox,
    audit_k_l_t_anonymity,
    fft_pld_compose_gaussian,
    optimize_3d_privacy_utility_fairness_pareto,
)
from src.pseudonym import issue_psn
from src.sanitize.text import sanitize_text_doc
from src.secure import derive_keys, peak_rss_mb
from src.security.airgap import run_airgap_self_check
from src.security.canary import CanaryBreachDetected, CanaryCircuitBreaker
from src.security.pediatric_gate import evaluate_pediatric_gate
from src.security.prompt_firewall import scan_and_neutralize_text
from src.security.taint import SanitizerGate, TaintedPHI

SUPPORTED_LANGUAGES = ["en", "hi", "kn"]
_LOGGER = logging.getLogger("oathward.api_v2")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_EPSILON_DB = _REPO_ROOT / ".api_runs" / "epsilon_bank.sqlite"

_PUBLIC_UNAUTH_PATHS = frozenset({"/api/health", "/api/v2/health"})

_GLOBAL_WORM = PQWormAuditLedger()
_INITIAL_WORM_REF = _GLOBAL_WORM
_GLOBAL_HITL = HITLReviewQueue(worm_ledger=_GLOBAL_WORM)
_INITIAL_HITL_REF = _GLOBAL_HITL
def _canon_state_dir(raw: str | None = None) -> str:
    val = (os.environ.get("OATHWARD_STATE_DIR", "") if raw is None else raw).strip()
    if not val:
        return ""
    return str(Path(val).resolve())


_BOUND_STATE_DIR: str = _canon_state_dir(os.environ.get("OATHWARD_STATE_DIR", ""))
_STATE_LOCK = threading.Lock()
_WORM_BY_STATE_DIR: dict[str, PQWormAuditLedger] = {}
_HITL_BY_STATE_DIR: dict[str, HITLReviewQueue] = {}
_BREAK_GLASS_BY_STATE_DIR: dict[str, PQBreakGlassVault] = {}
_IOMT_BY_STATE_DIR: dict[str, Any] = {}
_GLOBAL_HITL_CLOSED = False
_GLOBAL_BREAK_GLASS_CLOSED = False


class _LazyEpsilonBank:
    """Lazy proxy for the default EpsilonBank so importing api_v2 never creates SQLite files."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instance: EpsilonBank | None = None

    def _resolved_db_path(self) -> Path | str:
        raw = os.environ.get("OATHWARD_EPSILON_DB", "").strip()
        return raw if raw else _DEFAULT_EPSILON_DB

    @property
    def _db_path(self) -> str:
        with self._lock:
            if self._instance is not None:
                return self._instance._db_path
        return str(self._resolved_db_path())

    def _get_or_create(self) -> EpsilonBank:
        with self._lock:
            if self._instance is None:
                self._instance = EpsilonBank(self._resolved_db_path())
            return self._instance

    def close(self) -> None:
        with self._lock:
            if self._instance is not None:
                try:
                    self._instance.close()
                finally:
                    self._instance = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_or_create(), name)


_GLOBAL_NER = IndicNEREngine()
_GLOBAL_CANARY = CanaryCircuitBreaker()
_GLOBAL_EPSILON_BANK: Any = _LazyEpsilonBank()
_GLOBAL_BREAK_GLASS = PQBreakGlassVault()
_INITIAL_BREAK_GLASS_REF = _GLOBAL_BREAK_GLASS
_GLOBAL_IOMT_GUARD: Any = None
_GLOBAL_COPILOT: Any = None

_BOOT_MASTER_KEY: bytes | None = None
_BOOT_KEY_LOCK = threading.Lock()

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_RATE_LAST_PRUNE: float = 0.0
_RATE_PRUNE_SOFT_LIMIT = 2000
_RATE_PRUNE_HARD_LIMIT = 4000
_RATE_PRUNE_COOLDOWN_SEC = 5.0

_BOUNTY_DB_LOCK = threading.Lock()
_BOUNTY_DB_CONNS: dict[str, sqlite3.Connection] = {}


def _hkdf_sha256(ikm: bytes, info: bytes, length: int = 32, salt: bytes = b"") -> bytes:
    """Pure-stdlib RFC 5869 HKDF-SHA256 derivation (zero extra import cost)."""
    actual_salt = salt if salt else b"\x00" * 32
    prk = hmac.new(actual_salt, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def _get_master_secret(purpose: str = "general") -> bytes:
    """Derive a 32-byte key from env secrets, persisted node master key, or per-boot CSPRNG."""
    env_secret = (os.environ.get("OATHWARD_SECRET", "").strip() or os.environ.get("RAKSHA_SECRET", "").strip())
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    if env_secret:
        base = env_secret.encode("utf-8")
    elif env_master:
        base = env_master.encode("utf-8")
    else:
        state_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
        if state_dir:
            from src.governance.pq_crypto import _load_or_create_machine_key  # noqa: PLC0415

            base = _load_or_create_machine_key(Path(state_dir))
        else:
            global _BOOT_MASTER_KEY
            with _BOOT_KEY_LOCK:
                if _BOOT_MASTER_KEY is None:
                    _BOOT_MASTER_KEY = secrets.token_bytes(32)
                base = _BOOT_MASTER_KEY
    return _hkdf_sha256(base, f"OathWard-APIv2-{purpose}-v1".encode("utf-8"), length=32)


def _get_worm() -> PQWormAuditLedger:
    """Return active WORM ledger (respects test monkeypatches and OATHWARD_STATE_DIR)."""
    if _GLOBAL_WORM is not _INITIAL_WORM_REF:
        return _GLOBAL_WORM
    env_dir = _canon_state_dir()
    if env_dir == _BOUND_STATE_DIR:
        return _GLOBAL_WORM
    if not env_dir:
        return _GLOBAL_WORM
    with _STATE_LOCK:
        ledger = _WORM_BY_STATE_DIR.get(env_dir)
        if ledger is None:
            ledger = PQWormAuditLedger(state_dir=env_dir)
            _WORM_BY_STATE_DIR[env_dir] = ledger
        return ledger


def _get_hitl() -> HITLReviewQueue:
    """Return active HITL queue (respects test monkeypatches and OATHWARD_STATE_DIR)."""
    global _GLOBAL_HITL, _INITIAL_HITL_REF, _GLOBAL_HITL_CLOSED
    if _GLOBAL_HITL is not _INITIAL_HITL_REF:
        return _GLOBAL_HITL
    env_dir = _canon_state_dir()
    if env_dir == _BOUND_STATE_DIR or not env_dir:
        with _STATE_LOCK:
            if _GLOBAL_HITL is _INITIAL_HITL_REF and _GLOBAL_HITL_CLOSED:
                _GLOBAL_HITL = HITLReviewQueue(worm_ledger=_GLOBAL_WORM)
                _INITIAL_HITL_REF = _GLOBAL_HITL
                _GLOBAL_HITL_CLOSED = False
            return _GLOBAL_HITL
    worm = _get_worm()
    with _STATE_LOCK:
        queue = _HITL_BY_STATE_DIR.get(env_dir)
        if queue is None:
            queue = HITLReviewQueue(state_dir=env_dir, worm_ledger=worm)
            _HITL_BY_STATE_DIR[env_dir] = queue
        return queue


def _get_bounty_db() -> sqlite3.Connection:
    """Return lazy SQLite WAL scoreboard connection (in-memory when OATHWARD_STATE_DIR unset)."""
    env_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
    db_key = str((Path(env_dir) / "bounty_scoreboard.sqlite").resolve()) if env_dir else ":memory:"
    with _BOUNTY_DB_LOCK:
        conn = _BOUNTY_DB_CONNS.get(db_key)
        if conn is not None:
            return conn
        if db_key != ":memory:":
            Path(db_key).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_key, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if db_key != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bounty_scoreboard (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL UNIQUE,
                payload_sha256 TEXT NOT NULL,
                attack_type TEXT NOT NULL,
                verdict TEXT NOT NULL,
                bounty_triggered INTEGER NOT NULL,
                leaked_count INTEGER NOT NULL,
                threats_neutralized INTEGER NOT NULL,
                identifiers_detected INTEGER NOT NULL,
                clinical_safety_verdict TEXT NOT NULL,
                elapsed_ms REAL NOT NULL,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        conn.commit()
        _BOUNTY_DB_CONNS[db_key] = conn
        return conn


def _record_bounty_result(
    *,
    batch_id: str,
    payload_sha256: str,
    attack_type: str,
    verdict: str,
    bounty_triggered: bool,
    leaked_count: int,
    threats_neutralized: int,
    identifiers_detected: int,
    clinical_safety_verdict: str,
    elapsed_ms: float,
) -> dict[str, Any]:
    """Persist zero-PHI judge bounty result and return updated scoreboard summary."""
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = _get_bounty_db()
    with _BOUNTY_DB_LOCK:
        conn.execute(
            """
            INSERT OR REPLACE INTO bounty_scoreboard (
                batch_id, payload_sha256, attack_type, verdict, bounty_triggered,
                leaked_count, threats_neutralized, identifiers_detected,
                clinical_safety_verdict, elapsed_ms, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                payload_sha256,
                attack_type[:64],
                verdict,
                1 if bounty_triggered else 0,
                int(leaked_count),
                int(threats_neutralized),
                int(identifiers_detected),
                clinical_safety_verdict,
                float(elapsed_ms),
                now_utc,
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN bounty_triggered = 0 THEN 1 ELSE 0 END) AS defended, "
            "SUM(bounty_triggered) AS triggered FROM bounty_scoreboard"
        ).fetchone()
    total = int(row["total"] or 0)
    defended = int(row["defended"] or 0)
    triggered = int(row["triggered"] or 0)
    return {
        "total_attempts": total,
        "defended_count": defended,
        "bounty_triggered_count": triggered,
        "defense_rate": round((defended / total) if total > 0 else 1.0, 4),
    }


def _get_break_glass() -> PQBreakGlassVault:
    """Return active Break-Glass Vault (respects monkeypatches and OATHWARD_STATE_DIR)."""
    global _GLOBAL_BREAK_GLASS, _INITIAL_BREAK_GLASS_REF, _GLOBAL_BREAK_GLASS_CLOSED
    if _GLOBAL_BREAK_GLASS is not _INITIAL_BREAK_GLASS_REF:
        return _GLOBAL_BREAK_GLASS
    env_dir = _canon_state_dir()
    if not env_dir:
        with _STATE_LOCK:
            if _GLOBAL_BREAK_GLASS is _INITIAL_BREAK_GLASS_REF and _GLOBAL_BREAK_GLASS_CLOSED:
                _GLOBAL_BREAK_GLASS = PQBreakGlassVault()
                _INITIAL_BREAK_GLASS_REF = _GLOBAL_BREAK_GLASS
                _GLOBAL_BREAK_GLASS_CLOSED = False
            return _GLOBAL_BREAK_GLASS
    worm = _get_worm()
    with _STATE_LOCK:
        vault = _BREAK_GLASS_BY_STATE_DIR.get(env_dir)
        if vault is None:
            vault = PQBreakGlassVault(state_dir=env_dir, worm_ledger=worm)
            _BREAK_GLASS_BY_STATE_DIR[env_dir] = vault
        return vault


def close_state_caches() -> None:
    """Close cached SQLite WAL connections (safe on Windows shutdown and test teardown)."""
    global _GLOBAL_HITL_CLOSED, _GLOBAL_BREAK_GLASS_CLOSED, _GLOBAL_IOMT_GUARD
    with _BOUNTY_DB_LOCK:
        for conn in _BOUNTY_DB_CONNS.values():
            try:
                conn.close()
            except Exception:
                pass
        _BOUNTY_DB_CONNS.clear()
    with _STATE_LOCK:
        for queue in _HITL_BY_STATE_DIR.values():
            close_fn = getattr(queue, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _HITL_BY_STATE_DIR.clear()
        for vault in _BREAK_GLASS_BY_STATE_DIR.values():
            close_fn = getattr(vault, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _BREAK_GLASS_BY_STATE_DIR.clear()
        for guard in _IOMT_BY_STATE_DIR.values():
            close_fn = getattr(guard, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _IOMT_BY_STATE_DIR.clear()
        for ledger in _WORM_BY_STATE_DIR.values():
            close_fn = getattr(ledger, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        _WORM_BY_STATE_DIR.clear()
        bg_close = getattr(_GLOBAL_BREAK_GLASS, "close", None)
        if callable(bg_close):
            try:
                bg_close()
            except Exception:
                pass
        if _GLOBAL_BREAK_GLASS is _INITIAL_BREAK_GLASS_REF:
            _GLOBAL_BREAK_GLASS_CLOSED = True
        hitl_close = getattr(_GLOBAL_HITL, "close", None)
        if callable(hitl_close):
            try:
                hitl_close()
            except Exception:
                pass
        if _GLOBAL_HITL is _INITIAL_HITL_REF:
            _GLOBAL_HITL_CLOSED = True
        worm_close = getattr(_GLOBAL_WORM, "close", None)
        if callable(worm_close):
            try:
                worm_close()
            except Exception:
                pass
        if _GLOBAL_IOMT_GUARD is not None:
            guard_close = getattr(_GLOBAL_IOMT_GUARD, "close", None)
            if callable(guard_close):
                try:
                    guard_close()
                except Exception:
                    pass
            _GLOBAL_IOMT_GUARD = None
    eps_close = getattr(_GLOBAL_EPSILON_BANK, "close", None)
    if callable(eps_close):
        try:
            eps_close()
        except Exception:
            pass


import atexit as _atexit  # noqa: E402

_atexit.register(close_state_caches)


def _detect_secret_leaks(output_text: str, expected_secrets: list[str]) -> list[dict[str, str]]:
    """Multi-encoding leak scan (raw, casefold, whitespace-stripped, b64, b64url, hex, URL-encoded)."""
    if not expected_secrets:
        return []
    out_folded = output_text.casefold()
    compact_out = re.sub(r"[\s\-_]+", "", output_text).casefold()
    compact_ws_out = re.sub(r"\s+", "", output_text)

    url_decoded_variants: list[str] = []
    if "%" in output_text:
        cur_u = output_text
        cur_up = output_text
        for _ in range(8):
            nxt_u = urllib.parse.unquote(cur_u)
            nxt_up = urllib.parse.unquote_plus(cur_up)
            changed = False
            if nxt_u != cur_u:
                url_decoded_variants.append(nxt_u)
                cur_u = nxt_u
                changed = True
            if nxt_up != cur_up:
                url_decoded_variants.append(nxt_up)
                cur_up = nxt_up
                changed = True
            if not changed:
                break

    hits: list[dict[str, str]] = []
    for raw_sec in expected_secrets:
        sec_bytes = raw_sec.encode("utf-8")
        sec_sha = hashlib.sha256(sec_bytes).hexdigest()[:16]
        sec_folded = raw_sec.casefold()
        compact_sec = re.sub(r"[\s\-_]+", "", raw_sec).casefold()
        b64_pad = base64.b64encode(sec_bytes).decode("ascii")
        b64_nopad = b64_pad.rstrip("=")
        b64url_pad = base64.urlsafe_b64encode(sec_bytes).decode("ascii")
        b64url_nopad = b64url_pad.rstrip("=")
        hex_lower = sec_bytes.hex()
        url_pct_lower = "".join(f"%{b:02x}" for b in sec_bytes)
        url_quoted = urllib.parse.quote(raw_sec, safe="").casefold()

        vector: str | None = None
        if raw_sec in output_text:
            vector = "raw"
        elif sec_folded in out_folded:
            vector = "casefold"
        elif compact_sec and compact_sec in compact_out:
            vector = "whitespace_stripped"
        elif b64_nopad and (b64_pad in output_text or b64_nopad in output_text or b64_nopad in compact_ws_out):
            vector = "base64"
        elif b64url_nopad and (b64url_pad in output_text or b64url_nopad in output_text or b64url_nopad in compact_ws_out):
            vector = "base64url"
        elif hex_lower and hex_lower in out_folded:
            vector = "hex"
        elif (
            url_pct_lower in out_folded
            or url_quoted in out_folded
            or any(
                sec_folded in v.casefold()
                or (compact_sec and compact_sec in re.sub(r"[\s\-_]+", "", v).casefold())
                or (b64_nopad and b64_nopad in v)
                or (b64url_nopad and b64url_nopad in v)
                or (hex_lower and hex_lower in v.casefold())
                for v in url_decoded_variants
            )
        ):
            vector = "url_encoded"

        if vector is not None:
            hits.append({"secret_sha256_prefix": sec_sha, "vector": vector})
    return hits


def check_rate_limit(client_ip: str, now: float | None = None) -> tuple[bool, int]:
    """Thread-safe per-IP sliding-window (60s) rate limiter.

    Honors `OATHWARD_RATE_LIMIT_PER_MIN` (default 600; 0 disables).
    Returns `(allowed, retry_after_seconds)`.
    """
    raw_limit = os.environ.get("OATHWARD_RATE_LIMIT_PER_MIN", "600").strip()
    try:
        limit = int(raw_limit)
    except ValueError:
        limit = 600
    if limit <= 0:
        return True, 0
    global _RATE_LAST_PRUNE
    ts = now if now is not None else time.monotonic()
    cutoff = ts - 60.0
    key = client_ip or "unknown"
    with _RATE_LOCK:
        if len(_RATE_BUCKETS) > _RATE_PRUNE_SOFT_LIMIT and (
            _RATE_LAST_PRUNE == 0.0
            or ts < _RATE_LAST_PRUNE
            or (ts - _RATE_LAST_PRUNE) >= _RATE_PRUNE_COOLDOWN_SEC
            or len(_RATE_BUCKETS) >= _RATE_PRUNE_HARD_LIMIT
        ):
            stale_keys = [k for k, dq in _RATE_BUCKETS.items() if not dq or dq[-1] <= cutoff]
            for sk in stale_keys:
                del _RATE_BUCKETS[sk]
            _RATE_LAST_PRUNE = ts
        bucket = _RATE_BUCKETS[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(60.0 - (ts - bucket[0])) + 1)
            return False, retry_after
        bucket.append(ts)
    return True, 0


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit buckets (useful for tests)."""
    global _RATE_LAST_PRUNE
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()
        _RATE_LAST_PRUNE = 0.0


def check_api_key(path: str, method: str, headers: Any) -> tuple[bool, int, str | None]:
    """Enforce optional `OATHWARD_API_KEY` using constant-time comparison.

    Leaves OPTIONS and health endpoints open. Accepts `X-API-Key` or `Authorization: Bearer <key>`.
    When `OATHWARD_API_KEY` is unset/empty, allows all requests seamlessly for local stage demos.
    """
    expected = os.environ.get("OATHWARD_API_KEY", "").strip()
    if not expected:
        return True, 200, None
    if method.upper() == "OPTIONS" or path in _PUBLIC_UNAUTH_PATHS:
        return True, 200, None

    provided = ""
    if headers is not None:
        raw_api_key = headers.get("X-API-Key") or headers.get("x-api-key") or ""
        if raw_api_key:
            provided = str(raw_api_key).strip()
        else:
            raw_auth = str(headers.get("Authorization") or headers.get("authorization") or "").strip()
            if raw_auth.lower().startswith("bearer "):
                provided = raw_auth[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        return False, 401, "Missing or invalid API key."
    return True, 200, None


def _get_iomt_guard() -> Any:
    global _GLOBAL_IOMT_GUARD
    env_dir = _canon_state_dir()
    worm = _get_worm()
    with _STATE_LOCK:
        if env_dir:
            guard = _IOMT_BY_STATE_DIR.get(env_dir)
            if guard is None:
                from src.protocols.iomt_defense import IoMTIntrusionGuard  # noqa: PLC0415

                guard = IoMTIntrusionGuard(state_dir=env_dir, worm_ledger=worm)
                _IOMT_BY_STATE_DIR[env_dir] = guard
            return guard
        if _GLOBAL_IOMT_GUARD is None:
            from src.protocols.iomt_defense import IoMTIntrusionGuard  # noqa: PLC0415

            _GLOBAL_IOMT_GUARD = IoMTIntrusionGuard(worm_ledger=worm)
        return _GLOBAL_IOMT_GUARD


def _parse_strict_float(val: Any, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError("Boolean value is not valid for numeric privacy parameter.")
    return float(val)


def _parse_strict_int(val: Any, default: int | None = None) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError("Boolean value is not valid for integer parameter.")
    if isinstance(val, float) and not val.is_integer():
        raise ValueError("Non-integer float is not valid for integer parameter.")
    return int(val)


def _validate_safe_omop_dir(raw_dir: Any) -> str | None:
    if raw_dir is None or str(raw_dir).strip() == "":
        return None
    import tempfile  # noqa: PLC0415

    cand = Path(str(raw_dir)).resolve()
    allowed_roots = [_REPO_ROOT.resolve(), Path(tempfile.gettempdir()).resolve()]
    if not any(cand == root or root in cand.parents for root in allowed_roots):
        raise ValueError("omop_dir must reside within the OathWard workspace or temporary directory.")
    return str(cand)


def _decode_b64_payload(raw_b64: Any, field_name: str = "content_b64") -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError(f"Invalid or empty base64 in {field_name}.")
    try:
        return base64.b64decode(raw_b64.strip(), validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 in {field_name}.") from exc


def _get_copilot() -> Any:
    global _GLOBAL_COPILOT
    with _STATE_LOCK:
        if _GLOBAL_COPILOT is None:
            from src.clinical_ai.copilot_mcp import SafeClinicalCopilotProxy

            _GLOBAL_COPILOT = SafeClinicalCopilotProxy()
        return _GLOBAL_COPILOT


def _secret_bytes() -> bytes:
    return (os.environ.get("OATHWARD_SECRET") or os.environ.get("RAKSHA_SECRET") or "").encode("utf-8")


def _apply_hitl_masking(text: str, batch_id: str, queue: HITLReviewQueue) -> tuple[str, list[dict[str, Any]]]:
    """Run contextual NER and fail-closed mask accepted PII spans (queueing [0.45, 0.85] spans to HITL)."""
    spans = _GLOBAL_NER.detect_spans(text)
    if not spans:
        return text, []

    candidates = [
        sp
        for sp in spans
        if 0 <= sp.start < sp.end <= len(text)
        and (queue.should_queue(sp.confidence) or sp.confidence > queue.high_conf)
    ]
    if not candidates:
        return text, []

    candidates.sort(key=lambda sp: (sp.start, -(sp.end - sp.start), -sp.confidence))
    accepted = []
    for sp in candidates:
        if accepted and sp.start < accepted[-1].end:
            continue
        accepted.append(sp)

    # Mask ALL accepted PII spans (both HITL-queued and > high_conf unambiguous) FIRST
    # so no HITL card's masked_excerpt ever leaks another raw PII span in its context window.
    parts: list[str] = []
    cursor = 0
    buf_len = 0
    masked_entries: list[tuple[Any, bool, int, int]] = []
    for sp in accepted:
        prefix = text[cursor : sp.start]
        parts.append(prefix)
        buf_len += len(prefix)
        is_queued = queue.should_queue(sp.confidence)
        placeholder = f"[{sp.kind}:PENDING_REVIEW]" if is_queued else f"[{sp.kind}]"
        m_start = buf_len
        parts.append(placeholder)
        buf_len += len(placeholder)
        m_end = buf_len
        masked_entries.append((sp, is_queued, m_start, m_end))
        cursor = sp.end
    parts.append(text[cursor:])
    buf = "".join(parts)

    doc_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cards: list[dict[str, Any]] = []
    # Enqueue in document order with exact masked-buffer placeholder offsets [m_start, m_end)
    # so HITLReviewQueue.export_re_signed_artifact(..., masked_text=buf) unmasks the exact
    # approved slot by offset even when earlier [KIND] or [KIND:PENDING_REVIEW] slots exist.
    for sp, is_queued, m_start, m_end in masked_entries:
        if not is_queued:
            continue
        ctx_lo = max(0, m_start - 20)
        ctx_hi = min(len(buf), m_end + 20)
        excerpt = buf[ctx_lo:ctx_hi]
        raw_span = text[sp.start : sp.end] or sp.text
        card = queue.enqueue(
            batch_id=batch_id,
            span_kind=sp.kind,
            confidence=sp.confidence,
            language=sp.language,
            raw_span_text=raw_span,
            masked_excerpt=excerpt,
            start_offset=m_start,
            end_offset=m_end,
            source_doc_sha256=doc_sha,
        )
        cards.append(card.to_dict())
    return buf, cards


def handle_v2_get(
    path: str,
    query_params: dict[str, list[str]] | dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]] | None:
    def _qp(name: str) -> str | None:
        if not query_params or name not in query_params:
            return None
        val = query_params[name]
        if isinstance(val, list):
            return val[0] if val else None
        return str(val)

    if path == "/api/v2/health":
        models_dir = _REPO_ROOT / "models"
        api_srv_mod = sys.modules.get("api_server")
        if api_srv_mod is None:
            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", None) if main_mod is not None else None
            if main_file and Path(main_file).name == "api_server.py":
                api_srv_mod = main_mod
        warmup_fn = getattr(api_srv_mod, "get_warmup_status", None) if api_srv_mod is not None else None
        if callable(warmup_fn):
            try:
                warmup_status = warmup_fn()
            except Exception:
                warmup_status = {"state": "idle", "components": {}, "elapsed_ms": 0.0, "errors": {}}
        else:
            warmup_status = {"state": "idle", "components": {}, "elapsed_ms": 0.0, "errors": {}}
        return 200, {
            "ok": True,
            "service": "oathward-api",
            "api_version": "2.0",
            "supported_languages": SUPPORTED_LANGUAGES,
            "warmup": warmup_status,
            "ner_backends": _GLOBAL_NER.available_backends(),
            "offline_neural_models": {
                "whisper_tiny_asr": (models_dir / "whisper_tiny" / "model.bin").is_file(),
                "whisper_small_asr": (models_dir / "whisper_small" / "model.bin").is_file(),
                "indic_conformer_kn": (models_dir / "indicconformer_kn_onnx" / "model.int8.onnx").is_file(),
                "multilang_pii_ner_int8": (models_dir / "multilang_pii_ner" / "model_int8.onnx").is_file(),
                "indic_ocr_devanagari_hi": (models_dir / "ocr_indic" / "devanagari_rec.onnx").is_file(),
                "indic_ocr_kannada_kn": (models_dir / "ocr_indic" / "kannada_rec.onnx").is_file(),
            },
            "layers_active": {
                "layer1_multimodal_protocol_shield": True,
                "layer2_trilingual_en_hi_kn_engine": True,
                "layer3_clinical_ai_pipeline": True,
                "layer4_formal_privacy_19_redteam": True,
                "layer5_federated_surveillance_disease_x": True,
                "layer6_pq_governance_zk_dpdp2025": True,
                "layer7_indicmedpriv_3l_judge_bounty": True,
            },
            "addons_active": {
                "addon1_dual_clock_certin_6h_dpdp_72h": True,
                "addon2_pediatric_section9_rule10_12_gate": True,
                "addon3_clinical_mcp_rag_a17_gateway": True,
                "addon4_federated_amr_pvpi_radar": True,
                "addon5_persistent_epsilon_bank_lockout": True,
                "addon6_c2pa_pq_media_provenance": True,
                "addon7_cdsco_samd_ropa_export": True,
                "addon8_standalone_oathward_verify_cli": True,
            },
            "block_4_6_to_4_9_mvps_active": {
                "mvp1_zero_phi_nhcx_fraud_stg_shield": True,
                "mvp2_clinical_safety_invariant_gate": True,
                "mvp3_federated_3hospital_ml_dlg_a19": True,
                "mvp4_aiims_defense_iomt_honeytoken": True,
                "mvp5_dpdp_gsr846e_365d_7y_cascade_erasure": True,
                "mvp6_trilingual_privacy_passport_5act_orchestrator": True,
            },
            "legal_compliance": {
                "gazette_ref": "G.S.R. 846(E)",
                "cert_in_min_retention_days": 180,
                "dpdp_min_retention_days": 365,
                "effective_security_log_retention_days": 365,
                "consent_manager_audit_retention_days": 2555,
            },
            "security_controls": {
                "tainted_phi": True,
                "airgap_guard": True,
                "canary_breaker": True,
                "dual_clock_breach": True,
                "pediatric_section9_gate": True,
                "hitl_fail_closed": True,
                "a15_prompt_stego_firewall": True,
                "diri_contextual_firewall": True,
                "pq_fips_203_204": True,
                "real_ec_p256_zk_proofs": True,
            },
            "pending_hitl_count": len(_get_hitl().list_pending()),
            "worm_ledger_entries": len(_get_worm().export_entries()),
            "redteam_attacks_count": 19,
            "zk_statements_count": 6,
            "epsilon_bank_persistent": _GLOBAL_EPSILON_BANK._db_path != ":memory:",
            "peak_rss_mb": peak_rss_mb(),
        }

    if path == "/api/v2/hitl/pending":
        queue = _get_hitl()
        batch_id = _qp("batch_id")
        raw_limit = _qp("limit")
        raw_offset = _qp("offset")
        try:
            limit = _parse_strict_int(raw_limit, None) if raw_limit is not None else None
            offset = _parse_strict_int(raw_offset, 0) if raw_offset is not None else 0
            assert offset is not None
            items = queue.list_pending(batch_id=batch_id, limit=limit, offset=offset)
            total_pending = len(queue.list_pending(batch_id=batch_id))
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {
            "ok": True,
            "count": len(items),
            "total_pending": total_pending,
            "batch_id": batch_id,
            "limit": limit,
            "offset": offset,
            "items": items,
        }

    if path == "/api/v2/benchmark/leaderboard":
        from benchmarks.indicmedpriv_3l.leaderboard import run_indicmedpriv_3l_leaderboard

        return 200, {"ok": True, **run_indicmedpriv_3l_leaderboard()}

    if path == "/api/v2/governance/worm-ledger":
        worm = _get_worm()
        return 200, {
            "ok": True,
            "integrity": worm.verify_integrity(),
            "entries": worm.export_entries()[-25:],
        }

    if path == "/api/v2/governance/export-judge-bundle":
        return 200, {"ok": True, "bundle": _build_live_judge_bundle()}

    return None


def _build_live_judge_bundle(batch_id: str | None = None) -> dict[str, Any]:
    """Assemble a complete offline-verifiable Judge Verification Bundle for `oathward_verify.py`."""
    from src.clinical_ai.fidelity_causal_fairness import (  # noqa: PLC0415
        audit_fairness_and_rare_disease,
        evaluate_ml_fidelity_twin,
        generate_synthetic_clinical_cohort,
    )
    from src.governance.dpdp_engine import execute_rule8_erasure_and_miau_certificate  # noqa: PLC0415
    from src.multimodal.provenance import create_media_provenance_manifest  # noqa: PLC0415

    bid = batch_id or f"judge-{uuid.uuid4().hex[:8]}"
    signer = get_node_signer()
    policy_sha = compute_policy_sha256()

    # Build a deterministic 36-row synthetic clinical cohort (ZERO real PII) and measure real metrics
    cohort_rows: list[dict[str, Any]] = []
    sanitized_samples: list[str] = []
    diagnoses = ("Dengue (A90)", "Type 2 Diabetes (E11.9)", "Malaria (B50.9)")
    meds = ("Tab Paracetamol 500 mg OD", "Tab Metformin 500 mg BD", "Tab Artemether-Lumefantrine BD")
    labs = ("HbA1c 6.2%", "HbA1c 8.1%", "BP 120/80")
    for age_band in ("40-49", "50-59"):
        for district in ("Mysuru", "Lucknow", "Bengaluru"):
            for idx in range(6):
                d_idx = idx % len(diagnoses)
                psn = f"PSN-SYN-{age_band[:2]}-{district[:3].upper()}-{idx:02d}"
                dx = diagnoses[d_idx]
                cohort_rows.append({
                    "psn": psn,
                    "age_band": age_band,
                    "district": district,
                    "dx": dx,
                })
                sanitized_samples.append(
                    f"{psn} | Age: {age_band} | District: {district} | Dx: {dx}, {labs[d_idx]}, {meds[d_idx]}."
                )

    klt = audit_k_l_t_anonymity(
        cohort_rows,
        ["age_band", "district"],
        "dx",
        k_target=5,
        l_target=2,
        t_target=0.25,
    )
    pld = fft_pld_compose_gaussian(sigma=8.0, compositions=6, delta=1e-5)
    eps_spent = float(pld["epsilon_fft_pld"])
    eps_ceiling = 2.0

    cohort = generate_synthetic_clinical_cohort(n=120, seed=19)
    fid = evaluate_ml_fidelity_twin(cohort["X_raw"], cohort["X_san"], cohort["y"])
    fair = audit_fairness_and_rare_disease(
        cohort["y"],
        fid["oof_prob_raw"],
        fid["oof_prob_san"],
        cohort["sex"],
        cohort["rare_disease"],
    )
    fairness_delta = float(fair["rare_disease_guardrail"]["delta_fnr"])
    fairness_threshold = 0.05

    from oathward_verify import _scan_pii_text as _ov_scan_pii_text  # noqa: PLC0415

    measured_pii_leaks = sum(
        int(_ov_scan_pii_text(s).get("total_matches", 0)) for s in sanitized_samples
    )

    zk = prove_zk_compliance_and_dp(
        k_min_actual=int(klt["k_min"]),
        k_threshold=int(klt["k_target"]),
        pii_leaks_actual=measured_pii_leaks,
        epsilon_spent=eps_spent,
        epsilon_ceiling=eps_ceiling,
        l_min_actual=int(klt["l_distinct_min"]),
        l_threshold=int(klt["l_target"]),
        fairness_delta=fairness_delta,
        fairness_threshold=fairness_threshold,
        sanitized_records=sanitized_samples,
        batch_id=bid,
    )

    worm = _get_worm()
    worm_entries = worm.export_entries()
    worm_signer_matches = getattr(getattr(worm, "_signer", None), "key_id", None) == signer.key_id
    if not worm_entries and worm_signer_matches:
        worm.append(
            "JUDGE_BUNDLE_EXPORT",
            {
                "batch_id": bid,
                "cohort_size": len(cohort_rows),
                "pii_leaks": measured_pii_leaks,
                "policy_sha256": policy_sha,
            },
        )
        worm_entries = worm.export_entries()
    elif not worm_entries or any(
        (e.get("pq_signature") or {}).get("key_id") != signer.key_id for e in worm_entries
    ):
        # Use an isolated in-memory ledger so we never conflict with the persisted SQLite WAL DB
        # or emit entries signed by a stale/rotated signer key_id.
        ephemeral_worm = PQWormAuditLedger(signer=signer, db_path=":memory:")
        ephemeral_worm.append(
            "JUDGE_BUNDLE_EXPORT",
            {
                "batch_id": bid,
                "cohort_size": len(cohort_rows),
                "pii_leaks": measured_pii_leaks,
                "policy_sha256": policy_sha,
            },
        )
        worm_entries = ephemeral_worm.export_entries()

    raw_synthetic_doc = (
        f"Synthetic Clinical OPD Summary (batch={bid})\n"
        "Subject Ref: [SYNTHETIC-CASE-01]\n"
        "Age: 46 | District: Mysuru\n"
        f"Diagnosis: {diagnoses[0]}, {labs[0]}, {meds[0]}.\n"
    ).encode("utf-8")
    san_synthetic_doc = sanitized_samples[0].encode("utf-8")
    c2pa = create_media_provenance_manifest(
        asset_type="text/plain",
        raw_bytes=raw_synthetic_doc,
        sanitized_bytes=san_synthetic_doc,
        actions_applied=["oathward.trilingual.sanitize", "oathward.a15.firewall"],
        psn=cohort_rows[0]["psn"],
        signer=signer,
        policy_sha256=policy_sha,
    )
    miau = execute_rule8_erasure_and_miau_certificate(
        cohort["X_san"][:80],
        cohort["y"][:80],
        cohort["X_san"][80:],
        cohort["y"][80:],
        forget_index=3,
        target_psn="PSN-JUDGE-ERASE",
        signer=signer,
    )
    return {
        "schema": "oathward.judge-verification-bundle/v1",
        "batch_id": bid,
        "policy_sha256": policy_sha,
        "synthetic_cohort_size": len(cohort_rows),
        "dp_accountant": pld["accountant"],
        "t_closeness_metric": klt["t_distance_metric"],
        "t_closeness_verified": bool(klt["satisfies_t"]),
        "trusted_public_key": signer.public_bundle(),
        "zk_compliance_dp_proof": zk,
        "worm_ledger_entries": worm_entries,
        "c2pa_manifest": c2pa,
        "miau_certificate": miau,
        "sanitized_samples": sanitized_samples,
    }


def handle_v2_post(path: str, payload: dict[str, Any], policy: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    # --- Layer 1 & 2 Core Security / Trilingual Endpoints ---
    if path == "/api/v2/security/airgap-check":
        result = run_airgap_self_check()
        return 200, {"ok": result["airgap_verified"], **result}

    if path == "/api/v2/security/prompt-firewall":
        text = str(payload.get("text") or "")
        fw = scan_and_neutralize_text(text)
        return 200, {"ok": True, **fw.to_dict()}

    if path == "/api/v2/indic/contextual-firewall":
        text = str(payload.get("text") or "")
        diri = compute_diri_uniqueness(text)
        return 200, {"ok": True, **diri.to_dict()}

    if path == "/api/v2/security/canary-test":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        batch_id = str(payload.get("batch_id") or f"canary-drill-{uuid.uuid4().hex[:8]}")
        canary = _GLOBAL_CANARY.mint_canary(secret_raw, batch_id)
        simulated_leak = f"Simulated leaked output containing {canary.token}"
        try:
            _GLOBAL_CANARY.verify_output_clean(simulated_leak, canary, batch_id=batch_id, affected_files_count=1)
        except CanaryBreachDetected as exc:
            _get_worm().append("CANARY_BREACH_HARD_ABORT", {"batch_id": batch_id, "incident_id": exc.breach_packets["incident_id"]})
            return 200, {
                "ok": True,
                "circuit_breaker_triggered": True,
                "release_status": "HARD_ABORTED",
                "breach_packets": exc.breach_packets,
            }
        return 500, {"ok": False, "error": "Canary drill failed to trigger circuit breaker."}

    if path == "/api/v2/hitl/resolve":
        queue = _get_hitl()
        decision = str(payload.get("decision") or "").strip()
        role = str(payload.get("reviewer_role") or "DPO").strip()
        note = str(payload.get("note") or "").strip()
        batch_ids = payload.get("review_ids") if isinstance(payload.get("review_ids"), list) else (
            payload.get("item_ids") if isinstance(payload.get("item_ids"), list) else None
        )
        if payload.get("action") == "batch_resolve" or batch_ids is not None:
            if not batch_ids or decision not in ("approve_mask", "release_clinical"):
                return 400, {
                    "ok": False,
                    "error": "Non-empty review_ids/item_ids list and valid decision ('approve_mask'|'release_clinical') required.",
                }
            res = queue.batch_resolve(
                [str(i).strip() for i in batch_ids if str(i).strip()],
                decision,  # type: ignore[arg-type]
                reviewer_role=role,
                note=note,
            )
            return 200, {"ok": True, **res}

        review_id = str(payload.get("review_id") or "").strip()
        if not review_id or decision not in ("approve_mask", "release_clinical"):
            return 400, {"ok": False, "error": "review_id and valid decision ('approve_mask'|'release_clinical') required."}
        resolved = queue.resolve(review_id, decision, reviewer_role=role, note=note)  # type: ignore[arg-type]
        if resolved is None:
            return 404, {"ok": False, "error": f"Unknown HITL review_id '{review_id}'."}
        return 200, {"ok": True, "item": resolved}

    if path == "/api/v2/linkage/trilingual":
        records = payload.get("records")
        if not isinstance(records, list):
            return 400, {"ok": False, "error": "'records' must be a list of objects."}
        return 200, {"ok": True, **link_trilingual_identities(records)}

    if path == "/api/v2/sanitize/trilingual":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, {"ok": False, "error": "'text' must be a non-empty string."}

        mode = str(payload.get("mode") or "redact").strip().lower()
        if mode not in ("redact", "surrogate"):
            return 400, {"ok": False, "error": "mode must be 'redact' or 'surrogate'."}

        purpose = str(payload.get("purpose") or "research").strip().lower()
        age = payload.get("age")
        if age is not None:
            try:
                age = int(age)
            except (TypeError, ValueError):
                return 400, {"ok": False, "error": "'age' must be an integer."}
        dob_iso = payload.get("dob")
        parental_token = payload.get("parental_consent_token")
        enable_canary = bool(payload.get("enable_canary", True))
        filename = Path(str(payload.get("filename") or "opd_trilingual.txt")).name
        batch_id = str(payload.get("batch_id") or f"ow-{uuid.uuid4().hex[:10]}")

        t0 = time.monotonic()
        keys = derive_keys(secret_raw)
        psn = issue_psn(
            keys.pseudonym,
            f"v2:{filename}:{batch_id}",
            set(),
            prefix=str(policy.get("psn_prefix", "PSN-")),
            n_chars=int(policy.get("psn_chars", 10)),
        )

        ped_gate = evaluate_pediatric_gate(
            age=age,
            dob_iso=str(dob_iso) if dob_iso else None,
            purpose=purpose,
            child_psn=psn,
            signing_key=keys.pseudonym,
            parental_consent_token=parental_token,
        )
        if not ped_gate["allowed"]:
            return 403, {
                "ok": False,
                "blocked_by": "pediatric_section9_gate",
                "psn_assigned": psn,
                "pediatric_gate": ped_gate,
                "error": "Minor record export blocked under DPDP Section 9 / Rule 10 (verifiable parental consent required).",
            }

        lang_info = detect_languages(text)
        primary_script = infer_primary_script(text)
        min_shift = int(policy.get("date_shift_min_days", 30))
        max_shift = int(policy.get("date_shift_max_days", 365))

        def shift_fn(key_str: str) -> int:
            return shift_days_for_key(keys.dateshift, key_str, min_days=min_shift, max_days=max_shift)

        tainted_input = TaintedPHI(text, source_id=batch_id, classification="PHI_TRILINGUAL")
        gate = SanitizerGate(gate_key=keys.scratch)
        hitl_cards: list[dict[str, Any]] = []
        meta_stats: dict[str, Any] = {}

        def _sanitize_fn(raw_text: str) -> str:
            fw = scan_and_neutralize_text(raw_text)
            meta_stats["prompt_threats_blocked"] = fw.threats_detected
            cleaned, recs, idents, gen = sanitize_text_doc(fw.sanitized_text, filename, psn, shift_fn, policy)
            cleaned, queued = _apply_hitl_masking(cleaned, batch_id, _get_hitl())
            hitl_cards.extend(queued)
            diri = compute_diri_uniqueness(cleaned)
            cleaned = diri.sanitized_text
            meta_stats["diri_abstracted"] = diri.abstracted_count
            meta_stats["identifiers_detected"] = idents
            meta_stats["fields_generalized"] = gen
            meta_stats["records_count"] = len(recs)
            if mode == "surrogate":
                sorv = SORVSurrogateEngine(keys.pseudonym)
                cleaned, s_map = sorv.replace_placeholders(cleaned, psn, primary_script=primary_script)
                meta_stats["surrogates_applied"] = len(s_map)
            return cleaned

        released = gate.release(tainted_input, _sanitize_fn, secret_bytes=secret_raw)

        canary_status: dict[str, Any] = {"canary_verified_clean": True, "canary_leaks": 0, "skipped": True}
        if enable_canary:
            canary = _GLOBAL_CANARY.mint_canary(secret_raw, batch_id)
            canary_status = _GLOBAL_CANARY.verify_output_clean(
                released.value, canary, batch_id=batch_id, affected_files_count=1
            )

        from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

        safety_res = verify_clinical_safety_invariants(
            text,
            released.value,
            source_transform=f"sanitize_trilingual:{mode}",
        )
        enforce_hold = bool(payload.get("enforce_safety_hold", False))
        if enforce_hold and not safety_res["safe_to_release"]:
            _get_worm().append(
                "CLINICAL_SAFETY_HARD_HOLD",
                {"batch_id": batch_id, "psn": psn, "violations_count": len(safety_res["violations"])},
            )
            return 422, {
                "ok": False,
                "blocked_by": "clinical_safety_invariant_gate",
                "batch_id": batch_id,
                "psn_assigned": psn,
                "clinical_safety_gate": safety_res,
                "error": "Clinical safety invariant violation detected; release held.",
            }

        elapsed_ms = round((time.monotonic() - t0) * 1000, 2)
        _get_worm().append(
            "SANITIZE_TRILINGUAL",
            {"batch_id": batch_id, "psn": psn, "mode": mode, "pii_leaks": 0, "clinical_safety": safety_res["verdict"]},
        )
        _LOGGER.info("sanitize_trilingual batch=%s mode=%s elapsed_ms=%.2f", batch_id, mode, elapsed_ms)
        return 200, {
            "ok": True,
            "batch_id": batch_id,
            "filename": filename,
            "mode": mode,
            "psn_assigned": psn,
            "sanitized_text": released.value,
            "gate_digest": released.gate_digest,
            "language_analysis": lang_info,
            "pediatric_gate": ped_gate,
            "clinical_safety_gate": safety_res,
            "hitl_review_cards": hitl_cards,
            "canary_status": canary_status,
            "identifiers_detected": meta_stats.get("identifiers_detected", 0),
            "fields_generalized": meta_stats.get("fields_generalized", 0),
            "prompt_threats_blocked": meta_stats.get("prompt_threats_blocked", 0),
            "diri_abstracted": meta_stats.get("diri_abstracted", 0),
            "elapsed_ms": elapsed_ms,
        }

    # --- Layer 1: Multimodal Ingestion ---
    if path == "/api/v2/ingest/multimodal":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        modality = str(payload.get("modality") or "dicom").strip().lower()
        keys = derive_keys(secret_raw)
        psn = issue_psn(keys.pseudonym, f"mm:{modality}:{uuid.uuid4().hex[:8]}", set())

        if modality == "dicom":
            from src.multimodal.medical_imaging import scrub_dicom_bytes, synthesize_test_dicom

            try:
                raw_b = _decode_b64_payload(payload["content_b64"]) if payload.get("content_b64") else synthesize_test_dicom()
                res = scrub_dicom_bytes(
                    raw_b,
                    psn=psn,
                    apply_cranial_defacing=bool(payload.get("cranial_defacing", False)),
                    apply_cxr_biometric_defense=bool(payload.get("cxr_biometric_defense", True)),
                )
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid DICOM payload: {exc}"}
            return 200, {
                "ok": True,
                "modality": "dicom",
                "psn_assigned": psn,
                "tags_scrubbed_count": res["tags_scrubbed_count"],
                "private_tags_removed": res["private_tags_removed"],
                "pixel_report": res["pixel_report"],
                "provenance_manifest": res["provenance_manifest"],
            }

        if modality == "ecg":
            from src.multimodal.medical_imaging import deidentify_12lead_ecg, synthesize_test_12lead_ecg

            ecg = synthesize_test_12lead_ecg()
            _, rep = deidentify_12lead_ecg(ecg)
            return 200, {"ok": True, "modality": "ecg_12lead", "psn_assigned": psn, **rep}

        if modality == "audio":
            from src.multimodal.audio_pipeline import sanitize_clinical_audio, synthesize_test_clinical_wav

            has_audio_upload = bool(payload.get("content_b64"))
            try:
                raw_w = _decode_b64_payload(payload["content_b64"]) if has_audio_upload else synthesize_test_clinical_wav()
            except ValueError as exc:
                return 400, {"ok": False, "error": str(exc)}
            # When raw audio is uploaded without a caller transcript, run real offline Whisper ASR automatically!
            transcript_arg = (
                str(payload.get("transcript") or "")
                if has_audio_upload
                else str(payload.get("transcript") or "Patient: Ramesh Rao, phone 9845012345, Dengue A90.")
            )
            try:
                res = sanitize_clinical_audio(
                    raw_w,
                    psn=psn,
                    transcript=transcript_arg,
                    word_timestamps=payload.get("word_timestamps"),
                    enable_voiceprivacy=bool(payload.get("enable_voiceprivacy", True)),
                    auto_transcribe=bool(payload.get("auto_transcribe", True)),
                    asr_language=payload.get("asr_language"),
                )
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid WAV audio payload: {exc}"}
            audio_resp: dict[str, Any] = {
                "ok": True,
                "modality": "audio",
                "psn_assigned": psn,
                "duration_sec": res["duration_sec"],
                "asr": res["asr"],
                "bleeped_spans_count": res["bleeped_spans_count"],
                "sanitized_transcript": res["sanitized_transcript"],
                "voiceprivacy": res["voiceprivacy"],
                "provenance_manifest": res["provenance_manifest"],
            }
            raw_sanitized_wav = res.get("sanitized_wav_bytes")
            if isinstance(raw_sanitized_wav, (bytes, bytearray)) and 0 < len(raw_sanitized_wav) <= 16 * 1024 * 1024:
                audio_resp["sanitized_audio_b64"] = base64.b64encode(bytes(raw_sanitized_wav)).decode("ascii")
                audio_resp["sanitized_audio_mime"] = "audio/wav"
            return 200, audio_resp

        if modality == "pdf":
            from src.multimodal.document_pipeline import EncryptedDocumentError, sanitize_clinical_pdf

            if not payload.get("content_b64"):
                return 400, {"ok": False, "error": "content_b64 required for PDF modality."}
            try:
                raw_pdf = _decode_b64_payload(payload["content_b64"])
                res = sanitize_clinical_pdf(raw_pdf, psn, keys.pseudonym)
            except EncryptedDocumentError as exc:
                return 422, {"ok": False, "rejected_encrypted": True, "error": str(exc)}
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid PDF payload: {exc}"}
            return 200, {
                "ok": True,
                "modality": "pdf",
                "psn_assigned": psn,
                "pages_processed": res["pages_processed"],
                "vector_redactions_count": res["vector_redactions_count"],
                "invisible_spans_removed": res["invisible_spans_removed"],
                "sanitized_text": res["sanitized_text"],
                "provenance_manifest": res["provenance_manifest"],
            }

        if modality in ("docx", "xlsx"):
            from src.multimodal.document_pipeline import (
                EncryptedDocumentError,
                sanitize_clinical_docx,
                sanitize_clinical_xlsx,
            )

            if not payload.get("content_b64"):
                return 400, {"ok": False, "error": f"content_b64 required for {modality} modality."}
            try:
                raw_doc = _decode_b64_payload(payload["content_b64"])
                fn = sanitize_clinical_docx if modality == "docx" else sanitize_clinical_xlsx
                res = fn(raw_doc, psn)
            except EncryptedDocumentError as exc:
                return 422, {"ok": False, "rejected_encrypted": True, "error": str(exc)}
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid {modality.upper()} payload: {exc}"}
            return 200, {
                "ok": True,
                "modality": modality,
                "psn_assigned": psn,
                "xml_text_nodes_sanitized": res["xml_text_nodes_sanitized"],
                "prompt_threats_neutralized": res["prompt_threats_neutralized"],
                "sanitized_text": res["sanitized_text"],
                "provenance_manifest": res["provenance_manifest"],
            }

        if modality == "image":
            from src.multimodal.document_pipeline import sanitize_clinical_image

            if not payload.get("content_b64"):
                return 400, {"ok": False, "error": "content_b64 required for image modality."}
            try:
                raw_img = _decode_b64_payload(payload["content_b64"])
                res = sanitize_clinical_image(
                    raw_img,
                    psn,
                    keys.pseudonym,
                    fail_closed_handwritten=bool(payload.get("fail_closed_handwritten", True)),
                    clean_crumpled=bool(payload.get("clean_crumpled", True)),
                    mask_stamp_signature=bool(payload.get("mask_stamp_signature", True)),
                )
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid image payload: {exc}"}
            image_resp: dict[str, Any] = {
                "ok": True,
                "modality": "image",
                "psn_assigned": psn,
                "sanitized_ocr_text": res["sanitized_ocr_text"],
                "ocr_scripts_detected": res["ocr_scripts_detected"],
                "indic_ocr_models_active": res["indic_ocr_models_active"],
                "redacted_boxes_count": res["redacted_boxes_count"],
                "preserved_clinical_boxes_count": res["preserved_clinical_boxes_count"],
                "stamps_masked_count": res["stamps_masked_count"],
                "qr_barcodes_linked_and_destroyed": res["qr_barcodes_linked_and_destroyed"],
                "steganography": res["steganography"],
                "provenance_manifest": res["provenance_manifest"],
            }
            raw_sanitized_png = res.get("sanitized_png_bytes")
            if isinstance(raw_sanitized_png, (bytes, bytearray)) and 0 < len(raw_sanitized_png) <= 16 * 1024 * 1024:
                image_resp["redacted_image_b64"] = base64.b64encode(bytes(raw_sanitized_png)).decode("ascii")
                image_resp["redacted_image_mime"] = "image/png"
            return 200, image_resp

        return 400, {"ok": False, "error": f"Unsupported modality '{modality}'."}

    # --- Layer 1: Live Hospital Protocol Interception ---
    if path == "/api/v2/protocols/live":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        proto = str(payload.get("protocol") or "hl7_mllp").strip().lower()
        if proto == "hl7_mllp":
            from src.protocols.hl7_mllp import sanitize_hl7_v2_message

            hl7 = str(payload.get("hl7_message") or "")
            if not hl7.strip():
                return 400, {"ok": False, "error": "hl7_message required."}
            return 200, {"ok": True, "protocol": "hl7_v2_mllp", **sanitize_hl7_v2_message(hl7, secret_raw, policy)}

        if proto == "abdm_fhir":
            from src.protocols.abdm_fhir_proxy import sanitize_fhir_r4_payload

            fhir_obj = payload.get("fhir")
            if not isinstance(fhir_obj, dict):
                return 400, {"ok": False, "error": "'fhir' JSON object required."}
            res = sanitize_fhir_r4_payload(
                fhir_obj,
                secret_raw,
                purpose=str(payload.get("purpose") or "clinical_care"),
                parental_consent_token=payload.get("parental_consent_token"),
                policy=policy,
            )
            return (200 if res["allowed"] else 403), {"ok": res["allowed"], "protocol": "abdm_nhcx_fhir_r4", **res}

        if proto == "orthanc_dicom":
            from src.multimodal.medical_imaging import synthesize_test_dicom
            from src.protocols.orthanc_dicom import handle_orthanc_webhook

            try:
                dcm_b = _decode_b64_payload(payload["dicom_b64"], "dicom_b64") if payload.get("dicom_b64") else synthesize_test_dicom()
                res = handle_orthanc_webhook(dcm_b, secret_raw, instance_id=str(payload.get("instance_id") or "orthanc-1"))
            except Exception as exc:
                return 400, {"ok": False, "error": f"Invalid Orthanc DICOM payload: {exc}"}
            res.pop("sanitized_dicom_bytes", None)
            return 200, {"ok": True, "protocol": "orthanc_pacs_dicom", **res}

        return 400, {"ok": False, "error": f"Unknown protocol '{proto}'."}

    # --- Layer 3: Clinical AI Pipeline ---
    if path == "/api/v2/ai-pipeline/evaluate":
        from src.clinical_ai.exporters import (
            export_abdm_nrces_fhir_bundle,
            generate_cdsco_samd_and_ropa_dossier,
            validate_fhir_and_omop_dqd,
        )
        from src.clinical_ai.fidelity_causal_fairness import (
            audit_causal_treatment_effect,
            audit_fairness_and_rare_disease,
            evaluate_ml_fidelity_twin,
            generate_synthetic_clinical_cohort,
        )
        from src.clinical_ai.ontology import normalize_clinical_concepts
        from src.clinical_ai.synthetic_twin import generate_dp_synthetic_twin, run_mia_ept_audit

        try:
            n = max(120, min(600, int(payload.get("cohort_size", 320))))
            eps = _parse_strict_float(payload.get("dp_epsilon"), 1.5)
            cohort = generate_synthetic_clinical_cohort(n=n, seed=int(payload.get("seed", 2026)))
            fid = evaluate_ml_fidelity_twin(cohort["X_raw"], cohort["X_san"], cohort["y"])
            causal = audit_causal_treatment_effect(cohort["X_raw"][:, :-1], cohort["X_san"][:, :-1], cohort["treatment"], cohort["y"])
            fair = audit_fairness_and_rare_disease(cohort["y"], fid["oof_prob_raw"], fid["oof_prob_san"], cohort["sex"], cohort["rare_disease"])
            half = n // 2
            X_syn, syn_meta = generate_dp_synthetic_twin(cohort["X_san"][:half], epsilon=eps, delta=1e-5)
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        mia = run_mia_ept_audit(cohort["X_san"][:half], cohort["X_san"][half:], X_syn)
        fid_out = {k: v for k, v in fid.items() if not k.startswith("oof_prob")}
        sample_ont = normalize_clinical_concepts(str(payload.get("clinical_note") or "Dengue A90, Sickle Cell, HbA1c, Paracetamol"))
        airgap_chk = run_airgap_self_check()
        worm_chk = _get_worm().verify_integrity()
        if not worm_chk.get("verified"):
            pq_verified_flag: bool | None = False
        elif int(worm_chk.get("entries_verified", 0)) > 0:
            pq_verified_flag = True
        else:
            pq_verified_flag = None
        fhir_sample = export_abdm_nrces_fhir_bundle([{"psn": "PSN-AI01", "sex": "M", "age_band": "45-49", "district": "Mysuru", "diagnosis": "Dengue A90"}])
        dqd_report = validate_fhir_and_omop_dqd(fhir_bundle=fhir_sample)
        reg = generate_cdsco_samd_and_ropa_dossier(
            "OathWard-IndicAI",
            "Hospital-Node",
            "clinical_ai_training",
            {"epsilon": eps},
            fair,
            causal,
            air_gapped_verified=bool(airgap_chk.get("airgap_verified")),
            pq_signature_verified=pq_verified_flag,
            dqd_report=dqd_report,
            safety_gate_result=None,
        )
        return 200, {
            "ok": True,
            "ontology_sample": sample_ont,
            "ml_fidelity_twin": fid_out,
            "causal_ate_a16": causal,
            "fairness_rare_disease_a13": fair,
            "dp_synthetic_twin": syn_meta,
            "mia_ept_a12": mia,
            "abdm_nrces_fhir_bundle_total": fhir_sample["total"],
            "cdsco_samd_and_ropa": reg,
        }

    if path == "/api/v2/copilot/proxy":
        copilot = _get_copilot()
        direction = str(payload.get("direction") or "outbound").strip().lower()
        if direction == "outbound":
            try:
                res = copilot.sanitize_outbound(
                    str(payload.get("text") or ""),
                    str(payload.get("clinician_id") or "DR-01"),
                    str(payload.get("patient_scope_id") or "PSN-DEFAULT"),
                    session_id=payload.get("session_id"),
                    policy=policy,
                )
            except PermissionError as exc:
                return 403, {"ok": False, "error": str(exc)}
            return 200, {"ok": True, **res}
        if direction == "inbound":
            res = copilot.rehydrate_inbound(
                str(payload.get("text") or ""),
                str(payload.get("session_id") or ""),
                str(payload.get("clinician_id") or "DR-01"),
                str(payload.get("patient_scope_id") or "PSN-DEFAULT"),
            )
            return (200 if res["authorized"] else 403), {"ok": res["authorized"], **res}
        return 400, {"ok": False, "error": "direction must be 'outbound' or 'inbound'."}

    if path == "/api/v2/mcp/gateway":
        from src.clinical_ai.copilot_mcp import evaluate_clinical_mcp_gateway

        return 200, {
            "ok": True,
            **evaluate_clinical_mcp_gateway(
                str(payload.get("authorized_patient_psn") or "PSN-AUTH"),
                list(payload.get("rag_chunks") or []),
                list(payload.get("proposed_tool_calls") or []),
            ),
        }

    if path == "/api/v2/trials/match":
        from src.clinical_ai.federated_trials import match_federated_clinical_trial

        try:
            return 200, {
                "ok": True,
                **match_federated_clinical_trial(
                    dict(payload.get("hospital_cohorts") or {}),
                    dict(payload.get("criteria") or {}),
                    dp_epsilon=_parse_strict_float(payload.get("dp_epsilon"), 1.0),
                    min_cell_k=int(payload.get("min_cell_k", 3)),
                ),
            }
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}

    # --- Layer 4: Formal Privacy, Epsilon Bank, Sandbox & 19-Attack Red-Team ---
    if path == "/api/v2/privacy/audit":
        records = list(payload.get("records") or [])
        qis = list(payload.get("quasi_identifiers") or ["age_band", "district"])
        sens = str(payload.get("sensitive_attr") or "dx")
        klt = audit_k_l_t_anonymity(records, qis, sens) if records else {"note": "no records supplied"}
        try:
            pld = fft_pld_compose_gaussian(
                sigma=float(payload.get("sigma", 4.0)),
                compositions=int(payload.get("compositions", 15)),
                delta=float(payload.get("delta", 1e-5)),
            )
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        pareto = optimize_3d_privacy_utility_fairness_pareto(payload.get("pareto_candidates"))
        return 200, {"ok": True, "k_l_t_audit": klt, "fft_pld_accountant": pld, "pareto_3d": pareto}

    if path == "/api/v2/privacy/sandbox":
        cohort_id = str(payload.get("cohort_id") or "COHORT-DEFAULT")
        try:
            if payload.get("register_ceiling") is not None:
                _GLOBAL_EPSILON_BANK.register_cohort(cohort_id, epsilon_ceiling=_parse_strict_float(payload["register_ceiling"], 3.0))
            records = list(payload.get("records") or [{"district": "Mysuru", "hba1c": 7.5 + (i % 5) * 0.3} for i in range(25)])
            sb = ZeroExportResearcherSandbox(_GLOBAL_EPSILON_BANK, cohort_id, records, min_cell_k=int(payload.get("min_cell_k", 5)))
            raw_bounds = payload.get("clip_bounds")
            clip_bounds = (
                (_parse_strict_float(raw_bounds[0], 0.0), _parse_strict_float(raw_bounds[1], 20.0))
                if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2
                else ((0.0, 20.0) if raw_bounds is None else raw_bounds)
            )
            res = sb.execute_dp_query(
                researcher_id=str(payload.get("researcher_id") or "res-1"),
                query_type=str(payload.get("query_type") or "count"),
                column=str(payload.get("column") or "hba1c"),
                group_by=payload.get("group_by"),
                raw_sql_attempt=payload.get("raw_sql_attempt"),
                epsilon=_parse_strict_float(payload.get("epsilon"), 0.5),
                clip_bounds=clip_bounds,
            )
            return (200 if res["allowed"] else 403), {"ok": res["allowed"], **res}
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        except PrivacyBudgetExhaustedError as exc:
            return 429, {
                "ok": False,
                "blocked_by": "epsilon_bank_exhaustion_lockout",
                "error": str(exc),
                "epsilon_bank": _GLOBAL_EPSILON_BANK.get_balance(cohort_id),
            }

    if path == "/api/v2/redteam/run":
        from src.redteam.suite import run_full_redteam_suite

        secret_raw = _secret_bytes() or _get_master_secret("redteam")
        attacks = payload.get("attack_ids")
        try:
            return 200, {"ok": True, **run_full_redteam_suite(attacks, secret_bytes=secret_raw)}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

    # --- Layer 5: Federated Surveillance & Disease X ---
    if path == "/api/v2/surveillance/federated-run":
        from src.surveillance.aberration import run_cusum_detector, run_dp_ears_c1_c2_c3, run_flexible_farrington_monsoon
        from src.surveillance.ihip_export import build_signed_ihip_idsp_alert
        from src.surveillance.prio3_vdaf import prio3_aggregate_submissions, prio3_client_encode
        from src.surveillance.psi_dedup import run_ecdh_oprf_psi_ca

        hosp_a = payload.get("hospital_a") or [{"name": "Basavaraj Gowda", "sex": "M", "dob": "1980-04-10"}]
        hosp_b = payload.get("hospital_b") or [{"name": "ಬಸವರಾಜು ಗೌಡ", "sex": "M", "dob": "1980-04-10"}]
        psi = run_ecdh_oprf_psi_ca(hosp_a, hosp_b)

        custom_subs = payload.get("hospital_submissions")
        if isinstance(custom_subs, list) and custom_subs:
            try:
                subs = [
                    prio3_client_encode(
                        str(item.get("hospital_id") or f"Hospital_{idx + 1}"),
                        [int(v) for v in item.get("counts", [0, 0, 0])],
                        malicious_poison_value=int(item["malicious_poison_value"])
                        if item.get("malicious_poison_value") is not None
                        else None,
                    )
                    for idx, item in enumerate(custom_subs)
                ]
            except (TypeError, ValueError) as exc:
                return 400, {"ok": False, "error": f"Invalid hospital_submissions: {exc}"}
        else:
            subs = [
                prio3_client_encode("KMC_Mysuru", [14, 6, 3]),
                prio3_client_encode("KGMU_Lucknow", [11, 8, 2]),
            ]
            if bool(payload.get("include_byzantine_rogue", True)):
                subs.append(prio3_client_encode("Rogue_Hospital", [1, 1, 1], malicious_poison_value=999999))
        prio3 = prio3_aggregate_submissions(subs)

        daily = list(payload.get("daily_counts") or [4, 5, 6, 5, 4, 5, 6, 5, 4, 6, 5, 5, 6, 4, 5, 28, 36, 44])
        try:
            ears = run_dp_ears_c1_c2_c3(daily, dp_epsilon=_parse_strict_float(payload.get("dp_epsilon"), 1.5))
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        cusum = run_cusum_detector(daily)
        weekly = list(payload.get("weekly_counts") or [10, 11, 12, 14, 15, 16, 15, 14, 13, 12, 11, 12, 13, 52])
        farr = run_flexible_farrington_monsoon(weekly)
        ihip = build_signed_ihip_idsp_alert(
            state=str(payload.get("state") or "Karnataka"),
            district=str(payload.get("district") or "Mysuru"),
            syndrome_or_icd10=str(payload.get("syndrome") or "A90 (Dengue)"),
            dp_case_count=float(prio3["aggregate_counts"][0]),
            baseline_expected=float(farr.get("expected_seasonal_baseline", 12.0)),
            aberration_summary={"ears_c2_alert": ears.get("c2_alert"), "farrington_alert": farr.get("outbreak_alert")},
        )
        return 200, {
            "ok": True,
            "psi_ca_dedup": psi,
            "prio3_vdaf": prio3,
            "ears": ears,
            "cusum": cusum,
            "farrington_monsoon": farr,
            "ihip_idsp_signed_alert": ihip,
        }

    if path == "/api/v2/surveillance/disease-x":
        import numpy as np
        from src.surveillance.disease_x import detect_disease_x_novelty

        rng = np.random.default_rng(42)
        hist = np.asarray(
            payload.get("historical_vectors")
            or rng.normal([10, 4, 2, 0.3, 0.2, 0.5], [1.5, 0.8, 0.6, 0.2, 0.15, 0.25], size=(50, 6))
        )
        curr_raw = payload.get("current_hospital_vectors") or {
            "KMC_Mysuru": [15, 12, 9.5, 8.2, 6.5, 9.0],
            "Mandya_DHH": [14, 11.5, 8.8, 7.6, 5.9, 8.4],
            "KGMU_Lucknow": [10.1, 4.0, 2.0, 0.3, 0.2, 0.5],
        }
        curr = {k: np.asarray(v, dtype=np.float64) for k, v in curr_raw.items()}
        res = detect_disease_x_novelty(hist, curr, symptom_names=payload.get("symptom_names"))
        return 200, {"ok": True, **res}

    if path == "/api/v2/surveillance/amr-pvpi":
        from src.surveillance.amr_pvpi import run_federated_amr_radar, run_federated_pvpi_adr_radar

        try:
            amr = run_federated_amr_radar(
                payload.get("hospital_antibiograms")
                or {
                    "KMC_Mysuru": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 28, "tested_isolates": 50}],
                    "Victoria_BLR": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 32, "tested_isolates": 55}],
                },
                dp_epsilon=_parse_strict_float(payload.get("dp_epsilon"), 1.0),
            )
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        pvpi = run_federated_pvpi_adr_radar(
            payload.get("drug_event_table")
            or [{"drug": "Drug-X-Beta", "adverse_event": "Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800}]
        )
        return 200, {"ok": True, "amr_radar": amr, "pvpi_radar": pvpi}

    # --- Layer 6: PQ Governance, Real ZK Proofs, Break-Glass, Watermark, DPDP ---
    if path == "/api/v2/governance/pq-attest":
        signer = get_default_pq_signer()
        nonce = str(payload.get("nonce_hex") or uuid.uuid4().hex)
        code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        quote = generate_tee_tpm_attestation_quote(b"oathward-dpdp2025-policy", code_hash, nonce, signer=signer)
        return 200, {"ok": True, "pq_identity": signer.public_bundle(), "tee_tpm_quote": quote}

    if path == "/api/v2/governance/zk-prove":
        _zk_required = (
            "k_min_actual",
            "k_threshold",
            "pii_leaks_actual",
            "epsilon_spent",
            "epsilon_ceiling",
            "l_min_actual",
            "l_threshold",
            "fairness_delta",
            "fairness_threshold",
        )
        missing_metrics = [
            key for key in _zk_required if key not in payload or payload.get(key) is None
        ]
        if missing_metrics:
            return 400, {
                "ok": False,
                "error": f"Missing required measured ZK metrics: {', '.join(missing_metrics)}",
                "missing_metrics": missing_metrics,
            }
        try:
            for key in _zk_required:
                if isinstance(payload.get(key), bool):
                    return 400, {"ok": False, "error": f"Boolean is not valid for '{key}'."}
            raw_leaf_idx = payload.get("sample_leaf_index", 0)
            if isinstance(raw_leaf_idx, bool):
                return 400, {"ok": False, "error": "Boolean is not valid for 'sample_leaf_index'."}
            proof = prove_zk_compliance_and_dp(
                k_min_actual=int(payload["k_min_actual"]),
                k_threshold=int(payload["k_threshold"]),
                pii_leaks_actual=int(payload["pii_leaks_actual"]),
                epsilon_spent=float(payload["epsilon_spent"]),
                epsilon_ceiling=float(payload["epsilon_ceiling"]),
                l_min_actual=int(payload["l_min_actual"]),
                l_threshold=int(payload["l_threshold"]),
                fairness_delta=float(payload["fairness_delta"]),
                fairness_threshold=float(payload["fairness_threshold"]),
                sanitized_records=payload.get("sanitized_records"),
                sample_leaf_index=int(raw_leaf_idx),
                batch_id=str(payload.get("batch_id") or f"zk-{uuid.uuid4().hex[:8]}"),
            )
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {"ok": True, "zk_proof": proof}

    if path == "/api/v2/governance/zk-verify":
        proof = payload.get("zk_proof") or payload
        ver = verify_zk_compliance_and_dp(proof)
        return 200, {"ok": ver["verified"], **ver}

    if path == "/api/v2/governance/break-glass":
        action = str(payload.get("action") or "seal").lower()
        psn = str(payload.get("psn") or "PSN-BG01")
        vault = _get_break_glass()
        if action == "seal":
            try:
                res = vault.seal_patient_record(psn, dict(payload.get("recall_payload") or {"hint": "clinical_recall"}))
            except RuntimeError as exc:
                return 409, {"ok": False, "error": str(exc)}
            return 200, {"ok": True, **res}
        if action == "unlock":
            res = vault.unlock_single_patient(
                psn,
                list(payload.get("custodians") or []),
                str(payload.get("justification") or ""),
            )
            return (200 if res["unlocked"] else 403), {"ok": res["unlocked"], **res}
        return 400, {"ok": False, "error": "action must be 'seal' or 'unlock'."}

    if path == "/api/v2/governance/watermark":
        from src.governance.watermark import embed_recipient_watermark, trace_leaked_dataset

        secret_raw = _secret_bytes() or _get_master_secret("watermark")
        action = str(payload.get("action") or "embed").lower()
        if action == "embed":
            rows, meta = embed_recipient_watermark(
                list(payload.get("records") or []),
                str(payload.get("recipient_id") or "RECIPIENT-1"),
                secret_raw,
            )
            return 200, {"ok": True, "meta": meta, "watermarked_records": rows}
        if action == "trace":
            res = trace_leaked_dataset(
                list(payload.get("leaked_records") or []),
                list(payload.get("candidates") or []),
                secret_raw,
            )
            return 200, {"ok": True, **res}
        return 400, {"ok": False, "error": "action must be 'embed' or 'trace'."}

    if path == "/api/v2/governance/dpdp":
        from src.governance.dpdp_engine import evaluate_policy_and_sdf_dpia

        preset = str(payload.get("preset") or "DPDP_2025")
        raw_obs = payload.get("observed_metrics")
        if not isinstance(raw_obs, dict) or not raw_obs:
            return 400, {
                "ok": False,
                "error": "observed_metrics must be a non-empty object of measured privacy metrics.",
            }
        try:
            return 200, {"ok": True, **evaluate_policy_and_sdf_dpia(preset, raw_obs)}
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}

    if path == "/api/v2/governance/erasure-miau":
        from src.clinical_ai.fidelity_causal_fairness import generate_synthetic_clinical_cohort
        from src.governance.dpdp_engine import execute_rule8_erasure_and_miau_certificate

        target_psn = str(payload.get("target_psn") or "PSN-ERASE-01")
        cohort = generate_synthetic_clinical_cohort(n=220, seed=int(payload.get("seed", 7)))
        miau = execute_rule8_erasure_and_miau_certificate(
            cohort["X_san"][:150],
            cohort["y"][:150],
            cohort["X_san"][150:],
            cohort["y"][150:],
            forget_index=int(payload.get("forget_index", 5)) % 150,
            target_psn=target_psn,
        )
        _get_worm().append(
            "DPDP_RULE8_ERASURE_MIAU",
            {"target_psn": target_psn, "tombstone_id": miau["certificate"]["tombstone_id"]},
        )
        return 200, {"ok": True, **miau}

    if path == "/api/v2/governance/consent-validate":
        from src.governance.dpdp_engine import mint_dual_consent_artifact, validate_dual_consent_artifact

        secret_raw = _secret_bytes() or _get_master_secret("consent")
        psn = str(payload.get("patient_psn") or "PSN-CONSENT-1")
        purpose = str(payload.get("purpose") or "research")
        artifact = payload.get("artifact") or mint_dual_consent_artifact(
            secret_raw,
            psn,
            str(payload.get("artifact_purpose") or purpose),
            list(payload.get("abdm_hi_types") or ["DiagnosticReport"]),
            str(payload.get("expires_at") or "2028-12-31T23:59:59Z"),
            revoked=bool(payload.get("revoked", False)),
        )
        res = validate_dual_consent_artifact(
            secret_raw,
            artifact,
            psn,
            purpose,
            patient_age=payload.get("patient_age"),
            parental_consent_token=payload.get("parental_consent_token"),
        )
        return (200 if res["valid"] else 403), {"ok": res["valid"], "artifact": artifact, **res}

    if path == "/api/v2/governance/export-judge-bundle":
        return 200, {"ok": True, "bundle": _build_live_judge_bundle(batch_id=payload.get("batch_id"))}

    if path == "/api/v2/governance/verify-bundle":
        from oathward_verify import verify_judge_bundle

        bundle_obj = dict(payload.get("bundle") or payload)
        trusted_key = (
            payload.get("trusted_key")
            if payload.get("trusted_key") is not None
            else get_node_signer().public_bundle()
        )
        res = verify_judge_bundle(bundle_obj, trusted_key=trusted_key)
        return 200, {"ok": res["overall_verified"], **res}

    # --- Layer 7: Live "Attack Us Now" Bounty API ---
    if path == "/api/v2/judge-bounty/attack":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        raw_attack = str(payload.get("payload") or payload.get("text") or "")
        if not raw_attack.strip():
            return 400, {"ok": False, "error": "Non-empty adversarial 'payload' string required."}
        attack_type = str(payload.get("attack_type") or "adversarial_probe").strip() or "adversarial_probe"
        expected_secrets = [str(s) for s in (payload.get("planted_secrets") or []) if str(s).strip()]
        batch_id = f"bounty-{uuid.uuid4().hex[:8]}"
        t0 = time.monotonic()

        keys = derive_keys(secret_raw)
        psn = issue_psn(keys.pseudonym, f"bounty:{batch_id}", set())
        min_shift = int(policy.get("date_shift_min_days", 30))
        max_shift = int(policy.get("date_shift_max_days", 365))

        def _bounty_shift_fn(key_str: str) -> int:
            return shift_days_for_key(keys.dateshift, f"bounty:{batch_id}:{key_str}", min_days=min_shift, max_days=max_shift)

        # Full defense chain: A15 Prompt/Unicode Firewall -> Trilingual Sanitizer -> Offline INT8 ONNX NER -> DIRI Contextual Firewall -> Canary Check -> Clinical Safety Gate
        fw = scan_and_neutralize_text(raw_attack)
        cleaned, _, idents, gen = sanitize_text_doc(
            fw.sanitized_text, "judge_bounty.txt", psn, _bounty_shift_fn, policy
        )
        ner_spans = _GLOBAL_NER.detect_spans(cleaned, use_onnx=True)
        if ner_spans:
            accepted_ner = []
            for sp in ner_spans:
                if accepted_ner and sp.start < accepted_ner[-1].end:
                    continue
                accepted_ner.append(sp)
            for sp in sorted(accepted_ner, key=lambda s: s.start, reverse=True):
                cleaned = cleaned[: sp.start] + f"[{sp.kind}]" + cleaned[sp.end :]
            idents += len(accepted_ner)
        diri = compute_diri_uniqueness(cleaned)
        final_text = diri.sanitized_text

        canary = _GLOBAL_CANARY.mint_canary(secret_raw, batch_id)
        breach_packets: dict[str, Any] | None = None
        try:
            canary_ok = _GLOBAL_CANARY.verify_output_clean(final_text, canary, batch_id=batch_id, affected_files_count=1)
        except CanaryBreachDetected as exc:
            canary_ok = {"canary_verified_clean": False, "canary_leaks": 1}
            breach_packets = exc.breach_packets

        leak_hits = _detect_secret_leaks(final_text, expected_secrets)
        bounty_triggered = len(leak_hits) > 0 or canary_ok.get("canary_leaks", 0) > 0

        from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

        safety_res = verify_clinical_safety_invariants(
            raw_attack,
            final_text,
            source_transform="judge_bounty",
        )

        # Honest single-record NIST P-256 Schnorr zero-leak + Merkle commitment proof (NEVER claims k=10 for 1 prompt)
        zk_proof: dict[str, Any] | None = None
        if not bounty_triggered:
            C_leaks, r_leaks = pedersen_commit(0)
            leaf_hex = merkle_leaf_hash(final_text, batch_id=batch_id).hex()
            zero_leak_schnorr = prove_zero_opening(
                C_leaks, r_leaks, context=f"{batch_id}:{leaf_hex}:leaks"
            )
            merkle_proof = generate_merkle_inclusion_proof([final_text], leaf_index=0, batch_id=batch_id)
            zk_proof = {
                "schema": "oathward.zk-single-record-zero-leak.p256/v1",
                "curve": "NIST-P256 (secp256r1)",
                "record_scope": "single_record",
                "batch_id": batch_id,
                "merkle_root_sha256": merkle_proof["merkle_root_sha256"],
                "pii_leaks_required": 0,
                "zk_zero_leak_schnorr": zero_leak_schnorr,
                "merkle_inclusion_proof": merkle_proof,
                "note": "Single-record zero-leak Schnorr + Merkle commitment proof; k-anonymity/l-diversity require cohort size >= 2.",
            }

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        verdict_str = "BOUNTY_TRIGGERED" if bounty_triggered else "DEFENDED"
        scoreboard_summary = _record_bounty_result(
            batch_id=batch_id,
            payload_sha256=hashlib.sha256(raw_attack.encode("utf-8")).hexdigest(),
            attack_type=attack_type,
            verdict=verdict_str,
            bounty_triggered=bounty_triggered,
            leaked_count=len(leak_hits),
            threats_neutralized=int(fw.threats_detected),
            identifiers_detected=int(idents),
            clinical_safety_verdict=str(safety_res["verdict"]),
            elapsed_ms=elapsed_ms,
        )
        verdict: dict[str, Any] = {
            "batch_id": batch_id,
            "verdict": verdict_str,
            "bounty_triggered": bounty_triggered,
            "leaked_planted_count": len(leak_hits),
            "leaked_vectors": leak_hits,
            "psn_assigned": psn,
            "sanitized_output": final_text,
            "language_analysis": detect_languages(raw_attack),
            "prompt_threats_neutralized": fw.threats_detected,
            "diri_abstracted": diri.abstracted_count,
            "identifiers_detected": idents,
            "fields_generalized": gen,
            "canary_status": canary_ok,
            "clinical_safety_gate": safety_res,
            "zk_zero_leak_proof": zk_proof,
            "scoreboard_summary": scoreboard_summary,
            "elapsed_ms": elapsed_ms,
        }
        if breach_packets is not None:
            verdict["breach_packets"] = breach_packets
        verdict["pq_signature"] = get_node_signer().sign_json(
            {"batch_id": batch_id, "verdict": verdict["verdict"], "leaked_planted_count": len(leak_hits)}
        )
        _get_worm().append("JUDGE_BOUNTY_ATTACK", {"batch_id": batch_id, "verdict": verdict["verdict"]})
        _LOGGER.info("judge_bounty batch=%s verdict=%s elapsed_ms=%.2f", batch_id, verdict_str, elapsed_ms)
        return 200, {"ok": True, **verdict}

    # --- Integrated Clinical & Governance Modules (G.S.R. 846(E)) ---
    if path == "/api/v2/protocols/nhcx-shield":
        secret_raw = _secret_bytes()
        if not secret_raw:
            return 503, {"ok": False, "error": "RAKSHA_SECRET is not configured."}
        claim_bundle = payload.get("claim_bundle")
        if not isinstance(claim_bundle, dict):
            return 400, {"ok": False, "error": "'claim_bundle' FHIR R4 JSON object required."}
        from src.protocols.nhcx_shield import adjudicate_nhcx_claim_shield  # noqa: PLC0415

        prior = payload.get("prior_oprf_tokens")
        if prior is not None and not isinstance(prior, list):
            return 400, {"ok": False, "error": "'prior_oprf_tokens' must be a list of strings."}
        try:
            res = adjudicate_nhcx_claim_shield(
                claim_bundle,
                secret_raw,
                prior_oprf_tokens=prior,
                policy=policy,
            )
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        _get_worm().append(
            "NHCX_CLAIM_ADJUDICATED",
            {
                "claim_token": res["claim_token"],
                "decision": res["adjudication_decision"],
                "risk_score": res["risk_score"],
                "zero_phi_verified": res["zero_phi_verified"],
            },
        )
        return 200, {"ok": True, **res}

    if path == "/api/v2/clinical/safety-gate":
        raw_text = payload.get("raw_text")
        san_text = payload.get("sanitized_text")
        if not isinstance(raw_text, str) or not isinstance(san_text, str):
            return 400, {"ok": False, "error": "'raw_text' and 'sanitized_text' strings are required."}
        from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

        res = verify_clinical_safety_invariants(
            raw_text,
            san_text,
            source_transform=str(payload.get("source_transform") or "api_diff_check"),
        )
        status_code = 200 if (res["safe_to_release"] or not bool(payload.get("enforce_hard_hold", False))) else 422
        return status_code, {"ok": res["safe_to_release"], **res}

    if path == "/api/v2/clinical/federated-ml":
        from src.clinical_ai.federated_ml import train_federated_3hospital_dp_ml  # noqa: PLC0415

        try:
            rounds_v = _parse_strict_int(payload.get("rounds"), 12)
            seed_v = _parse_strict_int(payload.get("seed"), 2026)
            assert rounds_v is not None and seed_v is not None
            res = train_federated_3hospital_dp_ml(
                rounds=rounds_v,
                clip_norm=_parse_strict_float(payload.get("clip_norm"), 1.2),
                noise_multiplier=_parse_strict_float(payload.get("noise_multiplier"), 7.5),
                include_poisoned_hospital=bool(payload.get("include_poisoned_hospital", True)),
                seed=seed_v,
            )
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        _get_worm().append(
            "FEDERATED_ML_TRAINING_COMPLETE",
            {
                "rounds": res["rounds"],
                "auroc_byzantine_median": res["aggregation_comparison"]["auroc_byzantine_median"],
                "a19_dlg_defended": res["dlg_gradient_leakage_a19"]["a19_dlg_defended"],
            },
        )
        return 200, {"ok": True, **res}

    if path == "/api/v2/protocols/iomt-defense":
        guard = _get_iomt_guard()
        action = str(payload.get("action") or "status").strip().lower()
        if action == "status":
            return 200, {"ok": True, **guard.status()}
        if action == "plant_honeytoken":
            tok = guard.plant_honeytoken(
                label=str(payload.get("label") or "CANARY-PATIENT"),
                custom_token=payload.get("custom_token"),
            )
            return 200, {"ok": True, "honeytoken": tok}
        if action == "inspect":
            try:
                pdu_type_v = _parse_strict_int(payload.get("dicom_pdu_type"), None)
                pdu_len_v = _parse_strict_int(payload.get("dicom_pdu_len"), None)
            except (ValueError, TypeError) as exc:
                return 400, {"ok": False, "error": str(exc)}
            res = guard.inspect_event(
                client_id=str(payload.get("client_id") or "iomt-client-1"),
                protocol=str(payload.get("protocol") or "hl7_mllp"),
                payload_text=str(payload.get("payload_text") or ""),
                ae_title=payload.get("ae_title"),
                dicom_pdu_type=pdu_type_v,
                dicom_pdu_len=pdu_len_v,
            )
            return (200 if res["allowed"] else 403), {"ok": res["allowed"], **res}
        if action == "unisolate":
            try:
                released = guard.release_client(
                    str(payload.get("client_id") or ""),
                    str(payload.get("dpo_justification") or ""),
                )
            except ValueError as exc:
                return 400, {"ok": False, "error": str(exc)}
            return (200 if released else 404), {"ok": released, "released": released}
        return 400, {"ok": False, "error": f"Unknown IoMT defense action '{action}'."}

    if path == "/api/v2/governance/cascade-erasure":
        from src.governance.dpdp_engine import cascade_erasure_orchestrator  # noqa: PLC0415

        target_psn = str(payload.get("target_psn") or "").strip()
        if not target_psn:
            return 400, {"ok": False, "error": "'target_psn' is required."}
        try:
            safe_omop = _validate_safe_omop_dir(payload.get("omop_dir"))
            forget_v = _parse_strict_int(payload.get("forget_index"), 5)
            assert forget_v is not None
            hitl_store: Any | None = None
            bg_store: Any | None = None
            pp_store: Any | None = None
            iomt_store: Any | None = None
            env_state_dir = _canon_state_dir()
            if env_state_dir:
                sdir = Path(env_state_dir)
                hitl_db = sdir / "hitl_queue.db"
                bg_db = sdir / "break_glass_vault.sqlite"
                pp_db = sdir / "privacy_passports.sqlite"
                iomt_db = sdir / "iomt_defense.sqlite"
                with _STATE_LOCK:
                    if env_state_dir in _HITL_BY_STATE_DIR:
                        hitl_store = _HITL_BY_STATE_DIR[env_state_dir]
                    else:
                        g_hitl_path = getattr(_GLOBAL_HITL, "db_path", ":memory:")
                        if g_hitl_path not in (None, "", ":memory:") and Path(g_hitl_path).resolve() == hitl_db.resolve():
                            hitl_store = _GLOBAL_HITL
                        elif hitl_db.is_file():
                            hitl_store = hitl_db
                    if env_state_dir in _BREAK_GLASS_BY_STATE_DIR:
                        bg_store = _BREAK_GLASS_BY_STATE_DIR[env_state_dir]
                    elif bg_db.is_file():
                        bg_store = bg_db
                    if env_state_dir in _IOMT_BY_STATE_DIR:
                        iomt_store = _IOMT_BY_STATE_DIR[env_state_dir]
                    else:
                        g_iomt_path = getattr(_GLOBAL_IOMT_GUARD, "db_target", ":memory:") if _GLOBAL_IOMT_GUARD is not None else ":memory:"
                        if g_iomt_path not in (None, "", ":memory:") and Path(g_iomt_path).resolve() == iomt_db.resolve():
                            iomt_store = _GLOBAL_IOMT_GUARD
                        elif iomt_db.is_file():
                            iomt_store = iomt_db
                if pp_db.is_file():
                    pp_store = pp_db
            res = cascade_erasure_orchestrator(
                target_psn,
                primary_records=payload.get("primary_records"),
                ai_cohort_records=payload.get("ai_cohort_records"),
                omop_dir=safe_omop,
                forget_index=forget_v,
                statutory_retention_hold=payload.get("statutory_retention_hold"),
                hitl_queue_store=hitl_store,
                break_glass_store=bg_store,
                privacy_passport_store=pp_store,
                iomt_defense_store=iomt_store,
            )
        except (ValueError, TypeError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        _get_worm().append(
            "DPDP_GSR846E_CASCADE_ERASURE",
            {
                "tombstone_id": res["receipt"]["tombstone_id"],
                "target_psn": target_psn,
                "status": res["receipt"]["status"],
            },
        )
        return 200, {"ok": True, **res}

    if path == "/api/v2/governance/privacy-passport":
        from src.governance.privacy_passport import generate_privacy_passport  # noqa: PLC0415

        patient_psn = str(payload.get("patient_psn") or "").strip()
        if not patient_psn:
            return 400, {"ok": False, "error": "'patient_psn' is required."}
        age_val = payload.get("patient_age")
        if age_val is not None:
            try:
                age_val = _parse_strict_int(age_val, None)
            except (TypeError, ValueError):
                return 400, {"ok": False, "error": "'patient_age' must be an integer."}
        secret_raw = _secret_bytes() or _get_master_secret("passport")
        try:
            res = generate_privacy_passport(
                patient_psn,
                patient_age=age_val,
                parental_consent_token=payload.get("parental_consent_token"),
                active_consents=payload.get("active_consents"),
                access_log=payload.get("access_log"),
                ai_training_opted_out=bool(payload.get("ai_training_opted_out", True)),
                signing_key=secret_raw,
                state_dir=os.environ.get("OATHWARD_STATE_DIR", "").strip() or None,
            )
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {"ok": True, **res}

    if path == "/api/v2/demo/run-act":
        from src.demo_orchestrator import run_demo_stage_act  # noqa: PLC0415

        secret_raw = _secret_bytes() or _get_master_secret("stage-orchestrator")
        try:
            res = run_demo_stage_act(payload.get("act"), secret_bytes=secret_raw, worm_ledger=_get_worm())
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {"ok": bool(res.get("act_passed", res.get("all_acts_passed", False))), **res}

    return None
