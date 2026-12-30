#!/usr/bin/env python3
"""HTTP API server exposing the Oath Ward sovereign clinical privacy pipeline.

Uses Python standard library only (`http.server.ThreadingHTTPServer`) so
offline/dependency constraints remain intact and `main.py` is unchanged.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

_LOGGER = logging.getLogger("oathward.api_server")
_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import main as pipeline_main
from src.privacy import shift_days_for_key
from src.pseudonym import issue_psn
from src.sanitize.text import sanitize_text_doc
from src.secure import MissingSecretError, derive_keys
from src.verify import verify_sanitized_file
from src import api_v2

DEFAULT_HOST = os.environ.get("BACKEND_HOST") or ("0.0.0.0" if (os.environ.get("RENDER") or (os.environ.get("PORT") and not os.environ.get("BACKEND_PORT"))) else "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("BACKEND_PORT") or os.environ.get("PORT") or "8000")
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_DRAIN_BYTES = 16 * 1024 * 1024
MAX_SNIPPET_BYTES = 256 * 1024
MAX_CUSTOM_FILES = 20
MAX_RECENT_RUNS = 12
RUN_ID_RE = re.compile(r"^[0-9a-f]{12,32}$")

RUNS_DIR = Path(os.environ.get("SECRET_WARDS_RUNS_DIR", str(BACKEND_ROOT / ".api_runs")))
DEV_INPUT_DIR = BACKEND_ROOT / "kit" / "dev" / "input"
DEV_TRUTH_PATH = BACKEND_ROOT / "kit" / "dev" / "truth" / "truth.json"
DEV_RAW_ATTACK_PATH = BACKEND_ROOT / "kit" / "dev" / "truth" / "raw_attack.json"
DEV_ATTACKER_DIR = BACKEND_ROOT / "kit" / "dev" / "attacker"
DEV_MANIFEST_PATH = BACKEND_ROOT / "kit" / "dev" / "dataset_manifest.json"
SCORING_TOML_PATH = BACKEND_ROOT / "kit" / "scoring.toml"
POLICY_PATH = BACKEND_ROOT / "config" / "policy.yaml"

WARDS_CATALOG: dict[str, dict[str, Any]] = {
    "sanjeevani": {
        "id": "sanjeevani",
        "name": "Sanjeevani Hospital",
        "code": "SNJ",
        "location": "Lucknow Urban Registry",
        "patterns": ("sanjeevani", "snj-"),
        "focus": "UHID + Aadhaar CSV/Discharge Bilingual Pipeline",
        "summary": "High-volume urban IPD/OPD discharge notes & registration exports linking UHID, Aadhaar, phone, and Hindi/Hinglish kinship headers.",
    },
    "arogya": {
        "id": "arogya",
        "name": "Arogya Kendra",
        "code": "ARG",
        "location": "Primary Care Clinic Node",
        "patterns": ("arogya",),
        "focus": "Legacy CSV Exports & Multi-script Clinic Notes",
        "summary": "Legacy clinic tabular exports with compound demographic columns, pincode prefixes, and Hinglish clinical remarks.",
    },
    "jeevanjyoti": {
        "id": "jeevanjyoti",
        "name": "Jeevan Jyoti Hospital",
        "code": "JJH",
        "location": "District Referral Center",
        "patterns": ("jeevan", "jjh-"),
        "focus": "TSV Ward Registries & Mixed-Script Summaries",
        "summary": "Tab-delimited ward registries (`jeevanjyoti_patients.tsv`) and referral summaries requiring deterministic HMAC pseudonyms across visits.",
    },
    "dhh": {
        "id": "dhh",
        "name": "District HQ Hospital (DHH)",
        "code": "DHH",
        "location": "Hardoi District Hub",
        "patterns": ("dhh",),
        "focus": "Nested JSON Patients, Claims & Diagnostic Labs",
        "summary": "Nested JSON patient trees (`dhh_patients.json`), billing claims, and FHIR/lab JSON bundles preserving schema integrity.",
    },
}

_PIPELINE_LOCK = threading.Lock()
_RUN_ORDER: list[str] = []

_WARMUP_LOCK = threading.Lock()
_WARMUP_STOP = threading.Event()
_WARMUP_THREAD: threading.Thread | None = None
_WARMUP_COMPONENTS = ("indic_ner", "prompt_firewall", "ocr", "whisper_tiny")
_WARMUP_STATUS: dict[str, Any] = {
    "state": "idle",
    "components": {},
    "elapsed_ms": 0.0,
    "errors": {},
}


def get_warmup_status() -> dict[str, Any]:
    """Return a thread-safe snapshot of background warm-up status."""
    with _WARMUP_LOCK:
        return {
            "state": _WARMUP_STATUS["state"],
            "components": {k: dict(v) for k, v in _WARMUP_STATUS["components"].items()},
            "elapsed_ms": _WARMUP_STATUS["elapsed_ms"],
            "errors": dict(_WARMUP_STATUS["errors"]),
        }


def _update_warmup_component(
    name: str,
    info: dict[str, Any],
    *,
    error: str | None = None,
    started_at: float | None = None,
) -> None:
    with _WARMUP_LOCK:
        _WARMUP_STATUS["components"][name] = dict(info)
        if error is not None:
            _WARMUP_STATUS["errors"][name] = error
        if started_at is not None:
            _WARMUP_STATUS["elapsed_ms"] = round((time.monotonic() - started_at) * 1000.0, 2)


def _run_background_warmup() -> None:
    """Lazily warm heavy offline ML/ONNX/OCR/ASR models in a daemon thread."""
    t_total = time.monotonic()
    stopped_early = False

    def _check_stop() -> bool:
        nonlocal stopped_early
        if _WARMUP_STOP.is_set():
            stopped_early = True
            return True
        return False

    try:
        # 1. IndicNEREngine ONNX session (reuse api_v2 singleton)
        if not _check_stop():
            t0 = time.monotonic()
            try:
                ner = api_v2._GLOBAL_NER
                backends = ner.available_backends()
                has_onnx = any(v for k, v in backends.items() if k != "contextual_frame")
                if not has_onnx:
                    _update_warmup_component(
                        "indic_ner",
                        {
                            "status": "skipped",
                            "reason": "no_onnx_models",
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                        },
                        started_at=t_total,
                    )
                else:
                    ner._lazy_load_onnx()
                    loaded_any = (
                        ner._pii_session is not None
                        or ner._gliner_session is not None
                        or ner._indicner_session is not None
                    )
                    if loaded_any:
                        _update_warmup_component(
                            "indic_ner",
                            {
                                "status": "ready",
                                "pii_onnx_loaded": ner._pii_session is not None,
                                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            },
                            started_at=t_total,
                        )
                    else:
                        _update_warmup_component(
                            "indic_ner",
                            {
                                "status": "error",
                                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                            },
                            error="onnx_session_unavailable",
                            started_at=t_total,
                        )
            except Exception as exc:
                _update_warmup_component(
                    "indic_ner",
                    {"status": "error", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                    error=type(exc).__name__,
                    started_at=t_total,
                )

        # 2. prompt_firewall TF-IDF + LinearSVC classifier
        if not _check_stop():
            t0 = time.monotonic()
            try:
                from src.security.prompt_firewall import _get_ml_bundle

                bundle = _get_ml_bundle()
                if bundle is not None:
                    _update_warmup_component(
                        "prompt_firewall",
                        {"status": "ready", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                        started_at=t_total,
                    )
                else:
                    _update_warmup_component(
                        "prompt_firewall",
                        {"status": "error", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                        error="ml_bundle_empty",
                        started_at=t_total,
                    )
            except Exception as exc:
                _update_warmup_component(
                    "prompt_firewall",
                    {"status": "error", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                    error=type(exc).__name__,
                    started_at=t_total,
                )

        # 3. RapidOCR + Indic OCR recognizers (if models exist)
        if not _check_stop():
            t0 = time.monotonic()
            try:
                from src.multimodal.document_pipeline import (
                    _get_indic_recognizers,
                    _get_ocr_engine,
                    get_indic_ocr_status,
                )

                ocr_status = get_indic_ocr_status(BACKEND_ROOT / "models")
                has_indic = bool(ocr_status.get("onnx_devanagari_hi") or ocr_status.get("onnx_kannada_kn"))
                rapid_ok = False
                rapid_err: str | None = None
                try:
                    rapid_ok = _get_ocr_engine() is not None
                except Exception as exc:
                    rapid_err = f"rapidocr:{type(exc).__name__}"

                indic_langs: list[str] = []
                indic_err: str | None = None
                if has_indic and not _check_stop():
                    try:
                        indic_map = _get_indic_recognizers(BACKEND_ROOT / "models")
                        indic_langs = sorted(indic_map.keys())
                        if not indic_langs:
                            indic_err = "indic_ocr:none_loaded"
                    except Exception as exc:
                        indic_err = f"indic_ocr:{type(exc).__name__}"

                elapsed = round((time.monotonic() - t0) * 1000.0, 2)
                err_parts = [p for p in (rapid_err, indic_err) if p]
                if rapid_ok and (not has_indic or indic_langs) and not err_parts:
                    _update_warmup_component(
                        "ocr",
                        {
                            "status": "ready",
                            "rapidocr_loaded": rapid_ok,
                            "indic_langs": indic_langs,
                            "elapsed_ms": elapsed,
                        },
                        started_at=t_total,
                    )
                elif rapid_ok or indic_langs:
                    _update_warmup_component(
                        "ocr",
                        {
                            "status": "partial",
                            "rapidocr_loaded": rapid_ok,
                            "indic_langs": indic_langs,
                            "elapsed_ms": elapsed,
                        },
                        error=";".join(err_parts) if err_parts else None,
                        started_at=t_total,
                    )
                elif not has_indic and rapid_err and "ModuleNotFoundError" in rapid_err:
                    _update_warmup_component(
                        "ocr",
                        {"status": "skipped", "reason": "ocr_deps_absent", "elapsed_ms": elapsed},
                        started_at=t_total,
                    )
                else:
                    _update_warmup_component(
                        "ocr",
                        {"status": "error", "rapidocr_loaded": False, "indic_langs": [], "elapsed_ms": elapsed},
                        error=";".join(err_parts) if err_parts else "ocr_unavailable",
                        started_at=t_total,
                    )
            except Exception as exc:
                _update_warmup_component(
                    "ocr",
                    {"status": "error", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                    error=type(exc).__name__,
                    started_at=t_total,
                )

        # 4. faster-whisper-tiny model loader (if models/whisper_tiny exists)
        if not _check_stop():
            t0 = time.monotonic()
            whisper_dir = BACKEND_ROOT / "models" / "whisper_tiny"
            if not ((whisper_dir / "model.bin").is_file() and (whisper_dir / "config.json").is_file()):
                _update_warmup_component(
                    "whisper_tiny",
                    {
                        "status": "skipped",
                        "reason": "model_not_found",
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    },
                    started_at=t_total,
                )
            else:
                try:
                    from src.multimodal.audio_pipeline import _get_asr_model

                    model = _get_asr_model(models_dir=BACKEND_ROOT / "models", model_name="whisper_tiny")
                    elapsed = round((time.monotonic() - t0) * 1000.0, 2)
                    if model is not None:
                        _update_warmup_component(
                            "whisper_tiny",
                            {"status": "ready", "elapsed_ms": elapsed},
                            started_at=t_total,
                        )
                    else:
                        _update_warmup_component(
                            "whisper_tiny",
                            {"status": "error", "elapsed_ms": elapsed},
                            error="whisper_model_load_failed",
                            started_at=t_total,
                        )
                except Exception as exc:
                    _update_warmup_component(
                        "whisper_tiny",
                        {"status": "error", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2)},
                        error=type(exc).__name__,
                        started_at=t_total,
                    )
    except Exception as exc:
        with _WARMUP_LOCK:
            _WARMUP_STATUS["errors"]["warmup"] = type(exc).__name__
    finally:
        with _WARMUP_LOCK:
            for comp in _WARMUP_COMPONENTS:
                cur = _WARMUP_STATUS["components"].get(comp)
                if cur is None or cur.get("status") == "pending":
                    _WARMUP_STATUS["components"][comp] = {"status": "stopped"}
                    stopped_early = True
            has_errors = bool(_WARMUP_STATUS["errors"])
            has_partial_or_err = any(
                v.get("status") in ("error", "partial", "stopped")
                for v in _WARMUP_STATUS["components"].values()
            )
            _WARMUP_STATUS["elapsed_ms"] = round((time.monotonic() - t_total) * 1000.0, 2)
            _WARMUP_STATUS["state"] = "partial" if (stopped_early or has_errors or has_partial_or_err) else "ready"
            final_state = _WARMUP_STATUS["state"]
            final_elapsed_ms = _WARMUP_STATUS["elapsed_ms"]
            final_error_count = len(_WARMUP_STATUS["errors"])
        try:
            _LOGGER.info(
                "warmup_complete state=%s elapsed_ms=%.2f errors=%d",
                final_state,
                final_elapsed_ms,
                final_error_count,
            )
        except Exception:
            pass


def start_background_warmup() -> threading.Thread:
    """Start non-blocking daemon warm-up thread (idempotent while already running)."""
    global _WARMUP_THREAD
    with _WARMUP_LOCK:
        if _WARMUP_THREAD is not None and _WARMUP_THREAD.is_alive():
            return _WARMUP_THREAD
        _WARMUP_STOP.clear()
        _WARMUP_STATUS["state"] = "warming"
        _WARMUP_STATUS["components"] = {c: {"status": "pending"} for c in _WARMUP_COMPONENTS}
        _WARMUP_STATUS["elapsed_ms"] = 0.0
        _WARMUP_STATUS["errors"] = {}
        thread = threading.Thread(target=_run_background_warmup, name="oathward-warmup", daemon=True)
        _WARMUP_THREAD = thread
        thread.start()
        return thread


def stop_background_warmup(timeout: float = 0.5) -> None:
    """Signal background warm-up thread to stop gracefully without raising."""
    _WARMUP_STOP.set()
    with _WARMUP_LOCK:
        thread = _WARMUP_THREAD
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        try:
            thread.join(timeout=timeout)
        except Exception:
            pass


def _load_dotenv_if_present() -> None:
    """Populate unset environment variables from backend/.env if it exists."""
    env_file = BACKEND_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _allowed_origin(req_origin: str | None) -> str:
    configured = os.environ.get("CORS_ALLOW_ORIGIN", "http://localhost:3000,http://127.0.0.1:3000").strip()
    if configured == "*":
        return "*"
    origins = [o.strip() for o in configured.split(",") if o.strip()]
    if req_origin and req_origin in origins:
        return req_origin
    return origins[0] if origins else "http://localhost:3000"


def _secret_bytes() -> bytes:
    return (os.environ.get("OATHWARD_SECRET") or os.environ.get("RAKSHA_SECRET") or "").encode("utf-8")


def _safe_rel_path(raw: str) -> str:
    norm = raw.replace("\\", "/").strip().lstrip("/")
    parts = [p for p in norm.split("/") if p and p not in (".", "..")]
    if not parts:
        raise ValueError("Invalid filename")
    return "/".join(parts)


def _prune_old_runs() -> None:
    while len(_RUN_ORDER) > MAX_RECENT_RUNS:
        oldest = _RUN_ORDER.pop(0)
        shutil.rmtree(RUNS_DIR / oldest, ignore_errors=True)


def _ward_files(ward_key: str) -> list[Path]:
    meta = WARDS_CATALOG.get(ward_key)
    if not meta or not DEV_INPUT_DIR.is_dir():
        return []
    pats = tuple(meta["patterns"])
    matched: list[Path] = []
    for p in sorted(DEV_INPUT_DIR.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.casefold()
        if any(pat in low for pat in pats):
            matched.append(p)
    return matched


def _preview_sanitized(out_dir: Path, limit: int = 8) -> list[dict[str, Any]]:
    san_dir = out_dir / "sanitized"
    if not san_dir.is_dir():
        return []
    previews: list[dict[str, Any]] = []
    for f in sorted(san_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(san_dir).as_posix()
        raw = f.read_text(encoding="utf-8", errors="replace")
        snippet = raw[:1200] + ("\n... [truncated]" if len(raw) > 1200 else "")
        previews.append({"path": f"sanitized/{rel}", "size_bytes": f.stat().st_size, "preview": snippet})
        if len(previews) >= limit:
            break
    return previews


def _validate_contract(inp_dir: Path, out_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    san = out_dir / "sanitized"
    if not san.is_dir():
        errors.append("missing output/sanitized/")
    report_path = out_dir / "report.json"
    if not report_path.is_file():
        errors.append("missing output/report.json")
    else:
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            if rep.get("schema") != "raksha-report/1":
                errors.append("unexpected report schema")
        except ValueError as exc:
            errors.append(f"invalid report.json: {exc}")
    rj = out_dir / "records.jsonl"
    if not rj.is_file():
        errors.append("missing output/records.jsonl")
    return (len(errors) == 0, errors)


def _execute_dev_score(inp_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    if not (DEV_TRUTH_PATH.is_file() and SCORING_TOML_PATH.is_file()):
        return None
    try:
        from tools.eval.score_local import score_output
        truth = json.loads(DEV_TRUTH_PATH.read_text(encoding="utf-8"))
        return score_output(
            inp_dir,
            out_dir,
            truth,
            SCORING_TOML_PATH,
            attacker_dir=DEV_ATTACKER_DIR if DEV_ATTACKER_DIR.is_dir() else None,
            raw_attack_path=DEV_RAW_ATTACK_PATH if DEV_RAW_ATTACK_PATH.is_file() else None,
            profile="small",
        )
    except Exception as exc:
        return {"error": f"scoring_unavailable: {type(exc).__name__}"}


def handle_health() -> tuple[int, dict[str, Any]]:
    policy = pipeline_main._load_policy(POLICY_PATH)
    secret_ok = bool(_secret_bytes())
    manifest = {}
    if DEV_MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(DEV_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    return 200, {
        "ok": True,
        "service": "oath-ward-api",
        "secret_configured": secret_ok,
        "dev_dataset_available": DEV_INPUT_DIR.is_dir(),
        "dataset_counts": manifest.get("counts"),
        "policy": policy,
        "wards_supported": list(WARDS_CATALOG.keys()),
    }


def handle_ward_detail(ward_key: str) -> tuple[int, dict[str, Any]]:
    meta = WARDS_CATALOG.get(ward_key)
    if not meta:
        return 404, {"ok": False, "error": f"Unknown hospital ward '{ward_key}'."}
    files = _ward_files(ward_key)
    by_channel: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    for p in files:
        rel = p.relative_to(DEV_INPUT_DIR).as_posix()
        ch = rel.split("/")[0] if "/" in rel else "root"
        by_channel[ch] = by_channel.get(ch, 0) + 1
        if len(samples) < 8:
            samples.append({"channel": ch, "file": p.name, "bytes": p.stat().st_size})
    return 200, {
        "ok": True,
        "ward": {
            "id": meta["id"],
            "name": meta["name"],
            "code": meta["code"],
            "location": meta["location"],
            "focus": meta["focus"],
            "summary": meta["summary"],
            "input_files_count": len(files),
            "channels": by_channel,
            "sample_files": samples,
        },
    }


def handle_sanitize_snippet(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    secret_raw = _secret_bytes()
    if not secret_raw:
        return 503, {"ok": False, "error": "RAKSHA_SECRET environment variable is not configured on the backend."}

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return 400, {"ok": False, "error": "'text' must be a non-empty string."}
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_SNIPPET_BYTES:
        return 413, {"ok": False, "error": f"Snippet exceeds {MAX_SNIPPET_BYTES} byte limit."}

    filename = str(payload.get("filename") or "ward_note.txt").strip() or "ward_note.txt"
    try:
        rel_name = _safe_rel_path(filename)
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

    ext = Path(rel_name).suffix.lower()
    t0 = time.monotonic()

    if ext in (".csv", ".tsv", ".json"):
        with tempfile.TemporaryDirectory(prefix="sw_snip_") as td:
            td_path = Path(td)
            inp_dir = td_path / "in"
            out_dir = td_path / "out"
            inp_dir.mkdir()
            (inp_dir / Path(rel_name).name).write_bytes(encoded)
            with _PIPELINE_LOCK:
                pipeline_main.run_pipeline(inp_dir, out_dir, POLICY_PATH)
            rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            previews = _preview_sanitized(out_dir, limit=1)
            status = "sanitized" if rep["counts"]["files_sanitized"] > 0 else "quarantined"
            san_text = ""
            if previews:
                san_file = out_dir / previews[0]["path"]
                san_text = san_file.read_text(encoding="utf-8", errors="replace")
            return 200, {
                "ok": True,
                "filename": rel_name,
                "format": ext.lstrip("."),
                "status": status,
                "sanitized_text": san_text,
                "counts": rep["counts"],
                "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
                "verified_clean": status == "sanitized",
            }

    keys = derive_keys(secret_raw)
    policy = pipeline_main._load_policy(POLICY_PATH)
    used_psns: set[str] = set()
    anchor = f"snippet:{rel_name}"
    psn = issue_psn(
        keys.pseudonym,
        anchor,
        used_psns,
        prefix=str(policy.get("psn_prefix", "PSN-")),
        n_chars=int(policy.get("psn_chars", 10)),
    )
    min_shift = int(policy.get("date_shift_min_days", 30))
    max_shift = int(policy.get("date_shift_max_days", 365))

    def shift_fn(key_str: str) -> int:
        return shift_days_for_key(keys.dateshift, key_str, min_days=min_shift, max_days=max_shift)

    sanitized_text, recs, idents, gen = sanitize_text_doc(text, rel_name, psn, shift_fn, policy)
    verified, reason = verify_sanitized_file("txt", None, None, None, rel_name, sanitized_text, secret_raw)
    return 200, {
        "ok": True,
        "filename": rel_name,
        "format": "txt",
        "status": "sanitized" if verified else "quarantined",
        "verification_reason": reason,
        "psn_assigned": psn,
        "sanitized_text": sanitized_text,
        "identifiers_detected": idents,
        "fields_generalized": gen,
        "records": recs,
        "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
        "verified_clean": verified,
    }


def handle_pipeline_run(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    secret_raw = _secret_bytes()
    if not secret_raw:
        return 503, {"ok": False, "error": "RAKSHA_SECRET environment variable is not configured on the backend."}

    mode = str(payload.get("mode") or "dev").strip().lower()
    include_score = bool(payload.get("include_score", True))
    if mode not in ("dev", "ward", "custom"):
        return 400, {"ok": False, "error": "mode must be 'dev', 'ward', or 'custom'."}

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:16]
    run_dir = RUNS_DIR / run_id
    out_dir = run_dir / "out"
    run_dir.mkdir(parents=True, exist_ok=True)

    temp_inp_ctx: tempfile.TemporaryDirectory[str] | None = None
    score_data: dict[str, Any] | None = None
    try:
        if mode == "dev":
            if DEV_INPUT_DIR.is_dir():
                inp_dir = DEV_INPUT_DIR
            else:
                # Graceful zero-PII synthetic demo fallback when legacy kit/ is absent
                temp_inp_ctx = tempfile.TemporaryDirectory(prefix="sw_dev_demo_")
                inp_dir = Path(temp_inp_ctx.name)
                (inp_dir / "demo_opd_note.txt").write_text(
                    "Patient Name: Ramesh Rao\n"
                    "Age: 46/M\n"
                    "District: Mysuru\n"
                    "Diagnosis: Dengue (A90), HbA1c 8.1%, Tab Paracetamol 500 mg OD.\n",
                    encoding="utf-8",
                )
                include_score = False
        elif mode == "ward":
            ward_key = str(payload.get("ward") or "").strip().lower()
            ward_files = _ward_files(ward_key)
            if not ward_files:
                return 404, {"ok": False, "error": f"No dataset files found for ward '{ward_key}'."}
            temp_inp_ctx = tempfile.TemporaryDirectory(prefix="sw_ward_")
            inp_dir = Path(temp_inp_ctx.name)
            for src in ward_files:
                rel = src.relative_to(DEV_INPUT_DIR)
                dst = inp_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        else:
            files_in = payload.get("files")
            if not isinstance(files_in, list) or not files_in:
                return 400, {"ok": False, "error": "custom mode requires a non-empty 'files' array."}
            if len(files_in) > MAX_CUSTOM_FILES:
                return 400, {"ok": False, "error": f"At most {MAX_CUSTOM_FILES} files allowed per request."}
            temp_inp_ctx = tempfile.TemporaryDirectory(prefix="sw_custom_")
            inp_dir = Path(temp_inp_ctx.name)
            for idx, item in enumerate(files_in):
                if not isinstance(item, dict):
                    return 400, {"ok": False, "error": f"files[{idx}] must be an object."}
                raw_path = str(item.get("path") or f"record_{idx + 1}.txt")
                content = item.get("content")
                if not isinstance(content, str):
                    return 400, {"ok": False, "error": f"files[{idx}].content must be a string."}
                rel = _safe_rel_path(raw_path)
                dst = inp_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")

        with _PIPELINE_LOCK:
            rc = pipeline_main.run_pipeline(inp_dir, out_dir, POLICY_PATH)

        contract_ok, contract_errors = _validate_contract(inp_dir, out_dir)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        records_lines = (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        records_preview = [json.loads(line) for line in records_lines[:10] if line.strip()]
        quarantined_files = [ent for ent in report.get("files", []) if ent.get("status") != "sanitized"][:10]
        sanitized_previews = _preview_sanitized(out_dir, limit=6)

        if mode == "dev" and include_score:
            score_data = _execute_dev_score(inp_dir, out_dir)

        _RUN_ORDER.append(run_id)
        _prune_old_runs()

        return 200, {
            "ok": rc == 0 and contract_ok,
            "run_id": run_id,
            "mode": mode,
            "contract_ok": contract_ok,
            "contract_errors": contract_errors,
            "report": report,
            "score": score_data,
            "sanitized_preview": sanitized_previews,
            "quarantined_files": quarantined_files,
            "records_preview": records_preview,
            "download_url": f"/api/outputs/{run_id}/bundle.zip",
            "report_url": f"/api/outputs/{run_id}/report.json",
        }
    except MissingSecretError:
        shutil.rmtree(run_dir, ignore_errors=True)
        return 503, {"ok": False, "error": "RAKSHA_SECRET environment variable is not configured on the backend."}
    except Exception as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        return 500, {"ok": False, "error": f"Pipeline failed: {type(exc).__name__}"}
    finally:
        if temp_inp_ctx is not None:
            temp_inp_ctx.cleanup()


class SecretWardsHandler(BaseHTTPRequestHandler):
    server_version = "SecretWardsAPI/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _resolve_request_id(self) -> str:
        incoming = str(self.headers.get("X-Request-Id") or "").strip()
        if incoming and _SAFE_REQ_ID_RE.match(incoming):
            return incoming
        return uuid.uuid4().hex

    def _client_ip(self) -> str:
        return str(self.client_address[0]) if self.client_address else "unknown"

    def _send_security_headers(self, request_id: str) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Request-Id", request_id)

    def _send_cors_headers(self) -> None:
        origin = _allowed_origin(self.headers.get("Origin"))
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key, Authorization, X-Request-Id")
        self.send_header("Access-Control-Expose-Headers", "Content-Disposition, X-Request-Id")
        self.send_header("Vary", "Origin")

    def _send_json(
        self,
        status: int,
        body: dict[str, Any],
        *,
        request_id: str | None = None,
        extra_headers: dict[str, str] | None = None,
        t0: float | None = None,
        log_path: str | None = None,
    ) -> None:
        req_id = request_id or self._resolve_request_id()
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self._send_security_headers(req_id)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        if t0 is not None and log_path is not None:
            _LOGGER.info(
                "http method=%s path=%s status=%d elapsed_ms=%.2f req_id=%s",
                self.command,
                log_path,
                status,
                (time.monotonic() - t0) * 1000.0,
                req_id,
            )

    def _drain_request_body(self) -> None:
        """Drain bounded request body on early 401/429/400 exits to prevent Windows TCP RST (WinError 10053)."""
        if (self.command or "").upper() not in ("POST", "PUT", "PATCH"):
            return
        if str(self.headers.get("Expect") or "").strip().lower() == "100-continue":
            self.close_connection = True
            return
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if "chunked" in str(self.headers.get("Transfer-Encoding") or "").lower():
                self.close_connection = True
            return
        try:
            length = int(raw_len)
        except ValueError:
            self.close_connection = True
            return
        if length <= 0:
            return
        remaining = min(length, MAX_DRAIN_BYTES)
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (OSError, ValueError):
            self.close_connection = True
        if length > MAX_DRAIN_BYTES:
            self.close_connection = True

    def _guard_request(self, path: str, request_id: str, t0: float) -> bool:
        """Enforce optional API key auth and per-IP rate limit; return True if allowed."""
        auth_ok, auth_status, auth_err = api_v2.check_api_key(path, self.command, self.headers)
        if not auth_ok:
            self._drain_request_body()
            self._send_json(
                auth_status,
                {"ok": False, "error": auth_err or "Unauthorized"},
                request_id=request_id,
                t0=t0,
                log_path=path,
            )
            return False
        rl_ok, retry_after = api_v2.check_rate_limit(self._client_ip())
        if not rl_ok:
            self._drain_request_body()
            self._send_json(
                429,
                {"ok": False, "error": "Rate limit exceeded.", "retry_after_seconds": retry_after},
                request_id=request_id,
                extra_headers={"Retry-After": str(retry_after)},
                t0=t0,
                log_path=path,
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        if "chunked" in str(self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
            raise ValueError("Chunked transfer encoding is not supported")
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len or 0)
        except ValueError as exc:
            self.close_connection = True
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            if length > MAX_BODY_BYTES:
                self._drain_request_body()
            raise ValueError("Request body empty or too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self) -> None:
        req_id = self._resolve_request_id()
        self.send_response(204)
        self._send_cors_headers()
        self._send_security_headers(req_id)
        self.end_headers()

    def do_GET(self) -> None:
        t0 = time.monotonic()
        req_id = self._resolve_request_id()
        parsed = urlparse(self.path)
        path = parsed.path
        query_params = parse_qs(parsed.query, keep_blank_values=False)

        if path in ("/", "/healthz"):
            self._send_json(
                200,
                {
                    "ok": True,
                    "service": "oath-ward-api",
                    "health": "/api/v2/health",
                    "api_version": "2.0",
                },
                request_id=req_id,
                t0=t0,
                log_path=path,
            )
            return

        if not self._guard_request(path, req_id, t0):
            return

        if path.startswith("/api/v2/"):
            try:
                res = api_v2.handle_v2_get(path, query_params=query_params)
            except Exception as exc:
                _LOGGER.exception("Unhandled error in GET %s (req_id=%s)", path, req_id)
                self._send_json(
                    500,
                    {"ok": False, "error": "Internal server error", "error_type": type(exc).__name__, "request_id": req_id},
                    request_id=req_id,
                    t0=t0,
                    log_path=path,
                )
                return
            if res is not None:
                code, body = res
                self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
                return
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"}, request_id=req_id, t0=t0, log_path=path)
            return

        if path == "/api/health":
            code, body = handle_health()
            self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
            return

        if path == "/api/wards":
            wards = [handle_ward_detail(k)[1]["ward"] for k in WARDS_CATALOG]
            self._send_json(200, {"ok": True, "wards": wards}, request_id=req_id, t0=t0, log_path=path)
            return

        if path.startswith("/api/wards/"):
            ward_key = path[len("/api/wards/"):].strip("/").lower()
            code, body = handle_ward_detail(ward_key)
            self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
            return

        m_rep = re.fullmatch(r"/api/outputs/([0-9a-f]{12,32})/report\.json", path)
        if m_rep:
            run_id = m_rep.group(1)
            rep_file = RUNS_DIR / run_id / "out" / "report.json"
            if not rep_file.is_file():
                self._send_json(404, {"ok": False, "error": "Run report not found."}, request_id=req_id, t0=t0, log_path=path)
                return
            data = rep_file.read_bytes()
            self.send_response(200)
            self._send_cors_headers()
            self._send_security_headers(req_id)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        m_zip = re.fullmatch(r"/api/outputs/([0-9a-f]{12,32})/bundle\.zip", path)
        if m_zip:
            run_id = m_zip.group(1)
            out_dir = RUNS_DIR / run_id / "out"
            if not out_dir.is_dir():
                self._send_json(404, {"ok": False, "error": "Run output bundle not found."}, request_id=req_id, t0=t0, log_path=path)
                return
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                tmp_zip = Path(tf.name)
            try:
                with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for p in sorted(out_dir.rglob("*")):
                        if p.is_file():
                            zf.write(p, p.relative_to(out_dir).as_posix())
                data = tmp_zip.read_bytes()
            finally:
                tmp_zip.unlink(missing_ok=True)
            self.send_response(200)
            self._send_cors_headers()
            self._send_security_headers(req_id)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="oath-ward-{run_id}.zip"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"}, request_id=req_id, t0=t0, log_path=path)

    def do_POST(self) -> None:
        t0 = time.monotonic()
        req_id = self._resolve_request_id()
        path = urlparse(self.path).path

        if not self._guard_request(path, req_id, t0):
            return

        try:
            payload = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON payload: {exc}"}, request_id=req_id, t0=t0, log_path=path)
            return

        if path.startswith("/api/v2/"):
            policy = pipeline_main._load_policy(POLICY_PATH)
            try:
                res = api_v2.handle_v2_post(path, payload, policy)
            except Exception as exc:
                _LOGGER.exception("Unhandled error in POST %s (req_id=%s)", path, req_id)
                self._send_json(
                    500,
                    {"ok": False, "error": "Internal server error", "error_type": type(exc).__name__, "request_id": req_id},
                    request_id=req_id,
                    t0=t0,
                    log_path=path,
                )
                return
            if res is not None:
                code, body = res
                self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
                return
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"}, request_id=req_id, t0=t0, log_path=path)
            return

        if path == "/api/sanitize-snippet":
            code, body = handle_sanitize_snippet(payload)
            self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
            return

        if path == "/api/pipeline/run":
            code, body = handle_pipeline_run(payload)
            self._send_json(code, body, request_id=req_id, t0=t0, log_path=path)
            return

        self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"}, request_id=req_id, t0=t0, log_path=path)


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    _load_dotenv_if_present()
    return ThreadingHTTPServer((host, port), SecretWardsHandler)


def main() -> int:
    _load_dotenv_if_present()
    srv = create_server(DEFAULT_HOST, DEFAULT_PORT)
    if os.environ.get("OATHWARD_WARMUP", "0").strip() == "1":
        start_background_warmup()
    print(f"Oath Ward API server listening on http://{DEFAULT_HOST}:{DEFAULT_PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            stop_background_warmup()
        finally:
            try:
                srv.server_close()
            finally:
                api_v2_mod = sys.modules.get("src.api_v2")
                close_fn = getattr(api_v2_mod, "close_state_caches", None) if api_v2_mod is not None else None
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
