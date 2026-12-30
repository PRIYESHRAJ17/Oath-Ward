#!/usr/bin/env python3
r"""One-Command Offline Stage Pre-Flight Checker for OathWard (`tools/stage_preflight.py`).

Verifies all 7 readiness gates without any network access:
  1. Cold boot time < 2.0s (fresh subprocess importing `api_server`)
  2. Base RSS < 512 MB (fresh subprocess after cold import)
  3. Offline air-gap self-check passes (TCP / connect_ex / UDP / DNS blocked; loopback allowed)
  4. `demo_pack/manifest.json` SHA-256 & byte-size integrity 100% intact (and zero duplicate `judge_bundle.json`)
  5. `oathward_verify.py --strict --trusted-key demo_pack/node_public_key.json --bundle demo_pack/judge_bundle.json` exits 0
  6. All 5 Acts (`act1`..`act5`) run live end-to-end and pass (`acts_passed == 5`) with per-act timing breakdown
  7. Frontend readiness (required files exist, `node --check` passes, zero external CDN URLs) and clean git HEAD

Usage:
  .\.venv\Scripts\python.exe tools\stage_preflight.py
  .\.venv\Scripts\python.exe tools\stage_preflight.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEMO_ROOT = REPO_ROOT / "demo_pack"
EXPECTED_HEAD_PREFIX = os.environ.get("OATHWARD_EXPECTED_HEAD_PREFIX", "").strip()
COLD_BOOT_LIMIT_S = 2.0
BASE_RSS_LIMIT_MB = 512.0


def _check_cold_boot_and_rss() -> tuple[dict[str, Any], dict[str, Any]]:
    probe_code = (
        "import json, time; "
        "t0 = time.perf_counter(); "
        "import api_server; "
        "dt = time.perf_counter() - t0; "
        "from src.secure import peak_rss_mb; "
        "print(json.dumps({'cold_boot_s': round(dt, 4), 'base_rss_mb': float(peak_rss_mb())}))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        err = f"{type(exc).__name__}: {exc}"[:300]
        return (
            {"passed": False, "limit_s": COLD_BOOT_LIMIT_S, "cold_boot_s": None, "error": err},
            {"passed": False, "limit_mb": BASE_RSS_LIMIT_MB, "base_rss_mb": None, "error": err},
        )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:300]
        return (
            {"passed": False, "limit_s": COLD_BOOT_LIMIT_S, "cold_boot_s": None, "error": err},
            {"passed": False, "limit_mb": BASE_RSS_LIMIT_MB, "base_rss_mb": None, "error": err},
        )
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        boot_s = float(data["cold_boot_s"])
        rss_mb = float(data["base_rss_mb"])
    except (IndexError, ValueError, KeyError, json.JSONDecodeError) as exc:
        err = f"probe_parse_error: {type(exc).__name__}"
        return (
            {"passed": False, "limit_s": COLD_BOOT_LIMIT_S, "cold_boot_s": None, "error": err},
            {"passed": False, "limit_mb": BASE_RSS_LIMIT_MB, "base_rss_mb": None, "error": err},
        )
    return (
        {"passed": boot_s < COLD_BOOT_LIMIT_S, "cold_boot_s": boot_s, "limit_s": COLD_BOOT_LIMIT_S},
        {"passed": 0.0 < rss_mb < BASE_RSS_LIMIT_MB, "base_rss_mb": rss_mb, "limit_mb": BASE_RSS_LIMIT_MB},
    )


def _check_airgap() -> dict[str, Any]:
    from src.security.airgap import run_airgap_self_check

    res = run_airgap_self_check()
    return {"passed": bool(res.get("airgap_verified")), **res}


def _check_demo_manifest_integrity() -> dict[str, Any]:
    manifest_path = DEMO_ROOT / "manifest.json"
    if not manifest_path.is_file():
        return {"passed": False, "error": "manifest_missing"}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"passed": False, "error": f"manifest_invalid_json: {type(exc).__name__}"}
    if not isinstance(manifest, dict):
        return {"passed": False, "error": "manifest_not_object"}
    files = list(manifest.get("files") or [])
    mismatches: list[dict[str, Any]] = []
    duplicates: list[str] = []
    listed_paths: set[str] = set()

    for entry in files:
        if not isinstance(entry, dict) or "path" not in entry or "bytes" not in entry or "sha256" not in entry:
            mismatches.append({"path": str(entry), "reason": "malformed_entry"})
            continue
        rel = str(entry["path"])
        if rel in listed_paths:
            duplicates.append(rel)
            continue
        listed_paths.add(rel)
        fp = DEMO_ROOT / rel
        if not fp.is_file():
            mismatches.append({"path": rel, "reason": "missing"})
            continue
        actual_bytes = fp.stat().st_size
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_bytes != int(entry["bytes"]) or actual_sha != str(entry["sha256"]):
            mismatches.append(
                {
                    "path": rel,
                    "reason": "hash_or_size_mismatch",
                    "expected_bytes": int(entry["bytes"]),
                    "actual_bytes": actual_bytes,
                    "expected_sha256": str(entry["sha256"]),
                    "actual_sha256": actual_sha,
                }
            )

    actual_paths = {
        p.relative_to(DEMO_ROOT).as_posix()
        for p in DEMO_ROOT.rglob("*")
        if p.is_file() and p.name not in ("manifest.json", "README.md")
    }
    unlisted = sorted(actual_paths - listed_paths)
    bundle_copies = sorted(
        p.relative_to(DEMO_ROOT).as_posix()
        for p in DEMO_ROOT.rglob("judge_bundle.json")
        if p.is_file()
    )
    sibling_key_present = (DEMO_ROOT / "node_public_key.json").is_file()
    ok = (
        len(files) > 0
        and len(duplicates) == 0
        and len(mismatches) == 0
        and len(unlisted) == 0
        and bundle_copies == ["judge_bundle.json"]
        and sibling_key_present
    )
    return {
        "passed": ok,
        "files_verified": len(listed_paths) - sum(1 for m in mismatches if m.get("reason") != "malformed_entry"),
        "files_expected": len(files),
        "duplicates": duplicates,
        "mismatches": mismatches,
        "unlisted_files": unlisted,
        "judge_bundle_copies": bundle_copies,
        "sibling_node_public_key_present": sibling_key_present,
    }


def _check_strict_offline_verifier() -> dict[str, Any]:
    t0 = time.perf_counter()
    bundle_path = DEMO_ROOT / "judge_bundle.json"
    key_path = DEMO_ROOT / "node_public_key.json"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "oathward_verify.py"),
                "--strict",
                "--trusted-key",
                str(key_path),
                "--bundle",
                str(bundle_path),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "passed": False,
            "exit_code": None,
            "trust_mode": None,
            "checks_run": 0,
            "warnings": [],
            "error": f"{type(exc).__name__}: {exc}"[:200],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: dict[str, Any] = {}
    try:
        payload = json.loads(proc.stdout) if proc.stdout.strip() else {}
    except json.JSONDecodeError:
        payload = {"raw_stdout": proc.stdout.strip()[:300]}
    return {
        "passed": proc.returncode == 0 and bool(payload.get("overall_verified")),
        "exit_code": proc.returncode,
        "trust_mode": payload.get("trust_mode"),
        "checks_run": payload.get("checks_run"),
        "warnings": payload.get("warnings") or [],
        "error": payload.get("error") or (proc.stderr.strip()[:200] if proc.returncode != 0 else None),
        "elapsed_ms": elapsed_ms,
    }


def _check_all_5_acts() -> dict[str, Any]:
    from src.demo_orchestrator import run_demo_stage_act

    t0 = time.perf_counter()
    try:
        res = run_demo_stage_act("all")
    except Exception as exc:
        return {
            "passed": False,
            "acts_executed": 0,
            "acts_passed": 0,
            "act_statuses": {},
            "act_timings_ms": {},
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    act_results = res.get("results") or {}
    timings_ms = {k: v.get("elapsed_ms") for k, v in act_results.items()}
    statuses = {k: bool(v.get("act_passed")) for k, v in act_results.items()}
    act4 = act_results.get("act4") or {}
    act4_casc = act4.get("cascade_erasure") or {}
    return {
        "passed": bool(res.get("all_acts_passed")) and int(res.get("acts_passed", 0)) == 5,
        "acts_executed": int(res.get("acts_executed", 0)),
        "acts_passed": int(res.get("acts_passed", 0)),
        "act_statuses": statuses,
        "act_timings_ms": timings_ms,
        "total_elapsed_ms": total_ms,
        "act4_miau_mode": act4_casc.get("miau_mode"),
        "act4_omop_tables_with_erasure": act4_casc.get("omop_tables_with_erasure"),
        "act4_omop_rows_erased": act4_casc.get("omop_rows_erased"),
        "act4_omop_zero_residual_verified": act4_casc.get("omop_zero_residual_verified"),
        "act4_strict_bundle_verified": bool((act4.get("judge_bundle_verification") or {}).get("overall_verified")),
    }


FRONTEND_REQUIRED_FILES = (
    "frontend/server.mjs",
    "frontend/package.json",
    "frontend/index.html",
    "frontend/console.html",
    "frontend/assets/secret-wards-api.js",
    "frontend/assets/oathward-v2-api.js",
    "frontend/assets/oathward-console.css",
    "frontend/assets/oathward-console.js",
    "frontend/assets/main-BYq3OzcY.js",
)
FRONTEND_SYNTAX_FILES = (
    "frontend/server.mjs",
    "frontend/assets/secret-wards-api.js",
    "frontend/assets/oathward-v2-api.js",
    "frontend/assets/oathward-console.js",
)
FRONTEND_HTML_FILES = (
    "frontend/index.html",
    "frontend/console.html",
)
_EXTERNAL_ASSET_RE = re.compile(
    r"""<(?:link|script)\b[^>]*\b(?:href|src)\s*=\s*["']https?://[^"']+["']""",
    re.IGNORECASE,
)


def _check_git_guardrails() -> dict[str, Any]:
    head_proc = subprocess.run(
        ["git", "log", "-1", "--oneline"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=10,
    )
    head_line = head_proc.stdout.strip()

    missing_files = [rel for rel in FRONTEND_REQUIRED_FILES if not (REPO_ROOT / rel).is_file()]

    node_exe = shutil.which("node")
    syntax_errors: dict[str, str] = {}
    syntax_checked: list[str] = []
    if not node_exe:
        syntax_errors["node"] = "node executable not found on PATH"
    else:
        for rel in FRONTEND_SYNTAX_FILES:
            fp = REPO_ROOT / rel
            if not fp.is_file():
                continue
            proc = subprocess.run(
                [node_exe, "--check", str(fp)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
            )
            syntax_checked.append(rel)
            if proc.returncode != 0:
                syntax_errors[rel] = (proc.stderr or proc.stdout).strip()[:200]

    external_urls: dict[str, list[str]] = {}
    for rel in FRONTEND_HTML_FILES:
        fp = REPO_ROOT / rel
        if not fp.is_file():
            continue
        html = fp.read_text(encoding="utf-8", errors="replace")
        hits = _EXTERNAL_ASSET_RE.findall(html)
        if hits:
            external_urls[rel] = hits

    frontend_ready = (
        len(missing_files) == 0
        and len(syntax_errors) == 0
        and len(external_urls) == 0
        and len(syntax_checked) == len(FRONTEND_SYNTAX_FILES)
    )
    head_ok = bool(head_proc.returncode == 0 and head_line) and (
        not EXPECTED_HEAD_PREFIX or head_line.startswith(EXPECTED_HEAD_PREFIX)
    )
    ok = head_ok and frontend_ready
    return {
        "passed": ok,
        "frontend_ready": frontend_ready,
        "missing_files": missing_files,
        "syntax_checked": syntax_checked,
        "syntax_errors": syntax_errors,
        "external_urls": external_urls,
        "head_line": head_line,
        "expected_head_prefix": EXPECTED_HEAD_PREFIX,
    }


def run_preflight() -> dict[str, Any]:
    t0 = time.perf_counter()
    cold_boot, base_rss = _check_cold_boot_and_rss()
    checks = {
        "cold_boot": cold_boot,
        "base_rss": base_rss,
        "airgap_self_check": _check_airgap(),
        "demo_pack_manifest": _check_demo_manifest_integrity(),
        "strict_offline_verifier": _check_strict_offline_verifier(),
        "five_acts_live": _check_all_5_acts(),
        "git_guardrails": _check_git_guardrails(),
    }
    passed_count = sum(1 for c in checks.values() if c.get("passed"))
    total_count = len(checks)
    return {
        "schema": "oathward.stage-preflight/v1",
        "overall_passed": passed_count == total_count,
        "checks_passed": passed_count,
        "checks_total": total_count,
        "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "checks": checks,
    }


def _format_report(report: dict[str, Any]) -> str:
    sep = "=" * 72
    lines = [
        sep,
        f"  OathWard Stage Pre-Flight: {'PASS' if report['overall_passed'] else 'FAIL'} "
        f"({report['checks_passed']}/{report['checks_total']} gates, {report['total_elapsed_ms']:.1f} ms)",
        sep,
    ]
    c = report["checks"]
    cb = c["cold_boot"]
    rss = c["base_rss"]
    ag = c["airgap_self_check"]
    dm = c["demo_pack_manifest"]
    ov = c["strict_offline_verifier"]
    fa = c["five_acts_live"]
    gg = c["git_guardrails"]

    def _row(label: str, ok: bool, detail: str) -> None:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label:<28} {detail}")

    _row(
        "1. Cold boot (<2.0s)",
        cb["passed"],
        f"{cb.get('cold_boot_s')}s" if cb.get("cold_boot_s") is not None else f"error={cb.get('error')}",
    )
    _row(
        "2. Base RSS (<512 MB)",
        rss["passed"],
        f"{rss.get('base_rss_mb')} MB" if rss.get("base_rss_mb") is not None else f"error={rss.get('error')}",
    )
    _row("3. Air-gap self-check", ag["passed"], f"blocked_probes={ag.get('blocked_probe_count')}")
    dm_detail = (
        f"error={dm.get('error')}"
        if dm.get("error")
        else f"{dm.get('files_verified')}/{dm.get('files_expected')} sha256 ok | bundles={dm.get('judge_bundle_copies')}"
        + (f" | dups={len(dm.get('duplicates') or [])}" if dm.get("duplicates") else "")
        + (f" | unlisted={len(dm.get('unlisted_files') or [])}" if dm.get("unlisted_files") else "")
        + (" | missing_sibling_key" if dm.get("sibling_node_public_key_present") is False else "")
    )
    _row("4. demo_pack manifest", dm["passed"], dm_detail)
    _row(
        "5. oathward_verify --strict",
        ov["passed"],
        f"exit={ov.get('exit_code')} trust={ov.get('trust_mode')} ({ov.get('elapsed_ms')} ms)"
        + (f" error={ov.get('error')}" if not ov["passed"] and ov.get("error") else ""),
    )
    _row(
        "6. Live 5-Act Orchestrator",
        fa["passed"],
        f"error={fa.get('error')}"
        if fa.get("error")
        else f"{fa.get('acts_passed')}/5 passed | {fa.get('total_elapsed_ms')} ms | act4_miau={fa.get('act4_miau_mode')} | omop_erased={fa.get('act4_omop_rows_erased')} ({fa.get('act4_omop_tables_with_erasure')}/5 tables)",
    )
    for act_k, ms in (fa.get("act_timings_ms") or {}).items():
        st = "PASS" if (fa.get("act_statuses") or {}).get(act_k) else "FAIL"
        lines.append(f"       - {act_k:<8} {st:<5} {ms} ms")
    _row(
        "7. Frontend & git guardrails",
        gg["passed"],
        f"frontend_ready={gg.get('frontend_ready')} missing={len(gg.get('missing_files') or [])} "
        f"syntax_err={len(gg.get('syntax_errors') or {})} ext_cdn={len(gg.get('external_urls') or {})} "
        f"head={gg.get('head_line', '')[:48]}",
    )
    lines.append(sep)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OathWard Offline Stage Pre-Flight Checker")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)
    report = run_preflight()
    if args.as_json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(_format_report(report) + "\n")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
