"""Tests for CLI packaging, lazy orchestrator imports, cloud-preview fallback, and subprocess isolation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_oathward_cli_help_and_subcommands() -> None:
    for args in (
        ["--help"],
        ["sanitize", "--help"],
        ["verify", "--help"],
        ["benchmark", "--help"],
        ["serve", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "src.oathward_cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"CLI {args} failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_oathward_cli_verify_strict_bundle() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.oathward_cli",
            "verify",
            "--strict",
            "--trusted-key",
            str(REPO_ROOT / "demo_pack" / "node_public_key.json"),
            "--bundle",
            str(REPO_ROOT / "demo_pack" / "judge_bundle.json"),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Verify failed: {proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["overall_verified"] is True
    assert payload["trust_mode"] == "pinned_trusted_key"


def test_demo_orchestrator_lazy_imports_stay_lean() -> None:
    probe = (
        "import sys, src.demo_orchestrator; "
        "heavy = [m for m in ('numpy','scipy','sklearn','cv2','fitz','pyarrow','duckdb') if m in sys.modules]; "
        "assert not heavy, f'Unexpected eager heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr


def test_demo_orchestrator_isolated_subprocess_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import demo_orchestrator

    monkeypatch.setenv("OATHWARD_ISOLATE_DEMO_ACTS", "1")
    res = demo_orchestrator.run_demo_stage_act("act3")
    assert res["act"] == "act3"
    assert res["act_passed"] is True
    assert res["prio3_vdaf"]["poisoning_attempts_caught"] >= 1


def test_demo_orchestrator_cloud_preview_act1_without_optional_ocr_asr(tmp_path: Path) -> None:
    sitecustomize = tmp_path / "sitecustomize.py"
    sitecustomize.write_text(
        "import sys\n"
        "for m in ('onnxruntime','faster_whisper','rapidocr_onnxruntime','spacy','presidio_analyzer','tokenizers'):\n"
        "    sys.modules[m] = None\n",
        encoding="utf-8",
    )
    import os

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{REPO_ROOT}"
    env["RENDER"] = "true"
    env["OATHWARD_ISOLATE_DEMO_ACTS"] = "1"
    env["OATHWARD_WARMUP"] = "0"

    code = (
        "import json; from src.demo_orchestrator import run_demo_stage_act; "
        "r = run_demo_stage_act('act1'); print(json.dumps(r))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Cloud preview act1 failed: {proc.stderr}"
    res = json.loads(proc.stdout)
    assert res["act_passed"] is True
    assert res["cloud_preview_mode"] is True
    assert res["indic_ocr_rx"]["ocr_engine_active"] is False
    assert res["indic_ocr_rx"]["qr_destroyed_count"] > 0
    assert res["audio_whisper"]["asr_engine"] == "unavailable"
    assert res["audio_whisper"]["voiceprivacy_applied"] is True
    assert res["aiims_defense_iomt"]["honeytoken_triggered"] is True


def test_document_pipeline_handles_missing_rapidocr_gracefully() -> None:
    probe = (
        "import sys; sys.modules['rapidocr_onnxruntime'] = None; "
        "import numpy as np; from src.multimodal.document_pipeline import get_indic_ocr_status, run_multilingual_indic_ocr; "
        "st = get_indic_ocr_status(); assert st['rapidocr_en'] is False, st; "
        "res, active = run_multilingual_indic_ocr(np.zeros((32, 32, 3), dtype=np.uint8)); "
        "assert res == [] and active['rapidocr_en'] is False, (res, active)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
