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


def test_scrub_image_steganography_psnr_parity() -> None:
    import math
    import numpy as np

    from src.security.prompt_firewall import scrub_image_steganography

    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    cleaned, meta = scrub_image_steganography(img, bits_to_clear=2)
    mse_ref = float(np.mean((img.astype(np.float64) - cleaned.astype(np.float64)) ** 2))
    psnr_ref = round(99.0 if mse_ref <= 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse_ref), 2)
    assert meta["psnr_db"] == psnr_ref
    assert meta["stego_neutralized"] is True


def test_demo_orchestrator_subprocess_ipc_ignores_child_stdout(tmp_path: Path) -> None:
    import json as _json

    out_file = tmp_path / "res.json"
    req = _json.dumps(
        {
            "act": "act3",
            "secret_hex": (b"z" * 32).hex(),
            "demo_root": str(REPO_ROOT / "demo_pack"),
            "result_path": str(out_file),
        }
    )
    code = (
        "print('NOISY_BANNER_FROM_DEP', flush=True); "
        "from src.demo_orchestrator import _subprocess_main; "
        "raise SystemExit(_subprocess_main())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        input=req,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "NOISY_BANNER_FROM_DEP" in proc.stdout
    parsed = _json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["act"] == "act3"
    assert parsed["act_passed"] is True


def test_api_server_returns_json_500_on_unhandled_v2_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import urllib.error
    import urllib.request

    import api_server
    from src import api_v2

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("simulated unexpected failure")

    monkeypatch.setattr(api_v2, "handle_v2_post", _boom)
    srv = api_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v2/demo/run-act",
            data=json.dumps({"act": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 500
        body = json.loads(exc_info.value.read().decode("utf-8"))
        assert body["ok"] is False
        assert body["error"] == "Internal server error"
        assert body["error_type"] == "RuntimeError"
        assert "simulated unexpected failure" not in json.dumps(body)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_detect_lsb_steganography_chunked_parity() -> None:
    import math

    import cv2
    import numpy as np

    from src.security.prompt_firewall import _bitplane_corr, _rs_analysis_channel, _spa_analysis_channel, detect_lsb_steganography

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(120, 140), dtype=np.uint8)
    # Reference full-frame binary Pearson correlation
    plane = ((arr >> 1) & 1).astype(np.float64)
    ref_corr = float(np.corrcoef(plane[:, :-1].ravel(), plane[:, 1:].ravel())[0, 1])
    got_corr = _bitplane_corr(arr, 1, np)
    assert math.isclose(got_corr, ref_corr, abs_tol=1e-12)

    # Verify stego sample is still detected and clean synthetic gradient is not
    stego = cv2.imread(str(REPO_ROOT / "demo_pack" / "act5_judge_bounty" / "adversarial_lsb_stego.png"), cv2.IMREAD_GRAYSCALE)
    assert stego is not None
    res_stego = detect_lsb_steganography(stego)
    assert res_stego["stego_suspected"] is True
    assert _rs_analysis_channel(stego, np)["rs_embedding_rate"] >= 0.0
    assert _spa_analysis_channel(stego, np)["spa_embedding_rate"] >= 0.0

    yy, xx = np.mgrid[0:128, 0:128]
    clean = ((yy + xx) % 256).astype(np.uint8)
    assert detect_lsb_steganography(clean)["stego_suspected"] is False


def test_oathward_secret_env_primary_with_raksha_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server
    from src import api_v2

    monkeypatch.setenv("OATHWARD_SECRET", "primary-ow-key")
    monkeypatch.setenv("RAKSHA_SECRET", "legacy-rk-key")
    assert api_server._secret_bytes() == b"primary-ow-key"
    assert api_v2._secret_bytes() == b"primary-ow-key"

    monkeypatch.delenv("OATHWARD_SECRET", raising=False)
    assert api_server._secret_bytes() == b"legacy-rk-key"
    assert api_v2._secret_bytes() == b"legacy-rk-key"
