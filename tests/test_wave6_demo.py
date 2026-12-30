"""Wave 6 (`F71`) Tests: 5-Act Demo Pack, Canonical Strict Bundle, Audio Assets & Stage Pre-Flight."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_ROOT = REPO_ROOT / "demo_pack"


def test_demo_pack_zero_duplicate_judge_bundle_and_sibling_key() -> None:
    bundle_paths = sorted(p.relative_to(DEMO_ROOT).as_posix() for p in DEMO_ROOT.rglob("judge_bundle.json"))
    assert bundle_paths == ["judge_bundle.json"]
    assert not (DEMO_ROOT / "act4_governance_verify" / "judge_bundle.json").exists()

    bundle_path = DEMO_ROOT / "judge_bundle.json"
    key_path = DEMO_ROOT / "node_public_key.json"
    assert bundle_path.is_file()
    assert key_path.is_file()

    bundle_text = bundle_path.read_text(encoding="utf-8")
    assert "synthetic-raw-placeholder" not in bundle_text.lower()
    assert hashlib.sha256(b"synthetic-raw-placeholder").hexdigest() not in bundle_text.lower()

    bundle = json.loads(bundle_text)
    sibling_key = json.loads(key_path.read_text(encoding="utf-8"))
    assert sibling_key == bundle["trusted_public_key"]
    assert sibling_key["key_id"] == bundle["trusted_public_key"]["key_id"]
    assert sibling_key["suite"] == "HYBRID-ML-DSA-65+Ed25519"


def test_demo_pack_manifest_sha256_integrity() -> None:
    manifest = json.loads((DEMO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "oathward.demo-pack/v1"
    assert manifest["synthetic_zero_real_patients"] is True

    files = manifest["files"]
    assert len(files) >= 16
    listed: set[str] = set()
    for entry in files:
        rel = str(entry["path"])
        assert rel not in listed, f"Duplicate manifest entry: {rel}"
        listed.add(rel)
        fp = DEMO_ROOT / rel
        assert fp.is_file(), f"Missing manifest asset: {rel}"
        assert fp.stat().st_size == int(entry["bytes"]), f"Size mismatch for {rel}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == str(entry["sha256"]), f"SHA-256 mismatch for {rel}"

    actual_files = {
        p.relative_to(DEMO_ROOT).as_posix()
        for p in DEMO_ROOT.rglob("*")
        if p.is_file() and p.name not in ("manifest.json", "README.md")
    }
    assert actual_files == listed


def test_oathward_verify_strict_clean_and_tampered(tmp_path: Path) -> None:
    bundle_path = DEMO_ROOT / "judge_bundle.json"
    key_path = DEMO_ROOT / "node_public_key.json"

    # 1. Clean canonical bundle + matching sibling public key -> exit 0 in --strict mode
    proc_ok = subprocess.run(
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
    assert proc_ok.returncode == 0, f"Expected exit 0, got {proc_ok.returncode}: {proc_ok.stdout}\n{proc_ok.stderr}"
    out_ok = json.loads(proc_ok.stdout)
    assert out_ok["overall_verified"] is True
    assert out_ok["trust_mode"] == "pinned_trusted_key"
    assert out_ok["strict"] is True
    assert out_ok["warnings"] == []
    assert out_ok["checks"]["placeholder_sanity"]["verified"] is True

    # 2. Tampered bundle -> exit 1
    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["sanitized_samples"][0] = "TAMPERED_SAMPLE_IN_WAVE6_TEST"
    tampered_path = tmp_path / "tampered_bundle.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    proc_tampered = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "oathward_verify.py"),
            "--strict",
            "--trusted-key",
            str(key_path),
            "--bundle",
            str(tampered_path),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_tampered.returncode == 1
    assert json.loads(proc_tampered.stdout)["overall_verified"] is False

    # 3. Missing --trusted-key under --strict -> exit 1
    proc_unpinned = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "oathward_verify.py"),
            "--strict",
            "--bundle",
            str(bundle_path),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_unpinned.returncode == 1
    assert json.loads(proc_unpinned.stdout)["overall_verified"] is False

    # 4. Wrong trusted key -> exit 1
    from src.governance.pq_crypto import HybridSigningKeypair

    wrong_key_path = tmp_path / "wrong_key.json"
    wrong_key_path.write_text(json.dumps(HybridSigningKeypair.generate().public_bundle()), encoding="utf-8")
    proc_wrong = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "oathward_verify.py"),
            "--strict",
            "--trusted-key",
            str(wrong_key_path),
            "--bundle",
            str(bundle_path),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_wrong.returncode == 1
    assert json.loads(proc_wrong.stdout)["overall_verified"] is False


def test_demo_orchestrator_static_hygiene_and_secret_derivation(monkeypatch: pytest.MonkeyPatch) -> None:
    orch_path = REPO_ROOT / "src" / "demo_orchestrator.py"
    src_text = orch_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    assert "oathward-stage-orchestrator-32b!" not in src_text
    assert "lambda _k: 65" not in src_text
    assert "print(" not in src_text

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "Bare except: is forbidden in src/demo_orchestrator.py"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "tools" and not alias.name.startswith("tools.")
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "tools" and not mod.startswith("tools.")

    from src.demo_orchestrator import _resolve_orchestrator_secret, run_demo_stage_act

    with pytest.raises(ValueError):
        _resolve_orchestrator_secret(b"")
    with pytest.raises(ValueError):
        run_demo_stage_act(99)
    with pytest.raises(ValueError):
        run_demo_stage_act("")

    assert _resolve_orchestrator_secret(b"explicit-test-key") == b"explicit-test-key"

    monkeypatch.delenv("OATHWARD_MASTER_KEY", raising=False)
    monkeypatch.delenv("RAKSHA_SECRET", raising=False)
    r1 = _resolve_orchestrator_secret()
    r2 = _resolve_orchestrator_secret()
    assert len(r1) == 32 and len(r2) == 32 and r1 != r2

    monkeypatch.setenv("RAKSHA_SECRET", "env-raksha-key-material")
    k_raksha = _resolve_orchestrator_secret()
    assert len(k_raksha) == 32 and k_raksha == _resolve_orchestrator_secret()

    monkeypatch.setenv("OATHWARD_MASTER_KEY", "env-master-key-material")
    k_master = _resolve_orchestrator_secret()
    assert len(k_master) == 32 and k_master != k_raksha and k_master == _resolve_orchestrator_secret()

    from src.privacy import shift_days_for_key
    from src.secure import derive_keys

    # Confirm date-shift derivation varies with secret (not hardcoded 65)
    shifts_a = {shift_days_for_key(derive_keys(k_raksha).dateshift, f"PSN-{i}") for i in range(10)}
    shifts_b = {shift_days_for_key(derive_keys(k_master).dateshift, f"PSN-{i}") for i in range(10)}
    assert shifts_a != {65}
    assert shifts_b != {65}
    assert shifts_a != shifts_b


def test_act4_fails_closed_when_sibling_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    from src import demo_orchestrator

    fake_demo = tmp_path / "demo_pack"
    (fake_demo / "act4_governance_verify").mkdir(parents=True)
    shutil.copy2(DEMO_ROOT / "judge_bundle.json", fake_demo / "judge_bundle.json")
    shutil.copy2(
        DEMO_ROOT / "act4_governance_verify" / "watermark_trace_request.json",
        fake_demo / "act4_governance_verify" / "watermark_trace_request.json",
    )
    shutil.copy2(
        DEMO_ROOT / "act4_governance_verify" / "darkweb_watermarked_leak_RES02.csv",
        fake_demo / "act4_governance_verify" / "darkweb_watermarked_leak_RES02.csv",
    )
    monkeypatch.setattr(demo_orchestrator, "DEMO_ROOT", fake_demo)
    res = demo_orchestrator.run_demo_stage_act("act4")
    assert res["act_passed"] is False
    assert res["judge_bundle_verification"]["overall_verified"] is False
    assert res["judge_bundle_verification"]["trust_mode"] == "missing_sibling_artifact"


def test_stage_preflight_manifest_catches_duplicates_corruption_and_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools import stage_preflight

    fake_demo = tmp_path / "demo_pack"
    fake_demo.mkdir()
    monkeypatch.setattr(stage_preflight, "DEMO_ROOT", fake_demo)

    # 1. Corrupt JSON -> clean failure dict (no crash)
    (fake_demo / "manifest.json").write_text("{not-json", encoding="utf-8")
    res_bad = stage_preflight._check_demo_manifest_integrity()
    assert res_bad["passed"] is False
    assert "manifest_invalid_json" in res_bad["error"]

    # 2. Duplicate path entry in manifest -> fails closed
    b = fake_demo / "judge_bundle.json"
    k = fake_demo / "node_public_key.json"
    b.write_text("{}", encoding="utf-8")
    k.write_text("{}", encoding="utf-8")
    b_sha = hashlib.sha256(b.read_bytes()).hexdigest()
    k_sha = hashlib.sha256(k.read_bytes()).hexdigest()
    dup_manifest = {
        "schema": "oathward.demo-pack/v1",
        "files": [
            {"path": "judge_bundle.json", "bytes": b.stat().st_size, "sha256": b_sha},
            {"path": "judge_bundle.json", "bytes": b.stat().st_size, "sha256": b_sha},
            {"path": "node_public_key.json", "bytes": k.stat().st_size, "sha256": k_sha},
        ],
    }
    (fake_demo / "manifest.json").write_text(json.dumps(dup_manifest), encoding="utf-8")
    res_dup = stage_preflight._check_demo_manifest_integrity()
    assert res_dup["passed"] is False
    assert res_dup["duplicates"] == ["judge_bundle.json"]

    # 3. Missing sibling node_public_key.json -> fails closed
    k.unlink()
    clean_manifest = {
        "schema": "oathward.demo-pack/v1",
        "files": [{"path": "judge_bundle.json", "bytes": b.stat().st_size, "sha256": b_sha}],
    }
    (fake_demo / "manifest.json").write_text(json.dumps(clean_manifest), encoding="utf-8")
    res_missing = stage_preflight._check_demo_manifest_integrity()
    assert res_missing["passed"] is False
    assert res_missing["sibling_node_public_key_present"] is False


def test_act4_live_temp_omop_duckdb_purge_and_real_cohort_miau() -> None:
    from src.demo_orchestrator import run_demo_stage_act

    res = run_demo_stage_act("act4")
    assert res["act_passed"] is True
    assert res["traitor_trace"]["traitor_identified"] == "RES-02"
    assert res["judge_bundle_verification"]["overall_verified"] is True
    assert res["judge_bundle_verification"]["strict"] is True
    assert res["judge_bundle_verification"]["trust_mode"] == "pinned_trusted_key"

    casc = res["cascade_erasure"]
    assert casc["miau_mode"] == "real_cohort"
    assert casc["omop_parquet_executed"] is True
    assert casc["omop_zero_residual_verified"] is True
    assert casc["omop_tables_purged"] == 5
    assert casc["omop_tables_with_erasure"] == 5
    assert casc["omop_rows_erased"] >= 5
    assert casc["signature_verified"] is True
    assert casc["languages"] == ["en", "hi", "kn"]
    assert res["privacy_passport"]["languages"] == ["en", "hi", "kn"]


def test_act1_trilingual_wav_assets_valid_pcm_and_honest_metadata() -> None:
    from src.multimodal.audio_pipeline import sanitize_clinical_audio

    act1_dir = DEMO_ROOT / "act1_multimodal"
    meta_path = act1_dir / "audio_assets_metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["languages"] == ["en", "hi", "kn"]

    hashes: set[str] = set()
    for lang in ("en", "hi", "kn"):
        entry = meta["assets"][lang]
        wav_path = act1_dir / entry["file"]
        assert wav_path.is_file(), f"Missing {lang} WAV: {wav_path}"
        raw = wav_path.read_bytes()
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
        hashes.add(hashlib.sha256(raw).hexdigest())

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() > 0
            assert wf.getnframes() / wf.getframerate() > 1.0

        # Honesty invariant: synthetic cadence audio must NEVER claim ASR transcription accuracy
        if not entry["is_real_speech_tts"]:
            assert entry["transcription_accuracy_claimed"] is False

        if lang in ("hi", "kn"):
            aud_res = sanitize_clinical_audio(raw, psn=f"PSN-WAV-{lang.upper()}", enable_voiceprivacy=True)
            assert aud_res["sanitized_wav_bytes"][:4] == b"RIFF"
            assert aud_res["voiceprivacy"]["enabled"] is True

    assert len(hashes) == 3, "EN, HI, KN WAV files must be distinct audio assets"


def test_stage_preflight_cli_exits_zero_and_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "stage_preflight.py"), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Pre-flight failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["overall_passed"] is True
    assert report["checks_passed"] == 7
    assert report["checks_total"] == 7

    checks = report["checks"]
    assert checks["cold_boot"]["cold_boot_s"] < 2.0
    assert checks["base_rss"]["base_rss_mb"] < 512.0
    assert checks["airgap_self_check"]["passed"] is True
    assert checks["demo_pack_manifest"]["passed"] is True
    assert checks["demo_pack_manifest"]["judge_bundle_copies"] == ["judge_bundle.json"]
    assert checks["strict_offline_verifier"]["exit_code"] == 0
    assert checks["five_acts_live"]["acts_passed"] == 5
    assert checks["five_acts_live"]["act4_miau_mode"] == "real_cohort"
    assert checks["five_acts_live"]["act4_omop_tables_with_erasure"] == 5
    assert checks["five_acts_live"]["act4_omop_rows_erased"] >= 5
    assert checks["five_acts_live"]["act4_omop_zero_residual_verified"] is True
    assert checks["five_acts_live"]["act4_strict_bundle_verified"] is True
    assert checks["git_guardrails"]["frontend_ready"] is True
    assert checks["git_guardrails"]["missing_files"] == []
    assert checks["git_guardrails"]["syntax_errors"] == {}
    assert checks["git_guardrails"]["external_urls"] == {}
    head_line = checks["git_guardrails"]["head_line"]
    assert head_line and len(head_line.split()[0]) >= 7
    assert all(ch in "0123456789abcdef" for ch in head_line.split()[0].lower())
