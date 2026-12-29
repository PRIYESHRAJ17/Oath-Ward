"""Phase 2 skeleton & compliance tests (security, hygiene, HKDF/AES-GCM)."""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import subprocess
import sys
from pathlib import Path

from src.secure import EncryptedScratchSpill, derive_keys

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"


def test_missing_secret_fails_closed(tmp_path: Path):
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k != "RAKSHA_SECRET"}
    env["RAKSHA_SECRET"] = ""
    p = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--input", str(KIT / "dev/input"), "--output", str(out)],
        env=env, capture_output=True, text=True,
    )
    assert p.returncode != 0
    assert not out.exists() or not any(out.iterdir())


def test_hkdf_and_aesgcm_spill():
    k1 = derive_keys(b"test-secret-vector-1")
    k2 = derive_keys(b"test-secret-vector-1")
    k3 = derive_keys(b"test-secret-vector-2")
    assert k1 == k2
    assert len({k1.pseudonym, k1.dateshift, k1.filename, k1.scratch}) == 4
    assert k1.pseudonym != k3.pseudonym
    # Verify HMAC-SHA256 RFC 4231 Test Case 2 vector ("Jefe" / "what do ya want for nothing?")
    mac = hmac.new(b"Jefe", b"what do ya want for nothing?", hashlib.sha256).hexdigest()
    assert mac == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"

    spill = EncryptedScratchSpill(k1.scratch)
    tok = spill.put(b"sensitive-patient-chunk")
    assert spill.get(tok) == b"sensitive-patient-chunk"
    spill_dir = spill._dir
    assert spill_dir is not None and spill_dir.exists()
    spill.cleanup()
    assert not spill_dir.exists()


def test_runtime_hygiene_no_prints_no_tools_imports_no_hardcoding():
    # R-44: no print( inside src/
    for py in (ROOT / "src").rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        assert "print(" not in txt, f"print( found in {py}"

    # R-20: runtime must not import tools/
    for py in [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]:
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert not al.name.startswith("tools"), f"tools import in {py}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("tools"), f"tools import in {py}"

    # R-05: no dev/truth canary or patient full names hardcoded in runtime (runs when kit/ is present)
    truth_path = KIT / "dev/truth/truth.json"
    if not truth_path.is_file():
        return
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    forbidden = {
        e["surface"].casefold()
        for f in truth["files"].values()
        for u in f["units"].values()
        for e in u["entities"]
        if e["type"] in (
            "PATIENT_NAME", "RELATIVE_NAME", "CANARY", "AADHAAR", "AADHAAR_MASKED", "ABHA_NUMBER",
            "ABHA_ADDRESS", "PAN", "EMAIL", "MRN", "PHONE", "INSURANCE_ID", "VILLAGE",
        )
        and len(e["surface"].strip()) >= 6
    }
    # Every dev surface (names, IDs, villages, canaries) is forbidden in runtime code, config,
    # tests, docs and generator pools. Generic structural tokens ("Ward <n>", "House <n>") are not
    # entity types in this list and are therefore not checked.
    scan_files = [ROOT / "main.py", ROOT / "README.md", ROOT / "tools" / "gen" / "pools.py"]
    for base in ("src", "config", "docs", "tests"):
        scan_files += [p for p in (ROOT / base).rglob("*") if p.suffix in (".py", ".yaml", ".md", ".toml")]
    for fp in scan_files:
        if not fp.is_file():
            continue
        low = fp.read_text(encoding="utf-8", errors="replace").casefold()
        for tok in forbidden:
            assert tok not in low, f"Hardcoded dev entity {tok!r} in {fp}"
