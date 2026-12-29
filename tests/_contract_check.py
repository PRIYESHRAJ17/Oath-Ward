"""Local output-contract validator fallback used when confidential organizer kit/ is absent.

When `kit/validate_output.py` IS present on disk, delegates directly to it unchanged.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def assert_contract_ok(inp_dir: Path, out_dir: Path, kit_dir: Path) -> None:
    validator = kit_dir / "validate_output.py"
    if validator.is_file():
        proc = subprocess.run(
            [sys.executable, str(validator), "--input", str(inp_dir), "--output", str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "CONTRACT OK" in proc.stdout, proc.stdout
        return

    # Built-in strict contract verification (mirrors raksha-report/1 specification)
    assert out_dir.is_dir(), f"Missing output directory: {out_dir}"
    top_entries = {p.name for p in out_dir.iterdir()}
    assert top_entries == {"sanitized", "report.json", "records.jsonl"}, f"Unexpected output layout: {top_entries}"

    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep.get("schema") == "raksha-report/1", f"Unexpected schema: {rep.get('schema')}"

    input_shas = sorted(
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in inp_dir.rglob("*")
        if p.is_file()
    )
    entries = rep.get("files") or []
    report_shas = sorted(str(e.get("input_sha256", "")) for e in entries)
    assert report_shas == input_shas, "Input/report SHA-256 coverage mismatch"

    san_dir = out_dir / "sanitized"
    san_count = 0
    quar_count = 0
    for ent in entries:
        status = ent.get("status")
        out_rel = ent.get("output")
        if status == "sanitized":
            san_count += 1
            assert isinstance(out_rel, str) and out_rel.startswith("sanitized/"), f"Bad output path: {out_rel}"
            assert (out_dir / out_rel).is_file(), f"Missing sanitized file: {out_rel}"
        elif status == "quarantined":
            quar_count += 1
            assert out_rel is None, f"Quarantined file must have output=None: {ent}"
            assert isinstance(ent.get("reason"), str) and ent["reason"], f"Quarantined file missing reason: {ent}"
        else:
            raise AssertionError(f"Unexpected file status: {status}")

    counts = rep.get("counts") or {}
    assert counts.get("files_total") == len(entries) == san_count + quar_count
    assert counts.get("files_sanitized") == san_count
    assert counts.get("files_quarantined") == quar_count

    # Verify every file in sanitized/ is declared in report.json
    declared_san = {e["output"] for e in entries if e.get("status") == "sanitized"}
    actual_san = {
        f"sanitized/{p.relative_to(san_dir).as_posix()}"
        for p in san_dir.rglob("*")
        if p.is_file()
    }
    assert actual_san == declared_san, f"Undeclared/missing sanitized files: {actual_san ^ declared_san}"

    # Verify records.jsonl parses cleanly line-by-line
    rec_lines = (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    for line in rec_lines:
        if line.strip():
            obj = json.loads(line)
            assert isinstance(obj, dict) and "file" in obj and "loc" in obj and "patient" in obj
