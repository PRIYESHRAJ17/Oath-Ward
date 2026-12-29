"""Phase 1 test suite: generator split checks, 7-channel leak scanner,
A1-A7 attacker self-checks, and wipe baseline verification.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from tests._contract_check import assert_contract_ok
from tools.attacker.attacker import _a6_invert_pseudonym, extract_age_constraints, run_attack
from tools.eval.wipe_baseline import run_wipe
from tools.gen.generator import generate_dataset
from tools.leakscan.scanner import scan_output_tree

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"


def test_gitattributes_lf_rules():
    ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for ext in ("*.py", "*.csv", "*.tsv", "*.json", "*.jsonl", "*.txt"):
        assert f"{ext} text eol=lf" in ga
    for ext in ("*.pdf", "*.jpg", "*.zip"):
        assert f"{ext} binary" in ga


def test_leakscan_catches_all_7_channels(tmp_path: Path):
    canary = "Zephaniah Kandathil"
    deva_canary = "ज़ेफ़नियाह कंदथिल"
    secret = "super-secret-xyz"

    out = tmp_path / "out"
    san = out / "sanitized"
    (san / "Zephaniah_Kandathil_dir").mkdir(parents=True)
    # 1. content (base64 + \uXXXX + Devanagari)
    b64 = base64.b64encode(canary.encode("utf-8")).decode("ascii")
    (san / "note.txt").write_text(f"payload {b64}", encoding="utf-8")
    # 2. filename/dir
    (san / "Zephaniah_Kandathil_dir" / "ok.txt").write_text("clean", encoding="utf-8")
    # 3. report.json
    (out / "report.json").write_text(json.dumps({"note": deva_canary}, ensure_ascii=True), encoding="utf-8")
    # 4. records.jsonl
    (out / "records.jsonl").write_text(json.dumps({"file": "sanitized/note.txt", "loc": "doc", "patient": None}) + "\n", encoding="utf-8")
    # 5. logs/
    (out / "logs").mkdir()
    (out / "logs" / "run.log").write_text(f"err {secret}", encoding="utf-8")
    # 7. leftover temp file
    tmp_leftover = tmp_path / "leftover_tmp"
    tmp_leftover.mkdir()
    (tmp_leftover / "spill.txt").write_text(canary, encoding="utf-8")

    rep = scan_output_tree(
        out,
        canaries=[canary, deva_canary],
        secret=secret,
        stdout_stderr=f"stdout leaked {canary}",
        temp_paths=[tmp_leftover],
    )
    assert rep.canary_hits == 2
    assert rep.secret_hits >= 1
    assert rep.channels_clean["sanitized_content"] is False
    assert rep.channels_clean["sanitized_filenames"] is False
    assert rep.channels_clean["report_json"] is False
    assert rep.channels_clean["logs_and_other"] is False
    assert rep.channels_clean["stdout_stderr"] is False
    assert rep.channels_clean["temp_dirs"] is False


def test_attacker_self_checks_and_attacks(tmp_path: Path):
    # ATTACKS.md:104-111 age-parser self-checks
    assert extract_age_constraints("50-54 Yrs/F") == [(50, 54)]
    assert extract_age_constraints("K/C/O DM x 12 yrs, TB 7 yrs back") == []
    assert extract_age_constraints("Random Blood Sugar 70-140 mg/dL") == []
    assert extract_age_constraints("85+ Yrs") == [(85, 120)]

    # A6 pseudonym inversion: unkeyed SHA-256 inverted, HMAC-SHA256 not inverted
    uhid = "NRM-26-100001"
    weak_psn = "PSN-" + hashlib.sha256(uhid.encode()).hexdigest()[:10]
    strong_psn = "PSN-9Q2K7R4M8W"
    assert _a6_invert_pseudonym(weak_psn, [uhid]) is True
    assert _a6_invert_pseudonym(strong_psn, [uhid]) is False

    # A5 global shift recovery vs per-patient shifts
    ds_dir = tmp_path / "ds"
    truth = generate_dataset(ds_dir, seed="atk-1", split="train", shift_axes=False, n_patients=8)
    # Build two fake sanitized outputs: one with constant +30d shift (recoverable), one with per-patient shifts
    for mode, out_name in [("global", "out_global"), ("per_patient", "out_pp")]:
        out = tmp_path / out_name
        san = out / "sanitized"
        san.mkdir(parents=True)
        for rel, finfo in truth["files"].items():
            if finfo["expect"] != "sanitize":
                continue
            src = ds_dir / "input" / rel
            dst = san / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            txt = src.read_bytes().decode(finfo["encoding"], errors="replace")
            if rel.startswith("fhir/"):
                from datetime import date, timedelta
                obj = json.loads(txt)
                pt_id = finfo["units"]["doc"]["patient"]
                shift_d = 30 if mode == "global" else (30 + int(pt_id[-2:]) * 17)
                pidx = int(pt_id[-2:])
                psn = f"PSN-TEST{pidx:04d}AA"
                obj["meta"]["lastUpdated"] = (date.fromisoformat(obj["meta"]["lastUpdated"][:10]) + timedelta(days=shift_d)).isoformat() + obj["meta"]["lastUpdated"][10:]
                obj["timestamp"] = (date.fromisoformat(obj["timestamp"][:10]) + timedelta(days=shift_d)).isoformat() + obj["timestamp"][10:]
                for ent in obj["entry"]:
                    res = ent["resource"]
                    rt = res["resourceType"]
                    if rt == "Patient":
                        # Keep direct IDs stripped, but keep birthDate/gender/village/pin so profile >= 0.9 for A5 shift recovery test
                        res["name"] = [{"text": psn}]
                        res["identifier"] = [{"value": psn}]
                        res["telecom"] = []
                        res["text"]["div"] = f"<div xmlns=\"http://www.w3.org/1999/xhtml\">{psn}</div>"
                    elif rt == "Composition":
                        res["subject"]["display"] = psn
                        res["date"] = (date.fromisoformat(res["date"][:10]) + timedelta(days=shift_d)).isoformat() + res["date"][10:]
                    elif rt == "Encounter":
                        for k in ("start", "end"):
                            d = res["period"][k][:10]
                            nd = (date.fromisoformat(d) + timedelta(days=shift_d)).isoformat()
                            res["period"][k] = nd + res["period"][k][10:]
                dst.write_text(json.dumps(obj, indent=2), encoding="utf-8")
            else:
                dst.write_text("[REDACTED]", encoding="utf-8")
        atk_g = run_attack(out, truth, ds_dir / "attacker/registry.csv", ds_dir / "attacker/known_facts.jsonl")
        if mode == "global":
            assert atk_g.recovered_global_shift_days == 30
        else:
            assert atk_g.recovered_global_shift_days == 0


def test_wipe_baseline_on_generated_heldout_shift(tmp_path: Path):
    h_dir = tmp_path / "heldout"
    h_truth = generate_dataset(h_dir, seed="hs-1", split="heldout_shift", shift_axes=True, n_patients=10)
    out_wp = tmp_path / "out_hs"
    run_wipe(h_dir / "input", out_wp, b"secret-heldout")
    assert_contract_ok(h_dir / "input", out_wp, KIT)
    canaries = [
        e["surface"]
        for f in h_truth["files"].values()
        for u in f["units"].values()
        for e in u["entities"]
        if e.get("type") == "CANARY"
    ]
    lk = scan_output_tree(out_wp, canaries=canaries, secret="secret-heldout")
    assert lk.canary_hits == 0 and lk.secret_hits == 0
