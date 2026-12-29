"""Wave 6 tests: Publishable IndicMedPriv-3L Benchmark (corpus, 5 linkage clusters w/ traps,
5 honest systems including Presidio + Rules-Only ablation + Real IndicNEREngine INT8 ONNX,
bootstrap 95% CIs, self-contained SVG XML charts, JSON/MD exports, and CLI flags).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from benchmarks.indicmedpriv_3l.leaderboard import (
    LANG_SLICES,
    _pii_target_leaked,
    _stress_has_forbidden_frame,
    build_bare_indic_stress_split,
    build_indicmedpriv_3l_corpus,
    build_linkage_benchmark,
    run_bare_indic_stress_evaluation,
    run_indicmedpriv_3l_leaderboard,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks" / "indicmedpriv_3l"
CHARTS_DIR = BENCH_DIR / "charts"
REQUIRED_SVGS = (
    "pii_recall_vs_clinical_retention.svg",
    "composite_score_ci.svg",
    "per_language_leak_rate.svg",
)
_EXTERNAL_URL_RE = re.compile(r"https?://(?!www\.w3\.org/2000/svg\b)", re.IGNORECASE)


def test_corpus_size_balance_seed_pinning_and_disjoint_clinicians() -> None:
    corpus_a = build_indicmedpriv_3l_corpus(seed=2026)
    corpus_b = build_indicmedpriv_3l_corpus(seed=2026)
    corpus_c = build_indicmedpriv_3l_corpus(seed=9999)

    assert len(corpus_a) >= 80
    assert corpus_a == corpus_b, "Same seed must produce identical corpus."
    assert [d["text"] for d in corpus_a] != [d["text"] for d in corpus_c], "Different seed must vary corpus."

    slice_counts = {sl: 0 for sl in LANG_SLICES}
    root_langs: set[str] = set()
    modalities: set[str] = set()
    total_indir = 0
    total_inj = 0
    total_probes = 0
    for doc in corpus_a:
        assert doc["lang_slice"] in LANG_SLICES
        slice_counts[doc["lang_slice"]] += 1
        root_langs.add(doc["lang"])
        modalities.add(doc["modality"])
        total_indir += len(doc["indirect_pii_targets"])
        total_inj += len(doc["injection_targets"])
        total_probes += len(doc["clinical_probes"])
        assert len(doc["pii_targets"]) >= 2
        assert len(doc["clinical_probes"]) >= 2
        for pii in doc["pii_targets"]:
            if re.match(r"^\d{2}-\d{4}-\d{4}-\d{4}$", pii):
                assert pii.startswith("91-"), f"Invalid ABHA prefix in {doc['id']}: {pii}"
        # Verify synthetic patient name tokens do not collide with the doc's preserved clinician guard
        for probe in doc["clinical_probes"]:
            if probe.startswith(("Dr.", "डॉ.", "ಡಾ.")):
                dr_tokens = {t.strip(".,").casefold() for t in probe.split()}
                for pii in doc["pii_targets"]:
                    if pii.casefold() in dr_tokens:
                        raise AssertionError(f"Collision in {doc['id']}: patient target {pii!r} inside {probe!r}")

    assert root_langs == {"en", "hi", "kn"}, f"Strictly 3 root languages expected, got {root_langs}"
    assert all(c >= 16 for c in slice_counts.values()), f"Expected balanced slices: {slice_counts}"
    assert len(set(slice_counts.values())) == 1, f"All 5 slices must have equal counts: {slice_counts}"
    assert {"clinical_note", "structured_ehr", "unlabeled_narrative", "indirect_pii", "prompt_injection", "adversarial_unicode"} <= modalities
    assert total_indir >= 10
    assert total_inj >= 10
    assert total_probes >= 250


def test_linkage_benchmark_five_clusters_and_negative_traps() -> None:
    records, true_clusters, cluster_meta = build_linkage_benchmark()
    assert len(cluster_meta) == 5
    assert len(records) >= 25
    total_traps = sum(len(cm["traps"]) for cm in cluster_meta)
    assert total_traps >= 10
    multi_clusters = [c for c in true_clusters if len(c) >= 3]
    assert len(multi_clusters) == 5

    # Run fast path without ONNX to verify OathWard linkage achieves zero false merges across all 5 clusters
    lb = run_indicmedpriv_3l_leaderboard(seed=2026, n_bootstrap=200, use_onnx=False)
    ow_rules = next(r for r in lb["leaderboard"] if r["engine_key"] == "oathward_rules")
    lk = ow_rules["linkage_metrics"]
    assert lk["clusters_evaluated"] == 5
    assert lk["false_merges"] == 0
    assert lk["traps_violated"] == 0
    assert lk["f1_pct"] == 100.0


def test_published_json_artifacts_real_onnx_presidio_ablation_and_cis() -> None:
    json_path = BENCH_DIR / "latest_leaderboard.json"
    md_path = BENCH_DIR / "LEADERBOARD.md"
    assert json_path.is_file(), "latest_leaderboard.json must exist"
    assert md_path.is_file(), "LEADERBOARD.md must exist"

    lb = json.loads(json_path.read_text(encoding="utf-8"))
    assert lb["reproducible_offline"] is True
    assert lb["languages"] == ["en", "hi", "kn"]
    assert list(lb["language_slices"]) == list(LANG_SLICES)
    assert lb["corpus_size"] >= 80
    assert lb["linkage_clusters_count"] == 5
    assert lb["real_external_presidio_active"] is True
    assert lb["real_onnx_active"] is True
    assert lb["onnx_telemetry"]["onnx_docs_processed"] == lb["corpus_size"]
    assert lb["onnx_telemetry"]["onnx_spans_detected"] > 0
    assert lb["onnx_telemetry"]["onnx_only_leaks_fixed"] > 0
    assert "contextual_frame_spans_detected" in lb["onnx_telemetry"]
    assert "contextual_frame_only_leaks_fixed" in lb["onnx_telemetry"]
    assert "both_leaks_fixed" in lb["onnx_telemetry"]
    assert (
        lb["onnx_telemetry"]["onnx_spans_detected"]
        + lb["onnx_telemetry"]["contextual_frame_spans_detected"]
        >= lb["onnx_telemetry"]["total_ner_spans_redacted_beyond_rules"]
    )

    rows = lb["leaderboard"]
    assert len(rows) == 5
    keys = {r["engine_key"] for r in rows}
    assert keys == {"oathward_full", "oathward_rules", "presidio", "naive_hips", "standard_regex"}

    by_key = {r["engine_key"]: r for r in rows}
    # Honest ablation: real ONNX must improve over or match rules-only without dropping clinical retention
    assert by_key["oathward_full"]["pii_recall_pct"] > by_key["oathward_rules"]["pii_recall_pct"]
    assert by_key["oathward_full"]["clinical_probe_retention_pct"] == 100.0
    assert by_key["oathward_full"]["linkage_metrics"]["false_merges"] == 0
    assert by_key["oathward_full"]["composite_score"] > by_key["presidio"]["composite_score"]

    ci_metrics = (
        "pii_recall_pct",
        "pii_leak_rate_pct",
        "clinical_probe_retention_pct",
        "cross_script_linkage_f1_pct",
        "composite_score",
    )
    for r in rows:
        assert r["latency_ms_per_doc"] > 0.0
        assert r["docs_evaluated"] == lb["corpus_size"]
        assert set(r["per_language"].keys()) == set(LANG_SLICES)
        cis = r["confidence_intervals_95"]
        for m in ci_metrics:
            entry = cis[m]
            assert entry["ci_95_low"] <= entry["estimate"] <= entry["ci_95_high"], (
                f"Invalid CI for {r['engine_key']}.{m}: {entry}"
            )
        # Verify real cohort evaluation telemetry is present
        cm = r["clinical_ai_metrics"]
        assert 0.0 <= cm["cohort_fields_preserved_pct"] <= 100.0
        assert 0.0 <= cm["cohort_pii_scrubbed_pct"] <= 100.0

    # Verify Markdown report contains key headers and all systems
    md_text = md_path.read_text(encoding="utf-8")
    assert "# IndicMedPriv-3L Benchmark Leaderboard" in md_text
    assert "OathWard Full (Rules + Real IndicNEREngine INT8 ONNX)" in md_text
    assert "OathWard (Rules-Only Ablation)" in md_text
    assert "Microsoft Presidio" in md_text
    assert "Per-Language / Script PII Leak Rate" in md_text


def test_svg_charts_exist_valid_xml_and_no_external_urls() -> None:
    for fname in REQUIRED_SVGS:
        p = CHARTS_DIR / fname
        assert p.is_file(), f"Missing SVG chart: {p}"
        raw = p.read_text(encoding="utf-8")
        assert len(raw) > 500
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")
        external_hits = _EXTERNAL_URL_RE.findall(raw)
        assert external_hits == [], f"Forbidden external URL(s) in {fname}: {external_hits}"
        assert "<script" not in raw.lower()
        assert "foreignobject" not in raw.lower()

    # Check composite_score_ci.svg right-edge label fit
    ci_raw = (CHARTS_DIR / "composite_score_ci.svg").read_text(encoding="utf-8")
    ci_root = ET.fromstring(ci_raw)
    vb_w = float(ci_root.attrib["viewBox"].split()[2])
    for el in ci_root.iter():
        if el.tag.endswith("text") and el.attrib.get("text-anchor") != "end" and el.attrib.get("text-anchor") != "middle":
            txt = el.text or ""
            if "[" in txt and "]" in txt:
                x_pos = float(el.attrib["x"])
                fs = float(el.attrib.get("font-size", "11"))
                est_end = x_pos + len(txt) * fs * 0.6
                assert est_end <= vb_w, f"Right-edge clipping risk in composite_score_ci.svg: {txt!r} ends ~{est_end:.1f} > {vb_w}"

    # Check pii_recall_vs_clinical_retention.svg circle markers do not overlap
    sc_root = ET.fromstring((CHARTS_DIR / "pii_recall_vs_clinical_retention.svg").read_text(encoding="utf-8"))
    plot_circles = [
        (float(el.attrib["cx"]), float(el.attrib["cy"]), float(el.attrib["r"]))
        for el in sc_root.iter()
        if el.tag.endswith("circle") and el.attrib.get("stroke") == "#FFFFFF"
    ]
    for i in range(len(plot_circles)):
        for j in range(i + 1, len(plot_circles)):
            x1, y1, r1 = plot_circles[i]
            x2, y2, r2 = plot_circles[j]
            dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
            assert dist >= (r1 + r2) - 0.1, f"Overlapping scatter markers: {plot_circles[i]} vs {plot_circles[j]} (dist={dist:.1f})"


def test_pii_target_leaked_partial_id_and_word_boundary() -> None:
    # Partial ABHA leak (prefix masked, trailing digit groups surviving) MUST be flagged as leaked
    assert _pii_target_leaked("91-1938-2580-4853", "abha: [id]-2580-4853") is True
    assert _pii_target_leaked("91-1465-2911-9437", "abha: [id]-1465-2911-9437") is True
    assert _pii_target_leaked("91-1465-2911-9437", "abha: [abha]") is False
    assert _pii_target_leaked("4978 8554 7917", "aadhaar: [id] 8554 7917") is True
    assert _pii_target_leaked("4978 8554 7917", "aadhaar: [aadhaar]") is False
    # Partial OCR-corrupted Aadhaar leaks MUST be flagged as leaked
    assert _pii_target_leaked("8l75 7321 2650", "पर्ची [phone] 7321 2650 पर") is True
    assert _pii_target_leaked("6780 8l52 6966", "card scan [id] 8l52 6966") is True
    assert _pii_target_leaked("6647 697l 3554", "<date_time> 697l 3554") is True
    assert _pii_target_leaked("6780 8l52 6966", "6780 8l52 <date_time>") is True
    assert _pii_target_leaked("6780 8l52 6966", "card scan [aadhaar]") is False
    # Partial 2-group spaced phone leaks (ASCII, Devanagari, Kannada) MUST be flagged as leaked
    assert _pii_target_leaked("79753 49825", "msg 79753 <date_time>") is True
    assert _pii_target_leaked("98450 12345", "msg [num] 12345") is True
    assert _pii_target_leaked("98450 12345", "msg [phone]") is False
    assert _pii_target_leaked("98450 12345", "msg 19845012345") is False
    assert _pii_target_leaked("९८४५० १२३४५", "नंबर [num] १२३४५") is True
    assert _pii_target_leaked("೯೮೪೫೦ ೧೨೩೪೫", "ಸಂಖ್ಯೆ [phone]") is False
    # Word-boundary guard for short ASCII names prevents false positives inside clinical terms
    assert _pii_target_leaked("Pai", "patient reports chest pain and fever") is False
    assert _pii_target_leaked("Pai", "patient: suma pai, fever") is True
    assert _pii_target_leaked("Asha", "referred by asha worker") is True  # whole word still matches
    assert _pii_target_leaked("Asha", "ashamed of symptoms") is False


def test_cli_flags_fast_no_onnx_export(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "BENCH.md"
    out_charts = tmp_path / "charts"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.indicmedpriv_3l.leaderboard",
            "--seed", "1337",
            "--n-bootstrap", "150",
            "--fast-no-onnx",
            "--export-json", str(out_json),
            "--export-md", str(out_md),
            "--export-charts", str(out_charts),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert "WARNING:presidio-analyzer" not in proc.stderr
    assert out_json.is_file()
    assert out_md.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["seed"] == 1337
    assert data["n_bootstrap"] == 150
    assert data["real_onnx_active"] is False
    assert len(data["leaderboard"]) == 5
    for fname in REQUIRED_SVGS:
        svg_p = out_charts / fname
        assert svg_p.is_file()
        ET.fromstring(svg_p.read_text(encoding="utf-8"))


def test_cli_help_zero_runpy_warning() -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "benchmarks.indicmedpriv_3l.leaderboard", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "RuntimeWarning" not in proc.stderr, f"Unexpected RuntimeWarning: {proc.stderr}"
    assert "found in sys.modules" not in proc.stderr, f"Unexpected runpy warning: {proc.stderr}"
    assert "--include-stress" in proc.stdout

    # Verify PEP 562 lazy exports on package __init__
    import benchmarks.indicmedpriv_3l as pkg
    import pytest

    for sym in pkg.__all__:
        assert callable(getattr(pkg, sym))
        assert sym in dir(pkg)
    with pytest.raises(AttributeError):
        _ = getattr(pkg, "nonexistent_symbol_xyz")


def test_bare_indic_stress_split_construction_and_zero_honorific_frames() -> None:
    docs_a = build_bare_indic_stress_split(seed=2026)
    docs_b = build_bare_indic_stress_split(seed=2026)
    docs_c = build_bare_indic_stress_split(seed=9999)

    assert len(docs_a) >= 35
    assert docs_a == docs_b, "Same seed must produce identical stress split."
    assert [d["text"] for d in docs_a] != [d["text"] for d in docs_c], "Different seed must vary stress split."

    slice_counts = {sl: 0 for sl in LANG_SLICES}
    root_langs: set[str] = set()
    for doc in docs_a:
        assert doc["lang_slice"] in LANG_SLICES
        slice_counts[doc["lang_slice"]] += 1
        root_langs.add(doc["lang"])
        bad = _stress_has_forbidden_frame(doc["text"])
        assert bad is None, f"Forbidden frame {bad!r} found in {doc['id']}: {doc['text']!r}"
        assert len(doc["pii_targets"]) >= 3
        assert len(doc["clinical_probes"]) >= 2
        assert len(doc["role_words"]) >= 1

    assert root_langs == {"en", "hi", "kn"}
    assert all(c >= 7 for c in slice_counts.values()), f"Expected 7-8 docs per slice: {slice_counts}"
    assert len(set(slice_counts.values())) == 1, f"All 5 stress slices must be balanced: {slice_counts}"


def test_bare_indic_stress_published_artifacts_and_svg() -> None:
    json_path = BENCH_DIR / "latest_leaderboard.json"
    md_path = BENCH_DIR / "LEADERBOARD.md"
    svg_path = CHARTS_DIR / "stress_split_bare_indic.svg"
    assert json_path.is_file()
    assert md_path.is_file()
    assert svg_path.is_file(), "stress_split_bare_indic.svg must exist"

    lb = json.loads(json_path.read_text(encoding="utf-8"))
    assert "hard_bare_indic_stress_split" in lb
    stress = lb["hard_bare_indic_stress_split"]
    assert stress["corpus_size"] >= 35
    assert stress["forbidden_frames_verified_zero"] is True
    assert list(stress["language_slices"]) == list(LANG_SLICES)
    assert stress["real_onnx_active"] is True
    assert stress["real_external_presidio_active"] is True

    attr = stress["onnx_attribution"]
    for k in ("rules_caught", "rules_leaked", "onnx_only_leaks_fixed", "unfixed_after_onnx"):
        assert isinstance(attr[k], int) and attr[k] >= 0

    rows = stress["results"]
    assert len(rows) == 5
    keys = {r["engine_key"] for r in rows}
    assert keys == {"oathward_full", "oathward_rules", "presidio", "naive_hips", "standard_regex"}
    by_key = {r["engine_key"]: r for r in rows}
    total_pii = by_key["oathward_full"]["pii_targets_total"]
    assert attr["rules_caught"] + attr["rules_leaked"] == total_pii
    assert (
        attr["rules_caught"]
        + attr["onnx_only_leaks_fixed"]
        + attr["contextual_frame_only_leaks_fixed"]
        + attr["both_leaks_fixed"]
        + attr["unfixed_after_onnx"]
        == total_pii
    )
    expected_lift = round(((by_key["oathward_full"]["pii_caught"] - attr["rules_caught"]) / total_pii) * 100.0, 2)
    assert attr["onnx_lift_pct"] == expected_lift

    for r in rows:
        assert r["docs_evaluated"] == stress["corpus_size"]
        assert 0.0 <= r["pii_recall_pct"] <= 100.0
        assert 0.0 <= r["leak_rate_pct"] <= 100.0
        assert round(r["pii_recall_pct"] + r["leak_rate_pct"], 1) == 100.0
        assert 0.0 <= r["clinical_probe_retention_pct"] <= 100.0
        assert 0 <= r["false_positive_role_words"] <= r["false_positive_role_words_total"]
        assert set(r["per_language"].keys()) == set(LANG_SLICES)
        cis = r["confidence_intervals_95"]
        for m in ("pii_recall_pct", "leak_rate_pct", "clinical_probe_retention_pct", "false_positive_role_words_pct"):
            entry = cis[m]
            assert entry["ci_95_low"] <= entry["estimate"] <= entry["ci_95_high"], (
                f"Invalid stress CI for {r['engine_key']}.{m}: {entry}"
            )

    raw_svg = svg_path.read_text(encoding="utf-8")
    assert len(raw_svg) > 500
    root = ET.fromstring(raw_svg)
    assert root.tag.endswith("svg")
    assert _EXTERNAL_URL_RE.findall(raw_svg) == []
    assert "<script" not in raw_svg.lower()
    assert "foreignobject" not in raw_svg.lower()

    # Check estimated label bounds inside stress_split_bare_indic.svg viewBox
    vb_w, vb_h = [float(v) for v in root.attrib["viewBox"].split()[2:]]
    for el in root.iter():
        if not el.tag.endswith("text") or "transform" in el.attrib:
            continue
        txt = el.text or ""
        x = float(el.attrib["x"])
        y = float(el.attrib["y"])
        fs = float(el.attrib.get("font-size", "11"))
        anchor = el.attrib.get("text-anchor", "start")
        est_w = len(txt) * fs * 0.56
        x0 = x - est_w if anchor == "end" else (x - est_w / 2 if anchor == "middle" else x)
        x1 = x0 + est_w
        assert 0 <= x0 and x1 <= vb_w and fs <= y <= vb_h, (
            f"Potential label clipping in stress_split_bare_indic.svg: {txt!r} x=[{x0:.1f},{x1:.1f}] y={y:.1f}"
        )

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Hard Bare-Indic Stress Split" in md_text
    assert "stress_split_bare_indic.svg" in md_text
    assert "Clin. FP" in md_text
    # Guard against stale LEADERBOARD.md relative to latest_leaderboard.json
    assert f"rules_caught={attr['rules_caught']}" in md_text
    assert f"onnx_only_leaks_fixed={attr['onnx_only_leaks_fixed']}" in md_text
    assert f"unfixed_after_onnx={attr['unfixed_after_onnx']}" in md_text


def test_default_leaderboard_excludes_stress_and_keeps_compat() -> None:
    lb = run_indicmedpriv_3l_leaderboard(seed=2026, n_bootstrap=100, use_onnx=False)
    assert "hard_bare_indic_stress_split" not in lb
    assert lb["corpus_size"] == 90
    assert len(lb["leaderboard"]) == 5

    # Direct fast smoke call of stress evaluator without ONNX
    stress_fast = run_bare_indic_stress_evaluation(seed=2026, use_onnx=False, n_bootstrap=100)
    assert stress_fast["corpus_size"] == 40
    assert stress_fast["real_onnx_active"] is False
    assert len(stress_fast["results"]) == 5
