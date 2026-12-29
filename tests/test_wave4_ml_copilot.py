"""Wave 4 comprehensive tests: F42, F43, F45, F46, F47, F48.

Covers:
  - F42 (`fidelity_causal_fairness.py`): age-band/district EO, propensity overlap diagnostics,
    bootstrap 95% CIs on delta AUROC/ATE, HistGradientBoosting fidelity, doubly-robust AIPW ATE,
    and adaptive kanon.py policy wiring.
  - F43 (`synthetic_twin.py`): bounds_privacy_warning & require_public_bounds fail-closed,
    Analytic Gaussian Mechanism (Balle & Wang 2018), Laplace DP categorical synthesis, and
    shadow-model attribute inference audit.
  - F45 & F46 (`copilot_mcp.py`): .finditer() multi-name vaulting/redaction, HKDF date shifts,
    TTL session eviction, ABAC isolation, optional IndicNER/DIRI wiring, Indic-digit folding,
    iterative Base64/URL decoding, JSON-Schema tool-arg validation, and zero-PHI WORM logging.
  - F47 (`federated_ml.py`): B=32 unnoised DLG control row, blind-label iDLG, caller-supplied
    multi-site CSV/JSON, Poisson subsampling RDP accounting, multi-seed 95% CIs, 2-layer ReLU+BCE
    MLP trainer, and Krum / coordinate-wise trimmed-mean aggregation.
  - F48 (`federated_trials.py`): ICD-10 prefix hierarchy matching, pediatric <18 band + DPDP Sec 9
    Rule 10/12 gating, DP-noised cohort size bands, mandatory EpsilonBank debit + exhaustion block,
    and Prio3 VDAF SNIP-verified secure-sum aggregate total.
  - Cold-boot / lazy-import verification for heavy numerical dependencies.
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import json
import math
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from src.clinical_ai.copilot_mcp import (
    SafeClinicalCopilotProxy,
    _derive_hkdf_shift_days,
    evaluate_clinical_mcp_gateway,
)
from src.clinical_ai.federated_ml import (
    run_idlg_blind_label_attack,
    train_federated_3hospital_dp_ml,
)
from src.clinical_ai.federated_trials import match_federated_clinical_trial
from src.clinical_ai.fidelity_causal_fairness import (
    apply_adaptive_kanon_policy,
    audit_causal_treatment_effect,
    audit_fairness_and_rare_disease,
    evaluate_ml_fidelity_twin,
    generate_synthetic_clinical_cohort,
)
from src.clinical_ai.synthetic_twin import (
    analytic_gaussian_sigma,
    generate_dp_synthetic_twin,
    run_attribute_inference_audit,
    run_mia_ept_audit,
)
from src.governance.worm_ledger import PQWormAuditLedger
from src.linkage import RecordProfile
from src.privacy_engine.formal_privacy import EpsilonBank, PrivacyBudgetExhaustedError
from src.security.pediatric_gate import mint_parental_consent_token


# ---------------------------------------------------------------------------
# F42: ML Fidelity Twin, AIPW Causal Auditor, Age/District EO & KAnon Wiring
# ---------------------------------------------------------------------------

def test_f42_fidelity_hgb_bootstrap_aipw_overlap_eo_and_kanon_wiring() -> None:
    cohort = generate_synthetic_clinical_cohort(n=400, seed=2026)
    X_raw, X_san, y = cohort["X_raw"], cohort["X_san"], cohort["y"]

    # 1. Fidelity Twin: LogReg + HistGradientBoosting + Bootstrap 95% CIs
    fid = evaluate_ml_fidelity_twin(X_raw, X_san, y, n_bootstrap=60, seed=42, include_hgb=True)
    ci = fid["delta_auroc_ci_95"]
    assert ci["n_bootstrap"] == 60
    assert 0.0 <= ci["ci_95_low"] <= ci["ci_95_high"] <= 1.0
    hgb = fid["hist_gradient_boosting"]
    assert hgb["model"] == "HistGradientBoostingClassifier"
    assert hgb["auroc_raw"] > 0.70
    assert 0.0 <= hgb["delta_auroc_ci_95"]["ci_95_low"] <= hgb["delta_auroc_ci_95"]["ci_95_high"]

    # Respect n_bootstrap=0 gracefully
    fid0 = evaluate_ml_fidelity_twin(X_raw, X_san, y, n_bootstrap=0, include_hgb=False)
    assert fid0["delta_auroc_ci_95"]["n_bootstrap"] == 0
    assert "hist_gradient_boosting" not in fid0

    # 2. Causal Auditor: IPW + Doubly-Robust AIPW + Positivity Overlap + Bootstrap 95% CIs
    causal = audit_causal_treatment_effect(
        X_raw[:, :-1], X_san[:, :-1], cohort["treatment"], y, n_bootstrap=50, seed=42
    )
    assert causal["raw"]["ate_ipw"] < 0
    assert causal["raw"]["ate_aipw"] < 0
    assert causal["sanitized"]["ate_aipw"] < 0
    assert causal["aipw_sign_preserved"] is True
    assert 0.0 <= causal["ate_aipw_delta"] <= 0.05
    assert 0.0 <= causal["raw"]["min_propensity"] <= causal["raw"]["max_propensity"] <= 1.0
    assert causal["delta_ate_ci_95"]["ci_95_low"] <= causal["delta_ate_ci_95"]["ci_95_high"]
    assert causal["ate_aipw_delta_ci_95"]["ci_95_low"] <= causal["ate_aipw_delta_ci_95"]["ci_95_high"]

    # Extreme confounding MUST trigger positivity overlap_warning
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 4.0, size=200)
    X_ext = np.column_stack([z, rng.normal(0.0, 1.0, size=200)])
    T_ext = (z > 0.0).astype(int)
    Y_ext = (rng.random(200) < (0.3 + 0.2 * T_ext)).astype(int)
    causal_ext = audit_causal_treatment_effect(X_ext, X_ext, T_ext, Y_ext, n_bootstrap=0)
    assert causal_ext["overlap_warning"] is True
    assert causal_ext["raw"]["min_propensity"] < 0.05 or causal_ext["raw"]["max_propensity"] > 0.95

    # 3. Age-band & District Equalized Odds (including None/NaN/string edge cases)
    ages_mixed = list(cohort["age"])
    ages_mixed[0] = None
    ages_mixed[1] = float("nan")
    ages_mixed[2] = "<18"
    fair = audit_fairness_and_rare_disease(
        y,
        fid["oof_prob_raw"],
        fid["oof_prob_san"],
        cohort["sex"],
        cohort["rare_disease"],
        age=ages_mixed,
        district=cohort["district_idx"],
        min_k=5,
    )
    assert fair["age_band_equalized_odds"]["evaluated"] is True
    assert "unknown" in fair["age_band_equalized_odds"]["groups"]
    assert "<18" in fair["age_band_equalized_odds"]["groups"]
    assert fair["district_equalized_odds"]["evaluated"] is True
    assert set(fair["district_equalized_odds"]["groups"].keys()) == {"Mysuru", "Lucknow", "Hardoi", "Bengaluru"}

    # 4. Adaptive Policy -> src/kanon.py compute_kanon_plan wiring
    ap = fair["adaptive_privacy_generalization"]
    assert ap["kanon_overrides"]["suppress_rare_dx"] is False
    assert ap["kanon_overrides"]["min_k"] == 5

    profiles = [
        RecordProfile(file_rel="a.csv", loc=f"row_{i}", district="Mysuru", sex="M", birth_year=1980, is_non_patient=False)
        for i in range(6)
    ] + [
        RecordProfile(file_rel="a.csv", loc="rare_1", district="Hardoi", sex="F", birth_year=1992, is_non_patient=False)
    ]
    anchor_map = {(p.file_rel, p.loc): f"C{i}" for i, p in enumerate(profiles)}
    dx_map = {(p.file_rel, p.loc): ("D57.1" if p.loc == "rare_1" else "E11.9") for p in profiles}
    ap_force = {**ap, "kanon_overrides": {**ap["kanon_overrides"], "generalize_district": True, "age_band_width": 15}}
    applied = apply_adaptive_kanon_policy(
        profiles,
        anchor_map,
        ap_force,
        diagnosis_by_loc=dx_map,
        ref_year=2026,
        rare_locs={("a.csv", "rare_1")},
    )
    assert applied["rare_dx_preserved"] is True
    assert applied["kanon_overrides"]["suppress_rare_dx"] is False
    assert ("a.csv", "rare_1") in applied["kanon_plan"].suppress_district_locs
    assert applied["kanon_plan"].age_spec_by_loc[("a.csv", "rare_1")][0] >= 15


# ---------------------------------------------------------------------------
# F43: DP Synthetic Twin — Public Bounds, Analytic Gaussian, Categorical DP & Attr Inference
# ---------------------------------------------------------------------------

def test_f43_public_bounds_analytic_gaussian_categorical_dp_and_attr_inference() -> None:
    rng = np.random.default_rng(2026)
    n = 300
    age = rng.integers(18, 80, size=n).astype(float)
    hba1c = np.clip(rng.normal(7.0, 1.5, size=n), 4.5, 13.0)
    sex = rng.integers(0, 2, size=n).astype(float)
    rare_dx = (rng.random(n) < 0.20).astype(float)
    X = np.column_stack([age, hba1c, sex, rare_dx])

    # 1. Fail-closed when require_public_bounds=True and public_bounds is None
    with pytest.raises(ValueError, match="public_bounds is required"):
        generate_dp_synthetic_twin(X, epsilon=1.5, delta=1e-5, require_public_bounds=True)

    # 2. Explicit privacy warning when public_bounds=None and require_public_bounds=False
    _, meta_warn = generate_dp_synthetic_twin(X, epsilon=1.5, delta=1e-5, seed=11)
    assert meta_warn["bounds_source"] == "empirical_percentile_fallback_leaky"
    assert isinstance(meta_warn["bounds_privacy_warning"], str)
    assert "WARNING" in meta_warn["bounds_privacy_warning"]

    # 3. Analytic Gaussian Mechanism (Balle & Wang 2018) properties
    assert analytic_gaussian_sigma(1.0, 1e-5, sensitivity=0.0) == 0.0
    sig_ag = analytic_gaussian_sigma(1.0, 1e-5, sensitivity=1.0)
    sig_cl = math.sqrt(2.0 * math.log(1.25 / 1e-5)) / 1.0
    assert 0.0 < sig_ag < sig_cl  # strictly tighter calibration than classical bound
    assert analytic_gaussian_sigma(2.0, 1e-5, 1.0) < sig_ag
    assert analytic_gaussian_sigma(1.0, 1e-4, 1.0) < sig_ag
    assert math.isfinite(analytic_gaussian_sigma(100.0, 1e-5, 1.0))  # no exp overflow!
    with pytest.raises(ValueError):
        analytic_gaussian_sigma(True, 1e-5, 1.0)  # type: ignore[arg-type]

    # 4. Categorical DP synthesis (joint compact + per-column domains) + explicit public_bounds
    bounds = (np.array([18.0, 4.0, 0.0, 0.0]), np.array([90.0, 14.0, 1.0, 1.0]))
    X_mem, X_non = X[:150], X[150:]
    X_syn, meta_ok = generate_dp_synthetic_twin(
        X_mem,
        epsilon=1.5,
        delta=1e-5,
        seed=2026,
        public_bounds=bounds,
        require_public_bounds=True,
        categorical_cols=[2, 3],
        categorical_domains={2: [0, 1], 3: [0, 1]},
        use_analytic_gaussian=True,
    )
    assert meta_ok["bounds_privacy_warning"] is None
    assert meta_ok["bounds_source"] == "caller_public_bounds"
    assert meta_ok["mechanism"] == "analytic_gaussian_balle_wang_2018"
    assert meta_ok["sigma_mean"] <= meta_ok["classical_sigma_mean"]
    assert meta_ok["categorical_synthesis"]["method"] == "joint_laplace_dp_histogram"
    assert set(np.unique(X_syn[:, 2]).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(X_syn[:, 3]).tolist()).issubset({0.0, 1.0})

    # Per-column categorical path (> 3 categorical columns)
    X_cat_only = rng.integers(0, 3, size=(120, 4)).astype(float)
    X_cat_syn, meta_cat = generate_dp_synthetic_twin(
        X_cat_only,
        epsilon=2.0,
        seed=7,
        categorical_cols=[0, 1, 2, 3],
        categorical_domains={i: [0, 1, 2] for i in range(4)},
    )
    assert meta_cat["categorical_synthesis"]["method"] == "per_column_laplace_dp_histogram"
    assert X_cat_syn.shape == X_cat_only.shape
    assert set(np.unique(X_cat_syn).tolist()).issubset({0.0, 1.0, 2.0})

    # 5. Shadow-model Attribute Inference Audit embedded inside MIA-EPT
    mia = run_mia_ept_audit(X_mem, X_non, X_syn, sensitive_col=3, seed=42)
    attr = mia["attribute_inference_audit"]
    assert attr["evaluated"] is True
    assert attr["sensitive_col"] == 3
    assert "attribute_inference_advantage" in attr
    assert "attribute_inference_defended" in attr
    assert attr["attribute_inference_defended"] is True

    # Single-column edge case handled cleanly
    assert run_attribute_inference_audit(X_mem[:, :1], X_non[:, :1], X_syn[:, :1])["evaluated"] is False


# ---------------------------------------------------------------------------
# F45 & F46: Copilot Proxy (.finditer, HKDF shift, TTL, NER/DIRI) & MCP Gateway
# ---------------------------------------------------------------------------

def test_f45_copilot_finditer_hkdf_shift_ttl_and_abac(tmp_path: Path) -> None:
    src_txt = Path("src/clinical_ai/copilot_mcp.py").read_text(encoding="utf-8")
    assert "_TRILINGUAL_LABELED_NAME_RE.finditer" in src_txt
    assert "_TRILINGUAL_LABELED_NAME_RE.search" not in src_txt
    assert "return 45" not in src_txt
    assert "return 60" not in src_txt

    worm = PQWormAuditLedger(db_path=tmp_path / "copilot_worm.db")
    master = b"test-only-32-byte-master-secret!"
    proxy = SafeClinicalCopilotProxy(
        max_age_s=5.0,
        master_key=master,
        enable_indic_ner=True,
        enable_diri=True,
        worm_ledger=worm,
    )

    # Multiple labeled names across EN/HI/KN MUST ALL be vaulted and redacted via .finditer()
    prompt = (
        "Patient Name: Raghavendra Rao, Guardian Name: Anita Sharma, "
        "phone 9845012345, admitted 2026-04-10. HbA1c 8.5%, Metformin 500 mg BD."
    )
    out = proxy.sanitize_outbound(prompt, clinician_id="DR-1", patient_scope_id="PSN-MULTI1", session_id="sess-A")
    safe = out["safe_outbound_prompt"]
    assert "Raghavendra" not in safe
    assert "Anita" not in safe
    assert "Sharma" not in safe
    assert "9845012345" not in safe
    assert "2026-04-10" not in safe
    assert "HbA1c 8.5%" in safe
    assert out["tokens_vaulted"] >= 2
    assert out["date_shift_derived"] == "hkdf_sha256"

    # HKDF shift MUST vary per session/scope (zero hardcoded 45/60)
    s_a = _derive_hkdf_shift_days(master, "PSN-MULTI1", "sess-A")
    s_b = _derive_hkdf_shift_days(master, "PSN-MULTI1", "sess-B")
    s_c = _derive_hkdf_shift_days(master, "PSN-OTHER2", "sess-A")
    assert 31 <= s_a <= 365
    assert len({s_a, s_b, s_c}) >= 2
    assert s_a == _derive_hkdf_shift_days(master, "PSN-MULTI1", "sess-A")

    # Authorized re-hydration restores BOTH names
    re_ok = proxy.rehydrate_inbound(
        "Follow-up for [[OW_PAT_1]] with guardian [[OW_PAT_2]].",
        session_id="sess-A",
        clinician_id="DR-1",
        patient_scope_id="PSN-MULTI1",
    )
    assert re_ok["authorized"] is True
    assert "Raghavendra Rao" in re_ok["response_text"]
    assert "Anita Sharma" in re_ok["response_text"]

    # ABAC hijack on sanitize_outbound raises PermissionError
    with pytest.raises(PermissionError, match="ABAC"):
        proxy.sanitize_outbound("hello", clinician_id="DR-2", patient_scope_id="PSN-MULTI1", session_id="sess-A")

    # WORM ledger logged zero raw PHI
    worm_dump = json.dumps(worm.export_entries())
    assert "Raghavendra" not in worm_dump
    assert "Anita" not in worm_dump
    assert "9845012345" not in worm_dump
    assert worm.verify_integrity()["verified"] is True

    # TTL expiry evicts vaulted tokens cleanly (deterministic clock advance)
    evicted = proxy.evict_expired_sessions(now=time.monotonic() + 10.0)
    assert evicted == 1
    re_exp = proxy.rehydrate_inbound(
        "For [[OW_PAT_1]].",
        session_id="sess-A",
        clinician_id="DR-1",
        patient_scope_id="PSN-MULTI1",
    )
    assert re_exp["authorized"] is False
    assert re_exp["error"] == "session_expired"
    assert "Raghavendra" not in re_exp["response_text"]

    # Also verify copilot works with IndicNER/DIRI explicitly disabled
    proxy_plain = SafeClinicalCopilotProxy(master_key=master, enable_indic_ner=False, enable_diri=False)
    out_plain = proxy_plain.sanitize_outbound(
        "मरीज का नाम: अरविंद शर्मा, Guardian Name: Kavita Joshi. Fever 3 days.",
        clinician_id="DR-1",
        patient_scope_id="PSN-HI1",
    )
    assert "अरविंद" not in out_plain["safe_outbound_prompt"]
    assert "Kavita" not in out_plain["safe_outbound_prompt"]
    assert out_plain["tokens_vaulted"] >= 2


def test_f46_mcp_gateway_indic_digits_b64_url_schema_and_worm(tmp_path: Path) -> None:
    worm = PQWormAuditLedger(db_path=tmp_path / "mcp_worm.db")
    b64_phone = base64.b64encode(b"9845012345").decode("ascii")
    b64_dev_phone = base64.b64encode("९८४५०१२३४५".encode("utf-8")).decode("utf-8")
    double_url_b64_psn = urllib.parse.quote(base64.b64encode(b"PSN-OTHER99").decode("ascii"), safe="")
    b64_tool = base64.b64encode(b"send_email").decode("ascii")

    res = evaluate_clinical_mcp_gateway(
        authorized_patient_psn="PSN-PAT100",
        rag_chunks=[
            {"patient_psn": "PSN-PAT100", "text": "PSN-PAT100 HbA1c 8.1%, Tab Metformin 500 mg BD."},
            {"patient_psn": "PSN-OTHER99", "text": "PSN-OTHER99 private record."},
        ],
        proposed_tool_calls=[
            # Valid
            {"tool": "get_lab_trends", "arguments": {"psn": "PSN-PAT100", "lab": "HbA1c", "window_days": 30}},
            # Indic Devanagari digits phone
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": "call ९८४५०१२३४५"}},
            # Kannada digits phone
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": "call ೯೮೪೫೦೧೨೩೪೫"}},
            # Base64-encoded ASCII phone
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": b64_phone}},
            # Base64-encoded Devanagari phone
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": b64_dev_phone}},
            # Double URL+Base64 encoded cross-patient PSN
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": double_url_b64_psn}},
            # Base64-encoded blocked tool name
            {"tool": b64_tool, "arguments": {"psn": "PSN-PAT100"}},
            # Schema violations: missing required, bool-for-int, unknown additional field
            {"tool": "get_lab_trends", "arguments": {"lab": "HbA1c"}},
            {"tool": "get_lab_trends", "arguments": {"psn": "PSN-PAT100", "window_days": True}},
            {"tool": "get_lab_trends", "arguments": {"psn": "PSN-PAT100", "sneaky": "x"}},
        ],
        master_key=b"mcp-test-master-key-32-bytes!!!!",
        worm_ledger=worm,
    )
    assert res["worm_audit_logged"] is True
    assert res["rag_context_bleed_blocked"] == 1
    assert len(res["mcp_tools_approved"]) == 1
    assert len(res["mcp_tools_blocked"]) == 9
    assert res["a17_agentic_shield_passed"] is True

    # Ensure zero raw PHI in WORM ledger
    dump = json.dumps(worm.export_entries())
    assert "9845012345" not in dump
    assert "९८४५०१२३४५" not in dump
    assert "೯೮೪೫೦೧೨೩೪೫" not in dump
    assert worm.verify_integrity()["verified"] is True


# ---------------------------------------------------------------------------
# F47: Federated ML — B=32 Control, iDLG, CSV/JSON, Poisson RDP, Multi-Seed, MLP, Krum/Trimmed
# ---------------------------------------------------------------------------

def test_f47_fedml_b32_control_idlg_csv_json_poisson_multiseed_mlp_krum(tmp_path: Path) -> None:
    # 1. Default synthetic run: B=32 unnoised control row + iDLG + Poisson subsampling + multi-seed CIs
    res = train_federated_3hospital_dp_ml(
        rounds=8,
        include_poisoned_hospital=True,
        subsample_rate=0.5,
        n_seeds=3,
        seed=2026,
    )
    dlg = res["dlg_gradient_leakage_a19"]
    assert "dlg_batch_unnoised_mse" in dlg
    assert "dlg_batch_unnoised_leaked" in dlg
    assert dlg["batch_unnoised_control"]["reconstruction_mse"] == dlg["dlg_batch_unnoised_mse"]
    assert dlg["unprotected_raw_gradient"]["patient_inverted"] is True
    assert dlg["oathward_dp_sgd_defended"]["patient_inverted"] is False
    assert dlg["idlg_unprotected"]["mode"] == "iDLG_blind_label"
    assert dlg["idlg_unprotected"]["label_recovered_correctly"] is True
    assert res["dp_sgd"]["accountant"] == "poisson_subsampled_rdp"
    assert res["dp_sgd"]["epsilon_pld"] < res["dp_sgd"]["epsilon_full_batch_pld"]
    ms = res["multi_seed_summary"]
    assert ms["n_seeds"] == 3
    assert ms["auroc_byzantine_robust"]["ci_95_low"] <= ms["auroc_byzantine_robust"]["ci_95_high"]
    assert res["signature_verified"] is True

    # 2. Direct iDLG unit check on negative/positive bias gradients
    w_t = np.array([0.5, -0.4, 0.3])
    x_t = np.array([1.2, -0.5, 0.8])
    p_t = 1.0 / (1.0 + math.exp(-(float(np.dot(w_t, x_t)) + 0.1)))
    for y_t in (0.0, 1.0):
        g = np.hstack([(p_t - y_t) * x_t, p_t - y_t])
        idlg = run_idlg_blind_label_attack(w_t, 0.1, g, x_t, y_t, seed=7)
        assert idlg["label_recovered_correctly"] is True
        assert idlg["inferred_label"] == int(y_t)

    # 3. Caller-supplied multi-site CSV + JSON datasets in tmp_path
    rng = np.random.default_rng(101)
    true_w = np.array([1.2, -1.0, 0.8, 0.6])
    site_paths: dict[str, Path] = {}
    for idx, sname in enumerate(("SiteA", "SiteB", "SiteC")):
        Xs = rng.normal(0.0, 1.0, size=(60, 4))
        ys = ((1.0 / (1.0 + np.exp(-(Xs @ true_w)))) >= 0.5).astype(int)
        if idx < 2:
            csv_p = tmp_path / f"{sname}.csv"
            with csv_p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["f0", "f1", "f2", "f3", "outcome"])
                for row_x, row_y in zip(Xs, ys):
                    writer.writerow([*row_x.tolist(), int(row_y)])
            site_paths[sname] = csv_p
        else:
            json_p = tmp_path / f"{sname}.json"
            json_p.write_text(
                json.dumps({"X": Xs.tolist(), "y": ys.tolist(), "feature_names": ["f0", "f1", "f2", "f3"]}),
                encoding="utf-8",
            )
            site_paths[sname] = json_p

    res_csv = train_federated_3hospital_dp_ml(
        rounds=6,
        lr=0.5,
        noise_multiplier=1.5,
        include_poisoned_hospital=False,
        site_datasets=site_paths,
        byzantine_aggregator="krum",
        seed=55,
    )
    assert res_csv["hospitals"] == ["SiteA", "SiteB", "SiteC"]
    assert res_csv["byzantine_aggregator"] == "krum"
    assert res_csv["aggregation_comparison"]["auroc_byzantine_robust"] >= 0.70

    # 4. 2-layer MLP (ReLU + BCE) + Trimmed-Mean Byzantine defense
    res_mlp = train_federated_3hospital_dp_ml(
        rounds=15,
        lr=0.4,
        clip_norm=1.5,
        noise_multiplier=2.0,
        include_poisoned_hospital=True,
        model_type="mlp",
        hidden_dim=8,
        byzantine_aggregator="trimmed_mean",
        byzantine_f=1,
        seed=2026,
    )
    assert res_mlp["model_type"] == "mlp"
    assert res_mlp["byzantine_aggregator"] == "trimmed_mean"
    assert res_mlp["aggregation_comparison"]["auroc_byzantine_robust"] >= 0.80
    assert res_mlp["aggregation_comparison"]["byzantine_defense_gain"] >= 0.25
    assert res_mlp["aggregation_comparison"]["byzantine_defended"] is True

    # 5. Krum with poisoned hospital
    res_krum = train_federated_3hospital_dp_ml(
        rounds=10,
        include_poisoned_hospital=True,
        byzantine_aggregator="krum",
        byzantine_f=1,
        seed=2026,
    )
    assert res_krum["byzantine_aggregator"] == "krum"
    assert res_krum["aggregation_comparison"]["byzantine_defended"] is True


# ---------------------------------------------------------------------------
# F48: Federated Clinical Trials — ICD-10 Prefix, Pediatric <18, EpsilonBank, Prio3
# ---------------------------------------------------------------------------

def test_f48_federated_trials_icd10_prefix_pediatric_epsilon_bank_and_prio3(tmp_path: Path) -> None:
    # 1. ICD-10 prefix hierarchy ("E11" matches "E11.9", "E11.65", "E110"; "E11.9" does NOT match "E11")
    cohorts = {
        "KMC_Mysuru": [
            {"icd10": "E11.9", "age_band": "45-49", "hba1c": 8.4, "creatinine": 1.0} for _ in range(10)
        ]
        + [
            {"icd10": "E11.65", "age_band": "50-54", "hba1c": 8.8, "creatinine": 1.1} for _ in range(10)
        ]
        + [
            {"icd10": "E110", "age_band": "55-59", "hba1c": 9.0, "creatinine": 1.0} for _ in range(5)
        ]
        + [
            {"icd10": "E10.9", "age_band": "40-44", "hba1c": 9.2, "creatinine": 0.9} for _ in range(10)
        ],
        "KGMU_Lucknow": [
            {"icd10": "E11.9", "age_band": "50-54", "hba1c": 8.6, "creatinine": 1.1} for _ in range(18)
        ],
    }

    bank = EpsilonBank(tmp_path / "trial_eps.db")
    try:
        bank.register_cohort("cohort:t2dm", epsilon_ceiling=2.0)

        res1 = match_federated_clinical_trial(
            cohorts,
            {"trial_id": "CTRI-PREFIX-1", "inclusion_icd10": ["E11"], "min_age": 30, "max_age": 70, "min_hba1c": 7.5},
            dp_epsilon=1.0,
            min_cell_k=3,
            seed=2026,
            epsilon_bank=bank,
            cohort_id="cohort:t2dm",
            require_registered_cohort=True,
            use_prio3_secure_sum=True,
        )
        assert res1["icd10_matching_mode"] == "hierarchical_prefix"
        assert res1["total_dp_eligible_patients"] >= 35
        assert res1["prio3_secure_sum"]["enabled"] is True
        assert res1["prio3_secure_sum"]["verified"] is True
        assert res1["prio3_secure_sum"]["aggregate_total"] == res1["total_dp_eligible_patients"]
        assert set(res1["prio3_secure_sum"]["accepted_hospitals"]) == {"KMC_Mysuru", "KGMU_Lucknow"}
        assert res1["epsilon_bank_debit"]["epsilon_spent"] == 1.0
        assert res1["epsilon_bank_debit"]["epsilon_remaining"] == 1.0
        for s in res1["site_summaries"]:
            assert s["cohort_size_band"] in {"0", "1-9", "10-49", "50+"}
            assert s["cohort_size_band_dp_noised"] is True

        # Exclusion prefix ("E11.65" excluded by "E11.6") + emit_exact_dp_count=False
        res2 = match_federated_clinical_trial(
            cohorts,
            {
                "trial_id": "CTRI-EXC-1",
                "inclusion_icd10": ["E11"],
                "exclusion_icd10": ["E11.6"],
                "min_age": 30,
                "max_age": 70,
            },
            dp_epsilon=1.0,
            min_cell_k=3,
            seed=99,
            epsilon_bank=bank,
            cohort_id="cohort:t2dm",
            require_registered_cohort=True,
            emit_exact_dp_count=False,
        )
        assert res2["epsilon_bank_debit"]["epsilon_spent"] == 2.0
        assert res2["epsilon_bank_debit"]["locked_out"] is True
        assert all(s["dp_eligible_count"] is None for s in res2["site_summaries"])

        # 3rd query MUST be hard-blocked by exhausted EpsilonBank!
        with pytest.raises(PrivacyBudgetExhaustedError):
            match_federated_clinical_trial(
                cohorts,
                {"trial_id": "CTRI-BLOCKED", "inclusion_icd10": ["E11"]},
                dp_epsilon=1.0,
                epsilon_bank=bank,
                cohort_id="cohort:t2dm",
                require_registered_cohort=True,
            )

        # require_registered_cohort=True MUST fail closed when unregistered or bank missing
        with pytest.raises(ValueError, match="epsilon_bank is required"):
            match_federated_clinical_trial(cohorts, {"inclusion_icd10": ["E11"]}, require_registered_cohort=True)
        with pytest.raises(ValueError, match="not registered"):
            match_federated_clinical_trial(
                cohorts,
                {"inclusion_icd10": ["E11"]},
                epsilon_bank=bank,
                cohort_id="cohort:unknown",
                require_registered_cohort=True,
            )
    finally:
        bank.close()

    # Specific query "E11.9" must NOT match coarser code "E11"
    res_narrow = match_federated_clinical_trial(
        {"OnlyCoarse": [{"icd10": "E11", "age_band": "45-49"} for _ in range(15)]},
        {"trial_id": "CTRI-NARROW", "inclusion_icd10": ["E11.9"], "min_age": 18, "max_age": 80},
        dp_epsilon=5.0,
        min_cell_k=3,
        seed=42,
    )
    assert res_narrow["total_dp_eligible_patients"] == 0

    # 2. Pediatric <18 band + DPDP Section 9 Rule 10 (consent required) & Rule 12 (clinical exemption)
    ped_key = b"pediatric-rule10-test-key-32byte"
    future_iso = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=30)).isoformat()
    valid_token = mint_parental_consent_token(
        ped_key, child_psn="PSN-KID-1", guardian_id_hash="gh-01", purpose="research", expires_at_iso=future_iso
    )
    ped_cohorts = {
        "ChildrenHosp": [
            {"psn": "PSN-KID-1", "icd10": "D57.1", "age_band": "<18", "parental_consent_token": valid_token},
            *[{"psn": f"PSN-KID-{i}", "icd10": "D57.1", "age_band": "<18"} for i in range(2, 12)],
        ]
    }

    # Research purpose: only the 1 consented minor passes -> suppressed (< min_cell_k=3), 10 unconsented blocked!
    res_ped_res = match_federated_clinical_trial(
        ped_cohorts,
        {"trial_id": "CTRI-PED-RES", "inclusion_icd10": ["D57"], "min_age": 0, "max_age": 17},
        dp_epsilon=5.0,
        min_cell_k=3,
        seed=42,
        pediatric_purpose="research",
        pediatric_signing_key=ped_key,
    )
    assert res_ped_res["pediatric_section9"]["criteria_includes_minors"] is True
    assert res_ped_res["pediatric_section9"]["consent_required"] is True
    assert res_ped_res["pediatric_section9"]["exemption_applied"] is False
    assert res_ped_res["pediatric_section9"]["behavioral_tracking_prohibited"] is True
    assert res_ped_res["total_dp_eligible_patients"] == 0
    assert res_ped_res["pediatric_section9"]["dp_pediatric_blocked_total"] >= 7

    # Clinical care purpose: Fourth Schedule / Rule 12 exemption applies -> all 11 eligible!
    res_ped_clin = match_federated_clinical_trial(
        ped_cohorts,
        {"trial_id": "CTRI-PED-CLIN", "inclusion_icd10": ["D57"], "min_age": 0, "max_age": 17},
        dp_epsilon=5.0,
        min_cell_k=3,
        seed=42,
        pediatric_purpose="clinical_care",
    )
    assert res_ped_clin["pediatric_section9"]["exemption_applied"] is True
    assert res_ped_clin["pediatric_section9"]["consent_required"] is False
    assert res_ped_clin["total_dp_eligible_patients"] >= 8


# ---------------------------------------------------------------------------
# Lazy-import & cold-boot hygiene check
# ---------------------------------------------------------------------------

def test_wave4_modules_keep_heavy_libs_lazy() -> None:
    code = (
        "import sys; "
        "import src.clinical_ai.fidelity_causal_fairness; "
        "import src.clinical_ai.synthetic_twin; "
        "import src.clinical_ai.copilot_mcp; "
        "import src.clinical_ai.federated_ml; "
        "import src.clinical_ai.federated_trials; "
        "heavy = [m for m in ('numpy', 'scipy', 'sklearn') if m in sys.modules]; "
        "assert not heavy, f'Eager heavy imports found: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Lazy import check failed: {proc.stderr or proc.stdout}"


# ---------------------------------------------------------------------------
# Review-round regression tests (catching exact bugs discovered in audit)
# ---------------------------------------------------------------------------

def test_review_regressions_all_5_modules(tmp_path: Path) -> None:
    from scipy.special import erfcx
    from scipy.stats import norm

    # 1. synthetic_twin: exact high-epsilon DP calibration (no overflow & no delta violation)
    for eps, dlt in [(60.0, 1e-5), (100.0, 1e-5), (200.0, 1e-6)]:
        sig = analytic_gaussian_sigma(eps, dlt, 1.0)
        a = 1.0 / (2.0 * sig) - eps * sig
        b = -1.0 / (2.0 * sig) - eps * sig
        actual_dlt = float(norm.cdf(a)) - 0.5 * math.exp(eps - 0.5 * b * b) * float(erfcx(-b / math.sqrt(2.0)))
        assert actual_dlt <= dlt * 1.0001, f"eps={eps} violated delta: {actual_dlt} > {dlt}"

    # n=1 row must not crash on np.cov NaN
    X_one, meta_one = generate_dp_synthetic_twin(
        np.array([[45.0, 7.2, 1.0]]),
        epsilon=1.5,
        public_bounds=(np.array([0.0, 4.0, 0.0]), np.array([100.0, 14.0, 2.0])),
        seed=9,
    )
    assert X_one.shape == (1, 3) and np.all(np.isfinite(X_one))
    assert meta_one["n_train"] == 1

    # require_public_bounds=True MUST fail closed if categorical_domains omitted
    with pytest.raises(ValueError, match="categorical_domains is required"):
        generate_dp_synthetic_twin(
            np.array([[10.0, 0.0], [20.0, 1.0]]),
            epsilon=1.5,
            public_bounds=(np.array([0.0, 0.0]), np.array([50.0, 1.0])),
            require_public_bounds=True,
            categorical_cols=[1],
        )

    # Non-finite X must be rejected
    with pytest.raises(ValueError, match="finite"):
        generate_dp_synthetic_twin(
            np.array([[1.0, float("nan")], [2.0, 3.0]]),
            epsilon=1.5,
            public_bounds=(np.array([0.0, 0.0]), np.array([5.0, 5.0])),
        )

    # 2. federated_trials: dotted subcategory exclusion "E11.6" MUST exclude "E11.65"
    e1165_only = {"SiteH": [{"icd10": "E11.65", "age_band": "50-54", "hba1c": 8.5} for _ in range(25)]}
    res_exc = match_federated_clinical_trial(
        e1165_only,
        {"trial_id": "CTRI-SUBCAT", "inclusion_icd10": ["E11"], "exclusion_icd10": ["E11.6"], "min_age": 30, "max_age": 70},
        dp_epsilon=5.0,
        min_cell_k=3,
        seed=42,
    )
    assert res_exc["total_dp_eligible_patients"] == 0

    # Prio3 bucket overflow MUST raise instead of silently clamping
    big_cohort = {"BigSite": [{"icd10": "E11.9", "age_band": "45-49"} for _ in range(40)]}
    with pytest.raises(ValueError, match="Prio3 bucket overflow"):
        match_federated_clinical_trial(
            big_cohort,
            {"trial_id": "CTRI-OVF", "inclusion_icd10": ["E11"], "min_age": 18, "max_age": 80},
            dp_epsilon=10.0,
            min_cell_k=1,
            seed=42,
            use_prio3_secure_sum=True,
            prio3_bits_per_bucket=4,  # max 15 < 40
        )

    # dob-only minor record gated & hba1c=None skipped cleanly & min_age > max_age rejected
    with pytest.raises(ValueError, match="min_age"):
        match_federated_clinical_trial(big_cohort, {"min_age": 70, "max_age": 30})
    dob_minor_cohort = {
        "PedDOB": [
            {"psn": f"PSN-DOB-{i}", "icd10": "D57.1", "dob": "2016-06-01", "hba1c": None}
            for i in range(10)
        ]
    }
    res_dob = match_federated_clinical_trial(
        dob_minor_cohort,
        {"trial_id": "CTRI-DOB", "inclusion_icd10": ["D57"], "min_age": 0, "max_age": 17},
        dp_epsilon=5.0,
        min_cell_k=3,
        seed=42,
        pediatric_purpose="research",
    )
    assert res_dob["total_dp_eligible_patients"] == 0
    assert res_dob["pediatric_section9"]["dp_pediatric_blocked_total"] >= 7

    # 3. copilot_mcp: reverse-order substring names + lowercase clinical words + MCP evasion fixes
    proxy = SafeClinicalCopilotProxy(master_key=b"r" * 32, enable_indic_ner=False, enable_diri=False)
    r_sub = proxy.sanitize_outbound(
        "Guardian Name: Rao, Patient Name: Raghavendra Rao. HbA1c 8.1%.",
        clinician_id="DR-1",
        patient_scope_id="PSN-SUB1",
    )
    assert "Raghavendra" not in r_sub["safe_outbound_prompt"]
    assert "Rao" not in r_sub["safe_outbound_prompt"]

    r_low = proxy.sanitize_outbound(
        "Patient: admitted yesterday with fever and cough.",
        clinician_id="DR-1",
        patient_scope_id="PSN-LOW1",
    )
    assert "admitted yesterday with" in r_low["safe_outbound_prompt"]

    worm = PQWormAuditLedger(db_path=tmp_path / "mcp_rev_worm.db")
    b64_ml = base64.b64encode(b"9845012345").decode("ascii")
    b64_ml = b64_ml[:8] + "\n" + b64_ml[8:]
    gw = evaluate_clinical_mcp_gateway(
        authorized_patient_psn="PSN-PAT100",
        rag_chunks=[{"patient_psn": "PSN-PAT100", "text": "See psn-other99 discharge note."}],
        proposed_tool_calls=[
            {"tool": "get_lab_trends", "arguments": {"psn": "psn-other99"}},
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": b64_ml}},
            {"tool": "draft_clinical_summary", "arguments": {"psn": "PSN-PAT100", "notes": "９８４５０１２３４５"}},
            {"tool": "9845012345", "arguments": {"psn": "PSN-PAT100"}},
        ],
        master_key=b"m" * 32,
        worm_ledger=worm,
    )
    assert gw["rag_context_bleed_blocked"] == 1
    assert len(gw["mcp_tools_approved"]) == 0
    assert len(gw["mcp_tools_blocked"]) == 4
    worm_dump = json.dumps(worm.export_entries())
    assert "9845012345" not in worm_dump
    assert "９８４５０１２３４５" not in worm_dump

    # 4. fidelity_causal_fairness: continuous Y uses Ridge (no int64 truncation), float64 district, rare_count=0
    cohort = generate_synthetic_clinical_cohort(n=240, seed=11)
    rng = np.random.default_rng(11)
    Y_cont = 10.0 * cohort["treatment"] + 0.5 * cohort["X_raw"][:, 4] + rng.normal(0.0, 0.5, size=240)
    causal_cont = audit_causal_treatment_effect(
        cohort["X_raw"][:, :-1], cohort["X_san"][:, :-1], cohort["treatment"], Y_cont, n_bootstrap=0
    )
    assert 8.5 <= causal_cont["raw"]["ate_aipw"] <= 11.5

    fair_flt = audit_fairness_and_rare_disease(
        cohort["y"],
        np.full(240, 0.6),
        np.full(240, 0.6),
        cohort["sex"],
        np.zeros(240, dtype=int),
        district=cohort["X_raw"][:, 2],  # float64
    )
    assert set(fair_flt["district_equalized_odds"]["groups"].keys()) == {"Mysuru", "Lucknow", "Hardoi", "Bengaluru"}
    assert fair_flt["rare_disease_guardrail"]["fnr_raw"] == 0.0
    assert fair_flt["rare_disease_guardrail"]["fnr_sanitized"] == 0.0

    # 5. federated_ml: 2-row site no crash, invalid hyperparameter rejection, control_batch_size reported
    res_2r = train_federated_3hospital_dp_ml(
        rounds=2,
        include_poisoned_hospital=False,
        site_datasets={
            "A": (rng.normal(size=(2, 3)), np.array([0.0, 1.0])),
            "B": (rng.normal(size=(2, 3)), np.array([1.0, 0.0])),
        },
        seed=5,
    )
    assert res_2r["dlg_gradient_leakage_a19"]["control_batch_size"] == 1
    for bad_kw in [
        {"hidden_dim": 0, "model_type": "mlp"},
        {"trim_ratio": 0.5},
        {"lr": True},
        {"byzantine_f": -1},
    ]:
        with pytest.raises(ValueError):
            train_federated_3hospital_dp_ml(rounds=1, **bad_kw)
