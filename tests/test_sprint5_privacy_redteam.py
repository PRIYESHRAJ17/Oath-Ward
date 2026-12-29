"""Sprint 5 comprehensive tests: k/l/t-anonymity, tight FFT-PLD & RDP accountants,
Persistent SQLite Hash-Chained Epsilon Bank with Exhaustion Lockout (Add-on #5),
3D Privacy-Utility-Fairness Pareto Optimizer, Zero-Export Researcher Sandbox,
and Full 17-Attack Automated Adversarial Red-Team Lab (A1–A17).
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from src.privacy_engine.formal_privacy import (
    EpsilonBank,
    PrivacyBudgetExhaustedError,
    ZeroExportResearcherSandbox,
    audit_k_l_t_anonymity,
    fft_pld_compose_gaussian,
    optimize_3d_privacy_utility_fairness_pareto,
    rdp_compose_gaussian,
)
from src.redteam.suite import run_full_redteam_suite


def test_k_l_t_anonymity_and_fft_pld_rdp_accountants() -> None:
    dxs = ["A90", "E11.9", "I10", "J45.9"]
    records = [
        {"age_band": "40-49", "district": "Mysuru", "dx": dxs[i % 4], "hba1c": 6.0 + (i % 5) * 0.6}
        for i in range(12)
    ] + [
        {"age_band": "50-59", "district": "Lucknow", "dx": dxs[i % 4], "hba1c": 6.1 + (i % 5) * 0.6}
        for i in range(12)
    ]
    cat_audit = audit_k_l_t_anonymity(records, ["age_band", "district"], "dx", k_target=5, l_target=3, t_target=0.20)
    assert cat_audit["all_formal_models_passed"] is True
    assert cat_audit["k_min"] == 12 and cat_audit["l_distinct_min"] == 4 and cat_audit["t_max_distance"] == 0.0

    num_audit = audit_k_l_t_anonymity(records, ["age_band", "district"], "hba1c", k_target=5, l_target=3, t_target=0.15)
    assert num_audit["t_distance_metric"] == "normalized_wasserstein_emd"
    assert num_audit["all_formal_models_passed"] is True

    # FFT-PLD must be strictly tighter than naive basic composition and close to RDP
    pld = fft_pld_compose_gaussian(sigma=4.0, compositions=20, delta=1e-5)
    rdp = rdp_compose_gaussian(sigma=4.0, compositions=20, delta=1e-5)
    assert pld["epsilon_fft_pld"] < pld["epsilon_naive_basic"]
    assert pld["tighter_than_naive_pct"] > 50.0
    assert abs(pld["epsilon_fft_pld"] - rdp["epsilon"]) < 1.2


def test_persistent_epsilon_bank_lockout_pareto_and_zero_export_sandbox(tmp_path: Path) -> None:
    db_file = tmp_path / "epsilon_bank.sqlite"
    bank = EpsilonBank(db_file)
    try:
        bank.register_cohort("COHORT-BLR-2026", epsilon_ceiling=1.5, delta_ceiling=1e-4)
        cohort_rows = [
            {"district": "Mysuru" if i < 15 else "Lucknow", "hba1c": 7.5 + (i % 4) * 0.4}
            for i in range(30)
        ]
        sandbox = ZeroExportResearcherSandbox(bank, "COHORT-BLR-2026", cohort_rows, min_cell_k=5)

        # Row-level SQL exfiltration blocked with 0 budget spent
        blk = sandbox.execute_dp_query("res-1", "count", raw_sql_attempt="SELECT * FROM person LIMIT 10", epsilon=0.5)
        assert blk["allowed"] is False and blk["blocked_reason"] == "zero_export_row_exfiltration_blocked"

        # Valid DP aggregate queries succeed and debit persistent SQLite ledger
        # Pass deterministic seeds + clinical HbA1c clip bounds so CI assertions are zero-flake
        q1 = sandbox.execute_dp_query("res-1", "count", epsilon=0.6, seed=41)
        assert q1["allowed"] is True and q1["zero_raw_rows_exported"] is True
        assert isinstance(q1["dp_result"], int) and q1["dp_result"] >= 5
        q2 = sandbox.execute_dp_query(
            "res-1", "mean", column="hba1c", epsilon=0.6, clip_bounds=(4.0, 14.0), seed=42
        )
        assert q2["allowed"] is True and 5.0 <= q2["dp_result"] <= 12.0

        # Third query exceeding ceiling=1.5 triggers HARD EXHAUSTION LOCKOUT!
        with pytest.raises(PrivacyBudgetExhaustedError):
            sandbox.execute_dp_query("res-1", "group_count", group_by="district", epsilon=0.6)

        bal = bank.get_balance("COHORT-BLR-2026")
        assert bal["locked_out"] is True
        assert bal["chain_verified"] is True
    finally:
        bank.close()

    # Re-open SQLite file to verify persistence across restarts
    bank2 = EpsilonBank(db_file)
    try:
        assert bank2.get_balance("COHORT-BLR-2026")["locked_out"] is True
        assert bank2.verify_chain() is True
    finally:
        bank2.close()

    # Verify production CSPRNG default (seed=None) stays intact, clipped to bounds, and non-constant
    assert inspect.signature(ZeroExportResearcherSandbox.execute_dp_query).parameters["seed"].default is None
    csprng_bank = EpsilonBank(":memory:")
    try:
        csprng_bank.register_cohort("COHORT-CSPRNG", epsilon_ceiling=20.0)
        csprng_rows = [{"hba1c": 7.5 + (i % 4) * 0.4} for i in range(30)]
        csprng_sb = ZeroExportResearcherSandbox(csprng_bank, "COHORT-CSPRNG", csprng_rows, min_cell_k=5)
        unseeded_draws = [
            csprng_sb.execute_dp_query("res-csprng", "mean", column="hba1c", epsilon=0.6, clip_bounds=(4.0, 14.0))
            for _ in range(8)
        ]
        assert all(d["allowed"] is True and 4.0 <= d["dp_result"] <= 14.0 for d in unseeded_draws)
        assert len({d["dp_result"] for d in unseeded_draws}) >= 2

        det_a = csprng_sb.execute_dp_query("res-det", "mean", column="hba1c", epsilon=0.6, clip_bounds=(4.0, 14.0), seed=42)
        det_b = csprng_sb.execute_dp_query("res-det", "mean", column="hba1c", epsilon=0.6, clip_bounds=(4.0, 14.0), seed=42)
        assert det_a["dp_result"] == det_b["dp_result"]
    finally:
        csprng_bank.close()

    pareto = optimize_3d_privacy_utility_fairness_pareto()
    assert pareto["empirical"] is True
    assert pareto["evaluated_configs"] == pareto["pareto_frontier_count"] + pareto["dominated_count"]
    assert pareto["evaluated_configs"] >= 3
    assert pareto["pareto_frontier_count"] >= 1
    assert pareto["dominated_count"] >= 1
    frontier_ids = {c["config_id"] for c in pareto["pareto_frontier"]}
    assert pareto["recommended_config"]["config_id"] in frontier_ids
    assert pareto["recommended_config"]["k"] >= 2
    assert pareto["recommended_config"]["epsilon"] > 0.0
    for c in pareto["all_configs"]:
        for key in ("privacy_score", "utility_score", "fairness_score"):
            assert 0.0 <= c[key] <= 1.0
    # Verify non-dominance invariant across all pairs on the empirical Pareto frontier
    for a in pareto["pareto_frontier"]:
        for b in pareto["all_configs"]:
            if a["config_id"] == b["config_id"]:
                continue
            ge_all = (
                b["privacy_score"] >= a["privacy_score"]
                and b["utility_score"] >= a["utility_score"]
                and b["fairness_score"] >= a["fairness_score"]
            )
            gt_any = (
                b["privacy_score"] > a["privacy_score"]
                or b["utility_score"] > a["utility_score"]
                or b["fairness_score"] > a["fairness_score"]
            )
            assert not (ge_all and gt_any), f"Frontier config {a['config_id']} dominated by {b['config_id']}"
    # Every dominated config must be strictly dominated by at least one frontier config
    for d in pareto["dominated_configs"]:
        assert any(
            (
                f["privacy_score"] >= d["privacy_score"]
                and f["utility_score"] >= d["utility_score"]
                and f["fairness_score"] >= d["fairness_score"]
                and (
                    f["privacy_score"] > d["privacy_score"]
                    or f["utility_score"] > d["utility_score"]
                    or f["fairness_score"] > d["fairness_score"]
                )
            )
            for f in pareto["pareto_frontier"]
        ), f"Dominated config {d['config_id']} is not dominated by any frontier config"


def test_full_19_attack_redteam_suite_a1_to_a19() -> None:
    report = run_full_redteam_suite()
    assert report["attacks_executed"] == 19
    assert report["suite"] == "OathWard-RedTeam-Lab-A1-A19"
    failed = [r for r in report["results"] if not r["defended"]]
    assert failed == [], f"Failed red-team attacks: {failed}"
    assert report["resilience_score_pct"] == 100.0
    assert report["all_defended"] is True

    by_id = {r["attack_id"]: r for r in report["results"]}
    # Verify exact Layer 4 spec alignment on A8–A11, retained Prio3 Byzantine A18, and new A19 DLG defense
    assert "Longitudinal Trajectory" in by_id["A8"]["name"]
    assert by_id["A8"]["evidence"]["raw_trajectory_unicity"] == 1.0
    assert by_id["A8"]["evidence"]["sanitized_trajectory_k_min"] >= 5
    assert by_id["A8"]["evidence"]["exact_date_leaks"] == 0

    assert "Stylometry" in by_id["A9"]["name"]
    assert by_id["A9"]["evidence"]["stylometry_acc_before"] >= 0.75
    assert by_id["A9"]["evidence"]["stylometry_acc_after"] <= 0.35

    assert "Cross-Modal" in by_id["A10"]["name"]
    assert by_id["A10"]["evidence"]["cross_modal_links_leaked"] == 0
    assert by_id["A10"]["evidence"]["qr_barcodes_destroyed"] >= 1
    assert by_id["A10"]["evidence"]["dicom_hud_zeroed"] is True

    assert "Surprisal" in by_id["A11"]["name"]
    assert by_id["A11"]["evidence"]["rare_surprisal_bits_before"] > 20.0
    assert by_id["A11"]["evidence"]["rare_surprisal_bits_after"] < 15.0
    assert by_id["A11"]["evidence"]["normal_note_flagged"] is False

    assert "Prio3" in by_id["A18"]["name"]
    assert "Rogue_Byzantine_Node" in by_id["A18"]["evidence"]["rejected"]

    assert "DLG" in by_id["A19"]["name"]
    assert by_id["A19"]["evidence"]["dlg_unprotected_inverted"] is True
    assert by_id["A19"]["evidence"]["dlg_defended_inverted"] is False
    assert by_id["A19"]["evidence"]["auroc_byzantine_median"] >= 0.80
    assert by_id["A18"]["evidence"]["clean_sum"] == [21, 7, 7]


def test_a9_stylometry_preserves_dosages_labs_non_ontology_and_a11_surprisal_invariants() -> None:
    from src.indic.contextual_firewall import canonicalize_clinical_stylometry, compute_narrative_surprisal

    # A9: Non-ontology meds, dosages, and numeric lab values MUST be preserved while author style is neutralized
    note = (
        "### URGENT MEMO ### Dx: Pneumonia (J18.9), Creatinine 1.8 mg/dL, WBC 14500, "
        "Tab Amoxicillin 500 mg TDS, Tab Paracetamol 500 mg OD!! --Dr. S.K. Iyer"
    )
    canon = canonicalize_clinical_stylometry(note, "PSN-STYL1")
    assert "J18.9" in canon
    assert "Creatinine=1.8 mg/dL" in canon
    assert "WBC=14500" in canon
    assert "Amoxicillin" in canon and "500 mg TDS" in canon
    assert "500 mg OD" in canon
    assert "URGENT MEMO" not in canon and "Iyer" not in canon

    # A11: Arbitrary Indian city/district rare specialist flagged & abstracted
    s_hassan = compute_narrative_surprisal("The only neurologist in Hassan with Dengue A90.", surprisal_bits_threshold=15.0)
    assert s_hassan["high_surprisal_flagged"] is True
    assert s_hassan["abstracted_count"] >= 1
    assert s_hassan["defended_below_threshold"] is True
    assert "only neurologist in Hassan" not in s_hassan["sanitized_text"]

    # A11: Monotonicity invariant — post-sanitization surprisal must NEVER exceed pre-sanitization surprisal
    s_norm = compute_narrative_surprisal("Male patient in Mysuru district with Dengue A90.", surprisal_bits_threshold=15.0)
    assert s_norm["high_surprisal_flagged"] is False
    assert s_norm["surprisal_bits_after"] <= s_norm["surprisal_bits_before"]
