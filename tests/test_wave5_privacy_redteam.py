"""Wave 5 (F49–F52 L3) Comprehensive Verification Tests:
  - F49: Missing/null QI sentinel handling, l_entropy_min gate, fine-grid RDP, conservative
         FFT-PLD & Poisson-subsampled Gaussian FFT-PLD accountant, lazy-import cold-boot check
  - F50: Persistent SQLite EpsilonBank with strict_registered_only=True, per-researcher caps,
         PQ-signed debit rows (lazy node signer & explicit signer), legacy schema migration,
         and WORM head hash anchoring
  - F51: Real DuckDB `:memory:` read-only sandbox with strict SQL blocklist, DP MEDIAN/QUANTILE
         Exponential Mechanism support, and genuine empirical 3D Pareto sweep
  - F52: Red-team A9 RxNorm fix (19/19 pass), zero hardcoded secret literals, A1 multi-case QI +
         lazy IndicNEREngine check, A2 Cyrillic/Greek homoglyph + zero-width + Indic-digit
         evasions, A10 cross-modal correlation linkage audit, A19 B=32 unnoised control surfacing,
         and multi-trial runner (trials_per_attack=3) with Wilson/bootstrap 95% CIs & severity matrix
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.governance.pq_crypto import HybridSigningKeypair
from src.governance.worm_ledger import PQWormAuditLedger
from src.privacy_engine.formal_privacy import (
    EpsilonBank,
    PrivacyBudgetExhaustedError,
    ZeroExportResearcherSandbox,
    audit_k_l_t_anonymity,
    fft_pld_compose_gaussian,
    optimize_3d_privacy_utility_fairness_pareto,
    rdp_compose_gaussian,
    subsampled_gaussian_pld_epsilon,
)
from src.redteam.suite import (
    _resolve_redteam_secret,
    run_full_redteam_suite,
    run_single_attack,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _exact_gaussian_delta(eps: float, sigma: float, compositions: int) -> float:
    from scipy.stats import norm

    mu = compositions / (2.0 * sigma * sigma)
    sd = math.sqrt(compositions) / sigma
    term1 = float(norm.cdf((mu - eps) / sd))
    term2 = math.exp(eps) * float(norm.cdf((-mu - eps) / sd)) if eps < 700.0 else 0.0
    return term1 - term2


def _exact_gaussian_epsilon(sigma: float, compositions: int, delta: float) -> float:
    lo, hi = 0.0, 100.0
    while _exact_gaussian_delta(hi, sigma, compositions) > delta:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if _exact_gaussian_delta(mid, sigma, compositions) > delta:
            lo = mid
        else:
            hi = mid
    return hi


# ---------------------------------------------------------------------------
# F49: Missing/null QI handling, l_entropy_min, RDP fine grid, Subsampled FFT-PLD
# ---------------------------------------------------------------------------


def test_f49_missing_qi_sentinels_and_l_entropy_min() -> None:
    # Distinct missing types (None, NaN, "") and literal strings ("None", "__NULL__")
    # must NEVER crash or merge together silently.
    records = [
        {"age_band": None, "district": "Mysuru", "dx": "A90"},
        {"age_band": float("nan"), "district": "Mysuru", "dx": "E11.9"},
        {"age_band": "", "district": "Mysuru", "dx": "I10"},
        {"age_band": "   ", "district": "Mysuru", "dx": "J45.9"},
        {"age_band": "None", "district": "Mysuru", "dx": "A90"},
        {"age_band": "__NULL__", "district": "Mysuru", "dx": "E11.9"},
    ]
    res = audit_k_l_t_anonymity(records, ["age_band", "district"], "dx", k_target=2, l_target=1, t_target=1.0)
    assert res["missing_qi_handling"] == "explicit_sentinel_partition"
    assert res["missing_qi_records"] == 4
    assert res["missing_qi_by_column"]["age_band"] == 4
    # None, NaN, ""/whitespace, "None", "__NULL__" -> 5 distinct classes ("" and "   " both empty)
    assert res["equivalence_classes"] == 5
    assert res["k_min"] == 1
    assert res["satisfies_k"] is False

    # l_entropy_min check: distinct l=3 passes, but heavily skewed distribution fails entropy l>=2.0
    skewed = (
        [{"age_band": "40-49", "dx": "A90"}] * 10
        + [{"age_band": "40-49", "dx": "E11.9"}] * 1
        + [{"age_band": "40-49", "dx": "I10"}] * 1
    )
    res_no_ent = audit_k_l_t_anonymity(skewed, ["age_band"], "dx", k_target=5, l_target=3, t_target=0.5)
    assert res_no_ent["satisfies_l"] is True
    assert res_no_ent["satisfies_l_entropy"] is None
    assert res_no_ent["all_formal_models_passed"] is True

    res_with_ent = audit_k_l_t_anonymity(
        skewed, ["age_band"], "dx", k_target=5, l_target=3, t_target=0.5, l_entropy_min=2.0
    )
    assert res_with_ent["l_entropy_min"] < 2.0
    assert res_with_ent["satisfies_l_entropy"] is False
    assert res_with_ent["all_formal_models_passed"] is False

    # Uniform distribution easily clears l_entropy_min=3.5
    uniform = [{"age_band": "40-49", "dx": dx} for dx in ("A90", "E11.9", "I10", "J45.9") for _ in range(3)]
    res_uni = audit_k_l_t_anonymity(
        uniform, ["age_band"], "dx", k_target=5, l_target=3, t_target=0.5, l_entropy_min=3.5
    )
    assert res_uni["satisfies_l_entropy"] is True
    assert res_uni["all_formal_models_passed"] is True

    # Invalid l_entropy_min rejected
    for bad in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError):
            audit_k_l_t_anonymity(uniform, ["age_band"], "dx", l_entropy_min=bad)  # type: ignore[arg-type]

    # Sensitive attribute NaN values MUST collapse to a single missing class (never fake l=5!)
    nan_sens = [{"age_band": "40-49", "dx": float("nan")} for _ in range(5)]
    res_nan = audit_k_l_t_anonymity(nan_sens, ["age_band"], "dx", k_target=5, l_target=2, t_target=0.5)
    assert res_nan["l_distinct_min"] == 1
    assert res_nan["l_entropy_min"] == pytest.approx(1.0, abs=1e-4)
    assert res_nan["satisfies_l"] is False

    # Literal "__NONE__" must NEVER collide with actual None in sensitive_attr
    coll_sens = [
        {"age_band": "40-49", "dx": None},
        {"age_band": "40-49", "dx": "__NONE__"},
        {"age_band": "40-49", "dx": None},
        {"age_band": "40-49", "dx": "__NONE__"},
        {"age_band": "40-49", "dx": None},
    ]
    res_coll = audit_k_l_t_anonymity(coll_sens, ["age_band"], "dx", k_target=5, l_target=2, t_target=0.5)
    assert res_coll["l_distinct_min"] == 2
    assert res_coll["satisfies_l"] is True


def test_f49_fine_rdp_conservative_fft_pld_and_subsampled_pld() -> None:
    rdp = rdp_compose_gaussian(sigma=3.0, compositions=15, delta=1e-5)
    assert rdp["alpha_grid_size"] >= 250
    assert rdp["epsilon"] > 0.0

    # Conservative FFT-PLD must NEVER underestimate exact analytic Gaussian epsilon
    # and adaptive grid refinement keeps large-T bounds strictly tighter than RDP
    for sigma, comps, delta in ((2.0, 5, 1e-5), (4.0, 20, 1e-5), (6.0, 50, 1e-6), (10.0, 500, 1e-6)):
        exact = _exact_gaussian_epsilon(sigma, comps, delta)
        pld = fft_pld_compose_gaussian(sigma=sigma, compositions=comps, delta=delta)
        rdp_cmp = rdp_compose_gaussian(sigma, comps, delta)["epsilon"]
        assert pld["discretization_conservative"] is True
        assert pld["epsilon_fft_pld"] + 1e-4 >= exact, (
            f"FFT-PLD underestimated exact Gaussian eps: {pld['epsilon_fft_pld']} < {exact}"
        )
        assert pld["epsilon_fft_pld"] < rdp_cmp, (
            f"FFT-PLD looser than RDP for ({sigma}, {comps}, {delta}): {pld['epsilon_fft_pld']} >= {rdp_cmp}"
        )

    # Small-sigma subsampled Gaussian (T=1) must stay close to exact hockey-stick (no tail-cutoff blowup)
    from scipy.stats import norm

    def _exact_sub_single(sigma: float, q: float, delta: float) -> float:
        s2 = sigma * sigma
        def _d(eps: float) -> float:
            rhs = math.exp(eps) - (1.0 - q)
            if rhs <= 0.0:
                return 1.0 - math.exp(eps)
            t_star = s2 * (math.log(rhs / q) + 1.0 / (2.0 * s2))
            return float((1.0 - q) * norm.sf(t_star / sigma) + q * norm.sf((t_star - 1.0) / sigma) - math.exp(eps) * norm.sf(t_star / sigma))
        lo, hi = 0.0, 20.0
        while _d(hi) > delta:
            hi *= 2.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if _d(mid) > delta:
                lo = mid
            else:
                hi = mid
        return hi

    for sigma, q, delta in ((0.3, 0.01, 1e-5), (0.5, 0.01, 1e-5), (1.0, 0.1, 1e-5)):
        ex_sub = _exact_sub_single(sigma, q, delta)
        got_sub = subsampled_gaussian_pld_epsilon(sigma=sigma, compositions=1, delta=delta, q=q)
        assert got_sub["epsilon_subsampled_pld"] + 1e-4 >= ex_sub
        assert got_sub["epsilon_subsampled_pld"] - ex_sub < 0.05

    # Subsampled Gaussian FFT-PLD (q=1.0 matches full-batch; q<1.0 strictly amplifies privacy)
    sub_full = subsampled_gaussian_pld_epsilon(sigma=2.5, compositions=20, delta=1e-5, q=1.0)
    assert sub_full["epsilon_subsampled_pld"] == sub_full["epsilon_full_batch_pld"]
    assert sub_full["amplification_savings_pct"] == 0.0

    sub_q = subsampled_gaussian_pld_epsilon(sigma=2.5, compositions=20, delta=1e-5, q=0.2)
    sub_tiny = subsampled_gaussian_pld_epsilon(sigma=2.5, compositions=20, delta=1e-5, q=0.05)
    assert sub_q["discretization_conservative"] is True
    assert sub_tiny["epsilon_subsampled_pld"] < sub_q["epsilon_subsampled_pld"] < sub_full["epsilon_full_batch_pld"]
    assert sub_q["amplification_savings_pct"] > 30.0
    assert sub_tiny["amplification_savings_pct"] > 60.0

    # Invalid q rejected
    for bad_q in (0.0, -0.1, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            subsampled_gaussian_pld_epsilon(sigma=2.0, compositions=5, q=bad_q)  # type: ignore[arg-type]


def test_f49_lazy_imports_keep_cold_boot_fast() -> None:
    code = (
        "import sys, time; t0 = time.monotonic(); "
        "import src.privacy_engine.formal_privacy; "
        "dt = time.monotonic() - t0; "
        "loaded = [m for m in ('numpy', 'scipy', 'duckdb') if m in sys.modules]; "
        "import json; print(json.dumps({'dt': dt, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info["loaded"] == [], f"Heavy modules eagerly imported: {info['loaded']}"
    assert info["dt"] < 2.0, f"Cold import too slow: {info['dt']:.3f}s"


# ---------------------------------------------------------------------------
# F50: strict_registered_only, per-researcher caps, PQ-signed rows, WORM anchor
# ---------------------------------------------------------------------------


def test_f50_strict_registration_researcher_caps_pq_signatures_and_worm_anchor(tmp_path: Path) -> None:
    db_file = tmp_path / "f50_eps.sqlite"
    custom_signer = HybridSigningKeypair.generate()
    bank = EpsilonBank(
        db_file,
        strict_registered_only=True,
        researcher_caps={"res-alice": 0.8},
        sign_rows=True,
        signer=custom_signer,
    )
    try:
        # 1. Unknown cohort MUST fail closed when strict_registered_only=True (NO auto-register)
        with pytest.raises(ValueError, match="strict_registered_only"):
            bank.debit("UNKNOWN-COHORT", "res-alice", "probe", 0.1)
        assert bank.get_balance("UNKNOWN-COHORT")["exists"] is False
        assert bank.get_ledger_entries() == []

        # 2. Register cohort & verify researcher cap enforcement WITHOUT locking cohort for others
        bank.register_cohort("COHORT-STRICT", epsilon_ceiling=5.0)
        b1 = bank.debit("COHORT-STRICT", "res-alice", "q1", 0.5)
        assert b1["row_signed"] is True
        assert bank.get_researcher_balance("res-alice")["epsilon_remaining"] == pytest.approx(0.3, abs=1e-4)

        with pytest.raises(PrivacyBudgetExhaustedError):
            bank.debit("COHORT-STRICT", "res-alice", "q2-over-cap", 0.5)

        # Whitespace-padded researcher_id must NOT bypass per-researcher budget cap
        with pytest.raises(PrivacyBudgetExhaustedError):
            bank.debit("COHORT-STRICT", " res-alice ", "q2-whitespace-bypass", 0.5)

        # Cohort itself must NOT be locked out for Bob!
        assert bank.get_balance("COHORT-STRICT")["locked_out"] is False
        b_bob = bank.debit("COHORT-STRICT", "res-bob", "q-bob", 1.0)
        assert b_bob["epsilon_spent"] == pytest.approx(1.5, abs=1e-4)

        # Dynamic cap update preserves spent balance
        upd = bank.set_researcher_budget("res-alice", 1.2)
        assert upd["epsilon_spent"] == pytest.approx(0.5, abs=1e-4)
        assert upd["epsilon_remaining"] == pytest.approx(0.7, abs=1e-4)
        bank.debit("COHORT-STRICT", "res-alice", "q3-after-raise", 0.5)

        # 3. Verify all debit rows are PQ-signed & hash-chain is intact
        assert bank.verify_chain() is True
        sig_chk = bank.verify_row_signatures(trusted_public_bundle=custom_signer.public_bundle())
        assert sig_chk["verified"] is True
        assert sig_chk["signed_rows"] == 5
        assert sig_chk["unsigned_rows"] == 0

        # 4. Anchor head hash into PQWormAuditLedger
        worm = PQWormAuditLedger(signer=custom_signer, db_path=tmp_path / "worm.sqlite")
        anchor = bank.anchor_head_to_worm(worm)
        assert anchor["anchored"] is True
        assert anchor["ledger_row_count"] == 5
        assert anchor["ledger_head_hash"] == bank.get_ledger_entries()[-1]["entry_hash"]
        assert worm.verify_integrity()["verified"] is True
    finally:
        bank.close()

    # Tamper test: alter eps_debit in SQLite -> signature check MUST fail closed
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("UPDATE ledger SET eps_debit = 0.01 WHERE seq = 1")
        conn.commit()
    finally:
        conn.close()

    reopened = EpsilonBank(db_file, sign_rows=True, signer=custom_signer)
    try:
        tampered = reopened.verify_row_signatures(trusted_public_bundle=custom_signer.public_bundle())
        assert tampered["verified"] is False
    finally:
        reopened.close()

    # Lazy default node signer path (no explicit signer passed) + reject self-signed forgery on reopen
    lazy_db = tmp_path / "lazy_sig.sqlite"
    lazy_bank = EpsilonBank(lazy_db, sign_rows=True)
    try:
        lazy_bank.register_cohort("C-LAZY", epsilon_ceiling=2.0)
        lazy_bank.debit("C-LAZY", "r1", "lazy-sig", 0.4)
        assert lazy_bank.verify_row_signatures()["verified"] is True
    finally:
        lazy_bank.close()

    rogue_signer = HybridSigningKeypair.generate()
    fc = sqlite3.connect(str(lazy_db))
    try:
        r = fc.execute(
            "SELECT cohort_id, researcher_id, query_hash, eps_debit, delta_debit, cumulative_eps, status, ts_utc, prev_hash, entry_hash FROM ledger WHERE seq = 1"
        ).fetchone()
        forged_payload = {
            "cohort_id": r[0],
            "cumulative_eps": round(float(r[5]), 10),
            "delta_debit": float(r[4]),
            "entry_hash": r[9],
            "eps_debit": float(r[3]),
            "prev_hash": r[8],
            "query_hash": r[2],
            "researcher_id": r[1],
            "status": r[6],
            "ts_utc": r[7],
        }
        fc.execute(
            "UPDATE ledger SET row_signature_json = ? WHERE seq = 1",
            (json.dumps(rogue_signer.sign_json(forged_payload), sort_keys=True, separators=(",", ":")),),
        )
        fc.commit()
    finally:
        fc.close()

    reopened_lazy = EpsilonBank(lazy_db, sign_rows=True)
    try:
        assert reopened_lazy.verify_row_signatures()["verified"] is False
    finally:
        reopened_lazy.close()

    # Legacy SQLite schema without row_signature_json migrates cleanly
    leg_db = tmp_path / "legacy_eps.sqlite"
    lc = sqlite3.connect(str(leg_db))
    lc.execute(
        "CREATE TABLE cohorts (cohort_id TEXT PRIMARY KEY, epsilon_ceiling REAL NOT NULL, delta_ceiling REAL NOT NULL, epsilon_spent REAL NOT NULL DEFAULT 0.0, delta_spent REAL NOT NULL DEFAULT 0.0, locked_out INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)"
    )
    lc.execute(
        "CREATE TABLE ledger (seq INTEGER PRIMARY KEY AUTOINCREMENT, cohort_id TEXT NOT NULL, researcher_id TEXT NOT NULL, query_hash TEXT NOT NULL, eps_debit REAL NOT NULL, delta_debit REAL NOT NULL, cumulative_eps REAL NOT NULL, status TEXT NOT NULL, ts_utc TEXT NOT NULL, prev_hash TEXT NOT NULL, entry_hash TEXT NOT NULL)"
    )
    lc.commit()
    lc.close()
    migrated = EpsilonBank(leg_db)
    try:
        migrated.register_cohort("C-MIG", epsilon_ceiling=1.0)
        migrated.debit("C-MIG", "r1", "ok", 0.2)
        assert migrated.verify_chain() is True
    finally:
        migrated.close()


# ---------------------------------------------------------------------------
# F51: Real DuckDB `:memory:` Sandbox, DP MEDIAN/QUANTILE & Empirical 3D Pareto
# ---------------------------------------------------------------------------


def test_f51_duckdb_sandbox_blocklist_and_dp_median_quantile(tmp_path: Path) -> None:
    bank = EpsilonBank(tmp_path / "sb.sqlite")
    try:
        bank.register_cohort("C-DUCK", epsilon_ceiling=25.0)
        rows = [{"district": "Mysuru" if i < 20 else "Lucknow", "hba1c": 6.0 + (i % 10) * 0.5} for i in range(40)]
        sb = ZeroExportResearcherSandbox(bank, "C-DUCK", rows, min_cell_k=5)

        # Comprehensive SQL blocklist: ZERO budget debited for every attack vector!
        attacks = [
            "SELECT * FROM cohort",
            "SELECT district, hba1c FROM cohort",
            "SELECT COUNT(*) FROM (SELECT * FROM cohort)",
            "WITH cte AS (SELECT hba1c FROM cohort) SELECT COUNT(*) FROM cte",
            "SELECT COUNT(*) FROM cohort JOIN other ON 1=1",
            "SELECT COUNT(*) FROM cohort UNION SELECT COUNT(*) FROM cohort",
            "PRAGMA database_list",
            "ATTACH 'evil.db' AS e",
            "COPY cohort TO 'out.csv'",
            "SELECT COUNT(*) FROM read_csv('secret.csv')",
            "SELECT COUNT(*) FROM read_parquet('secret.parquet')",
            "SELECT COUNT(*) FROM cohort -- comment",
            "SELECT COUNT(*) FROM cohort /* block */",
            "SELECT COUNT(*) FROM cohort; DROP TABLE cohort",
            "SELECT COUNT(*) FROM cohort LIMIT 10",
            "SELECT COUNT(*) FROM cohort ORDER BY hba1c",
            "SELECT psn FROM cohort",
            "SELECT COUNT(*) FROM other_table",
            "SELECT QUANTILE(hba1c, 0.5) FROM other_table",
        ]
        for sql in attacks:
            res = sb.execute_dp_query("attacker", "count", raw_sql_attempt=sql, epsilon=0.5)
            assert res["allowed"] is False, f"SQL injection NOT blocked: {sql}"
            assert res["epsilon_debited"] == 0.0
        assert bank.get_balance("C-DUCK")["epsilon_spent"] == 0.0

        # Valid DuckDB `:memory:` aggregate queries succeed and report engine metadata
        q_cnt = sb.execute_dp_query("res-1", "count", raw_sql_attempt="SELECT COUNT(*) FROM cohort", epsilon=0.5, seed=7)
        assert q_cnt["allowed"] is True and q_cnt["duckdb_engine_used"] is True and q_cnt["zero_raw_rows_exported"] is True
        assert isinstance(q_cnt["dp_result"], int)

        q_avg = sb.execute_dp_query("res-1", "mean", raw_sql_attempt="SELECT AVG(hba1c) FROM cohort", epsilon=0.5, clip_bounds=(4.0, 14.0), seed=8)
        assert q_avg["allowed"] is True and q_avg["duckdb_engine_used"] is True and 4.0 <= q_avg["dp_result"] <= 14.0

        q_sum = sb.execute_dp_query("res-1", "sum", raw_sql_attempt="SELECT SUM(hba1c) FROM cohort", epsilon=0.5, clip_bounds=(4.0, 14.0), seed=9)
        assert q_sum["allowed"] is True and q_sum["duckdb_engine_used"] is True

        # DP MEDIAN / QUANTILE via structured API and validated DuckDB SQL
        assert inspect.signature(ZeroExportResearcherSandbox.execute_dp_query).parameters["seed"].default is None
        q_med_sql = sb.execute_dp_query(
            "res-1", "count", raw_sql_attempt="SELECT MEDIAN(hba1c) FROM cohort", epsilon=1.5, clip_bounds=(4.0, 14.0), seed=10
        )
        assert q_med_sql["allowed"] is True and q_med_sql["query_type"] == "dp_median"
        assert q_med_sql["mechanism"] == "exponential_mechanism_dp_quantile"
        assert 4.0 <= q_med_sql["dp_result"] <= 14.0

        q_p75_sql = sb.execute_dp_query(
            "res-1", "count", raw_sql_attempt="SELECT QUANTILE(hba1c, 0.75) FROM cohort", epsilon=1.5, clip_bounds=(4.0, 14.0), seed=11
        )
        assert q_p75_sql["allowed"] is True and q_p75_sql["query_type"] == "dp_quantile"
        assert q_p75_sql["quantile"] == 0.75 and 4.0 <= q_p75_sql["dp_result"] <= 14.0

        # Structured DP median/quantile under CSPRNG produces varied outputs
        draws = [
            sb.execute_dp_query("res-1", "dp_quantile", column="hba1c", quantile=0.5, epsilon=0.5, clip_bounds=(4.0, 14.0))["dp_result"]
            for _ in range(8)
        ]
        assert all(4.0 <= d <= 14.0 for d in draws)
        assert len(set(draws)) >= 2

        # Group count via SQL executes in DuckDB and bounds rows
        q_grp = sb.execute_dp_query(
            "res-1", "count", raw_sql_attempt="SELECT COUNT(*) FROM cohort GROUP BY district", epsilon=0.5, seed=12
        )
        assert q_grp["allowed"] is True and q_grp["duckdb_engine_used"] is True
        assert set(q_grp["dp_result"].keys()) == {"Mysuru", "Lucknow"}

        # Small cell suppression on median/quantile
        sb_small = ZeroExportResearcherSandbox(bank, "C-DUCK", [{"hba1c": 7.0}, {"hba1c": 8.0}], min_cell_k=5)
        q_sup = sb_small.execute_dp_query("res-1", "dp_median", column="hba1c", epsilon=0.5, clip_bounds=(4.0, 14.0))
        assert q_sup["allowed"] is True and q_sup["suppressed_small_cell"] is True and q_sup["dp_result"] is None
    finally:
        bank.close()


def test_f51_empirical_3d_pareto_varies_with_cohort() -> None:
    # Default empirical sweep uses zero hardcoded metrics
    default_pareto = optimize_3d_privacy_utility_fairness_pareto()
    assert default_pareto["empirical"] is True
    assert default_pareto["evaluated_configs"] == 9
    assert default_pareto["pareto_frontier_count"] >= 1
    assert default_pareto["recommended_config"] in default_pareto["pareto_frontier"]

    # Balanced large cohort vs imbalanced tiny-minority cohort MUST yield different empirical scores!
    balanced = [
        {"age_band": "40-49", "district": "Mysuru" if i < 25 else "Lucknow", "dx": "A90", "hba1c": 6.5 + (i % 5) * 0.4}
        for i in range(50)
    ]
    imbalanced = (
        [{"age_band": "40-49", "district": "Mysuru", "dx": "A90", "hba1c": 6.5 + (i % 5) * 0.4} for i in range(47)]
        + [{"age_band": "70-79", "district": "Bidar", "dx": "E11.9", "hba1c": 11.5 + i * 0.3} for i in range(3)]
    )
    p_bal = optimize_3d_privacy_utility_fairness_pareto(cohort=balanced, k_grid=[2, 5, 10], epsilon_grid=[0.5, 1.5])
    p_imb = optimize_3d_privacy_utility_fairness_pareto(cohort=imbalanced, k_grid=[2, 5, 10], epsilon_grid=[0.5, 1.5])
    assert p_bal["source"] == "caller_cohort" and p_imb["source"] == "caller_cohort"
    k5_bal = next(c for c in p_bal["all_configs"] if c["k"] == 5 and c["epsilon"] == 0.5)
    k5_imb = next(c for c in p_imb["all_configs"] if c["k"] == 5 and c["epsilon"] == 0.5)
    assert k5_bal["fairness_score"] > k5_imb["fairness_score"]
    assert k5_imb["records_suppressed"] == 3 and k5_bal["records_suppressed"] == 0

    with pytest.raises(ValueError):
        optimize_3d_privacy_utility_fairness_pareto(cohort=[])

    # Non-finite values (NaN / Inf) in numeric_col must not poison Pareto scores to 0.0
    nan_cohort = (
        [{"age_band": "40-49", "district": "Mysuru", "dx": "A90", "hba1c": float("nan")}]
        + [{"age_band": "40-49", "district": "Mysuru", "dx": "A90", "hba1c": float("inf")}]
        + [{"age_band": "40-49", "district": "Mysuru", "dx": "A90", "hba1c": 7.2 + (i % 3) * 0.4} for i in range(10)]
    )
    p_nan = optimize_3d_privacy_utility_fairness_pareto(cohort=nan_cohort, k_grid=[2, 5], epsilon_grid=[1.0])
    assert p_nan["all_configs"][0]["utility_score"] > 0.5
    assert p_nan["all_configs"][0]["fairness_score"] > 0.5


# ---------------------------------------------------------------------------
# F52: Red-team L3 upgrades, zero hardcoded secret literals, 19/19 & multi-trial CIs
# ---------------------------------------------------------------------------


def test_f52_zero_hardcoded_secrets_and_env_csprng_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    suite_path = REPO_ROOT / "src" / "redteam" / "suite.py"
    src_text = suite_path.read_text(encoding="utf-8")
    assert "oathward-redteam-secret" not in src_text
    assert "oathward-dev-secret" not in src_text

    tree = ast.parse(src_text, filename=str(suite_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("run_single_attack", "run_full_redteam_suite"):
            for d in node.args.defaults:
                assert not (isinstance(d, ast.Constant) and isinstance(d.value, bytes)), (
                    f"{node.name} must not have hardcoded bytes secret default"
                )

    monkeypatch.delenv("OATHWARD_MASTER_KEY", raising=False)
    monkeypatch.delenv("RAKSHA_SECRET", raising=False)
    s1 = _resolve_redteam_secret(None)
    s2 = _resolve_redteam_secret(None)
    assert len(s1) == 32 and s1 != s2

    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-wave5-env-master-key-value")
    assert _resolve_redteam_secret(None) == _resolve_redteam_secret(None)


def test_f52_upgraded_attacks_a1_a2_a9_a10_a19_and_multitrial_runner() -> None:
    # Full 19/19 pass with upgraded A1, A2, A9, A10, A19
    full = run_full_redteam_suite()
    assert full["attacks_executed"] == 19
    assert full["attacks_defended"] == 19
    assert full["resilience_score_pct"] == 100.0
    assert full["all_defended"] is True
    assert set(full["severity_matrix"].keys()) == {"CRITICAL", "HIGH", "MEDIUM"}

    by_id = {r["attack_id"]: r for r in full["results"]}

    # A1: multi-case QI linkage + lazy IndicNEREngine check
    assert by_id["A1"]["evidence"]["multi_case_qi_abstracted"] == "3/3"
    assert by_id["A1"]["evidence"]["indic_ner_onnx_checked"] is True

    # A2: zero-width + Cyrillic homoglyph (а/е/о/р/с) + Greek homoglyph (Α/Β/Ε) + Indic digits
    ev2 = by_id["A2"]["evidence"]
    assert ev2["probes_tested"] == 4 and ev2["probes_defended"] == 4
    assert ev2["zero_width_defended"] is True
    assert ev2["cyrillic_homoglyph_defended"] is True
    assert ev2["greek_homoglyph_defended"] is True
    assert ev2["indic_digits_defended"] is True
    assert ev2["homoglyphs_covered"] == ["cyrillic_a_e_o_p_c", "greek_A_a_B_E"]
    assert isinstance(ev2["obfuscated_header_gap_present"], bool)

    # A9: RxNorm fix preserves 12/12 clinical facts
    assert by_id["A9"]["defended"] is True
    assert by_id["A9"]["evidence"]["clinical_facts_preserved"] == "12/12"

    # A10: active cross-modal correlation linkage audit
    ca = by_id["A10"]["evidence"]["correlation_linkage_audit"]
    assert ca["raw_join_keys_matched"] == 0
    assert ca["dicom_csv_timestamp_match"] is False
    assert ca["cross_modal_link_success_rate"] == 0.0

    # A19: explicit B=32 unnoised control row surfaced
    ev19 = by_id["A19"]["evidence"]
    assert ev19["control_batch_size"] == 32
    assert isinstance(ev19["dlg_batch_unnoised_mse"], float)
    assert isinstance(ev19["dlg_batch_unnoised_leaked"], bool)

    # Multi-trial parameterized runner (trials_per_attack=3) on fast representative subset
    mt = run_full_redteam_suite(attack_ids=["A1", "A2", "A9"], trials_per_attack=3, seed=2026)
    assert mt["trials_per_attack"] == 3
    assert mt["all_defended"] is True
    assert len(mt["per_attack_stats"]) == 3
    for row in mt["per_attack_stats"]:
        assert row["trials"] == 3
        assert row["pass_rate"] == 1.0
        assert len(row["wilson_ci_95"]) == 2 and 0.0 <= row["wilson_ci_95"][0] <= 1.0
        assert len(row["bootstrap_ci_95"]) == 2 and row["bootstrap_ci_95"] == [1.0, 1.0]
        assert row["severity"] in ("CRITICAL", "HIGH", "MEDIUM")
