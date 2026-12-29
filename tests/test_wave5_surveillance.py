"""Wave 5 comprehensive tests covering F53-F58 L2+ surveillance hardening & upgrades.

Covers:
  - F53: Prio3 VDAF default bits_per_bucket=12, strict overflow rejection, 2-server HTTP
         HelperServer + LeaderServer masked Beaver SNIP aggregation over 127.0.0.1:0.
  - F54: Aberration exact scipy.stats.norm.ppf, Acklam fallback accuracy, Haversine km
         Kulldorff scan, quasi-Poisson IRLS Flexible Farrington, DP + EpsilonBank debit
         across EARS/CUSUM/Farrington/Kulldorff.
  - F55: Constant-time Jacobian ec_mul, zero hardcoded PSI salt + env/CSPRNG resolution,
         Chaum-Pedersen DLEQ prove/verify + tampered key/point/context rejection.
  - F56: AMR ICMR AWaRe (Access/Watch/Reserve) thresholds + EpsilonBank debit; PvPI DP +
         EpsilonBank debit + Haldane-Anscombe flag + WHO-UMC Bayesian IC/IC025.
  - F57: Disease X StandardScaler + LedoitWolf (including high-d/small-n & constant cols) +
         Gaussian DP + EpsilonBank debit + >=2-day consecutive persistence guard.
  - F58: IHIP/IDSP dynamic PII scanner (Aadhaar/ABHA/mobile/email/PAN), dynamic protocol
         flags, CSV (formula-safe) & XML exporters, WORM ledger persistence, XSS-safe
         EN/HI/KN printable HTML bulletins with zero external URLs & embedded QR/SVG.
  - Lazy-import hygiene check verifying scipy/sklearn/numpy stay unloaded on import.
"""
from __future__ import annotations

import csv
import inspect
import io
import json
import subprocess
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.governance.worm_ledger import PQWormAuditLedger
from src.privacy_engine.formal_privacy import EpsilonBank, PrivacyBudgetExhaustedError
from src.surveillance.aberration import (
    _norm_ppf_fallback,
    haversine_km,
    run_cusum_detector,
    run_dp_ears_c1_c2_c3,
    run_flexible_farrington_monsoon,
    run_spacetime_scan_statistic,
)
from src.surveillance.amr_pvpi import (
    classify_aware_group,
    run_federated_amr_radar,
    run_federated_pvpi_adr_radar,
)
from src.surveillance.disease_x import detect_disease_x_novelty
from src.surveillance.ihip_export import (
    build_signed_ihip_idsp_alert,
    export_ihip_idsp_csv,
    export_ihip_idsp_xml,
    render_idsp_html_bulletin,
    scan_payload_for_pii,
    verify_ihip_idsp_alert,
)
from src.surveillance.prio3_vdaf import (
    HelperServer,
    LeaderServer,
    prio3_aggregate_submissions,
    prio3_client_encode,
    split_submission_shares,
)
from src.surveillance.psi_dedup import (
    _G,
    _N,
    ec_add,
    ec_mul,
    hash_to_p256_point,
    prove_dleq,
    run_ecdh_oprf_psi_ca,
    trilingual_salted_key,
    verify_dleq,
)


def _post_json(url: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Lazy-import hygiene
# ---------------------------------------------------------------------------


def test_surveillance_modules_lazy_import_heavy_deps() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; "
        "import src.surveillance.prio3_vdaf, src.surveillance.aberration, "
        "src.surveillance.psi_dedup, src.surveillance.amr_pvpi, "
        "src.surveillance.disease_x, src.surveillance.ihip_export; "
        "loaded = [m for m in ('scipy', 'sklearn', 'numpy') if m in sys.modules]; "
        "print(','.join(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Eager heavy imports detected: {proc.stdout!r}"


# ---------------------------------------------------------------------------
# F53: Prio3 VDAF (12-bit default, overflow rejection, 2-server HTTP)
# ---------------------------------------------------------------------------


def test_f53_prio3_default_12bit_and_overflow_rejection() -> None:
    sig = inspect.signature(prio3_client_encode)
    assert sig.parameters["bits_per_bucket"].default == 12

    # Max 12-bit bucket value (4095) succeeds and aggregates exactly
    s1 = prio3_client_encode("H1", [4095, 2048, 0])
    s2 = prio3_client_encode("H2", [1, 100, 4095])
    assert s1.bits_per_bucket == 12
    agg = prio3_aggregate_submissions([s1, s2])
    assert agg["poisoning_attempts_caught"] == 0
    assert agg["aggregate_counts"] == [4096, 2148, 4095]

    # Overflow, negative, bool, float strictly rejected with ValueError
    for bad_counts, bits in (
        ([4096], 12),
        ([-1], 12),
        ([256], 8),
        ([True], 12),
        ([12.5], 12),
    ):
        with pytest.raises(ValueError):
            prio3_client_encode("Bad_Hosp", bad_counts, bits_per_bucket=bits)  # type: ignore[list-item]

    with pytest.raises(ValueError):
        prio3_client_encode("Bad_Bits", [1], bits_per_bucket=True)  # type: ignore[arg-type]


def test_f53_prio3_two_server_http_aggregation_and_byzantine_rejection() -> None:
    with HelperServer() as helper, LeaderServer(helper.url) as leader:
        assert helper.url != leader.url
        subs = [
            prio3_client_encode("KMC_Mysuru", [300, 120, 45]),
            prio3_client_encode("KGMU_Lucknow", [150, 80, 15]),
            prio3_client_encode("Rogue_Node", [1, 1, 1], malicious_poison_value=999999),
        ]
        for sub in subs:
            l_share, h_share = split_submission_shares(sub)
            sc_h, _ = _post_json(f"{helper.url}/helper/submit-share", h_share)
            sc_l, _ = _post_json(f"{leader.url}/leader/submit-share", l_share)
            assert sc_h == 200 and sc_l == 200

        # Malformed share rejected with HTTP 400
        bad_sc, bad_resp = _post_json(f"{helper.url}/helper/submit-share", {"hospital_id": "X"})
        assert bad_sc == 400 and bad_resp["ok"] is False

        # Share missing on helper is rejected cleanly by leader
        only_leader_sub = prio3_client_encode("Orphan_Leader", [5, 5, 5])
        orphan_l, _ = split_submission_shares(only_leader_sub)
        sc_ol, _ = _post_json(f"{leader.url}/leader/submit-share", orphan_l)
        assert sc_ol == 200

        code, agg = _post_json(f"{leader.url}/leader/aggregate", {})
        assert code == 200
        assert agg["protocol"] == "IETF-Prio3-VDAF+FLP-SNIP (2-Server HTTP JSON)"
        assert set(agg["accepted_hospitals"]) == {"KMC_Mysuru", "KGMU_Lucknow"}
        assert set(agg["rejected_hospitals"]) == {"Rogue_Node", "Orphan_Leader"}
        assert agg["poisoning_attempts_caught"] == 2
        assert agg["aggregate_counts"] == [450, 200, 60]


# ---------------------------------------------------------------------------
# F54: Aberration (norm.ppf, Haversine km, quasi-Poisson IRLS, DP + bank)
# ---------------------------------------------------------------------------


def test_f54_aberration_norm_ppf_haversine_irls_and_dp_bank(tmp_path: Path) -> None:
    from scipy.stats import norm

    # 1. Exact scipy.stats.norm.ppf & accurate fallback
    for p in (0.90, 0.95, 0.99, 0.995, 0.999):
        exact = float(norm.ppf(p))
        assert abs(_norm_ppf_fallback(p) - exact) < 1e-6

    # 2. Haversine km sanity (Mysuru-Mandya ~37 km, Mysuru-Lucknow ~1670 km)
    d_mm = haversine_km(12.2958, 76.6394, 12.5218, 76.8951)
    d_ml = haversine_km(12.2958, 76.6394, 26.8467, 80.9462)
    assert 35.0 < d_mm < 42.0
    assert 1600.0 < d_ml < 1750.0
    assert haversine_km(12.0, 76.0, 12.0, 76.0) == 0.0

    # 3. Flexible Farrington uses quasi-Poisson IRLS + exact norm.ppf
    weeks = [(i % 52) + 1 for i in range(30)]
    seasonal = [12.0 + 6.0 * np.sin(2.0 * np.pi * w / 52.0) for w in weeks]
    seasonal[-1] = 68.0
    farr = run_flexible_farrington_monsoon(seasonal, week_of_year=weeks, alpha=0.01)
    assert farr["irls_method"] == "quasi_poisson_fisher_scoring"
    assert farr["irls_converged"] is True
    assert farr["z_crit_source"] == "scipy.stats.norm.ppf"
    assert farr["z_crit"] == pytest.approx(float(norm.ppf(0.99)), abs=1e-5)
    assert farr["outbreak_alert"] is True

    # Numerical stability on all-zero and constant series
    farr_zero = run_flexible_farrington_monsoon([0.0] * 16)
    assert farr_zero["outbreak_alert"] is False
    assert np.isfinite(farr_zero["upper_threshold"]) and np.isfinite(farr_zero["overdispersion_phi"])
    farr_const = run_flexible_farrington_monsoon([5.0] * 16)
    assert farr_const["outbreak_alert"] is False
    assert np.isfinite(farr_const["upper_threshold"])

    # 4. DP + EpsilonBank debit across EARS, CUSUM, Farrington, Kulldorff
    bank = EpsilonBank(tmp_path / "aberration_bank.sqlite")
    try:
        bank.register_cohort("ABERR-C1", epsilon_ceiling=2.0, delta_ceiling=1e-3)
        daily = [5.0] * 15 + [30.0, 35.0, 42.0]

        ears = run_dp_ears_c1_c2_c3(daily, dp_epsilon=0.5, seed=11, epsilon_bank=bank, cohort_id="ABERR-C1")
        assert ears["dp_debited"] is True

        cusum = run_cusum_detector(daily, dp_epsilon=0.5, seed=11, epsilon_bank=bank, cohort_id="ABERR-C1")
        assert cusum["dp_debited"] is True and cusum["outbreak_detected"] is True

        farr_dp = run_flexible_farrington_monsoon(
            seasonal, week_of_year=weeks, dp_epsilon=0.5, seed=11, epsilon_bank=bank, cohort_id="ABERR-C1"
        )
        assert farr_dp["dp_debited"] is True

        coords = {
            "Mysuru": (12.2958, 76.6394),
            "Mandya": (12.5218, 76.8951),
            "Lucknow": (26.8467, 80.9462),
            "Hardoi": (27.3949, 80.1310),
        }
        pops = {d: 1_000_000.0 for d in coords}
        counts = {
            "Mysuru": [3, 4, 3, 4, 3, 28, 35],
            "Mandya": [3, 3, 4, 3, 4, 24, 30],
            "Lucknow": [3, 4, 3, 4, 3, 4, 3],
            "Hardoi": [3, 3, 4, 3, 3, 3, 4],
        }
        st = run_spacetime_scan_statistic(
            coords, counts, pops, monte_carlo_reps=49, seed=7,
            dp_epsilon=0.5, dp_seed=11, epsilon_bank=bank, cohort_id="ABERR-C1",
        )
        assert st["distance_metric"] == "haversine_km"
        assert st["dp_debited"] is True
        assert st["cluster_alert"] is True
        assert 0.0 <= st["cluster_radius_km"] < 100.0

        # Budget is now 2.0/2.0 spent -> next DP query MUST fail with PrivacyBudgetExhaustedError
        with pytest.raises(PrivacyBudgetExhaustedError):
            run_cusum_detector(daily, dp_epsilon=0.25, seed=11, epsilon_bank=bank, cohort_id="ABERR-C1")
    finally:
        bank.close()


# ---------------------------------------------------------------------------
# F55: Constant-time Jacobian ec_mul, no hardcoded salt, Chaum-Pedersen DLEQ
# ---------------------------------------------------------------------------


def test_f55_psi_constant_time_mul_no_hardcoded_salt_and_dleq(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Source file has ZERO hardcoded salt literal
    psi_src = (Path(__file__).resolve().parents[1] / "src" / "surveillance" / "psi_dedup.py").read_text(encoding="utf-8")
    assert "oathward-psi-salt-v1" not in psi_src

    # 2. Constant-time Jacobian ec_mul algebraic correctness
    assert ec_mul(0, _G) is None
    assert ec_mul(_N, _G) is None
    assert ec_mul(1, _G) == _G
    assert ec_mul(2, _G) == ec_add(_G, _G)
    k1 = 0x123456789ABCDEF0123456789ABCDEF0
    k2 = 0x0FEDCBA987654321FEDCBA9876543210
    assert ec_mul((k1 * k2) % _N, _G) == ec_mul(k1, ec_mul(k2, _G))

    # 3. Salt resolution: env key vs ephemeral CSPRNG vs explicit caller salt
    rec = {"name": "Basavaraj Gowda", "sex": "M", "dob": "1980-04-10"}
    monkeypatch.delenv("OATHWARD_MASTER_KEY", raising=False)
    monkeypatch.delenv("RAKSHA_SECRET", raising=False)
    assert trilingual_salted_key(rec) != trilingual_salted_key(rec)

    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-secret-wave5")
    assert trilingual_salted_key(rec) == trilingual_salted_key(rec)
    res_env = run_ecdh_oprf_psi_ca([rec], [{"name": "ಬಸವರಾಜು ಗೌಡ", "sex": "M", "dob": "1980-04-10"}])
    assert res_env["salt_source"] == "env:OATHWARD_MASTER_KEY"
    assert res_env["duplicate_referrals_detected"] == 1
    assert res_env["dleq_verified"] is True
    assert res_env["dleq_proofs_verified"] == 1

    res_caller = run_ecdh_oprf_psi_ca([rec], [rec], network_salt=b"caller-session-salt-32bytes!!")
    assert res_caller["salt_source"] == "caller"

    # 4. Chaum-Pedersen DLEQ valid + tampered rejections
    k_b = 0xA1B2C3D4E5F60718293A4B5C6D7E8F90
    k_fake = 0x0102030405060708090A0B0C0D0E0F11
    y_b = ec_mul(k_b, _G)
    y_fake = ec_mul(k_fake, _G)
    b_pt = hash_to_p256_point(b"blinded-patient-point")
    z_pt = ec_mul(k_b, b_pt)
    z_fake = ec_mul(k_fake, b_pt)
    assert z_pt is not None and z_fake is not None and y_b is not None and y_fake is not None

    proof = prove_dleq(k_b, b_pt, z_pt, context=b"ctx-1")
    assert verify_dleq(proof, y_b, b_pt, z_pt, context=b"ctx-1") is True
    assert verify_dleq(proof, y_fake, b_pt, z_pt, context=b"ctx-1") is False  # tampered key Y
    assert verify_dleq(proof, y_b, b_pt, z_fake, context=b"ctx-1") is False  # tampered Z
    assert verify_dleq(proof, y_b, b_pt, z_pt, context=b"ctx-2") is False    # wrong context
    assert verify_dleq(proof, None, b_pt, z_pt, context=b"ctx-1") is False   # infinity key
    assert verify_dleq(proof, (1, 2), b_pt, z_pt, context=b"ctx-1") is False  # off-curve key

    tampered = dict(proof)
    tampered["response"] = f"{(int(proof['response'], 16) + 1) % _N:064x}"
    assert verify_dleq(tampered, y_b, b_pt, z_pt, context=b"ctx-1") is False


# ---------------------------------------------------------------------------
# F56: AMR AWaRe thresholds + PvPI DP, Haldane flag, WHO-UMC IC / IC025
# ---------------------------------------------------------------------------


def test_f56_amr_aware_and_pvpi_dp_haldane_bcpnn(tmp_path: Path) -> None:
    assert classify_aware_group("Meropenem") == ("Reserve", 15.0)
    assert classify_aware_group("Ceftriaxone") == ("Watch", 30.0)
    assert classify_aware_group("Amoxicillin") == ("Access", 40.0)

    bank = EpsilonBank(tmp_path / "amr_pvpi_bank.sqlite")
    try:
        bank.register_cohort("AMR-PVPI", epsilon_ceiling=2.0, delta_ceiling=1e-3)
        # 20% resistance triggers alert for Reserve (15%), NOT for Access (40%)
        amr = run_federated_amr_radar(
            {
                "H1": [
                    {"pathogen": "K.pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 20, "tested_isolates": 100},
                    {"pathogen": "E.coli", "antibiotic": "Amoxicillin", "resistant_isolates": 20, "tested_isolates": 100},
                ]
            },
            dp_epsilon=1.0,
            seed=42,
            epsilon_bank=bank,
            cohort_id="AMR-PVPI",
        )
        assert amr["dp_debited"] is True
        by_abx = {r["antibiotic"]: r for r in amr["antibiogram_summary"]}
        assert by_abx["Meropenem"]["aware_group"] == "Reserve"
        assert by_abx["Meropenem"]["icmr_stewardship_alert"] is True
        assert by_abx["Amoxicillin"]["aware_group"] == "Access"
        assert by_abx["Amoxicillin"]["icmr_stewardship_alert"] is False

        # PvPI: zero cell triggers Haldane-Anscombe flag + strong signal has IC025 > 0
        pvpi = run_federated_pvpi_adr_radar(
            [
                {"drug": "Drug-X-Beta", "adverse_event": "Severe Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800},
                {"drug": "Rare-Drug", "adverse_event": "Stevens-Johnson", "a": 6, "b": 80, "c": 0, "d": 1000},
                {"drug": "Paracetamol", "adverse_event": "Mild Nausea", "a": 8, "b": 900, "c": 40, "d": 3500},
            ]
        )
        assert pvpi["haldane_corrected_count"] == 1
        s_map = {s["drug"]: s for s in pvpi["signals"]}
        assert s_map["Drug-X-Beta"]["haldane_corrected"] is False
        assert s_map["Drug-X-Beta"]["ic"] > 0.0 and s_map["Drug-X-Beta"]["ic025"] > 0.0
        assert s_map["Drug-X-Beta"]["bcpnn_signal"] is True
        assert s_map["Rare-Drug"]["haldane_corrected"] is True
        assert s_map["Paracetamol"]["bcpnn_signal"] is False

        # PvPI DP + EpsilonBank debit
        pvpi_dp = run_federated_pvpi_adr_radar(
            [{"drug": "Drug-X-Beta", "adverse_event": "Severe Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800}],
            dp_epsilon=1.0,
            seed=99,
            epsilon_bank=bank,
            cohort_id="AMR-PVPI",
        )
        assert pvpi_dp["dp_applied"] is True and pvpi_dp["dp_debited"] is True

        # Exhausted bank blocks further queries
        with pytest.raises(PrivacyBudgetExhaustedError):
            run_federated_pvpi_adr_radar(
                [{"drug": "Drug-X-Beta", "adverse_event": "Severe Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800}],
                dp_epsilon=0.5,
                epsilon_bank=bank,
                cohort_id="AMR-PVPI",
            )
    finally:
        bank.close()


# ---------------------------------------------------------------------------
# F57: Disease X (StandardScaler, LedoitWolf, Gaussian DP, >=2-day persistence)
# ---------------------------------------------------------------------------


def test_f57_disease_x_scaler_ledoit_wolf_dp_and_persistence(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # High-dimensional / small-n regime (n=20 < d=25) where naive covariance is singular!
    hist_hd = rng.normal(loc=1.0, scale=0.3, size=(20, 25))
    hist_hd[:, 0] = 5.0  # constant zero-variance column stability check
    normal_hd = np.full(25, 1.0)
    normal_hd[0] = 5.0
    novel_vec = np.full(25, 1.0)
    novel_vec[0] = 5.0
    novel_vec[1:15] = 6.0
    res_hd = detect_disease_x_novelty(
        hist_hd,
        {"H_A": novel_vec, "H_B": novel_vec + 0.1, "H_NORM": normal_hd},
        min_concordant_hospitals=2,
    )
    assert res_hd["feature_scaling"] == "StandardScaler"
    assert res_hd["covariance_estimator"] == "LedoitWolf"
    assert 0.0 < res_hd["ledoit_wolf_shrinkage"] <= 1.0
    assert res_hd["disease_x_alert"] is True
    assert set(res_hd["anomalous_hospitals"]) == {"H_A", "H_B"}

    # >= 2-day consecutive persistence guard suppresses single-day noise spike!
    hist = rng.normal(loc=[10.0, 4.0, 2.0, 0.3, 0.2, 0.5], scale=[1.5, 0.8, 0.6, 0.2, 0.15, 0.25], size=(60, 6))
    normal_day = np.array([10.1, 4.0, 2.0, 0.3, 0.2, 0.5])
    spike_day = np.array([15.0, 12.0, 9.5, 8.2, 6.5, 9.0])

    single_spike = detect_disease_x_novelty(
        hist,
        {
            "H1": np.vstack([normal_day, normal_day, spike_day]),
            "H2": np.vstack([normal_day, normal_day, spike_day]),
        },
        min_persistence_days=2,
    )
    assert single_spike["disease_x_alert"] is False
    assert single_spike["persistence_check_mode"] == "consecutive_trailing_2d"
    assert all(r["consecutive_anomalous_days"] == 1 for r in single_spike["hospital_scores"])

    persistent = detect_disease_x_novelty(
        hist,
        {
            "H1": np.vstack([normal_day, spike_day, spike_day]),
            "H2": np.vstack([normal_day, spike_day, spike_day]),
        },
        min_persistence_days=2,
    )
    assert persistent["disease_x_alert"] is True
    assert all(r["consecutive_anomalous_days"] == 2 for r in persistent["hospital_scores"])

    # Gaussian DP + EpsilonBank debit
    bank = EpsilonBank(tmp_path / "dx_bank.sqlite")
    try:
        bank.register_cohort("DX-1", epsilon_ceiling=2.0, delta_ceiling=1e-3)
        res_dp = detect_disease_x_novelty(
            hist,
            {"H1": spike_day, "H2": spike_day},
            dp_epsilon=1.5,
            dp_delta=1e-5,
            dp_seed=7,
            epsilon_bank=bank,
            cohort_id="DX-1",
        )
        assert res_dp["dp_applied"] is True
        assert res_dp["dp_debited"] is True
        assert res_dp["dp_sigma"] > 0.0
        with pytest.raises(PrivacyBudgetExhaustedError):
            detect_disease_x_novelty(
                hist,
                {"H1": spike_day},
                dp_epsilon=1.0,
                dp_delta=1e-5,
                epsilon_bank=bank,
                cohort_id="DX-1",
            )
    finally:
        bank.close()


# ---------------------------------------------------------------------------
# F58: IHIP/IDSP dynamic PII scan, CSV/XML, WORM, XSS-safe EN/HI/KN HTML
# ---------------------------------------------------------------------------


def test_f58_ihip_dynamic_pii_csv_xml_worm_and_html_bulletin(tmp_path: Path) -> None:
    # 1. PII scanner detects Aadhaar, ABHA, Indian mobile, email, PAN
    assert scan_payload_for_pii({"note": "Aadhaar 2345 6789 0123"})["finding_types"] == ["aadhaar"]
    assert scan_payload_for_pii({"note": "ABHA 12-3456-7890-1234"})["finding_types"] == ["abha_number"]
    assert scan_payload_for_pii({"note": "ramesh.k@abdm"})["finding_types"] == ["abha_address"]
    assert scan_payload_for_pii({"note": "call +91 9845012345"})["finding_types"] == ["indian_mobile"]
    assert scan_payload_for_pii({"note": "mail doc@hospital.org"})["finding_types"] == ["email"]
    assert scan_payload_for_pii({"note": "PAN ABCDE1234F"})["finding_types"] == ["pan"]
    assert scan_payload_for_pii({"alert_id": "IHIP-IDSP-A1B2C3D4E5F6", "ts": "2026-12-27T22:33:35+05:30"})["clean"] is True

    # 2. Injected phone flips zero_raw_patient_pii to False (NEVER hardcoded True!)
    leaked = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10="A90 Dengue",
        dp_case_count=42.0,
        baseline_expected=12.0,
        aberration_summary={"contact_note": "9845012345"},
    )
    assert leaked["payload"]["privacy_attestation"]["zero_raw_patient_pii"] is False
    assert leaked["payload"]["privacy_attestation"]["pii_scan_passed"] is False
    assert "indian_mobile" in leaked["payload"]["privacy_attestation"]["pii_finding_types"]
    v_leaked = verify_ihip_idsp_alert(leaked)
    assert v_leaked["verified"] is True
    assert v_leaked["pii_scan_clean"] is False

    with pytest.raises(ValueError, match="PII detected"):
        build_signed_ihip_idsp_alert(
            state="Karnataka",
            district="Mysuru",
            syndrome_or_icd10="A90 Dengue",
            dp_case_count=42.0,
            baseline_expected=12.0,
            aberration_summary={"phone": "9845012345"},
            strict_pii_reject=True,
        )

    # 3. Clean alert with dynamic protocol flags + WORM ledger hook
    ledger = PQWormAuditLedger(node_id="TEST-DSU", db_path=tmp_path / "worm.sqlite", state_dir=tmp_path)
    unattested = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10="A90",
        dp_case_count=30.0,
        baseline_expected=10.0,
        aberration_summary={"ears_c2_alert": True},
    )
    pa_u = unattested["payload"]["privacy_attestation"]
    assert pa_u["zero_raw_patient_pii"] is True
    assert pa_u["vdaf_verified"] is False
    assert pa_u["dleq_verified"] is False
    assert pa_u["dp_applied"] is False
    assert pa_u["aggregation_protocol"] == "UNATTESTED_AGGREGATE"

    alert = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10='=SUM(A1) <script>alert("xss")</script> A90 Dengue',
        dp_case_count=64.2,
        baseline_expected=14.5,
        aberration_summary={"ears_c2_alert": True, "dp_epsilon": 1.5},
        form_type="P",
        vdaf_verified=True,
        dleq_verified=True,
        worm_ledger=ledger,
    )
    pa = alert["payload"]["privacy_attestation"]
    assert pa["zero_raw_patient_pii"] is True
    assert pa["vdaf_verified"] is True and pa["dleq_verified"] is True and pa["dp_applied"] is True
    assert alert["worm_entry_hash"] and alert["worm_seq"] == 1
    assert ledger.verify_integrity()["verified"] is True

    # 4. CSV exporter (formula-injection neutralized) & XML exporter (IDSP S/P/L structure)
    csv_text = export_ihip_idsp_csv(alert, form_type="L")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["form_type"] == "L"
    assert rows[0]["syndrome_or_icd10"].startswith("'=SUM(A1)")

    xml_text = export_ihip_idsp_xml(alert, form_type="S")
    root = ET.fromstring(xml_text)
    assert root.tag == "IDSPOutbreakAlert"
    assert root.attrib["formType"] == "S"
    assert root.findtext("./ReportingUnit/District") == "Mysuru"
    assert root.findtext("./PrivacyAttestation/VDAFVerified") == "true"

    # 5. Printable, self-contained, XSS-escaped EN/HI/KN HTML bulletins with zero external URLs
    for lang, expected_marker in (
        ("en", "District Outbreak Surveillance Bulletin"),
        ("hi", "जिला प्रकोप निगरानी बुलेटिन"),
        ("kn", "ಜಿಲ್ಲಾ ಸಾಂಕ್ರಾಮಿಕ ನಿಗಾ ಬುಲೆಟಿನ್"),
    ):
        html_doc = render_idsp_html_bulletin(alert, lang=lang, include_qr=True)
        assert expected_marker in html_doc
        assert "<script>" not in html_doc
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
        assert "http://" not in html_doc and "https://" not in html_doc
        assert ("data:image/png;base64," in html_doc) or ("<svg " in html_doc)
        assert "@media print" in html_doc

    with pytest.raises(ValueError):
        render_idsp_html_bulletin(alert, lang="fr")


# ---------------------------------------------------------------------------
# Review regression tests (round isolation, TOCTOU, DP budget guards, PII int/formats, QR, 2-process HTTP)
# ---------------------------------------------------------------------------


def test_f53_prio3_repeat_round_isolation_and_two_os_processes() -> None:
    # 1. Repeated /leader/aggregate after share mutation (honest -> poisoned) must NOT leak stale helper state
    with HelperServer() as helper, LeaderServer(helper.url) as leader:
        s1 = prio3_client_encode("H1", [100, 200])
        s2 = prio3_client_encode("H2", [50, 25])
        for s in (s1, s2):
            ls, hs = split_submission_shares(s)
            assert _post_json(f"{helper.url}/helper/submit-share", hs)[0] == 200
            assert _post_json(f"{leader.url}/leader/submit-share", ls)[0] == 200

        code1, agg1 = _post_json(f"{leader.url}/leader/aggregate", {})
        assert code1 == 200 and agg1["aggregate_counts"] == [150, 225]
        assert len(leader._shares) == 0

        # Round 2 without re-submitting MUST NOT re-aggregate Round 1 shares
        code_empty, agg_empty = _post_json(f"{leader.url}/leader/aggregate", {})
        assert code_empty == 200
        assert agg_empty["accepted_hospitals"] == []
        assert agg_empty["rejected_hospitals"] == []
        assert agg_empty["aggregate_counts"] == []

        # Re-submitting only poisoned H2 must NOT silently pull stale H1 from Round 1
        s2_bad = prio3_client_encode("H2", [50, 25], malicious_poison_value=99999)
        ls_bad, hs_bad = split_submission_shares(s2_bad)
        assert _post_json(f"{helper.url}/helper/submit-share", hs_bad)[0] == 200
        assert _post_json(f"{leader.url}/leader/submit-share", ls_bad)[0] == 200

        code2, agg2 = _post_json(f"{leader.url}/leader/aggregate", {})
        assert code2 == 200
        assert agg2["accepted_hospitals"] == []
        assert agg2["rejected_hospitals"] == ["H2"]
        assert agg2["aggregate_counts"] == [0, 0]
        assert len(leader._shares) == 0
        assert len(helper._pending_verifications) == 0
        assert len(helper._rounds) == 0

        # Fresh round with BOTH H1 (re-submitted honest) and H2 (poisoned) returns H1 only
        s1_r3 = prio3_client_encode("H1", [100, 200])
        ls1_r3, hs1_r3 = split_submission_shares(s1_r3)
        assert _post_json(f"{helper.url}/helper/submit-share", hs1_r3)[0] == 200
        assert _post_json(f"{leader.url}/leader/submit-share", ls1_r3)[0] == 200
        assert _post_json(f"{helper.url}/helper/submit-share", hs_bad)[0] == 200
        assert _post_json(f"{leader.url}/leader/submit-share", ls_bad)[0] == 200

        code3, agg3 = _post_json(f"{leader.url}/leader/aggregate", {})
        assert code3 == 200
        assert agg3["accepted_hospitals"] == ["H1"]
        assert agg3["rejected_hospitals"] == ["H2"]
        assert agg3["aggregate_counts"] == [100, 200]
        assert len(leader._shares) == 0
        assert len(helper._pending_verifications) == 0
        assert len(helper._rounds) == 0

        # Malformed blind tuple in direct SNIP verify does not crash
        bad_sub = prio3_client_encode("BadBlind", [1, 2])
        bad_sub.leader_blind = (1,)  # type: ignore[assignment]
        assert prio3_aggregate_submissions([bad_sub])["rejected_hospitals"] == ["BadBlind"]

    # 2. True 2-OS-process HelperServer + LeaderServer HTTP JSON aggregation
    repo_root = str(Path(__file__).resolve().parents[1])
    helper_proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            (
                "import time; from src.surveillance.prio3_vdaf import HelperServer; "
                "h = HelperServer().start(); print(h.url, flush=True); "
                "import sys; sys.stdin.readline(); h.stop()"
            ),
        ],
        cwd=repo_root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    leader_proc = None
    try:
        assert helper_proc.stdout is not None
        helper_url = helper_proc.stdout.readline().strip()
        assert helper_url.startswith("http://127.0.0.1:")

        leader_proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                (
                    f"from src.surveillance.prio3_vdaf import LeaderServer; "
                    f"l = LeaderServer({helper_url!r}).start(); print(l.url, flush=True); "
                    f"import sys; sys.stdin.readline(); l.stop()"
                ),
            ],
            cwd=repo_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert leader_proc.stdout is not None
        leader_url = leader_proc.stdout.readline().strip()
        assert leader_url.startswith("http://127.0.0.1:")

        for sub in (
            prio3_client_encode("Proc_H1", [1000, 200]),
            prio3_client_encode("Proc_H2", [3095, 50]),
            prio3_client_encode("Proc_Rogue", [1, 1], malicious_poison_value=123456),
        ):
            ls, hs = split_submission_shares(sub)
            assert _post_json(f"{helper_url}/helper/submit-share", hs)[0] == 200
            assert _post_json(f"{leader_url}/leader/submit-share", ls)[0] == 200

        code, agg = _post_json(f"{leader_url}/leader/aggregate", {})
        assert code == 200
        assert set(agg["accepted_hospitals"]) == {"Proc_H1", "Proc_H2"}
        assert agg["rejected_hospitals"] == ["Proc_Rogue"]
        assert agg["aggregate_counts"] == [4095, 250]
    finally:
        for proc in (leader_proc, helper_proc):
            if proc is not None:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.write("\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5)
                finally:
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None and not pipe.closed:
                            pipe.close()


def test_f53_prio3_snip_bypass_cross_round_replay_and_duplicate_hospital() -> None:
    # 1. Duplicate hospital_id in prio3_aggregate_submissions cannot double-count
    assert prio3_aggregate_submissions([])["duplicate_hospitals_rejected"] == []
    h1_a = prio3_client_encode("H1", [120, 40])
    h1_b = prio3_client_encode("H1", [120, 40])
    h1_ws = prio3_client_encode(" H1 ", [500, 500])
    h2 = prio3_client_encode("H2", [30, 10])
    agg = prio3_aggregate_submissions([h1_a, h1_b, h1_ws, h2])
    assert agg["accepted_hospitals"] == ["H1", "H2"]
    assert agg["duplicate_hospitals_rejected"] == ["H1", " H1 "]
    assert agg["aggregate_counts"] == [150, 50]
    assert agg["poisoning_attempts_caught"] == 2
    assert all(
        v["action"] == "REJECTED_DUPLICATE_HOSPITAL"
        for v in agg["verifications"]
        if v["hospital_id"] in {"H1", " H1 "} and not v["snip_valid"]
    )

    # First poisoned then honest for same hospital_id is also blocked from retrying
    h_bad = prio3_client_encode("RetryNode", [1, 1], malicious_poison_value=99999)
    h_good = prio3_client_encode("RetryNode", [10, 10])
    agg_retry = prio3_aggregate_submissions([h_bad, h_good])
    assert agg_retry["accepted_hospitals"] == []
    assert agg_retry["duplicate_hospitals_rejected"] == ["RetryNode"]
    assert agg_retry["aggregate_counts"] == [0, 0]

    # 2. HelperServer rejects omitted/empty/unknown/unverified verify_id AND cross-round verify_id replay
    with HelperServer() as helper:
        sub = prio3_client_encode("H_Secure", [75, 25])
        _, h_share = split_submission_shares(sub)
        assert _post_json(f"{helper.url}/helper/submit-share", h_share)[0] == 200

        # Omitted / empty / whitespace / unknown verify_id rejected (NO fallback to srv._shares)
        for bad_payload in (
            {"hospital_id": "H_Secure", "round_id": "round-1"},
            {"hospital_id": "H_Secure", "verify_id": "", "round_id": "round-1"},
            {"hospital_id": "H_Secure", "verify_id": "   ", "round_id": "round-1"},
        ):
            sc, resp = _post_json(f"{helper.url}/helper/accept-and-accumulate", bad_payload)
            assert sc == 400 and resp["ok"] is False

        sc_unk, resp_unk = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": "nonexistent", "round_id": "round-1"},
        )
        assert sc_unk == 403 and resp_unk["ok"] is False

        # Start verification in round-1
        m = sub.n_buckets * sub.bits_per_bucket
        sc_init, init_resp = _post_json(
            f"{helper.url}/helper/verify-init",
            {
                "hospital_id": "H_Secure",
                "challenge_r": 2 * m + 7,
                "round_id": "round-1",
                "beaver_share": {"a1": 11, "b1": 13, "c1": 17},
            },
        )
        assert sc_init == 200 and init_resp["ok"] is True
        vid = init_resp["verify_id"]

        # Unverified verify_id (before /helper/verify-finish) rejected with 403
        sc_unv, resp_unv = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid, "round_id": "round-1"},
        )
        assert sc_unv == 403 and resp_unv["ok"] is False

        # Finish verification in round-1
        sc_fin, fin_resp = _post_json(
            f"{helper.url}/helper/verify-finish",
            {"verify_id": vid, "d": 19, "e": 23},
        )
        assert sc_fin == 200 and fin_resp["ok"] is True

        # Cross-round replay (explicit round-2 or omitted round_id) rejected with 409!
        sc_replay, resp_replay = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid, "round_id": "round-2"},
        )
        assert sc_replay == 409 and resp_replay["ok"] is False
        sc_replay_def, resp_replay_def = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid},
        )
        assert sc_replay_def == 409 and resp_replay_def["ok"] is False

        # Matching round-1 succeeds once; second replay is rejected with 403
        sc_ok, resp_ok = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid, "round_id": "round-1"},
        )
        assert sc_ok == 200 and resp_ok["ok"] is True
        sc_dup, resp_dup = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid, "round_id": "round-1"},
        )
        assert sc_dup == 403 and resp_dup["ok"] is False

        # Verify nothing leaked into round-2
        sc_f2, resp_f2 = _post_json(f"{helper.url}/helper/finalize", {"round_id": "round-2"})
        assert sc_f2 == 200 and resp_f2["accepted_count"] == 0 and resp_f2["helper_sum_shares"] == []

        # Default round consistency: verify-init without round_id matches finalize/accept without round_id
        sc_init_d, init_d = _post_json(
            f"{helper.url}/helper/verify-init",
            {
                "hospital_id": "H_Secure",
                "challenge_r": 2 * m + 9,
                "beaver_share": {"a1": 11, "b1": 13, "c1": 17},
            },
        )
        assert sc_init_d == 200
        vid_d = init_d["verify_id"]
        assert _post_json(f"{helper.url}/helper/verify-finish", {"verify_id": vid_d, "d": 5, "e": 7})[0] == 200
        assert (
            _post_json(
                f"{helper.url}/helper/accept-and-accumulate",
                {"hospital_id": "H_Secure", "verify_id": vid_d, "round_id": "other"},
            )[0]
            == 409
        )
        # Non-string round_id MUST be rejected with 400 (cannot silently match __default__)
        assert (
            _post_json(
                f"{helper.url}/helper/verify-init",
                {
                    "hospital_id": "H_Secure",
                    "challenge_r": 2 * m + 11,
                    "round_id": 12345,
                    "beaver_share": {"a1": 11, "b1": 13, "c1": 17},
                },
            )[0]
            == 400
        )
        assert (
            _post_json(
                f"{helper.url}/helper/accept-and-accumulate",
                {"hospital_id": "H_Secure", "verify_id": vid_d, "round_id": 12345},
            )[0]
            == 400
        )
        assert _post_json(f"{helper.url}/helper/finalize", {"round_id": 12345})[0] == 400
        # Concurrent replay of the same verify_id succeeds at most once (1x 200, rest 403)
        import concurrent.futures

        def _replay_accept(_: int) -> int:
            return _post_json(
                f"{helper.url}/helper/accept-and-accumulate",
                {"hospital_id": "H_Secure", "verify_id": vid_d},
            )[0]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            replay_codes = sorted(ex.map(_replay_accept, range(8)))
        assert replay_codes == [200] + [403] * 7

        # Fresh verify_id for the same hospital in the same round MUST be rejected with 409
        sc_init_dup, init_dup = _post_json(
            f"{helper.url}/helper/verify-init",
            {
                "hospital_id": "H_Secure",
                "challenge_r": 2 * m + 13,
                "beaver_share": {"a1": 11, "b1": 13, "c1": 17},
            },
        )
        assert sc_init_dup == 200
        vid_dup = init_dup["verify_id"]
        assert _post_json(f"{helper.url}/helper/verify-finish", {"verify_id": vid_dup, "d": 5, "e": 7})[0] == 200
        sc_dup_same_round, resp_dup_same_round = _post_json(
            f"{helper.url}/helper/accept-and-accumulate",
            {"hospital_id": "H_Secure", "verify_id": vid_dup},
        )
        assert sc_dup_same_round == 409 and resp_dup_same_round["ok"] is False

        sc_fin_def, resp_fin_def = _post_json(f"{helper.url}/helper/finalize", {})
        assert sc_fin_def == 200 and resp_fin_def["accepted_count"] == 1
        assert len(helper._pending_verifications) == 0

    # 3. Whitespace-padded duplicate hospital_id in 2-server HTTP flow cannot double-count
    with HelperServer() as helper, LeaderServer(helper.url) as leader:
        s_a = prio3_client_encode("H1", [100, 200])
        s_b = prio3_client_encode(" H1 ", [100, 200])
        for s in (s_a, s_b):
            ls, hs = split_submission_shares(s)
            assert _post_json(f"{helper.url}/helper/submit-share", hs)[0] == 200
            assert _post_json(f"{leader.url}/leader/submit-share", ls)[0] == 200
        sc_ws, agg_ws = _post_json(f"{leader.url}/leader/aggregate", {})
        assert sc_ws == 200
        assert agg_ws["accepted_hospitals"] == ["H1"]
        assert agg_ws["aggregate_counts"] == [100, 200]


def test_f54_f56_f57_invalid_inputs_do_not_burn_dp_budget_and_edge_cases(tmp_path: Path) -> None:
    bank = EpsilonBank(tmp_path / "guard_bank.sqlite")
    try:
        bank.register_cohort("GUARD-C1", epsilon_ceiling=0.5, delta_ceiling=1e-3)

        # Too-short / empty calls must return error/empty WITHOUT debiting EpsilonBank
        assert "error" in run_dp_ears_c1_c2_c3([1, 2, 3], dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1")
        assert "error" in run_cusum_detector([], dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1")
        assert "error" in run_flexible_farrington_monsoon([1] * 5, dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1")
        assert "error" in run_spacetime_scan_statistic(
            {"A": (12.0, 76.0)}, {"A": []}, {"A": 1000.0},
            dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1",
        )
        assert run_federated_amr_radar({}, dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1")["dp_debited"] is False
        assert run_federated_pvpi_adr_radar([], dp_epsilon=0.5, epsilon_bank=bank, cohort_id="GUARD-C1")["dp_debited"] is False

        # Word-boundary AWaRe matching avoids false substring hits
        assert classify_aware_group("nonmeropenem")[0] == "Unclassified"

        # Invalid Disease X vector shape must NOT debit EpsilonBank
        rng = np.random.default_rng(7)
        hist = rng.normal(loc=1.0, scale=0.3, size=(20, 6))
        hist[:, 0] = 5.0  # constant zero-variance baseline column
        with pytest.raises(ValueError):
            detect_disease_x_novelty(
                hist, {"BAD": np.array([1.0, 2.0])},
                dp_epsilon=0.5, dp_delta=1e-5, epsilon_bank=bank, cohort_id="GUARD-C1",
            )

        # Full 0.5 budget must still be available (proves zero budget leaked above!)
        normal = np.array([5.01, 1.0, 1.0, 1.0, 1.0, 1.0])
        res = detect_disease_x_novelty(
            hist, {"NORM": normal},
            dp_epsilon=0.5, dp_delta=1e-5, dp_sensitivity=0.01, dp_seed=11,
            epsilon_bank=bank, cohort_id="GUARD-C1",
        )
        assert res["dp_debited"] is True
        # Constant baseline column + tiny perturbation + DP noise must NOT explode Mahalanobis by 1000x
        assert res["hospital_scores"][0]["mahalanobis_distance"] < 4.2
        assert res["disease_x_alert"] is False

        # Without DP, a tiny 0.01 shift on constant col stays ~0.01, while a real +5.0 shift triggers > 4.2
        res_clean = detect_disease_x_novelty(
            hist,
            {
                "TINY_SHIFT": np.array([5.01, 1.0, 1.0, 1.0, 1.0, 1.0]),
                "REAL_SPIKE": np.array([10.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            },
        )
        by_h = {r["hospital_id"]: r["mahalanobis_distance"] for r in res_clean["hospital_scores"]}
        assert by_h["TINY_SHIFT"] < 1.0
        assert by_h["REAL_SPIKE"] >= 4.2
    finally:
        bank.close()


def test_f55_psi_reuses_zk_proofs_ec_mul_and_rejects_bad_inputs() -> None:
    psi_src = (Path(__file__).resolve().parents[1] / "src" / "surveillance" / "psi_dedup.py").read_text(encoding="utf-8")
    assert "ec_mul as _zk_ec_mul" in psi_src
    assert "_jac_double(" not in psi_src
    with pytest.raises(ValueError):
        ec_mul(True, _G)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ec_mul(5, (1, 2))


def test_f58_pii_int_and_spaced_mobile_csv_whitespace_and_qr_decodable() -> None:
    import base64
    import re
    import cv2

    # Integer phone & Aadhaar and spaced/hyphenated Indian mobile numbers MUST be caught!
    assert "indian_mobile" in scan_payload_for_pii({"phone": 9845012345})["finding_types"]
    assert "aadhaar" in scan_payload_for_pii({"aadhaar": 234567890123})["finding_types"]
    assert "indian_mobile" in scan_payload_for_pii({"note": "tel 98450 12345"})["finding_types"]
    assert "indian_mobile" in scan_payload_for_pii({"note": "tel +91-98450-12345"})["finding_types"]
    assert "abha_address" in scan_payload_for_pii({"note": "patient@ndhm"})["finding_types"]

    leaked_int = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10="A90",
        dp_case_count=10.0,
        baseline_expected=5.0,
        aberration_summary={"phone": 9845012345},
    )
    assert leaked_int["payload"]["privacy_attestation"]["zero_raw_patient_pii"] is False
    assert verify_ihip_idsp_alert(leaked_int)["pii_scan_clean"] is False

    # Leading-whitespace CSV formula injection neutralized
    ws_formula = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10=" =SUM(A1)",
        dp_case_count=10.0,
        baseline_expected=5.0,
        aberration_summary={"ok": True},
    )
    csv_rows = list(csv.DictReader(io.StringIO(export_ihip_idsp_csv(ws_formula))))
    assert csv_rows[0]["syndrome_or_icd10"].startswith("' =SUM(A1)")

    # Verify embedded PQ QR PNG is actually scannable by OpenCV
    html_doc = render_idsp_html_bulletin(ws_formula, lang="en", include_qr=True)
    m = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html_doc)
    assert m is not None
    img = cv2.imdecode(np.frombuffer(base64.b64decode(m.group(1)), np.uint8), cv2.IMREAD_COLOR)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert decoded, "Embedded QR PNG failed OpenCV decoding"
    parsed = json.loads(decoded)
    assert parsed["alert_id"] == ws_formula["payload"]["alert_id"]
    assert parsed["verified"] is True
