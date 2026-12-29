"""Sprint 6 comprehensive tests: Real ECDH-OPRF PSI-CA (NIST P-256) trilingual referral dedup,
Real IETF Prio3 VDAF + SNIPs defeating rogue Byzantine hospital poisoning,
DP EARS C1/C2/C3 + CUSUM + Flexible Farrington Indian Monsoon + Kulldorff Space-Time Scan,
'Disease X' Unsupervised Zero-Day Novelty Radar, Federated AMR & PvPI ADR Radar (Add-on #4),
and Hybrid PQ-Signed Zero-PII IHIP/IDSP Outbreak Alert Export.
"""
from __future__ import annotations

import numpy as np

from src.surveillance.aberration import (
    run_cusum_detector,
    run_dp_ears_c1_c2_c3,
    run_flexible_farrington_monsoon,
    run_spacetime_scan_statistic,
)
from src.surveillance.amr_pvpi import run_federated_amr_radar, run_federated_pvpi_adr_radar
from src.surveillance.disease_x import detect_disease_x_novelty
from src.surveillance.ihip_export import build_signed_ihip_idsp_alert, verify_ihip_idsp_alert
from src.surveillance.prio3_vdaf import prio3_aggregate_submissions, prio3_client_encode
from src.surveillance.psi_dedup import run_ecdh_oprf_psi_ca


def test_ecdh_oprf_psi_ca_trilingual_en_hi_kn_dedup() -> None:
    hosp_a = [
        {"name": "Basavaraj Gowda", "sex": "M", "dob": "1980-04-10"},
        {"name": "रमेश कुमार", "sex": "M", "dob": "1975-08-22"},
        {"name": "Anita Verma", "sex": "F", "dob": "1992-01-15"},
    ]
    hosp_b = [
        # Same patient 1 in Kannada script!
        {"name": "ಬಸವರಾಜು ಗೌಡ", "sex": "M", "dob": "1980-04-10"},
        # Same patient 2 in English!
        {"name": "Ramesh Kumar", "sex": "M", "dob": "1975-08-22"},
        # Distinct patient 4
        {"name": "Kavitha Shetty", "sex": "F", "dob": "1988-09-03"},
    ]
    res = run_ecdh_oprf_psi_ca(hosp_a, hosp_b)
    assert res["duplicate_referrals_detected"] == 2
    assert res["deduplicated_unique_patients"] == 4
    assert res["zero_raw_phi_exchanged"] is True


def test_prio3_vdaf_snips_catches_byzantine_hospital_poisoning() -> None:
    sub_kmc = prio3_client_encode("KMC_Mysuru", [14, 6, 3])
    sub_kgmu = prio3_client_encode("KGMU_Lucknow", [11, 8, 2])
    sub_victoria = prio3_client_encode("Victoria_BLR", [7, 5, 4])
    sub_rogue = prio3_client_encode("Compromised_Node", [1, 1, 1], malicious_poison_value=500000)

    agg = prio3_aggregate_submissions([sub_kmc, sub_kgmu, sub_victoria, sub_rogue])
    assert agg["poisoning_attempts_caught"] == 1
    assert agg["rejected_hospitals"] == ["Compromised_Node"]
    assert set(agg["accepted_hospitals"]) == {"KMC_Mysuru", "KGMU_Lucknow", "Victoria_BLR"}
    # Exact sum of the 3 honest hospitals only: [14+11+7, 6+8+5, 3+2+4] = [32, 19, 9]
    assert agg["aggregate_counts"] == [32, 19, 9]


def test_epidemiological_aberration_suite_ears_cusum_farrington_spacetime() -> None:
    # 15 baseline days (~5 cases/day) followed by sudden Dengue outbreak spike (28, 36, 44)
    daily = [4, 5, 6, 5, 4, 5, 6, 5, 4, 6, 5, 5, 6, 4, 5, 28, 36, 44]
    ears = run_dp_ears_c1_c2_c3(daily, dp_epsilon=1.5, seed=7)
    assert ears["c1_alert"] is True and ears["c2_alert"] is True and ears["c3_alert"] is True

    cusum = run_cusum_detector(daily, baseline_days=14, h_threshold=4.5)
    assert cusum["outbreak_detected"] is True
    assert cusum["first_alert_day_index"] == 15

    # 30 weeks of seasonal monsoon dengue counts + sudden surge in week 30
    weeks = [(i % 52) + 1 for i in range(30)]
    seasonal = [12.0 + 6.0 * np.sin(2.0 * np.pi * w / 52.0) for w in weeks]
    seasonal[-1] = 68.0
    farr = run_flexible_farrington_monsoon(seasonal, week_of_year=weeks)
    assert farr["outbreak_alert"] is True
    assert farr["exceedance_score"] > 1.5

    # Kulldorff Space-Time Scan: Mysuru + Mandya sudden surge in last 2 days
    coords = {
        "Mysuru": (12.2958, 76.6394),
        "Mandya": (12.5218, 76.8951),
        "Lucknow": (26.8467, 80.9462),
        "Hardoi": (27.3949, 80.1310),
        "Udupi": (13.3409, 74.7421),
    }
    pops = {d: 1_000_000.0 for d in coords}
    counts = {
        "Mysuru": [3, 4, 3, 4, 3, 25, 34],
        "Mandya": [3, 3, 4, 3, 4, 21, 30],
        "Lucknow": [3, 4, 3, 4, 3, 4, 3],
        "Hardoi": [3, 3, 4, 3, 3, 3, 4],
        "Udupi": [3, 4, 3, 3, 4, 3, 3],
    }
    st = run_spacetime_scan_statistic(coords, counts, pops, monte_carlo_reps=99, seed=7)
    assert st["cluster_alert"] is True
    assert "Mysuru" in st["most_likely_cluster_districts"]
    assert st["monte_carlo_p_value"] <= 0.05


def test_disease_x_radar_amr_pvpi_and_signed_ihip_idsp_export() -> None:
    # 1. Disease X Unsupervised Novelty Radar
    rng = np.random.default_rng(42)
    # 60 historical endemic days across 6 syndromic dimensions (low hemorrhagic/encephalitis)
    hist = rng.normal(loc=[10.0, 4.0, 2.0, 0.3, 0.2, 0.5], scale=[1.5, 0.8, 0.6, 0.2, 0.15, 0.25], size=(60, 6))
    current = {
        "KMC_Mysuru": np.array([15.0, 12.0, 9.5, 8.2, 6.5, 9.0]),  # Novel hemorrhagic-encephalitis cluster!
        "Mandya_DHH": np.array([14.0, 11.5, 8.8, 7.6, 5.9, 8.4]),  # Concordant novel cluster!
        "KGMU_Lucknow": np.array([10.2, 4.1, 2.1, 0.3, 0.2, 0.5]),  # Normal endemic baseline
    }
    dx_res = detect_disease_x_novelty(
        hist,
        current,
        symptom_names=["fever", "resp_distress", "thrombocytopenia", "hemorrhagic_rash", "encephalitis", "unmapped_pathogen"],
    )
    assert dx_res["disease_x_alert"] is True
    assert set(dx_res["anomalous_hospitals"]) == {"KMC_Mysuru", "Mandya_DHH"}

    # 2. Federated AMR & PvPI Pharmacovigilance Radar (Add-on #4)
    amr = run_federated_amr_radar(
        {
            "KMC_Mysuru": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 28, "tested_isolates": 50}],
            "Victoria_BLR": [{"pathogen": "Klebsiella pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 32, "tested_isolates": 55}],
        },
        dp_epsilon=1.5,
        seed=2026,
    )
    assert amr["amr_alerts_count"] == 1
    assert amr["antibiogram_summary"][0]["icmr_stewardship_alert"] is True

    pvpi = run_federated_pvpi_adr_radar(
        [
            {"drug": "Drug-X-Beta", "adverse_event": "Severe Hepatotoxicity", "a": 24, "b": 120, "c": 15, "d": 1800},
            {"drug": "Paracetamol", "adverse_event": "Mild Nausea", "a": 8, "b": 900, "c": 40, "d": 3500},
        ]
    )
    assert pvpi["adr_signals_detected"] == 1
    assert pvpi["signals"][0]["pvpi_signal_detected"] is True

    # 3. Signed IHIP / IDSP Zero-PII District Alert (ML-DSA-65 + Ed25519)
    alert = build_signed_ihip_idsp_alert(
        state="Karnataka",
        district="Mysuru",
        syndrome_or_icd10="A90 (Dengue) + Disease-X Watch",
        dp_case_count=64.2,
        baseline_expected=14.5,
        aberration_summary={"disease_x_alert": True, "ears_c2_alert": True},
        hospitals_contributing=3,
    )
    v = verify_ihip_idsp_alert(alert)
    assert v["verified"] is True
    assert v["mldsa65_verified"] is True
    assert v["ed25519_verified"] is True
