"""Federated Antimicrobial Resistance (AMR) & Pharmacovigilance (PvPI) Radar (Add-on #4).

1. Federated AMR Antibiogram Radar:
   - Aggregates DP-protected hospital-level resistant vs tested isolate counts for WHO/ICMR
     priority Indian pathogens (Carbapenem-resistant Klebsiella, MRSA, ESBL E. coli, MDR-TB).
   - Enforces ICMR AWaRe (Access / Watch / Reserve) stewardship resistance thresholds:
       Reserve: 15%, Watch: 30%, Access: 40% (configurable fallback for unclassified agents).
   - Supports optional EpsilonBank debit before releasing noisy aggregates.
2. Federated PvPI (Pharmacovigilance Programme of India) ADR Disproportionality Radar:
   - Computes standard WHO-UMC / PvPI 2x2 contingency Reporting Odds Ratio (ROR), 95% CI,
     Proportional Reporting Ratio (PRR), AND WHO-UMC BCPNN Bayesian Information Component
     (IC, IC025 lower 95% credibility bound, IC975 upper bound).
   - Supports optional Laplace DP noise + EpsilonBank debit on 2x2 contingency counts
     (parallel composition across the 4 disjoint contingency cells: L1 sensitivity = 1).
   - Explicitly flags rows where Haldane-Anscombe (+0.5) continuity correction was applied
     (`haldane_corrected: True`).
"""
from __future__ import annotations

import math
import re
import secrets
from typing import Any

# ICMR / WHO AWaRe Stewardship Classification & Resistance Alert Thresholds (%)
AWARE_THRESHOLDS_PCT: dict[str, float] = {
    "Reserve": 15.0,
    "Watch": 30.0,
    "Access": 40.0,
}

_AWARE_MAP: dict[str, str] = {
    # Reserve (last-resort antimicrobials — strictest ICMR stewardship threshold)
    "meropenem": "Reserve",
    "imipenem": "Reserve",
    "ertapenem": "Reserve",
    "doripenem": "Reserve",
    "colistin": "Reserve",
    "polymyxin b": "Reserve",
    "polymyxin": "Reserve",
    "tigecycline": "Reserve",
    "linezolid": "Reserve",
    "daptomycin": "Reserve",
    "ceftazidime-avibactam": "Reserve",
    "ceftolozane-tazobactam": "Reserve",
    "aztreonam-avibactam": "Reserve",
    # Watch (higher resistance potential)
    "ceftriaxone": "Watch",
    "cefotaxime": "Watch",
    "ceftazidime": "Watch",
    "cefepime": "Watch",
    "piperacillin-tazobactam": "Watch",
    "ciprofloxacin": "Watch",
    "levofloxacin": "Watch",
    "moxifloxacin": "Watch",
    "vancomycin": "Watch",
    "azithromycin": "Watch",
    "clarithromycin": "Watch",
    # Access (first-line narrow-spectrum)
    "amoxicillin": "Access",
    "ampicillin": "Access",
    "amoxicillin-clavulanate": "Access",
    "cefazolin": "Access",
    "cephalexin": "Access",
    "gentamicin": "Access",
    "amikacin": "Access",
    "doxycycline": "Access",
    "cotrimoxazole": "Access",
    "tmp-smx": "Access",
    "nitrofurantoin": "Access",
    "metronidazole": "Access",
    "clindamycin": "Access",
}


def _validate_dp_epsilon(dp_epsilon: float | None, *, allow_none: bool = False) -> float | None:
    if dp_epsilon is None:
        if allow_none:
            return None
        raise ValueError("dp_epsilon must be finite and strictly positive.")
    if isinstance(dp_epsilon, bool) or not (
        isinstance(dp_epsilon, (int, float)) and math.isfinite(dp_epsilon) and dp_epsilon > 0.0
    ):
        raise ValueError("dp_epsilon must be finite and strictly positive.")
    return float(dp_epsilon)


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an integer or None.")


def classify_aware_group(antibiotic: str, fallback_threshold_pct: float = 40.0) -> tuple[str, float]:
    """Classify an antibiotic into ICMR/WHO AWaRe category and return its stewardship alert threshold (%)."""
    norm = " ".join(str(antibiotic or "").strip().lower().replace("_", "-").split())
    if norm in _AWARE_MAP:
        grp = _AWARE_MAP[norm]
        return grp, AWARE_THRESHOLDS_PCT[grp]
    # Check longest matching key with word boundaries for combination names (e.g. "Meropenem (IV)")
    for key in sorted(_AWARE_MAP.keys(), key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(key)}(?![a-z])", norm):
            grp = _AWARE_MAP[key]
            return grp, AWARE_THRESHOLDS_PCT[grp]
    return "Unclassified", float(fallback_threshold_pct)


def run_federated_amr_radar(
    hospital_antibiograms: dict[str, list[dict[str, Any]]],
    *,
    dp_epsilon: float = 1.0,
    alert_resistance_pct: float = 40.0,
    use_aware_thresholds: bool = True,
    seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_amr",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """Aggregate DP-protected AMR resistance rates across multiple hospitals with ICMR AWaRe thresholds."""
    import numpy as np  # noqa: PLC0415

    eps_f = _validate_dp_epsilon(dp_epsilon, allow_none=False)
    assert eps_f is not None
    _validate_seed(seed)

    dp_debited = False
    if hospital_antibiograms and epsilon_bank is not None:
        epsilon_bank.debit(cohort_id, researcher_id, "federated_amr_radar", eps_f, delta_cost=0.0)
        dp_debited = True

    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    agg: dict[tuple[str, str], list[float]] = {}  # (pathogen, antibiotic) -> [resistant, tested]

    for _hosp, rows in hospital_antibiograms.items():
        for r in rows:
            key = (str(r["pathogen"]), str(r["antibiotic"]))
            # Disjoint partition (resistant, susceptible) has exact L1 sensitivity = 1 per isolate,
            # so independent Laplace(0, 1/eps) on each satisfies exact eps-DP by parallel composition
            # while guaranteeing 0 <= res_noisy <= tot_noisy by post-processing.
            raw_res = max(0.0, float(r["resistant_isolates"]))
            raw_tot = max(raw_res, float(r["tested_isolates"]))
            raw_susc = max(0.0, raw_tot - raw_res)
            res_noisy = max(0.0, raw_res + float(rng.laplace(0.0, 1.0 / eps_f)))
            susc_noisy = max(0.0, raw_susc + float(rng.laplace(0.0, 1.0 / eps_f)))
            tot_noisy = res_noisy + susc_noisy
            bucket = agg.setdefault(key, [0.0, 0.0])
            bucket[0] += res_noisy
            bucket[1] += tot_noisy

    signals: list[dict[str, Any]] = []
    alerts = 0
    for (pathogen, abx), (res_sum, tot_sum) in sorted(agg.items()):
        rate_pct = (res_sum / max(1.0, tot_sum)) * 100.0
        aware_group, aware_thr = classify_aware_group(abx, fallback_threshold_pct=alert_resistance_pct)
        effective_thr = (
            aware_thr if (use_aware_thresholds and aware_group != "Unclassified") else float(alert_resistance_pct)
        )
        is_alert = bool(rate_pct >= effective_thr and tot_sum >= 10.0)
        if is_alert:
            alerts += 1
        signals.append(
            {
                "pathogen": pathogen,
                "antibiotic": abx,
                "aware_group": aware_group,
                "aware_threshold_pct": round(effective_thr, 2),
                "dp_resistant_isolates": round(res_sum, 1),
                "dp_tested_isolates": round(tot_sum, 1),
                "resistance_rate_pct": round(rate_pct, 2),
                "icmr_stewardship_alert": is_alert,
            }
        )

    return {
        "module": "OathWard-Federated-AMR-Radar",
        "hospitals_pooled": len(hospital_antibiograms),
        "dp_epsilon": eps_f,
        "dp_debited": dp_debited,
        "aware_thresholds_applied": bool(use_aware_thresholds),
        "amr_alerts_count": alerts,
        "antibiogram_summary": signals,
        "zero_patient_pii_exchanged": True,
    }


def _compute_bcpnn_ic(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """Compute WHO-UMC BCPNN Bayesian Information Component (IC, IC025, IC975) per Norén et al. (2013)."""
    n_tot = a + b + c + d
    if n_tot <= 0.0:
        return 0.0, 0.0, 0.0
    expected = ((a + b) * (a + c)) / n_tot
    a_adj = a + 0.5
    e_adj = expected + 0.5
    ic = math.log2(a_adj / e_adj)
    # WHO-UMC credibility interval approximations (Norén et al. 2013)
    ic025 = ic - 3.3 * (a_adj ** -0.5) - 2.0 * (a_adj ** -1.5)
    ic975 = ic + 2.4 * (a_adj ** -0.5) - 0.5 * (a_adj ** -1.5)
    return ic, ic025, ic975


def run_federated_pvpi_adr_radar(
    drug_event_table: list[dict[str, Any]],
    *,
    dp_epsilon: float | None = None,
    seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_pvpi",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """Compute PvPI ADR disproportionality (ROR, 95% CI, PRR, WHO-UMC IC/IC025) over 2x2 counts.

    Each row supplies pooled counts:
      a = count(drug AND adr)
      b = count(drug AND other_adrs)
      c = count(other_drugs AND adr)
      d = count(other_drugs AND other_adrs)

    When `dp_epsilon` is provided, independent Laplace(0, 1/eps) noise is added to the 4 disjoint
    contingency cells (exact eps-DP by parallel composition), with optional `epsilon_bank` debit
    enforced BEFORE noise generation/release. Haldane-Anscombe (+0.5) continuity correction is
    applied and explicitly flagged (`haldane_corrected: True`) whenever any cell is zero.
    """
    eps_f = _validate_dp_epsilon(dp_epsilon, allow_none=True)
    _validate_seed(seed)

    dp_debited = False
    rng = None
    if eps_f is not None and drug_event_table:
        import numpy as np  # noqa: PLC0415

        if epsilon_bank is not None:
            epsilon_bank.debit(cohort_id, researcher_id, "federated_pvpi_adr_radar", eps_f, delta_cost=0.0)
            dp_debited = True
        rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))

    results: list[dict[str, Any]] = []
    signals_detected = 0
    haldane_count = 0

    for row in drug_event_table:
        raw_a = max(0.0, float(row["a"]))
        raw_b = max(0.0, float(row["b"]))
        raw_c = max(0.0, float(row["c"]))
        raw_d = max(0.0, float(row["d"]))

        if eps_f is not None and rng is not None:
            a_obs = max(0.0, raw_a + float(rng.laplace(0.0, 1.0 / eps_f)))
            b_obs = max(0.0, raw_b + float(rng.laplace(0.0, 1.0 / eps_f)))
            c_obs = max(0.0, raw_c + float(rng.laplace(0.0, 1.0 / eps_f)))
            d_obs = max(0.0, raw_d + float(rng.laplace(0.0, 1.0 / eps_f)))
        else:
            a_obs, b_obs, c_obs, d_obs = raw_a, raw_b, raw_c, raw_d

        # Standard Haldane-Anscombe continuity correction (+0.5 to ALL 4 cells if any cell is 0)
        haldane_applied = bool(a_obs == 0.0 or b_obs == 0.0 or c_obs == 0.0 or d_obs == 0.0)
        if haldane_applied:
            haldane_count += 1
            a = a_obs + 0.5
            b = b_obs + 0.5
            c = c_obs + 0.5
            d = d_obs + 0.5
        else:
            a, b, c, d = a_obs, b_obs, c_obs, d_obs

        ror = (a * d) / (b * c)
        se_log_ror = math.sqrt((1.0 / a) + (1.0 / b) + (1.0 / c) + (1.0 / d))
        ror_ci_lo = math.exp(math.log(ror) - 1.96 * se_log_ror)
        ror_ci_hi = math.exp(math.log(ror) + 1.96 * se_log_ror)
        prr = (a / (a + b)) / (c / (c + d))

        # WHO-UMC BCPNN Information Component (computed on observed non-Haldane counts; internal +0.5 prior)
        ic, ic025, ic975 = _compute_bcpnn_ic(a_obs, b_obs, c_obs, d_obs)
        bcpnn_signal = bool(ic025 > 0.0)

        signal_flag = bool(a_obs >= 3.0 and ror_ci_lo > 1.0 and prr >= 2.0)
        if signal_flag:
            signals_detected += 1

        results.append(
            {
                "drug": str(row["drug"]),
                "adverse_event": str(row["adverse_event"]),
                "cases_a": int(round(a_obs)) if eps_f is None else round(a_obs, 2),
                "ror": round(ror, 3),
                "ror_95ci_low": round(ror_ci_lo, 3),
                "ror_95ci_high": round(ror_ci_hi, 3),
                "prr": round(prr, 3),
                "ic": round(ic, 3),
                "ic025": round(ic025, 3),
                "ic975": round(ic975, 3),
                "bcpnn_signal": bcpnn_signal,
                "haldane_corrected": haldane_applied,
                "pvpi_signal_detected": signal_flag,
            }
        )

    return {
        "module": "OathWard-Federated-PvPI-Pharmacovigilance-Radar",
        "pairs_evaluated": len(results),
        "adr_signals_detected": signals_detected,
        "haldane_corrected_count": haldane_count,
        "dp_applied": eps_f is not None,
        "dp_epsilon": eps_f,
        "dp_debited": dp_debited,
        "signals": results,
        "zero_patient_pii_exchanged": True,
    }
