"""Differentially Private Epidemiological Aberration Engine (Layer 5 — Pillar #2):
  - CDC EARS C1, C2, C3 syndromic surveillance algorithms with DP-calibrated noise
  - Normal / Poisson CUSUM outbreak detector (with optional DP noise + EpsilonBank debit)
  - Flexible Farrington algorithm with Indian monsoon seasonality Fourier harmonics
    (June–September Southwest Monsoon + Oct–Dec Northeast Monsoon peaks), genuine
    quasi-Poisson IRLS (Fisher scoring log-link GLM), exact norm.ppf critical values,
    and optional DP noise + EpsilonBank debit
  - Kulldorff Space-Time Scan Statistic (exact Haversine km spatial district circles x
    temporal windows via Poisson Log-Likelihood Ratio LLR + Monte Carlo p-value + optional DP)
"""
from __future__ import annotations

import math
import secrets
from typing import Any

_EARTH_RADIUS_KM = 6371.0088


def _validate_dp_epsilon(dp_epsilon: float | None) -> float | None:
    if dp_epsilon is None:
        return None
    if isinstance(dp_epsilon, bool) or not (
        isinstance(dp_epsilon, (int, float)) and math.isfinite(dp_epsilon) and dp_epsilon > 0.0
    ):
        raise ValueError("dp_epsilon must be finite and strictly positive (or None).")
    return float(dp_epsilon)


def _validate_seed(seed: int | None) -> None:
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an integer or None.")


def _norm_ppf_fallback(p: float) -> float:
    """Acklam's rational approximation for the standard normal inverse CDF (fallback if scipy missing)."""
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def _norm_ppf(p: float) -> tuple[float, str]:
    """Compute exact inverse normal CDF via lazy-imported scipy.stats.norm.ppf (with honest fallback)."""
    if not (0.0 < p < 1.0) or not math.isfinite(p):
        raise ValueError(f"Probability p must be strictly in (0, 1) (got {p!r}).")
    try:
        from scipy.stats import norm  # noqa: PLC0415

        return float(norm.ppf(p)), "scipy.stats.norm.ppf"
    except ImportError:
        return _norm_ppf_fallback(p), "fallback_acklam_approx"


def _apply_laplace_dp(
    arr: Any,
    dp_epsilon: float | None,
    seed: int | None,
    epsilon_bank: Any | None,
    cohort_id: str,
    researcher_id: str,
    query_description: str,
) -> tuple[Any, bool]:
    """Validate epsilon, optionally debit EpsilonBank BEFORE release, and add Laplace(0, 1/eps) noise."""
    import numpy as np  # noqa: PLC0415

    eps = _validate_dp_epsilon(dp_epsilon)
    _validate_seed(seed)
    if eps is None:
        return np.asarray(arr, dtype=np.float64).copy(), False

    debited = False
    if epsilon_bank is not None:
        epsilon_bank.debit(cohort_id, researcher_id, query_description, eps, delta_cost=0.0)
        debited = True

    raw = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    noisy = np.maximum(0.0, raw + rng.laplace(0.0, 1.0 / eps, size=raw.shape))
    return noisy, debited


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute exact great-circle Haversine distance in kilometers between two (lat, lon) coordinates."""
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    d_phi = math.radians(float(lat2) - float(lat1))
    d_lam = math.radians(float(lon2) - float(lon1))
    sin_dp = math.sin(d_phi * 0.5)
    sin_dl = math.sin(d_lam * 0.5)
    a = sin_dp * sin_dp + math.cos(phi1) * math.cos(phi2) * sin_dl * sin_dl
    a = min(1.0, max(0.0, a))
    return 2.0 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def run_dp_ears_c1_c2_c3(
    daily_counts: list[float],
    *,
    dp_epsilon: float | None = 1.0,
    z_threshold: float = 3.0,
    seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_ears",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """Run CDC EARS C1, C2, and C3 outbreak aberration detectors (optionally with Laplace DP noise)."""
    import numpy as np  # noqa: PLC0415

    if len(daily_counts) < 10:
        return {"error": "At least 10 daily observations required for EARS C1/C2/C3."}

    series, dp_debited = _apply_laplace_dp(
        daily_counts,
        dp_epsilon,
        seed,
        epsilon_bank,
        cohort_id,
        researcher_id,
        "ears_c1_c2_c3",
    )

    n = series.size

    # C1 baseline: days [t-7 .. t-1]; C2 baseline: days [t-9 .. t-3] (2-day guard band)
    c1_scores: list[float] = []
    c2_scores: list[float] = []
    c3_scores: list[float] = []

    for t in range(9, n):
        w1 = series[t - 7 : t]
        mu1 = float(np.mean(w1))
        sd1 = max(0.5, float(np.std(w1, ddof=1)))
        c1 = (series[t] - mu1) / sd1

        w2 = series[t - 9 : t - 2]
        mu2 = float(np.mean(w2))
        sd2 = max(0.5, float(np.std(w2, ddof=1)))
        c2 = (series[t] - mu2) / sd2

        c1_scores.append(round(c1, 3))
        c2_scores.append(round(c2, 3))
        # C3 is sum of max(0, C2 - 1) over last 3 days [t-2, t-1, t]
        recent_c2 = c2_scores[-3:]
        c3 = sum(max(0.0, z - 1.0) for z in recent_c2)
        c3_scores.append(round(c3, 3))

    return {
        "dp_epsilon": dp_epsilon,
        "dp_debited": dp_debited,
        "z_threshold": z_threshold,
        "latest_c1": c1_scores[-1],
        "latest_c2": c2_scores[-1],
        "latest_c3": c3_scores[-1],
        "peak_recent_c1": max(c1_scores[-3:]),
        "c1_alert": bool(max(c1_scores[-3:]) >= z_threshold),
        "c2_alert": bool(c2_scores[-1] >= z_threshold or max(c2_scores[-3:]) >= z_threshold),
        "c3_alert": bool(c3_scores[-1] >= 2.0),
        "c1_series": c1_scores,
        "c2_series": c2_scores,
        "c3_series": c3_scores,
    }


def run_cusum_detector(
    daily_counts: list[float],
    baseline_days: int = 14,
    k_slack: float = 0.5,
    h_threshold: float = 4.5,
    *,
    dp_epsilon: float | None = None,
    seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_cusum",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """One-sided standardized upper CUSUM outbreak detector with optional Laplace DP + EpsilonBank debit."""
    import numpy as np  # noqa: PLC0415

    if not daily_counts:
        return {"error": "daily_counts must be non-empty."}

    arr, dp_debited = _apply_laplace_dp(
        daily_counts,
        dp_epsilon,
        seed,
        epsilon_bank,
        cohort_id,
        researcher_id,
        "cusum_outbreak_detector",
    )

    b = min(max(5, baseline_days), max(5, arr.size - 1)) if arr.size > 5 else arr.size
    mu0 = float(np.mean(arr[:b]))
    sd0 = max(1.0, float(np.std(arr[:b], ddof=1))) if b > 1 else 1.0

    s_vals: list[float] = []
    s = 0.0
    first_alert_day: int | None = None
    for idx, x in enumerate(arr):
        z = (float(x) - mu0) / sd0
        s = max(0.0, s + z - k_slack)
        s_vals.append(round(s, 3))
        if s >= h_threshold and first_alert_day is None and idx >= b:
            first_alert_day = idx

    return {
        "dp_epsilon": dp_epsilon,
        "dp_debited": dp_debited,
        "baseline_mean": round(mu0, 3),
        "baseline_std": round(sd0, 3),
        "h_threshold": h_threshold,
        "max_cusum": round(max(s_vals), 3),
        "latest_cusum": s_vals[-1],
        "first_alert_day_index": first_alert_day,
        "outbreak_detected": first_alert_day is not None or s_vals[-1] >= h_threshold,
    }


def _fit_quasi_poisson_irls(
    X: Any,
    y: Any,
    sample_weights: Any,
    *,
    max_iter: int = 25,
    tol: float = 1e-6,
    ridge: float = 1e-4,
) -> tuple[Any, int, bool]:
    """Fit a weighted quasi-Poisson log-link GLM via Fisher-scoring IRLS with stability guards."""
    import numpy as np  # noqa: PLC0415

    n, p = X.shape
    y_safe = np.maximum(0.0, np.asarray(y, dtype=np.float64))
    w_prior = np.maximum(1e-6, np.asarray(sample_weights, dtype=np.float64))

    # Numerical stability guard for all-zero series
    if float(np.sum(y_safe)) <= 0.0:
        beta = np.zeros(p, dtype=np.float64)
        beta[0] = math.log(0.5)
        return beta, 1, True

    # Initialize intercept at log(mean(y) + 0.5) for reliable convergence
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = math.log(max(0.5, float(np.mean(y_safe))))
    reg = np.eye(p, dtype=np.float64) * ridge
    reg[0, 0] = 1e-8  # minimal regularization on intercept

    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        eta = np.clip(X @ beta, -10.0, 20.0)
        mu = np.maximum(1e-6, np.exp(eta))
        # Fisher-scoring IRLS working weights and adjusted dependent variable for log-link Poisson
        w_work = w_prior * mu
        z_work = eta + (y_safe - mu) / mu

        # Weighted normal equations: (X^T W X + ridge) beta = X^T W z
        Xw = X * w_work[:, None]
        lhs = Xw.T @ X + reg
        rhs = Xw.T @ z_work
        try:
            beta_new = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        if not np.all(np.isfinite(beta_new)):
            break
        delta = float(np.max(np.abs(beta_new - beta)))
        beta = beta_new
        if delta < tol:
            converged = True
            break

    return beta, iters, converged


def run_flexible_farrington_monsoon(
    weekly_counts: list[float],
    week_of_year: list[int] | None = None,
    alpha: float = 0.01,
    *,
    dp_epsilon: float | None = None,
    seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_farrington",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """Flexible Farrington outbreak detector with Indian Monsoon Fourier seasonality & quasi-Poisson IRLS.

    Models log(E[Y_t]) = b0 + b1*t + b2*sin(2*pi*w/52) + b3*cos(2*pi*w/52) + b4*sin(4*pi*w/52) + b5*cos(4*pi*w/52)
    via Fisher-scoring quasi-Poisson IRLS with Anscombe-residual downweighting of past outbreak spikes,
    then tests the latest week against the upper prediction bound U = mu_hat + z_alpha * sqrt(phi * mu_hat).
    """
    import numpy as np  # noqa: PLC0415

    if isinstance(alpha, bool) or not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and 0.0 < alpha < 0.5):
        raise ValueError("alpha must be strictly between 0 and 0.5.")

    if len(weekly_counts) < 12:
        return {"error": "At least 12 weekly counts required for Flexible Farrington."}

    y, dp_debited = _apply_laplace_dp(
        weekly_counts,
        dp_epsilon,
        seed,
        epsilon_bank,
        cohort_id,
        researcher_id,
        "flexible_farrington_monsoon",
    )
    n = y.size

    weeks = np.asarray(
        week_of_year if week_of_year is not None else [(i % 52) + 1 for i in range(n)],
        dtype=np.float64,
    )
    t = np.arange(n, dtype=np.float64) / max(1.0, float(n))
    X = np.column_stack(
        [
            np.ones(n),
            t,
            np.sin(2.0 * np.pi * weeks / 52.0),
            np.cos(2.0 * np.pi * weeks / 52.0),
            np.sin(4.0 * np.pi * weeks / 52.0),
            np.cos(4.0 * np.pi * weeks / 52.0),
        ]
    )

    # Fit on history [0 .. n-2], evaluate latest week n-1
    X_hist, y_hist = X[:-1], y[:-1]

    # Guard constant or all-zero baseline series cleanly
    is_constant = bool(np.allclose(y_hist, y_hist[0], atol=1e-9))
    if is_constant and float(y_hist[0]) <= 0.0:
        beta = np.zeros(X.shape[1], dtype=np.float64)
        beta[0] = math.log(0.5)
        total_iters = 1
        converged = True
        expected_hist = np.full(len(y_hist), 0.5, dtype=np.float64)
        phi = 1.0
    elif is_constant:
        beta = np.zeros(X.shape[1], dtype=np.float64)
        beta[0] = math.log(max(0.5, float(y_hist[0])))
        total_iters = 1
        converged = True
        expected_hist = np.full(len(y_hist), max(0.5, float(y_hist[0])), dtype=np.float64)
        phi = 1.0
    else:
        # Pass 1: quasi-Poisson IRLS fit on history
        w_vec = np.ones(len(y_hist), dtype=np.float64)
        beta, it1, conv1 = _fit_quasi_poisson_irls(X_hist, y_hist, w_vec)

        # Anscombe residual downweighting of historical positive outbreak spikes (> 2.0)
        mu1 = np.maximum(0.5, np.exp(np.clip(X_hist @ beta, -10.0, 20.0)))
        anscombe_num = 1.5 * (np.power(np.maximum(0.0, y_hist), 2.0 / 3.0) - np.power(mu1, 2.0 / 3.0))
        anscombe_den = np.maximum(1e-6, np.power(mu1, 1.0 / 6.0))
        anscombe_res = anscombe_num / anscombe_den
        # Robust MAD scale avoids spike masking in short baselines
        med_res = float(np.median(anscombe_res))
        mad_scale = 1.4826 * float(np.median(np.abs(anscombe_res - med_res)))
        s_res = max(1.0, mad_scale)
        w_vec = np.where(anscombe_res > 2.0 * s_res, 1.0 / np.square(anscombe_res / s_res), 1.0)

        # Pass 2: refit quasi-Poisson IRLS with spike weights
        beta, it2, conv2 = _fit_quasi_poisson_irls(X_hist, y_hist, w_vec)
        total_iters = it1 + it2
        converged = bool(conv1 and conv2)

        expected_hist = np.maximum(0.5, np.exp(np.clip(X_hist @ beta, -10.0, 20.0)))
        # Quasi-Poisson Pearson overdispersion phi >= 1.0
        pearson = float(np.sum(w_vec * ((y_hist - expected_hist) ** 2) / expected_hist))
        dof = max(1, len(y_hist) - X.shape[1])
        phi = max(1.0, pearson / dof)

    expected_latest = max(0.5, float(math.exp(max(-10.0, min(20.0, float(X[-1] @ beta))))))
    z_crit, z_crit_source = _norm_ppf(1.0 - float(alpha))
    upper_bound = expected_latest + z_crit * math.sqrt(phi * expected_latest)
    exceedance_score = (float(y[-1]) - expected_latest) / max(1e-6, upper_bound - expected_latest)

    return {
        "algorithm": "Flexible-Farrington-Indian-Monsoon",
        "irls_method": "quasi_poisson_fisher_scoring",
        "irls_iterations": total_iters,
        "irls_converged": converged,
        "z_crit": round(z_crit, 6),
        "z_crit_source": z_crit_source,
        "dp_epsilon": dp_epsilon,
        "dp_debited": dp_debited,
        "latest_observed": round(float(y[-1]), 2),
        "expected_seasonal_baseline": round(expected_latest, 2),
        "overdispersion_phi": round(phi, 3),
        "upper_threshold": round(upper_bound, 2),
        "exceedance_score": round(exceedance_score, 3),
        "outbreak_alert": bool(y[-1] > upper_bound),
    }


def run_spacetime_scan_statistic(
    district_coords: dict[str, tuple[float, float]],
    district_daily_counts: dict[str, list[float]],
    district_populations: dict[str, float],
    *,
    monte_carlo_reps: int = 99,
    seed: int = 2026,
    dp_epsilon: float | None = None,
    dp_seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_kulldorff",
    researcher_id: str = "system_surveillance",
) -> dict[str, Any]:
    """Kulldorff Space-Time Scan Statistic (Poisson LLR over Haversine-km district circles x recent windows)."""
    import numpy as np  # noqa: PLC0415

    districts = sorted(district_coords.keys())
    if not districts:
        return {"error": "No districts provided."}

    raw_mat = np.array([district_daily_counts[d] for d in districts], dtype=np.float64)
    if raw_mat.ndim != 2 or raw_mat.shape[1] < 1:
        return {"error": "Each district must supply at least 1 daily observation."}
    mat, dp_debited = _apply_laplace_dp(
        raw_mat,
        dp_epsilon,
        dp_seed,
        epsilon_bank,
        cohort_id,
        researcher_id,
        "kulldorff_spacetime_scan",
    )
    n_dist, n_days = mat.shape
    pops = np.array([max(1.0, float(district_populations.get(d, 100_000.0))) for d in districts], dtype=np.float64)
    total_cases = float(np.sum(mat))
    total_pop_days = float(np.sum(pops) * n_days)

    # Precompute exact pairwise Haversine distance matrix (km)
    dist_km = np.zeros((n_dist, n_dist), dtype=np.float64)
    for i in range(n_dist):
        lat1, lon1 = district_coords[districts[i]]
        for j in range(i + 1, n_dist):
            lat2, lon2 = district_coords[districts[j]]
            dkm = haversine_km(lat1, lon1, lat2, lon2)
            dist_km[i, j] = dkm
            dist_km[j, i] = dkm

    def _poisson_llr(c: float, mu: float, C_tot: float) -> float:
        if c <= mu or mu <= 0 or (C_tot - c) <= 0 or (C_tot - mu) <= 0:
            return 0.0
        return float(c * math.log(c / mu) + (C_tot - c) * math.log((C_tot - c) / (C_tot - mu)))

    def _best_cluster(counts_mat: np.ndarray) -> tuple[float, list[str], int, float, float, float]:
        C_tot = float(np.sum(counts_mat))
        if C_tot <= 0:
            return 0.0, [], 1, 0.0, 0.0, 0.0
        best_llr = 0.0
        best_set: list[str] = []
        best_win = 1
        best_obs = 0.0
        best_exp = 0.0
        best_radius_km = 0.0
        # Scan circular Haversine-km neighborhoods around each district center x recent windows (1..min(5, n_days))
        for i in range(n_dist):
            order = np.argsort(dist_km[i])
            for k_sz in range(1, max(2, (n_dist // 2) + 1)):
                idx_set = order[:k_sz]
                sub_pop = float(np.sum(pops[idx_set]))
                radius_km = float(dist_km[i, idx_set[-1]])
                for win in range(1, min(5, n_days) + 1):
                    c_obs = float(np.sum(counts_mat[idx_set, n_days - win :]))
                    mu_exp = C_tot * (sub_pop * win) / total_pop_days
                    llr = _poisson_llr(c_obs, mu_exp, C_tot)
                    if llr > best_llr:
                        best_llr = llr
                        best_set = [districts[j] for j in idx_set]
                        best_win = win
                        best_obs = c_obs
                        best_exp = mu_exp
                        best_radius_km = radius_km
        return best_llr, best_set, best_win, best_obs, best_exp, best_radius_km

    obs_llr, cluster_dists, win_days, obs_c, exp_c, radius_km = _best_cluster(mat)

    # Monte Carlo p-value under spatial-temporal Poisson null
    if total_cases <= 0.0:
        p_val = 1.0
    else:
        rng = np.random.default_rng(seed)
        null_probs = np.repeat(pops[:, None] / np.sum(pops), n_days, axis=1) / float(n_days)
        flat_probs = null_probs.ravel()
        flat_probs /= np.sum(flat_probs)
        exceed = 0
        for _ in range(monte_carlo_reps):
            sim = rng.multinomial(max(1, int(round(total_cases))), flat_probs).reshape(n_dist, n_days).astype(np.float64)
            sim_llr, _, _, _, _, _ = _best_cluster(sim)
            if sim_llr >= obs_llr:
                exceed += 1
        p_val = (exceed + 1.0) / (monte_carlo_reps + 1.0)

    return {
        "algorithm": "Kulldorff-SpaceTime-Poisson-Scan",
        "distance_metric": "haversine_km",
        "cluster_radius_km": round(radius_km, 3),
        "dp_epsilon": dp_epsilon,
        "dp_debited": dp_debited,
        "most_likely_cluster_districts": cluster_dists,
        "window_days": win_days,
        "observed_cases": round(obs_c, 2),
        "expected_cases": round(exp_c, 2),
        "relative_risk": round(obs_c / max(1e-6, exp_c), 3),
        "log_likelihood_ratio": round(obs_llr, 4),
        "monte_carlo_p_value": round(p_val, 4),
        "cluster_alert": bool(p_val <= 0.05 and obs_llr >= 4.0),
    }
