"""Formal Privacy Engine (Layer 4) & Persistent Epsilon Bank (Add-on #5):
  - Empirical k-anonymity (explicit missing/null QI sentinel handling), distinct & entropy
    l-diversity (optional l_entropy_min gate), and t-closeness (Wasserstein EMD & TV)
  - Fine-grid Renyi Differential Privacy (RDP) accountant with optimal alpha -> (eps, delta)
  - Conservative FFT Privacy Loss Distribution (PLD) accountant (Koskela et al. upper-tail shift)
  - Poisson-subsampled Gaussian FFT-PLD accountant (`subsampled_gaussian_pld_epsilon`)
  - Persistent SQLite-backed hash-chained "Epsilon Bank" with strict registration opt-in,
    per-researcher caps, optional ML-DSA-65+Ed25519 row signatures, and WORM head anchoring
  - Empirical 3D Privacy-Utility-Fairness Pareto Frontier Optimizer over real (k, epsilon) sweeps
  - Zero-Export DP-Budgeted Researcher Query Sandbox backed by real read-only DuckDB `:memory:`
    views with strict SQL blocklist and DP MEDIAN / QUANTILE Exponential Mechanism support
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import secrets
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


class PrivacyBudgetExhaustedError(RuntimeError):
    """Raised when a query would exceed a cohort's or researcher's persistent Epsilon Bank ceiling."""

    def __init__(self, cohort_id: str, spent: float, requested: float, ceiling: float) -> None:
        self.cohort_id = cohort_id
        self.spent = spent
        self.requested = requested
        self.ceiling = ceiling
        super().__init__(
            f"Epsilon Bank LOCKOUT for '{cohort_id}': spent={spent:.4f} + requested={requested:.4f} > ceiling={ceiling:.4f}"
        )


def _normalize_qi_value(val: Any) -> tuple[tuple[str, str], bool]:
    """Map QI values to collision-free sentinel tuples so nulls never crash or silently merge."""
    if val is None:
        return ("__NULL__", ""), True
    if isinstance(val, float) and math.isnan(val):
        return ("__NAN__", ""), True
    if isinstance(val, str) and val.strip() == "":
        return ("__EMPTY__", ""), True
    return ("__VAL__", str(val)), False


def _normalize_sensitive_value(val: Any) -> tuple[str, str]:
    """Map sensitive attribute values to collision-free typed tokens (NaN/None never collide or split)."""
    if val is None:
        return ("__NULL__", "")
    if isinstance(val, float) and math.isnan(val):
        return ("__NAN__", "")
    if isinstance(val, bool):
        return ("__BOOL__", "1" if val else "0")
    return ("__VAL__", repr(val) if not isinstance(val, str) else val)


def _extract_finite_floats(records: list[dict[str, Any]], col: str) -> list[float]:
    """Extract finite numeric values from `col`, safely ignoring None, bool, non-numeric, and NaN/Inf."""
    out: list[float] = []
    for r in records:
        if col not in r:
            continue
        v = r[col]
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            fv = float(v)
            if math.isfinite(fv):
                out.append(fv)
    return out


def audit_k_l_t_anonymity(
    records: list[dict[str, Any]],
    quasi_identifiers: list[str],
    sensitive_attr: str,
    *,
    k_target: int = 5,
    l_target: int = 2,
    t_target: float = 0.25,
    l_entropy_min: float | None = None,
) -> dict[str, Any]:
    """Compute exact k-anonymity, distinct & entropy l-diversity, and t-closeness (EMD/TV).

    Missing/null/NaN/empty quasi-identifier values are explicitly partitioned into collision-free
    sentinel equivalence classes rather than crashing or silently merging with literal strings.
    When `l_entropy_min` is supplied, `all_formal_models_passed` also enforces entropy l-diversity.
    """
    if l_entropy_min is not None:
        if (
            isinstance(l_entropy_min, bool)
            or not isinstance(l_entropy_min, (int, float))
            or not (math.isfinite(float(l_entropy_min)) and float(l_entropy_min) > 0.0)
        ):
            raise ValueError("l_entropy_min must be a finite positive number or None.")

    if not records:
        return {
            "total_records": 0,
            "equivalence_classes": 0,
            "k_min": 0,
            "k_target": int(k_target),
            "k_violating_classes": 0,
            "l_distinct_min": 0,
            "l_entropy_min": 0.0,
            "l_entropy_target": float(l_entropy_min) if l_entropy_min is not None else None,
            "satisfies_l_entropy": False if l_entropy_min is not None else None,
            "t_max_distance": 1.0,
            "satisfies_k": False,
            "satisfies_l": False,
            "satisfies_t": False,
            "missing_qi_handling": "explicit_sentinel_partition",
            "missing_qi_records": 0,
            "missing_qi_by_column": {q: 0 for q in quasi_identifiers},
            "missing_qi_equivalence_classes": 0,
            "all_formal_models_passed": False,
        }

    groups: dict[tuple[tuple[str, str], ...], list[Any]] = defaultdict(list)
    class_has_missing: dict[tuple[tuple[str, str], ...], bool] = {}
    all_sens: list[Any] = []
    missing_qi_records = 0
    missing_qi_by_column: dict[str, int] = {q: 0 for q in quasi_identifiers}

    for rec in records:
        qi_parts: list[tuple[str, str]] = []
        rec_missing = False
        for q in quasi_identifiers:
            tok, is_miss = _normalize_qi_value(rec.get(q))
            qi_parts.append(tok)
            if is_miss:
                rec_missing = True
                missing_qi_by_column[q] += 1
        if rec_missing:
            missing_qi_records += 1
        qi_key = tuple(qi_parts)
        sval = rec.get(sensitive_attr)
        groups[qi_key].append(sval)
        class_has_missing[qi_key] = rec_missing
        all_sens.append(sval)

    non_null_sens = [
        v
        for v in all_sens
        if v is not None and not isinstance(v, bool) and not (isinstance(v, float) and math.isnan(v))
    ]
    is_numeric = bool(non_null_sens) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in non_null_sens
    )

    k_min = min(len(vals) for vals in groups.values())
    l_distinct_min = min(len({_normalize_sensitive_value(v) for v in vals}) for vals in groups.values())

    # Entropy l-diversity: exp(H(S | eq_class))
    ent_ls: list[float] = []
    for vals in groups.values():
        cnts = Counter(_normalize_sensitive_value(v) for v in vals)
        n_g = float(len(vals))
        h = -sum((c / n_g) * math.log(c / n_g) for c in cnts.values() if c > 0)
        ent_ls.append(math.exp(h))
    actual_l_entropy_min = min(ent_ls)

    # t-closeness: normalized Wasserstein EMD for numeric, Total Variation for categorical
    if is_numeric:
        import numpy as np  # noqa: PLC0415
        from scipy.stats import wasserstein_distance  # noqa: PLC0415

        pop_arr = np.array([float(v) for v in non_null_sens], dtype=np.float64)
        span = max(1e-9, float(np.max(pop_arr) - np.min(pop_arr)))
        t_dists = []
        for vals in groups.values():
            g_vals = [
                float(v)
                for v in vals
                if v is not None and not isinstance(v, bool) and not (isinstance(v, float) and math.isnan(v))
            ]
            g_arr = np.array(g_vals, dtype=np.float64)
            t_dists.append(float(wasserstein_distance(pop_arr, g_arr) / span) if g_arr.size > 0 else 1.0)
        dist_metric = "normalized_wasserstein_emd"
    else:
        norm_all = [_normalize_sensitive_value(v) for v in all_sens]
        pop_cnt = Counter(norm_all)
        n_tot = float(len(norm_all))
        pop_dist = {k: v / n_tot for k, v in pop_cnt.items()}
        t_dists = []
        for vals in groups.values():
            g_cnt = Counter(_normalize_sensitive_value(v) for v in vals)
            n_g = float(len(vals))
            keys = set(pop_dist.keys()) | set(g_cnt.keys())
            tv = 0.5 * sum(abs(pop_dist.get(k, 0.0) - (g_cnt.get(k, 0) / n_g)) for k in keys)
            t_dists.append(tv)
        dist_metric = "total_variation_distance"

    t_max = max(t_dists) if t_dists else 0.0
    violating_k = sum(1 for vals in groups.values() if len(vals) < k_target)
    missing_eq_classes = sum(1 for has_m in class_has_missing.values() if has_m)

    sat_k = bool(k_min >= k_target)
    sat_l = bool(l_distinct_min >= l_target)
    sat_t = bool(t_max <= t_target)
    sat_l_ent: bool | None = bool(actual_l_entropy_min >= float(l_entropy_min)) if l_entropy_min is not None else None
    all_passed = bool(sat_k and sat_l and sat_t and (True if sat_l_ent is None else sat_l_ent))

    return {
        "total_records": len(records),
        "equivalence_classes": len(groups),
        "k_min": int(k_min),
        "k_target": int(k_target),
        "k_violating_classes": int(violating_k),
        "satisfies_k": sat_k,
        "l_distinct_min": int(l_distinct_min),
        "l_entropy_min": round(float(actual_l_entropy_min), 4),
        "l_entropy_target": float(l_entropy_min) if l_entropy_min is not None else None,
        "satisfies_l_entropy": sat_l_ent,
        "l_target": int(l_target),
        "satisfies_l": sat_l,
        "t_distance_metric": dist_metric,
        "t_max_distance": round(float(t_max), 4),
        "t_target": float(t_target),
        "satisfies_t": sat_t,
        "missing_qi_handling": "explicit_sentinel_partition",
        "missing_qi_records": int(missing_qi_records),
        "missing_qi_by_column": missing_qi_by_column,
        "missing_qi_equivalence_classes": int(missing_eq_classes),
        "all_formal_models_passed": all_passed,
    }


def _validate_dp_params(sigma: float, compositions: int, delta: float) -> None:
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not (math.isfinite(sigma) and sigma > 0):
        raise ValueError("sigma > 0, compositions >= 1, and 0 < delta < 1 required.")
    if isinstance(compositions, bool) or not isinstance(compositions, int) or compositions < 1:
        raise ValueError("sigma > 0, compositions >= 1, and 0 < delta < 1 required.")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("sigma > 0, compositions >= 1, and 0 < delta < 1 required.")


def rdp_compose_gaussian(sigma: float, compositions: int, delta: float = 1e-5) -> dict[str, Any]:
    """Exact Renyi DP (RDP) composition of `compositions` Gaussian mechanisms with noise multiplier `sigma`.

    Uses a dense multi-scale order grid (1.01 .. 512.0) with Balle et al. (2020) optimal conversion.
    """
    import numpy as np  # noqa: PLC0415

    _validate_dp_params(sigma, compositions, delta)
    alphas = np.unique(
        np.concatenate(
            [
                np.linspace(1.01, 2.0, 60),
                np.linspace(2.0, 10.0, 100),
                np.linspace(10.0, 64.0, 100),
                np.geomspace(64.0, 512.0, 60),
            ]
        )
    )
    sigma_f = float(sigma)
    delta_f = float(delta)
    best_eps = float("inf")
    best_alpha = 2.0
    for a_val in alphas:
        a = float(a_val)
        rdp_total = compositions * (a / (2.0 * (sigma_f * sigma_f)))
        # Standard Balle et al. (2020) tight RDP -> (eps, delta)-DP conversion
        eps_a = rdp_total + (math.log(1.0 / delta_f) + (a - 1.0) * math.log(1.0 - 1.0 / a) - math.log(a)) / (a - 1.0)
        if eps_a < best_eps:
            best_eps = eps_a
            best_alpha = a
    return {
        "accountant": "RDP",
        "sigma": sigma_f,
        "compositions": int(compositions),
        "delta": delta_f,
        "epsilon": round(best_eps, 5),
        "optimal_alpha": round(best_alpha, 3),
        "alpha_grid_size": int(len(alphas)),
    }


def fft_pld_compose_gaussian(
    sigma: float,
    compositions: int,
    delta: float = 1e-5,
    grid_n: int = 8192,
    bound_l: float = 4.0,
) -> dict[str, Any]:
    """Conservative FFT Privacy Loss Distribution (PLD) Accountant (Koskela et al. discrete FFT convolution).

    Uses upper-endpoint cell discretization so the discrete PMF stochastically dominates the
    continuous Gaussian PLD L_1 ~ N(1/(2*sigma^2), 1/sigma^2), and propagates truncated upper-tail
    mass conservatively so epsilon is NEVER underestimated.
    """
    import numpy as np  # noqa: PLC0415
    from scipy.stats import norm  # noqa: PLC0415

    _validate_dp_params(sigma, compositions, delta)
    if isinstance(grid_n, bool) or not isinstance(grid_n, int) or grid_n < 256:
        raise ValueError("grid_n must be an integer >= 256.")

    sigma_f = float(sigma)
    delta_f = float(delta)
    mu1 = 1.0 / (2.0 * sigma_f * sigma_f)
    sd1 = 1.0 / sigma_f
    mu_tot = compositions * mu1
    sd_tot = math.sqrt(compositions) * sd1

    # Center convolution around mu1 to prevent wrap-around aliasing even at large compositions
    half_l = max(float(bound_l), 10.0 * sd_tot + 2.0, 10.0 * sd1 + 2.0)
    # Adaptively refine power-of-2 grid size (capped at 65536) so upper-edge bias T*dx/2 stays tight
    eff_n = int(grid_n)
    if eff_n & (eff_n - 1) != 0:
        eff_n = 1 << eff_n.bit_length()
    while eff_n < 65536 and (compositions * half_l / float(eff_n)) > 0.25:
        eff_n *= 2
    dx = (2.0 * half_l) / float(eff_n)
    # Exact uniform grid centered at index eff_n // 2 (upper cell edges shift mass strictly right)
    step_offsets = np.arange(-(eff_n // 2), eff_n - (eff_n // 2), dtype=np.float64) * dx
    step_grid_upper = mu1 + step_offsets

    pmf = norm.cdf(step_grid_upper, loc=mu1, scale=sd1) - norm.cdf(step_grid_upper - dx, loc=mu1, scale=sd1)
    pmf = np.maximum(pmf, 0.0)
    upper_tail_1 = max(0.0, float(norm.sf(step_grid_upper[-1], loc=mu1, scale=sd1)))
    total_mass = float(np.sum(pmf))
    if total_mass > 0.0:
        pmf /= total_mass
    tail_mass_bound = (
        float(-math.expm1(compositions * math.log1p(-min(upper_tail_1, 1.0 - 1e-15))))
        if upper_tail_1 > 0.0
        else 0.0
    )

    # Circular FFT shift so offset 0 is at index 0 before powering spectrum
    pmf_shifted = np.fft.ifftshift(pmf)
    spec = np.fft.rfft(pmf_shifted)
    composed_shifted = np.fft.irfft(np.power(spec, compositions), n=eff_n)
    composed = np.maximum(np.fft.fftshift(composed_shifted), 0.0)
    composed /= max(1e-15, float(np.sum(composed)))

    composed_grid = mu_tot + step_offsets  # each bin sits at its conservative upper edge

    def _delta_at(eps: float) -> float:
        mask = composed_grid > eps
        hs = float(np.sum(composed[mask] * (-np.expm1(eps - composed_grid[mask])))) if np.any(mask) else 0.0
        return hs + tail_mass_bound

    lo = 0.0
    hi = max(1.0, float(composed_grid[-1]))
    while _delta_at(hi) > delta_f and hi < 1e4:
        hi *= 2.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _delta_at(mid) > delta_f:
            lo = mid
        else:
            hi = mid
    eps_fft = hi

    eps_single = math.sqrt(2.0 * math.log(1.25 / delta_f)) / sigma_f
    naive_eps = compositions * eps_single
    rdp_res = rdp_compose_gaussian(sigma_f, compositions, delta_f)

    return {
        "accountant": "FFT-PLD",
        "sigma": sigma_f,
        "compositions": int(compositions),
        "delta": delta_f,
        "epsilon_fft_pld": round(eps_fft, 5),
        "epsilon_rdp": rdp_res["epsilon"],
        "epsilon_naive_basic": round(naive_eps, 5),
        "tighter_than_naive_pct": round((1.0 - eps_fft / max(1e-9, naive_eps)) * 100.0, 2),
        "grid_points": int(eff_n),
        "grid_dx": round(float(dx), 8),
        "tail_mass_bound": float(tail_mass_bound),
        "discretization_conservative": True,
    }


def subsampled_gaussian_pld_epsilon(
    sigma: float,
    compositions: int,
    delta: float = 1e-5,
    *,
    q: float = 1.0,
    grid_n: int = 8192,
    bound_l: float = 4.0,
) -> dict[str, Any]:
    """Conservative Poisson-subsampled Gaussian FFT-PLD accountant (add/remove adjacency).

    Computes the exact privacy loss distribution of P = (1-q)*N(0, sigma^2) + q*N(1, sigma^2)
    vs Q = N(0, sigma^2), discretizes via conservative upper-endpoint binning (with dx right-shift
    and upper-tail mass propagation so epsilon is never underestimated), and composes via FFT.
    """
    import numpy as np  # noqa: PLC0415
    from scipy.stats import norm  # noqa: PLC0415

    _validate_dp_params(sigma, compositions, delta)
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not (math.isfinite(q) and 0.0 < float(q) <= 1.0):
        raise ValueError("q must be finite and in (0, 1].")
    if isinstance(grid_n, bool) or not isinstance(grid_n, int) or grid_n < 256:
        raise ValueError("grid_n must be an integer >= 256.")

    sigma_f = float(sigma)
    delta_f = float(delta)
    q_f = float(q)

    full_pld = fft_pld_compose_gaussian(sigma_f, compositions, delta_f, grid_n=grid_n, bound_l=bound_l)
    eps_full = float(full_pld["epsilon_fft_pld"])
    eps_rdp_full = float(full_pld["epsilon_rdp"])

    if q_f >= 1.0 - 1e-15:
        return {
            "accountant": "Subsampled-FFT-PLD",
            "adjacency": "add_remove",
            "q": 1.0,
            "sigma": sigma_f,
            "compositions": int(compositions),
            "delta": delta_f,
            "epsilon": round(eps_full, 5),
            "epsilon_subsampled_pld": round(eps_full, 5),
            "epsilon_full_batch_pld": round(eps_full, 5),
            "epsilon_rdp_full_batch": round(eps_rdp_full, 5),
            "amplification_savings_pct": 0.0,
            "grid_points": int(grid_n),
            "grid_dx": full_pld["grid_dx"],
            "upper_tail_mass_bound": full_pld["tail_mass_bound"],
            "discretization_conservative": True,
        }

    # Exact inverse CDF helper for L(t) = log((1 - q) + q * exp(t/sigma^2 - 1/(2*sigma^2)))
    l_min = math.log1p(-q_f)
    inv_2s2 = 1.0 / (2.0 * sigma_f * sigma_f)
    s2 = sigma_f * sigma_f
    log_q = math.log(q_f)

    def _cdf_p(s_arr: "np.ndarray") -> "np.ndarray":
        out = np.zeros_like(s_arr, dtype=np.float64)
        mask = s_arr > l_min + 1e-15
        if not np.any(mask):
            return out
        sv = s_arr[mask]
        # exp(s) - (1 - q) = expm1(s) + q (avoids cancellation near s ~ log(1 - q))
        arg = np.where(sv < 40.0, np.expm1(sv) + q_f, np.exp(np.minimum(sv, 700.0)))
        arg = np.maximum(arg, 1e-300)
        t_val = s2 * (np.log(arg) - log_q + inv_2s2)
        out[mask] = (1.0 - q_f) * norm.cdf(t_val / sigma_f) + q_f * norm.cdf((t_val - 1.0) / sigma_f)
        return np.clip(out, 0.0, 1.0)

    # Estimate single-step mean and std of L under P via fine quadrature for alias-free centering
    t_quad = np.linspace(-10.0 * sigma_f, 1.0 + 10.0 * sigma_f, 4096)
    dt_q = t_quad[1] - t_quad[0]
    pdf_p = (1.0 - q_f) * norm.pdf(t_quad, loc=0.0, scale=sigma_f) + q_f * norm.pdf(t_quad, loc=1.0, scale=sigma_f)
    lr_log = np.log(np.maximum((1.0 - q_f) + q_f * np.exp(np.clip(t_quad / s2 - inv_2s2, -700.0, 700.0)), 1e-300))
    mu1 = float(np.sum(pdf_p * lr_log) * dt_q)
    var1 = max(1e-12, float(np.sum(pdf_p * ((lr_log - mu1) ** 2)) * dt_q))
    sd_tot = math.sqrt(compositions * var1)

    # Compute conservative single-step upper support l_hi so P(L > l_hi) << delta / T even at small sigma
    tail_z = max(12.0, math.sqrt(2.0 * math.log(max(10.0, 200.0 * compositions / delta_f))))
    t_max = 1.0 + tail_z * sigma_f
    l_hi = float(np.logaddexp(math.log1p(-q_f), log_q + t_max / s2 - inv_2s2))

    # Half-width covers single-step lower support L_min, heavy upper tail l_hi, and T-step std
    half_l = max(float(bound_l), abs(mu1 - l_min) + 2.0, abs(l_hi - mu1) + 2.0, 14.0 * sd_tot + 3.0)
    eff_n = int(grid_n)
    if eff_n & (eff_n - 1) != 0:
        eff_n = 1 << eff_n.bit_length()
    while eff_n < 65536 and ((2.0 * half_l / float(eff_n)) > 0.01 or (compositions * half_l / float(eff_n)) > 0.25):
        eff_n *= 2
    dx = (2.0 * half_l) / float(eff_n)
    # Exact uniform grid centered at index eff_n // 2; upper-edge binning stochastically dominates true L
    offsets = np.arange(-(eff_n // 2), eff_n - (eff_n // 2), dtype=np.float64) * dx
    step_upper = mu1 + offsets
    cdf_hi = _cdf_p(step_upper)
    cdf_lo = _cdf_p(step_upper - dx)
    pmf = np.maximum(cdf_hi - cdf_lo, 0.0)
    upper_tail_1 = max(0.0, 1.0 - float(cdf_hi[-1]))
    mass_sum = float(np.sum(pmf))
    if mass_sum > 0.0:
        pmf /= mass_sum
    tail_mass_bound = (
        float(-math.expm1(compositions * math.log1p(-min(upper_tail_1, 1.0 - 1e-15))))
        if upper_tail_1 > 0.0
        else 0.0
    )

    pmf_shifted = np.fft.ifftshift(pmf)
    spec = np.fft.rfft(pmf_shifted)
    composed_shifted = np.fft.irfft(np.power(spec, compositions), n=eff_n)
    composed = np.maximum(np.fft.fftshift(composed_shifted), 0.0)
    composed /= max(1e-15, float(np.sum(composed)))

    composed_grid = (compositions * mu1) + offsets

    def _delta_at(eps: float) -> float:
        mask = composed_grid > eps
        hs = float(np.sum(composed[mask] * (-np.expm1(eps - composed_grid[mask])))) if np.any(mask) else 0.0
        return hs + tail_mass_bound

    lo = 0.0
    hi = max(1.0, float(composed_grid[-1]))
    while _delta_at(hi) > delta_f and hi < 1e4:
        hi *= 2.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _delta_at(mid) > delta_f:
            lo = mid
        else:
            hi = mid
    eps_sub = hi

    return {
        "accountant": "Subsampled-FFT-PLD",
        "adjacency": "add_remove",
        "q": q_f,
        "sigma": sigma_f,
        "compositions": int(compositions),
        "delta": delta_f,
        "epsilon": round(eps_sub, 5),
        "epsilon_subsampled_pld": round(eps_sub, 5),
        "epsilon_full_batch_pld": round(eps_full, 5),
        "epsilon_rdp_full_batch": round(eps_rdp_full, 5),
        "amplification_savings_pct": round((1.0 - eps_sub / max(1e-9, eps_full)) * 100.0, 2),
        "grid_points": int(eff_n),
        "grid_dx": round(float(dx), 8),
        "upper_tail_mass_bound": float(tail_mass_bound),
        "discretization_conservative": True,
    }


def _ledger_entry_hash(prev_h: str, cohort_id: str, qhash: str, cum_eps: float, status: str, ts: str) -> str:
    if status == "LOCKED_OUT":
        body = f"{prev_h}|{cohort_id}|{qhash}|LOCKED_OUT|{ts}"
    elif status == "RESEARCHER_CAP_EXCEEDED":
        body = f"{prev_h}|{cohort_id}|{qhash}|RESEARCHER_CAP_EXCEEDED|{ts}"
    else:
        body = f"{prev_h}|{cohort_id}|{qhash}|{cum_eps:.6f}|APPROVED|{ts}"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class EpsilonBank:
    """Add-on #5: Persistent Cohort Privacy Budget Ledger with Hash-Chained Audit & Hard Lockout."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        *,
        strict_registered_only: bool = False,
        researcher_caps: dict[str, float] | None = None,
        sign_rows: bool = False,
        signer: Any = None,
    ) -> None:
        self._db_path = str(db_path)
        self.strict_registered_only = bool(strict_registered_only)
        self._sign_rows = bool(sign_rows or signer is not None)
        self._signer = signer
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=15.0,
            isolation_level=None,
            check_same_thread=False,
        )
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA busy_timeout=15000")
            self._exec_with_retry("PRAGMA journal_mode=WAL")
            self._exec_with_retry("PRAGMA synchronous=FULL")
        self._begin_immediate()
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cohorts (
                    cohort_id TEXT PRIMARY KEY,
                    epsilon_ceiling REAL NOT NULL,
                    delta_ceiling REAL NOT NULL,
                    epsilon_spent REAL NOT NULL DEFAULT 0.0,
                    delta_spent REAL NOT NULL DEFAULT 0.0,
                    locked_out INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    cohort_id TEXT NOT NULL,
                    researcher_id TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    eps_debit REAL NOT NULL,
                    delta_debit REAL NOT NULL,
                    cumulative_eps REAL NOT NULL,
                    status TEXT NOT NULL,
                    ts_utc TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    row_signature_json TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS researcher_budgets (
                    researcher_id TEXT PRIMARY KEY,
                    epsilon_cap REAL NOT NULL,
                    epsilon_spent REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Backward-compatible migration for legacy SQLite files lacking row_signature_json
            cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(ledger)").fetchall()}
            if "row_signature_json" not in cols:
                self._conn.execute("ALTER TABLE ledger ADD COLUMN row_signature_json TEXT")
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

        if researcher_caps:
            for rid, cap in researcher_caps.items():
                self.set_researcher_budget(rid, cap)

    def _get_signer(self) -> Any:
        if not self._sign_rows:
            return None
        if self._signer is None:
            from src.governance.pq_crypto import get_node_signer  # noqa: PLC0415

            self._signer = get_node_signer()
        return self._signer

    def _sign_row_payload(
        self,
        *,
        entry_hash: str,
        prev_hash: str,
        cohort_id: str,
        researcher_id: str,
        query_hash: str,
        eps_debit: float,
        delta_debit: float,
        cumulative_eps: float,
        status: str,
        ts_utc: str,
    ) -> str | None:
        signer = self._get_signer()
        if signer is None:
            return None
        payload = {
            "cohort_id": cohort_id,
            "cumulative_eps": round(float(cumulative_eps), 10),
            "delta_debit": float(delta_debit),
            "entry_hash": entry_hash,
            "eps_debit": float(eps_debit),
            "prev_hash": prev_hash,
            "query_hash": query_hash,
            "researcher_id": researcher_id,
            "status": status,
            "ts_utc": ts_utc,
        }
        sig = signer.sign_json(payload)
        return json.dumps(sig, sort_keys=True, separators=(",", ":"))

    def _exec_with_retry(self, sql: str) -> None:
        for attempt in range(40):
            try:
                self._conn.execute(sql)
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" in msg or "busy" in msg) and attempt < 39:
                    time.sleep(0.01 * (attempt % 5 + 1))
                    continue
                raise

    def _begin_immediate(self) -> None:
        """Acquire SQLite write lock across ALL OS processes before any SELECT (prevents double-spend & chain forks)."""
        self._exec_with_retry("BEGIN IMMEDIATE")

    def set_researcher_budget(self, researcher_id: str, epsilon_cap: float) -> dict[str, Any]:
        """Configure or update a persistent per-researcher epsilon cap across all cohorts."""
        if not isinstance(researcher_id, str) or not researcher_id.strip():
            raise ValueError("researcher_id must be a non-empty string.")
        if (
            isinstance(epsilon_cap, bool)
            or not isinstance(epsilon_cap, (int, float))
            or not (math.isfinite(float(epsilon_cap)) and float(epsilon_cap) > 0.0)
        ):
            raise ValueError("epsilon_cap must be finite and strictly positive.")
        rid = researcher_id.strip()
        cap_f = float(epsilon_cap)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._begin_immediate()
            try:
                self._conn.execute(
                    """
                    INSERT INTO researcher_budgets (researcher_id, epsilon_cap, epsilon_spent, updated_at)
                    VALUES (?, ?, 0.0, ?)
                    ON CONFLICT(researcher_id) DO UPDATE SET
                        epsilon_cap = excluded.epsilon_cap,
                        updated_at = excluded.updated_at
                    """,
                    (rid, cap_f, now),
                )
                row = self._conn.execute(
                    "SELECT researcher_id, epsilon_cap, epsilon_spent, updated_at FROM researcher_budgets WHERE researcher_id = ?",
                    (rid,),
                ).fetchone()
                self._conn.execute("COMMIT")
                return {
                    "researcher_id": str(row[0]),
                    "epsilon_cap": round(float(row[1]), 5),
                    "epsilon_spent": round(float(row[2]), 5),
                    "epsilon_remaining": round(max(0.0, float(row[1]) - float(row[2])), 5),
                    "updated_at": str(row[3]),
                }
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def get_researcher_balance(self, researcher_id: str) -> dict[str, Any]:
        rid = str(researcher_id).strip()
        with self._lock:
            row = self._conn.execute(
                "SELECT researcher_id, epsilon_cap, epsilon_spent, updated_at FROM researcher_budgets WHERE researcher_id = ?",
                (rid,),
            ).fetchone()
            if row is None:
                return {"researcher_id": rid, "capped": False}
            return {
                "researcher_id": str(row[0]),
                "capped": True,
                "epsilon_cap": round(float(row[1]), 5),
                "epsilon_spent": round(float(row[2]), 5),
                "epsilon_remaining": round(max(0.0, float(row[1]) - float(row[2])), 5),
                "updated_at": str(row[3]),
            }

    def register_cohort(self, cohort_id: str, epsilon_ceiling: float = 3.0, delta_ceiling: float = 1e-4) -> dict[str, Any]:
        if isinstance(epsilon_ceiling, bool) or not (isinstance(epsilon_ceiling, (int, float)) and math.isfinite(epsilon_ceiling) and epsilon_ceiling > 0.0):
            raise ValueError("epsilon_ceiling must be finite and strictly positive.")
        if isinstance(delta_ceiling, bool) or not (isinstance(delta_ceiling, (int, float)) and math.isfinite(delta_ceiling) and 0.0 < delta_ceiling < 1.0):
            raise ValueError("delta_ceiling must be finite and in (0, 1).")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._begin_immediate()
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO cohorts (cohort_id, epsilon_ceiling, delta_ceiling, created_at) VALUES (?, ?, ?, ?)",
                    (cohort_id, float(epsilon_ceiling), float(delta_ceiling), now),
                )
                bal = self._get_balance_unlocked(cohort_id)
                self._conn.execute("COMMIT")
                return bal
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _last_hash(self) -> str:
        row = self._conn.execute("SELECT entry_hash FROM ledger ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row[0]) if row else "0" * 64

    def debit(
        self,
        cohort_id: str,
        researcher_id: str,
        query_description: str,
        eps_cost: float,
        delta_cost: float = 1e-6,
    ) -> dict[str, Any]:
        if isinstance(eps_cost, bool) or not (isinstance(eps_cost, (int, float)) and math.isfinite(eps_cost) and eps_cost > 0.0):
            raise ValueError(f"eps_cost must be finite and strictly positive (got {eps_cost!r}).")
        if isinstance(delta_cost, bool) or not (isinstance(delta_cost, (int, float)) and math.isfinite(delta_cost) and delta_cost >= 0.0):
            raise ValueError(f"delta_cost must be finite and non-negative (got {delta_cost!r}).")
        eps_cost_f = float(eps_cost)
        delta_cost_f = float(delta_cost)
        researcher_id_norm = str(researcher_id).strip()

        with self._lock:
            self._begin_immediate()
            try:
                row = self._conn.execute(
                    "SELECT epsilon_ceiling, delta_ceiling, epsilon_spent, delta_spent, locked_out FROM cohorts WHERE cohort_id = ?",
                    (cohort_id,),
                ).fetchone()
                if row is None:
                    if self.strict_registered_only:
                        self._conn.execute("ROLLBACK")
                        raise ValueError(
                            f"Cohort '{cohort_id}' is not registered in EpsilonBank (strict_registered_only=True)."
                        )
                    now = dt.datetime.now(dt.timezone.utc).isoformat()
                    self._conn.execute(
                        "INSERT OR IGNORE INTO cohorts (cohort_id, epsilon_ceiling, delta_ceiling, created_at) VALUES (?, ?, ?, ?)",
                        (cohort_id, 3.0, 1e-4, now),
                    )
                    row = self._conn.execute(
                        "SELECT epsilon_ceiling, delta_ceiling, epsilon_spent, delta_spent, locked_out FROM cohorts WHERE cohort_id = ?",
                        (cohort_id,),
                    ).fetchone()

                eps_ceil, delta_ceil, eps_spent, delta_spent, locked = row
                qhash = hashlib.sha256(query_description.encode("utf-8")).hexdigest()[:24]
                ts = dt.datetime.now(dt.timezone.utc).isoformat()
                prev_h = self._last_hash()

                # Check per-researcher budget cap BEFORE mutating cohort balance
                r_row = self._conn.execute(
                    "SELECT epsilon_cap, epsilon_spent FROM researcher_budgets WHERE researcher_id = ?",
                    (researcher_id_norm,),
                ).fetchone()
                if r_row is not None and (float(r_row[1]) + eps_cost_f) > float(r_row[0]) + 1e-12:
                    eh = _ledger_entry_hash(prev_h, cohort_id, qhash, eps_spent, "RESEARCHER_CAP_EXCEEDED", ts)
                    sig_json = self._sign_row_payload(
                        entry_hash=eh,
                        prev_hash=prev_h,
                        cohort_id=cohort_id,
                        researcher_id=researcher_id_norm,
                        query_hash=qhash,
                        eps_debit=0.0,
                        delta_debit=0.0,
                        cumulative_eps=eps_spent,
                        status="RESEARCHER_CAP_EXCEEDED",
                        ts_utc=ts,
                    )
                    self._conn.execute(
                        """
                        INSERT INTO ledger (
                            cohort_id, researcher_id, query_hash, eps_debit, delta_debit,
                            cumulative_eps, status, ts_utc, prev_hash, entry_hash, row_signature_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (cohort_id, researcher_id_norm, qhash, 0.0, 0.0, eps_spent, "RESEARCHER_CAP_EXCEEDED", ts, prev_h, eh, sig_json),
                    )
                    self._conn.execute("COMMIT")
                    raise PrivacyBudgetExhaustedError(
                        f"{cohort_id}:researcher:{researcher_id_norm}", float(r_row[1]), eps_cost_f, float(r_row[0])
                    )

                if locked or (eps_spent + eps_cost_f) > eps_ceil + 1e-12 or (delta_spent + delta_cost_f) > delta_ceil + 1e-15:
                    eh = _ledger_entry_hash(prev_h, cohort_id, qhash, eps_spent, "LOCKED_OUT", ts)
                    sig_json = self._sign_row_payload(
                        entry_hash=eh,
                        prev_hash=prev_h,
                        cohort_id=cohort_id,
                        researcher_id=researcher_id_norm,
                        query_hash=qhash,
                        eps_debit=0.0,
                        delta_debit=0.0,
                        cumulative_eps=eps_spent,
                        status="LOCKED_OUT",
                        ts_utc=ts,
                    )
                    self._conn.execute(
                        """
                        INSERT INTO ledger (
                            cohort_id, researcher_id, query_hash, eps_debit, delta_debit,
                            cumulative_eps, status, ts_utc, prev_hash, entry_hash, row_signature_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (cohort_id, researcher_id_norm, qhash, 0.0, 0.0, eps_spent, "LOCKED_OUT", ts, prev_h, eh, sig_json),
                    )
                    self._conn.execute("UPDATE cohorts SET locked_out = 1 WHERE cohort_id = ?", (cohort_id,))
                    self._conn.execute("COMMIT")
                    raise PrivacyBudgetExhaustedError(cohort_id, eps_spent, eps_cost_f, eps_ceil)

                new_eps = eps_spent + eps_cost_f
                new_delta = delta_spent + delta_cost_f
                now_locked = 1 if new_eps >= eps_ceil - 1e-12 else 0
                eh = _ledger_entry_hash(prev_h, cohort_id, qhash, new_eps, "APPROVED", ts)
                sig_json = self._sign_row_payload(
                    entry_hash=eh,
                    prev_hash=prev_h,
                    cohort_id=cohort_id,
                    researcher_id=researcher_id_norm,
                    query_hash=qhash,
                    eps_debit=eps_cost_f,
                    delta_debit=delta_cost_f,
                    cumulative_eps=new_eps,
                    status="APPROVED",
                    ts_utc=ts,
                )

                self._conn.execute(
                    "UPDATE cohorts SET epsilon_spent = ?, delta_spent = ?, locked_out = ? WHERE cohort_id = ?",
                    (new_eps, new_delta, now_locked, cohort_id),
                )
                if r_row is not None:
                    self._conn.execute(
                        "UPDATE researcher_budgets SET epsilon_spent = ?, updated_at = ? WHERE researcher_id = ?",
                        (float(r_row[1]) + eps_cost_f, ts, researcher_id_norm),
                    )
                self._conn.execute(
                    """
                    INSERT INTO ledger (
                        cohort_id, researcher_id, query_hash, eps_debit, delta_debit,
                        cumulative_eps, status, ts_utc, prev_hash, entry_hash, row_signature_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cohort_id, researcher_id_norm, qhash, eps_cost_f, delta_cost_f, new_eps, "APPROVED", ts, prev_h, eh, sig_json),
                )
                bal = self._get_balance_unlocked(cohort_id)
                if sig_json is not None:
                    bal["row_signed"] = True
                self._conn.execute("COMMIT")
                return bal
            except PrivacyBudgetExhaustedError:
                raise
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _get_balance_unlocked(self, cohort_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT cohort_id, epsilon_ceiling, delta_ceiling, epsilon_spent, delta_spent, locked_out FROM cohorts WHERE cohort_id = ?",
            (cohort_id,),
        ).fetchone()
        if row is None:
            return {"cohort_id": cohort_id, "exists": False}
        return {
            "cohort_id": row[0],
            "exists": True,
            "epsilon_ceiling": round(float(row[1]), 5),
            "delta_ceiling": float(row[2]),
            "epsilon_spent": round(float(row[3]), 5),
            "epsilon_remaining": round(max(0.0, float(row[1]) - float(row[3])), 5),
            "delta_spent": float(row[4]),
            "locked_out": bool(row[5]),
            "chain_verified": self._verify_chain_unlocked(),
        }

    def get_balance(self, cohort_id: str) -> dict[str, Any]:
        with self._lock:
            return self._get_balance_unlocked(cohort_id)

    def get_ledger_entries(self, cohort_id: str | None = None) -> list[dict[str, Any]]:
        """Return ledger rows for auditing/signature verification."""
        with self._lock:
            if cohort_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT seq, cohort_id, researcher_id, query_hash, eps_debit, delta_debit,
                           cumulative_eps, status, ts_utc, prev_hash, entry_hash, row_signature_json
                    FROM ledger WHERE cohort_id = ? ORDER BY seq ASC
                    """,
                    (cohort_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT seq, cohort_id, researcher_id, query_hash, eps_debit, delta_debit,
                           cumulative_eps, status, ts_utc, prev_hash, entry_hash, row_signature_json
                    FROM ledger ORDER BY seq ASC
                    """
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "seq": int(r[0]),
                    "cohort_id": str(r[1]),
                    "researcher_id": str(r[2]),
                    "query_hash": str(r[3]),
                    "eps_debit": float(r[4]),
                    "delta_debit": float(r[5]),
                    "cumulative_eps": float(r[6]),
                    "status": str(r[7]),
                    "ts_utc": str(r[8]),
                    "prev_hash": str(r[9]),
                    "entry_hash": str(r[10]),
                    "row_signature": json.loads(r[11]) if r[11] else None,
                }
            )
        return out

    def _verify_chain_unlocked(self) -> bool:
        rows = self._conn.execute(
            "SELECT cohort_id, query_hash, cumulative_eps, status, ts_utc, prev_hash, entry_hash FROM ledger ORDER BY seq ASC"
        ).fetchall()
        prev = "0" * 64
        for cid, qh, cum, st, ts, ph, eh in rows:
            if ph != prev:
                return False
            expected = _ledger_entry_hash(prev, str(cid), str(qh), float(cum), str(st), str(ts))
            if expected != eh:
                return False
            prev = eh
        return True

    def verify_chain(self) -> bool:
        with self._lock:
            return self._verify_chain_unlocked()

    def verify_row_signatures(self, *, trusted_public_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verify Hybrid ML-DSA-65 + Ed25519 signatures on all PQ-signed ledger rows."""
        from src.governance.pq_crypto import verify_hybrid_json_signature  # noqa: PLC0415

        entries = self.get_ledger_entries()
        pub = trusted_public_bundle
        if pub is None and self._sign_rows:
            signer = self._get_signer()
            if signer is not None:
                pub = signer.public_bundle()
        elif pub is None and self._signer is not None:
            pub = self._signer.public_bundle()

        signed_count = 0
        unsigned_count = 0
        for e in entries:
            sig = e["row_signature"]
            if sig is None:
                unsigned_count += 1
                if self._sign_rows:
                    return {
                        "verified": False,
                        "reason": "missing_row_signature",
                        "failed_at_seq": e["seq"],
                        "signed_rows": signed_count,
                        "unsigned_rows": unsigned_count,
                    }
                continue
            payload = {
                "cohort_id": e["cohort_id"],
                "cumulative_eps": round(float(e["cumulative_eps"]), 10),
                "delta_debit": float(e["delta_debit"]),
                "entry_hash": e["entry_hash"],
                "eps_debit": float(e["eps_debit"]),
                "prev_hash": e["prev_hash"],
                "query_hash": e["query_hash"],
                "researcher_id": e["researcher_id"],
                "status": e["status"],
                "ts_utc": e["ts_utc"],
            }
            check = verify_hybrid_json_signature(
                payload,
                sig,
                public_bundle=pub,
                require_trusted_pub=pub is not None,
            )
            if not check.get("verified"):
                return {
                    "verified": False,
                    "reason": check.get("reason", "signature_invalid"),
                    "failed_at_seq": e["seq"],
                    "signed_rows": signed_count,
                    "unsigned_rows": unsigned_count,
                }
            signed_count += 1

        return {
            "verified": True,
            "total_rows": len(entries),
            "signed_rows": signed_count,
            "unsigned_rows": unsigned_count,
            "chain_verified": self.verify_chain(),
        }

    def anchor_head_to_worm(self, worm_ledger: Any) -> dict[str, Any]:
        """Anchor the current Epsilon Bank ledger head hash into a `PQWormAuditLedger`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT seq, entry_hash, cohort_id, status, ts_utc FROM ledger ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            cnt_row = self._conn.execute("SELECT COUNT(*) FROM ledger").fetchone()
            row_count = int(cnt_row[0]) if cnt_row else 0
            chain_ok = self._verify_chain_unlocked()
            if row is not None:
                head_seq = int(row[0])
                head_hash = str(row[1])
                head_cohort = str(row[2])
                head_status = str(row[3])
                head_ts = str(row[4])
            else:
                head_seq = 0
                head_hash = "0" * 64
                head_cohort = ""
                head_status = "EMPTY"
                head_ts = dt.datetime.now(dt.timezone.utc).isoformat()

        anchor_summary = {
            "ledger_head_seq": head_seq,
            "ledger_head_hash": head_hash,
            "ledger_row_count": row_count,
            "head_cohort_id": head_cohort,
            "head_status": head_status,
            "head_ts_utc": head_ts,
            "epsilon_bank_chain_verified": chain_ok,
        }
        worm_env = worm_ledger.append("EPSILON_BANK_HEAD_ANCHOR", anchor_summary)
        return {
            "anchored": True,
            **anchor_summary,
            "worm_seq": worm_env["record"]["seq"],
            "worm_entry_hash": worm_env["entry_hash"],
            "worm_pq_signature": worm_env["pq_signature"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "EpsilonBank":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _build_default_empirical_cohort() -> list[dict[str, Any]]:
    """Programmatically construct a deterministic imbalanced clinical cohort (no hardcoded metrics)."""
    dxs = ("A90", "E11.9", "I10", "J45.9")
    rows: list[dict[str, Any]] = []
    # Majority urban strata
    for i in range(48):
        rows.append(
            {
                "age_band": "40-49" if i < 24 else "50-59",
                "district": "Mysuru",
                "dx": dxs[i % 4],
                "hba1c": round(6.2 + (i % 7) * 0.45, 2),
            }
        )
    for i in range(32):
        rows.append(
            {
                "age_band": "40-49" if i < 16 else "50-59",
                "district": "Lucknow",
                "dx": dxs[i % 4],
                "hba1c": round(6.8 + (i % 6) * 0.5, 2),
            }
        )
    # Smaller minority strata (exposes genuine k-suppression & DP noise fairness trade-offs)
    for i in range(7):
        rows.append(
            {
                "age_band": "60-69",
                "district": "Bidar",
                "dx": dxs[i % 3],
                "hba1c": round(7.9 + (i % 4) * 0.6, 2),
            }
        )
    for i in range(4):
        rows.append(
            {
                "age_band": "70-79",
                "district": "Kalaburagi",
                "dx": dxs[i % 2],
                "hba1c": round(8.5 + (i % 3) * 0.5, 2),
            }
        )
    return rows


def _evaluate_empirical_pareto_grid(
    cohort: list[dict[str, Any]],
    *,
    quasi_identifiers: list[str],
    sensitive_attr: str,
    numeric_col: str,
    group_col: str,
    k_grid: list[int],
    epsilon_grid: list[float],
    seed: int,
) -> list[dict[str, Any]]:
    import numpy as np  # noqa: PLC0415

    if not cohort:
        raise ValueError("cohort must contain at least one record for empirical Pareto evaluation.")

    # Precompute equivalence classes once for the cohort
    eq_groups: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in cohort:
        key = tuple(_normalize_qi_value(rec.get(q))[0] for q in quasi_identifiers)
        eq_groups[key].append(rec)

    all_num_vals = _extract_finite_floats(cohort, numeric_col)
    has_numeric = len(all_num_vals) > 0
    if has_numeric:
        lo_bound = float(min(all_num_vals))
        hi_bound = float(max(all_num_vals))
        span = max(1e-6, hi_bound - lo_bound)
        true_mean = float(np.mean(all_num_vals))
    else:
        lo_bound, hi_bound, span, true_mean = 0.0, 1.0, 1.0, 0.0

    # Baseline subgroups for fairness measurement
    all_groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cohort:
        all_groups_map[str(r.get(group_col, "Unknown"))].append(r)

    n_total = float(len(cohort))
    n_mc = 24
    results: list[dict[str, Any]] = []

    for k_val in k_grid:
        k_i = int(k_val)
        if k_i < 1:
            raise ValueError("k_grid values must be >= 1.")
        kept_recs = [r for grp in eq_groups.values() if len(grp) >= k_i for r in grp]
        kept_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in kept_recs:
            kept_by_group[str(r.get(group_col, "Unknown"))].append(r)

        retention = len(kept_recs) / n_total
        if kept_recs:
            klt = audit_k_l_t_anonymity(kept_recs, quasi_identifiers, sensitive_attr, k_target=k_i, l_target=1, t_target=1.0)
            k_min_after = int(klt["k_min"])
            reid_risk = 1.0 / max(1, k_min_after)
            kept_nums = _extract_finite_floats(kept_recs, numeric_col)
        else:
            k_min_after = 0
            reid_risk = 0.0
            kept_nums = []

        for eps_val in epsilon_grid:
            eps_f = float(eps_val)
            if not (math.isfinite(eps_f) and eps_f > 0.0):
                raise ValueError("epsilon_grid values must be finite and positive.")

            rng = np.random.default_rng(seed + k_i * 1009 + int(round(eps_f * 1000)))
            dp_risk = 1.0 - math.exp(-eps_f / 2.0)
            privacy_score = max(0.0, min(1.0, 1.0 - (0.5 * reid_risk + 0.5 * dp_risk)))

            if has_numeric and kept_nums:
                mu_kept = float(np.mean(kept_nums))
                scale = span / (float(len(kept_nums)) * eps_f)
                noisy = np.clip(mu_kept + rng.laplace(0.0, scale, size=n_mc), lo_bound, hi_bound)
                mae = float(np.mean(np.abs(noisy - true_mean)))
                acc = max(0.0, 1.0 - (mae / span))
                utility_score = max(0.0, min(1.0, retention * acc))
            elif kept_recs:
                utility_score = max(0.0, min(1.0, retention * (1.0 - math.exp(-eps_f))))
            else:
                utility_score = 0.0

            # Subgroup equalized-utility fairness (worst subgroup vs best subgroup)
            sg_utils: list[float] = []
            for g_name, g_all in all_groups_map.items():
                g_kept = kept_by_group.get(g_name, [])
                g_ret = len(g_kept) / max(1, len(g_all))
                if not g_kept:
                    sg_utils.append(0.0)
                    continue
                if has_numeric:
                    g_all_nums = _extract_finite_floats(g_all, numeric_col)
                    g_kept_nums = _extract_finite_floats(g_kept, numeric_col)
                    if g_all_nums and g_kept_nums:
                        g_true = float(np.mean(g_all_nums))
                        g_mu = float(np.mean(g_kept_nums))
                        g_scale = span / (float(len(g_kept_nums)) * eps_f)
                        g_noisy = np.clip(g_mu + rng.laplace(0.0, g_scale, size=n_mc), lo_bound, hi_bound)
                        g_acc = max(0.0, 1.0 - float(np.mean(np.abs(g_noisy - g_true))) / span)
                        sg_utils.append(g_ret * g_acc)
                    else:
                        sg_utils.append(g_ret)
                else:
                    sg_utils.append(g_ret)

            if sg_utils and max(sg_utils) > 1e-9:
                fairness_score = max(0.0, min(1.0, min(sg_utils) / max(sg_utils)))
            else:
                fairness_score = 0.0

            results.append(
                {
                    "config_id": f"empirical_k{k_i}_eps{eps_f:.2f}",
                    "k": k_i,
                    "epsilon": eps_f,
                    "k_min_after_suppression": k_min_after,
                    "retention_ratio": round(retention, 4),
                    "records_kept": len(kept_recs),
                    "records_suppressed": len(cohort) - len(kept_recs),
                    "privacy_score": round(privacy_score, 4),
                    "utility_score": round(utility_score, 4),
                    "fairness_score": round(fairness_score, 4),
                }
            )
    return results


def optimize_3d_privacy_utility_fairness_pareto(
    candidates: list[dict[str, Any]] | None = None,
    *,
    cohort: list[dict[str, Any]] | None = None,
    quasi_identifiers: list[str] | None = None,
    sensitive_attr: str = "dx",
    numeric_col: str = "hba1c",
    group_col: str = "district",
    k_grid: list[int] | None = None,
    epsilon_grid: list[float] | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute exact 3D non-dominated Pareto frontier over (Privacy, Utility, Fairness).

    When `candidates` is omitted, executes a genuine empirical (k, epsilon) sweep over
    `cohort` (or a programmatically generated default clinical cohort) with zero hardcoded metrics.
    """
    if candidates is not None:
        pts = list(candidates)
        is_empirical = False
        source = "caller_candidates"
        cohort_size = None
    else:
        active_cohort = cohort if cohort is not None else _build_default_empirical_cohort()
        qis = quasi_identifiers or ["age_band", "district"]
        eff_k = k_grid or [2, 5, 10]
        eff_eps = epsilon_grid or [0.5, 1.2, 2.5]
        pts = _evaluate_empirical_pareto_grid(
            active_cohort,
            quasi_identifiers=qis,
            sensitive_attr=sensitive_attr,
            numeric_col=numeric_col,
            group_col=group_col,
            k_grid=eff_k,
            epsilon_grid=eff_eps,
            seed=seed,
        )
        is_empirical = True
        source = "caller_cohort" if cohort is not None else "deterministic_synthetic_cohort"
        cohort_size = len(active_cohort)

    if not pts:
        raise ValueError("No candidate configurations available for Pareto optimization.")

    frontier: list[dict[str, Any]] = []
    dominated: list[dict[str, Any]] = []
    for i, a in enumerate(pts):
        is_dom = False
        for j, b in enumerate(pts):
            if i == j:
                continue
            if (
                b["privacy_score"] >= a["privacy_score"]
                and b["utility_score"] >= a["utility_score"]
                and b["fairness_score"] >= a["fairness_score"]
                and (
                    b["privacy_score"] > a["privacy_score"]
                    or b["utility_score"] > a["utility_score"]
                    or b["fairness_score"] > a["fairness_score"]
                )
            ):
                is_dom = True
                break
        if is_dom:
            dominated.append(a)
        else:
            frontier.append(a)

    recommended = max(
        frontier,
        key=lambda x: 0.40 * x["privacy_score"] + 0.35 * x["utility_score"] + 0.25 * x["fairness_score"],
    )
    out: dict[str, Any] = {
        "empirical": is_empirical,
        "source": source,
        "evaluated_configs": len(pts),
        "pareto_frontier_count": len(frontier),
        "dominated_count": len(dominated),
        "pareto_frontier": frontier,
        "dominated_configs": dominated,
        "all_configs": pts,
        "recommended_config": recommended,
    }
    if cohort_size is not None:
        out["cohort_size"] = cohort_size
    return out


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_SQL_RE = re.compile(
    r"(?is)(?:"
    r";|--|/\*|\*/"
    r"|\bselect\s+\*"
    r"|\b(?:drop|delete|insert|update|truncate|replace|create|alter|copy|export|import|install|load|set|reset|call|"
    r"attach|detach|pragma|union|intersect|except|join|into\s+outfile|psn|person_source_value|"
    r"limit|offset|fetch|order\s+by|show|describe|summarize|values|with|exists|having|window|over)\b"
    r"|\bread_[a-z0-9_]*\s*\("
    r"|\b(?:glob|parquet_scan|csv_scan|json_scan|sqlite_scan|postgres_scan|mysql_scan|iceberg_scan|delta_scan|httpfs)\s*\("
    r")"
)
_SIMPLE_AGG_SQL_RE = re.compile(
    r"(?is)^\s*select\s+(count|avg|sum|median)\s*\(\s*(\*|[a-z_][a-z0-9_]*)\s*\)\s+"
    r"from\s+([a-z_][a-z0-9_]*)(?:\s+group\s+by\s+([a-z_][a-z0-9_]*))?\s*$"
)
_QUANTILE_SQL_RE = re.compile(
    r"(?is)^\s*select\s+(quantile|quantile_cont)\s*\(\s*([a-z_][a-z0-9_]*)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)\s+"
    r"from\s+([a-z_][a-z0-9_]*)\s*$"
)


def _validate_sandbox_sql(sql: str) -> dict[str, Any] | None:
    """Strictly validate raw SQL allowing only single-statement DP-eligible aggregates."""
    if not isinstance(sql, str):
        return None
    stripped = sql.strip()
    if not stripped:
        return None
    if _FORBIDDEN_SQL_RE.search(stripped):
        return None
    # Block any nested subqueries (more than one SELECT keyword)
    if len(re.findall(r"(?i)\bselect\b", stripped)) != 1:
        return None

    m_q = _QUANTILE_SQL_RE.match(stripped)
    if m_q:
        col = m_q.group(2)
        q_val = float(m_q.group(3))
        tbl = m_q.group(4)
        if not (0.0 <= q_val <= 1.0) or tbl.lower() != "cohort":
            return None
        return {"func": "quantile", "column": col, "quantile": q_val, "table": tbl, "group_by": None}

    m = _SIMPLE_AGG_SQL_RE.match(stripped)
    if not m:
        return None
    func = m.group(1).lower()
    arg = m.group(2)
    tbl = m.group(3)
    grp = m.group(4)
    if tbl.lower() != "cohort":
        return None
    if func != "count" and arg == "*":
        return None
    if grp is not None and func != "count":
        return None
    return {"func": func, "column": None if arg == "*" else arg, "quantile": 0.5 if func == "median" else None, "table": tbl, "group_by": grp}


def _duckdb_create_cohort_connection(records: list[dict[str, Any]]) -> tuple[Any, set[str], dict[str, str]]:
    """Load in-memory records into an isolated DuckDB `:memory:` database exposed via a read-only view."""
    import duckdb  # noqa: PLC0415

    con = duckdb.connect(":memory:")
    con.execute("SET enable_external_access = false")

    col_names: list[str] = []
    seen_cols: set[str] = set()
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for k in rec.keys():
            ks = str(k)
            if _IDENT_RE.match(ks) and ks.lower() not in ("psn", "person_source_value") and ks not in seen_cols:
                seen_cols.add(ks)
                col_names.append(ks)

    col_types: dict[str, str] = {}
    for c in col_names:
        vals = [r.get(c) for r in records if isinstance(r, dict) and r.get(c) is not None]
        if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            col_types[c] = "DOUBLE"
        else:
            col_types[c] = "VARCHAR"

    if col_names:
        schema_sql = ", ".join(f'"{c}" {col_types[c]}' for c in col_names)
        con.execute(f"CREATE TABLE _raw_cohort ({schema_sql})")
        placeholders = ", ".join("?" for _ in col_names)
        batch: list[tuple[Any, ...]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            row_vals: list[Any] = []
            for c in col_names:
                v = rec.get(c)
                if v is None:
                    row_vals.append(None)
                elif col_types[c] == "DOUBLE":
                    try:
                        fv = float(v)
                        row_vals.append(fv if math.isfinite(fv) else None)
                    except (TypeError, ValueError):
                        row_vals.append(None)
                else:
                    row_vals.append(str(v))
            batch.append(tuple(row_vals))
        if batch:
            con.executemany(f"INSERT INTO _raw_cohort VALUES ({placeholders})", batch)
    else:
        con.execute("CREATE TABLE _raw_cohort (_placeholder INTEGER)")

    con.execute("CREATE VIEW cohort AS SELECT * FROM _raw_cohort")
    con.execute("SET lock_configuration = true")
    return con, set(col_names), col_types


def _dp_exponential_quantile(
    sorted_vals: list[float],
    q: float,
    lo: float,
    hi: float,
    epsilon: float,
    rng: Any,
) -> float:
    """Exact pure epsilon-DP Exponential Mechanism for median/quantile over clipped interval [lo, hi]."""
    import numpy as np  # noqa: PLC0415

    n = len(sorted_vals)
    pts = [lo] + [min(hi, max(lo, v)) for v in sorted_vals] + [hi]
    target_rank = float(q) * float(n)
    sens = max(float(q), 1.0 - float(q), 0.5)

    widths = np.array([max(0.0, pts[i + 1] - pts[i]) for i in range(n + 1)], dtype=np.float64)
    if float(np.sum(widths)) <= 1e-12:
        return round(float(pts[0]), 4)

    ranks = np.arange(n + 1, dtype=np.float64)
    scores = -np.abs(ranks - target_rank)
    log_weights = np.full(n + 1, -np.inf, dtype=np.float64)
    pos = widths > 0.0
    log_weights[pos] = np.log(widths[pos]) + (epsilon / (2.0 * sens)) * scores[pos]
    m_lw = float(np.max(log_weights))
    probs = np.exp(log_weights - m_lw)
    probs /= max(1e-15, float(np.sum(probs)))
    chosen = int(rng.choice(n + 1, p=probs))
    sample = float(rng.uniform(pts[chosen], pts[chosen + 1]))
    return round(min(hi, max(lo, sample)), 4)


class ZeroExportResearcherSandbox:
    """Zero-Export DP-Budgeted Researcher Query Sandbox backed by real read-only DuckDB `:memory:` views."""

    def __init__(
        self,
        epsilon_bank: EpsilonBank,
        cohort_id: str,
        records: list[dict[str, Any]],
        min_cell_k: int = 5,
        max_result_rows: int = 50,
    ) -> None:
        self.bank = epsilon_bank
        self.cohort_id = cohort_id
        self.records = records
        self.min_cell_k = min_cell_k
        self.max_result_rows = max(1, int(max_result_rows))

    def execute_dp_query(
        self,
        researcher_id: str,
        query_type: str,
        *,
        column: str = "hba1c",
        group_by: str | None = None,
        raw_sql_attempt: str | None = None,
        epsilon: float = 0.5,
        clip_bounds: tuple[float, float] = (0.0, 20.0),
        quantile: float = 0.5,
        seed: int | None = None,
    ) -> dict[str, Any]:
        import duckdb  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        parsed_sql: dict[str, Any] | None = None
        if raw_sql_attempt is not None:
            parsed_sql = _validate_sandbox_sql(raw_sql_attempt)
            if parsed_sql is None:
                return {
                    "allowed": False,
                    "blocked_reason": "zero_export_row_exfiltration_blocked",
                    "epsilon_debited": 0.0,
                }

        # Resolve effective query specification from validated SQL or structured query_type
        if parsed_sql is not None:
            sql_fn = parsed_sql["func"]
            if sql_fn == "count" and parsed_sql["group_by"] is not None:
                eff_type = "group_count"
                eff_group = parsed_sql["group_by"]
                eff_col = parsed_sql["column"] or "*"
            elif sql_fn == "count":
                eff_type = "count"
                eff_col = parsed_sql["column"] or "*"
                eff_group = None
            elif sql_fn == "avg":
                eff_type = "mean"
                eff_col = parsed_sql["column"]
                eff_group = None
            elif sql_fn == "sum":
                eff_type = "sum"
                eff_col = parsed_sql["column"]
                eff_group = None
            elif sql_fn == "median":
                eff_type = "dp_median"
                eff_col = parsed_sql["column"]
                eff_group = None
            elif sql_fn == "quantile":
                eff_type = "dp_quantile"
                eff_col = parsed_sql["column"]
                quantile = float(parsed_sql["quantile"])
                eff_group = None
            else:
                return {
                    "allowed": False,
                    "blocked_reason": "zero_export_row_exfiltration_blocked",
                    "epsilon_debited": 0.0,
                }
        else:
            qtype = str(query_type or "").strip().lower()
            # Keep bare "median" unsupported for backward compatibility with legacy callers/tests;
            # expose DP median/quantile via 'dp_median', 'quantile', 'dp_quantile', or SQL MEDIAN/QUANTILE.
            if qtype not in ("count", "mean", "sum", "group_count", "dp_median", "quantile", "dp_quantile"):
                return {
                    "allowed": False,
                    "blocked_reason": f"unsupported_query_type:{query_type}",
                    "epsilon_debited": 0.0,
                }
            eff_type = "dp_quantile" if qtype == "quantile" else qtype
            eff_col = column
            eff_group = group_by

        if eff_type == "group_count" and not (isinstance(eff_group, str) and eff_group.strip() and _IDENT_RE.match(eff_group.strip())):
            return {
                "allowed": False,
                "blocked_reason": "missing_group_by_column",
                "epsilon_debited": 0.0,
            }
        if eff_type in ("mean", "sum", "dp_median", "dp_quantile"):
            if not (isinstance(eff_col, str) and _IDENT_RE.match(eff_col)):
                return {
                    "allowed": False,
                    "blocked_reason": "invalid_column_identifier",
                    "epsilon_debited": 0.0,
                }
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None.")
        if eff_type in ("mean", "sum", "dp_median", "dp_quantile"):
            if not isinstance(clip_bounds, (tuple, list)) or len(clip_bounds) != 2:
                raise ValueError("clip_bounds must be a finite (lo, hi) pair with hi > lo.")
            lo_raw, hi_raw = clip_bounds
            if (
                isinstance(lo_raw, bool)
                or isinstance(hi_raw, bool)
                or not isinstance(lo_raw, (int, float))
                or not isinstance(hi_raw, (int, float))
            ):
                raise ValueError("clip_bounds must contain numeric (lo, hi) bounds.")
            lo, hi = float(lo_raw), float(hi_raw)
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError("clip_bounds must be finite with hi > lo.")
        else:
            lo, hi = 0.0, 1.0

        eff_q = 0.5 if eff_type == "dp_median" else float(quantile)
        if eff_type in ("dp_median", "dp_quantile"):
            if isinstance(quantile, bool) or not (math.isfinite(eff_q) and 0.0 <= eff_q <= 1.0):
                raise ValueError("quantile must be finite and in [0.0, 1.0].")

        # Debit Epsilon Bank BEFORE returning any query output (raises on exhaustion or bad eps)
        balance = self.bank.debit(
            cohort_id=self.cohort_id,
            researcher_id=researcher_id,
            query_description=f"{eff_type}:{eff_col}:{eff_group}:{eff_q if eff_type == 'dp_quantile' else ''}",
            eps_cost=epsilon,
        )

        rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
        con = None
        try:
            con, available_cols, col_types = _duckdb_create_cohort_connection(self.records)
            engine_meta = {
                "duckdb_engine_used": True,
                "duckdb_version": str(duckdb.__version__),
                "zero_raw_rows_exported": True,
            }

            if eff_type == "count":
                if eff_col != "*" and eff_col in available_cols:
                    sql_exec = f'SELECT COUNT("{eff_col}") FROM cohort'
                else:
                    sql_exec = "SELECT COUNT(*) FROM cohort"
                row = con.execute(sql_exec).fetchmany(self.max_result_rows + 1)
                true_cnt = int(row[0][0]) if row else 0
                noisy = max(0, int(round(true_cnt + rng.laplace(0.0, 1.0 / epsilon))))
                return {
                    "allowed": True,
                    "query_type": "count",
                    "sql_executed": sql_exec,
                    "dp_result": noisy if noisy >= self.min_cell_k else f"<{self.min_cell_k} (suppressed)",
                    "epsilon_debited": epsilon,
                    "epsilon_bank": balance,
                    **engine_meta,
                }

            if eff_type == "mean":
                if eff_col not in available_cols or col_types.get(eff_col) != "DOUBLE":
                    return {
                        "allowed": True,
                        "query_type": "mean",
                        "column": eff_col,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                sql_exec = f'SELECT COUNT("{eff_col}"), AVG(LEAST(?, GREATEST(?, "{eff_col}"))) FROM cohort WHERE "{eff_col}" IS NOT NULL'
                row = con.execute(sql_exec, [hi, lo]).fetchmany(self.max_result_rows + 1)
                n_vals = int(row[0][0]) if row else 0
                if n_vals < self.min_cell_k or row[0][1] is None:
                    return {
                        "allowed": True,
                        "query_type": "mean",
                        "column": eff_col,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                true_mean = float(row[0][1])
                sens = (hi - lo) / float(n_vals)
                noisy_mean = float(true_mean + rng.laplace(0.0, sens / epsilon))
                return {
                    "allowed": True,
                    "query_type": "mean",
                    "column": eff_col,
                    "sql_executed": sql_exec,
                    "dp_result": round(float(np.clip(noisy_mean, lo, hi)), 4),
                    "epsilon_debited": epsilon,
                    "epsilon_bank": balance,
                    **engine_meta,
                }

            if eff_type == "sum":
                if eff_col not in available_cols or col_types.get(eff_col) != "DOUBLE":
                    return {
                        "allowed": True,
                        "query_type": "sum",
                        "column": eff_col,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                sql_exec = f'SELECT COUNT("{eff_col}"), SUM(LEAST(?, GREATEST(?, "{eff_col}"))) FROM cohort WHERE "{eff_col}" IS NOT NULL'
                row = con.execute(sql_exec, [hi, lo]).fetchmany(self.max_result_rows + 1)
                n_vals = int(row[0][0]) if row else 0
                if n_vals < self.min_cell_k or row[0][1] is None:
                    return {
                        "allowed": True,
                        "query_type": "sum",
                        "column": eff_col,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                true_sum = float(row[0][1])
                sens = max(abs(hi), abs(lo), hi - lo)
                noisy_sum = float(true_sum + rng.laplace(0.0, sens / epsilon))
                return {
                    "allowed": True,
                    "query_type": "sum",
                    "column": eff_col,
                    "sql_executed": sql_exec,
                    "dp_result": round(float(np.clip(noisy_sum, n_vals * lo, n_vals * hi)), 4),
                    "epsilon_debited": epsilon,
                    "epsilon_bank": balance,
                    **engine_meta,
                }

            if eff_type in ("dp_median", "dp_quantile"):
                if eff_col not in available_cols or col_types.get(eff_col) != "DOUBLE":
                    return {
                        "allowed": True,
                        "query_type": eff_type,
                        "column": eff_col,
                        "quantile": eff_q,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                # Compute DuckDB aggregate metadata & ordered clipped values strictly inside sandbox memory
                # (values never leave the function — only the pure epsilon-DP Exponential Mechanism output is returned).
                meta_sql = (
                    f'SELECT COUNT("{eff_col}"), QUANTILE_CONT(LEAST(?, GREATEST(?, "{eff_col}")), ?) '
                    f'FROM cohort WHERE "{eff_col}" IS NOT NULL'
                )
                meta_row = con.execute(meta_sql, [hi, lo, eff_q]).fetchone()
                n_vals = int(meta_row[0]) if meta_row else 0
                if n_vals < self.min_cell_k:
                    return {
                        "allowed": True,
                        "query_type": eff_type,
                        "column": eff_col,
                        "quantile": eff_q,
                        "dp_result": None,
                        "suppressed_small_cell": True,
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                vals_rows = con.execute(
                    f'SELECT LEAST(?, GREATEST(?, "{eff_col}")) FROM cohort WHERE "{eff_col}" IS NOT NULL ORDER BY 1 ASC',
                    [hi, lo],
                ).fetchall()
                sorted_vals = [float(r[0]) for r in vals_rows]
                dp_val = _dp_exponential_quantile(sorted_vals, eff_q, lo, hi, epsilon, rng)
                return {
                    "allowed": True,
                    "query_type": eff_type,
                    "column": eff_col,
                    "quantile": eff_q,
                    "mechanism": "exponential_mechanism_dp_quantile",
                    "sql_executed": meta_sql,
                    "dp_result": dp_val,
                    "epsilon_debited": epsilon,
                    "epsilon_bank": balance,
                    **engine_meta,
                }

            if eff_type == "group_count" and eff_group:
                grp_col = eff_group.strip()
                if grp_col not in available_cols:
                    return {
                        "allowed": True,
                        "query_type": "group_count",
                        "group_by": grp_col,
                        "dp_result": {},
                        "epsilon_debited": epsilon,
                        "epsilon_bank": balance,
                        **engine_meta,
                    }
                sql_exec = f'SELECT COALESCE(CAST("{grp_col}" AS VARCHAR), \'Unknown\') AS grp, COUNT(*) FROM cohort GROUP BY 1'
                rows = con.execute(sql_exec).fetchmany(self.max_result_rows + 1)
                bounded = len(rows) > self.max_result_rows
                out_groups: dict[str, Any] = {}
                for grp, cnt in rows[: self.max_result_rows]:
                    noisy = max(0, int(round(int(cnt) + rng.laplace(0.0, 1.0 / epsilon))))
                    out_groups[str(grp)] = noisy if noisy >= self.min_cell_k else f"<{self.min_cell_k} (suppressed)"
                return {
                    "allowed": True,
                    "query_type": "group_count",
                    "group_by": grp_col,
                    "sql_executed": sql_exec,
                    "result_rows_bounded": bounded,
                    "dp_result": out_groups,
                    "epsilon_debited": epsilon,
                    "epsilon_bank": balance,
                    **engine_meta,
                }
        finally:
            if con is not None:
                con.close()

        return {"allowed": False, "blocked_reason": f"unsupported_query_type:{query_type}", "epsilon_debited": 0.0}
