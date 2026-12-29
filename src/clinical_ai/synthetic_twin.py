"""Differentially Private Synthetic Clinical Twin & MIA-EPT (A12) Certification (Layer 3).

Generates `(epsilon, delta)`-DP synthetic clinical cohorts using:
  - Analytic Gaussian Mechanism calibration (Balle & Wang, ICML 2018) for continuous moments
    (DP mean vector + DP positive-semidefinite covariance matrix via eigenvalue clipping).
  - Laplace DP histogram synthesis for discrete/categorical columns (`categorical_cols`).
  - Explicit privacy warning when `public_bounds=None` and fail-closed `require_public_bounds=True` opt-in.
  - Real `MIA-EPT` (1-NN DCR ratio) AND Shadow-Model Attribute Inference Audit.
Heavy numerical libraries are lazily imported inside functions for < 2.0s cold boot.
"""
from __future__ import annotations

import math
import secrets
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import numpy as np


def _std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _exp_eps_times_norm_cdf_neg(eps: float, x: float) -> float:
    """Numerically stable computation of exp(eps) * Phi(-x) for x >= 0 avoiding overflow for large eps."""
    if eps <= 50.0:
        return math.exp(eps) * _std_norm_cdf(-x)
    # Phi(-x) = 0.5 * erfc(x / sqrt(2)) = 0.5 * exp(-x^2 / 2) * erfcx(x / sqrt(2)).
    # Lazily use scipy.special.erfcx for exact machine-precision DP calibration at high epsilon.
    z = x / math.sqrt(2.0)
    log_term = eps - 0.5 * x * x
    if log_term > 700.0:
        return float("inf")
    if z > 0.0:
        try:
            from scipy.special import erfcx

            return 0.5 * math.exp(log_term) * float(erfcx(z))
        except ImportError:
            # Lower bound on erfcx(z) (Abramowitz & Stegun 7.1.13) is conservative:
            # minimizing the subtracted term e^eps * Phi(-x) never underestimates delta.
            lb_erfcx = (2.0 / math.sqrt(math.pi)) / (z + math.sqrt(z * z + 2.0))
            return 0.5 * math.exp(log_term) * lb_erfcx
    return math.exp(eps) * _std_norm_cdf(-x)


def analytic_gaussian_sigma(epsilon: float, delta: float, sensitivity: float = 1.0) -> float:
    """Exact Analytic Gaussian Mechanism calibration (Balle & Wang, ICML 2018 Algorithm 1).

    Finds the minimal Gaussian noise standard deviation `sigma` satisfying exact
    `(epsilon, delta)`-DP for any `epsilon > 0`, `0 < delta < 1`, and L2 `sensitivity >= 0`.
    """
    if (
        isinstance(epsilon, bool)
        or isinstance(delta, bool)
        or isinstance(sensitivity, bool)
        or not (isinstance(epsilon, (int, float)) and math.isfinite(epsilon) and epsilon > 0.0)
        or not (isinstance(delta, (int, float)) and math.isfinite(delta) and 0.0 < delta < 1.0)
        or not (isinstance(sensitivity, (int, float)) and math.isfinite(sensitivity) and sensitivity >= 0.0)
    ):
        raise ValueError("epsilon > 0, 0 < delta < 1, and sensitivity >= 0 required (finite non-boolean).")
    if sensitivity == 0.0:
        return 0.0

    eps = float(epsilon)
    dlt = float(delta)
    sens = float(sensitivity)

    delta_0 = _std_norm_cdf(0.0) - _exp_eps_times_norm_cdf_neg(eps, math.sqrt(2.0 * eps))

    if dlt >= delta_0:
        def _b_plus(v: float) -> float:
            return _std_norm_cdf(math.sqrt(eps * v)) - _exp_eps_times_norm_cdf_neg(eps, math.sqrt(eps * (v + 2.0)))

        lo = 0.0
        hi = 1.0
        while _b_plus(hi) < dlt and hi < 1e12:
            hi *= 2.0
        for _ in range(96):
            mid = 0.5 * (lo + hi)
            if _b_plus(mid) < dlt:
                lo = mid
            else:
                hi = mid
        v_star = hi
        alpha = math.sqrt(1.0 + v_star / 2.0) - math.sqrt(v_star / 2.0)
    else:
        def _b_minus(u: float) -> float:
            return _std_norm_cdf(-math.sqrt(eps * u)) - _exp_eps_times_norm_cdf_neg(eps, math.sqrt(eps * (u + 2.0)))

        lo = 0.0
        hi = 1.0
        while _b_minus(hi) > dlt and hi < 1e12:
            hi *= 2.0
        for _ in range(96):
            mid = 0.5 * (lo + hi)
            if _b_minus(mid) > dlt:
                lo = mid
            else:
                hi = mid
        u_star = hi
        alpha = math.sqrt(1.0 + u_star / 2.0) + math.sqrt(u_star / 2.0)

    return (alpha * sens) / math.sqrt(2.0 * eps)


def _synthesize_dp_categorical_columns(
    X_cat: "np.ndarray",
    epsilon_cat: float,
    out_n: int,
    rng: "np.random.Generator",
    domains: dict[int, list[Any]] | None = None,
    col_indices: list[int] | None = None,
) -> tuple["np.ndarray", dict[str, Any]]:
    """Synthesize discrete/categorical columns using Laplace DP histograms (sensitivity = 1)."""
    import numpy as np

    n, m = X_cat.shape
    orig_indices = col_indices or list(range(m))
    col_domains: list[list[float]] = []
    for j in range(m):
        orig_j = orig_indices[j]
        if domains and orig_j in domains:
            dom = [float(v) for v in domains[orig_j]]
        else:
            dom = sorted({float(v) for v in X_cat[:, j].tolist()})
        if not dom:
            dom = [0.0]
        col_domains.append(dom)

    # Check if joint Cartesian histogram is compact enough (<= 64 cells) to preserve correlations
    total_cells = 1
    for dom in col_domains:
        total_cells *= len(dom)

    out_cat = np.zeros((out_n, m), dtype=np.float64)
    if 1 < m <= 3 and total_cells <= 64:
        import itertools

        combos = list(itertools.product(*col_domains))
        combo_to_idx = {c: idx for idx, c in enumerate(combos)}
        counts = np.zeros(len(combos), dtype=np.float64)
        for row in X_cat:
            key = tuple(min(col_domains[j], key=lambda v: abs(v - float(row[j]))) for j in range(m))
            counts[combo_to_idx[key]] += 1.0
        noisy = np.maximum(0.0, counts + rng.laplace(0.0, 1.0 / epsilon_cat, size=len(combos)))
        s_noisy = float(np.sum(noisy))
        probs = (noisy / s_noisy) if s_noisy > 0.0 else np.full(len(combos), 1.0 / len(combos))
        sampled_idx = rng.choice(len(combos), size=out_n, p=probs)
        for r_i, c_idx in enumerate(sampled_idx):
            out_cat[r_i, :] = combos[int(c_idx)]
        mode = "joint_laplace_dp_histogram"
    else:
        eps_per_col = epsilon_cat / max(1, m)
        for j in range(m):
            dom = col_domains[j]
            val_to_idx = {v: idx for idx, v in enumerate(dom)}
            counts = np.zeros(len(dom), dtype=np.float64)
            for v in X_cat[:, j]:
                nearest = min(dom, key=lambda dval: abs(dval - float(v)))
                counts[val_to_idx[nearest]] += 1.0
            noisy = np.maximum(0.0, counts + rng.laplace(0.0, 1.0 / eps_per_col, size=len(dom)))
            s_noisy = float(np.sum(noisy))
            probs = (noisy / s_noisy) if s_noisy > 0.0 else np.full(len(dom), 1.0 / len(dom))
            sampled = rng.choice(len(dom), size=out_n, p=probs)
            out_cat[:, j] = np.array([dom[int(k)] for k in sampled], dtype=np.float64)
        mode = "per_column_laplace_dp_histogram"

    return out_cat, {
        "method": mode,
        "categorical_cols": orig_indices,
        "epsilon_categorical": round(float(epsilon_cat), 4),
        "n_rows": int(n),
    }


def generate_dp_synthetic_twin(
    X_train: "np.ndarray",
    epsilon: float = 1.5,
    delta: float = 1e-5,
    n_synth: int | None = None,
    seed: int | None = None,
    public_bounds: tuple["np.ndarray", "np.ndarray"] | None = None,
    *,
    require_public_bounds: bool = False,
    categorical_cols: Sequence[int] | None = None,
    categorical_domains: dict[int, list[Any]] | None = None,
    use_analytic_gaussian: bool = True,
) -> tuple["np.ndarray", dict[str, Any]]:
    """Synthesize a `(epsilon, delta)`-DP tabular clinical twin using Analytic Gaussian moments + DP categoricals."""
    import numpy as np

    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X_train must be a non-empty 2D array.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_train must contain only finite values.")
    n, d = X.shape
    out_n = int(n_synth or n)
    if (
        isinstance(epsilon, bool)
        or isinstance(delta, bool)
        or not (isinstance(epsilon, (int, float)) and math.isfinite(epsilon) and epsilon > 0)
        or not (isinstance(delta, (int, float)) and math.isfinite(delta) and 0.0 < delta < 1.0)
    ):
        raise ValueError("epsilon > 0 and 0 < delta < 1 required (finite non-boolean).")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an integer or None.")
    if require_public_bounds and public_bounds is None:
        raise ValueError(
            "public_bounds is required when require_public_bounds=True to prevent raw percentile range leakage."
        )

    cat_cols = sorted({int(c) for c in (categorical_cols or [])})
    for c in cat_cols:
        if c < 0 or c >= d:
            raise ValueError(f"categorical_cols index {c} out of range [0, {d}).")
    missing_cat_domains = [c for c in cat_cols if not (categorical_domains and c in categorical_domains)]
    if require_public_bounds and missing_cat_domains:
        raise ValueError(
            f"categorical_domains is required for categorical_cols {missing_cat_domains} "
            "when require_public_bounds=True to prevent raw domain leakage."
        )
    cont_cols = [j for j in range(d) if j not in set(cat_cols)]

    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    X_synth = np.zeros((out_n, d), dtype=np.float64)

    bounds_warning: str | None = None
    bounds_source = "caller_public_bounds"
    if public_bounds is not None:
        lo_all = np.asarray(public_bounds[0], dtype=np.float64)
        hi_all = np.asarray(public_bounds[1], dtype=np.float64)
        if lo_all.shape != (d,) or hi_all.shape != (d,):
            raise ValueError(f"public_bounds arrays must have shape ({d},).")
        if not (np.all(np.isfinite(lo_all)) and np.all(np.isfinite(hi_all))):
            raise ValueError("public_bounds arrays must contain only finite values.")
        if np.any(hi_all < lo_all):
            raise ValueError("public_bounds upper values must be >= lower values.")
    else:
        lo_all = np.percentile(X, 1, axis=0)
        hi_all = np.percentile(X, 99, axis=0)
        bounds_source = "empirical_percentile_fallback_leaky"
        bounds_warning = (
            "WARNING: public_bounds not provided; empirical 1st/99th percentiles computed from raw data "
            "may leak boundary information. Supply domain public_bounds or set require_public_bounds=True."
        )
    if missing_cat_domains:
        cat_warn = (
            f"WARNING: categorical_domains omitted for columns {missing_cat_domains}; "
            "empirical unique values from raw data may leak domain membership."
        )
        bounds_warning = f"{bounds_warning} {cat_warn}" if bounds_warning else cat_warn
    span_all = np.where((hi_all - lo_all) > 1e-6, hi_all - lo_all, 1.0)

    cat_meta: dict[str, Any] | None = None
    if cat_cols:
        eps_cat = float(epsilon) if not cont_cols else 0.25 * float(epsilon)
        eps_cont = float(epsilon) - eps_cat
        cat_synth, cat_meta = _synthesize_dp_categorical_columns(
            X[:, cat_cols],
            eps_cat,
            out_n,
            rng,
            domains=categorical_domains,
            col_indices=cat_cols,
        )
        X_synth[:, cat_cols] = cat_synth
    else:
        eps_cont = float(epsilon)

    sigma_mu = 0.0
    sigma_cov = 0.0
    classical_sigma_mu = 0.0
    mechanism_name = "laplace_dp_histogram_only"

    if cont_cols:
        Xc = X[:, cont_cols]
        dc = len(cont_cols)
        lo = lo_all[cont_cols]
        hi = hi_all[cont_cols]
        span = span_all[cont_cols]
        Xn = np.clip((Xc - lo) / span, 0.0, 1.0)

        eps_mu = 0.4 * eps_cont
        eps_cov = 0.6 * eps_cont
        delta_half = max(1e-12, delta / 2.0)

        sens_mu = math.sqrt(dc) / max(1, n)
        sens_cov = float(dc) / max(1, n)

        classical_sigma_mu = sens_mu * math.sqrt(2.0 * math.log(1.25 / delta_half)) / eps_mu
        if use_analytic_gaussian:
            sigma_mu = analytic_gaussian_sigma(eps_mu, delta_half, sens_mu)
            sigma_cov = analytic_gaussian_sigma(eps_cov, delta_half, sens_cov)
            mechanism_name = "analytic_gaussian_balle_wang_2018"
        else:
            sigma_mu = classical_sigma_mu
            sigma_cov = sens_cov * math.sqrt(2.0 * math.log(1.25 / delta_half)) / eps_cov
            mechanism_name = "classical_gaussian"

        dp_mean = np.clip(np.mean(Xn, axis=0) + rng.normal(0.0, sigma_mu, size=dc), 0.0, 1.0)
        if Xn.shape[0] < 2:
            cov_raw = np.zeros((dc, dc), dtype=np.float64)
        else:
            cov_raw = np.cov(Xn, rowvar=False)
            if cov_raw.ndim == 0:
                cov_raw = np.array([[float(cov_raw)]])
        triu_noise = np.triu(rng.normal(0.0, sigma_cov, size=(dc, dc)))
        sym_noise = triu_noise + triu_noise.T - np.diag(np.diag(triu_noise))
        dp_cov = cov_raw + sym_noise

        eigvals, eigvecs = np.linalg.eigh(dp_cov)
        eigvals_clipped = np.maximum(eigvals, 1e-4)
        dp_cov_psd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

        synth_norm = np.clip(rng.multivariate_normal(dp_mean, dp_cov_psd, size=out_n), 0.0, 1.0)
        X_synth[:, cont_cols] = synth_norm * span + lo

    mean_err = float(np.mean(np.abs(np.mean(X, axis=0) - np.mean(X_synth, axis=0)) / (span_all + 1e-8)))
    meta: dict[str, Any] = {
        "n_train": int(n),
        "n_synthetic": int(out_n),
        "n_features": int(d),
        "epsilon": round(float(epsilon), 4),
        "delta": float(delta),
        "mechanism": mechanism_name,
        "sigma_mean": round(sigma_mu, 5),
        "sigma_cov": round(sigma_cov, 5),
        "classical_sigma_mean": round(classical_sigma_mu, 5),
        "bounds_source": bounds_source,
        "bounds_privacy_warning": bounds_warning,
        "normalized_marginal_mean_error": round(mean_err, 4),
    }
    if cat_meta is not None:
        meta["categorical_synthesis"] = cat_meta
    return X_synth, meta


def run_attribute_inference_audit(
    X_members: "np.ndarray",
    X_non_members: "np.ndarray",
    X_synthetic: "np.ndarray",
    *,
    sensitive_col: int = -1,
    quasi_cols: list[int] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Shadow-model attribute inference attack testing whether the DP twin leaks member sensitive attributes."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    M = np.asarray(X_members, dtype=np.float64)
    NM = np.asarray(X_non_members, dtype=np.float64)
    S = np.asarray(X_synthetic, dtype=np.float64)
    d = S.shape[1]
    if d < 2:
        return {
            "evaluated": False,
            "reason": "requires_at_least_2_columns",
            "attribute_inference_defended": True,
        }
    s_col = sensitive_col if sensitive_col >= 0 else (d + sensitive_col)
    q_cols = [c for c in (quasi_cols if quasi_cols is not None else list(range(d))) if c != s_col]

    # Binarize target if continuous (> 6 distinct values), otherwise keep integer classes
    s_vals = S[:, s_col]
    uniq_s = np.unique(np.round(s_vals, 6))
    if len(uniq_s) > 6:
        thresh = float(np.median(s_vals))
        y_syn = (s_vals >= thresh).astype(int)
        y_mem = (M[:, s_col] >= thresh).astype(int)
        y_non = (NM[:, s_col] >= thresh).astype(int)
    else:
        y_syn = np.round(s_vals).astype(int)
        y_mem = np.round(M[:, s_col]).astype(int)
        y_non = np.round(NM[:, s_col]).astype(int)

    # Majority class fallback if synthetic twin collapsed target to single class
    uniq_cls = np.unique(y_syn)
    if len(uniq_cls) < 2:
        maj = int(uniq_cls[0])
        acc_m = float(np.mean(y_mem == maj))
        acc_nm = float(np.mean(y_non == maj))
        adv = abs(acc_m - acc_nm)
        return {
            "evaluated": True,
            "sensitive_col": s_col,
            "member_attr_accuracy": round(acc_m, 4),
            "non_member_attr_accuracy": round(acc_nm, 4),
            "attribute_inference_advantage": round(adv, 4),
            "member_attr_auroc": 0.5,
            "non_member_attr_auroc": 0.5,
            "auroc_gap": 0.0,
            "attribute_inference_defended": bool(adv <= 0.15),
        }

    Xs = S[:, q_cols]
    mu = np.mean(Xs, axis=0)
    sd = np.std(Xs, axis=0) + 1e-8
    clf = LogisticRegression(max_iter=300, random_state=seed)
    clf.fit((Xs - mu) / sd, y_syn)

    Xm = (M[:, q_cols] - mu) / sd
    Xnm = (NM[:, q_cols] - mu) / sd
    pred_m = clf.predict(Xm)
    pred_nm = clf.predict(Xnm)
    acc_m = float(np.mean(pred_m == y_mem))
    acc_nm = float(np.mean(pred_nm == y_non))
    adv = abs(acc_m - acc_nm)

    auroc_m = 0.5
    auroc_nm = 0.5
    if len(uniq_cls) == 2:
        prob_m = clf.predict_proba(Xm)[:, 1]
        prob_nm = clf.predict_proba(Xnm)[:, 1]
        if len(np.unique(y_mem)) == 2:
            auroc_m = float(roc_auc_score(y_mem, prob_m))
        if len(np.unique(y_non)) == 2:
            auroc_nm = float(roc_auc_score(y_non, prob_nm))
    auroc_gap = abs(auroc_m - auroc_nm)

    return {
        "evaluated": True,
        "sensitive_col": s_col,
        "member_attr_accuracy": round(acc_m, 4),
        "non_member_attr_accuracy": round(acc_nm, 4),
        "attribute_inference_advantage": round(adv, 4),
        "member_attr_auroc": round(auroc_m, 4),
        "non_member_attr_auroc": round(auroc_nm, 4),
        "auroc_gap": round(auroc_gap, 4),
        "attribute_inference_defended": bool(adv <= 0.15 and auroc_gap <= 0.15),
    }


def run_mia_ept_audit(
    X_members: "np.ndarray",
    X_non_members: "np.ndarray",
    X_synthetic: "np.ndarray",
    *,
    sensitive_col: int | None = None,
    quasi_cols: list[int] | None = None,
    include_attribute_inference: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """A12 Membership Inference Attack Empirical Privacy Test (MIA-EPT) + Attribute Inference Audit."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    M = np.asarray(X_members, dtype=np.float64)
    NM = np.asarray(X_non_members, dtype=np.float64)
    S = np.asarray(X_synthetic, dtype=np.float64)

    mu = np.mean(S, axis=0)
    sd = np.std(S, axis=0) + 1e-8
    Mn = (M - mu) / sd
    NMn = (NM - mu) / sd
    Sn = (S - mu) / sd

    def _min_dists(A: "np.ndarray") -> "np.ndarray":
        dists = np.sqrt(np.maximum(0.0, np.sum((A[:, None, :] - Sn[None, :, :]) ** 2, axis=2)))
        return np.min(dists, axis=1)

    d_mem = _min_dists(Mn)
    d_non = _min_dists(NMn)

    labels = np.concatenate([np.ones(len(d_mem), dtype=int), np.zeros(len(d_non), dtype=int)])
    scores = np.concatenate([-d_mem, -d_non])
    auroc = float(roc_auc_score(labels, scores))
    advantage = abs(auroc - 0.5) * 2.0  # Yeom-style empirical advantage in [0, 1]

    res: dict[str, Any] = {
        "mia_auroc": round(auroc, 4),
        "mia_advantage": round(advantage, 4),
        "mean_dcr_members": round(float(np.mean(d_mem)), 4),
        "mean_dcr_non_members": round(float(np.mean(d_non)), 4),
        "dcr_ratio": round(float(np.mean(d_mem) / max(1e-9, float(np.mean(d_non)))), 4),
        "a12_mia_ept_certified": bool(0.38 <= auroc <= 0.60),
    }
    if include_attribute_inference and S.shape[1] >= 2:
        eff_col = sensitive_col if sensitive_col is not None else (3 if S.shape[1] >= 4 else -1)
        res["attribute_inference_audit"] = run_attribute_inference_audit(
            M,
            NM,
            S,
            sensitive_col=eff_col,
            quasi_cols=quasi_cols,
            seed=seed,
        )
    return res
