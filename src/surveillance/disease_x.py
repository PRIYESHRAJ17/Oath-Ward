"""'Disease X' Unsupervised Zero-Day Novelty Radar (Layer 5 — Pillar #2).

Detects emerging, unnamed syndromic clusters across multiple hospitals BEFORE any ICD-10
code or diagnostic test exists:
  - Applies `StandardScaler` feature normalization + `LedoitWolf` covariance shrinkage for
    numerically stable Mahalanobis distance even on high-d / small-n symptom vectors.
  - Trains an unsupervised `IsolationForest` + shrunk Mahalanobis detector on scaled
    historical endemic baseline profiles.
  - Supports optional Gaussian DP noise (`dp_epsilon`, `dp_delta`) on aggregate symptom
    vectors/centroids before clustering/anomaly scoring, with optional `EpsilonBank` debit.
  - Supports `>= 2`-day consecutive persistence guard (`min_persistence_days=2`) when
    multi-day (T, d) hospital time-series arrays are supplied to suppress single-day spikes.
  - Flags a zero-day "Disease X" alert ONLY when BOTH statistical novelty exceeds threshold
    (and persists for `min_persistence_days` when multi-day data is provided) AND multi-hospital
    spatial concordance confirms it is not a single-clinic data glitch.
"""
from __future__ import annotations

import math
import secrets
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def _validate_dp_params(
    dp_epsilon: float | None,
    dp_delta: float,
    dp_sensitivity: float,
    dp_seed: int | None,
) -> tuple[float | None, float, float]:
    if dp_seed is not None and (isinstance(dp_seed, bool) or not isinstance(dp_seed, int)):
        raise ValueError("dp_seed must be an integer or None.")
    if dp_epsilon is None:
        return None, float(dp_delta), float(dp_sensitivity)
    if isinstance(dp_epsilon, bool) or not (
        isinstance(dp_epsilon, (int, float)) and math.isfinite(dp_epsilon) and dp_epsilon > 0.0
    ):
        raise ValueError("dp_epsilon must be finite and strictly positive (or None).")
    if isinstance(dp_delta, bool) or not (
        isinstance(dp_delta, (int, float)) and math.isfinite(dp_delta) and 0.0 < dp_delta < 1.0
    ):
        raise ValueError("dp_delta must be strictly in (0, 1).")
    if isinstance(dp_sensitivity, bool) or not (
        isinstance(dp_sensitivity, (int, float)) and math.isfinite(dp_sensitivity) and dp_sensitivity > 0.0
    ):
        raise ValueError("dp_sensitivity must be finite and strictly positive.")
    return float(dp_epsilon), float(dp_delta), float(dp_sensitivity)


def detect_disease_x_novelty(
    historical_endemic_vectors: np.ndarray,
    current_hospital_vectors: dict[str, np.ndarray],
    symptom_names: list[str] | None = None,
    *,
    mahalanobis_threshold: float = 4.2,
    min_concordant_hospitals: int = 2,
    min_persistence_days: int = 2,
    dp_epsilon: float | None = None,
    dp_delta: float = 1e-5,
    dp_sensitivity: float = 1.0,
    dp_seed: int | None = None,
    epsilon_bank: Any | None = None,
    cohort_id: str = "surveillance_disease_x",
    researcher_id: str = "system_surveillance",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run unsupervised zero-day 'Disease X' novelty detection across multi-hospital syndromic vectors.

    `current_hospital_vectors` values may be either:
      - 1D `(d,)` single-day aggregate symptom vectors (backward-compatible snapshot mode), or
      - 2D `(T, d)` consecutive daily aggregate symptom vectors, in which case at least
        `min_persistence_days` consecutive trailing days must be anomalous to trigger a hospital alert.
    """
    import numpy as np  # noqa: PLC0415
    from sklearn.covariance import LedoitWolf  # noqa: PLC0415
    from sklearn.ensemble import IsolationForest  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    if isinstance(min_persistence_days, bool) or not isinstance(min_persistence_days, int) or min_persistence_days < 1:
        raise ValueError("min_persistence_days must be an integer >= 1.")
    if isinstance(min_concordant_hospitals, bool) or not isinstance(min_concordant_hospitals, int) or min_concordant_hospitals < 1:
        raise ValueError("min_concordant_hospitals must be an integer >= 1.")

    eps_f, delta_f, sens_f = _validate_dp_params(dp_epsilon, dp_delta, dp_sensitivity, dp_seed)

    X_hist = np.asarray(historical_endemic_vectors, dtype=np.float64)
    if X_hist.ndim != 2 or X_hist.shape[0] < 15:
        raise ValueError("Need at least 15 historical syndromic baseline rows.")
    if not np.all(np.isfinite(X_hist)):
        raise ValueError("historical_endemic_vectors must contain only finite values.")

    d = X_hist.shape[1]
    labels = symptom_names or [f"syndrome_{i}" for i in range(d)]

    # Pre-validate ALL hospital vectors BEFORE debiting EpsilonBank so bad inputs never burn budget
    validated_hospitals: list[tuple[str, np.ndarray, bool]] = []
    saw_multiday = False
    saw_snapshot = False
    for hosp_id, vec in current_hospital_vectors.items():
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size != d:
                raise ValueError(f"Hospital '{hosp_id}' vector length {arr.size} != expected {d}.")
            seq = arr.reshape(1, d)
            is_multiday = False
            saw_snapshot = True
        elif arr.ndim == 2:
            if arr.shape[1] != d or arr.shape[0] < 1:
                raise ValueError(f"Hospital '{hosp_id}' series shape {arr.shape} incompatible with d={d}.")
            seq = arr
            is_multiday = True
            saw_multiday = True
        else:
            raise ValueError(f"Hospital '{hosp_id}' input must be 1D (d,) or 2D (T, d).")
        if not np.all(np.isfinite(seq)):
            raise ValueError(f"Hospital '{hosp_id}' vector contains non-finite values.")
        validated_hospitals.append((hosp_id, seq, is_multiday))

    # Optional EpsilonBank debit BEFORE DP noise generation / scoring
    dp_debited = False
    dp_sigma = 0.0
    dp_rng = None
    if eps_f is not None:
        if epsilon_bank is not None:
            epsilon_bank.debit(cohort_id, researcher_id, "disease_x_novelty_radar", eps_f, delta_cost=delta_f)
            dp_debited = True
        dp_sigma = sens_f * math.sqrt(2.0 * math.log(1.25 / delta_f)) / eps_f
        dp_rng = np.random.default_rng(dp_seed if dp_seed is not None else secrets.randbits(128))

    # 1. Standardize symptom dimensions (handles heterogeneous clinical scales & zero-var columns)
    scaler = StandardScaler()
    X_hist_s = scaler.fit_transform(X_hist)

    # 2. Fit unsupervised IsolationForest on scaled historical endemic profiles
    iso = IsolationForest(n_estimators=100, contamination=0.03, random_state=seed)
    iso.fit(X_hist_s)

    # 3. Fit Ledoit-Wolf shrinkage covariance estimator on scaled baseline for stable Mahalanobis
    lw = LedoitWolf(store_precision=True, assume_centered=False)
    lw.fit(X_hist_s)
    mu_s = lw.location_.copy()
    if dp_rng is not None:
        # Add Gaussian DP noise to historical centroid (L2 sensitivity scaled by 1/n_hist)
        centroid_sigma = dp_sigma / math.sqrt(float(X_hist_s.shape[0]))
        mu_s = mu_s + dp_rng.normal(0.0, centroid_sigma, size=d)

    # Guard degenerate constant-column baselines without 1e6x inverse amplification of DP noise:
    # assign unit baseline variance (1.0 in standardized space) to zero-variance columns.
    cov = lw.covariance_.copy()
    zero_var_mask = scaler.var_ <= 1e-12
    if np.any(zero_var_mask):
        cov[zero_var_mask, :] = 0.0
        cov[:, zero_var_mask] = 0.0
        cov[np.diag_indices(d)] = np.where(zero_var_mask, 1.0, cov[np.diag_indices(d)])
        cov_inv = np.linalg.pinv(cov, rcond=1e-6)
    elif not np.all(np.isfinite(cov)) or float(np.min(np.linalg.eigvalsh(cov))) <= 1e-8:
        cov_inv = np.linalg.pinv(cov + np.eye(d, dtype=np.float64) * 1e-3, rcond=1e-6)
    else:
        cov_inv = lw.precision_

    hospital_reports: list[dict[str, Any]] = []
    anomalous_hospitals: list[str] = []
    driver_accum = np.zeros(d, dtype=np.float64)

    for hosp_id, seq, is_multiday in validated_hospitals:

        # Apply optional Gaussian DP noise to raw aggregate symptom vectors before scaling/scoring
        if dp_rng is not None:
            seq_in = seq + dp_rng.normal(0.0, dp_sigma, size=seq.shape)
        else:
            seq_in = seq

        seq_s = scaler.transform(seq_in)
        day_flags: list[bool] = []
        day_mahals: list[float] = []
        day_iso_scores: list[float] = []

        for t_idx in range(seq_s.shape[0]):
            v_s = seq_s[t_idx]
            diff = v_s - mu_s
            mahal = float(math.sqrt(max(0.0, float(diff @ cov_inv @ diff))))
            iso_score = float(-iso.score_samples(v_s.reshape(1, d))[0])
            iso_pred = int(iso.predict(v_s.reshape(1, d))[0])
            day_flags.append(bool(mahal >= mahalanobis_threshold and iso_pred == -1))
            day_mahals.append(mahal)
            day_iso_scores.append(iso_score)

        # Count consecutive trailing anomalous days
        consec_days = 0
        for flag in reversed(day_flags):
            if flag:
                consec_days += 1
            else:
                break

        latest_novel = day_flags[-1]
        if is_multiday:
            is_novel = bool(consec_days >= min_persistence_days)
            persistence_passed = is_novel
        else:
            is_novel = latest_novel
            persistence_passed = latest_novel

        if is_novel:
            anomalous_hospitals.append(hosp_id)
            driver_accum += np.abs(seq_s[-1] - mu_s)

        hospital_reports.append(
            {
                "hospital_id": hosp_id,
                "mahalanobis_distance": round(day_mahals[-1], 3),
                "isolation_anomaly_score": round(day_iso_scores[-1], 4),
                "days_evaluated": int(seq_s.shape[0]),
                "consecutive_anomalous_days": consec_days,
                "latest_day_anomalous": latest_novel,
                "persistence_guard_passed": persistence_passed,
                "is_novel_cluster": is_novel,
            }
        )

    if saw_multiday and saw_snapshot:
        persistence_mode = "mixed"
    elif saw_multiday:
        persistence_mode = f"consecutive_trailing_{min_persistence_days}d"
    else:
        persistence_mode = "single_snapshot_unverified"

    concordant = len(anomalous_hospitals) >= min_concordant_hospitals
    top_drivers: list[dict[str, Any]] = []
    if anomalous_hospitals:
        mean_z = driver_accum / len(anomalous_hospitals)
        top_idx = np.argsort(mean_z)[::-1][:3]
        top_drivers = [
            {"symptom": labels[i], "mean_z_deviation": round(float(mean_z[i]), 2)}
            for i in top_idx
        ]

    return {
        "radar": "OathWard-Disease-X-ZeroDay-Unsupervised-Radar",
        "feature_scaling": "StandardScaler",
        "covariance_estimator": "LedoitWolf",
        "ledoit_wolf_shrinkage": round(float(lw.shrinkage_), 4),
        "dp_applied": eps_f is not None,
        "dp_epsilon": eps_f,
        "dp_delta": delta_f if eps_f is not None else None,
        "dp_sigma": round(dp_sigma, 4) if eps_f is not None else 0.0,
        "dp_debited": dp_debited,
        "min_persistence_days": min_persistence_days,
        "persistence_check_mode": persistence_mode,
        "hospitals_monitored": len(current_hospital_vectors),
        "anomalous_hospitals_count": len(anomalous_hospitals),
        "anomalous_hospitals": anomalous_hospitals,
        "multi_hospital_concordance": concordant,
        "disease_x_alert": bool(concordant),
        "severity": "CRITICAL_ZERO_DAY_NOVELTY" if concordant else "BASELINE_ENDEMIC",
        "top_novel_syndrome_drivers": top_drivers,
        "hospital_scores": hospital_reports,
        "zero_pii_shared": True,
    }
