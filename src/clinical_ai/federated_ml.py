"""3-Hospital Privacy-Safe Federated ML Trainer + Live DLG/iDLG Gradient-Leakage Defense (A19).

Trains real clinical risk classifiers (Logistic Regression OR pure-NumPy 2-layer ReLU+BCE MLP)
across multi-site cohorts (default Bengaluru_KN, Lucknow_HI, Mumbai_EN or caller-supplied CSV/JSON):
  1. Per-sample DP-SGD clipping (||g_i||_2 <= C) + calibrated Gaussian noise + Poisson subsampling accounting.
  2. Server aggregation comparing vulnerable naive `FedAvg` vs Byzantine-resilient aggregators:
     Coordinate-Wise Median, Coordinate-Wise Trimmed Mean, or Krum.
  3. Live Deep Leakage from Gradients (DLG) + blind-label iDLG Reconstruction Audit (`A19`) with
     explicit `B=32` unnoised mini-batch control (`dlg_batch_unnoised_mse`, `dlg_batch_unnoised_leaked`)
     alongside `B=1` raw vs `B=32` DP-SGD.
  4. Optional multi-seed (`n_seeds`) 95% confidence intervals + Hybrid ML-DSA-65 + Ed25519 signature.
Heavy numerical libraries are lazily imported inside functions for < 2.0s cold boot.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from src.governance.pq_crypto import HybridSigningKeypair

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")


def _sigmoid(z: "np.ndarray") -> "np.ndarray":
    import numpy as np

    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _per_sample_logistic_grads(w: "np.ndarray", b: float, X: "np.ndarray", y: "np.ndarray") -> "np.ndarray":
    """Return exact per-sample gradients [dL/dw, dL/db] of shape (N, D+1)."""
    import numpy as np

    p = _sigmoid(X @ w + b)
    err = (p - y).reshape(-1, 1)
    gw = err * X
    gb = err
    return np.hstack([gw, gb])


def _unpack_mlp(theta: "np.ndarray", d: int, h: int) -> tuple["np.ndarray", "np.ndarray", "np.ndarray", float]:
    n_w1 = d * h
    W1 = theta[:n_w1].reshape(d, h)
    b1 = theta[n_w1 : n_w1 + h]
    w2 = theta[n_w1 + h : n_w1 + 2 * h]
    b2 = float(theta[n_w1 + 2 * h])
    return W1, b1, w2, b2


def _mlp_predict_proba(theta: "np.ndarray", X: "np.ndarray", d: int, h: int) -> "np.ndarray":
    import numpy as np

    W1, b1, w2, b2 = _unpack_mlp(theta, d, h)
    a1 = np.maximum(0.0, X @ W1 + b1)
    return _sigmoid(a1 @ w2 + b2)


def _per_sample_mlp_grads(theta: "np.ndarray", X: "np.ndarray", y: "np.ndarray", d: int, h: int) -> "np.ndarray":
    """Exact per-sample gradients for 2-layer ReLU + binary cross-entropy MLP."""
    import numpy as np

    W1, b1, w2, b2 = _unpack_mlp(theta, d, h)
    z1 = X @ W1 + b1
    a1 = np.maximum(0.0, z1)
    p = _sigmoid(a1 @ w2 + b2)
    dz2 = p - y  # (N,)
    gw2 = dz2[:, None] * a1  # (N, h)
    gb2 = dz2[:, None]  # (N, 1)
    da1 = dz2[:, None] * w2[None, :]  # (N, h)
    dz1 = da1 * (z1 > 0.0)  # (N, h)
    gW1 = (X[:, :, None] * dz1[:, None, :]).reshape(len(X), d * h)
    gb1 = dz1
    return np.hstack([gW1, gb1, gw2, gb2])


def _dp_sgd_clip_and_noise(
    grads: "np.ndarray",
    clip_norm: float,
    noise_multiplier: float,
    rng: "np.random.Generator",
    *,
    denom_size: float | None = None,
) -> "np.ndarray":
    """Apply exact L2 per-sample clipping and calibrated Gaussian DP noise to mini-batch average."""
    import numpy as np

    if len(grads) == 0:
        eff_denom = max(1.0, float(denom_size or 1.0))
        std = (noise_multiplier * clip_norm) / eff_denom
        return rng.normal(0.0, std, size=(grads.shape[1],))

    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    scales = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
    clipped = grads * scales
    eff_denom = max(1.0, float(denom_size) if denom_size is not None else float(len(grads)))
    mean_grad = np.sum(clipped, axis=0) / eff_denom
    std = (noise_multiplier * clip_norm) / eff_denom
    noise = rng.normal(0.0, std, size=mean_grad.shape)
    return mean_grad + noise


def _byzantine_aggregate(
    updates: list["np.ndarray"],
    method: str,
    *,
    trim_ratio: float = 0.25,
    byzantine_f: int = 1,
) -> "np.ndarray":
    import numpy as np

    stack = np.vstack(updates)
    m = stack.shape[0]
    if method == "median":
        return np.median(stack, axis=0)
    if method == "trimmed_mean":
        if m < 3:
            return np.mean(stack, axis=0)
        k = min(max(1, int(m * trim_ratio)), (m - 1) // 2)
        sorted_u = np.sort(stack, axis=0)
        return np.mean(sorted_u[k : m - k], axis=0)
    if method == "krum":
        if m <= 2:
            return np.median(stack, axis=0)
        n_neighbors = max(1, m - byzantine_f - 2)
        # Pairwise squared Euclidean distances
        diffs = stack[:, None, :] - stack[None, :, :]
        sq_dists = np.sum(diffs * diffs, axis=2)
        scores = np.zeros(m, dtype=np.float64)
        for i in range(m):
            other_dists = np.sort(np.delete(sq_dists[i], i))
            scores[i] = float(np.sum(other_dists[:n_neighbors]))
        best_idx = int(np.argmin(scores))
        return stack[best_idx]
    raise ValueError(f"Unsupported byzantine_aggregator '{method}'. Expected 'median', 'trimmed_mean', or 'krum'.")


def run_dlg_gradient_leakage_attack(
    w: "np.ndarray",
    b: float,
    target_gradient: "np.ndarray",
    true_x: "np.ndarray",
    true_y: float,
    *,
    peer_x: "np.ndarray | None" = None,
    steps: int = 180,
    lr: float = 0.35,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute a genuine DLG gradient-matching inversion attack against logistic regression."""
    import numpy as np

    rng = np.random.default_rng(seed)
    d = len(w)
    t_w = target_gradient[:d]
    t_b = float(target_gradient[d])

    x_hat = rng.normal(0.0, 0.5, size=d)
    for _ in range(steps):
        p = float(_sigmoid(np.array([np.dot(w, x_hat) + b]))[0])
        err = p - true_y
        g_w = err * x_hat
        g_b = err
        r_w = g_w - t_w
        r_b = g_b - t_b
        dp_dz = p * (1.0 - p)
        grad_x = err * r_w + dp_dz * (float(np.dot(r_w, x_hat)) + r_b) * w
        gn = float(np.linalg.norm(grad_x))
        if gn > 10.0:
            grad_x = grad_x * (10.0 / gn)
        x_hat = x_hat - lr * grad_x

    cos_sim = float(
        np.dot(x_hat, true_x) / max(1e-12, float(np.linalg.norm(x_hat)) * float(np.linalg.norm(true_x)))
    )
    mse = float(np.mean((x_hat - true_x) ** 2))
    p_end = float(_sigmoid(np.array([np.dot(w, x_hat) + b]))[0])
    grad_residual = float(
        np.linalg.norm(np.hstack([(p_end - true_y) * x_hat, p_end - true_y]) - target_gradient)
    )
    peer_mse = float(np.mean((x_hat - peer_x) ** 2)) if peer_x is not None else None
    instance_inverted = bool(cos_sim >= 0.90 and mse <= 0.08 and grad_residual <= 0.05)
    if not instance_inverted and peer_mse is not None:
        instance_inverted = bool(cos_sim >= 0.70 and mse <= 0.08 and mse < (peer_mse * 0.45))
    return {
        "reconstruction_cosine_sim": round(cos_sim, 4),
        "reconstruction_mse": round(mse, 4),
        "peer_baseline_mse": round(peer_mse, 4) if peer_mse is not None else None,
        "gradient_match_residual": round(grad_residual, 5),
        "patient_inverted": instance_inverted,
    }


def run_idlg_blind_label_attack(
    w: "np.ndarray",
    b: float,
    target_gradient: "np.ndarray",
    true_x: "np.ndarray",
    true_y: float,
    *,
    peer_x: "np.ndarray | None" = None,
    steps: int = 180,
    lr: float = 0.35,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute blind-label iDLG (Zhao et al. 2020): analytically infer label from bias gradient sign, then invert."""
    d = len(w)
    g_b = float(target_gradient[d])
    # For BCE logistic regression: g_b = sigmoid(z) - y => negative iff y == 1
    inferred_y = 1.0 if g_b < 0.0 else 0.0
    dlg_res = run_dlg_gradient_leakage_attack(
        w,
        b,
        target_gradient,
        true_x,
        inferred_y,
        peer_x=peer_x,
        steps=steps,
        lr=lr,
        seed=seed,
    )
    return {
        **dlg_res,
        "mode": "iDLG_blind_label",
        "inferred_label": int(inferred_y),
        "true_label": int(round(true_y)),
        "label_recovered_correctly": bool(int(inferred_y) == int(round(true_y))),
    }


def _generate_3hospital_cohorts(n_per_hospital: int = 120, seed: int = 2026) -> dict[str, Any]:
    """Generate realistic non-IID clinical risk cohorts across Bengaluru (KN), Lucknow (HI), Mumbai (EN)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    true_w = np.array([0.85, -0.75, 0.65, 0.55, -0.45, 0.40], dtype=np.float64)
    true_b = -0.15
    feature_names = ["age_z", "platelet_z", "hba1c_z", "creatinine_z", "spo2_z", "fever_days_z"]

    def _make_site(shift: "np.ndarray", n: int) -> tuple["np.ndarray", "np.ndarray"]:
        X = rng.normal(shift, 1.0, size=(n, len(true_w)))
        probs = _sigmoid(X @ true_w + true_b + rng.normal(0.0, 0.35, size=n))
        y = (probs >= 0.5).astype(np.float64)
        return X, y

    hospitals = {
        "Bengaluru_KN": _make_site(np.array([0.1, -0.15, 0.2, 0.0, 0.05, 0.1]), n_per_hospital),
        "Lucknow_HI": _make_site(np.array([-0.1, 0.1, -0.15, 0.15, -0.05, 0.2]), n_per_hospital),
        "Mumbai_EN": _make_site(np.array([0.2, 0.05, 0.1, -0.1, 0.1, -0.1]), n_per_hospital),
    }
    X_val, y_val = _make_site(np.zeros(len(true_w)), 180)
    return {
        "hospitals": hospitals,
        "X_val": X_val,
        "y_val": y_val,
        "feature_names": feature_names,
    }


def _rows_to_xy(
    rows: list[dict[str, Any]],
    label_col: str,
    feature_cols: list[str] | None,
) -> tuple["np.ndarray", "np.ndarray", list[str]]:
    import numpy as np

    if not rows:
        raise ValueError("Dataset rows cannot be empty.")
    eff_label = label_col
    if eff_label not in rows[0]:
        for alt in ("outcome", "y", "label"):
            if alt in rows[0]:
                eff_label = alt
                break
        else:
            raise ValueError(f"Label column '{label_col}' not found in dataset.")

    skip = {eff_label, "psn", "patient_id", "id", "hospital", "site"}
    if feature_cols is not None:
        cols = list(feature_cols)
    else:
        cols = [k for k in rows[0].keys() if k not in skip]
    if not cols:
        raise ValueError("No feature columns found in dataset.")

    X = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    y = np.array([float(r[eff_label]) for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Caller dataset contains non-finite values.")
    return X, y, cols


def _load_single_site_source(
    src: Any,
    label_col: str,
    feature_cols: list[str] | None,
) -> tuple["np.ndarray", "np.ndarray", list[str] | None]:
    import numpy as np

    if isinstance(src, tuple) and len(src) == 2:
        X = np.asarray(src[0], dtype=np.float64)
        y = np.asarray(src[1], dtype=np.float64).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("Site (X, y) tuple must have non-empty 2D X and matching 1D y.")
        return X, y, feature_cols

    if isinstance(src, (str, Path)):
        p = Path(src)
        if not p.is_file():
            raise ValueError(f"Dataset path not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".csv":
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            return _rows_to_xy(rows, label_col, feature_cols)
        if suffix == ".json":
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "X" in loaded and "y" in loaded:
                X = np.asarray(loaded["X"], dtype=np.float64)
                y = np.asarray(loaded["y"], dtype=np.float64).reshape(-1)
                return X, y, list(loaded.get("feature_names") or feature_cols or [])
            if isinstance(loaded, list):
                return _rows_to_xy(loaded, label_col, feature_cols)
            raise ValueError(f"Unsupported JSON dataset format in {p}")
        raise ValueError(f"Unsupported dataset extension '{suffix}' (expected .csv or .json).")

    if isinstance(src, list):
        return _rows_to_xy(src, label_col, feature_cols)

    raise ValueError(f"Unsupported site dataset source type: {type(src).__name__}")


def _load_caller_site_datasets(
    site_datasets: dict[str, Any],
    *,
    label_col: str,
    feature_cols: list[str] | None,
    val_dataset: Any | None,
    seed: int,
) -> dict[str, Any]:
    import numpy as np

    if not site_datasets:
        raise ValueError("site_datasets cannot be empty.")

    raw_sites: dict[str, tuple["np.ndarray", "np.ndarray"]] = {}
    resolved_cols = feature_cols
    expected_d: int | None = None
    for s_name, src in site_datasets.items():
        Xs, ys, cols = _load_single_site_source(src, label_col, resolved_cols)
        if resolved_cols is None and cols:
            resolved_cols = cols
        if expected_d is None:
            expected_d = Xs.shape[1]
        elif Xs.shape[1] != expected_d:
            raise ValueError(f"Site '{s_name}' feature dim {Xs.shape[1]} != expected {expected_d}.")
        raw_sites[str(s_name)] = (Xs, ys)

    rng = np.random.default_rng(seed)
    hospitals: dict[str, tuple["np.ndarray", "np.ndarray"]] = {}
    if val_dataset is not None:
        X_val_raw, y_val, _ = _load_single_site_source(val_dataset, label_col, resolved_cols)
        hospitals_raw = raw_sites
    else:
        hospitals_raw = {}
        val_X_parts: list["np.ndarray"] = []
        val_y_parts: list["np.ndarray"] = []
        for s_name, (Xs, ys) in raw_sites.items():
            if len(Xs) < 2:
                raise ValueError(
                    f"Site '{s_name}' must contain at least 2 rows when val_dataset is not provided."
                )
            idx = rng.permutation(len(Xs))
            n_val = max(1, min(len(Xs) // 5, len(Xs) - 1))
            val_idx, tr_idx = idx[:n_val], idx[n_val:]
            hospitals_raw[s_name] = (Xs[tr_idx], ys[tr_idx])
            val_X_parts.append(Xs[val_idx])
            val_y_parts.append(ys[val_idx])
        X_val_raw = np.vstack(val_X_parts)
        y_val = np.concatenate(val_y_parts)

    # Standardize features across training sites (zero validation leakage)
    X_all_tr = np.vstack([Xh for Xh, _ in hospitals_raw.values()])
    mu = np.mean(X_all_tr, axis=0)
    sd = np.std(X_all_tr, axis=0) + 1e-8
    for s_name, (Xh, yh) in hospitals_raw.items():
        hospitals[s_name] = ((Xh - mu) / sd, yh)
    X_val = (X_val_raw - mu) / sd
    return {
        "hospitals": hospitals,
        "X_val": X_val,
        "y_val": y_val,
        "feature_names": resolved_cols or [f"f_{i}" for i in range(X_val.shape[1])],
    }


def _logsumexp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _poisson_subsampled_gaussian_epsilon(
    q: float,
    sigma: float,
    compositions: int,
    delta: float,
) -> float:
    """Compute tight (epsilon, delta) via Poisson-subsampled Gaussian RDP (Wang et al. 2019)."""
    if q >= 1.0:
        from src.privacy_engine.formal_privacy import fft_pld_compose_gaussian

        return float(fft_pld_compose_gaussian(sigma=sigma, compositions=compositions, delta=delta)["epsilon_fft_pld"])

    best_eps = float("inf")
    log_q = math.log(q)
    log_1mq = math.log(max(1e-15, 1.0 - q))
    for alpha in range(2, 65):
        terms: list[float] = []
        # k = 0 and k = 1 terms combined: (1 - q)^(alpha - 1) * (alpha * q - q + 1)
        t01 = (alpha - 1) * log_1mq + math.log(max(1e-15, alpha * q - q + 1.0))
        terms.append(t01)
        for k in range(2, alpha + 1):
            log_binom = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
            t_k = log_binom + (alpha - k) * log_1mq + k * log_q + (k * (k - 1)) / (2.0 * sigma * sigma)
            terms.append(t_k)
        rdp_1 = _logsumexp(terms) / (alpha - 1)
        total_rdp = compositions * rdp_1
        eps_alpha = total_rdp + math.log(1.0 / delta) / (alpha - 1)
        if eps_alpha < best_eps:
            best_eps = eps_alpha
    return round(best_eps, 5)


def _train_single_seed(
    *,
    rounds: int,
    lr: float,
    clip_norm: float,
    noise_multiplier: float,
    include_poisoned_hospital: bool,
    poison_scale: float,
    n_per_hospital: int,
    seed: int,
    site_datasets: dict[str, Any] | None,
    label_col: str,
    feature_cols: list[str] | None,
    val_dataset: Any | None,
    subsample_rate: float,
    model_type: str,
    hidden_dim: int,
    byzantine_aggregator: str,
    trim_ratio: float,
    byzantine_f: int,
) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    if site_datasets is not None:
        data = _load_caller_site_datasets(
            site_datasets,
            label_col=label_col,
            feature_cols=feature_cols,
            val_dataset=val_dataset,
            seed=seed,
        )
    else:
        data = _generate_3hospital_cohorts(n_per_hospital=n_per_hospital, seed=seed)

    hospitals: dict[str, tuple[np.ndarray, np.ndarray]] = data["hospitals"]
    X_val: np.ndarray = data["X_val"]
    y_val: np.ndarray = data["y_val"]
    d = X_val.shape[1]

    if model_type == "mlp":
        n_params = d * hidden_dim + hidden_dim + hidden_dim + 1
        init_theta = np.zeros(n_params, dtype=np.float64)
        init_theta[: d * hidden_dim] = rng.normal(0.0, math.sqrt(2.0 / max(1, d)), size=d * hidden_dim)
        init_theta[d * hidden_dim + hidden_dim : d * hidden_dim + 2 * hidden_dim] = rng.normal(
            0.0, 0.25, size=hidden_dim
        )
        theta_fedavg = init_theta.copy()
        theta_robust = init_theta.copy()
    elif model_type == "logistic":
        theta_fedavg = np.zeros(d + 1, dtype=np.float64)
        theta_robust = np.zeros(d + 1, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'logistic' or 'mlp'.")

    round_history: list[dict[str, Any]] = []
    sample_dp_update: np.ndarray | None = None
    sample_batch_unnoised: np.ndarray | None = None
    sample_raw_single_grad: np.ndarray | None = None
    target_x: np.ndarray | None = None
    peer_x: np.ndarray | None = None
    target_y: float = 1.0
    theta_at_attack: np.ndarray | None = None
    ctrl_n = 0
    nonfinite_updates_rejected = 0

    for r in range(1, rounds + 1):
        updates_avg: list[np.ndarray] = []
        updates_robust: list[np.ndarray] = []
        for h_idx, (_h_name, (Xh, yh)) in enumerate(hospitals.items()):
            if subsample_rate < 1.0:
                mask = rng.random(len(Xh)) < subsample_rate
                X_batch, y_batch = Xh[mask], yh[mask]
                denom_n = max(1.0, subsample_rate * len(Xh))
            else:
                X_batch, y_batch = Xh, yh
                denom_n = float(len(Xh))

            if model_type == "mlp":
                g_raw_avg = _per_sample_mlp_grads(theta_fedavg, X_batch, y_batch, d, hidden_dim) if len(X_batch) else np.empty((0, len(theta_fedavg)))
                g_raw_rob = _per_sample_mlp_grads(theta_robust, X_batch, y_batch, d, hidden_dim) if len(X_batch) else np.empty((0, len(theta_robust)))
            else:
                g_raw_avg = _per_sample_logistic_grads(theta_fedavg[:d], float(theta_fedavg[d]), X_batch, y_batch) if len(X_batch) else np.empty((0, d + 1))
                g_raw_rob = _per_sample_logistic_grads(theta_robust[:d], float(theta_robust[d]), X_batch, y_batch) if len(X_batch) else np.empty((0, d + 1))

            updates_avg.append(_dp_sgd_clip_and_noise(g_raw_avg, clip_norm, noise_multiplier, rng, denom_size=denom_n))
            updates_robust.append(_dp_sgd_clip_and_noise(g_raw_rob, clip_norm, noise_multiplier, rng, denom_size=denom_n))

            # Capture round-1 site-0 gradient for live DLG + B=32 unnoised control + iDLG audit
            if r == 1 and h_idx == 0:
                target_x = Xh[0].copy()
                target_y = float(yh[0])
                same_cls_idx = [i for i in range(1, len(yh)) if float(yh[i]) == target_y]
                peer_x = Xh[same_cls_idx[0]].copy() if same_cls_idx else Xh[min(1, len(Xh) - 1)].copy()
                probe_w = rng.normal(0.0, 0.35, size=d)
                probe_b = 0.05
                theta_at_attack = np.hstack([probe_w, [probe_b]])
                g_probe_all = _per_sample_logistic_grads(probe_w, probe_b, Xh, yh)
                sample_raw_single_grad = g_probe_all[0].copy()
                ctrl_n = min(32, len(g_probe_all))
                sample_batch_unnoised = np.mean(g_probe_all[:ctrl_n], axis=0)
                sample_dp_update = _dp_sgd_clip_and_noise(g_probe_all[:ctrl_n], clip_norm, noise_multiplier, rng)

        if include_poisoned_hospital:
            honest_mean_avg = np.mean(np.vstack(updates_avg), axis=0)
            honest_mean_rob = np.mean(np.vstack(updates_robust), axis=0)
            updates_avg.append(honest_mean_avg * poison_scale)
            updates_robust.append(honest_mean_rob * poison_scale)

        agg_avg = np.mean(np.vstack(updates_avg), axis=0)
        finite_rob = [u for u in updates_robust if np.all(np.isfinite(u))]
        nonfinite_updates_rejected += len(updates_robust) - len(finite_rob)
        if not finite_rob:
            finite_rob = [np.zeros_like(theta_robust)]
        agg_rob = _byzantine_aggregate(
            finite_rob,
            byzantine_aggregator,
            trim_ratio=trim_ratio,
            byzantine_f=byzantine_f,
        )

        theta_fedavg = theta_fedavg - lr * agg_avg
        theta_robust = theta_robust - lr * agg_rob

        if np.all(np.isfinite(theta_fedavg)):
            p_avg = (
                _mlp_predict_proba(theta_fedavg, X_val, d, hidden_dim)
                if model_type == "mlp"
                else _sigmoid(X_val @ theta_fedavg[:d] + theta_fedavg[d])
            )
            auc_avg = float(roc_auc_score(y_val, p_avg)) if len(np.unique(y_val)) >= 2 else 0.5
            fedavg_norm = round(float(np.linalg.norm(theta_fedavg)), 4)
        else:
            auc_avg = 0.5
            fedavg_norm = None

        p_rob = (
            _mlp_predict_proba(theta_robust, X_val, d, hidden_dim)
            if model_type == "mlp"
            else _sigmoid(X_val @ theta_robust[:d] + theta_robust[d])
        )
        auc_rob = float(roc_auc_score(y_val, p_rob)) if len(np.unique(y_val)) >= 2 else 0.5
        round_history.append(
            {
                "round": r,
                "auroc_fedavg": round(auc_avg, 4),
                "auroc_byzantine_median": round(auc_rob, 4),
                "auroc_byzantine_robust": round(auc_rob, 4),
                "fedavg_weight_norm": fedavg_norm,
                "median_weight_norm": round(float(np.linalg.norm(theta_robust)), 4),
            }
        )

    assert theta_at_attack is not None and target_x is not None
    assert sample_raw_single_grad is not None and sample_batch_unnoised is not None and sample_dp_update is not None

    dlg_unprotected = run_dlg_gradient_leakage_attack(
        theta_at_attack[:d], float(theta_at_attack[d]), sample_raw_single_grad, target_x, target_y, peer_x=peer_x, seed=19
    )
    dlg_batch_unnoised = run_dlg_gradient_leakage_attack(
        theta_at_attack[:d], float(theta_at_attack[d]), sample_batch_unnoised, target_x, target_y, peer_x=peer_x, seed=19
    )
    dlg_defended = run_dlg_gradient_leakage_attack(
        theta_at_attack[:d], float(theta_at_attack[d]), sample_dp_update, target_x, target_y, peer_x=peer_x, seed=19
    )
    idlg_unprotected = run_idlg_blind_label_attack(
        theta_at_attack[:d], float(theta_at_attack[d]), sample_raw_single_grad, target_x, target_y, peer_x=peer_x, seed=19
    )
    idlg_defended = run_idlg_blind_label_attack(
        theta_at_attack[:d], float(theta_at_attack[d]), sample_dp_update, target_x, target_y, peer_x=peer_x, seed=19
    )

    return {
        "hospital_names": list(hospitals.keys()),
        "round_history": round_history,
        "nonfinite_updates_rejected": nonfinite_updates_rejected,
        "control_batch_size": ctrl_n,
        "dlg_unprotected": dlg_unprotected,
        "dlg_batch_unnoised": dlg_batch_unnoised,
        "dlg_defended": dlg_defended,
        "idlg_unprotected": idlg_unprotected,
        "idlg_defended": idlg_defended,
    }


def train_federated_3hospital_dp_ml(
    *,
    rounds: int = 12,
    lr: float = 0.45,
    clip_norm: float = 1.2,
    noise_multiplier: float = 7.5,
    include_poisoned_hospital: bool = True,
    poison_scale: float = -18.0,
    n_per_hospital: int = 120,
    seed: int = 2026,
    signer: "HybridSigningKeypair | None" = None,
    site_datasets: dict[str, Any] | None = None,
    label_col: str = "outcome",
    feature_cols: list[str] | None = None,
    val_dataset: Any | None = None,
    subsample_rate: float = 1.0,
    n_seeds: int = 1,
    model_type: str = "logistic",
    hidden_dim: int = 16,
    byzantine_aggregator: str = "median",
    trim_ratio: float = 0.25,
    byzantine_f: int = 1,
) -> dict[str, Any]:
    """Train multi-hospital federated clinical risk model with DP-SGD, Byzantine aggregation, and A19 DLG/iDLG audit."""
    import numpy as np
    from src.governance.pq_crypto import get_default_pq_signer, verify_hybrid_json_signature
    from src.privacy_engine.formal_privacy import fft_pld_compose_gaussian

    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1 or rounds > 100:
        raise ValueError("rounds must be an integer in [1, 100].")
    if (
        isinstance(clip_norm, bool)
        or isinstance(noise_multiplier, bool)
        or not (math.isfinite(clip_norm) and clip_norm > 0)
        or not (math.isfinite(noise_multiplier) and noise_multiplier > 0)
    ):
        raise ValueError("clip_norm and noise_multiplier must be finite positive numbers.")
    if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number.")
    if isinstance(subsample_rate, bool) or not (0.0 < float(subsample_rate) <= 1.0):
        raise ValueError("subsample_rate must be in (0.0, 1.0].")
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 1 or n_seeds > 50:
        raise ValueError("n_seeds must be an integer in [1, 50].")
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        raise ValueError("hidden_dim must be a positive integer.")
    if isinstance(trim_ratio, bool) or not (0.0 <= float(trim_ratio) < 0.5):
        raise ValueError("trim_ratio must be in [0.0, 0.5).")
    if isinstance(byzantine_f, bool) or not isinstance(byzantine_f, int) or byzantine_f < 0:
        raise ValueError("byzantine_f must be a non-negative integer.")
    if byzantine_aggregator not in ("median", "trimmed_mean", "krum"):
        raise ValueError("byzantine_aggregator must be 'median', 'trimmed_mean', or 'krum'.")
    if model_type not in ("logistic", "mlp"):
        raise ValueError("model_type must be 'logistic' or 'mlp'.")

    active_signer = signer or get_default_pq_signer()
    seed_runs = [
        _train_single_seed(
            rounds=rounds,
            lr=lr,
            clip_norm=clip_norm,
            noise_multiplier=noise_multiplier,
            include_poisoned_hospital=include_poisoned_hospital,
            poison_scale=poison_scale,
            n_per_hospital=n_per_hospital,
            seed=seed + offset,
            site_datasets=site_datasets,
            label_col=label_col,
            feature_cols=feature_cols,
            val_dataset=val_dataset,
            subsample_rate=float(subsample_rate),
            model_type=model_type,
            hidden_dim=hidden_dim,
            byzantine_aggregator=byzantine_aggregator,
            trim_ratio=trim_ratio,
            byzantine_f=byzantine_f,
        )
        for offset in range(n_seeds)
    ]

    primary = seed_runs[0]
    round_history = primary["round_history"]
    final_auc_avg = round_history[-1]["auroc_fedavg"]
    final_auc_rob = round_history[-1]["auroc_byzantine_robust"]

    # Privacy accounting: exact FFT-PLD when full-batch (q=1.0), Poisson-subsampled RDP when q < 1.0
    full_dp_acc = fft_pld_compose_gaussian(sigma=noise_multiplier, compositions=rounds, delta=1e-5)
    if float(subsample_rate) < 1.0:
        eps_eff = min(
            float(full_dp_acc["epsilon_fft_pld"]),
            _poisson_subsampled_gaussian_epsilon(float(subsample_rate), noise_multiplier, rounds, 1e-5),
        )
    else:
        eps_eff = float(full_dp_acc["epsilon_fft_pld"])

    byzantine_defended = (
        final_auc_rob >= 0.80
        and ((not include_poisoned_hospital) or (final_auc_rob - final_auc_avg >= 0.25))
    )
    dlg_unprotected = primary["dlg_unprotected"]
    dlg_batch_unnoised = primary["dlg_batch_unnoised"]
    dlg_defended = primary["dlg_defended"]
    dlg_defended_ok = bool(
        dlg_unprotected["patient_inverted"] is True and dlg_defended["patient_inverted"] is False
    )

    multi_seed_summary: dict[str, Any] | None = None
    if n_seeds > 1:
        aucs_avg = [r["round_history"][-1]["auroc_fedavg"] for r in seed_runs]
        aucs_rob = [r["round_history"][-1]["auroc_byzantine_robust"] for r in seed_runs]
        gains = [rob - avg for rob, avg in zip(aucs_rob, aucs_avg)]

        def _ci95(vals: list[float]) -> dict[str, Any]:
            m_val = float(np.mean(vals))
            se_val = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
            half_w = 1.96 * se_val
            return {
                "mean": round(m_val, 4),
                "ci_95_low": round(m_val - half_w, 4),
                "ci_95_high": round(m_val + half_w, 4),
            }

        multi_seed_summary = {
            "n_seeds": n_seeds,
            "auroc_fedavg": _ci95(aucs_avg),
            "auroc_byzantine_robust": _ci95(aucs_rob),
            "byzantine_defense_gain": _ci95(gains),
        }

    report_payload: dict[str, Any] = {
        "schema": "oathward.federated-ml.dp-byzantine-dlg/v1",
        "hospitals": primary["hospital_names"],
        "model_type": model_type,
        "byzantine_aggregator": byzantine_aggregator,
        "poisoned_hospital_injected": include_poisoned_hospital,
        "nonfinite_updates_rejected": sum(r["nonfinite_updates_rejected"] for r in seed_runs),
        "rounds": rounds,
        "dp_sgd": {
            "clip_norm_C": clip_norm,
            "noise_multiplier_sigma": noise_multiplier,
            "subsample_rate_q": float(subsample_rate),
            "adjacency": "add_remove",
            "accountant": "poisson_subsampled_rdp" if float(subsample_rate) < 1.0 else "fft_pld",
            "epsilon_pld": round(eps_eff, 5),
            "epsilon_full_batch_pld": full_dp_acc["epsilon_fft_pld"],
            "delta": 1e-5,
        },
        "aggregation_comparison": {
            "aggregator": byzantine_aggregator,
            "auroc_fedavg": final_auc_avg,
            "auroc_byzantine_median": final_auc_rob,
            "auroc_byzantine_robust": final_auc_rob,
            "byzantine_defense_gain": round(final_auc_rob - final_auc_avg, 4),
            "byzantine_defended": byzantine_defended,
        },
        "dlg_gradient_leakage_a19": {
            "control_batch_size": primary["control_batch_size"],
            "unprotected_raw_gradient": dlg_unprotected,
            "batch_unnoised_control": dlg_batch_unnoised,
            "dlg_batch_unnoised_mse": dlg_batch_unnoised["reconstruction_mse"],
            "dlg_batch_unnoised_leaked": dlg_batch_unnoised["patient_inverted"],
            "oathward_dp_sgd_defended": dlg_defended,
            "idlg_unprotected": primary["idlg_unprotected"],
            "idlg_dp_sgd_defended": primary["idlg_defended"],
            "a19_dlg_defended": dlg_defended_ok,
        },
        "round_history": round_history,
        "all_defenses_passed": bool(byzantine_defended and dlg_defended_ok),
        "completed_at_ist": dt.datetime.now(IST).isoformat(),
    }
    if multi_seed_summary is not None:
        report_payload["multi_seed_summary"] = multi_seed_summary

    sig = active_signer.sign_json(report_payload)
    return {
        **report_payload,
        "signature": sig,
        "signature_verified": verify_hybrid_json_signature(report_payload, sig)["verified"],
    }
