import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .ews import compute_rolling_ews, kendall_tau_test
from .phasespace import compute_rolling_rqa
from .statdyn import compute_rolling_dmd_ews


def build_window_features(
    series,
    window_size=200,
    stride=1,
    include=("ews",),
    ews_metrics=("variance", "ac1", "ar1", "return_rate", "skewness", "kurtosis"),
    rqa_kwargs=None,
    dmd_kwargs=None,
):
    """
    Build a feature table (one row per window end) for ML-based critical transition detection.

    include can contain: "ews", "rqa", "dmd"
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    w = int(window_size)
    st = int(stride)
    if w < 10:
        raise ValueError("window_size must be >= 10")
    if st < 1:
        raise ValueError("stride must be >= 1")

    feats = []

    include = tuple(include)
    if "ews" in include:
        ews = compute_rolling_ews(s, window_size=w, detrend=False, metrics=list(ews_metrics))
        ews = ews.iloc[w - 1 :: st].copy()
        feats.append(ews.add_prefix("ews_"))

    if "rqa" in include:
        rqa_kwargs = {} if rqa_kwargs is None else dict(rqa_kwargs)
        rqa = compute_rolling_rqa(s, window_size=w, stride=st, **rqa_kwargs)
        feats.append(rqa.add_prefix("rqa_"))

    if "dmd" in include:
        dmd_kwargs = {} if dmd_kwargs is None else dict(dmd_kwargs)
        dmd = compute_rolling_dmd_ews(s, window_size=w, stride=st, **dmd_kwargs)
        feats.append(dmd.add_prefix("dmd_"))

    if not feats:
        return pd.DataFrame(index=s.index[w - 1 :: st])

    out = feats[0]
    for f in feats[1:]:
        out = out.join(f, how="outer")

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def standardize_features(X):
    """
    Z-score standardization.

    Returns
    -------
    Xz, mean, std
    """
    X = np.asarray(X, dtype=float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xz = (X - mu) / sd
    return Xz, mu, sd


def fit_logistic_regression(X, y, l2=1.0, maxiter=300):
    """
    Fit a binary logistic regression with L2 regularization using scipy.optimize.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
        Binary labels in {0, 1}.
    l2 : float
        L2 penalty strength (applied to weights, not intercept).

    Returns
    -------
    dict
        {
            "coef": np.ndarray, (n_features,)
            "intercept": float,
            "mean": np.ndarray,
            "std": np.ndarray,
        }
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    if y.size != X.shape[0]:
        raise ValueError("y must match X rows.")

    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X = X[mask]
    y = y[mask]
    if X.shape[0] < 10:
        raise ValueError("Not enough valid samples to fit.")

    Xz, mu, sd = standardize_features(X)
    n, p = Xz.shape
    Xb = np.hstack([np.ones((n, 1), dtype=float), Xz])

    def nll(beta):
        b0 = beta[0]
        w = beta[1:]
        z = b0 + Xz @ w
        p1 = _sigmoid(z)
        eps = 1e-12
        ll = y * np.log(p1 + eps) + (1.0 - y) * np.log(1.0 - p1 + eps)
        reg = 0.5 * float(l2) * float(np.sum(w * w))
        return float(-np.sum(ll) + reg)

    def grad(beta):
        b0 = beta[0]
        w = beta[1:]
        z = b0 + Xz @ w
        p1 = _sigmoid(z)
        g0 = float(np.sum(p1 - y))
        gw = Xz.T @ (p1 - y) + float(l2) * w
        return np.concatenate([[g0], np.asarray(gw, dtype=float)])

    beta0 = np.zeros(p + 1, dtype=float)
    res = minimize(nll, beta0, jac=grad, method="L-BFGS-B", options={"maxiter": int(maxiter)})

    beta = np.asarray(res.x, dtype=float)
    return {
        "coef": beta[1:],
        "intercept": float(beta[0]),
        "mean": mu,
        "std": sd,
        "success": bool(res.success),
        "message": str(res.message),
    }


def predict_logistic_proba(model, X):
    """
    Predict P(y=1) for logistic regression model returned by fit_logistic_regression.
    """
    X = np.asarray(X, dtype=float)
    mu = np.asarray(model["mean"], dtype=float)
    sd = np.asarray(model["std"], dtype=float)
    Xz = (X - mu) / sd
    z = float(model["intercept"]) + Xz @ np.asarray(model["coef"], dtype=float)
    return _sigmoid(z)


def fit_window_classifier(features, labels, l2=1.0, maxiter=300):
    """
    Fit a logistic classifier from a feature table.

    Parameters
    ----------
    features : pd.DataFrame
        Feature table indexed by time/window end.
    labels : pd.Series or array-like
        Binary labels aligned to feature rows (by index if Series).
    """
    if not isinstance(features, pd.DataFrame):
        features = pd.DataFrame(features)

    if isinstance(labels, pd.Series):
        y = labels.reindex(features.index).to_numpy(dtype=float)
    else:
        y = np.asarray(labels, dtype=float).reshape(-1)
        if y.size != len(features):
            raise ValueError("labels length must match features rows when labels is not a Series.")

    X = features.to_numpy(dtype=float)
    return fit_logistic_regression(X, y, l2=l2, maxiter=maxiter)


def predict_window_probability(features, model):
    """
    Predict tipping probability for each feature row.
    """
    if not isinstance(features, pd.DataFrame):
        features = pd.DataFrame(features)
    p = predict_logistic_proba(model, features.to_numpy(dtype=float))
    return pd.Series(p, index=features.index, name="tipping_probability")


def compute_reservoir_prediction_error(
    series,
    window_size=200,
    stride=1,
    train_fraction=0.5,
    reservoir_size=100,
    spectral_radius=0.9,
    input_scale=0.5,
    leak_rate=1.0,
    ridge_alpha=1e-4,
    warmup=10,
    seed=None,
):
    """
    Compute a rolling reservoir-computing prediction error as a critical transition indicator.
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    x = s.to_numpy(dtype=float)
    n = x.size
    if n == 0:
        return pd.Series(dtype=float, index=s.index, name="reservoir_mse")
    w = int(window_size)
    st = int(stride)
    if w < 20:
        raise ValueError("window_size must be >= 20")
    if st < 1:
        raise ValueError("stride must be >= 1")
    if not (0.0 < float(train_fraction) < 1.0):
        raise ValueError("train_fraction must be in (0, 1)")
    N = int(reservoir_size)
    if N <= 0:
        raise ValueError("reservoir_size must be positive")
    rng = np.random.default_rng(seed)
    Win = (rng.random((N, 1)) * 2.0 - 1.0) * float(input_scale)
    W = rng.standard_normal((N, N))
    eigvals = np.linalg.eigvals(W)
    rho = np.max(np.abs(eigvals))
    if rho > 0:
        W = W * (float(spectral_radius) / float(rho))
    errors = np.full(n, np.nan, dtype=float)
    for end in range(w - 1, n, st):
        start = end - w + 1
        u = x[start : end + 1]
        mask = np.isfinite(u)
        if not mask.all():
            continue
        mu = np.nanmean(u)
        sd = np.nanstd(u)
        if not np.isfinite(sd) or sd <= 0.0:
            continue
        u_norm = (u - mu) / sd
        T = u_norm.size
        T_train = int(float(train_fraction) * T)
        if T_train <= warmup + 2:
            continue
        r = np.zeros(N, dtype=float)
        states = []
        targets = []
        for t in range(T_train - 1):
            r = (1.0 - float(leak_rate)) * r + float(leak_rate) * np.tanh(
                Win[:, 0] * u_norm[t] + W @ r
            )
            if t >= warmup:
                states.append(r.copy())
                targets.append(u_norm[t + 1])
        if len(states) < 5:
            continue
        R = np.column_stack(
            [np.ones(len(states), dtype=float), np.asarray(states, dtype=float)]
        )
        y = np.asarray(targets, dtype=float)
        A = R.T @ R
        ridge = float(ridge_alpha) * np.eye(A.shape[0], dtype=float)
        beta = np.linalg.solve(A + ridge, R.T @ y)
        r = np.zeros(N, dtype=float)
        errs = []
        for t in range(T_train - 1, T - 1):
            r = (1.0 - float(leak_rate)) * r + float(leak_rate) * np.tanh(
                Win[:, 0] * u_norm[t] + W @ r
            )
            y_pred = beta[0] + r @ beta[1:]
            e = u_norm[t + 1] - y_pred
            errs.append(float(e * e))
        if errs:
            errors[end] = float(np.mean(errs))
    return pd.Series(errors, index=s.index, name="reservoir_mse")


def reservoir_critical_transition_test(
    series,
    window_size=200,
    stride=1,
    train_fraction=0.5,
    reservoir_size=100,
    spectral_radius=0.9,
    input_scale=0.5,
    leak_rate=1.0,
    ridge_alpha=1e-4,
    warmup=10,
    seed=None,
):
    """
    Apply a reservoir-computing prediction-error indicator and test for an increasing trend.
    """
    err = compute_reservoir_prediction_error(
        series,
        window_size=window_size,
        stride=stride,
        train_fraction=train_fraction,
        reservoir_size=reservoir_size,
        spectral_radius=spectral_radius,
        input_scale=input_scale,
        leak_rate=leak_rate,
        ridge_alpha=ridge_alpha,
        warmup=warmup,
        seed=seed,
    )
    clean = err.dropna()
    if clean.empty:
        raise ValueError("Not enough data to compute reservoir prediction errors.")
    tau, p_value = kendall_tau_test(clean)
    return {
        "error": err,
        "tau": float(tau),
        "p_value": float(p_value),
    }
