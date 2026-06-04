import numpy as np
import pandas as pd

def compute_rate_induced_risk(state, param, window_size=50, dt=None):
    """
    Diagnostics for rate-induced critical transitions based on forcing rate vs recovery rate.

    Parameters
    ----------
    state : pd.Series or array-like
        System state x(t).
    param : pd.Series or array-like
        Slowly varying driver a(t).
    window_size : int
        Rolling window length (samples).
    dt : float or None
        Sampling interval. If None, tries to infer from numeric index, else 1.0.

    Returns
    -------
    pd.DataFrame
        Columns: forcing_rate, ar1, return_rate, rate_ratio
    """
    if not isinstance(state, pd.Series):
        state = pd.Series(state)
    if not isinstance(param, pd.Series):
        param = pd.Series(param, index=state.index)

    x = state.to_numpy(dtype=float)
    a = param.to_numpy(dtype=float)
    n = min(x.size, a.size)
    x = x[:n]
    a = a[:n]

    if dt is None:
        try:
            idx_vals = pd.Index(state.index[:n]).to_numpy(dtype=float)
            diffs = np.diff(idx_vals)
            diffs = diffs[np.isfinite(diffs)]
            dt_val = float(np.median(diffs)) if diffs.size > 0 else 1.0
        except Exception:
            dt_val = 1.0
    else:
        dt_val = float(dt)

    da_dt = np.gradient(a, dt_val)
    forcing_rate = np.abs(da_dt)

    ar1 = np.full(n, np.nan, dtype=float)
    return_rate = np.full(n, np.nan, dtype=float)
    rate_ratio = np.full(n, np.nan, dtype=float)

    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        w = w[np.isfinite(w)]
        if w.size < 4:
            continue
        x0 = w[:-1]
        x1 = w[1:]
        var = float(np.var(x0))
        if not np.isfinite(var) or var <= 0:
            continue
        cov = float(np.mean((x0 - np.mean(x0)) * (x1 - np.mean(x1))))
        phi = cov / var
        ar1[i] = phi
        if np.isfinite(phi) and phi > 0:
            phi_clip = min(max(phi, 1e-9), 1 - 1e-12)
            rr = -np.log(phi_clip) / dt_val
            return_rate[i] = rr
            if np.isfinite(rr) and rr > 0 and np.isfinite(forcing_rate[i]):
                rate_ratio[i] = forcing_rate[i] / rr

    idx = state.index[:n]
    return pd.DataFrame(
        {
            "forcing_rate": forcing_rate[:n],
            "ar1": ar1,
            "return_rate": return_rate,
            "rate_ratio": rate_ratio,
        },
        index=idx,
    )

