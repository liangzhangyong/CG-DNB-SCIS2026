import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

def cusum_change_points(series, threshold=5.0, drift=0.0, baseline_size=50):
    """
    Detect abrupt changes using a simple two-sided CUSUM on standardized data.

    Parameters
    ----------
    series : pd.Series or array-like
        Input time series.
    threshold : float
        Decision threshold in standard-deviation units.
    drift : float
        Drift parameter to reduce false positives from small persistent shifts.
    baseline_size : int
        Number of initial samples used to estimate baseline mean/std.

    Returns
    -------
    list[int]
        Indices (0-based) of detected change points.
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    mask = np.isfinite(x)
    if not np.any(mask):
        return []

    x0 = x[mask]
    b = int(min(max(5, baseline_size), x0.size))
    mu = float(np.mean(x0[:b]))
    sig = float(np.std(x0[:b], ddof=1)) if b > 1 else float(np.std(x0[:b]))
    if not np.isfinite(sig) or sig <= 0:
        sig = float(np.std(x0)) if x0.size > 1 else 1.0
    if not np.isfinite(sig) or sig <= 0:
        sig = 1.0

    z = (x - mu) / sig
    g_pos = 0.0
    g_neg = 0.0
    cps = []

    for i in range(z.size):
        if not np.isfinite(z[i]):
            continue
        g_pos = max(0.0, g_pos + z[i] - drift)
        g_neg = min(0.0, g_neg + z[i] + drift)
        if g_pos >= threshold or abs(g_neg) >= threshold:
            cps.append(i)
            g_pos = 0.0
            g_neg = 0.0

    return cps

def compute_rolling_change_metrics(series, window_size=50):
    """
    Compute rolling abrupt-change metrics and window-to-window distribution shifts.

    Outputs
    -------
    pd.DataFrame with columns:
        max_abs_increment, mean_abs_increment, std_increment, wasserstein_prev
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = x.size
    if n == 0:
        return pd.DataFrame(index=series.index)

    if window_size < 4:
        raise ValueError("window_size must be >= 4")

    out = {
        "max_abs_increment": np.full(n, np.nan, dtype=float),
        "mean_abs_increment": np.full(n, np.nan, dtype=float),
        "std_increment": np.full(n, np.nan, dtype=float),
        "wasserstein_prev": np.full(n, np.nan, dtype=float),
    }

    prev_window = None

    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        w = w[np.isfinite(w)]
        if w.size < 4:
            prev_window = None
            continue

        inc = np.diff(w)
        out["max_abs_increment"][i] = float(np.max(np.abs(inc))) if inc.size else np.nan
        out["mean_abs_increment"][i] = float(np.mean(np.abs(inc))) if inc.size else np.nan
        out["std_increment"][i] = float(np.std(inc, ddof=1)) if inc.size > 1 else np.nan

        if prev_window is not None and prev_window.size >= 4:
            out["wasserstein_prev"][i] = float(wasserstein_distance(prev_window, w))

        prev_window = w

    return pd.DataFrame(out, index=series.index)

