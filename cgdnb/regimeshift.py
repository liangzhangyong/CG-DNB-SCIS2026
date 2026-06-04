import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata

def pettitt_test(series):
    """
    Pettitt test for a single change-point in location (non-parametric).

    Parameters
    ----------
    series : pd.Series or array-like
        Input time series.

    Returns
    -------
    dict
        {
            "change_index": int or None,
            "statistic": float,
            "p_value": float,
        }
    """
    x = series
    if isinstance(series, pd.Series):
        x = series.to_numpy(dtype=float)
    else:
        x = np.asarray(series, dtype=float)

    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 4:
        return {"change_index": None, "statistic": np.nan, "p_value": np.nan}

    r = rankdata(x, method="average")
    s = np.cumsum(r)
    t = np.arange(1, n + 1, dtype=float)
    u = 2.0 * s - t * float(n + 1)
    k = int(np.argmax(np.abs(u)))
    k_stat = float(np.abs(u[k]))
    p = float(2.0 * np.exp((-6.0 * k_stat * k_stat) / (n**3 + n**2)))
    p = float(min(max(p, 0.0), 1.0))
    return {"change_index": int(k), "statistic": k_stat, "p_value": p}

def rolling_ks_shift(series, window_size=50, min_valid=10):
    """
    Rolling two-sample KS test between consecutive windows (distribution shift).

    Parameters
    ----------
    series : pd.Series or array-like
        Input time series.
    window_size : int
        Window size for each segment.
    min_valid : int
        Minimum finite samples required in each window.

    Returns
    -------
    pd.DataFrame
        Columns:
            ks_statistic, ks_p_value
    """
    if window_size < 4:
        raise ValueError("window_size must be >= 4")

    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = int(x.size)
    ks_stat = np.full(n, np.nan, dtype=float)
    ks_p = np.full(n, np.nan, dtype=float)

    prev = None
    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        w = w[np.isfinite(w)]
        if w.size < min_valid:
            prev = None
            continue
        if prev is not None and prev.size >= min_valid:
            res = ks_2samp(prev, w, alternative="two-sided", mode="auto")
            ks_stat[i] = float(res.statistic)
            ks_p[i] = float(res.pvalue)
        prev = w

    return pd.DataFrame({"ks_statistic": ks_stat, "ks_p_value": ks_p}, index=series.index)

