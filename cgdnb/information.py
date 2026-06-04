import numpy as np
import pandas as pd

def _hist_prob_1d(x, bins):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    counts, _ = np.histogram(x, bins=bins)
    total = float(np.sum(counts))
    if total <= 0:
        return None
    p = counts.astype(float) / total
    p = p[p > 0]
    return p

def shannon_entropy(series, bins=10):
    """
    Shannon entropy estimated from a histogram (nats).
    """
    p = _hist_prob_1d(series, bins=bins)
    if p is None:
        return np.nan
    return float(-np.sum(p * np.log(p)))

def rolling_shannon_entropy(series, window_size=50, bins=10):
    """
    Rolling Shannon entropy estimated from histograms.
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)
    x = series.to_numpy(dtype=float)
    n = x.size
    out = np.full(n, np.nan, dtype=float)
    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        out[i] = shannon_entropy(w, bins=bins)
    return pd.DataFrame({"shannon_entropy": out}, index=series.index)

def mutual_information(x, y, bins=10):
    """
    Mutual information estimated from a 2D histogram (nats).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        return np.nan

    c_xy, _, _ = np.histogram2d(x, y, bins=bins)
    p_xy = c_xy / np.sum(c_xy)
    p_x = np.sum(p_xy, axis=1, keepdims=True)
    p_y = np.sum(p_xy, axis=0, keepdims=True)

    ii, jj = np.where(p_xy > 0)
    if ii.size == 0:
        return 0.0
    mi = np.sum(
        p_xy[ii, jj]
        * (np.log(p_xy[ii, jj]) - np.log(p_x[ii, 0]) - np.log(p_y[0, jj]))
    )
    return float(mi)

def rolling_mutual_information(series, window_size=50, lag=1, bins=10):
    """
    Rolling mutual information between x_t and x_{t-lag}.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1")
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = x.size
    out = np.full(n, np.nan, dtype=float)

    for i in range(window_size - 1 + lag, n):
        w = x[i - window_size + 1 : i + 1]
        w_lag = x[i - window_size + 1 - lag : i + 1 - lag]
        out[i] = mutual_information(w, w_lag, bins=bins)

    return pd.DataFrame({"mutual_information": out}, index=series.index)

def transfer_entropy(source, target, bins=10):
    """
    Discrete transfer entropy T_{source -> target} with history length 1 (nats).
    """
    s = np.asarray(source, dtype=float)
    t = np.asarray(target, dtype=float)
    mask = np.isfinite(s) & np.isfinite(t)
    s = s[mask]
    t = t[mask]
    if s.size < 3 or t.size < 3:
        return np.nan

    s0 = s[:-1]
    t0 = t[:-1]
    t1 = t[1:]

    c_t1_t0_s0, edges = np.histogramdd(np.column_stack([t1, t0, s0]), bins=[bins, bins, bins])
    edges_t1, edges_t0, edges_s0 = edges
    c_t1_t0, _, _ = np.histogram2d(t1, t0, bins=[edges_t1, edges_t0])
    c_t0_s0, _, _ = np.histogram2d(t0, s0, bins=[edges_t0, edges_s0])
    c_t0, _ = np.histogram(t0, bins=edges_t0)

    p_t1_t0_s0 = c_t1_t0_s0 / np.sum(c_t1_t0_s0)
    p_t1_t0 = c_t1_t0 / np.sum(c_t1_t0)
    p_t0_s0 = c_t0_s0 / np.sum(c_t0_s0)
    p_t0 = c_t0 / np.sum(c_t0)

    te = 0.0
    it = np.ndindex(p_t1_t0_s0.shape)
    for idx in it:
        p123 = p_t1_t0_s0[idx]
        if p123 <= 0:
            continue
        i_t1, i_t0, i_s0 = idx
        p_t1_given_t0_s0 = p123 / p_t0_s0[i_t0, i_s0] if p_t0_s0[i_t0, i_s0] > 0 else 0.0
        p_t1_given_t0 = p_t1_t0[i_t1, i_t0] / p_t0[i_t0] if p_t0[i_t0] > 0 else 0.0
        if p_t1_given_t0_s0 > 0 and p_t1_given_t0 > 0:
            te += p123 * (np.log(p_t1_given_t0_s0) - np.log(p_t1_given_t0))

    return float(te)

def rolling_transfer_entropy(source, target, window_size=50, bins=10):
    """
    Rolling transfer entropy T_{source -> target}.
    """
    if not isinstance(source, pd.Series):
        source = pd.Series(source)
    if not isinstance(target, pd.Series):
        target = pd.Series(target)

    s = source.to_numpy(dtype=float)
    t = target.to_numpy(dtype=float)
    n = min(s.size, t.size)
    out = np.full(n, np.nan, dtype=float)

    for i in range(window_size - 1, n):
        sw = s[i - window_size + 1 : i + 1]
        tw = t[i - window_size + 1 : i + 1]
        out[i] = transfer_entropy(sw, tw, bins=bins)

    idx = source.index[:n]
    return pd.DataFrame({"transfer_entropy": out}, index=idx)
