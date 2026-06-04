import numpy as np
import pandas as pd

def fisher_information_histogram(series, bins=20, range=None):
    """
    Dynamic Fisher information estimated from a 1D histogram density.

    This implements a discretized approximation of:
        I = ∫ ( (p'(x))^2 / p(x) ) dx
    where p is a probability density.

    Parameters
    ----------
    series : array-like
        Input samples.
    bins : int
        Number of histogram bins.
    range : tuple[float, float] or None
        Histogram range.

    Returns
    -------
    float
        Fisher information estimate (>= 0) or NaN if not enough data.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return np.nan

    counts, edges = np.histogram(x, bins=bins, range=range, density=False)
    counts = counts.astype(float) + 1.0
    total = float(np.sum(counts))
    if not np.isfinite(total) or total <= 0:
        return np.nan

    dx = np.diff(edges)
    if dx.size == 0 or not np.all(np.isfinite(dx)) or np.any(dx <= 0):
        return np.nan

    p = counts / total
    dens = p / dx
    dens = np.maximum(dens, 0.0)
    if dens.size < 3:
        return np.nan

    centers = 0.5 * (edges[:-1] + edges[1:])
    dcent = np.diff(centers)
    if dcent.size == 0 or not np.all(np.isfinite(dcent)) or np.any(dcent <= 0):
        return np.nan

    dd = np.gradient(dens, centers)
    eps = float(1e-6 * np.nanmax(dens) + 1e-12)
    denom = dens + eps
    fi = float(np.sum((dd * dd) / denom) * float(np.mean(dx)))
    if not np.isfinite(fi):
        return np.nan
    return float(max(fi, 0.0))

def rolling_fisher_information(series, window_size=50, bins=20):
    """
    Rolling Fisher information estimated from histogram densities.
    """
    if window_size < 10:
        raise ValueError("window_size must be >= 10")
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = int(x.size)
    out = np.full(n, np.nan, dtype=float)
    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        out[i] = fisher_information_histogram(w, bins=bins)
    return pd.DataFrame({"fisher_information": out}, index=series.index)

def detrended_fluctuation_analysis(series, scales=None, order=1):
    """
    Detrended Fluctuation Analysis (DFA) for long-range dependence.

    Parameters
    ----------
    series : array-like
        Input time series.
    scales : array-like[int] or None
        Box sizes. If None, uses log-spaced scales.
    order : int
        Polynomial detrending order (1 = linear).

    Returns
    -------
    dict
        {
            "alpha": float,
            "scales": np.ndarray,
            "fluctuation": np.ndarray,
        }
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 32:
        return {"alpha": np.nan, "scales": np.array([], dtype=int), "fluctuation": np.array([], dtype=float)}

    x = x - float(np.mean(x))
    y = np.cumsum(x)

    if scales is None:
        s_min = 8
        s_max = max(16, n // 4)
        if s_max <= s_min:
            s_max = s_min + 1
        scales = np.unique(np.round(np.logspace(np.log10(s_min), np.log10(s_max), num=12)).astype(int))
    else:
        scales = np.unique(np.asarray(scales, dtype=int))

    scales = scales[(scales >= 4) & (scales <= n // 2)]
    if scales.size < 2:
        return {"alpha": np.nan, "scales": scales, "fluctuation": np.full(scales.size, np.nan, dtype=float)}

    f = np.full(scales.size, np.nan, dtype=float)
    t = None
    for idx, s in enumerate(scales):
        m = n // int(s)
        if m < 2:
            continue
        cut = int(m * s)
        y0 = y[:cut]
        y_seg = y0.reshape(m, int(s))
        if t is None or t.size != int(s):
            t = np.arange(int(s), dtype=float)
        rms = []
        for j in range(m):
            coeff = np.polyfit(t, y_seg[j], deg=int(order))
            fit = np.polyval(coeff, t)
            rms.append(float(np.sqrt(np.mean((y_seg[j] - fit) ** 2))))
        f[idx] = float(np.sqrt(np.mean(np.square(rms)))) if len(rms) else np.nan

    mask = np.isfinite(f) & (f > 0)
    if np.sum(mask) < 2:
        alpha = np.nan
    else:
        alpha = float(np.polyfit(np.log(scales[mask].astype(float)), np.log(f[mask]), 1)[0])

    return {"alpha": alpha, "scales": scales.astype(int), "fluctuation": f}
