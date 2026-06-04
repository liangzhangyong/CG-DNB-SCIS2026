import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, skew, kurtosis


def estimate_potential_1d(samples, grid_size=200, bw_method=None, q=(0.01, 0.99)):
    """
    Estimate a 1D potential landscape U(x) = -log p(x) from samples using KDE.
    """
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        raise ValueError("Need at least 10 finite samples to estimate potential")

    lo, hi = np.quantile(x, q)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo = float(np.min(x))
        hi = float(np.max(x))
    if lo == hi:
        lo -= 1.0
        hi += 1.0

    grid = np.linspace(lo, hi, int(grid_size))
    kde = gaussian_kde(x, bw_method=bw_method)
    pdf = kde(grid)
    pdf = np.clip(pdf, 1e-300, np.inf)
    u = -np.log(pdf)
    u = u - np.min(u[np.isfinite(u)])

    return pd.DataFrame({"x": grid, "pdf": pdf, "potential": u})


def estimate_energy_landscape_2d(
    x,
    y=None,
    grid_size=100,
    bw_method=None,
    q=(0.01, 0.99),
):
    """
    Estimate a 2D energy landscape U(x, y) = -log p(x, y) from samples using KDE.
    """
    if y is None:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("x must be array-like with shape (n_samples, 2) if y is None")
        xs = arr[:, 0]
        ys = arr[:, 1]
    else:
        xs = np.asarray(x, dtype=float)
        ys = np.asarray(y, dtype=float)
        if xs.shape != ys.shape:
            raise ValueError("x and y must have the same shape")
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[mask]
    ys = ys[mask]
    if xs.size < 20:
        raise ValueError("Need at least 20 finite samples to estimate 2D energy landscape")

    qx_lo, qx_hi = np.quantile(xs, q)
    qy_lo, qy_hi = np.quantile(ys, q)
    if not np.isfinite(qx_lo) or not np.isfinite(qx_hi) or qx_lo == qx_hi:
        qx_lo = float(np.min(xs))
        qx_hi = float(np.max(xs))
    if not np.isfinite(qy_lo) or not np.isfinite(qy_hi) or qy_lo == qy_hi:
        qy_lo = float(np.min(ys))
        qy_hi = float(np.max(ys))
    if qx_lo == qx_hi:
        qx_lo -= 1.0
        qx_hi += 1.0
    if qy_lo == qy_hi:
        qy_lo -= 1.0
        qy_hi += 1.0

    gx = np.linspace(qx_lo, qx_hi, int(grid_size))
    gy = np.linspace(qy_lo, qy_hi, int(grid_size))
    xx, yy = np.meshgrid(gx, gy, indexing="xy")
    samples = np.vstack([xs, ys])
    kde = gaussian_kde(samples, bw_method=bw_method)
    coords = np.vstack([xx.ravel(), yy.ravel()])
    pdf = kde(coords)
    pdf = np.clip(pdf, 1e-300, np.inf)
    u = -np.log(pdf)
    u = u - np.min(u[np.isfinite(u)])
    pdf_grid = pdf.reshape(xx.shape)
    u_grid = u.reshape(xx.shape)
    return pd.DataFrame(
        {
            "x": xx.ravel(),
            "y": yy.ravel(),
            "pdf": pdf_grid.ravel(),
            "potential": u_grid.ravel(),
        }
    )


def energy_landscape_decomposition_1d(
    homeostasis_samples,
    state_samples,
    grid_size=200,
    bw_method=None,
    q=(0.01, 0.99),
):
    """
    Energy landscape decomposition for non-equilibrium states, using two cohorts.
    """
    h = np.asarray(homeostasis_samples, dtype=float)
    s = np.asarray(state_samples, dtype=float)
    h = h[np.isfinite(h)]
    s = s[np.isfinite(s)]
    if h.size < 10 or s.size < 10:
        raise ValueError("Need at least 10 finite samples in both cohorts for decomposition")

    all_samples = np.concatenate([h, s])
    lo, hi = np.quantile(all_samples, q)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo = float(np.min(all_samples))
        hi = float(np.max(all_samples))
    if lo == hi:
        lo -= 1.0
        hi += 1.0

    grid = np.linspace(lo, hi, int(grid_size))

    kde_h = gaussian_kde(h, bw_method=bw_method)
    kde_s = gaussian_kde(s, bw_method=bw_method)

    pdf_h = kde_h(grid)
    pdf_s = kde_s(grid)

    pdf_h = np.clip(pdf_h, 1e-300, np.inf)
    pdf_s = np.clip(pdf_s, 1e-300, np.inf)

    n_h = float(h.size)
    n_s = float(s.size)
    w_h = n_h / (n_h + n_s)
    w_s = n_s / (n_h + n_s)
    pdf_all = w_h * pdf_h + w_s * pdf_s
    pdf_all = np.clip(pdf_all, 1e-300, np.inf)

    U = -np.log(pdf_h)
    V = -np.log(pdf_s)
    F = U + V

    return pd.DataFrame(
        {
            "x": grid,
            "pdf_homeostasis": pdf_h,
            "pdf_state": pdf_s,
            "pdf_all": pdf_all,
            "U_resilience": U,
            "V_state": V,
            "F_health": F,
        }
    )


def _count_modes_from_pdf(pdf):
    pdf = np.asarray(pdf, dtype=float)
    if pdf.size < 5:
        return 0
    d = np.diff(pdf)
    s = np.sign(d)
    s[s == 0] = np.nan
    for i in range(1, s.size):
        if np.isnan(s[i]):
            s[i] = s[i - 1]
    for i in range(s.size - 2, -1, -1):
        if np.isnan(s[i]):
            s[i] = s[i + 1]
    peaks = np.where((s[:-1] > 0) & (s[1:] < 0))[0] + 1
    return int(peaks.size)

def compute_rolling_noise_metrics(series, window_size=50, grid_size=200):
    """
    Rolling indicators for noise-induced critical transitions (flickering/bimodality).

    Outputs
    -------
    pd.DataFrame with columns:
        bimodality, kde_mode_count, potential_barrier
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = x.size

    out = {
        "bimodality": np.full(n, np.nan, dtype=float),
        "kde_mode_count": np.full(n, np.nan, dtype=float),
        "potential_barrier": np.full(n, np.nan, dtype=float),
    }

    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        w = w[np.isfinite(w)]
        if w.size < 10:
            continue

        g1 = float(skew(w, bias=False))
        g2 = float(kurtosis(w, fisher=False, bias=False))
        out["bimodality"][i] = (g1 * g1 + 1.0) / g2 if np.isfinite(g2) and g2 > 0 else np.nan

        pot = estimate_potential_1d(w, grid_size=grid_size)
        pdf = pot["pdf"].to_numpy(dtype=float)
        u = pot["potential"].to_numpy(dtype=float)

        m = _count_modes_from_pdf(pdf)
        out["kde_mode_count"][i] = float(m)

        if m >= 2:
            d = np.diff(pdf)
            s = np.sign(d)
            s[s == 0] = np.nan
            for j in range(1, s.size):
                if np.isnan(s[j]):
                    s[j] = s[j - 1]
            for j in range(s.size - 2, -1, -1):
                if np.isnan(s[j]):
                    s[j] = s[j + 1]
            peaks = np.where((s[:-1] > 0) & (s[1:] < 0))[0] + 1
            if peaks.size >= 2:
                peaks = peaks[np.argsort(pdf[peaks])[::-1]][:2]
                left = int(min(peaks))
                right = int(max(peaks))
                if right - left >= 2:
                    valley = left + int(np.argmin(pdf[left:right + 1]))
                    barrier = u[valley] - min(u[peaks[0]], u[peaks[1]])
                    out["potential_barrier"][i] = float(barrier) if np.isfinite(barrier) else np.nan

    return pd.DataFrame(out, index=series.index)
