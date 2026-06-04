import numpy as np
import pandas as pd

from .phasespace import delay_embedding


def dynamic_mode_decomposition(X, dt=1.0, rank=None):
    """
    Exact DMD for snapshot matrix X.

    Parameters
    ----------
    X : array-like
        Snapshot matrix with shape (n_features, n_snapshots).
    dt : float
        Sampling interval.
    rank : int or None
        Truncation rank. If None, uses full rank.

    Returns
    -------
    dict
        {
            "eigs": np.ndarray,
            "omega": np.ndarray,
            "modes": np.ndarray,
        }
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    if X.shape[1] < 2:
        return {"eigs": np.array([], dtype=complex), "omega": np.array([], dtype=complex), "modes": np.empty((X.shape[0], 0), dtype=complex)}

    X1 = X[:, :-1]
    X2 = X[:, 1:]

    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    if rank is None:
        r = int(np.sum(s > 0))
    else:
        r = int(max(1, min(int(rank), s.size)))

    U_r = U[:, :r]
    s_r = s[:r]
    V_r = Vh.conj().T[:, :r]

    inv_s = np.diag(1.0 / np.maximum(s_r, 1e-12))
    A_tilde = U_r.conj().T @ X2 @ V_r @ inv_s
    eigs, W = np.linalg.eig(A_tilde)
    modes = X2 @ V_r @ inv_s @ W

    eigs = np.asarray(eigs, dtype=complex)
    mask_zero = np.isclose(eigs, 0.0)
    if np.any(mask_zero):
        eigs = eigs + mask_zero * 1e-12

    omega = np.log(eigs) / float(dt)
    return {"eigs": eigs, "omega": omega, "modes": modes}


def compute_rolling_dmd_ews(
    series,
    window_size=200,
    stride=1,
    embed_dim=10,
    embed_delay=1,
    dt=1.0,
    rank=None,
):
    """
    Rolling DMD-based indicators using Hankel/delay embedding of a 1D series.

    Returns
    -------
    pd.DataFrame
        Columns:
            dmd_leading_real (max Re(omega))
            dmd_leading_abs (max |eigs|)
            dmd_leading_period (period of leading oscillatory mode if any)
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    x = s.to_numpy(dtype=float)
    n = int(x.size)
    w = int(window_size)
    st = int(stride)
    if w < 10:
        raise ValueError("window_size must be >= 10")

    out = []
    idx = []

    for end in range(w - 1, n, st):
        seg = x[end - w + 1 : end + 1]
        if not np.all(np.isfinite(seg)):
            out.append({"dmd_leading_real": np.nan, "dmd_leading_abs": np.nan, "dmd_leading_period": np.nan})
            idx.append(s.index[end])
            continue

        emb = delay_embedding(seg, dimension=int(embed_dim), delay=int(embed_delay))
        X = emb.T
        res = dynamic_mode_decomposition(X, dt=float(dt), rank=rank)
        eigs = res["eigs"]
        omega = res["omega"]

        if eigs.size == 0:
            out.append({"dmd_leading_real": np.nan, "dmd_leading_abs": np.nan, "dmd_leading_period": np.nan})
            idx.append(s.index[end])
            continue

        leading_real = float(np.max(np.real(omega)))
        leading_abs = float(np.max(np.abs(eigs)))

        imag = np.abs(np.imag(omega))
        osc_mask = imag > 1e-12
        if np.any(osc_mask):
            k = int(np.argmax(np.real(omega[osc_mask])))
            osc_omega = omega[osc_mask][k]
            period = float(2.0 * np.pi / np.abs(np.imag(osc_omega))) if np.abs(np.imag(osc_omega)) > 0 else np.nan
        else:
            period = np.nan

        out.append({"dmd_leading_real": leading_real, "dmd_leading_abs": leading_abs, "dmd_leading_period": period})
        idx.append(s.index[end])

    return pd.DataFrame(out, index=pd.Index(idx, name=s.index.name))


def estimate_kramers_moyal_1d(series, dt=1.0, bins=20, range=None, min_count=10):
    """
    Estimate 1D drift and diffusion via Kramers-Moyal conditional moments.

    a(x) ≈ E[Δx | x] / dt
    b(x) ≈ E[(Δx)^2 | x] / (2 dt)
    """
    x = series if isinstance(series, pd.Series) else pd.Series(series)
    v = x.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return pd.DataFrame({"x": [], "drift": [], "diffusion": [], "count": []})

    dx = np.diff(v)
    x0 = v[:-1]

    counts, edges = np.histogram(x0, bins=int(bins), range=range)
    centers = 0.5 * (edges[:-1] + edges[1:])
    drift = np.full(centers.size, np.nan, dtype=float)
    diff = np.full(centers.size, np.nan, dtype=float)

    bin_idx = np.searchsorted(edges, x0, side="right") - 1
    valid = (bin_idx >= 0) & (bin_idx < centers.size)

    for k in range(centers.size):
        mask = valid & (bin_idx == k)
        if np.sum(mask) < int(min_count):
            continue
        m1 = float(np.mean(dx[mask]))
        m2 = float(np.mean(dx[mask] ** 2))
        drift[k] = m1 / float(dt)
        diff[k] = m2 / (2.0 * float(dt))

    return pd.DataFrame({"x": centers, "drift": drift, "diffusion": diff, "count": counts.astype(int)})


def compute_rolling_drift_slope(
    series,
    window_size=200,
    stride=1,
    dt=1.0,
    bins=20,
    min_count=10,
):
    """
    Rolling estimate of local drift slope around the window mean.

    Fits drift(x) ≈ a0 + a1*(x - x_bar), and reports:
        drift_slope = a1
        return_rate_drift = -a1
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    x = s.to_numpy(dtype=float)
    n = int(x.size)
    w = int(window_size)
    st = int(stride)
    if w < 20:
        raise ValueError("window_size must be >= 20")

    out = []
    idx = []

    for end in range(w - 1, n, st):
        seg = x[end - w + 1 : end + 1]
        if not np.all(np.isfinite(seg)):
            out.append({"drift_slope": np.nan, "return_rate_drift": np.nan})
            idx.append(s.index[end])
            continue

        km = estimate_kramers_moyal_1d(seg, dt=dt, bins=bins, min_count=min_count)
        mask = np.isfinite(km["x"].to_numpy()) & np.isfinite(km["drift"].to_numpy())
        if np.sum(mask) < 3:
            out.append({"drift_slope": np.nan, "return_rate_drift": np.nan})
            idx.append(s.index[end])
            continue

        x_bar = float(np.mean(seg))
        X = (km.loc[mask, "x"].to_numpy(dtype=float) - x_bar).reshape(-1, 1)
        y = km.loc[mask, "drift"].to_numpy(dtype=float).reshape(-1, 1)
        A = np.hstack([np.ones((X.shape[0], 1)), X])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope = float(coef[1, 0])

        out.append({"drift_slope": slope, "return_rate_drift": -slope})
        idx.append(s.index[end])

    return pd.DataFrame(out, index=pd.Index(idx, name=s.index.name))


def compute_rolling_linearized_return_rate(series, window_size=50, stride=1, dt=1.0):
    """
    Rolling local linearization using increments: Δx/dt ≈ a0 + a1 * x.
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    x = s.to_numpy(dtype=float)
    n = int(x.size)
    w = int(window_size)
    st = int(stride)
    if w < 5:
        raise ValueError("window_size must be >= 5")

    out = []
    idx = []

    for end in range(w - 1, n, st):
        seg = x[end - w + 1 : end + 1]
        if not np.all(np.isfinite(seg)) or seg.size < 3:
            out.append({"linear_drift_slope": np.nan, "return_rate_linear": np.nan})
            idx.append(s.index[end])
            continue

        dx = np.diff(seg) / float(dt)
        x_mid = seg[:-1]
        A = np.vstack([np.ones_like(x_mid), x_mid]).T
        coef, *_ = np.linalg.lstsq(A, dx, rcond=None)
        slope = float(coef[1])

        out.append({"linear_drift_slope": slope, "return_rate_linear": -slope})
        idx.append(s.index[end])

    return pd.DataFrame(out, index=pd.Index(idx, name=s.index.name))
