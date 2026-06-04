import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def delay_embedding(series, dimension=3, delay=1):
    """
    Takens delay embedding for a 1D time series.

    Parameters
    ----------
    series : array-like or pd.Series
        Input time series.
    dimension : int
        Embedding dimension m.
    delay : int
        Time delay tau (in samples).

    Returns
    -------
    np.ndarray
        Embedded trajectory with shape (n_embed, dimension).
    """
    x = series.values if isinstance(series, pd.Series) else np.asarray(series)
    x = np.asarray(x, dtype=float).reshape(-1)

    m = int(dimension)
    tau = int(delay)
    if m < 1 or tau < 1:
        raise ValueError("dimension and delay must be positive integers.")

    n = int(x.size)
    n_embed = n - (m - 1) * tau
    if n_embed <= 0:
        raise ValueError("Time series too short for requested embedding.")

    emb = np.empty((n_embed, m), dtype=float)
    for j in range(m):
        emb[:, j] = x[j * tau : j * tau + n_embed]
    return emb


def recurrence_matrix(embedded, eps, metric="euclidean", exclude_diagonal=True):
    """
    Compute a recurrence matrix R where R[i, j] = 1 if dist(x_i, x_j) <= eps.
    """
    X = np.asarray(embedded, dtype=float)
    if X.ndim != 2:
        raise ValueError("embedded must be 2D array.")

    D = squareform(pdist(X, metric=metric))
    R = (D <= float(eps)).astype(np.uint8)
    if exclude_diagonal:
        np.fill_diagonal(R, 0)
    return R


def _line_lengths_binary(mat, direction="diag"):
    N = int(mat.shape[0])
    lengths = []

    if direction == "diag":
        for k in range(-(N - 1), N):
            diag = np.diagonal(mat, offset=k)
            if diag.size == 0:
                continue
            run = 0
            for v in diag:
                if v:
                    run += 1
                else:
                    if run > 0:
                        lengths.append(run)
                        run = 0
            if run > 0:
                lengths.append(run)
    elif direction == "vert":
        for j in range(N):
            col = mat[:, j]
            run = 0
            for v in col:
                if v:
                    run += 1
                else:
                    if run > 0:
                        lengths.append(run)
                        run = 0
            if run > 0:
                lengths.append(run)
    else:
        raise ValueError("direction must be 'diag' or 'vert'.")

    return np.asarray(lengths, dtype=int)


def compute_rqa_metrics(R, l_min=2, v_min=2):
    """
    Compute common RQA (Recurrence Quantification Analysis) metrics from a recurrence matrix.

    Metrics returned
    ---------------
    rr : recurrence rate
    det : determinism (diagonal line structures)
    lam : laminarity (vertical line structures)
    l_max : max diagonal line length
    v_max : max vertical line length
    l_mean : mean diagonal line length (>= l_min)
    v_mean : mean vertical line length (>= v_min)
    ent : Shannon entropy of diagonal line length distribution (>= l_min)
    """
    mat = np.asarray(R, dtype=np.uint8)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("R must be a square matrix.")

    N = int(mat.shape[0])
    if N == 0:
        return {
            "rr": np.nan,
            "det": np.nan,
            "lam": np.nan,
            "l_max": np.nan,
            "v_max": np.nan,
            "l_mean": np.nan,
            "v_mean": np.nan,
            "ent": np.nan,
        }

    rr = float(mat.sum()) / float(N * N)

    diag_lengths = _line_lengths_binary(mat, direction="diag")
    vert_lengths = _line_lengths_binary(mat, direction="vert")

    l_min = int(l_min)
    v_min = int(v_min)

    if diag_lengths.size == 0:
        det = np.nan
        l_max = 0.0
        l_mean = np.nan
        ent = np.nan
    else:
        total_diag_points = float(diag_lengths.sum())
        diag_sel = diag_lengths[diag_lengths >= l_min]
        det = float(diag_sel.sum()) / total_diag_points if total_diag_points > 0 else np.nan
        l_max = float(np.max(diag_lengths)) if diag_lengths.size else 0.0
        l_mean = float(np.mean(diag_sel)) if diag_sel.size else np.nan
        if diag_sel.size:
            counts = np.bincount(diag_sel)
            counts = counts[counts > 0]
            p = counts / counts.sum()
            ent = float(-(p * np.log(p)).sum())
        else:
            ent = np.nan

    if vert_lengths.size == 0:
        lam = np.nan
        v_max = 0.0
        v_mean = np.nan
    else:
        total_vert_points = float(vert_lengths.sum())
        vert_sel = vert_lengths[vert_lengths >= v_min]
        lam = float(vert_sel.sum()) / total_vert_points if total_vert_points > 0 else np.nan
        v_max = float(np.max(vert_lengths)) if vert_lengths.size else 0.0
        v_mean = float(np.mean(vert_sel)) if vert_sel.size else np.nan

    return {
        "rr": rr,
        "det": det,
        "lam": lam,
        "l_max": l_max,
        "v_max": v_max,
        "l_mean": l_mean,
        "v_mean": v_mean,
        "ent": ent,
    }


def compute_rolling_rqa(
    series,
    window_size=200,
    stride=1,
    dimension=3,
    delay=1,
    eps=None,
    eps_quantile=0.1,
    metric="euclidean",
    l_min=2,
    v_min=2,
):
    """
    Rolling-window RQA metrics for critical transition analysis.

    Parameters
    ----------
    series : array-like or pd.Series
        Input time series.
    window_size : int
        Window length in samples.
    stride : int
        Step between window endpoints.
    dimension, delay : int
        Takens embedding parameters.
    eps : float or None
        Fixed recurrence threshold. If None, uses eps_quantile of pairwise distances per window.
    eps_quantile : float
        Quantile in (0, 1) for adaptive eps when eps is None.

    Returns
    -------
    pd.DataFrame
        Columns: rr, det, lam, l_max, v_max, l_mean, v_mean, ent.
        Indexed by the window end index from the input series.
    """
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    n = int(len(s))
    w = int(window_size)
    st = int(stride)
    if w < 5:
        raise ValueError("window_size too small for RQA.")
    if st < 1:
        raise ValueError("stride must be >= 1.")

    out_rows = []
    out_index = []

    for end in range(w - 1, n, st):
        seg = s.iloc[end - w + 1 : end + 1].astype(float).to_numpy()
        seg = seg[np.isfinite(seg)]
        if seg.size < w:
            out_rows.append({k: np.nan for k in ["rr", "det", "lam", "l_max", "v_max", "l_mean", "v_mean", "ent"]})
            out_index.append(s.index[end])
            continue

        emb = delay_embedding(seg, dimension=dimension, delay=delay)
        D = squareform(pdist(emb, metric=metric))
        if eps is None:
            q = float(eps_quantile)
            q = min(max(q, 1e-6), 1.0 - 1e-6)
            eps_val = float(np.quantile(D[np.triu_indices(D.shape[0], 1)], q))
        else:
            eps_val = float(eps)

        R = (D <= eps_val).astype(np.uint8)
        np.fill_diagonal(R, 0)

        out_rows.append(compute_rqa_metrics(R, l_min=l_min, v_min=v_min))
        out_index.append(s.index[end])

    return pd.DataFrame(out_rows, index=pd.Index(out_index, name=s.index.name))

