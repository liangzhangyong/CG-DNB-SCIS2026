import numpy as np
import pandas as pd

from .statdyn import dynamic_mode_decomposition


def fill_missing_rows(x):
    y = np.asarray(x, dtype=float).copy()
    if y.ndim != 2:
        raise ValueError("x must be a 2D array with shape (nodes, time)")
    if not np.any(~np.isfinite(y)):
        return y
    row_mean = np.nanmean(y, axis=1)
    global_mean = np.nanmean(y)
    if not np.isfinite(global_mean):
        global_mean = 0.0
    row_mean = np.where(np.isfinite(row_mean), row_mean, global_mean)
    rows, cols = np.where(~np.isfinite(y))
    y[rows, cols] = row_mean[rows]
    return y


def standardize_rows(x):
    y = fill_missing_rows(x)
    y = y - np.mean(y, axis=1, keepdims=True)
    y = y / (np.std(y, axis=1, keepdims=True) + 1e-12)
    return y


def discretize_rows(x, bins=4):
    y = standardize_rows(x)
    out = np.zeros(y.shape, dtype=int)
    qs = np.linspace(0.0, 1.0, int(bins) + 1)[1:-1]
    for i in range(y.shape[0]):
        edges = np.quantile(y[i], qs)
        edges = np.unique(edges[np.isfinite(edges)])
        if edges.size > 0:
            out[i] = np.searchsorted(edges, y[i], side="right")
    return np.clip(out, 0, int(bins) - 1)


def transfer_entropy_codes(source_codes, target_codes, bins=4):
    b = int(bins)
    s = np.asarray(source_codes, dtype=int)
    t = np.asarray(target_codes, dtype=int)
    n = min(s.size, t.size)
    if n < 3:
        return np.nan
    s0 = np.clip(s[: n - 1], 0, b - 1)
    t0 = np.clip(t[: n - 1], 0, b - 1)
    t1 = np.clip(t[1:n], 0, b - 1)
    c123 = np.bincount(t1 * b * b + t0 * b + s0, minlength=b * b * b).astype(float)
    c10 = np.bincount(t1 * b + t0, minlength=b * b).astype(float).reshape(b, b)
    c0s = np.bincount(t0 * b + s0, minlength=b * b).astype(float).reshape(b, b)
    c0 = np.bincount(t0, minlength=b).astype(float)
    total = float(max(1, n - 1))
    te = 0.0
    for code in np.flatnonzero(c123):
        i1 = code // (b * b)
        rem = code - i1 * b * b
        i0 = rem // b
        isrc = rem - i0 * b
        den1 = c0s[i0, isrc]
        den2 = c0[i0]
        if den1 <= 0 or den2 <= 0:
            continue
        p1 = c123[code] / den1
        p2 = c10[i1, i0] / den2
        if p1 > 0 and p2 > 0:
            te += (c123[code] / total) * np.log(p1 / p2)
    return float(max(0.0, te))


def causal_adjacency_te(data, bins=4):
    x = fill_missing_rows(data)
    codes = discretize_rows(x, bins=bins)
    n_nodes = codes.shape[0]
    adj = np.zeros((n_nodes, n_nodes), dtype=float)
    for target in range(n_nodes):
        for source in range(n_nodes):
            if source != target:
                adj[target, source] = transfer_entropy_codes(codes[source], codes[target], bins=bins)
    return adj


def causal_candidate_sets(adjacency, top_k=8, threshold=None):
    a = np.asarray(adjacency, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    sym = a + a.T
    n = sym.shape[0]
    sets = []
    for i in range(n):
        vals = sym[i].copy()
        vals[i] = -np.inf
        if threshold is None:
            order = np.argsort(vals)[::-1]
            chosen = order[np.isfinite(vals[order])][: min(int(top_k), n - 1)]
        else:
            chosen = np.flatnonzero(vals > float(threshold))
            if chosen.size > int(top_k):
                order = chosen[np.argsort(vals[chosen])[::-1]]
                chosen = order[: int(top_k)]
        sets.append(np.unique(np.concatenate([[i], chosen])).astype(int))
    return sets


def euclidean_candidate_sets_grid(grid_shape, radius=1):
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    sets = []
    r = int(radius)
    for i in range(rows):
        for j in range(cols):
            nodes = []
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ii = i + di
                    jj = j + dj
                    if 0 <= ii < rows and 0 <= jj < cols:
                        nodes.append(ii * cols + jj)
            sets.append(np.asarray(nodes, dtype=int))
    return sets


def dnb_components(data, module_indices):
    x = fill_missing_rows(data)
    module = np.unique(np.asarray(module_indices, dtype=int))
    if module.size == 0:
        return np.nan, np.nan, np.nan
    outside = np.setdiff1d(np.arange(x.shape[0], dtype=int), module)
    xm = x[module]
    sd_in = float(np.mean(np.std(xm, axis=1, ddof=1))) if xm.shape[1] > 1 else 0.0
    if module.size >= 2:
        cm = np.nan_to_num(np.corrcoef(xm), nan=0.0, posinf=0.0, neginf=0.0)
        iu = np.triu_indices(module.size, k=1)
        pcc_in = float(np.mean(np.abs(cm[iu]))) if iu[0].size else 0.0
    else:
        pcc_in = 0.0
    if outside.size > 0:
        all_idx = np.concatenate([module, outside])
        ca = np.nan_to_num(np.corrcoef(x[all_idx]), nan=0.0, posinf=0.0, neginf=0.0)
        block = ca[: module.size, module.size :]
        pcc_out = float(np.mean(np.abs(block))) if block.size else 0.0
    else:
        pcc_out = 0.0
    return sd_in, pcc_in, pcc_out


def graph_dmd_decay(data, module_indices=None, dt=1.0, rank=None):
    x = fill_missing_rows(data)
    if module_indices is not None:
        x = x[np.unique(np.asarray(module_indices, dtype=int))]
    x = x - np.mean(x, axis=1, keepdims=True)
    if x.shape[0] < 1 or x.shape[1] < 4:
        return np.nan
    r = rank if rank is not None else min(6, x.shape[0], x.shape[1] - 1)
    res = dynamic_mode_decomposition(x, dt=dt, rank=r)
    omega = res.get("omega", np.asarray([], dtype=complex))
    if omega.size == 0:
        return np.nan
    return float(np.max(np.real(omega)))


def score_cgdnb_candidates(data, candidate_sets, epsilon=1e-4, include_decay=False, dt=1.0, rank=None, eta=1e-3):
    rows = []
    for idx, module in enumerate(candidate_sets):
        sd_in, pcc_in, pcc_out = dnb_components(data, module)
        score = (sd_in * pcc_in) / (pcc_out + float(epsilon)) if np.isfinite(sd_in + pcc_in + pcc_out) else np.nan
        gamma = np.nan
        risk = score
        if include_decay:
            gamma = graph_dmd_decay(data, module, dt=dt, rank=rank)
            if np.isfinite(gamma):
                risk = score / (abs(gamma) + float(eta))
        rows.append(
            {
                "candidate": idx,
                "size": int(len(module)),
                "sd_in": sd_in,
                "pcc_in": pcc_in,
                "pcc_out": pcc_out,
                "score": score,
                "gamma": gamma,
                "risk": risk,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty or not np.any(np.isfinite(df["risk"].to_numpy(dtype=float))):
        return df, None, None
    best_row = int(np.nanargmax(df["risk"].to_numpy(dtype=float)))
    return df, candidate_sets[best_row], df.iloc[best_row].to_dict()


def localization_scores(predicted, truth):
    p = set(np.asarray(predicted, dtype=int).tolist())
    t = set(np.asarray(truth, dtype=int).tolist())
    if not p or not t:
        return {"hit": 0.0, "iou": 0.0}
    inter = len(p & t)
    union = len(p | t)
    return {"hit": float(inter > 0), "iou": inter / float(union) if union else 0.0}
