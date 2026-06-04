import numpy as np
import pandas as pd
from scipy.sparse import issparse, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs


def spectral_radius(adjacency):
    """
    Spectral radius (largest absolute eigenvalue) of an adjacency matrix.
    """
    a = adjacency
    if issparse(a):
        a = a.tocsr()
        vals = eigs(a.astype(float), k=1, which="LM", return_eigenvectors=False)
        return float(np.max(np.abs(vals)))

    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    vals = np.linalg.eigvals(a)
    return float(np.max(np.abs(vals)))


def giant_component_size(adjacency, directed=False):
    """
    Size of the largest connected component in an (un)directed graph.
    """
    a = adjacency
    if not issparse(a):
        a = csr_matrix(np.asarray(a, dtype=float))
    n_components, labels = connected_components(a, directed=directed, connection="weak")
    if n_components <= 0:
        return 0
    counts = np.bincount(labels)
    return int(np.max(counts)) if counts.size else 0


def compute_dnb_scores(data, module_indices, window_size=50):
    """
    Dynamic network biomarker metrics over a rolling window.
    """
    if isinstance(data, pd.DataFrame):
        x = data.to_numpy(dtype=float)
        idx = data.index
    else:
        x = np.asarray(data, dtype=float)
        idx = None
    if x.ndim != 2:
        raise ValueError("data must be 2D (time, variables)")

    n_time, n_var = x.shape
    module_indices = np.asarray(module_indices, dtype=int)
    if module_indices.size == 0:
        raise ValueError("module_indices must contain at least one index")
    if np.any(module_indices < 0) or np.any(module_indices >= n_var):
        raise ValueError("module_indices out of range")

    module_indices = np.unique(module_indices)
    outside_indices = np.setdiff1d(np.arange(n_var, dtype=int), module_indices)

    out_var = np.full(n_time, np.nan, dtype=float)
    out_cor_in = np.full(n_time, np.nan, dtype=float)
    out_cor_out = np.full(n_time, np.nan, dtype=float)

    for t in range(window_size - 1, n_time):
        w = x[t - window_size + 1 : t + 1]
        if not np.all(np.isfinite(w)):
            continue

        w_m = w[:, module_indices]
        w_m = w_m - np.mean(w_m, axis=0, keepdims=True)
        out_var[t] = float(np.mean(np.var(w_m, axis=0, ddof=1)))

        if module_indices.size >= 2:
            cm = np.corrcoef(w_m, rowvar=False)
            m = cm.shape[0]
            iu = np.triu_indices(m, k=1)
            if iu[0].size > 0:
                out_cor_in[t] = float(np.mean(cm[iu]))

        if outside_indices.size > 0 and module_indices.size > 0:
            w_o = w[:, outside_indices]
            w_o = w_o - np.mean(w_o, axis=0, keepdims=True)
            w_all = np.concatenate([w_m, w_o], axis=1)
            c_all = np.corrcoef(w_all, rowvar=False)
            m = module_indices.size
            o = outside_indices.size
            sub = c_all[:m, m : m + o]
            if sub.size > 0:
                out_cor_out[t] = float(np.mean(sub))

    if idx is None:
        index = np.arange(n_time)
    else:
        index = idx

    return pd.DataFrame(
        {
            "module_variance": out_var,
            "module_correlation": out_cor_in,
            "outside_correlation": out_cor_out,
        },
        index=index,
    )


def simulate_network_bistable(
    adjacency,
    coupling_range=(0.0, 2.0),
    dt=0.05,
    t_max=200.0,
    sigma=0.05,
    x0=0.1,
):
    """
    Toy model: coupled bistable units on a network with slowly increasing coupling.

    Local dynamics: dx = (x - x^3) dt + coupling * Laplacian(x) dt + sigma dW

    Returns
    -------
    pd.DataFrame with columns: time, mean_state, coupling
    """
    a = adjacency
    if issparse(a):
        a = a.tocsr().astype(float)
        n = a.shape[0]
        deg = np.asarray(a.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
    else:
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        n = a.shape[0]
        deg = np.sum(a, axis=1)
        deg[deg == 0] = 1.0

    n_steps = int(t_max / dt)
    time = np.linspace(0.0, t_max, n_steps)
    c = np.linspace(float(coupling_range[0]), float(coupling_range[1]), n_steps)

    x = np.full(n, float(x0), dtype=float)
    mean_state = np.full(n_steps, np.nan, dtype=float)

    dw = np.random.normal(0.0, np.sqrt(dt), size=(n_steps, n))

    for i in range(n_steps):
        coupling = c[i]

        if issparse(a):
            ax = a.dot(x)
        else:
            ax = a @ x

        lap = (ax - deg * x) / deg
        dx = (x - x**3) + coupling * lap
        x = x + dx * dt + sigma * dw[i]

        mean_state[i] = float(np.mean(x))

    return pd.DataFrame({"time": time, "mean_state": mean_state, "coupling": c})
