import numpy as np
import pandas as pd

def procrustes_align(source, target, scaling=True):
    """
    Align a landmark configuration to a target using (orthogonal) Procrustes.

    Parameters
    ----------
    source : array-like, shape (n_landmarks, n_dims)
    target : array-like, shape (n_landmarks, n_dims)
    scaling : bool
        If True, scale shapes to unit Frobenius norm before alignment.

    Returns
    -------
    dict
        {
            "aligned": np.ndarray,
            "rotation": np.ndarray,
            "scale_source": float,
            "scale_target": float,
        }
    """
    x = np.asarray(source, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("source and target must be 2D arrays (n_landmarks, n_dims)")
    if x.shape != y.shape:
        raise ValueError("source and target must have the same shape")

    x0 = x - np.mean(x, axis=0, keepdims=True)
    y0 = y - np.mean(y, axis=0, keepdims=True)

    sx = float(np.linalg.norm(x0))
    sy = float(np.linalg.norm(y0))
    if scaling:
        if sx > 0:
            x0 = x0 / sx
        if sy > 0:
            y0 = y0 / sy

    m = x0.T @ y0
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    r = u @ vt
    aligned = x0 @ r

    return {"aligned": aligned, "rotation": r, "scale_source": sx, "scale_target": sy}

def generalized_procrustes(landmarks, max_iter=50, tol=1e-7, scaling=True):
    """
    Generalized Procrustes Analysis (GPA) for multiple specimens.

    Parameters
    ----------
    landmarks : array-like, shape (n_specimens, n_landmarks, n_dims)
        Landmark coordinates per specimen.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance on mean-shape change.
    scaling : bool
        If True, scale each specimen to unit norm during alignment.

    Returns
    -------
    dict
        {
            "aligned": np.ndarray,
            "mean_shape": np.ndarray,
            "procrustes_distance": np.ndarray,
        }
    """
    x = np.asarray(landmarks, dtype=float)
    if x.ndim != 3:
        raise ValueError("landmarks must be a 3D array (n_specimens, n_landmarks, n_dims)")
    n, k, d = x.shape
    if n < 2 or k < 3 or d < 2:
        raise ValueError("need at least 2 specimens, 3 landmarks, and 2 dimensions")

    mean_shape = x[0] - np.mean(x[0], axis=0, keepdims=True)
    norm0 = float(np.linalg.norm(mean_shape))
    if scaling and norm0 > 0:
        mean_shape = mean_shape / norm0

    aligned = np.zeros_like(x, dtype=float)
    dist = np.full(n, np.nan, dtype=float)

    for _ in range(int(max_iter)):
        for i in range(n):
            res = procrustes_align(x[i], mean_shape, scaling=scaling)
            aligned[i] = res["aligned"]
            diff = aligned[i] - mean_shape
            dist[i] = float(np.linalg.norm(diff))

        new_mean = np.mean(aligned, axis=0)
        new_mean = new_mean - np.mean(new_mean, axis=0, keepdims=True)
        normm = float(np.linalg.norm(new_mean))
        if scaling and normm > 0:
            new_mean = new_mean / normm

        delta = float(np.linalg.norm(new_mean - mean_shape))
        mean_shape = new_mean
        if np.isfinite(delta) and delta <= tol:
            break

    return {"aligned": aligned, "mean_shape": mean_shape, "procrustes_distance": dist}

def shape_pca(aligned_landmarks, n_components=None):
    """
    PCA on aligned landmark coordinates (flattened).

    Parameters
    ----------
    aligned_landmarks : array-like, shape (n_specimens, n_landmarks, n_dims)
    n_components : int or None

    Returns
    -------
    dict
        {
            "scores": np.ndarray,
            "components": np.ndarray,
            "explained_variance_ratio": np.ndarray,
            "mean_vector": np.ndarray,
        }
    """
    x = np.asarray(aligned_landmarks, dtype=float)
    if x.ndim != 3:
        raise ValueError("aligned_landmarks must be 3D (n_specimens, n_landmarks, n_dims)")
    n = int(x.shape[0])
    p = int(np.prod(x.shape[1:]))
    z = x.reshape(n, p)
    mean_vec = np.mean(z, axis=0, keepdims=True)
    zc = z - mean_vec

    u, s, vt = np.linalg.svd(zc, full_matrices=False)
    if n_components is None:
        n_components = int(min(n - 1, vt.shape[0]))
    n_components = int(max(1, min(n_components, vt.shape[0])))

    comps = vt[:n_components]
    scores = zc @ comps.T
    var = (s**2) / float(max(1, n - 1))
    total = float(np.sum(var)) if np.sum(var) > 0 else np.nan
    evr = var[:n_components] / total if np.isfinite(total) and total > 0 else np.full(n_components, np.nan, dtype=float)

    return {
        "scores": scores,
        "components": comps,
        "explained_variance_ratio": evr,
        "mean_vector": mean_vec.ravel(),
    }

def rolling_shape_ews(pc_scores, window_size=20, component=0, metrics=("var", "ac1")):
    """
    Apply classic rolling EWS to a chosen PCA score from shape trajectories.

    Parameters
    ----------
    pc_scores : array-like or pd.DataFrame
        PCA scores over specimens/time, shape (n, n_components).
    window_size : int
    component : int
        Which PC component to use (0-based).
    metrics : tuple[str]
        Passed to compute_rolling_ews.

    Returns
    -------
    pd.DataFrame
        Rolling EWS metrics for the selected PC score.
    """
    from .ews import compute_rolling_ews

    if isinstance(pc_scores, pd.DataFrame):
        if component < 0 or component >= pc_scores.shape[1]:
            raise ValueError("component out of range")
        s = pc_scores.iloc[:, int(component)]
        return compute_rolling_ews(s, window_size=int(window_size), metrics=list(metrics))

    x = np.asarray(pc_scores, dtype=float)
    if x.ndim != 2:
        raise ValueError("pc_scores must be 2D (n, n_components)")
    if component < 0 or component >= x.shape[1]:
        raise ValueError("component out of range")
    s = pd.Series(x[:, int(component)])
    return compute_rolling_ews(s, window_size=int(window_size), metrics=list(metrics))

