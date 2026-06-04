import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

def _as_state_vector(x):
    v = np.asarray(x, dtype=complex).ravel()
    if v.size == 0:
        raise ValueError("empty state")
    nrm = float(np.linalg.norm(v))
    if not np.isfinite(nrm) or nrm <= 0:
        raise ValueError("invalid state norm")
    return v / nrm

def _as_density_matrix(x):
    m = np.asarray(x, dtype=complex)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("density matrix must be square 2D array")
    tr = np.trace(m)
    trv = complex(tr)
    if abs(trv) == 0 or not np.isfinite(trv.real) or not np.isfinite(trv.imag):
        raise ValueError("invalid density matrix trace")
    return m / trv

def state_fidelity(a, b):
    """
    Fidelity between quantum states.

    Supports:
    - pure states (1D complex vectors): F = |<a|b>|^2
    - mixed states (2D density matrices): Uhlmann fidelity

    Returns
    -------
    float
        Fidelity in [0, 1] (numerically clipped).
    """
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    if a_arr.ndim == 1 and b_arr.ndim == 1:
        va = _as_state_vector(a_arr)
        vb = _as_state_vector(b_arr)
        f = abs(np.vdot(va, vb)) ** 2
        return float(min(max(float(np.real_if_close(f)), 0.0), 1.0))

    if a_arr.ndim == 2 and b_arr.ndim == 2:
        rho = _as_density_matrix(a_arr)
        sigma = _as_density_matrix(b_arr)
        srho = sqrtm(rho)
        x = srho @ sigma @ srho
        sx = sqrtm(x)
        tr = np.trace(sx)
        f = (np.real_if_close(tr) ** 2).real
        if not np.isfinite(f):
            return np.nan
        return float(min(max(float(f), 0.0), 1.0))

    raise ValueError("a and b must both be 1D state vectors or 2D density matrices")

def von_neumann_entropy(rho, base=np.e):
    """
    Von Neumann entropy S(rho) = -Tr(rho log rho).
    """
    m = _as_density_matrix(rho)
    h = 0.5 * (m + m.conj().T)
    w = np.linalg.eigvalsh(h)
    w = np.real_if_close(w).astype(float)
    w = np.maximum(w, 0.0)
    s = float(np.sum(w))
    if not np.isfinite(s) or s <= 0:
        return np.nan
    w = w / s
    w = w[w > 0]
    if w.size == 0:
        return 0.0
    ent = float(-np.sum(w * np.log(w)))
    if base != np.e:
        ent = ent / float(np.log(float(base)))
    return ent

def partial_trace_bipartite(rho_ab, dims, trace_out="B"):
    """
    Partial trace for a bipartite density matrix rho_AB.

    Parameters
    ----------
    rho_ab : array-like, shape (dA*dB, dA*dB)
    dims : tuple[int, int]
        (dA, dB)
    trace_out : {"A", "B"}

    Returns
    -------
    np.ndarray
        Reduced density matrix.
    """
    d_a, d_b = (int(dims[0]), int(dims[1]))
    rho = _as_density_matrix(rho_ab)
    if rho.shape != (d_a * d_b, d_a * d_b):
        raise ValueError("rho_ab shape does not match dims")

    r4 = rho.reshape(d_a, d_b, d_a, d_b)
    if trace_out.upper() == "B":
        return np.einsum("abcb->ac", r4)
    if trace_out.upper() == "A":
        return np.einsum("abac->bc", r4)
    raise ValueError('trace_out must be "A" or "B"')

def quantum_mutual_information(rho_ab, dims, base=np.e):
    """
    Quantum mutual information I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB).
    """
    rho_ab_n = _as_density_matrix(rho_ab)
    rho_a = partial_trace_bipartite(rho_ab_n, dims=dims, trace_out="B")
    rho_b = partial_trace_bipartite(rho_ab_n, dims=dims, trace_out="A")
    return float(von_neumann_entropy(rho_a, base=base) + von_neumann_entropy(rho_b, base=base) - von_neumann_entropy(rho_ab_n, base=base))

def rolling_fidelity_susceptibility_pure(states, params):
    """
    Fidelity susceptibility (Bures metric) along a parameter path for pure states.

    Uses a forward finite difference:
        chi(θ_i) ≈ 2 * (1 - sqrt(F(ψ_i, ψ_{i+1}))) / (Δθ_i)^2

    Parameters
    ----------
    states : array-like, shape (n, d)
        Pure states as complex vectors.
    params : array-like, shape (n,)
        Parameter values θ.

    Returns
    -------
    pd.DataFrame
        Columns:
            fidelity_forward, dtheta_forward, fidelity_susceptibility
    """
    psi = np.asarray(states, dtype=complex)
    theta = np.asarray(params, dtype=float)
    if psi.ndim != 2:
        raise ValueError("states must be 2D (n, d)")
    if theta.ndim != 1 or theta.size != psi.shape[0]:
        raise ValueError("params must be 1D and match states length")

    n = int(theta.size)
    fwd_f = np.full(n, np.nan, dtype=float)
    fwd_dt = np.full(n, np.nan, dtype=float)
    chi = np.full(n, np.nan, dtype=float)

    for i in range(n - 1):
        f = state_fidelity(psi[i], psi[i + 1])
        dt = float(theta[i + 1] - theta[i])
        fwd_f[i] = f
        fwd_dt[i] = dt
        if np.isfinite(f) and np.isfinite(dt) and dt != 0:
            chi[i] = float(2.0 * (1.0 - np.sqrt(max(min(f, 1.0), 0.0))) / (dt * dt))

    return pd.DataFrame(
        {"fidelity_forward": fwd_f, "dtheta_forward": fwd_dt, "fidelity_susceptibility": chi},
        index=np.arange(n),
    )

def rolling_quantum_fisher_information_pure(states, params):
    """
    Quantum Fisher information along a parameter path for pure states.

    With the same forward approximation:
        I_Q(θ_i) ≈ 4 * chi(θ_i)
               ≈ 8 * (1 - sqrt(F(ψ_i, ψ_{i+1}))) / (Δθ_i)^2
    """
    df = rolling_fidelity_susceptibility_pure(states, params)
    qfi = 4.0 * df["fidelity_susceptibility"].to_numpy(dtype=float)
    df2 = df.copy()
    df2["quantum_fisher_information"] = qfi
    return df2

