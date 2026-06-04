import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import root


def simulate_ode(
    rhs,
    x0,
    t_max=100.0,
    dt=0.1,
    t0=0.0,
    params=None,
    method="RK45",
    rtol=1e-6,
    atol=1e-9,
):
    """
    Simulate a (possibly multi-dimensional) ODE using scipy.solve_ivp.

    Parameters
    ----------
    rhs : callable
        Function f(t, x, params) -> dx/dt. If params is unused, accept it and ignore.
    x0 : float or array-like
        Initial condition.
    t_max : float
        End time.
    dt : float
        Output sampling interval.
    t0 : float
        Start time.
    params : dict or any
        Extra parameters passed to rhs.
    method : str
        solve_ivp method, e.g. "RK45", "Radau", "BDF".
    rtol, atol : float
        Solver tolerances.

    Returns
    -------
    pd.DataFrame
        Columns: time plus state (1D) or state_0..state_{d-1} (dD).
    """
    x0_arr = np.asarray(x0, dtype=float)
    if x0_arr.ndim == 0:
        x0_arr = x0_arr.reshape(1)

    t_eval = np.arange(float(t0), float(t_max) + float(dt) * 0.5, float(dt))

    def fun(t, x):
        return np.asarray(rhs(t, x, params), dtype=float)

    sol = solve_ivp(
        fun,
        t_span=(float(t0), float(t_max)),
        y0=x0_arr,
        t_eval=t_eval,
        method=method,
        rtol=rtol,
        atol=atol,
        vectorized=False,
    )

    states = sol.y.T
    if states.shape[1] == 1:
        out = pd.DataFrame({"time": sol.t, "state": states[:, 0]})
    else:
        out = pd.DataFrame({"time": sol.t})
        for j in range(states.shape[1]):
            out[f"state_{j}"] = states[:, j]
    return out


def simulate_sde_euler_maruyama(
    drift,
    diffusion,
    x0,
    t_max=100.0,
    dt=0.1,
    t0=0.0,
    params=None,
    random_seed=None,
):
    """
    Simulate an SDE dX = a(t, X) dt + b(t, X) dW using Euler-Maruyama.

    Parameters
    ----------
    drift : callable
        a(t, x, params) -> array-like (d,).
    diffusion : callable or float or array-like
        b(t, x, params) -> array-like (d,) for diagonal noise, or scalar for 1D additive noise.
    x0 : float or array-like
        Initial condition.
    t_max, dt, t0 : float
        Time configuration.
    params : dict or any
        Extra parameters passed to drift/diffusion.
    random_seed : int or None
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: time plus state (1D) or state_0..state_{d-1}.
    """
    rng = np.random.default_rng(random_seed)

    x = np.asarray(x0, dtype=float)
    if x.ndim == 0:
        x = x.reshape(1)
    d = int(x.size)

    n_steps = int(np.floor((float(t_max) - float(t0)) / float(dt))) + 1
    t = float(t0) + np.arange(n_steps) * float(dt)
    x_path = np.zeros((n_steps, d), dtype=float)
    x_path[0] = x

    sqrt_dt = np.sqrt(float(dt))

    for i in range(n_steps - 1):
        ti = t[i]
        xi = x_path[i]
        a = np.asarray(drift(ti, xi, params), dtype=float).reshape(d)

        if callable(diffusion):
            b = diffusion(ti, xi, params)
        else:
            b = diffusion

        b = np.asarray(b, dtype=float)
        if b.ndim == 0:
            b_vec = np.full(d, float(b))
        else:
            b_vec = b.reshape(d)

        dw = rng.normal(0.0, 1.0, size=d) * sqrt_dt
        x_path[i + 1] = xi + a * float(dt) + b_vec * dw

    if d == 1:
        return pd.DataFrame({"time": t, "state": x_path[:, 0]})

    out = pd.DataFrame({"time": t})
    for j in range(d):
        out[f"state_{j}"] = x_path[:, j]
    return out


def jacobian_fd(rhs, x, t=0.0, params=None, eps=1e-6):
    """
    Finite-difference Jacobian for f(t, x, params).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        x = x.reshape(1)
    n = int(x.size)

    f0 = np.asarray(rhs(float(t), x, params), dtype=float).reshape(n)
    J = np.zeros((n, n), dtype=float)
    step = float(eps)

    for j in range(n):
        dx = np.zeros(n, dtype=float)
        dx[j] = step
        fp = np.asarray(rhs(float(t), x + dx, params), dtype=float).reshape(n)
        fm = np.asarray(rhs(float(t), x - dx, params), dtype=float).reshape(n)
        J[:, j] = (fp - fm) / (2.0 * step)

    return J


def find_equilibrium(rhs, x0, t=0.0, params=None, method="hybr"):
    """
    Find an equilibrium x* such that rhs(t, x*, params) = 0.
    """
    x0_arr = np.asarray(x0, dtype=float)
    if x0_arr.ndim == 0:
        x0_arr = x0_arr.reshape(1)

    def fun(x):
        return np.asarray(rhs(float(t), np.asarray(x, dtype=float), params), dtype=float)

    res = root(fun, x0_arr, method=method)
    return {"x": res.x, "success": bool(res.success), "message": str(res.message)}


def stability_eigenvalues(J):
    """
    Eigenvalues of a Jacobian matrix.
    """
    J = np.asarray(J, dtype=float)
    return np.linalg.eigvals(J)


def leading_eigenvalue_realpart(J):
    """
    Leading eigenvalue real part (max Re(lambda)).
    """
    eigs = stability_eigenvalues(J)
    return float(np.max(np.real(eigs)))


def classify_equilibrium(J, tol=1e-10):
    """
    Classify equilibrium stability based on Jacobian eigenvalues.
    """
    eigs = stability_eigenvalues(J)
    re = np.real(eigs)
    max_re = float(np.max(re))
    if max_re < -float(tol):
        label = "stable"
    elif max_re > float(tol):
        label = "unstable"
    else:
        label = "marginal"
    return {"label": label, "eigenvalues": eigs, "leading_real_part": max_re}

