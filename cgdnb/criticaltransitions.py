import numpy as np
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from scipy.optimize import minimize


ArrayLike = Union[np.ndarray, Sequence[float]]


def _as_path(path: ArrayLike) -> np.ndarray:
    arr = np.asarray(path, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("path must be 1D or 2D array-like")
    return arr


def _ensure_drift(drift: Callable[[np.ndarray], ArrayLike]) -> Callable[[np.ndarray], np.ndarray]:
    def wrapped(x: ArrayLike) -> np.ndarray:
        return np.asarray(drift(np.asarray(x, dtype=float)), dtype=float)

    return wrapped


def _subnorm(vec: ArrayLike, directions: Optional[Sequence[int]] = None) -> float:
    arr = np.asarray(vec, dtype=float).ravel()
    if directions is None:
        return float(np.linalg.norm(arr))
    idx = np.asarray(directions, dtype=int)
    return float(np.linalg.norm(arr[idx]))


@dataclass
class MinimumActionPath:
    path: np.ndarray
    times: np.ndarray
    action: float
    method: str
    converged: bool
    n_iters: int
    info: Dict[str, Any]
    path_history: Optional[Sequence[np.ndarray]] = None
    action_history: Optional[Sequence[float]] = None
    lambda_: Optional[float] = None
    generalized_momentum: Optional[np.ndarray] = None
    path_velocity: Optional[np.ndarray] = None


def fw_action(
    path: ArrayLike,
    drift: Callable[[np.ndarray], ArrayLike],
    sigma: float = 1.0,
    dt: float = 1.0,
) -> float:
    """
    Freidlin-Wentzell action for a discretized path with additive isotropic noise.

    Parameters
    ----------
    path : array-like, shape (N, D) or (N,)
        Discretized state path.
    drift : callable
        Drift field b(x), returning shape-compatible array.
    sigma : float
        Noise amplitude for Q = sigma^2 I.
    dt : float
        Time step between successive path points.
    """
    x = _as_path(path)
    n = x.shape[0]
    if n < 2:
        return 0.0
    b = _ensure_drift(drift)
    dt = float(dt)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    dx = np.diff(x, axis=0)
    vel = dx / dt
    drift_vals = np.empty_like(vel)
    for k in range(vel.shape[0]):
        drift_vals[k] = b(x[k])
    diff = vel - drift_vals
    integrand = 0.5 * np.sum(diff * diff, axis=1) / (sigma ** 2)
    return float(np.sum(integrand) * dt)


def geometric_action(
    path: ArrayLike,
    drift: Callable[[np.ndarray], ArrayLike],
    sigma: float = 1.0,
) -> float:
    """
    Geometric Freidlin-Wentzell action for a discretized path.

    Parameters
    ----------
    path : array-like, shape (N, D) or (N,)
        Discretized state path.
    drift : callable
        Drift field b(x), returning shape-compatible array.
    sigma : float
        Noise amplitude for Q = sigma^2 I.
    """
    x = _as_path(path)
    n = x.shape[0]
    if n < 2:
        return 0.0
    b = _ensure_drift(drift)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    dx = np.diff(x, axis=0)
    step_len = np.linalg.norm(dx, axis=1)
    drift_vals = np.empty_like(dx)
    for k in range(dx.shape[0]):
        x_mid = x[k] + 0.5 * dx[k]
        drift_vals[k] = b(x_mid)
    b_norm = np.linalg.norm(drift_vals, axis=1)
    integrand = b_norm * step_len / (sigma ** 2)
    return float(np.sum(integrand))


def om_action(
    path: ArrayLike,
    drift: Callable[[np.ndarray], ArrayLike],
    sigma: float = 1.0,
    dt: float = 1.0,
) -> float:
    """
    Approximate Onsager-Machlup action using the Freidlin-Wentzell functional.

    This implementation ignores divergence corrections and coincides with fw_action.
    """
    return fw_action(path=path, drift=drift, sigma=sigma, dt=dt)


def action(
    path: ArrayLike,
    drift: Callable[[np.ndarray], ArrayLike],
    sigma: float = 1.0,
    dt: float = 1.0,
    kind: str = "fw",
) -> float:
    """
    Unified interface for Freidlin-Wentzell, geometric, and Onsager-Machlup actions.

    Parameters
    ----------
    kind : {"fw", "freidlin-wentzell", "geometric", "geom", "om", "onsager-machlup"}
        Type of action functional.
    """
    k = str(kind).lower()
    if k in ("fw", "freidlin-wentzell", "freidlin_wentzell"):
        return fw_action(path=path, drift=drift, sigma=sigma, dt=dt)
    if k in ("geometric", "geom"):
        return geometric_action(path=path, drift=drift, sigma=sigma)
    if k in ("om", "onsager-machlup", "onsager_machlup"):
        return om_action(path=path, drift=drift, sigma=sigma, dt=dt)
    raise ValueError(f"Unknown action kind '{kind}'")


def _initial_path(x_start: np.ndarray, x_end: np.ndarray, n_points: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n_points)
    return np.outer(1.0 - s, x_start) + np.outer(s, x_end)


def _prepare_endpoints(
    x_start: ArrayLike,
    x_end: ArrayLike,
) -> np.ndarray:
    xs = np.asarray(x_start, dtype=float).ravel()
    xe = np.asarray(x_end, dtype=float).ravel()
    if xs.size != xe.size:
        raise ValueError("x_start and x_end must have the same dimension")
    return np.stack([xs, xe], axis=0)


def min_action_method(
    drift: Callable[[np.ndarray], ArrayLike],
    x_start: ArrayLike,
    x_end: ArrayLike,
    T: float,
    n_points: int = 100,
    sigma: float = 1.0,
    maxiter: int = 200,
    method: str = "L-BFGS-B",
) -> MinimumActionPath:
    """
    Minimum action method using a discretized Freidlin-Wentzell functional.

    Optimizes interior path points while keeping endpoints fixed.
    """
    endpoints = _prepare_endpoints(x_start, x_end)
    xs = endpoints[0]
    xe = endpoints[1]
    d = xs.size
    n = int(n_points)
    if n < 2:
        raise ValueError("n_points must be at least 2")
    T = float(T)
    times = np.linspace(0.0, T, n)
    dt = T / float(max(n - 1, 1))
    if n == 2:
        path = np.vstack([xs, xe])
        act = fw_action(path, drift, sigma=sigma, dt=dt)
        return MinimumActionPath(
            path=path,
            times=times,
            action=act,
            method="MAM",
            converged=True,
            n_iters=0,
            info={},
        )

    path0 = _initial_path(xs, xe, n_points=n)
    inner0 = path0[1:-1].reshape(-1)
    b = _ensure_drift(drift)

    def objective(z: np.ndarray) -> float:
        inner = np.asarray(z, dtype=float).reshape(n - 2, d)
        full = np.vstack([xs, inner, xe])
        return fw_action(full, b, sigma=sigma, dt=dt)

    res = minimize(objective, inner0, method=method, options={"maxiter": int(maxiter)})
    inner_star = np.asarray(res.x, dtype=float).reshape(n - 2, d)
    path = np.vstack([xs, inner_star, xe])
    act = fw_action(path, b, sigma=sigma, dt=dt)
    return MinimumActionPath(
        path=path,
        times=times,
        action=act,
        method="MAM",
        converged=bool(res.success),
        n_iters=int(res.nit),
        info={"message": res.message, "status": int(res.status)},
    )


def geometric_min_action_method(
    drift: Callable[[np.ndarray], ArrayLike],
    x_start: ArrayLike,
    x_end: ArrayLike,
    n_points: int = 100,
    sigma: float = 1.0,
    maxiter: int = 200,
    method: str = "L-BFGS-B",
) -> MinimumActionPath:
    """
    Geometric minimum action method using the geometric Freidlin-Wentzell functional.

    Optimizes interior path points while keeping endpoints fixed.
    """
    endpoints = _prepare_endpoints(x_start, x_end)
    xs = endpoints[0]
    xe = endpoints[1]
    d = xs.size
    n = int(n_points)
    if n < 2:
        raise ValueError("n_points must be at least 2")
    times = np.linspace(0.0, 1.0, n)
    if n == 2:
        path = np.vstack([xs, xe])
        act = geometric_action(path, drift, sigma=sigma)
        return MinimumActionPath(
            path=path,
            times=times,
            action=act,
            method="gMAM",
            converged=True,
            n_iters=0,
            info={},
        )

    path0 = _initial_path(xs, xe, n_points=n)
    inner0 = path0[1:-1].reshape(-1)
    b = _ensure_drift(drift)

    def objective(z: np.ndarray) -> float:
        inner = np.asarray(z, dtype=float).reshape(n - 2, d)
        full = np.vstack([xs, inner, xe])
        return geometric_action(full, b, sigma=sigma)

    res = minimize(objective, inner0, method=method, options={"maxiter": int(maxiter)})
    inner_star = np.asarray(res.x, dtype=float).reshape(n - 2, d)
    path = np.vstack([xs, inner_star, xe])
    act = geometric_action(path, b, sigma=sigma)
    return MinimumActionPath(
        path=path,
        times=times,
        action=act,
        method="gMAM",
        converged=bool(res.success),
        n_iters=int(res.nit),
        info={"message": res.message, "status": int(res.status)},
    )


def simple_geometric_min_action_method(
    drift: Callable[[np.ndarray], ArrayLike],
    x_start: ArrayLike,
    x_end: ArrayLike,
    n_points: int = 100,
    sigma: float = 1.0,
    maxiter: int = 200,
    method: str = "L-BFGS-B",
) -> MinimumActionPath:
    """
    Simple geometric minimum action method (sgMAM) based on geometric_action.

    This is a convenience alias for geometric_min_action_method.
    """
    return geometric_min_action_method(
        drift=drift,
        x_start=x_start,
        x_end=x_end,
        n_points=n_points,
        sigma=sigma,
        maxiter=maxiter,
        method=method,
    )


def string_method(
    drift: Callable[[np.ndarray], ArrayLike],
    x_start: ArrayLike,
    x_end: ArrayLike,
    n_points: int = 100,
    dt: float = 0.01,
    n_iterations: int = 200,
    reparam_every: int = 1,
    sigma: float = 1.0,
) -> MinimumActionPath:
    """
    Deterministic string method for gradient-like systems.

    Evolves a discrete path along the drift field with periodic reparameterization.
    """
    endpoints = _prepare_endpoints(x_start, x_end)
    xs = endpoints[0]
    xe = endpoints[1]
    d = xs.size
    n = int(n_points)
    if n < 2:
        raise ValueError("n_points must be at least 2")
    b = _ensure_drift(drift)
    path = _initial_path(xs, xe, n_points=n)
    dt = float(dt)
    times = np.linspace(0.0, 1.0, n)
    for it in range(int(n_iterations)):
        vel = np.zeros_like(path)
        for i in range(1, n - 1):
            vel[i] = b(path[i])
        path = path + dt * vel
        path[0] = xs
        path[-1] = xe
        if reparam_every > 0 and (it + 1) % int(reparam_every) == 0:
            seg = np.diff(path, axis=0)
            seg_len = np.linalg.norm(seg, axis=1)
            s = np.concatenate(([0.0], np.cumsum(seg_len)))
            if s[-1] > 0:
                s = s / s[-1]
            else:
                s = np.linspace(0.0, 1.0, n)
            s_uniform = np.linspace(0.0, 1.0, n)
            new_path = np.empty_like(path)
            for j in range(d):
                new_path[:, j] = np.interp(s_uniform, s, path[:, j])
            path = new_path
    act = geometric_action(path, b, sigma=float(sigma))
    return MinimumActionPath(
        path=path,
        times=times,
        action=act,
        method="string",
        converged=True,
        n_iters=int(n_iterations),
        info={},
    )


action_minimizer = min_action_method


@dataclass
class ForcingProfile:
    profile: Callable[[float], float]
    interval: Tuple[float, float]

    def __call__(self, s: float) -> float:
        a, b = self.interval
        if b <= a:
            raise ValueError("ForcingProfile interval must have b > a")
        u = (s - a) / (b - a)
        return float(self.profile(u))


def make_linear_forcing(interval: Tuple[float, float]) -> ForcingProfile:
    def prof(u: float) -> float:
        return float(u)

    return ForcingProfile(profile=prof, interval=interval)


def make_tanh_forcing(interval: Tuple[float, float]) -> ForcingProfile:
    def prof(u: float) -> float:
        return float(np.tanh(2.0 * u - 1.0) * 0.5 + 0.5)

    return ForcingProfile(profile=prof, interval=interval)


@dataclass
class RateSystem:
    rhs: Callable[[float, np.ndarray, Any], ArrayLike]
    params: Any
    param_index: Union[int, str]
    forcing_profile: ForcingProfile
    forcing_start_time: float = 0.0
    forcing_duration: float = 1.0
    forcing_scale: float = 1.0

    def time_to_forcing_coordinate(self, t: float) -> float:
        return (float(t) - float(self.forcing_start_time)) / float(self.forcing_duration)

    def parameter_value(self, t: float) -> float:
        s = self.time_to_forcing_coordinate(t)
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return float(self.forcing_scale)
        return float(self.forcing_scale) * self.forcing_profile(s)

    def params_with_forcing(self, t: float) -> Any:
        base = self.params
        value = self.parameter_value(t)
        idx = self.param_index
        if isinstance(base, dict):
            new_p = dict(base)
            new_p[idx] = value
            return new_p
        arr = np.array(base, copy=True)
        arr[int(idx)] = value
        return arr

    def rhs_with_forcing(self, t: float, x: ArrayLike) -> np.ndarray:
        p = self.params_with_forcing(t)
        return np.asarray(self.rhs(float(t), np.asarray(x, dtype=float), p), dtype=float)


def set_forcing_duration(rate_system: RateSystem, duration: float) -> None:
    rate_system.forcing_duration = float(duration)


def set_forcing_scale(rate_system: RateSystem, scale: float) -> None:
    rate_system.forcing_scale = float(scale)


def set_forcing_start(rate_system: RateSystem, start_time: float) -> None:
    rate_system.forcing_start_time = float(start_time)


@dataclass
class TransitionStatistics:
    success_rate: float
    residence_time: float
    transition_time: float
    rareness: float


@dataclass
class TransitionEnsemble:
    paths: List[np.ndarray]
    times: List[np.ndarray]
    stats: TransitionStatistics


def _transition_once(
    drift: Callable[[float, np.ndarray, Any], ArrayLike],
    diffusion: Union[Callable[[float, np.ndarray, Any], ArrayLike], float, ArrayLike],
    x_i: ArrayLike,
    x_f: ArrayLike,
    radii: Tuple[float, float],
    tmax: float,
    dt: float,
    radius_directions: Optional[Sequence[int]],
    cut_start: bool,
    params: Any,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    x0 = np.asarray(x_i, dtype=float).ravel()
    xf = np.asarray(x_f, dtype=float).ravel()
    d = x0.size
    rad_i, rad_f = float(radii[0]), float(radii[1])
    n_steps = int(np.floor(float(tmax) / float(dt))) + 1
    t = np.arange(n_steps, dtype=float) * float(dt)
    path = np.zeros((n_steps, d), dtype=float)
    path[0] = x0
    sqrt_dt = float(np.sqrt(float(dt)))
    hit_index = None
    for i in range(n_steps - 1):
        ti = t[i]
        xi = path[i]
        a = np.asarray(drift(float(ti), xi, params), dtype=float).reshape(d)
        if callable(diffusion):
            b = diffusion(float(ti), xi, params)
        else:
            b = diffusion
        b = np.asarray(b, dtype=float)
        if b.ndim == 0:
            b_vec = np.full(d, float(b))
        else:
            b_vec = b.reshape(d)
        dw = rng.normal(0.0, 1.0, size=d) * sqrt_dt
        x_next = xi + a * float(dt) + b_vec * dw
        path[i + 1] = x_next
        if _subnorm(x_next - xf, directions=radius_directions) < rad_f:
            hit_index = i + 1
            t = t[: hit_index + 1]
            path = path[: hit_index + 1]
            break
    success = hit_index is not None
    if not success:
        return path, t, False
    if not cut_start:
        return path, t, True
    idx = path.shape[0] - 1
    dist = np.linalg.norm(path[idx] - x0)
    while dist > rad_i:
        idx -= 1
        if idx < 0:
            raise RuntimeError(
                "Trajectory never left the initial state sphere. Increase tmax or decrease radius."
            )
        dist = np.linalg.norm(path[idx] - x0)
    path = path[idx:]
    t = t[idx:] - t[idx]
    return path, t, True


def transition(
    drift: Callable[[float, np.ndarray, Any], ArrayLike],
    diffusion: Union[Callable[[float, np.ndarray, Any], ArrayLike], float, ArrayLike],
    x_i: ArrayLike,
    x_f: ArrayLike,
    radii: Tuple[float, float] = (0.1, 0.1),
    tmax: float = 1e3,
    dt: float = 0.01,
    radius_directions: Optional[Sequence[int]] = None,
    cut_start: bool = True,
    params: Any = None,
    random_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    rng = np.random.default_rng(random_seed)
    return _transition_once(
        drift=drift,
        diffusion=diffusion,
        x_i=x_i,
        x_f=x_f,
        radii=radii,
        tmax=tmax,
        dt=dt,
        radius_directions=radius_directions,
        cut_start=cut_start,
        params=params,
        rng=rng,
    )


def transitions(
    drift: Callable[[float, np.ndarray, Any], ArrayLike],
    diffusion: Union[Callable[[float, np.ndarray, Any], ArrayLike], float, ArrayLike],
    x_i: ArrayLike,
    x_f: ArrayLike,
    N: int = 1,
    radii: Tuple[float, float] = (0.1, 0.1),
    tmax: float = 1e3,
    dt: float = 0.01,
    Nmax: int = 100,
    radius_directions: Optional[Sequence[int]] = None,
    cut_start: bool = True,
    params: Any = None,
    random_seed: Optional[int] = None,
) -> TransitionEnsemble:
    rng = np.random.default_rng(random_seed)
    paths: List[np.ndarray] = []
    times: List[np.ndarray] = []
    tries = 0
    success = 0
    while success < int(N) and tries < int(Nmax):
        tries += 1
        seed = rng.integers(0, 2**32 - 1, dtype=np.uint32)
        path, t, ok = _transition_once(
            drift=drift,
            diffusion=diffusion,
            x_i=x_i,
            x_f=x_f,
            radii=radii,
            tmax=tmax,
            dt=dt,
            radius_directions=radius_directions,
            cut_start=cut_start,
            params=params,
            rng=np.random.default_rng(int(seed)),
        )
        if ok:
            success += 1
            paths.append(path)
            times.append(t)
    if success == 0:
        stats = TransitionStatistics(
            success_rate=0.0,
            residence_time=float("nan"),
            transition_time=float("nan"),
            rareness=float("inf"),
        )
        return TransitionEnsemble(paths=paths, times=times, stats=stats)
    success_rate = success / float(tries)
    res_times = np.array([float(ts[0]) for ts in times], dtype=float)
    trans_times = np.array([float(ts[-1] - ts[0]) for ts in times], dtype=float)
    mean_res_time = float(np.mean(res_times))
    mean_trans_time = float(np.mean(trans_times))
    stats = TransitionStatistics(
        success_rate=success_rate,
        residence_time=mean_res_time,
        transition_time=mean_trans_time,
        rareness=mean_res_time / mean_trans_time if mean_trans_time > 0 else float("inf"),
    )
    return TransitionEnsemble(paths=paths, times=times, stats=stats)


@dataclass
class Mesh:
    pts: np.ndarray
    tri: np.ndarray


@dataclass
class TransitionPathMesh:
    mesh: Mesh
    Amesh: Mesh
    Bmesh: Mesh
    point_a: Tuple[float, float]
    point_b: Tuple[float, float]
    radii: Tuple[float, float]
    density: float


def find_boundary(pts: np.ndarray, a: Tuple[float, float], radii: Tuple[float, float], h0: float) -> Tuple[int, np.ndarray]:
    xc, yc = float(a[0]), float(a[1])
    rx, ry = float(radii[0]), float(radii[1])
    circle = np.sqrt(((pts[:, 0] - xc) ** 2) / (rx ** 2) + ((pts[:, 1] - yc) ** 2) / (ry ** 2))
    ind = np.where(circle - 1.0 < float(h0) * 1e-2)[0]
    return int(ind.size), ind


def find_boundary_A(tpmesh: TransitionPathMesh, which: str = "A") -> Tuple[int, np.ndarray]:
    if which == "A":
        a = tpmesh.point_a
    else:
        a = tpmesh.point_b
    return find_boundary(tpmesh.mesh.pts, a, tpmesh.radii, tpmesh.density)


def reverse_AB(tpmesh: TransitionPathMesh) -> TransitionPathMesh:
    return TransitionPathMesh(
        mesh=tpmesh.mesh,
        Amesh=tpmesh.Bmesh,
        Bmesh=tpmesh.Amesh,
        point_a=tpmesh.point_b,
        point_b=tpmesh.point_a,
        radii=tpmesh.radii,
        density=tpmesh.density,
    )


@dataclass
class LangevinSystem:
    Hamiltonian: Callable[[float, float], ArrayLike]
    driftfree: Callable[[float, float], ArrayLike]
    kinetic: Callable[[float, float], ArrayLike]
    gamma: float
    beta: float

    def with_overrides(
        self,
        Hamiltonian: Optional[Callable[[float, float], ArrayLike]] = None,
        driftfree: Optional[Callable[[float, float], ArrayLike]] = None,
        kinetic: Optional[Callable[[float, float], ArrayLike]] = None,
        gamma: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> "LangevinSystem":
        return LangevinSystem(
            Hamiltonian=Hamiltonian if Hamiltonian is not None else self.Hamiltonian,
            driftfree=driftfree if driftfree is not None else self.driftfree,
            kinetic=kinetic if kinetic is not None else self.kinetic,
            gamma=float(self.gamma if gamma is None else gamma),
            beta=float(self.beta if beta is None else beta),
        )


def _scalar_from_fn(fn: Callable[[float, float], ArrayLike], x: float, y: float) -> float:
    val = np.asarray(fn(float(x), float(y)), dtype=float).ravel()
    return float(val[0])


def _vec2_from_fn(fn: Callable[[float, float], ArrayLike], x: float, y: float) -> Tuple[float, float]:
    val = np.asarray(fn(float(x), float(y)), dtype=float).ravel()
    if val.size < 2:
        raise ValueError("driftfree function must return at least 2 components")
    return float(val[0]), float(val[1])


def stima_langevin(verts: np.ndarray) -> np.ndarray:
    aux = np.ones((3, 3), dtype=float)
    aux[1:, :] = verts.T
    detv = abs(np.linalg.det(aux))
    g = np.array(
        [
            verts[2, 0] - verts[1, 0],
            verts[0, 0] - verts[2, 0],
            verts[1, 0] - verts[0, 0],
        ],
        dtype=float,
    ).reshape(3, 1)
    return (0.5 / detv) * (g @ g.T)


def stimavbdv(verts: np.ndarray, b1: float, b2: float) -> np.ndarray:
    bdv1 = np.array(
        [
            b1 * (verts[1, 1] - verts[2, 1]),
            b1 * (verts[2, 1] - verts[0, 1]),
            b1 * (verts[0, 1] - verts[1, 1]),
        ],
        dtype=float,
    )
    bdv2 = np.array(
        [
            b2 * (verts[2, 0] - verts[1, 0]),
            b2 * (verts[0, 0] - verts[2, 0]),
            b2 * (verts[1, 0] - verts[0, 0]),
        ],
        dtype=float,
    )
    bdv = (bdv1 + bdv2).reshape(1, 3)
    row = bdv
    return (1.0 / 6.0) * np.vstack([row, row, row])


def committor_langevin(sys: LangevinSystem, mesh: Mesh, Aind: np.ndarray, Bind: np.ndarray) -> np.ndarray:
    pts, tri = mesh.pts, mesh.tri
    n_pts = pts.shape[0]
    n_tri = tri.shape[0]
    dir_bdry = np.concatenate([Aind, Bind])
    all_idx = np.arange(n_pts, dtype=int)
    mask = np.ones(n_pts, dtype=bool)
    mask[dir_bdry] = False
    free_nodes = all_idx[mask]
    A = np.zeros((n_pts, n_pts), dtype=float)
    b = np.zeros((n_pts, 1), dtype=float)
    q = np.zeros((n_pts, 1), dtype=float)
    q[Bind] = 1.0
    beta = float(sys.beta)
    gamma = float(sys.gamma)
    for j in range(n_tri):
        ind = tri[j]
        verts = pts[ind]
        vmid = np.mean(verts, axis=0, keepdims=True)
        ke = _scalar_from_fn(sys.kinetic, vmid[0, 0], vmid[0, 1])
        fac = np.exp(-beta * ke)
        fac_gamma = gamma * fac
        fac_beta = beta * fac
        f1, f2 = _vec2_from_fn(sys.driftfree, vmid[0, 0], vmid[0, 1])
        A_block = stima_langevin(verts) * fac_gamma - fac_beta * stimavbdv(verts, f1, f2)
        idx = np.ix_(ind, ind)
        A[idx] += A_block
    b = b - A @ q
    A_ff = A[np.ix_(free_nodes, free_nodes)]
    b_f = b[free_nodes]
    q_f = np.linalg.solve(A_ff, b_f)
    q[free_nodes] = q_f
    return q.ravel()


def committor_transition_mesh(sys: LangevinSystem, tpmesh: TransitionPathMesh) -> np.ndarray:
    _, aind = find_boundary_A(tpmesh, which="A")
    _, bind = find_boundary_A(tpmesh, which="B")
    return committor_langevin(sys, tpmesh.mesh, aind, bind)


@dataclass
class Committor:
    mesh: TransitionPathMesh
    forward: np.ndarray
    backward: np.ndarray
    Z: float


def committor(sys: LangevinSystem, tpmesh: TransitionPathMesh) -> Committor:
    forward_sys = sys
    backward_sys = sys.with_overrides(
        driftfree=lambda x, y: -np.asarray(sys.driftfree(x, y), dtype=float)
    )
    forward = committor_transition_mesh(forward_sys, tpmesh)
    backward_mesh = reverse_AB(tpmesh)
    backward = committor_transition_mesh(backward_sys, backward_mesh)
    Z = partition_function(sys, tpmesh)
    return Committor(mesh=tpmesh, forward=forward, backward=backward, Z=Z)


def invariant_pdf(sys: LangevinSystem, mesh: Mesh, Amesh: Mesh, Bmesh: Mesh) -> float:
    beta = float(sys.beta)
    ham = sys.Hamiltonian
    pts, tri = mesh.pts, mesh.tri
    pts_a, tri_a = Amesh.pts, Amesh.tri
    pts_b, tri_b = Bmesh.pts, Bmesh.tri
    Z = 0.0
    for pts_local, tri_local in ((pts, tri), (pts_a, tri_a), (pts_b, tri_b)):
        for j in range(tri_local.shape[0]):
            ind = tri_local[j]
            verts = pts_local[ind]
            aux = np.ones((3, 3), dtype=float)
            aux[1:, :] = verts.T
            tri_area = 0.5 * abs(np.linalg.det(aux))
            vmid = np.mean(verts, axis=0, keepdims=True)
            mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
            Z += tri_area * mu
    return float(Z)


def partition_function(sys: LangevinSystem, tpmesh: TransitionPathMesh) -> float:
    return invariant_pdf(sys, tpmesh.mesh, tpmesh.Amesh, tpmesh.Bmesh)


def reactive_current(
    sys: LangevinSystem,
    mesh: Mesh,
    q: np.ndarray,
    qminus: np.ndarray,
    Z: float,
) -> Tuple[np.ndarray, float]:
    ham = sys.Hamiltonian
    divfree = sys.driftfree
    beta = float(sys.beta)
    gamma = float(sys.gamma)
    pts, tri = mesh.pts, mesh.tri
    n_pts = pts.shape[0]
    n_tri = tri.shape[0]
    Rcurrent = np.zeros((n_tri, 2), dtype=float)
    Rrate = 0.0
    for j in range(n_tri):
        ind = tri[j]
        verts = pts[ind]
        qtri = q[ind]
        qmtri = qminus[ind]
        a_mat = np.array(
            [
                [verts[1, 0] - verts[0, 0], verts[1, 1] - verts[0, 1]],
                [verts[2, 0] - verts[0, 0], verts[2, 1] - verts[0, 1]],
            ],
            dtype=float,
        )
        b_vec = np.array([qtri[1] - qtri[0], qtri[2] - qtri[0]], dtype=float)
        bm_vec = np.array([qmtri[1] - qmtri[0], qmtri[2] - qmtri[0]], dtype=float)
        g = np.linalg.solve(a_mat, b_vec)
        gm = np.linalg.solve(a_mat, bm_vec)
        aux = np.ones((3, 3), dtype=float)
        aux[1:, :] = verts.T
        tri_area = 0.5 * abs(np.linalg.det(aux))
        vmid = np.mean(verts, axis=0, keepdims=True)
        mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
        qmid = float(np.sum(qtri) / 3.0)
        qmmid = float(np.sum(qmtri) / 3.0)
        f1, f2 = _vec2_from_fn(divfree, vmid[0, 0], vmid[0, 1])
        Rcurrent[j, :] = mu * qmid * qmmid * np.array([f1, f2], dtype=float)
        Rcurrent[j, 0] += mu * (gamma / beta) * (qmmid * g[0] - qmid * gm[0])
        Rrate += (g[0] ** 2) * mu * tri_area
    Rrate = Rrate * gamma / (Z * beta)
    Rcurrent = Rcurrent / Z
    Rcurrent_verts = np.zeros((n_pts, 2), dtype=float)
    tcount = np.zeros(n_pts, dtype=int)
    for j in range(n_tri):
        ind = tri[j]
        Rcurrent_verts[ind, :] += Rcurrent[j]
        tcount[ind] += 1
    for i in range(n_pts):
        if tcount[i] > 0:
            Rcurrent_verts[i, :] /= float(tcount[i])
    return Rcurrent_verts, float(Rrate)


def reactive_current_from_committor(sys: LangevinSystem, q: Committor) -> Tuple[np.ndarray, float]:
    return reactive_current(sys, q.mesh.mesh, q.forward, q.backward, q.Z)


def reactive_rate(sys: LangevinSystem, mesh: Mesh, q: np.ndarray, Z: float) -> float:
    ham = sys.Hamiltonian
    beta = float(sys.beta)
    gamma = float(sys.gamma)
    pts, tri = mesh.pts, mesh.tri
    n_tri = tri.shape[0]
    Rrate = 0.0
    for j in range(n_tri):
        ind = tri[j]
        verts = pts[ind]
        qtri = q[ind]
        a_mat = np.array(
            [
                [verts[1, 0] - verts[0, 0], verts[1, 1] - verts[0, 1]],
                [verts[2, 0] - verts[0, 0], verts[2, 1] - verts[0, 1]],
            ],
            dtype=float,
        )
        b_vec = np.array([qtri[1] - qtri[0], qtri[2] - qtri[0]], dtype=float)
        g = np.linalg.solve(a_mat, b_vec)
        aux = np.ones((3, 3), dtype=float)
        aux[1:, :] = verts.T
        tri_area = 0.5 * abs(np.linalg.det(aux))
        vmid = np.mean(verts, axis=0, keepdims=True)
        mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
        Rrate += (g[0] ** 2) * mu * tri_area
    Rrate = Rrate * gamma / (Z * beta)
    return float(Rrate)


def reactive_rate_from_committor(sys: LangevinSystem, q: Committor) -> float:
    return reactive_rate(sys, q.mesh.mesh, q.forward, q.Z)


def probability_reactive(
    sys: LangevinSystem,
    mesh: Mesh,
    q: np.ndarray,
    qminus: np.ndarray,
    Z: float,
) -> float:
    ham = sys.Hamiltonian
    beta = float(sys.beta)
    pts, tri = mesh.pts, mesh.tri
    n_tri = tri.shape[0]
    prob = 0.0
    for j in range(n_tri):
        ind = tri[j]
        verts = pts[ind]
        qtri = q[ind]
        qmtri = qminus[ind]
        qmid = float(np.sum(qtri) / 3.0)
        qmmid = float(np.sum(qmtri) / 3.0)
        aux = np.ones((3, 3), dtype=float)
        aux[1:, :] = verts.T
        tri_area = 0.5 * abs(np.linalg.det(aux))
        vmid = np.mean(verts, axis=0, keepdims=True)
        mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
        prob += tri_area * mu * qmid * qmmid
    prob /= Z
    return float(prob)


def probability_reactive_from_committor(sys: LangevinSystem, q: Committor) -> float:
    return probability_reactive(sys, q.mesh.mesh, q.forward, q.backward, q.Z)


def probability_last_A(
    sys: LangevinSystem,
    mesh: Mesh,
    Amesh: Mesh,
    qminus: np.ndarray,
    Z: float,
) -> float:
    ham = sys.Hamiltonian
    beta = float(sys.beta)
    pts, tri = mesh.pts, mesh.tri
    pts_a, tri_a = Amesh.pts, Amesh.tri
    prob = 0.0
    for j in range(tri.shape[0]):
        ind = tri[j]
        verts = pts[ind]
        qmtri = qminus[ind]
        qmmid = float(np.sum(qmtri) / 3.0)
        aux = np.ones((3, 3), dtype=float)
        aux[1:, :] = verts.T
        tri_area = 0.5 * abs(np.linalg.det(aux))
        vmid = np.mean(verts, axis=0, keepdims=True)
        mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
        prob += tri_area * mu * qmmid
    for j in range(tri_a.shape[0]):
        ind = tri_a[j]
        verts = pts_a[ind]
        aux = np.ones((3, 3), dtype=float)
        aux[1:, :] = verts.T
        tri_area = 0.5 * abs(np.linalg.det(aux))
        vmid = np.mean(verts, axis=0, keepdims=True)
        mu = np.exp(-beta * _scalar_from_fn(ham, vmid[0, 0], vmid[0, 1]))
        prob += tri_area * mu
    prob /= Z
    return float(prob)


def probability_last_A_from_committor(sys: LangevinSystem, q: Committor) -> float:
    return probability_last_A(sys, q.mesh.mesh, q.mesh.Amesh, q.backward, q.Z)

