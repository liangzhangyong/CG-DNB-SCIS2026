import numpy as np


def laplacian_2d(x, bc="periodic"):
    """
    2D five-point Laplacian on a regular grid.

    Parameters
    ----------
    x : np.ndarray
        2D array.
    bc : str
        Boundary condition: "periodic" or "reflect".

    Returns
    -------
    np.ndarray
        Laplacian(x) with same shape as x.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("x must be a 2D array.")

    if bc == "periodic":
        up = np.roll(x, -1, axis=0)
        down = np.roll(x, 1, axis=0)
        left = np.roll(x, 1, axis=1)
        right = np.roll(x, -1, axis=1)
        return up + down + left + right - 4.0 * x

    if bc == "reflect":
        up = np.vstack([x[1:2, :], x[:-1, :]])
        down = np.vstack([x[1:, :], x[-2:-1, :]])
        left = np.hstack([x[:, 1:2], x[:, :-1]])
        right = np.hstack([x[:, 1:], x[:, -2:-1]])
        return up + down + left + right - 4.0 * x

    raise ValueError("bc must be 'periodic' or 'reflect'.")


def step_reaction_diffusion_2d(
    x,
    reaction,
    diffusion=0.25,
    dt=0.1,
    t=0.0,
    bc="periodic",
    sigma=0.0,
    rng=None,
    params=None,
):
    """
    One explicit Euler step for 2D reaction-diffusion with optional additive noise.

    dX/dt = reaction(X, t, params) + D * laplacian(X) + sigma * eta
    """
    x = np.asarray(x, dtype=float)
    lap = laplacian_2d(x, bc=bc)
    rxn = np.asarray(reaction(x, float(t), params), dtype=float)

    if float(sigma) != 0.0:
        if rng is None:
            rng = np.random.default_rng()
        noise = rng.normal(0.0, 1.0, size=x.shape) * np.sqrt(float(dt))
    else:
        noise = 0.0

    return x + (rxn + float(diffusion) * lap) * float(dt) + float(sigma) * noise


def simulate_reaction_diffusion_2d(
    reaction,
    grid_shape=(50, 50),
    dt=0.1,
    steps=300,
    diffusion=0.25,
    sigma=0.0,
    bc="periodic",
    snapshot_every=10,
    x0=None,
    x0_mean=0.0,
    x0_std=0.2,
    params=None,
    random_seed=None,
):
    """
    Simulate a 2D reaction-diffusion system and save snapshots.

    Returns
    -------
    dict
        {'time': np.ndarray, 'grids': list[np.ndarray]}
    """
    rng = np.random.default_rng(random_seed)

    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    if x0 is None:
        x = rng.normal(float(x0_mean), float(x0_std), size=(rows, cols)).astype(float)
    else:
        x = np.asarray(x0, dtype=float).reshape(rows, cols).copy()

    times = []
    grids = []

    for k in range(int(steps)):
        t = k * float(dt)
        x = step_reaction_diffusion_2d(
            x,
            reaction=reaction,
            diffusion=diffusion,
            dt=dt,
            t=t,
            bc=bc,
            sigma=sigma,
            rng=rng,
            params=params,
        )

        if int(snapshot_every) > 0 and (k % int(snapshot_every) == 0):
            times.append(t)
            grids.append(x.copy())

    return {"time": np.asarray(times, dtype=float), "grids": grids}


def simulate_allen_cahn_grid(
    grid_shape=(50, 50),
    dt=0.1,
    steps=300,
    diffusion=0.25,
    sigma=0.03,
    bifurcation_param="b",
    param_range=(1.2, 0.8),
    snapshot_every=10,
    bc="periodic",
    x0_mean=0.0,
    x0_std=0.2,
    random_seed=None,
):
    """
    Allen-Cahn type bistable reaction-diffusion with a slowly varying parameter.

    dX/dt = b*X - X^3 + D*laplacian(X) + sigma*eta
    """
    b_vals = np.linspace(float(param_range[0]), float(param_range[1]), int(steps))
    rng = np.random.default_rng(random_seed)

    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    x = rng.normal(float(x0_mean), float(x0_std), size=(rows, cols)).astype(float)

    times = []
    grids = []
    params_out = []

    for k in range(int(steps)):
        t = k * float(dt)
        b = float(b_vals[k]) if bifurcation_param == "b" else float(param_range[0])

        def reaction(u, _t, _params):
            return b * u - u ** 3

        x = step_reaction_diffusion_2d(
            x,
            reaction=reaction,
            diffusion=diffusion,
            dt=dt,
            t=t,
            bc=bc,
            sigma=sigma,
            rng=rng,
            params=None,
        )

        if int(snapshot_every) > 0 and (k % int(snapshot_every) == 0):
            times.append(t)
            grids.append(x.copy())
            params_out.append(b)

    return {"time": np.asarray(times, dtype=float), "grids": grids, bifurcation_param: np.asarray(params_out, dtype=float)}

