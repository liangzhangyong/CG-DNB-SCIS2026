import numpy as np
import pandas as pd

def simulate_may_model(
    r=1.0, 
    k=10.0, 
    h=1.0, 
    s=1.0, 
    sigma=0.05, 
    dt=0.1, 
    t_max=1000, 
    x0=1.0, 
    bifurcation_param='h', 
    param_range=(1.0, 2.7)
):
    """
    Simulate the May harvesting model with a slowly changing parameter to induce a tipping point.
    
    dx/dt = r*x*(1 - x/k) - h*x^2/(x^2 + s^2) + sigma*dW
    
    Parameters:
    -----------
    r : float, growth rate
    k : float, carrying capacity
    h : float, harvesting rate (or initial value if bifurcation_param='h')
    s : float, half-saturation constant
    sigma : float, noise intensity
    dt : float, time step
    t_max : float, maximum time
    x0 : float, initial state
    bifurcation_param : str, parameter to vary ('h' or 'r' etc.)
    param_range : tuple, (start, end) values for the bifurcation parameter
    
    Returns:
    --------
    pd.DataFrame with columns ['time', 'state', 'param']
    """
    n_steps = int(t_max / dt)
    time = np.linspace(0, t_max, n_steps)
    x = np.zeros(n_steps)
    x[0] = x0
    
    # Generate parameter trajectory
    param_values = np.linspace(param_range[0], param_range[1], n_steps)
    
    # Generate noise
    dw = np.random.normal(0, np.sqrt(dt), n_steps)
    
    current_h = h
    current_r = r
    
    for i in range(n_steps - 1):
        if bifurcation_param == 'h':
            current_h = param_values[i]
        elif bifurcation_param == 'r':
            current_r = param_values[i]
            
        # May model dynamics
        # deterministic part
        dx = (current_r * x[i] * (1 - x[i] / k) - current_h * x[i]**2 / (x[i]**2 + s**2)) * dt
        # stochastic part
        stoch = sigma * dw[i]
        
        x[i+1] = x[i] + dx + stoch
        
        # Ensure non-negative population
        if x[i+1] < 0:
            x[i+1] = 0
            
    return pd.DataFrame({
        'time': time,
        'state': x,
        bifurcation_param: param_values
    })

def simulate_ricker_model(
    r=2.5, 
    k=10.0, 
    sigma=0.1, 
    t_max=500, 
    x0=0.5,
    bifurcation_param='r',
    param_range=(2.5, 4.0)
):
    """
    Simulate the Ricker map (discrete time) with a changing parameter.
    
    x_{t+1} = x_t * exp(r * (1 - x_t/k)) + noise
    
    """
    n_steps = int(t_max)
    time = np.arange(n_steps)
    x = np.zeros(n_steps)
    x[0] = x0
    
    param_values = np.linspace(param_range[0], param_range[1], n_steps)
    
    for i in range(n_steps - 1):
        current_r = param_values[i] if bifurcation_param == 'r' else r
        
        # Ricker dynamics
        x_det = x[i] * np.exp(current_r * (1 - x[i] / k))
        x[i+1] = x_det + np.random.normal(0, sigma)
        
        if x[i+1] < 0: x[i+1] = 0
        
    return pd.DataFrame({
        'time': time,
        'state': x,
        bifurcation_param: param_values
    })

def simulate_saddle_node_model(
    sigma=0.02,
    dt=0.05,
    t_max=200.0,
    x0=0.5,
    bifurcation_param='r',
    param_range=(0.5, -0.2),
):
    """
    Toy model (bifurcation-induced): saddle-node normal form with slowly varying parameter.

    dx/dt = r - x^2 + sigma dW
    """
    n_steps = int(t_max / dt)
    time = np.linspace(0, t_max, n_steps)
    r_vals = np.linspace(param_range[0], param_range[1], n_steps)
    x = np.zeros(n_steps, dtype=float)
    x[0] = float(x0)
    dw = np.random.normal(0, np.sqrt(dt), n_steps)

    for i in range(n_steps - 1):
        r = r_vals[i] if bifurcation_param == 'r' else param_range[0]
        dx = (r - x[i] ** 2) * dt + sigma * dw[i]
        x[i + 1] = x[i] + dx
        if not np.isfinite(x[i + 1]):
            x[i + 1] = 0.0
        x[i + 1] = np.clip(x[i + 1], -20.0, 20.0)

    return pd.DataFrame({'time': time, 'state': x, bifurcation_param: r_vals})

def simulate_double_well_model(
    sigma=0.15,
    dt=0.05,
    t_max=200.0,
    x0=-1.0,
    bifurcation_param='b',
    param_range=(1.2, 0.8),
):
    """
    Toy model (noise-induced/flickering): double-well potential with slowly varying curvature.

    dx/dt = b*x - x^3 + sigma dW
    """
    n_steps = int(t_max / dt)
    time = np.linspace(0, t_max, n_steps)
    b_vals = np.linspace(param_range[0], param_range[1], n_steps)
    x = np.zeros(n_steps, dtype=float)
    x[0] = float(x0)
    dw = np.random.normal(0, np.sqrt(dt), n_steps)

    for i in range(n_steps - 1):
        b = b_vals[i] if bifurcation_param == 'b' else param_range[0]
        dx = (b * x[i] - x[i] ** 3) * dt + sigma * dw[i]
        x[i + 1] = x[i] + dx
        if not np.isfinite(x[i + 1]):
            x[i + 1] = 0.0
        x[i + 1] = np.clip(x[i + 1], -5.0, 5.0)

    return pd.DataFrame({'time': time, 'state': x, bifurcation_param: b_vals})

def simulate_shock_model(
    theta=0.2,
    sigma=0.05,
    dt=0.1,
    t_max=200.0,
    x0=0.0,
    shock_time=120.0,
    shock_magnitude=-2.0,
):
    """
    Toy model (shock-induced): Ornstein-Uhlenbeck process with a sudden additive shock.
    """
    n_steps = int(t_max / dt)
    time = np.linspace(0, t_max, n_steps)
    x = np.zeros(n_steps, dtype=float)
    x[0] = float(x0)
    dw = np.random.normal(0, np.sqrt(dt), n_steps)
    shock_flag = np.zeros(n_steps, dtype=int)

    shock_idx = int(np.argmin(np.abs(time - float(shock_time))))

    for i in range(n_steps - 1):
        dx = (-theta * x[i]) * dt + sigma * dw[i]
        x[i + 1] = x[i] + dx
        if i + 1 == shock_idx:
            x[i + 1] = x[i + 1] + float(shock_magnitude)
            shock_flag[i + 1] = 1

    return pd.DataFrame({'time': time, 'state': x, 'shock': shock_flag})

def simulate_coupled_ar1_model(
    t_max=500,
    phi_x=0.8,
    phi_y=0.5,
    sigma_x=1.0,
    sigma_y=1.0,
    coupling_param='c',
    coupling_range=(0.0, 1.0),
):
    """
    Toy model (information-induced): increasing coupling from X to Y in a bivariate AR(1) system.
    """
    n_steps = int(t_max)
    time = np.arange(n_steps)
    c_vals = np.linspace(coupling_range[0], coupling_range[1], n_steps)
    x = np.zeros(n_steps, dtype=float)
    y = np.zeros(n_steps, dtype=float)

    for i in range(n_steps - 1):
        c = c_vals[i] if coupling_param == 'c' else coupling_range[0]
        x[i + 1] = phi_x * x[i] + np.random.normal(0.0, sigma_x)
        y[i + 1] = phi_y * y[i] + c * x[i] + np.random.normal(0.0, sigma_y)

    return pd.DataFrame({'time': time, 'x': x, 'y': y, coupling_param: c_vals})

def simulate_spatial_bistable_grid(
    grid_shape=(50, 50),
    dt=0.1,
    steps=300,
    diffusion=0.25,
    sigma=0.03,
    bifurcation_param='b',
    param_range=(1.2, 0.8),
    snapshot_every=10,
    x0_mean=0.0,
    x0_std=0.2,
):
    """
    Toy model (spatial-structure-induced): bistable reaction-diffusion on a 2D grid with noise.

    dX/dt = b*X - X^3 + D*laplacian(X) + sigma*eta
    """
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    x = np.random.normal(float(x0_mean), float(x0_std), size=(rows, cols)).astype(float)

    times = []
    grids = []
    params = []

    b_vals = np.linspace(param_range[0], param_range[1], int(steps))

    for k in range(int(steps)):
        b = b_vals[k] if bifurcation_param == 'b' else param_range[0]

        up = np.roll(x, -1, axis=0)
        down = np.roll(x, 1, axis=0)
        left = np.roll(x, 1, axis=1)
        right = np.roll(x, -1, axis=1)
        lap = up + down + left + right - 4.0 * x

        noise = np.random.normal(0.0, 1.0, size=x.shape) * np.sqrt(dt)
        dx = (b * x - x ** 3 + float(diffusion) * lap) * dt + float(sigma) * noise
        x = x + dx

        if k % int(snapshot_every) == 0:
            times.append(k * dt)
            grids.append(x.copy())
            params.append(b)

    return {'time': np.asarray(times), 'grids': grids, bifurcation_param: np.asarray(params)}
