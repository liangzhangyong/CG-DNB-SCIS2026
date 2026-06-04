import sys
import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cgdnb.dynamics import simulate_ode, find_equilibrium, jacobian_fd, classify_equilibrium


def saddle_node_rhs(t, x, params):
    r = float(params.get("r", 0.0))
    return np.array([r - x[0] ** 2], dtype=float)


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "output"))
    os.makedirs(out_dir, exist_ok=True)

    params = {"r": 0.25}
    sim = simulate_ode(saddle_node_rhs, x0=0.8, t_max=80.0, dt=0.05, params=params)
    eq = find_equilibrium(saddle_node_rhs, x0=0.5, params=params)
    x_star = eq["x"]
    J = jacobian_fd(saddle_node_rhs, x_star, params=params)
    info = classify_equilibrium(J)

    out = pd.DataFrame(
        {
            "equilibrium": [float(x_star[0])],
            "stability": [info["label"]],
            "leading_real_part": [info["leading_real_part"]],
        }
    )
    print(out.to_string(index=False))
    print(sim.head().to_string(index=False))

    x = sim["state"].to_numpy(dtype=float)
    t = sim["time"].to_numpy(dtype=float)
    dx = np.array([saddle_node_rhs(ti, np.array([xi]), params)[0] for ti, xi in zip(t, x)], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(t, x, color="black")
    axes[0].axhline(float(x_star[0]), color="tab:blue", linestyle="--")
    axes[0].set_title("ODE trajectory")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("x(t)")

    axes[1].plot(x, dx, color="tab:red")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].axvline(float(x_star[0]), color="tab:blue", linestyle="--")
    axes[1].set_title("Phase line: dx/dt vs x")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("dx/dt")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_example_dynamics_stability.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
