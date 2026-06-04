import os
import sys

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cgdnb import estimate_potential_1d, estimate_energy_landscape_2d, simulate_double_well_model


def run_energy_landscape_demo():
    sim = simulate_double_well_model()
    x = sim["state"].to_numpy(dtype=float)

    pot1d = estimate_potential_1d(x)

    output_dir = os.path.join("paper", "output")
    os.makedirs(output_dir, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.plot(pot1d["x"], pot1d["potential"], label="U(x)")
    plt.xlabel("x")
    plt.ylabel("potential")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_energy_landscape_1d.png"), dpi=200)
    plt.close()

    n = x.size
    dx = np.diff(x)
    vx = np.concatenate([[0.0], dx])

    df2 = estimate_energy_landscape_2d(x, vx, grid_size=80)
    xx = df2["x"].to_numpy(dtype=float)
    yy = df2["y"].to_numpy(dtype=float)
    u = df2["potential"].to_numpy(dtype=float)

    gx = np.unique(xx)
    gy = np.unique(yy)
    U = u.reshape(gy.size, gx.size)

    X, Y = np.meshgrid(gx, gy, indexing="xy")

    plt.figure(figsize=(6, 4))
    cs = plt.contourf(X, Y, U, levels=21, cmap="viridis")
    plt.colorbar(cs, label="potential")
    plt.xlabel("x")
    plt.ylabel("dx/dt (approx.)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_energy_landscape_2d.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    run_energy_landscape_demo()

