import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cgdnb import compute_dnb_scores


def simulate_dnb_system(
    n_time=400,
    n_vars=20,
    module_size=5,
    noise_sigma=0.5,
    seed=0,
):
    rng = np.random.default_rng(seed)
    x = np.zeros((n_time, n_vars), dtype=float)

    module_idx = np.arange(module_size, dtype=int)
    outside_idx = np.arange(module_size, n_vars, dtype=int)

    for t in range(1, n_time):
        s = t / float(max(1, n_time - 1))
        a = 0.6 + 0.35 * s
        z = rng.normal(0.0, 1.0)
        eps = rng.normal(0.0, noise_sigma, size=n_vars)

        x_prev = x[t - 1]
        x_new = np.empty_like(x_prev)

        x_new[module_idx] = a * x_prev[module_idx] + 0.7 * z + eps[module_idx]
        x_new[outside_idx] = 0.4 * x_prev[outside_idx] + eps[outside_idx]

        x[t] = x_new

    cols = [f"g{i+1}" for i in range(n_vars)]
    time = np.arange(n_time)
    df = pd.DataFrame(x, index=time, columns=cols)
    return df, module_idx


def run_dnb_demo():
    df, module_idx = simulate_dnb_system()

    scores = compute_dnb_scores(df, module_idx, window_size=50)

    output_dir = os.path.join("paper", "output")
    os.makedirs(output_dir, exist_ok=True)

    t = df.index.to_numpy(dtype=float)

    plt.figure(figsize=(6, 4))
    plt.plot(t, scores["module_variance"], label="module variance")
    plt.xlabel("time")
    plt.ylabel("variance")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_dnb_module_variance.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(t, scores["module_correlation"], label="within-module correlation")
    plt.plot(t, scores["outside_correlation"], label="outside-module correlation")
    plt.xlabel("time")
    plt.ylabel("correlation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig_dnb_correlation.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    run_dnb_demo()

