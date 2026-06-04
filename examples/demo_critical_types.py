import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cgdnb import (
    compute_rolling_ews,
    compute_spectral_ews,
    compute_rate_induced_risk,
    compute_rolling_noise_metrics,
    compute_rolling_change_metrics,
    cusum_change_points,
    pettitt_test,
    rolling_ks_shift,
    rolling_fisher_information,
    detrended_fluctuation_analysis,
    generalized_procrustes,
    shape_pca,
    rolling_shape_ews,
    state_fidelity,
    rolling_quantum_fisher_information_pure,
    rolling_transfer_entropy,
    rolling_mutual_information,
    rolling_shannon_entropy,
    spatial_variance,
    calculate_moran_i,
    spatial_autocorrelation_length,
    simulate_saddle_node_model,
    simulate_double_well_model,
    simulate_shock_model,
    simulate_coupled_ar1_model,
    simulate_spatial_bistable_grid,
    simulate_network_bistable,
    spectral_radius,
)

def main():
    np.random.seed(0)
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "output"))
    os.makedirs(out_dir, exist_ok=True)
    template_fig_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "scis-template", "figs"))
    os.makedirs(template_fig_dir, exist_ok=True)

    sn = simulate_saddle_node_model(t_max=80.0, dt=0.05, sigma=0.02, param_range=(0.5, -0.2))
    ews = compute_rolling_ews(sn["state"], window_size=200, metrics=["var", "ac1", "ar1", "rr", "skew", "kurt"], dt=sn["time"].diff().median())
    spec = compute_spectral_ews(sn["state"], window_size=256, fs=1.0 / float(sn["time"].diff().median()))
    print("Saddle-node:", ews.dropna().tail(1).to_dict(orient="records")[0], spec.dropna().tail(1).to_dict(orient="records")[0])

    dw = simulate_double_well_model(t_max=60.0, dt=0.05, sigma=0.18, param_range=(1.2, 0.7))
    noise = compute_rolling_noise_metrics(dw["state"], window_size=300)
    print("Double-well:", noise.dropna().tail(1).to_dict(orient="records")[0])

    sh = simulate_shock_model(t_max=120.0, dt=0.1, theta=0.25, sigma=0.05, shock_time=80.0, shock_magnitude=-2.0)
    ch = compute_rolling_change_metrics(sh["state"], window_size=80)
    cps = cusum_change_points(sh["state"], threshold=6.0, drift=0.1, baseline_size=60)
    print("Shock:", ch.dropna().tail(1).to_dict(orient="records")[0], "CUSUM cps:", cps[:5])
    print("RegimeShift:", {"pettitt": pettitt_test(sh["state"]), "ks_last": rolling_ks_shift(sh["state"], window_size=60).dropna().tail(1).to_dict(orient="records")[0]})

    info = simulate_coupled_ar1_model(t_max=600, coupling_range=(0.0, 1.0))
    te = rolling_transfer_entropy(info["x"], info["y"], window_size=150, bins=8)
    mi = rolling_mutual_information(info["y"], window_size=150, lag=1, bins=8)
    h = rolling_shannon_entropy(info["y"], window_size=150, bins=12)
    print("Information:", te.dropna().tail(1).to_dict(orient="records")[0], mi.dropna().tail(1).to_dict(orient="records")[0], h.dropna().tail(1).to_dict(orient="records")[0])

    fi = rolling_fisher_information(sn["state"], window_size=250, bins=25)
    dfa = detrended_fluctuation_analysis(sn["state"])
    print("Ecology:", {"fisher_last": float(fi["fisher_information"].dropna().iloc[-1]), "dfa_alpha": float(dfa["alpha"])})

    spatial = simulate_spatial_bistable_grid(grid_shape=(30, 30), steps=120, dt=0.1, snapshot_every=20, sigma=0.03, diffusion=0.2)
    last_grid = spatial["grids"][-1]
    print("Spatial:", {"var": float(spatial_variance(last_grid)), "moran_i": float(calculate_moran_i(last_grid)), "corr_len": float(spatial_autocorrelation_length(last_grid))})

    n = 40
    adj = np.zeros((n, n), dtype=float)
    for i in range(n):
        adj[i, (i - 1) % n] = 1.0
        adj[i, (i + 1) % n] = 1.0
    net = simulate_network_bistable(adj, coupling_range=(0.0, 2.0), t_max=60.0, dt=0.05, sigma=0.05, x0=0.05)
    rr = compute_rate_induced_risk(net["mean_state"], net["coupling"], window_size=200, dt=net["time"].diff().median())
    print("Network:", {"spectral_radius": float(spectral_radius(adj)), "rate_ratio_last": float(rr["rate_ratio"].dropna().iloc[-1])})

    t = np.linspace(0.0, 1.0, 80)
    base = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.9]], dtype=float)
    shapes = []
    for ti in t:
        deform = np.array([[0.0, 0.0], [0.0, 0.0], [0.2 * ti, -0.15 * ti]], dtype=float)
        shapes.append(base + deform + 0.02 * np.random.randn(*base.shape))
    shapes = np.stack(shapes, axis=0)
    gpa = generalized_procrustes(shapes)
    pca = shape_pca(gpa["aligned"], n_components=2)
    ews_shape = rolling_shape_ews(pca["scores"], window_size=20, component=0, metrics=("var", "ac1"))
    print("Morphometrics:", ews_shape.dropna().tail(1).to_dict(orient="records")[0])

    theta = np.linspace(0.0, np.pi, 200)
    psi = np.stack([np.cos(theta / 2.0), np.sin(theta / 2.0)], axis=1).astype(complex)
    qfi = rolling_quantum_fisher_information_pure(psi, theta)
    f01 = state_fidelity(psi[0], psi[1])
    print("Quantum:", {"fidelity_0_1": float(f01), "qfi_last": float(qfi["quantum_fisher_information"].dropna().iloc[-1])})

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    axes = axes.ravel()

    axes[0].plot(sn["time"].to_numpy(dtype=float), sn["state"].to_numpy(dtype=float), color="black")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("State")

    axes[1].plot(dw["time"].to_numpy(dtype=float), dw["state"].to_numpy(dtype=float), color="tab:orange")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("State")

    axes[2].plot(sh["time"].to_numpy(dtype=float), sh["state"].to_numpy(dtype=float), color="tab:red")
    axes[2].axvline(80.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("Time")
    axes[2].set_ylabel("State")

    axes[3].plot(info["time"].to_numpy(dtype=float), info["x"].to_numpy(dtype=float), color="tab:blue", label="x")
    axes[3].plot(info["time"].to_numpy(dtype=float), info["y"].to_numpy(dtype=float), color="tab:green", label="y")
    axes[3].set_xlabel("Time")
    axes[3].legend(loc="upper right")

    im = axes[4].imshow(last_grid, cmap="RdBu_r", interpolation="nearest")
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    fig.subplots_adjust(left=0.07, right=0.97, top=0.97, bottom=0.08, wspace=0.25, hspace=0.62)
    fig.canvas.draw()
    pos = axes[4].get_position()
    side = min(pos.width, pos.height)
    left = pos.x0 + 0.5 * (pos.width - side)
    bottom = pos.y0 + 0.5 * (pos.height - side)
    axes[4].set_position([left, bottom, side, side])
    cax = fig.add_axes([left + side + 0.006, bottom, 0.010, side])
    fig.colorbar(im, cax=cax)

    axes[5].plot(net["time"].to_numpy(dtype=float), net["mean_state"].to_numpy(dtype=float), color="black")
    ax6b = axes[5].twinx()
    ax6b.plot(net["time"].to_numpy(dtype=float), net["coupling"].to_numpy(dtype=float), color="tab:purple", alpha=0.7)
    axes[5].set_xlabel("Time")
    axes[5].set_ylabel("Mean state")
    ax6b.set_ylabel("Coupling")

    for label, ax in zip(["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"], axes):
        ax.text(
            0.5,
            -0.28,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11,
        )

    fig.savefig(os.path.join(out_dir, "fig_example_critical_types.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(template_fig_dir, "fig_example_critical_types.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(out_dir, "fig_example_critical_types.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(template_fig_dir, "fig_example_critical_types.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote outputs to: {out_dir}")

if __name__ == "__main__":
    main()
