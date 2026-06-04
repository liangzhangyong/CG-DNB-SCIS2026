import sys
import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cgdnb.data import simulate_saddle_node_model
from cgdnb.ml import build_window_features, fit_window_classifier, predict_window_probability


def main():
    np.random.seed(123)
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "output"))
    fig_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "scis-template", "figs"))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    df = simulate_saddle_node_model(t_max=300.0, dt=0.05, sigma=0.03, param_range=(0.5, -0.2))
    ts = df["state"]

    feats = build_window_features(
        ts,
        window_size=300,
        stride=5,
        include=("ews", "dmd"),
        dmd_kwargs={"embed_dim": 10, "embed_delay": 1, "dt": 0.05, "rank": 6},
    ).dropna()

    end_time = df.loc[feats.index, "time"].to_numpy(dtype=float)
    y = (end_time > float(np.quantile(end_time, 0.75))).astype(float)
    y = pd.Series(y, index=feats.index, name="label")

    model = fit_window_classifier(feats, y, l2=1.0, maxiter=400)
    prob = predict_window_probability(feats, model)

    print(pd.concat([y, prob], axis=1).tail(10).to_string())
    print({"fit_success": model["success"], "message": model["message"]})

    t = df["time"].to_numpy(dtype=float)
    x = df["state"].to_numpy(dtype=float)
    prob_t = df.loc[prob.index, "time"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.4))
    axes[0].plot(t, x, color="black")
    axes[0].set_ylabel("State")
    axes[0].set_xlabel("Time")

    axes[1].plot(prob_t, prob.to_numpy(dtype=float), color="tab:brown")
    axes[1].set_ylabel("P(tipping)")
    axes[1].set_xlabel("Time")

    for label, ax in zip(["(a)", "(b)"], axes):
        ax.text(0.5, -0.34, label, transform=ax.transAxes, ha="center", va="top", fontsize=11)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.96, bottom=0.28, wspace=0.30)
    for path in [out_dir, fig_dir]:
        fig.savefig(os.path.join(path, "fig_example_ml_probability.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(os.path.join(path, "fig_example_ml_probability.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    coef = np.asarray(model["coef"], dtype=float)
    names = np.asarray(feats.columns, dtype=str)
    k = min(12, coef.size)
    if coef.size:
        idx = np.argsort(np.abs(coef))[::-1][:k]
        top_coef = coef[idx][::-1]
        top_names = names[idx][::-1]

        fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
        ax.barh(top_names, top_coef, color="tab:blue")
        ax.set_title("Classifier coefficients (top by |weight|)")
        ax.set_xlabel("Weight")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig_example_ml_weights.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    pd.concat([y, prob], axis=1).to_csv(os.path.join(out_dir, "example_ml_prob.csv"))
    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
