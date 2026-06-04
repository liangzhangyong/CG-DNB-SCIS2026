import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist

from cgdnb.data import simulate_may_model
from cgdnb.preprocess import detrend_gaussian
from cgdnb.phasespace import compute_rolling_rqa, delay_embedding, recurrence_matrix


def main():
    np.random.seed(123)
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "output"))
    os.makedirs(out_dir, exist_ok=True)

    df = simulate_may_model(t_max=400, dt=0.2, sigma=0.03, param_range=(1.0, 2.6))
    residuals = detrend_gaussian(df["state"], window_size=50)
    rqa = compute_rolling_rqa(
        residuals,
        window_size=200,
        stride=10,
        dimension=3,
        delay=2,
        eps=None,
        eps_quantile=0.1,
    )
    print(rqa.tail().to_string())

    t = df["time"].to_numpy(dtype=float)
    r = residuals.to_numpy(dtype=float)
    rqa_t = rqa.index.to_numpy(dtype=float) if hasattr(rqa.index, "to_numpy") else np.asarray(rqa.index, dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=False)
    axes[0].plot(t, r, color="black")
    axes[0].set_title("Residual time series and rolling RQA")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Residual")

    for ax, col, color in [
        (axes[1], "rr", "tab:blue"),
        (axes[2], "det", "tab:green"),
        (axes[3], "lam", "tab:orange"),
    ]:
        if col in rqa.columns:
            ax.plot(rqa_t, rqa[col].to_numpy(dtype=float), color=color)
        ax.set_ylabel(col.upper())
        ax.set_xlabel("Time")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_example_rqa_metrics.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    seg = r[-200:]
    seg = seg[np.isfinite(seg)]
    if seg.size >= 50:
        emb = delay_embedding(seg, dimension=3, delay=2)
        d = pdist(emb, metric="euclidean")
        eps_val = float(np.quantile(d, 0.1)) if d.size else 0.0
        eps_val = max(eps_val, 1e-12)
        R = recurrence_matrix(emb, eps=eps_val, metric="euclidean", exclude_diagonal=True)
    else:
        R = np.zeros((10, 10), dtype=np.uint8)

    fig, ax = plt.subplots(1, 1, figsize=(5.2, 5.2))
    ax.imshow(R, cmap="Greys", interpolation="nearest")
    ax.set_title("Recurrence plot (last window)")
    ax.set_xlabel("Index")
    ax.set_ylabel("Index")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_example_rqa_recurrence.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote outputs to: {out_dir}")


if __name__ == "__main__":
    main()
