import os
import sys
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cgdnb.spatial import calculate_moran_i
from cgdnb.statdyn import dynamic_mode_decomposition


def fill_missing(x):
    y = np.asarray(x, dtype=float).copy()
    if not np.any(~np.isfinite(y)):
        return y
    row_mean = np.nanmean(y, axis=1)
    global_mean = np.nanmean(y)
    if not np.isfinite(global_mean):
        global_mean = 0.0
    row_mean = np.where(np.isfinite(row_mean), row_mean, global_mean)
    rows, cols = np.where(~np.isfinite(y))
    y[rows, cols] = row_mean[rows]
    return y


def simulate_causal_field(seed, n_side=6, n_time=140, transition=True, red_sigma=0.4, missing_rate=0.0):
    rng = np.random.default_rng(seed)
    n_nodes = int(n_side * n_side)
    coords = [
        (1, 1),
        (1, n_side - 2),
        (n_side - 2, 1),
        (n_side - 2, n_side - 2),
        (0, n_side // 2),
        (n_side // 2, 0),
        (n_side - 1, n_side // 2),
        (n_side // 2, n_side - 1),
    ]
    true_module = np.unique(np.asarray([r * n_side + c for r, c in coords], dtype=int))

    x = np.zeros((n_nodes, n_time), dtype=float)
    red = np.zeros(n_time, dtype=float)
    module_mode = np.zeros(n_time, dtype=float)
    driver = np.zeros(n_time, dtype=float)
    order = true_module.copy()

    for t in range(1, n_time):
        s = t / float(max(1, n_time - 1))
        if transition:
            phi_module = 0.50 + 0.44 / (1.0 + np.exp(-18.0 * (s - 0.60)))
            module_noise = 0.42 + 0.45 * s
        else:
            phi_module = 0.45
            module_noise = 0.16
        red[t] = 0.72 * red[t - 1] + rng.normal(0.0, 1.0)
        module_mode[t] = phi_module * module_mode[t - 1] + rng.normal(0.0, module_noise)
        driver[t] = 0.75 * driver[t - 1] + rng.normal(0.0, 0.55)
        field_noise = gaussian_filter(rng.normal(0.0, 1.0, size=(n_side, n_side)), sigma=1.1).ravel()
        x[:, t] = 0.30 * x[:, t - 1] + red_sigma * (0.55 * red[t] + 0.55 * field_noise) + rng.normal(0.0, 0.30, size=n_nodes)
        if transition:
            prev_vals = x[order, t - 1]
            lagged = np.roll(prev_vals, 1)
            x[order, t] = (
                phi_module * prev_vals
                + 0.72 * module_mode[t]
                + 0.30 * lagged
                + 0.25 * driver[t - 1]
                + red_sigma * 0.06 * red[t]
                + rng.normal(0.0, 0.20, size=order.size)
            )
        else:
            x[order, t] = 0.38 * x[order, t - 1] + red_sigma * (0.50 * red[t] + 0.50 * field_noise[order]) + rng.normal(0.0, 0.26, size=order.size)

    x = x - np.mean(x, axis=1, keepdims=True)
    if missing_rate > 0:
        mask = rng.random(x.shape) < float(missing_rate)
        x[mask] = np.nan
    return x, true_module


def discretize_rows(x, bins=4):
    x = fill_missing(x)
    out = np.zeros(x.shape, dtype=int)
    qs = np.linspace(0.0, 1.0, int(bins) + 1)[1:-1]
    for i in range(x.shape[0]):
        edges = np.quantile(x[i], qs)
        edges = np.unique(edges[np.isfinite(edges)])
        if edges.size == 0:
            out[i] = 0
        else:
            out[i] = np.searchsorted(edges, x[i], side="right")
    return np.clip(out, 0, int(bins) - 1)


def transfer_entropy_codes(source, target, bins=4):
    b = int(bins)
    s0 = source[:-1]
    t0 = target[:-1]
    t1 = target[1:]
    n = float(max(1, s0.size))
    c123 = np.bincount(t1 * b * b + t0 * b + s0, minlength=b * b * b).astype(float)
    c10 = np.bincount(t1 * b + t0, minlength=b * b).astype(float).reshape(b, b)
    c0s = np.bincount(t0 * b + s0, minlength=b * b).astype(float).reshape(b, b)
    c0 = np.bincount(t0, minlength=b).astype(float)
    nz = np.flatnonzero(c123)
    val = 0.0
    for code in nz:
        i1 = code // (b * b)
        rem = code - i1 * b * b
        i0 = rem // b
        isrc = rem - i0 * b
        den1 = c0s[i0, isrc]
        den2 = c0[i0]
        if den1 <= 0 or den2 <= 0:
            continue
        p1 = c123[code] / den1
        p2 = c10[i1, i0] / den2
        if p1 > 0 and p2 > 0:
            val += (c123[code] / n) * np.log(p1 / p2)
    return float(max(0.0, val))


def causal_matrix(x_window, bins=4):
    codes = discretize_rows(x_window, bins=bins)
    n_nodes = codes.shape[0]
    mat = np.zeros((n_nodes, n_nodes), dtype=float)
    for target in range(n_nodes):
        for source in range(n_nodes):
            if source != target:
                mat[target, source] = transfer_entropy_codes(codes[source], codes[target], bins=bins)
    return mat


def causal_candidate_sets(x_window, top_k=12, bins=4):
    mat = causal_matrix(x_window, bins=bins)
    sym = mat + mat.T
    n_nodes = sym.shape[0]
    sets = []
    for i in range(n_nodes):
        order = np.argsort(sym[i])[::-1]
        order = order[order != i]
        chosen = order[: min(int(top_k), order.size)]
        sets.append(np.unique(np.concatenate([[i], chosen])).astype(int))
    return sets


def euclidean_candidate_sets(n_side, radius=1):
    sets = []
    for i in range(n_side):
        for j in range(n_side):
            nodes = []
            for di in range(-int(radius), int(radius) + 1):
                for dj in range(-int(radius), int(radius) + 1):
                    ri = i + di
                    cj = j + dj
                    if 0 <= ri < n_side and 0 <= cj < n_side:
                        nodes.append(ri * n_side + cj)
            sets.append(np.asarray(nodes, dtype=int))
    return sets


def dnb_components(x_window, module):
    x = fill_missing(x_window)
    module = np.unique(np.asarray(module, dtype=int))
    outside = np.setdiff1d(np.arange(x.shape[0], dtype=int), module)
    xm = x[module]
    sd_in = float(np.mean(np.std(xm, axis=1, ddof=1)))
    if module.size >= 2:
        cm = np.nan_to_num(np.corrcoef(xm), nan=0.0, posinf=0.0, neginf=0.0)
        iu = np.triu_indices(module.size, k=1)
        pcc_in = float(np.mean(np.abs(cm[iu]))) if iu[0].size else 0.0
    else:
        pcc_in = 0.0
    if outside.size:
        all_idx = np.concatenate([module, outside])
        ca = np.nan_to_num(np.corrcoef(x[all_idx]), nan=0.0, posinf=0.0, neginf=0.0)
        block = ca[: module.size, module.size :]
        pcc_out = float(np.mean(np.abs(block))) if block.size else 0.0
    else:
        pcc_out = 0.0
    return sd_in, pcc_in, pcc_out


def score_candidate_sets(x_window, sets, mode="ratio"):
    best_score = -np.inf
    best_set = sets[0]
    best_index = 0
    for idx, module in enumerate(sets):
        sd_in, pcc_in, pcc_out = dnb_components(x_window, module)
        if mode == "ratio":
            score = (sd_in * pcc_in) / (pcc_out + 1e-4)
        elif mode == "no_denominator":
            score = sd_in * pcc_in
        elif mode == "local_sd":
            score = sd_in
        else:
            score = pcc_in
        if np.isfinite(score) and score > best_score:
            best_score = float(score)
            best_set = module
            best_index = idx
    return best_score, best_set, best_index


def graph_dmd_gamma(x_window, module):
    x = fill_missing(x_window)[np.asarray(module, dtype=int)]
    x = x - np.mean(x, axis=1, keepdims=True)
    if x.shape[0] < 2 or x.shape[1] < 8:
        return np.nan
    rank = min(5, x.shape[0], x.shape[1] - 1)
    res = dynamic_mode_decomposition(x, dt=1.0, rank=rank)
    omega = res.get("omega", np.asarray([], dtype=complex))
    if omega.size == 0:
        return np.nan
    return float(np.max(np.real(omega)))


def localization_metrics(pred_set, pred_index, true_module):
    pred_set = set(np.asarray(pred_set, dtype=int).tolist())
    true_set = set(np.asarray(true_module, dtype=int).tolist())
    inter = len(pred_set & true_set)
    union = len(pred_set | true_set)
    iou = inter / float(union) if union else 0.0
    hit = 1.0 if int(pred_index) in true_set else 0.0
    return hit, iou


def moran_last(x_window, n_side):
    x = fill_missing(x_window)
    field = x[:, -1].reshape(n_side, n_side)
    return float(calculate_moran_i(field, weights="queen"))


def evaluate_one(seed, transition, red_sigma=0.4, missing_rate=0.0, n_side=6, n_time=140, window=45):
    x, true_module = simulate_causal_field(seed, n_side=n_side, n_time=n_time, transition=transition, red_sigma=red_sigma, missing_rate=missing_rate)
    xw = x[:, -int(window) :]
    t0 = time.perf_counter()
    c_sets = causal_candidate_sets(xw, top_k=min(12, n_side * n_side - 1), bins=4)
    cg_score, cg_set, cg_index = score_candidate_sets(xw, c_sets, mode="ratio")
    cg_runtime = time.perf_counter() - t0
    t1 = time.perf_counter()
    e_sets = euclidean_candidate_sets(n_side, radius=1)
    eu_score, eu_set, eu_index = score_candidate_sets(xw, e_sets, mode="ratio")
    eu_runtime = time.perf_counter() - t1
    nd_score, nd_set, nd_index = score_candidate_sets(xw, c_sets, mode="no_denominator")
    sd_score, sd_set, sd_index = score_candidate_sets(xw, e_sets, mode="local_sd")
    cg_hit, cg_iou = localization_metrics(cg_set, cg_index, true_module)
    eu_hit, eu_iou = localization_metrics(eu_set, eu_index, true_module)
    nd_hit, nd_iou = localization_metrics(nd_set, nd_index, true_module)
    sd_hit, sd_iou = localization_metrics(sd_set, sd_index, true_module)
    return {
        "label": int(bool(transition)),
        "cg_dnb": float(cg_score),
        "euclidean_dnb": float(eu_score),
        "no_denominator": float(nd_score),
        "local_sd": float(sd_score),
        "moran_i": moran_last(xw, n_side),
        "spatial_variance": float(np.nanvar(xw[:, -1])),
        "graph_dmd": graph_dmd_gamma(xw, cg_set),
        "cg_hit": cg_hit,
        "cg_iou": cg_iou,
        "euclidean_hit": eu_hit,
        "euclidean_iou": eu_iou,
        "no_denominator_hit": nd_hit,
        "no_denominator_iou": nd_iou,
        "local_sd_hit": sd_hit,
        "local_sd_iou": sd_iou,
        "cg_runtime_ms": 1000.0 * cg_runtime,
        "euclidean_runtime_ms": 1000.0 * eu_runtime,
    }


def roc_auc(labels, scores):
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    comp = pos[:, None] - neg[None, :]
    return float(np.mean(comp > 0) + 0.5 * np.mean(comp == 0))


def average_precision(labels, scores):
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    mask = np.isfinite(s)
    y = y[mask]
    s = s[mask]
    if np.sum(y == 1) == 0:
        return np.nan
    order = np.argsort(s)[::-1]
    y = y[order]
    tp = np.cumsum(y == 1)
    rank = np.arange(1, y.size + 1)
    precision = tp / rank
    return float(np.sum(precision[y == 1]) / np.sum(y == 1))


def summarize_benchmark(df):
    methods = [
        ("CG-DNB", "cg_dnb", "cg_hit", "cg_iou", "cg_runtime_ms"),
        ("Euclidean-DNB", "euclidean_dnb", "euclidean_hit", "euclidean_iou", "euclidean_runtime_ms"),
        ("No denominator", "no_denominator", "no_denominator_hit", "no_denominator_iou", "cg_runtime_ms"),
        ("Local SD", "local_sd", "local_sd_hit", "local_sd_iou", "euclidean_runtime_ms"),
        ("Moran's I", "moran_i", None, None, None),
        ("Spatial variance", "spatial_variance", None, None, None),
        ("Graph-DMD", "graph_dmd", None, None, None),
    ]
    rows = []
    pos = df[df["label"] == 1]
    for name, score_col, hit_col, iou_col, runtime_col in methods:
        rows.append(
            {
                "method": name,
                "auroc": roc_auc(df["label"], df[score_col]),
                "auprc": average_precision(df["label"], df[score_col]),
                "localization_hit": float(pos[hit_col].mean()) if hit_col else np.nan,
                "localization_iou": float(pos[iou_col].mean()) if iou_col else np.nan,
                "runtime_ms": float(df[runtime_col].median()) if runtime_col else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_detection_benchmark(n_rep=18):
    rows = []
    for k in range(int(n_rep)):
        rows.append(evaluate_one(1000 + k, True))
        rows.append(evaluate_one(2000 + k, False))
    return pd.DataFrame(rows), None


def run_rednoise_robustness(n_rep=6):
    rows = []
    for red_sigma in [0.0, 0.25, 0.50, 0.75, 1.00]:
        vals = []
        for k in range(int(n_rep)):
            vals.append(evaluate_one(3000 + k + int(red_sigma * 100), True, red_sigma=red_sigma))
            vals.append(evaluate_one(4000 + k + int(red_sigma * 100), False, red_sigma=red_sigma))
        df = pd.DataFrame(vals)
        for method, col in [("CG-DNB", "cg_dnb"), ("Euclidean-DNB", "euclidean_dnb"), ("No denominator", "no_denominator"), ("Moran's I", "moran_i")]:
            rows.append({"red_sigma": red_sigma, "method": method, "auroc": roc_auc(df["label"], df[col])})
    return pd.DataFrame(rows)


def run_missing_robustness(n_rep=6):
    rows = []
    for missing_rate in [0.0, 0.05, 0.10, 0.20]:
        vals = []
        for k in range(int(n_rep)):
            vals.append(evaluate_one(5000 + k + int(missing_rate * 100), True, missing_rate=missing_rate))
            vals.append(evaluate_one(6000 + k + int(missing_rate * 100), False, missing_rate=missing_rate))
        df = pd.DataFrame(vals)
        for method, col in [("CG-DNB", "cg_dnb"), ("Euclidean-DNB", "euclidean_dnb"), ("No denominator", "no_denominator"), ("Moran's I", "moran_i")]:
            rows.append({"missing_rate": missing_rate, "method": method, "auroc": roc_auc(df["label"], df[col])})
    return pd.DataFrame(rows)


def run_runtime_scaling():
    rows = []
    for n_side in [4, 5, 6, 7, 8]:
        x, _ = simulate_causal_field(7000 + n_side, n_side=n_side, n_time=120, transition=True, red_sigma=0.4)
        xw = x[:, -40:]
        start = time.perf_counter()
        c_sets = causal_candidate_sets(xw, top_k=min(10, n_side * n_side - 1), bins=4)
        score_candidate_sets(xw, c_sets, mode="ratio")
        cg_ms = 1000.0 * (time.perf_counter() - start)
        start = time.perf_counter()
        e_sets = euclidean_candidate_sets(n_side, radius=1)
        score_candidate_sets(xw, e_sets, mode="ratio")
        eu_ms = 1000.0 * (time.perf_counter() - start)
        rows.append({"nodes": n_side * n_side, "cg_dnb_ms": cg_ms, "euclidean_dnb_ms": eu_ms})
    return pd.DataFrame(rows)


def plot_outputs(summary, red_df, miss_df, runtime_df, fig_dir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.8))
    methods = ["CG-DNB", "Euclidean-DNB", "No denominator", "Local SD", "Moran's I", "Spatial variance", "Graph-DMD"]
    s = summary.set_index("method").loc[methods]
    colors = ["#1f77b4", "#6baed6", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    axes[0, 0].bar(np.arange(len(methods)), s["auroc"].to_numpy(dtype=float), color=colors, edgecolor="black", linewidth=0.5)
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_ylabel("AUROC")
    axes[0, 0].set_xticks(np.arange(len(methods)))
    axes[0, 0].set_xticklabels(methods, rotation=35, ha="right")

    loc_methods = ["CG-DNB", "Euclidean-DNB", "No denominator", "Local SD"]
    loc = summary.set_index("method").loc[loc_methods]
    x = np.arange(len(loc_methods))
    axes[0, 1].bar(x - 0.18, loc["localization_hit"].to_numpy(dtype=float), width=0.36, label="Hit rate", color="#1f77b4", edgecolor="black", linewidth=0.5)
    axes[0, 1].bar(x + 0.18, loc["localization_iou"].to_numpy(dtype=float), width=0.36, label="IoU", color="#ffbb78", edgecolor="black", linewidth=0.5)
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].set_ylabel("Localization score")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(loc_methods, rotation=25, ha="right")
    axes[0, 1].legend(frameon=False)

    for method, color in [("CG-DNB", "#1f77b4"), ("Euclidean-DNB", "#6baed6"), ("No denominator", "#ff7f0e"), ("Moran's I", "#d62728")]:
        sub = red_df[red_df["method"] == method]
        axes[1, 0].plot(sub["red_sigma"], sub["auroc"], marker="o", linewidth=1.8, label=method, color=color)
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].set_xlabel("Red-noise strength")
    axes[1, 0].set_ylabel("AUROC")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].plot(runtime_df["nodes"], runtime_df["cg_dnb_ms"], marker="o", linewidth=1.8, label="CG-DNB", color="#1f77b4")
    axes[1, 1].plot(runtime_df["nodes"], runtime_df["euclidean_dnb_ms"], marker="s", linewidth=1.8, label="Euclidean-DNB", color="#6baed6")
    axes[1, 1].set_xlabel("Number of nodes")
    axes[1, 1].set_ylabel("Runtime per window (ms)")
    axes[1, 1].legend(frameon=False)

    for label, ax in zip(["(a)", "(b)", "(c)", "(d)"], axes.ravel()):
        y = -0.24 if label in ["(c)", "(d)"] else -0.32
        ax.text(
            0.5,
            y,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11,
        )

    fig.subplots_adjust(left=0.07, right=0.985, top=0.975, bottom=0.105, wspace=0.24, hspace=0.56)
    fig.savefig(os.path.join(fig_dir, "fig_scis_quantitative_benchmark.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(fig_dir, "fig_scis_quantitative_benchmark.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.0))
    for method, color in [("CG-DNB", "#1f77b4"), ("Euclidean-DNB", "#6baed6"), ("No denominator", "#ff7f0e"), ("Moran's I", "#d62728")]:
        sub = miss_df[miss_df["method"] == method]
        ax.plot(sub["missing_rate"], sub["auroc"], marker="o", linewidth=1.8, label=method, color=color)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Missing rate")
    ax.set_ylabel("AUROC")
    ax.set_title("Missing-data robustness")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_scis_missing_robustness.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = os.path.join(PROJECT_ROOT, "paper", "output")
    fig_dir = os.path.join(PROJECT_ROOT, "paper", "scis-template", "figs")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    sample_df, _ = run_detection_benchmark(n_rep=18)
    summary = summarize_benchmark(sample_df)
    red_df = run_rednoise_robustness(n_rep=6)
    miss_df = run_missing_robustness(n_rep=6)
    runtime_df = run_runtime_scaling()
    sample_df.to_csv(os.path.join(out_dir, "scis_quantitative_samples.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "scis_quantitative_benchmark.csv"), index=False)
    red_df.to_csv(os.path.join(out_dir, "scis_rednoise_robustness.csv"), index=False)
    miss_df.to_csv(os.path.join(out_dir, "scis_missing_robustness.csv"), index=False)
    runtime_df.to_csv(os.path.join(out_dir, "scis_runtime_scaling.csv"), index=False)
    plot_outputs(summary, red_df, miss_df, runtime_df, fig_dir)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Wrote SCIS CG-DNB validation outputs to: {out_dir}")
    print(f"Wrote figures to: {fig_dir}")


if __name__ == "__main__":
    main()
