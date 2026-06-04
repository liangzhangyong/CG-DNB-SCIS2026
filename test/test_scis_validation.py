"""
Integration tests for the SCIS CG-DNB validation pipeline.

These tests verify that the full evaluation pipeline produces numerically
reasonable outputs, including:
- Single-run evaluation returns expected keys
- AUROC / average precision are valid [0, 1] scores
- Hit rate and IoU are bounded in [0, 1]
- Multiple runs produce DataFrames with the right columns
- Robustness tests are structurally correct
- Runtime scaling produces monotonic-ish results
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from examples.demo_scis_cgdnb_validation import (
    simulate_causal_field,
    causal_candidate_sets,
    euclidean_candidate_sets,
    score_candidate_sets,
    localization_metrics,
    moran_last,
    graph_dmd_gamma,
    evaluate_one,
    roc_auc,
    average_precision,
    summarize_benchmark,
    run_detection_benchmark,
    run_rednoise_robustness,
    run_missing_robustness,
    run_runtime_scaling,
)


class TestSimulation:
    """Test data generation for the causal field simulation."""

    def test_simulate_causal_field_output_shape(self):
        x, true_module = simulate_causal_field(seed=0, n_side=6, n_time=100)
        assert x.shape[0] == 6 * 6
        assert x.shape[1] == 100
        assert isinstance(true_module, np.ndarray)
        assert true_module.size > 0

    def test_simulate_causal_field_transition_vs_stationary(self):
        rng = np.random.default_rng(99)
        seed = int(rng.integers(0, 99999))
        x_trans, _ = simulate_causal_field(seed=seed, n_side=5, n_time=80, transition=True)
        x_stat, _ = simulate_causal_field(seed=seed, n_side=5, n_time=80, transition=False)
        assert x_trans.shape == x_stat.shape

    def test_simulate_causal_field_with_missing(self):
        x, true_module = simulate_causal_field(seed=1, n_side=4, n_time=60, missing_rate=0.1)
        assert np.any(np.isnan(x))
        assert true_module.size > 0

    def test_simulate_causal_field_true_module_contains_expected_size(self):
        n_side = 6
        x, true_module = simulate_causal_field(seed=5, n_side=n_side, n_time=80)
        n_nodes = n_side * n_side
        assert true_module.size <= n_nodes
        assert true_module.size >= 1
        assert np.all(true_module >= 0)
        assert np.all(true_module < n_nodes)


class TestCausalCandidateSets:
    """Test causal candidate set generation in the validation pipeline."""

    def test_causal_candidate_sets_length(self):
        x, _ = simulate_causal_field(seed=10, n_side=5, n_time=80)
        xw = x[:, -30:]
        sets = causal_candidate_sets(xw, top_k=6, bins=4)
        assert len(sets) == 5 * 5

    def test_causal_candidate_sets_each_has_anchor(self):
        x, _ = simulate_causal_field(seed=11, n_side=4, n_time=60)
        xw = x[:, -20:]
        sets = causal_candidate_sets(xw, top_k=5, bins=4)
        n_side = 4
        for i in range(n_side * n_side):
            row, col = i // n_side, i % n_side
            assert i in sets[row * n_side + col]


class TestEuclideanCandidateSets:
    """Test Euclidean candidate set generation."""

    def test_euclidean_candidate_sets_length(self):
        sets = euclidean_candidate_sets(n_side=6, radius=1)
        assert len(sets) == 6 * 6

    def test_euclidean_candidate_sets_contains_center(self):
        sets = euclidean_candidate_sets(n_side=5, radius=1)
        for i in range(5 * 5):
            row, col = i // 5, i % 5
            center = row * 5 + col
            assert center in sets[i]

    def test_euclidean_candidate_sets_radius_zero(self):
        sets = euclidean_candidate_sets(n_side=4, radius=0)
        for s in sets:
            assert len(s) == 1


class TestScoring:
    """Test candidate scoring and localization metrics."""

    def test_score_candidate_sets_returns_best(self):
        x, _ = simulate_causal_field(seed=20, n_side=4, n_time=70)
        xw = x[:, -25:]
        sets = euclidean_candidate_sets(n_side=4, radius=1)
        score, best_set, best_idx = score_candidate_sets(xw, sets, mode="ratio")
        assert isinstance(score, float)
        assert isinstance(best_set, np.ndarray)
        assert isinstance(best_idx, int)

    def test_score_candidate_sets_all_modes(self):
        x, _ = simulate_causal_field(seed=21, n_side=4, n_time=60)
        xw = x[:, -20:]
        sets = euclidean_candidate_sets(n_side=4, radius=1)
        for mode in ["ratio", "no_denominator", "local_sd", "pcc_only"]:
            score, _, _ = score_candidate_sets(xw, sets, mode=mode)
            assert isinstance(score, float)

    def test_localization_metrics_perfect_hit(self):
        true_mod = np.array([0, 1, 2])
        hit, iou = localization_metrics(true_mod, 0, true_mod)
        assert hit == 1.0
        assert iou == 1.0

    def test_localization_metrics_partial_overlap(self):
        pred = np.array([0, 1, 5])
        true = np.array([0, 1, 2])
        hit, iou = localization_metrics(pred, 0, true)
        assert hit == 1.0
        assert 0.0 < iou < 1.0

    def test_localization_metrics_miss(self):
        pred = np.array([8, 9])
        true = np.array([0, 1])
        hit, iou = localization_metrics(pred, 8, true)
        assert hit == 0.0
        assert iou == 0.0


class TestGraphDMDAndMoran:
    """Test auxiliary metrics (graph DMD decay and Moran's I)."""

    def test_moran_last_finite(self):
        x, _ = simulate_causal_field(seed=30, n_side=5, n_time=80)
        xw = x[:, -20:]
        mi = moran_last(xw, n_side=5)
        assert isinstance(mi, float)
        assert -5.0 <= mi <= 5.0

    def test_graph_dmd_gamma_returns_float(self):
        x, _ = simulate_causal_field(seed=31, n_side=4, n_time=80)
        xw = x[:, -30:]
        sets = euclidean_candidate_sets(n_side=4, radius=1)
        _, best_set, _ = score_candidate_sets(xw, sets)
        gamma = graph_dmd_gamma(xw, best_set)
        assert isinstance(gamma, float)


class TestEvaluateOne:
    """Test single-run evaluation function."""

    def test_evaluate_one_returns_all_keys(self):
        result = evaluate_one(seed=40, transition=True, n_side=5, n_time=80, window=25)
        expected_keys = {
            "label", "cg_dnb", "euclidean_dnb", "no_denominator", "local_sd",
            "moran_i", "spatial_variance", "graph_dmd",
            "cg_hit", "cg_iou", "euclidean_hit", "euclidean_iou",
            "no_denominator_hit", "no_denominator_iou",
            "local_sd_hit", "local_sd_iou",
            "cg_runtime_ms", "euclidean_runtime_ms",
        }
        assert set(result.keys()) == expected_keys

    def test_evaluate_one_transition_label(self):
        r_trans = evaluate_one(seed=41, transition=True, n_side=4, n_time=60, window=20)
        assert r_trans["label"] == 1

    def test_evaluate_one_stationary_label(self):
        r_stat = evaluate_one(seed=42, transition=False, n_side=4, n_time=60, window=20)
        assert r_stat["label"] == 0

    def test_evaluate_one_hit_bounded(self):
        for seed in [43, 44, 45]:
            r = evaluate_one(seed=seed, transition=True, n_side=4, n_time=60, window=20)
            assert 0.0 <= r["cg_hit"] <= 1.0
            assert 0.0 <= r["cg_iou"] <= 1.0
            assert 0.0 <= r["euclidean_hit"] <= 1.0
            assert 0.0 <= r["euclidean_iou"] <= 1.0

    def test_evaluate_one_runtime_positive(self):
        r = evaluate_one(seed=46, transition=True, n_side=5, n_time=80, window=30)
        assert r["cg_runtime_ms"] >= 0
        assert r["euclidean_runtime_ms"] >= 0


class TestMetrics:
    """Test AUROC and average precision calculations."""

    def test_roc_auc_perfect_separation(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        auc = roc_auc(labels, scores)
        assert 0.95 <= auc <= 1.0

    def test_roc_auc_random(self):
        rng = np.random.default_rng(50)
        labels = list(rng.integers(0, 2, size=20))
        scores = rng.random(20)
        auc = roc_auc(labels, scores)
        assert 0.0 <= auc <= 1.0

    def test_roc_auc_all_same_label(self):
        auc = roc_auc([1, 1, 1], [0.1, 0.5, 0.9])
        assert np.isnan(auc)

    def test_roc_auc_with_nan(self):
        labels = [0, 1, 0, 1, 0]
        scores = [0.1, np.nan, 0.3, 0.8, 0.2]
        auc = roc_auc(labels, scores)
        assert 0.0 <= auc <= 1.0

    def test_average_precision_perfect(self):
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.9, 0.8]
        ap = average_precision(labels, scores)
        assert 0.95 <= ap <= 1.0

    def test_average_precision_no_positives(self):
        ap = average_precision([0, 0, 0], [0.1, 0.2, 0.3])
        assert np.isnan(ap)


class TestSummarizeBenchmark:
    """Test benchmark summary aggregation."""

    def test_summarize_benchmark_columns(self):
        df, _ = run_detection_benchmark(n_rep=3)
        summary = summarize_benchmark(df)
        expected_cols = {"method", "auroc", "auprc", "localization_hit", "localization_iou", "runtime_ms"}
        assert set(summary.columns) == expected_cols

    def test_summarize_benchmark_methods(self):
        df, _ = run_detection_benchmark(n_rep=2)
        summary = summarize_benchmark(df)
        method_names = set(summary["method"])
        expected_methods = {
            "CG-DNB", "Euclidean-DNB", "No denominator", "Local SD",
            "Moran's I", "Spatial variance", "Graph-DMD",
        }
        assert method_names == expected_methods

    def test_summarize_benchmark_scores_bounded(self):
        df, _ = run_detection_benchmark(n_rep=3)
        summary = summarize_benchmark(df)
        for _, row in summary.iterrows():
            if not np.isnan(row["auroc"]):
                assert 0.0 <= row["auroc"] <= 1.0
            if not np.isnan(row["auprc"]):
                assert 0.0 <= row["auprc"] <= 1.0


class TestRobustness:
    """Test robustness experiments (red noise and missing data)."""

    def test_rednoise_robustness_output(self):
        red_df = run_rednoise_robustness(n_rep=2)
        assert isinstance(red_df, pd.DataFrame)
        assert set(red_df.columns) == {"red_sigma", "method", "auroc"}

    def test_missing_robustness_output(self):
        miss_df = run_missing_robustness(n_rep=2)
        assert isinstance(miss_df, pd.DataFrame)
        assert set(miss_df.columns) == {"missing_rate", "method", "auroc"}

    def test_rednoise_sigma_values(self):
        red_df = run_rednoise_robustness(n_rep=1)
        expected_sigmas = {0.0, 0.25, 0.50, 0.75, 1.00}
        assert set(red_df["red_sigma"].unique()) == expected_sigmas

    def test_missing_rate_values(self):
        miss_df = run_missing_robustness(n_rep=1)
        expected_rates = {0.0, 0.05, 0.10, 0.20}
        assert set(miss_df["missing_rate"].unique()) == expected_rates


class TestRuntimeScaling:
    """Test runtime scaling with grid size."""

    def test_runtime_scaling_output(self):
        runtime_df = run_runtime_scaling()
        assert isinstance(runtime_df, pd.DataFrame)
        assert set(runtime_df.columns) == {"nodes", "cg_dnb_ms", "euclidean_dnb_ms"}

    def test_runtime_scaling_positive(self):
        runtime_df = run_runtime_scaling()
        assert np.all(runtime_df["cg_dnb_ms"].values >= 0)
        assert np.all(runtime_df["euclidean_dnb_ms"].values >= 0)

    def test_runtime_scaling_nodes_increasing(self):
        runtime_df = run_runtime_scaling()
        assert list(runtime_df["nodes"].values) == sorted(runtime_df["nodes"].values)
