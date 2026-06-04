import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from cgdnb.cgdnb import (
    fill_missing_rows,
    standardize_rows,
    discretize_rows,
    transfer_entropy_codes,
    causal_adjacency_te,
    causal_candidate_sets,
    dnb_components,
    graph_dmd_decay,
    score_cgdnb_candidates,
    localization_scores,
    euclidean_candidate_sets_grid,
)


class TestPreprocessing:
    """Test data preprocessing functions."""

    def test_fill_missing_rows_no_nan(self):
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        result = fill_missing_rows(x)
        np.testing.assert_array_almost_equal(result, x)

    def test_fill_missing_rows_with_nan(self):
        x = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]])
        result = fill_missing_rows(x)
        assert np.all(np.isfinite(result))
        assert result[0, 1] == pytest.approx(2.0, rel=1e-6)
        assert result[1, 2] == pytest.approx(4.5, rel=1e-6)

    def test_fill_missing_rows_1d_raises(self):
        x = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            fill_missing_rows(x)

    def test_standardize_rows_shape(self):
        x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        result = standardize_rows(x)
        assert result.shape == x.shape

    def test_standardize_rows_mean_zero(self):
        x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        result = standardize_rows(x)
        np.testing.assert_array_almost_equal(np.mean(result, axis=1), [0.0, 0.0], decimal=10)

    def test_standardize_rows_std_nonzero(self):
        x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        result = standardize_rows(x)
        np.testing.assert_array_almost_equal(np.std(result, axis=1), [1.0, 1.0], decimal=10)

    def test_discretize_rows_output_range(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]] * 3)
        result = discretize_rows(x, bins=4)
        assert result.min() >= 0
        assert result.max() <= 3

    def test_discretize_rows_shape_preserved(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]] * 3)
        result = discretize_rows(x, bins=4)
        assert result.shape == x.shape


class TestTransferEntropy:
    """Test transfer entropy computation."""

    def test_transfer_entropy_valid(self):
        source = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        target = np.array([0, 1, 0, 1, 0, 0, 1, 1])
        te = transfer_entropy_codes(source, target, bins=4)
        assert isinstance(te, float)
        assert te >= 0.0

    def test_transfer_entropy_short_series(self):
        source = np.array([0, 1])
        target = np.array([1, 0])
        te = transfer_entropy_codes(source, target, bins=4)
        assert np.isnan(te)

    def test_transfer_entropy_identical_series(self):
        s = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        te = transfer_entropy_codes(s, s.copy(), bins=4)
        assert isinstance(te, float)
        assert te >= 0.0

    def test_transfer_entropy_random_independent(self):
        rng = np.random.default_rng(42)
        source = rng.integers(0, 4, size=100)
        target = rng.integers(0, 4, size=100)
        te = transfer_entropy_codes(source, target, bins=4)
        assert isinstance(te, float)


class TestCausalAdjacency:
    """Test causal adjacency matrix construction."""

    def test_causal_adjacency_shape(self):
        data = np.random.randn(5, 100)
        adj = causal_adjacency_te(data, bins=4)
        assert adj.shape == (5, 5)

    def test_causal_adjacency_no_self_loops(self):
        data = np.random.randn(5, 100)
        adj = causal_adjacency_te(data, bins=4)
        np.testing.assert_array_equal(np.diag(adj), np.zeros(5))

    def test_causal_adjacency_nonnnegative(self):
        data = np.random.randn(4, 80)
        adj = causal_adjacency_te(data, bins=4)
        assert np.all(adj >= -1e-9)


class TestCausalCandidateSets:
    """Test causal candidate set generation."""

    def test_causal_candidate_sets_output_length(self):
        n = 10
        adj = np.random.rand(n, n)
        np.fill_diagonal(adj, 0)
        sets = causal_candidate_sets(adj, top_k=3)
        assert len(sets) == n

    def test_causal_candidate_sets_each_contains_anchor(self):
        n = 8
        adj = np.random.rand(n, n)
        np.fill_diagonal(adj, 0)
        sets = causal_candidate_sets(adj, top_k=3)
        for i, s in enumerate(sets):
            assert i in s

    def test_causal_candidate_sets_threshold(self):
        n = 6
        adj = np.random.rand(n, n) * 0.5
        np.fill_diagonal(adj, 0)
        sets = causal_candidate_sets(adj, threshold=0.6)
        assert len(sets) == n

    def test_causal_candidate_sets_invalid_adjacency(self):
        adj = np.random.rand(4, 3)
        with pytest.raises(ValueError):
            causal_candidate_sets(adj, top_k=3)


class TestDNBComponents:
    """Test DNB component calculation."""

    def test_dnb_components_basic(self):
        data = np.random.randn(20, 200)
        module = np.arange(5)
        sd, pcc_in, pcc_out = dnb_components(data, module)
        assert isinstance(sd, float)
        assert isinstance(pcc_in, float)
        assert isinstance(pcc_out, float)

    def test_dnb_components_empty_module(self):
        data = np.random.randn(10, 100)
        sd, pcc_in, pcc_out = dnb_components(data, np.array([]))
        assert np.isnan(sd)
        assert np.isnan(pcc_in)
        assert np.isnan(pcc_out)

    def test_dnb_components_single_node(self):
        data = np.random.randn(10, 100)
        sd, pcc_in, pcc_out = dnb_components(data, np.array([0]))
        assert isinstance(sd, float)
        assert pcc_in == 0.0


class TestGraphDMDDecay:
    """Test graph DMD decay rate."""

    def test_graph_dmd_decay_basic(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((5, 100))
        gamma = graph_dmd_decay(data)
        assert isinstance(gamma, float)

    def test_graph_dmd_decay_with_module(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((10, 100))
        module = np.arange(3)
        gamma = graph_dmd_decay(data, module_indices=module)
        assert isinstance(gamma, float)

    def test_graph_dmd_decay_short_series(self):
        data = np.random.randn(5, 3)
        gamma = graph_dmd_decay(data)
        assert np.isnan(gamma)


class TestScoreCGDNBCandidates:
    """Test CG-DNB candidate scoring."""

    def test_score_basic(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((10, 200))
        adj = rng.uniform(0, 1, (10, 10))
        np.fill_diagonal(adj, 0)
        candidates = causal_candidate_sets(adj, top_k=3)
        result_df, best_module, best_info = score_cgdnb_candidates(data, candidates)
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == len(candidates)
        assert "score" in result_df.columns
        assert "risk" in result_df.columns

    def test_score_with_decay(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((8, 150))
        adj = rng.uniform(0, 1, (8, 8))
        np.fill_diagonal(adj, 0)
        candidates = causal_candidate_sets(adj, top_k=2)
        result_df, best_module, best_info = score_cgdnb_candidates(data, candidates, include_decay=True)
        assert isinstance(result_df, pd.DataFrame)
        assert "gamma" in result_df.columns

    def test_score_returns_best_module(self):
        rng = np.random.default_rng(3)
        data = rng.standard_normal((6, 120))
        adj = rng.uniform(0, 1, (6, 6))
        np.fill_diagonal(adj, 0)
        candidates = causal_candidate_sets(adj, top_k=2)
        _, best_module, _ = score_cgdnb_candidates(data, candidates)
        assert best_module is None or isinstance(best_module, np.ndarray)


class TestLocalizationScores:
    """Test localization / module comparison metrics."""

    def test_localization_perfect_hit(self):
        result = localization_scores([0, 1, 2], [0, 1, 2])
        assert result["hit"] == 1.0
        assert result["iou"] == 1.0

    def test_localization_partial_hit(self):
        result = localization_scores([0, 1, 2], [1, 2, 3])
        assert result["hit"] == 1.0
        assert 0.0 < result["iou"] < 1.0

    def test_localization_miss(self):
        result = localization_scores([0, 1], [2, 3])
        assert result["hit"] == 0.0
        assert result["iou"] == 0.0

    def test_localization_empty(self):
        result = localization_scores([], [0, 1])
        assert result["hit"] == 0.0
        assert result["iou"] == 0.0


class TestEuclideanCandidateSetsGrid:
    """Test Euclidean grid candidate sets."""

    def test_grid_output_length(self):
        sets = euclidean_candidate_sets_grid((3, 3), radius=1)
        assert len(sets) == 9

    def test_grid_each_set_contains_center(self):
        sets = euclidean_candidate_sets_grid((3, 3), radius=1)
        for i, s in enumerate(sets):
            row, col = i // 3, i % 3
            center_idx = row * 3 + col
            assert center_idx in s

    def test_grid_radius_zero(self):
        sets = euclidean_candidate_sets_grid((4, 4), radius=0)
        for s in sets:
            assert len(s) == 1
