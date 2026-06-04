import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from cgdnb.network import (
    spectral_radius,
    giant_component_size,
    compute_dnb_scores,
)


class TestSpectralRadius:
    """Test spectral radius computation."""

    def test_spectral_radius_dense(self):
        adj = np.array([[0, 1], [1, 0]], dtype=float)
        sr = spectral_radius(adj)
        assert isinstance(sr, float)
        assert sr >= 0.0

    def test_spectral_radius_chain(self):
        adj = np.eye(4, k=1, dtype=float)
        sr = spectral_radius(adj)
        assert sr >= 0.0

    def test_spectral_radius_zeros(self):
        adj = np.zeros((3, 3), dtype=float)
        sr = spectral_radius(adj)
        assert sr == 0.0

    def test_spectral_radius_nonsquare_raises(self):
        adj = np.random.rand(3, 4)
        with pytest.raises(ValueError):
            spectral_radius(adj)


class TestGiantComponentSize:
    """Test giant component size computation."""

    def test_giant_component_connected(self):
        adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        gcs = giant_component_size(adj)
        assert gcs == 3

    def test_giant_component_disconnected(self):
        adj = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
        gcs = giant_component_size(adj)
        assert gcs == 2

    def test_giant_component_isolated(self):
        adj = np.diag([0.0, 0.0, 0.0])
        gcs = giant_component_size(adj)
        assert gcs == 1


class TestComputeDNBScores:
    """Test rolling DNB score computation."""

    def test_dnb_scores_basic(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((200, 10))
        module = np.arange(3)
        scores = compute_dnb_scores(data, module, window_size=50)
        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == 200
        assert "module_variance" in scores.columns
        assert "module_correlation" in scores.columns
        assert "outside_correlation" in scores.columns

    def test_dnb_scores_with_pandas(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((150, 8))
        df = pd.DataFrame(data)
        module = np.arange(2, 5)
        scores = compute_dnb_scores(df, module, window_size=30)
        assert len(scores) == 150

    def test_dnb_scores_warmup_nans(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((60, 5))
        module = np.arange(2)
        scores = compute_dnb_scores(data, module, window_size=50)
        assert np.all(np.isnan(scores.iloc[:49].values))
        assert not np.all(np.isnan(scores.iloc[49:].values))

    def test_dnb_scores_invalid_module(self):
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError):
            compute_dnb_scores(data, np.array([10, 20]), window_size=20)

    def test_dnb_scores_empty_module(self):
        data = np.random.randn(100, 5)
        with pytest.raises(ValueError):
            compute_dnb_scores(data, np.array([]), window_size=20)

    def test_dnb_scores_1d_data_raises(self):
        data = np.random.randn(100)
        with pytest.raises(ValueError):
            compute_dnb_scores(data, np.array([0, 1]), window_size=20)

    def test_dnb_scores_single_node_module(self):
        rng = np.random.default_rng(5)
        data = rng.standard_normal((200, 10))
        module = np.array([3])
        scores = compute_dnb_scores(data, module, window_size=50)
        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == 200
