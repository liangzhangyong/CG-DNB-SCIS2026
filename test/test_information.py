import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from cgdnb.information import (
    shannon_entropy,
    rolling_shannon_entropy,
    mutual_information,
    rolling_mutual_information,
)


class TestShannonEntropy:
    """Test Shannon entropy functions."""

    def test_shannon_entropy_basic(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, size=1000)
        H = shannon_entropy(x, bins=10)
        assert isinstance(H, float)
        assert H > 0.0

    def test_shannon_entropy_constant_series(self):
        H = shannon_entropy(np.ones(100), bins=5)
        assert isinstance(H, float)

    def test_shannon_entropy_empty(self):
        H = shannon_entropy(np.array([]), bins=10)
        assert np.isnan(H)


class TestRollingShannonEntropy:
    """Test rolling Shannon entropy."""

    def test_rolling_shannon_output_shape(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, size=200)
        result = rolling_shannon_entropy(x, window_size=50, bins=10)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 200

    def test_rolling_shannon_series_input(self):
        s = pd.Series(np.random.randn(150))
        result = rolling_shannon_entropy(s, window_size=30)
        assert len(result) == 150

    def test_rolling_shannon_warmup_nans(self):
        x = np.random.randn(100)
        result = rolling_shannon_entropy(x, window_size=50)
        assert np.all(np.isnan(result.iloc[:49].values))


class TestMutualInformation:
    """Test mutual information functions."""

    def test_mi_basic(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, size=500)
        y = x + 0.5 * rng.normal(0, 1, size=500)
        mi = mutual_information(x, y, bins=10)
        assert isinstance(mi, float)
        assert mi > 0.0

    def test_mi_independent(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, size=500)
        y = rng.normal(0, 1, size=500)
        mi = mutual_information(x, y, bins=10)
        assert isinstance(mi, float)

    def test_mi_all_nan(self):
        mi = mutual_information(np.array([]), np.array([]), bins=10)
        assert np.isnan(mi)


class TestRollingMutualInformation:
    """Test rolling mutual information."""

    def test_rolling_mi_output_shape(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, size=200)
        result = rolling_mutual_information(x, window_size=50, lag=1, bins=10)
        assert len(result) == 200

    def test_rolling_mi_warmup_nans(self):
        x = np.random.randn(100)
        result = rolling_mutual_information(x, window_size=50, lag=1)
        assert np.all(np.isnan(result.iloc[:50].values))

    def test_rolling_mi_invalid_lag(self):
        x = np.random.randn(100)
        with pytest.raises(ValueError):
            rolling_mutual_information(x, lag=0)
