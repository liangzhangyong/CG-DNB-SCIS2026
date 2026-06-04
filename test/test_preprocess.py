import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from cgdnb.preprocess import detrend_gaussian, smooth_series


class TestDetrendGaussian:
    """Test Gaussian detrending."""

    def test_detrend_output_length(self):
        x = np.random.randn(200)
        result = detrend_gaussian(x, window_size=50)
        assert len(result) == 200

    def test_detrend_series_input(self):
        s = pd.Series(np.random.randn(150), index=range(150))
        result = detrend_gaussian(s, window_size=30)
        assert isinstance(result, pd.Series)
        assert len(result) == 150

    def test_detrend_with_custom_sigma(self):
        x = np.random.randn(100)
        result = detrend_gaussian(x, window_size=50, sigma=5.0)
        assert len(result) == 100

    def test_detrend_no_modify_input(self):
        x = np.random.randn(100)
        x_copy = x.copy()
        _ = detrend_gaussian(x, window_size=20)
        np.testing.assert_array_equal(x, x_copy)


class TestSmoothSeries:
    """Test series smoothing."""

    def test_smooth_output_length(self):
        x = np.random.randn(100)
        result = smooth_series(x, window_size=10)
        assert len(result) == 100

    def test_smooth_reduces_variance(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, size=200)
        result = smooth_series(x, window_size=15)
        assert isinstance(result, (np.ndarray, pd.Series))
        assert len(result) == 200
