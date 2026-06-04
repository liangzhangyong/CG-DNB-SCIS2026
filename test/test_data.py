import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import pandas as pd

from cgdnb.data import (
    simulate_may_model,
    simulate_ricker_model,
    simulate_saddle_node_model,
    simulate_double_well_model,
    simulate_shock_model,
    simulate_coupled_ar1_model,
    simulate_spatial_bistable_grid,
)


class TestSimulateMayModel:
    """Test May model simulation."""

    def test_may_model_output_shape(self):
        result = simulate_may_model(t_max=10, dt=0.1)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "time" in result.columns
        assert "state" in result.columns
        assert "h" in result.columns

    def test_may_model_nonnegative(self):
        result = simulate_may_model(t_max=5, dt=0.1)
        assert np.all(result["state"].values >= 0)

    def test_may_model_bifurcation_param(self):
        result = simulate_may_model(t_max=5, dt=0.1, bifurcation_param="r")
        assert "r" in result.columns


class TestSimulateRickerModel:
    """Test Ricker model simulation."""

    def test_ricker_output_shape(self):
        result = simulate_ricker_model(t_max=100)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_ricker_positive(self):
        result = simulate_ricker_model(t_max=50)
        assert np.all(result["state"].values >= 0)


class TestSimulateSaddleNodeModel:
    """Test saddle-node bifurcation simulation."""

    def test_saddle_node_output(self):
        result = simulate_saddle_node_model(t_max=10)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0


class TestSimulateDoubleWellModel:
    """Test double-well model simulation."""

    def test_double_well_output(self):
        result = simulate_double_well_model(t_max=10)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0


class TestSimulateShockModel:
    """Test shock model simulation."""

    def test_shock_model_output(self):
        result = simulate_shock_model(t_max=10)
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
        assert "state" in result.columns

    def test_shock_model_has_shock_time(self):
        result = simulate_shock_model(t_max=10, shock_time=5.0)
        assert "shock" in result.columns


class TestSimulateCoupledAR1Model:
    """Test coupled AR(1) model simulation."""

    def test_coupled_ar1_output_shape(self):
        result = simulate_coupled_ar1_model(t_max=100)
        assert isinstance(result, pd.DataFrame)
        assert result.shape[0] > 0

    def test_coupled_ar1_finite(self):
        result = simulate_coupled_ar1_model(t_max=50)
        assert np.all(np.isfinite(result.values))


class TestSimulateSpatialBistableGrid:
    """Test spatial bistable grid simulation."""

    def test_spatial_grid_output_keys(self):
        result = simulate_spatial_bistable_grid(grid_shape=(5, 5), steps=50)
        assert isinstance(result, dict)
        assert "grids" in result
        assert "time" in result

    def test_spatial_grid_shapes(self):
        result = simulate_spatial_bistable_grid(grid_shape=(4, 4), steps=30)
        assert len(result["grids"]) == len(result["time"])
        for g in result["grids"]:
            assert g.shape == (4, 4)
