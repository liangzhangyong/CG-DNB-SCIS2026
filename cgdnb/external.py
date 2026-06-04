import os
import sys
import subprocess
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _external_root(name):
    return _PROJECT_ROOT / "external_libs" / name


def get_ewstools():
    path = _external_root("ewstools")
    if not path.exists():
        raise ImportError("ewstools directory not found under external_libs")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import ewstools

    return ewstools


def get_deep_early_warnings_root():
    path = _external_root("deep-early-warnings-pnas")
    if not path.exists():
        raise FileNotFoundError("deep-early-warnings-pnas directory not found under external_libs")
    return path


def run_deep_ews_eco_figure():
    root = get_deep_early_warnings_root() / "figures_pnas"
    cmd = [sys.executable, "fig_ews_eco_models.py"]
    subprocess.run(cmd, cwd=str(root), check=True)
    out = root / "figures" / "fig_ews_eco_models.png"
    return out


def run_deep_ews_seir_figure():
    root = get_deep_early_warnings_root() / "figures_pnas"
    cmd = [sys.executable, "fig_ews_seirx_model.py"]
    subprocess.run(cmd, cwd=str(root), check=True)
    out = root / "figures" / "fig_ews_seirx_model.png"
    return out


def run_deep_ews_roc_figure():
    root = get_deep_early_warnings_root() / "figures_pnas"
    cmd = [sys.executable, "fig_roc_combined.py"]
    subprocess.run(cmd, cwd=str(root), check=True)
    out = root / "figures" / "fig_roc_60_80.png"
    return out


def get_transitions_in_timeseries_root():
    path = _external_root("TransitionsInTimeseries.jl")
    if not path.exists():
        raise FileNotFoundError("TransitionsInTimeseries.jl directory not found under external_libs")
    return path


def get_criticaltransitions_root():
    path = _external_root("CriticalTransitions.jl")
    if not path.exists():
        raise FileNotFoundError("CriticalTransitions.jl directory not found under external_libs")
    return path


def get_dl_occurrence_tipping_root():
    path = _external_root("dl_occurrence_tipping")
    if not path.exists():
        raise FileNotFoundError("dl_occurrence_tipping directory not found under external_libs")
    return path


def get_urban_setp_root():
    path = _external_root("Urban-SETP")
    if not path.exists():
        raise FileNotFoundError("Urban-SETP directory not found under external_libs")
    return path


def get_tipping_points_root():
    path = _external_root("Tipping-Points")
    if not path.exists():
        raise FileNotFoundError("Tipping-Points directory not found under external_libs")
    return path

