from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .external import get_ewstools

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]


def _get_bury_pnas_model_dir(ts_len: int) -> Path:
    ew = get_ewstools()
    ew_root = Path(ew.__file__).resolve().parent.parent
    model_dir = ew_root / "saved_classifiers" / "bury_pnas_21" / f"len{int(ts_len)}"
    if not model_dir.exists():
        raise FileNotFoundError(
            f"bury_pnas_21 models for length {ts_len} not found under {model_dir}"
        )
    return model_dir


def load_bury_pnas_classifiers(
    ts_len: int = 500,
    max_models: Optional[int] = None,
) -> List["object"]:
    """
    Load pre-trained deep-learning classifiers from Bury (PNAS 2021).
    """
    try:
        from tensorflow.keras.models import load_model  # type: ignore
    except Exception as exc:
        raise ImportError(
            "TensorFlow with Keras is required to load deep-early-warning classifiers"
        ) from exc

    model_dir = _get_bury_pnas_model_dir(ts_len)
    paths = sorted(p for p in model_dir.glob("*.keras") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No .keras models found under {model_dir}")
    if max_models is not None:
        paths = paths[: int(max_models)]

    models: List["object"] = []
    for p in paths:
        models.append(load_model(str(p)))
    return models


def deep_ews_predict(
    series: ArrayLike,
    ts_len: int = 500,
    inc: Optional[float] = None,
    transition: Optional[float] = None,
    max_models: Optional[int] = None,
    verbose: int = 0,
) -> pd.DataFrame:
    """
    Apply the Bury PNAS deep-learning ensemble to a residual time series.
    """
    ew = get_ewstools()

    if isinstance(series, pd.Series):
        data = series
    else:
        data = pd.Series(series)

    ts = ew.TimeSeries(data=data, transition=transition)

    classifiers = load_bury_pnas_classifiers(ts_len=ts_len, max_models=max_models)

    if ts.state.shape[0] < 2:
        raise ValueError("Time series must contain at least two points")

    dt = ts.state.index[1] - ts.state.index[0]
    step = inc if inc is not None else dt * 10.0

    for i, clf in enumerate(classifiers):
        ts.apply_classifier_inc(clf, inc=step, name=f"c{i+1}", verbose=verbose)

    if ts.dl_preds.empty:
        return pd.DataFrame(
            columns=["fold_prob", "hopf_prob", "branch_prob", "null_prob"]
        )

    prob_cols = [c for c in ts.dl_preds.columns if isinstance(c, int)]
    if len(prob_cols) < 4:
        raise ValueError(
            "Classifier outputs fewer than 4 classes; expected fold/Hopf/transcritical/null."
        )
    prob_cols = sorted(prob_cols)[:4]
    grouped = ts.dl_preds.groupby("time")[prob_cols].mean()
    grouped.columns = ["fold_prob", "hopf_prob", "branch_prob", "null_prob"]
    grouped.index.name = "time"
    return grouped

