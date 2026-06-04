import numpy as np
import pandas as pd
from typing import Callable, Sequence, Tuple, Optional, Union


ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]


def window_viewer(x: ArrayLike, width: int, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=float)
    n = arr.size
    if width < 1 or width > n:
        raise ValueError("width must be between 1 and length of series")
    if stride < 1:
        raise ValueError("stride must be at least 1")
    indices = np.arange(width - 1, n, stride, dtype=int)
    windows = np.empty((indices.size, width), dtype=float)
    for i, k in enumerate(indices):
        i1 = k - width + 1
        windows[i] = arr[i1 : k + 1]
    return indices, windows


def windowmap(
    f: Callable[[np.ndarray], float],
    x: ArrayLike,
    width: int,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    idx, windows = window_viewer(x, width=width, stride=stride)
    out = np.empty(idx.size, dtype=float)
    for i in range(idx.size):
        out[i] = float(f(windows[i]))
    return idx, out


def midpoint_index(indices: np.ndarray) -> np.ndarray:
    return indices


def midvalue_time(t: ArrayLike, indices: np.ndarray, width: int) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    times = np.empty(indices.size, dtype=float)
    for i, k in enumerate(indices):
        i1 = k - width + 1
        times[i] = 0.5 * (t_arr[i1] + t_arr[k])
    return times


def indicator_variance(x: np.ndarray) -> float:
    return float(np.var(x, ddof=1))


def indicator_std(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1))


def indicator_mean(x: np.ndarray) -> float:
    return float(np.mean(x))


def indicator_ac1(x: np.ndarray) -> float:
    if x.size < 2:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def indicator_skewness(x: np.ndarray) -> float:
    from scipy.stats import skew

    return float(skew(x, bias=False))


def indicator_kurtosis(x: np.ndarray) -> float:
    from scipy.stats import kurtosis

    return float(kurtosis(x, fisher=False, bias=False))


def change_difference(x: np.ndarray) -> float:
    if x.size < 2:
        return np.nan
    return float(x[-1] - x[0])


def change_relative(x: np.ndarray) -> float:
    if x.size < 2:
        return np.nan
    denom = x[0]
    if denom == 0:
        return np.nan
    return float((x[-1] - x[0]) / denom)


def change_std(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1))


def estimate_sliding_window_changes(
    series: ArrayLike,
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = indicator_variance,
    change_metric: Callable[[np.ndarray], float] = change_difference,
    width_ind: int = 100,
    stride_ind: int = 1,
    width_cha: Optional[int] = None,
    stride_cha: int = 1,
) -> dict:
    if isinstance(series, pd.Series):
        x = series.to_numpy(dtype=float)
        if t is None:
            t_vec = series.index.to_numpy()
        else:
            t_vec = np.asarray(t, dtype=float)
    else:
        x = np.asarray(series, dtype=float)
        if t is None:
            t_vec = np.arange(x.size, dtype=float)
        else:
            t_vec = np.asarray(t, dtype=float)
    if width_cha is None:
        width_cha = max(3, int(width_ind // 2))
    if indicator is None:
        idx_ind, x_ind = window_viewer(x, width=width_ind, stride=stride_ind)
        t_ind = midvalue_time(t_vec, idx_ind, width_ind)
        idx_change, windows_change = window_viewer(x_ind, width=width_cha, stride=stride_cha)
    else:
        idx_ind, x_ind_vals = windowmap(indicator, x, width=width_ind, stride=stride_ind)
        t_ind = midvalue_time(t_vec, idx_ind, width_ind)
        idx_change, windows_change = window_viewer(x_ind_vals, width=width_cha, stride=stride_cha)
    t_change = t_ind[idx_change]
    x_change = np.empty(idx_change.size, dtype=float)
    for i in range(idx_change.size):
        x_change[i] = float(change_metric(windows_change[i]))
    return {
        "t": t_vec,
        "x": x,
        "t_indicator": t_ind,
        "x_indicator": x_ind if indicator is None else x_ind_vals,
        "t_change": t_change,
        "x_change": x_change,
        "config": {
            "width_ind": width_ind,
            "stride_ind": stride_ind,
            "width_cha": width_cha,
            "stride_cha": stride_cha,
        },
    }


def threshold_significance(x_change: ArrayLike, threshold: float, tail: str = "right") -> np.ndarray:
    arr = np.asarray(x_change, dtype=float)
    if tail == "right":
        return arr > threshold
    if tail == "left":
        return arr < threshold
    if tail == "both":
        return (arr < threshold) | (arr > threshold)
    raise ValueError("tail must be 'left', 'right', or 'both'")


def quantile_significance(x_change: ArrayLike, p: float = 0.95, tail: str = "both") -> np.ndarray:
    arr = np.asarray(x_change, dtype=float)
    qmin, qmax = np.quantile(arr, [1.0 - p, p])
    if tail == "right":
        return arr > qmax
    if tail == "left":
        return arr < qmin
    if tail == "both":
        return (arr < qmin) | (arr > qmax)
    raise ValueError("tail must be 'left', 'right', or 'both'")


def sigma_significance(x_change: ArrayLike, sigma: float = 2.0, tail: str = "both") -> np.ndarray:
    arr = np.asarray(x_change, dtype=float)
    mu = float(np.mean(arr))
    s = float(np.std(arr, ddof=1))
    if s == 0:
        return np.zeros_like(arr, dtype=bool)
    if tail == "right":
        return arr > mu + sigma * s
    if tail == "left":
        return arr < mu - sigma * s
    if tail == "both":
        return (arr > mu + sigma * s) | (arr < mu - sigma * s)
    raise ValueError("tail must be 'left', 'right', or 'both'")


def significant_transitions_sliding(
    series: ArrayLike,
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = indicator_variance,
    change_metric: Callable[[np.ndarray], float] = change_difference,
    width_ind: int = 100,
    stride_ind: int = 1,
    width_cha: Optional[int] = None,
    stride_cha: int = 1,
    method: str = "quantile",
    **signif_kwargs,
) -> dict:
    res = estimate_sliding_window_changes(
        series,
        t=t,
        indicator=indicator,
        change_metric=change_metric,
        width_ind=width_ind,
        stride_ind=stride_ind,
        width_cha=width_cha,
        stride_cha=stride_cha,
    )
    x_change = res["x_change"]
    if method == "threshold":
        flags = threshold_significance(x_change, **signif_kwargs)
    elif method == "quantile":
        flags = quantile_significance(x_change, **signif_kwargs)
    elif method == "sigma":
        flags = sigma_significance(x_change, **signif_kwargs)
    else:
        raise ValueError("method must be 'threshold', 'quantile', or 'sigma'")
    res["significant"] = flags
    return res


def estimate_segmented_window_changes(
    series: ArrayLike,
    tseg_start: Sequence[float],
    tseg_end: Sequence[float],
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = indicator_variance,
    change_metric: Callable[[np.ndarray], float] = change_difference,
    width_ind: int = 100,
    stride_ind: int = 1,
    min_width_cha: int = 3,
) -> dict:
    if len(tseg_start) != len(tseg_end):
        raise ValueError("tseg_start and tseg_end must have same length")
    if isinstance(series, pd.Series):
        x = series.to_numpy(dtype=float)
        if t is None:
            t_vec = series.index.to_numpy()
        else:
            t_vec = np.asarray(t, dtype=float)
    else:
        x = np.asarray(series, dtype=float)
        if t is None:
            t_vec = np.arange(x.size, dtype=float)
        else:
            t_vec = np.asarray(t, dtype=float)
    tseg_start = np.asarray(tseg_start, dtype=float)
    tseg_end = np.asarray(tseg_end, dtype=float)
    if np.any(tseg_start >= tseg_end):
        raise ValueError("Segment end time must be strictly larger than start time")
    t_indicator_list = []
    x_indicator_list = []
    x_change = np.full((tseg_start.size,), np.nan, dtype=float)
    for k in range(tseg_start.size):
        t1 = tseg_start[k]
        t2 = tseg_end[k]
        i1 = np.searchsorted(t_vec, t1, side="left")
        i2 = np.searchsorted(t_vec, t2, side="right") - 1
        if i1 >= i2:
            t_indicator_list.append(np.array([], dtype=float))
            x_indicator_list.append(np.empty((0,), dtype=float))
            continue
        tseg = t_vec[i1 : i2 + 1]
        xseg = x[i1 : i2 + 1]
        idx_ind, x_ind_vals = windowmap(indicator, xseg, width=width_ind, stride=stride_ind) if indicator is not None else window_viewer(xseg, width=width_ind, stride=stride_ind)
        if idx_ind.size < min_width_cha:
            t_indicator_list.append(np.array([], dtype=float))
            x_indicator_list.append(np.empty((0,), dtype=float))
            continue
        t_ind = midvalue_time(tseg, idx_ind, width_ind)
        if indicator is None:
            z = xseg[width_ind - 1 :: stride_ind]
        else:
            z = x_ind_vals
        t_indicator_list.append(t_ind)
        x_indicator_list.append(np.asarray(z, dtype=float))
        x_change[k] = float(change_metric(np.asarray(z, dtype=float)))
    t_change = tseg_end.astype(float)
    return {
        "t": t_vec,
        "x": x,
        "t_indicator": t_indicator_list,
        "x_indicator": x_indicator_list,
        "t_change": t_change,
        "x_change": x_change,
        "config": {
            "width_ind": width_ind,
            "stride_ind": stride_ind,
            "min_width_cha": min_width_cha,
        },
        "segments": {
            "tseg_start": tseg_start,
            "tseg_end": tseg_end,
        },
    }


class Surrogate:
    def generate(self, series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class RandomFourierSurrogate(Surrogate):
    def generate(self, series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.asarray(series, dtype=float)
        n = x.size
        mean = float(np.mean(x))
        x = x - mean
        freqs = np.fft.rfft(x)
        magnitudes = np.abs(freqs)
        phases = np.angle(freqs)
        random_phases = rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape)
        random_phases[0] = phases[0]
        if n % 2 == 0 and freqs.size > 1:
            random_phases[-1] = phases[-1]
        new_freqs = magnitudes * np.exp(1j * random_phases)
        surrogate = np.fft.irfft(new_freqs, n=n)
        return surrogate + mean


class RelativePartialRandomizationSurrogate(Surrogate):
    def __init__(self, fraction: float = 0.5):
        if not (0.0 <= fraction <= 1.0):
            raise ValueError("fraction must be between 0 and 1")
        self.fraction = float(fraction)

    def generate(self, series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.asarray(series, dtype=float)
        n = x.size
        k = int(round(self.fraction * n))
        if k <= 1:
            return x.copy()
        indices = np.arange(n)
        chosen = rng.choice(indices, size=k, replace=False)
        shuffled = x[chosen].copy()
        rng.shuffle(shuffled)
        y = x.copy()
        y[chosen] = shuffled
        return y


class BlockShuffleSurrogate(Surrogate):
    def __init__(self, block_size: int = 10):
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        self.block_size = int(block_size)

    def generate(self, series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.asarray(series, dtype=float)
        n = x.size
        b = self.block_size
        if b >= n:
            return x.copy()
        blocks = [x[i : min(i + b, n)] for i in range(0, n, b)]
        rng.shuffle(blocks)
        return np.concatenate(blocks)


def generate_surrogates(
    series: ArrayLike,
    surrogate: Optional[Surrogate] = None,
    n: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if surrogate is None:
        surrogate = RandomFourierSurrogate()
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(series, dtype=float)
    out = np.empty((n, x.size), dtype=float)
    for i in range(n):
        out[i] = surrogate.generate(x, rng)
    return out


def surrogates_significance_sliding(
    series: ArrayLike,
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = indicator_variance,
    change_metric: Callable[[np.ndarray], float] = change_difference,
    width_ind: int = 100,
    stride_ind: int = 1,
    width_cha: Optional[int] = None,
    stride_cha: int = 1,
    surrogate: Optional[Surrogate] = None,
    n: int = 1000,
    tail: str = "both",
    p: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    res = estimate_sliding_window_changes(
        series,
        t=t,
        indicator=indicator,
        change_metric=change_metric,
        width_ind=width_ind,
        stride_ind=stride_ind,
        width_cha=width_cha,
        stride_cha=stride_cha,
    )
    x_change = np.asarray(res["x_change"], dtype=float)
    surrogates = generate_surrogates(series, surrogate=surrogate, n=n, rng=rng)
    s_changes = np.empty((n, x_change.size), dtype=float)
    for i in range(n):
        s_res = estimate_sliding_window_changes(
            surrogates[i],
            t=t,
            indicator=indicator,
            change_metric=change_metric,
            width_ind=width_ind,
            stride_ind=stride_ind,
            width_cha=width_cha,
            stride_cha=stride_cha,
        )
        s_changes[i] = s_res["x_change"]
    if tail not in {"left", "right", "both"}:
        raise ValueError("tail must be 'left', 'right', or 'both'")
    pvals = np.zeros_like(x_change, dtype=float)
    for j in range(x_change.size):
        orig = x_change[j]
        vals = s_changes[:, j]
        if tail == "right":
            pvals[j] = np.mean(vals >= orig)
        elif tail == "left":
            pvals[j] = np.mean(vals <= orig)
        else:
            right = np.mean(vals >= orig)
            left = np.mean(vals <= orig)
            pvals[j] = 2.0 * min(right, left)
    res["pvalues"] = pvals
    res["significant"] = pvals < p
    res["surrogate_changes"] = s_changes
    return res


def surrogates_significance_segmented(
    series: ArrayLike,
    tseg_start: Sequence[float],
    tseg_end: Sequence[float],
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = indicator_variance,
    change_metric: Callable[[np.ndarray], float] = change_difference,
    width_ind: int = 100,
    stride_ind: int = 1,
    min_width_cha: int = 3,
    surrogate: Optional[Surrogate] = None,
    n: int = 1000,
    tail: str = "both",
    p: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    res = estimate_segmented_window_changes(
        series,
        tseg_start=tseg_start,
        tseg_end=tseg_end,
        t=t,
        indicator=indicator,
        change_metric=change_metric,
        width_ind=width_ind,
        stride_ind=stride_ind,
        min_width_cha=min_width_cha,
    )
    x_change = np.asarray(res["x_change"], dtype=float)
    surrogates = generate_surrogates(series, surrogate=surrogate, n=n, rng=rng)
    s_changes = np.empty((n, x_change.size), dtype=float)
    for i in range(n):
        s_res = estimate_segmented_window_changes(
            surrogates[i],
            tseg_start=tseg_start,
            tseg_end=tseg_end,
            t=t,
            indicator=indicator,
            change_metric=change_metric,
            width_ind=width_ind,
            stride_ind=stride_ind,
            min_width_cha=min_width_cha,
        )
        s_changes[i] = s_res["x_change"]
    if tail not in {"left", "right", "both"}:
        raise ValueError("tail must be 'left', 'right', or 'both'")
    pvals = np.zeros_like(x_change, dtype=float)
    for j in range(x_change.size):
        orig = x_change[j]
        vals = s_changes[:, j]
        mask = np.isfinite(vals)
        if not np.any(mask):
            pvals[j] = np.nan
            continue
        vals = vals[mask]
        if tail == "right":
            pvals[j] = np.mean(vals >= orig)
        elif tail == "left":
            pvals[j] = np.mean(vals <= orig)
        else:
            right = np.mean(vals >= orig)
            left = np.mean(vals <= orig)
            pvals[j] = 2.0 * min(right, left)
    res["pvalues"] = pvals
    res["significant"] = pvals < p
    res["surrogate_changes"] = s_changes
    return res


def estimate_slope_change(
    series: ArrayLike,
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = None,
    width_ind: int = 100,
    stride_ind: int = 1,
    min_segment: int = 10,
) -> dict:
    if isinstance(series, pd.Series):
        x_raw = series.to_numpy(dtype=float)
        if t is None:
            t_vec = series.index.to_numpy()
        else:
            t_vec = np.asarray(t, dtype=float)
    else:
        x_raw = np.asarray(series, dtype=float)
        if t is None:
            t_vec = np.arange(x_raw.size, dtype=float)
        else:
            t_vec = np.asarray(t, dtype=float)
    if indicator is None:
        t_indicator = t_vec
        x_indicator = x_raw
    else:
        idx_ind, x_ind_vals = windowmap(indicator, x_raw, width=width_ind, stride=stride_ind)
        t_indicator = midvalue_time(t_vec, idx_ind, width_ind)
        x_indicator = x_ind_vals
    n = x_indicator.size
    if n < 2 * min_segment:
        raise ValueError("timeseries too short for slope change detection")
    t_indicator = np.asarray(t_indicator, dtype=float)
    x_indicator = np.asarray(x_indicator, dtype=float)
    best_k = None
    best_sse = np.inf
    best_params = None
    for k in range(min_segment, n - min_segment + 1):
        t1 = t_indicator[:k]
        y1 = x_indicator[:k]
        t2 = t_indicator[k:]
        y2 = x_indicator[k:]
        A1 = np.vstack([np.ones_like(t1), t1]).T
        A2 = np.vstack([np.ones_like(t2), t2]).T
        p1, _, _, _ = np.linalg.lstsq(A1, y1, rcond=None)
        p2, _, _, _ = np.linalg.lstsq(A2, y2, rcond=None)
        y1_fit = A1 @ p1
        y2_fit = A2 @ p2
        sse = float(np.sum((y1 - y1_fit) ** 2) + np.sum((y2 - y2_fit) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_k = k
            best_params = np.array([p1[0], p1[1], p2[0], p2[1]], dtype=float)
    a, b, c, d = best_params
    if b == d:
        t_change = float(t_indicator[best_k - 1])
    else:
        t_change = float((c - a) / (b - d))
    return {
        "t": t_vec,
        "x": x_raw,
        "t_indicator": t_indicator,
        "x_indicator": x_indicator,
        "t_change": np.array([t_change], dtype=float),
        "fitparams": best_params,
        "config": {
            "width_ind": width_ind,
            "stride_ind": stride_ind,
            "min_segment": min_segment,
            "indicator_is_none": indicator is None,
        },
        "sse": best_sse,
    }


def slope_change_significance(
    series: ArrayLike,
    t: Optional[ArrayLike] = None,
    indicator: Optional[Callable[[np.ndarray], float]] = None,
    width_ind: int = 100,
    stride_ind: int = 1,
    min_segment: int = 10,
    surrogate: Optional[Surrogate] = None,
    n: int = 1000,
    p: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    result = estimate_slope_change(
        series,
        t=t,
        indicator=indicator,
        width_ind=width_ind,
        stride_ind=stride_ind,
        min_segment=min_segment,
    )
    a, b, c, d = result["fitparams"]
    metric_orig = float(abs(b - d))
    surrogates = generate_surrogates(series, surrogate=surrogate, n=n, rng=rng)
    metrics = np.empty(n, dtype=float)
    for i in range(n):
        res_s = estimate_slope_change(
            surrogates[i],
            t=t,
            indicator=indicator,
            width_ind=width_ind,
            stride_ind=stride_ind,
            min_segment=min_segment,
        )
        a_s, b_s, c_s, d_s = res_s["fitparams"]
        metrics[i] = float(abs(b_s - d_s))
    pval = float(np.mean(metrics >= metric_orig))
    result["slope_change_metric"] = metric_orig
    result["pvalue"] = pval
    result["significant"] = pval < p
    result["surrogate_metrics"] = metrics
    return result


