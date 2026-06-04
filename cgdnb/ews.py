import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

ALIAS_TO_CANONICAL = {
    "var": "variance",
    "variance": "variance",
    "std": "std",
    "sd": "std",
    "cv": "cv",
    "ac1": "ac1",
    "acf1": "ac1",
    "ar1": "ar1",
    "phi": "ar1",
    "rr": "return_rate",
    "return_rate": "return_rate",
    "returnrate": "return_rate",
    "skew": "skewness",
    "skewness": "skewness",
    "sk": "skewness",
    "kurt": "kurtosis",
    "kurtosis": "kurtosis",
    "densratio": "densratio",
}


def _to_series(timeseries):
    if isinstance(timeseries, pd.Series):
        return timeseries.astype(float)
    if isinstance(timeseries, pd.DataFrame):
        if timeseries.shape[1] == 1:
            s = timeseries.iloc[:, 0]
            return pd.Series(s.to_numpy(dtype=float), index=s.index)
        t = timeseries.iloc[:, 0].to_numpy(dtype=float)
        y = timeseries.iloc[:, 1].to_numpy(dtype=float)
        return pd.Series(y, index=t)
    arr = np.asarray(timeseries)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        t = arr[:, 0].astype(float)
        y = arr[:, 1].astype(float)
        return pd.Series(y, index=t)
    return pd.Series(np.asarray(timeseries, dtype=float))


def compute_rolling_ews(
    series,
    window_size=50,
    detrend=False,
    metrics=['var', 'ac1', 'skew'],
    dt=None
):
    """
    Compute rolling window Early Warning Signals (EWS) for a time series.
    
    Parameters:
    -----------
    series : pd.Series or np.array
        The input time series.
    window_size : int
        The size of the rolling window (in number of points).
    detrend : bool
        Whether to detrend the series using Gaussian smoothing before EWS.
        Default False (assumes input is already residuals).
    metrics : list of str
        The metrics to compute. Options: 'var'/'variance', 'ac1', 'skew'/'skewness', 'kurt'/'kurtosis'.
        Additional options: 'ar1'/'phi', 'return_rate'/'rr', 'cv'.
        Short names are mapped to canonical names (e.g., 'var' -> 'variance').
    dt : float or None
        Sampling interval used to convert AR(1) coefficient to a continuous-time return rate via -log(phi)/dt.
        If None, uses median spacing of a numeric index when possible, otherwise defaults to 1.0.
        
    Returns:
    --------
    pd.DataFrame
        A DataFrame where each column is an EWS metric (using canonical names), indexed by time/steps.
        Canonical names: 'variance', 'std', 'cv', 'ac1', 'ar1', 'return_rate', 'skewness', 'kurtosis'.
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)
        
    if detrend:
        from .preprocess import detrend_gaussian

        residuals = detrend_gaussian(series, window_size=window_size)
    else:
        residuals = series
        
    results = {}
    
    # Pre-calculate rolling object
    # min_periods=window_size ensures we only get results for full windows
    # center=False (standard practice for "current moment EWS", looking back)
    rolling = residuals.rolling(window=window_size, min_periods=window_size, center=False)
    
    # Normalize metrics to canonical names
    metrics_norm = {ALIAS_TO_CANONICAL.get(m, m) for m in metrics}
    
    if "variance" in metrics_norm:
        results["variance"] = rolling.var()
        
    if "std" in metrics_norm:
        results["std"] = rolling.std()

    if "cv" in metrics_norm:
        roll_mean = rolling.mean()
        roll_std = rolling.std()
        results["cv"] = roll_std / roll_mean.replace(0, np.nan)
        
    if "ac1" in metrics_norm:
        # Autocorrelation lag-1
        # Custom apply function is slow for large datasets, but flexible
        def rolling_ac1(x):
            if len(x) < 2: return np.nan
            # simple lag-1 corr
            # np.corrcoef returns [[1, rho], [rho, 1]]
            return np.corrcoef(x[:-1], x[1:])[0, 1]
            
        # Optimization: Use shift and rolling corr if possible?
        # Rolling correlation between series and series.shift(1)
        # This is much faster than apply
        lagged = residuals.shift(1)
        results["ac1"] = residuals.rolling(window=window_size).corr(lagged)

    if "ar1" in metrics_norm or "return_rate" in metrics_norm:
        lagged = residuals.shift(1)
        cov = residuals.rolling(window=window_size, min_periods=window_size).cov(lagged)
        var_lag = lagged.rolling(window=window_size, min_periods=window_size).var()
        phi = cov / var_lag
        results["ar1"] = phi

        if "return_rate" in metrics_norm:
            if dt is None:
                try:
                    idx = pd.Index(series.index)
                    idx_vals = idx.to_numpy(dtype=float)
                    diffs = np.diff(idx_vals)
                    diffs = diffs[np.isfinite(diffs)]
                    dt_val = float(np.median(diffs)) if diffs.size > 0 else 1.0
                except Exception:
                    dt_val = 1.0
            else:
                dt_val = float(dt)

            phi_clip = phi.clip(lower=1e-9, upper=1 - 1e-12)
            results["return_rate"] = -np.log(phi_clip) / dt_val

    if "skewness" in metrics_norm:
        results["skewness"] = rolling.skew()

    if "kurtosis" in metrics_norm:
        results["kurtosis"] = rolling.kurt()

    return pd.DataFrame(results, index=series.index).replace([np.inf, -np.inf], np.nan)


def kendall_tau_test(ews_series):
    """
    Compute Kendall's Tau rank correlation coefficient to test for increasing trend.
    
    Parameters:
    -----------
    ews_series : pd.Series or np.array
        The EWS metric time series (e.g., variance over time).
        
    Returns:
    --------
    float, float
        Tau statistic, p-value
    """
    from scipy.stats import kendalltau

    # Remove NaNs
    clean_series = pd.Series(ews_series).dropna()
    time_index = np.arange(len(clean_series))

    tau, p_value = kendalltau(time_index, clean_series)
    return tau, p_value


def generic_ews(
    timeseries,
    winsize=50,
    detrending="no",
    logtransform=False,
):
    """
    Generic Early Warning Signals in the spirit of earlywarnings-R::generic_ews.
    """
    series = _to_series(timeseries)
    y = series.astype(float)
    if logtransform:
        y = np.log(y + 1.0)
    detrending = str(detrending).lower()
    if detrending == "no":
        residuals = y
    elif detrending == "gaussian":
        from .preprocess import detrend_gaussian

        window_points = max(5, int(np.floor(winsize * y.size / 100.0)))
        residuals = detrend_gaussian(y, window_size=window_points)
    elif detrending == "linear":
        t = np.arange(y.size, dtype=float)
        coeffs = np.polyfit(t, y.to_numpy(dtype=float), 1)
        trend = coeffs[0] * t + coeffs[1]
        residuals = pd.Series(y.to_numpy(dtype=float) - trend, index=y.index)
    elif detrending in ("first-diff", "first_diff"):
        residuals = y.diff().dropna()
    else:
        raise ValueError(f"Unsupported detrending option: {detrending}")
    n = int(residuals.size)
    if n < 5:
        raise ValueError("Time series too short after detrending for EWS computation")
    window_points = max(5, int(np.floor(winsize * n / 100.0)))
    metrics = [
        "variance",
        "ac1",
        "skewness",
        "kurtosis",
        "cv",
        "ar1",
        "return_rate",
    ]
    return compute_rolling_ews(
        residuals,
        window_size=window_points,
        detrend=False,
        metrics=metrics,
    )


def sensitivity_ews(
    timeseries,
    indicator="ar1",
    winsizerange=(25, 75),
    incrwinsize=25,
    detrending="no",
    logtransform=False,
):
    """
    Sensitivity analysis of EWS trends over different rolling-window sizes.
    """
    series = _to_series(timeseries)
    if isinstance(winsizerange, (list, tuple)) and len(winsizerange) == 2:
        w_start, w_end = float(winsizerange[0]), float(winsizerange[1])
    else:
        w_start = float(winsizerange)
        w_end = float(winsizerange)
    if incrwinsize <= 0:
        raise ValueError("incrwinsize must be positive")
    indicator_canon = ALIAS_TO_CANONICAL.get(indicator, indicator)
    wins = []
    taus = []
    ps = []
    w = w_start
    while w <= w_end + 1e-9:
        ews_df = generic_ews(
            series,
            winsize=w,
            detrending=detrending,
            logtransform=logtransform,
        )
        if indicator_canon not in ews_df.columns:
            raise ValueError(
                f"Indicator {indicator} (canonical {indicator_canon}) not available"
            )
        tau, p = kendall_tau_test(ews_df[indicator_canon])
        wins.append(float(w))
        taus.append(float(tau))
        ps.append(float(p))
        w += float(incrwinsize)
    return pd.DataFrame({"winsize": wins, "tau": taus, "p": ps})


def surrogates_ews(
    timeseries,
    indicator="ar1",
    winsize=50,
    detrending="no",
    boots=100,
    logtransform=False,
    interpolate=False,
):
    from scipy.stats import kendalltau

    try:
        import statsmodels.api as sm
    except Exception as exc:
        raise ImportError(
            "statsmodels is required for surrogates_ews (ARMA fitting)"
        ) from exc

    series = _to_series(timeseries)
    y = series.astype(float)
    if interpolate:
        t = series.index.to_numpy(dtype=float)
        t_uniform = np.linspace(t[0], t[-1], len(t))
        y = pd.Series(np.interp(t_uniform, t, y.to_numpy(dtype=float)), index=t_uniform)
    if logtransform:
        y = np.log(y + 1.0)
    detrending = str(detrending).lower()
    if detrending == "no":
        residuals = y
    elif detrending == "gaussian":
        from .preprocess import detrend_gaussian

        window_points = max(5, int(np.floor(winsize * y.size / 100.0)))
        residuals = detrend_gaussian(y, window_size=window_points)
    elif detrending == "linear":
        t = np.arange(y.size, dtype=float)
        coeffs = np.polyfit(t, y.to_numpy(dtype=float), 1)
        trend = coeffs[0] * t + coeffs[1]
        residuals = pd.Series(
            y.to_numpy(dtype=float) - trend,
            index=y.index,
        )
    elif detrending in ("first-diff", "first_diff"):
        residuals = y.diff().dropna()
    else:
        raise ValueError(f"Unsupported detrending option: {detrending}")
    x = residuals.to_numpy(dtype=float)
    n = int(x.size)
    if n < 10:
        raise ValueError("Time series too short for surrogates_ews")
    mw = max(5, int(np.floor(winsize * n / 100.0)))
    omw = n - mw + 1
    if omw <= 0:
        raise ValueError("winsize too large for surrogates_ews")
    nMR = np.empty((mw, omw), dtype=float)
    for i in range(omw):
        nMR[:, i] = x[i : i + mw]

    def _indicator_from_windows(mat, name):
        name = str(name)
        if name == "ar1":
            vals = []
            for j in range(mat.shape[1]):
                w = mat[:, j]
                if w.size < 2:
                    vals.append(np.nan)
                    continue
                num = np.dot(w[1:] - w[:-1].mean(), w[:-1] - w[:-1].mean())
                den = np.dot(w[:-1] - w[:-1].mean(), w[:-1] - w[:-1].mean())
                vals.append(num / den if den > 0 else np.nan)
            return np.asarray(vals, dtype=float)
        if name == "sd":
            return np.std(mat, axis=0, ddof=1)
        if name == "sk":
            return skew(mat, axis=0, bias=False)
        if name == "kurt":
            return kurtosis(mat, axis=0, fisher=False, bias=False)
        if name == "acf1":
            vals = []
            for j in range(mat.shape[1]):
                w = mat[:, j]
                if w.size < 2:
                    vals.append(np.nan)
                    continue
                vals.append(np.corrcoef(w[:-1], w[1:])[0, 1])
            return np.asarray(vals, dtype=float)
        if name == "returnrate":
            ac = _indicator_from_windows(mat, "acf1")
            return 1.0 - ac
        if name == "cv":
            sd = np.std(mat, axis=0, ddof=1)
            mean = np.mean(mat, axis=0)
            mean[mean == 0] = np.nan
            return sd / mean
        if name == "densratio":
            from scipy.signal import periodogram

            vals = []
            for j in range(mat.shape[1]):
                w = mat[:, j]
                if not np.any(np.isfinite(w)):
                    vals.append(np.nan)
                    continue
                f, pxx = periodogram(w, scaling="density")
                if pxx.size < 2:
                    vals.append(np.nan)
                    continue
                split = max(1, int(0.1 * pxx.size))
                low = np.mean(pxx[:split])
                high = np.mean(pxx[split:])
                vals.append(low / high if high > 0 else np.nan)
            return np.asarray(vals, dtype=float)
        raise ValueError(f"Unsupported indicator for surrogates_ews: {name}")

    indic = _indicator_from_windows(nMR, indicator)
    timevec = np.arange(1, indic.size + 1, dtype=float)
    kt = kendalltau(timevec, indic)
    Ktauestindorig = float(kt.statistic)
    Ktaupindorig = float(kt.pvalue)

    best_aic = np.inf
    best_order = None
    for p in range(1, 5):
        for q in range(0, 5):
            try:
                model = sm.tsa.ARIMA(x, order=(p, 0, q))
                fit = model.fit()
            except Exception:
                continue
            if fit.aic < best_aic:
                best_aic = fit.aic
                best_order = (p, 0, q)
    if best_order is None:
        raise RuntimeError("ARIMA fitting failed for all candidate orders")
    arma_fit = sm.tsa.ARIMA(x, order=best_order).fit()

    Ktauestind = np.empty(boots, dtype=float)
    Ktaupind = np.empty(boots, dtype=float)
    for j in range(boots):
        sim = arma_fit.simulate(nsimulations=n)
        nMR1 = np.empty((mw, omw), dtype=float)
        for i in range(omw):
            nMR1[:, i] = sim[i : i + mw]
        indic_surr = _indicator_from_windows(nMR1, indicator)
        kt_s = kendalltau(timevec, indic_surr)
        Ktauestind[j] = float(kt_s.statistic)
        Ktaupind[j] = float(kt_s.pvalue)

    q = np.sort(Ktauestind[np.isfinite(Ktauestind)])
    if q.size == 0:
        p = np.nan
    else:
        pos = np.max(np.where(Ktauestindorig > q)) + 1 if np.any(
            Ktauestindorig > q
        ) else 0
        p = (boots + 1 - pos) / boots if pos > 0 else 1.0
    return pd.DataFrame(
        {
            "Kendall tau estimate original": [Ktauestindorig],
            "Kendall tau p-value original": [Ktaupindorig],
            "Kendall tau estimate surrogates": [np.mean(Ktauestind)],
            "Kendall tau p-value surrogates": [np.mean(Ktaupind)],
            "significance p": [p],
        }
    )


def qda_ews(
    timeseries,
    param=None,
    winsize=50,
    detrending="no",
    boots=100,
    logtransform=False,
):
    from .noise import estimate_energy_landscape_2d

    series = _to_series(timeseries)
    ews = generic_ews(
        series,
        winsize=winsize,
        detrending=detrending,
        logtransform=logtransform,
    )
    sur_ar1 = surrogates_ews(
        series,
        indicator="ar1",
        winsize=winsize,
        detrending=detrending,
        boots=boots,
        logtransform=logtransform,
    )
    sur_sd = surrogates_ews(
        series,
        indicator="sd",
        winsize=winsize,
        detrending=detrending,
        boots=boots,
        logtransform=logtransform,
    )
    y = series.to_numpy(dtype=float)
    if param is None:
        param_vals = np.arange(y.size, dtype=float)
    else:
        param_vals = np.asarray(param, dtype=float)
        if param_vals.shape[0] != y.size:
            raise ValueError("param must have the same length as timeseries")
    pot = estimate_energy_landscape_2d(param_vals, y)
    return {
        "indicators": ews,
        "trends_ar1": sur_ar1,
        "trends_sd": sur_sd,
        "potential": pot,
    }
