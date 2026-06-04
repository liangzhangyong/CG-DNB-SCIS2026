import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

def detrend_gaussian(
    series, 
    window_size=50, 
    sigma=None
):
    """
    Detrend a time series using Gaussian smoothing.
    
    Parameters:
    -----------
    series : pd.Series or np.array
        The input time series.
    window_size : int
        The width of the smoothing window (used to approximate sigma).
        If sigma is provided, window_size is ignored for sigma calculation.
    sigma : float
        Standard deviation for Gaussian kernel. If None, derived from window_size.
        
    Returns:
    --------
    pd.Series
        The detrended residuals (original - trend).
    """
    if isinstance(series, pd.Series):
        values = series.values
        index = series.index
    else:
        values = series
        index = None
        
    if sigma is None:
        # Standard deviation for Gaussian kernel
        # Rule of thumb: window ~ 6*sigma cover >99% of kernel
        sigma = window_size / 6.0
        
    trend = gaussian_filter1d(values, sigma=sigma, mode='reflect')
    residuals = values - trend
    
    if index is not None:
        return pd.Series(residuals, index=index, name='residuals')
    else:
        return residuals

def smooth_series(series, window_size=10):
    """
    Simple moving average smoothing.
    """
    if isinstance(series, pd.Series):
        return series.rolling(window=window_size, center=True).mean()
    else:
        return pd.Series(series).rolling(window=window_size, center=True).mean().values
