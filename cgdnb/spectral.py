import numpy as np
import pandas as pd
from scipy.signal import welch

def compute_power_spectrum(series, fs=1.0, nperseg=None):
    """
    Compute the Power Spectral Density (PSD) of a time series using Welch's method.
    
    Parameters:
    -----------
    series : pd.Series or np.array
        Input time series.
    fs : float
        Sampling frequency (1/dt).
    nperseg : int
        Length of each segment for Welch's method. Defaults to len(series)//2.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns 'Frequency' and 'Power'.
    """
    if isinstance(series, pd.Series):
        x = series.values
    else:
        x = series
        
    # Remove NaN
    x = x[~np.isnan(x)]
    
    if nperseg is None:
        nperseg = min(len(x), 256)
        
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    
    return pd.DataFrame({'Frequency': freqs, 'Power': psd})

def compute_spectral_ews(series, window_size=50, fs=1.0):
    """
    Compute rolling spectral metrics (e.g. Low-frequency power ratio).
    """
    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    x = series.to_numpy(dtype=float)
    n = x.size

    if window_size < 4:
        raise ValueError("window_size must be >= 4")

    if n < window_size:
        return pd.DataFrame(index=series.index, columns=["low_freq_power_ratio", "spectral_centroid"], dtype=float)

    nyquist = 0.5 * float(fs)
    f_cut = 0.1 * nyquist

    low_ratio = np.full(n, np.nan, dtype=float)
    centroid = np.full(n, np.nan, dtype=float)

    for i in range(window_size - 1, n):
        w = x[i - window_size + 1 : i + 1]
        w = w[np.isfinite(w)]
        if w.size < 4:
            continue

        nperseg = min(w.size, 256)
        freqs, psd = welch(w, fs=fs, nperseg=nperseg)
        total = float(np.sum(psd))
        if not np.isfinite(total) or total <= 0:
            continue

        mask = freqs <= f_cut
        low = float(np.sum(psd[mask])) if np.any(mask) else np.nan
        low_ratio[i] = low / total if np.isfinite(low) else np.nan
        centroid[i] = float(np.sum(freqs * psd) / total)

    return pd.DataFrame(
        {"low_freq_power_ratio": low_ratio, "spectral_centroid": centroid},
        index=series.index,
    )
