import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ALIAS_TO_CANONICAL = {
    'var': 'variance', 'variance': 'variance',
    'std': 'std',
    'cv': 'cv',
    'ac1': 'ac1',
    'ar1': 'ar1', 'phi': 'ar1',
    'rr': 'return_rate', 'return_rate': 'return_rate',
    'skew': 'skewness', 'skewness': 'skewness',
    'kurt': 'kurtosis', 'kurtosis': 'kurtosis',
}

def plot_timeseries_ews(
    data,
    ews_results,
    metric_cols=['variance', 'ac1'],
    title="Early Warning Signals",
    figsize=(10, 8)
):
    """
    Plot time series and its Early Warning Signals (EWS).
    
    Parameters:
    -----------
    data : pd.DataFrame or pd.Series
        The original time series (e.g., 'state').
        If DataFrame, assume 'time' is index or 'time' column.
    ews_results : pd.DataFrame
        The output of compute_rolling_ews().
    metric_cols : list
        Which EWS columns to plot (e.g., ['variance', 'ac1', 'skewness']).
        Accepts short names (e.g., 'var') which are mapped to canonical names.
    title : str
        Figure title.
    figsize : tuple
        Figure size.
        
    Returns:
    --------
    fig, axes
        The matplotlib figure and axes objects.
    """
    # Normalize metric_cols
    if metric_cols is None:
        metric_cols = []
    metric_cols = [ALIAS_TO_CANONICAL.get(m, m) for m in metric_cols]
    # Remove duplicates
    metric_cols = list(dict.fromkeys(metric_cols))
    
    n_plots = 1 + len(metric_cols)
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)
    
    # Plot original time series
    ax0 = axes[0]
    if isinstance(data, pd.DataFrame):
        if 'state' in data.columns:
            data['state'].plot(ax=ax0, label='System State', color='black')
        else:
            data.iloc[:, 0].plot(ax=ax0, label='State', color='black')
    else:
        data.plot(ax=ax0, label='State', color='black')
        
    ax0.set_ylabel("State Variable")
    ax0.set_title(title)
    ax0.legend()
    
    # Plot each EWS metric
    for i, metric in enumerate(metric_cols):
        ax = axes[i+1]
        if metric in ews_results.columns:
            ews_results[metric].plot(ax=ax, color='red', label=metric.upper())
            
            # Check for Kendall trend if available?
            # tau, p = kendall_tau(ews_results[metric])
            # ax.text(0.05, 0.9, f"Kendall Tau: {tau:.2f}", transform=ax.transAxes)
            
            ax.set_ylabel(metric.upper())
            ax.legend()
        else:
            ax.text(0.5, 0.5, f"Metric '{metric}' not found", ha='center')
            
    plt.tight_layout()
    return fig, axes
