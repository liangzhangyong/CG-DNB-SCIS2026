import pandas as pd
import numpy as np
import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure cgdnb is in path if running from examples/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cgdnb.data import simulate_may_model
from cgdnb.preprocess import detrend_gaussian
from cgdnb.ews import compute_rolling_ews, kendall_tau_test
from cgdnb.viz import plot_timeseries_ews

def main():
    np.random.seed(123)
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper", "output"))
    os.makedirs(out_dir, exist_ok=True)

    print("Simulating May model approaching tipping point...")
    # Simulate data
    # Harvesting rate 'h' increases from 1.0 to 2.7 (critical point around 2.6)
    sim_data = simulate_may_model(
        r=1.0, k=10.0, h=1.0, s=1.0, sigma=0.05,
        dt=0.1, t_max=1000, x0=1.0,
        bifurcation_param='h', param_range=(1.0, 2.7)
    )
    
    # Extract state variable
    state = sim_data['state']
    time = sim_data['time']
    
    print("Detrending time series...")
    # Detrend using Gaussian smoothing
    residuals = detrend_gaussian(state, window_size=50)
    
    print("Computing Early Warning Signals (EWS)...")
    # Compute rolling window EWS
    # Window size should be roughly 10-50% of the time series length, or enough to capture short-term dynamics
    # Here we use window=500 points (out of 10000)
    ews_df = compute_rolling_ews(
        residuals, 
        window_size=500, 
        metrics=['var', 'ac1', 'skew']
    )
    
    # Test for trend significance using Kendall's Tau
    print("\n--- Trend Analysis (Kendall's Tau) ---")
    for metric in ['variance', 'ac1', 'skewness']:
        if metric in ews_df.columns:
            tau, p_val = kendall_tau_test(ews_df[metric])
            trend = "Increasing" if tau > 0 else "Decreasing"
            sig = "*" if p_val < 0.05 else ""
            print(f"{metric}: Tau={tau:.3f}, p={p_val:.3e} ({trend}{sig})")
            
    print("\nPlotting results...")
    # Plotting
    # We want to plot the original state, and the computed EWS
    # Align indices for plotting
    plot_data = pd.DataFrame({'state': state.values}, index=time)
    ews_plot_df = ews_df.set_index(time)
    
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    
    # 1. State trajectory
    axes[0].plot(time, state, 'k-', label='System State')
    axes[0].set_ylabel('Biomass (x)')
    axes[0].set_title('May Model Simulation (Harvesting Rate Increasing)')
    axes[0].legend()
    
    # 2. Variance
    axes[1].plot(time, ews_plot_df['variance'], 'r-', label='Variance')
    axes[1].set_ylabel('Variance')
    axes[1].legend()
    
    # 3. Autocorrelation
    axes[2].plot(time, ews_plot_df['ac1'], 'b-', label='Lag-1 Autocorrelation')
    axes[2].set_ylabel('AC(1)')
    axes[2].legend()
    
    # 4. Skewness
    axes[3].plot(time, ews_plot_df['skewness'], 'g-', label='Skewness')
    axes[3].set_ylabel('Skewness')
    axes[3].set_xlabel('Time')
    axes[3].legend()
    
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "fig_example_timeseries.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    sim_data.to_csv(os.path.join(out_dir, "example_timeseries_may_simulation.csv"), index=False)
    ews_df.to_csv(os.path.join(out_dir, "example_timeseries_may_ews.csv"), index=False)
    print(f"Wrote outputs to: {out_dir}")
    print("Done.")

if __name__ == "__main__":
    main()
