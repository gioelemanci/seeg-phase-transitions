import os
import numpy as np
import matplotlib.pyplot as plt
from src.config import OUTPUTS_DIR, TARGET_RECORDING_ID, PERCOLATION_THRESHOLDS
from src.network_analyzer import compute_percolation_metrics

def main():
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_run_percolation.py first.")

    data = np.load(conn_path)
    W = data["W"]
    time_centers = data["time"]

    thresholds = PERCOLATION_THRESHOLDS
    giant_comp, chi, mean_k = compute_percolation_metrics(W, thresholds)

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    # Subplot 1: Order Parameter S(t) across thresholds
    for th, col in zip(thresholds, colors):
        ax1.plot(time_centers, giant_comp[th], label=f"Threshold $\\theta = {th}$", color=col, lw=1.6)
    
    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax1.set_ylabel("Giant Component Size $S(t) = N_{giant}/N$")
    ax1.set_title("Percolation Transition: Emergence of the Giant Connected Component")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Subplot 2: Susceptibility / Degree fluctuations
    for th, col in zip(thresholds, colors):
        ax2.plot(time_centers, chi[th], label=f"$\\chi(t)$ at $\\theta = {th}$", color=col, lw=1.4)
    
    ax2.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax2.set_xlabel("Time from onset (seconds)")
    ax2.set_ylabel("Degree Fluctuations $\\chi(t) = \\mathrm{Var}(k)$")
    ax2.set_title("Topological Susceptibility across Critical Window")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "percolation_transition_curves.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] Saved percolation plot to {out_fig}")
    plt.show()

if __name__ == "__main__":
    main()