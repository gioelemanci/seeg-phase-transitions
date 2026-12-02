import os
import sys
import numpy as np
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
    PERCOLATION_THRESHOLDS,
)
from src.network_analyzer import compute_percolation_metrics


def main():
    print(f"[START] Act I - Macroscopic Percolation ({TARGET_RECORDING_ID})")

    # 1. Load signed dynamic connectivity tensor from Step 02
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_connectivity.npz")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_compute_connectivity.py first.")

    data = np.load(conn_path)
    W_tensor = data["W"]
    time_centers = data["time"]

    # 2. Percolation phase transition (Giant Component & Susceptibility)
    print("[INFO] Computing percolation curves across multiple thresholds...")
    giant_comp, chi, _ = compute_percolation_metrics(W_tensor, PERCOLATION_THRESHOLDS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    for th, col in zip(PERCOLATION_THRESHOLDS, colors):
        ax1.plot(time_centers, giant_comp[th], label=f"Threshold $\\theta = {th:.2f}$", color=col, lw=1.7)
        ax2.plot(time_centers, chi[th], label=f"$\\chi(t)$ at $\\theta = {th:.2f}$", color=col, lw=1.5)

    ax1.axvline(0.0, color="red", linestyle="--", lw=2.0, label="Seizure Onset ($t = 0$)")
    ax1.set_ylabel("Giant Component $S(t) = N_{GCC}/N$", fontsize=11)
    ax1.set_title("Macroscopic Percolation Transition: Emergence of the Giant Component", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left")

    ax2.axvline(0.0, color="red", linestyle="--", lw=2.0, label="Seizure Onset ($t = 0$)")
    ax2.set_xlabel("Time from onset (seconds)", fontsize=11)
    ax2.set_ylabel("Degree Variance $\\chi(t) = \\mathrm{Var}(k)$", fontsize=11)
    ax2.set_title("Topological Susceptibility Across the Critical Transition", fontsize=13, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_perc = os.path.join(OUTPUTS_DIR, "02_macro_percolation_transition.png")
    plt.savefig(out_perc, dpi=300)
    print(f"[DONE] Saved percolation transition plot to {out_perc}")
    plt.show()


if __name__ == "__main__":
    main()