import os
import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    DEFAULT_THRESHOLD,
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
)
from src.community_metrics import dynamic_community_analysis


def main():
    conn_path = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    if not os.path.exists(conn_path):
        raise FileNotFoundError(
            f"Missing {conn_path}. Run 02_run_percolation.py first."
        )

    data_conn = np.load(conn_path)
    W_tensor = data_conn["W"]
    time_centers = data_conn["time"]

    print(
        f"[INFO] Computing community structure & modularity across {len(time_centers)} windows (theta={DEFAULT_THRESHOLD})..."
    )
    modularity_series, num_communities_series = dynamic_community_analysis(
        W_tensor, threshold=DEFAULT_THRESHOLD
    )

    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    # Panel 1: Newman Modularity Q(t)
    ax1.plot(
        time_centers,
        modularity_series,
        color="#7570b3",
        lw=1.8,
        label="Newman Modularity $Q(t)$",
    )
    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax1.set_ylabel("Modularity $Q$")
    ax1.set_title(
        f"Dynamic Community Structure Across Seizure ($\\theta = {DEFAULT_THRESHOLD}$)"
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel 2: Number of distinct communities
    ax2.plot(
        time_centers,
        num_communities_series,
        color="#1b9e77",
        lw=1.5,
        label="Number of Communities",
    )
    ax2.axvline(0, color="red", linestyle="--", lw=2)
    ax2.set_xlabel("Time from onset (seconds)")
    ax2.set_ylabel("Number of Clusters")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "community_modularity.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] Community plot saved to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()