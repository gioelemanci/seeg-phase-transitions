import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
    DEFAULT_THRESHOLD,
    SNAPSHOT_TIMES,
)
from src.community_metrics import dynamic_community_analysis, plot_network_communities


def main():
    print(f"[START] Act II - Mesoscopic Community Dynamics ({TARGET_RECORDING_ID})")

    # 1. Load signed dynamic connectivity tensor from Step 02
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_connectivity.npz")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_compute_connectivity.py first.")

    data = np.load(conn_path)
    W_tensor = data["W"]
    time_centers = data["time"]

    # 2. Compute dynamic community structure via Louvain algorithm (positive cooperative links)
    print(f"[INFO] Computing Newman Modularity Q(t) and community counts (theta = {DEFAULT_THRESHOLD})...")
    modularity_series, num_communities_series = dynamic_community_analysis(
        W_tensor, threshold=DEFAULT_THRESHOLD
    )

    # =========================================================================
    # PART A: MODULARITY AND COMMUNITY COUNT DYNAMICS
    # =========================================================================
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1.plot(
        time_centers,
        modularity_series,
        color="#7570b3",
        lw=1.8,
        label=f"Newman Modularity $Q(t)$ ($\\theta = {DEFAULT_THRESHOLD}$)",
    )
    ax1.axvline(0.0, color="red", linestyle="--", lw=2.0, label="Seizure Onset ($t = 0$)")
    ax1.set_ylabel("Modularity $Q(t)$", fontsize=11)
    ax1.set_title("Mesoscopic Segregation: Collapse of Newman Modularity at Onset", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left")

    ax2.plot(
        time_centers,
        num_communities_series,
        color="#1b9e77",
        lw=1.6,
        label="Number of Detected Communities",
    )
    ax2.axvline(0.0, color="red", linestyle="--", lw=2.0)
    ax2.set_xlabel("Time from onset (seconds)", fontsize=11)
    ax2.set_ylabel("Number of Clusters", fontsize=11)
    ax2.set_title("Fragmentation to Integration: Evolution of Community Count", fontsize=13, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_mod = os.path.join(OUTPUTS_DIR, "03_meso_modularity_collapse.png")
    plt.savefig(out_mod, dpi=300)
    print(f"[INFO] Saved modularity dynamics plot to {out_mod}")
    plt.show()

    # =========================================================================
    # PART B: TOPOLOGICAL KAMADA-KAWAI SNAPSHOTS (Pre-ictal vs. Onset vs. Ictal)
    # =========================================================================
    print("[INFO] Generating topological Kamada-Kawai layout snapshots...")

    idx_pre = int(np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"])))
    idx_onset = int(np.where(time_centers >= SNAPSHOT_TIMES["onset"])[0][0])
    idx_ict = int(np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["ictal"])))

    fig2, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig2.suptitle(
        f"Topological Network Reorganization Across Seizure Stages (Kamada-Kawai Layout, $\\theta={DEFAULT_THRESHOLD}$)",
        fontsize=16,
        fontweight="bold",
    )

    snapshots_info = [
        (idx_pre, axes[0], "Pre-ictal Phase: Highly Segregated"),
        (idx_onset, axes[1], "Seizure Onset: Critical Transition Phase"),
        (idx_ict, axes[2], "Ictal Phase: Giant Component Dominance"),
    ]

    for idx, ax_target, title_suffix in snapshots_info:
        t_val = time_centers[idx]
        print(f"[INFO] Plotting snapshot for {title_suffix} at t = {t_val:.1f} s")
        plot_network_communities(
            W=W_tensor[idx],
            time_sec=t_val,
            threshold=DEFAULT_THRESHOLD,
            ax=ax_target,
            title_suffix=title_suffix,
        )

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_top = os.path.join(OUTPUTS_DIR, "04_meso_community_topology_snapshots.png")
    plt.savefig(out_top, dpi=300, bbox_inches="tight")
    print(f"[DONE] Saved topological snapshot figure to {out_top}")
    plt.show()


if __name__ == "__main__":
    main()