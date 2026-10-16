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
    DATA_DIR,
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
    PERCOLATION_THRESHOLDS,
    DEFAULT_THRESHOLD,
    SPATIAL_CUTOFF_MM,
    EPOCHS,
)
from src.network_analyzer import compute_percolation_metrics, binarize_adjacency
from src.spatial_analysis import (
    load_distance_matrix,
    compute_contact_overlap,
    compute_spatial_range_dynamics,
    partition_short_long_range,
)


def main():
    print(f"[START] Act I - Macroscopic Percolation & Spatial Analysis ({TARGET_RECORDING_ID})")

    # 1. Load signed dynamic connectivity tensor from Step 02
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_connectivity.npz")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_compute_connectivity.py first.")

    data = np.load(conn_path)
    W_tensor = data["W"]
    time_centers = data["time"]
    n_windows, n_nodes, _ = W_tensor.shape

    # =========================================================================
    # PART A: PERCOLATION PHASE TRANSITION (Giant Component & Susceptibility)
    # =========================================================================
    print("[INFO] Computing percolation curves across multiple thresholds...")
    giant_comp, chi, _ = compute_percolation_metrics(W_tensor, PERCOLATION_THRESHOLDS)

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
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
    print(f"[INFO] Saved percolation transition plot to {out_perc}")
    plt.show()

    # =========================================================================
    # PART B: SPATIAL CONSTRAINTS (Short-Range vs. Long-Range Recruitment)
    # =========================================================================
    coord_file = os.path.join(DATA_DIR, "dummy_coordinates.csv")
    if not os.path.exists(coord_file):
        print(f"[WARNING] Coordinate file not found at {coord_file}. Skipping spatial analysis.")
        return

    print(f"[INFO] Loading 3D coordinates from {coord_file}...")
    D = load_distance_matrix(coord_file, expected_n_nodes=n_nodes)

    # Compute continuous spatial range dynamics
    spatial_dyn = compute_spatial_range_dynamics(
        W_tensor, D, distance_cutoff_mm=SPATIAL_CUTOFF_MM, pos_threshold=DEFAULT_THRESHOLD
    )

    # Compute epoch-averaged matrices for robust Baseline vs. Ictal comparison
    mask_base = (time_centers >= EPOCHS["baseline"][0]) & (time_centers <= EPOCHS["baseline"][1])
    mask_ictal = (time_centers >= EPOCHS["ictal"][0]) & (time_centers <= EPOCHS["ictal"][1])

    W_base_mean = np.mean(W_tensor[mask_base], axis=0)
    W_ictal_mean = np.mean(W_tensor[mask_ictal], axis=0)

    A_base = binarize_adjacency(W_base_mean, threshold=DEFAULT_THRESHOLD, mode="positive")
    A_ictal = binarize_adjacency(W_ictal_mean, threshold=DEFAULT_THRESHOLD, mode="positive")

    overlap_base = compute_contact_overlap(A_base, D, distance_cutoff_mm=SPATIAL_CUTOFF_MM)
    overlap_ictal = compute_contact_overlap(A_ictal, D, distance_cutoff_mm=SPATIAL_CUTOFF_MM)

    print("\n" + "=" * 72)
    print(f" EPOCH-AVERAGED SPATIAL OVERLAP (Cutoff = {SPATIAL_CUTOFF_MM} mm, Threshold = {DEFAULT_THRESHOLD})")
    print("=" * 72)
    print(
        f"Baseline Epoch {EPOCHS['baseline']}s | Active Links: {overlap_base['total_active_links']:5d} | "
        f"Short-Range Fraction: {overlap_base['fraction_short_range']*100:5.1f}% | Jaccard: {overlap_base['jaccard_overlap']:.4f}"
    )
    print(
        f"Ictal Epoch    {EPOCHS['ictal']}s | Active Links: {overlap_ictal['total_active_links']:5d} | "
        f"Short-Range Fraction: {overlap_ictal['fraction_short_range']*100:5.1f}% | Jaccard: {overlap_ictal['jaccard_overlap']:.4f}"
    )
    print("=" * 72 + "\n")

    part_base = partition_short_long_range(W_base_mean, D, distance_cutoff_mm=SPATIAL_CUTOFF_MM)
    part_ictal = partition_short_long_range(W_ictal_mean, D, distance_cutoff_mm=SPATIAL_CUTOFF_MM)

    # Plot Figure 03: Spatial Range Dynamics + Epoch-Averaged Scatterplots
    fig2 = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 2, height_ratios=[1, 1.15], hspace=0.35, wspace=0.22)

    # Top Panel: Temporal Evolution of Short-Range vs Long-Range Link Density
    ax_top = fig2.add_subplot(gs[0, :])
    ax_top.plot(
        time_centers,
        spatial_dyn["short_density"] * 100,
        color="#2b5c8f",
        lw=1.7,
        label=f"Short-Range Link Density ($D_{{ij}} \\leq {SPATIAL_CUTOFF_MM:.0f}$ mm)",
    )
    ax_top.plot(
        time_centers,
        spatial_dyn["long_density"] * 100,
        color="#d95f02",
        lw=1.7,
        label=f"Long-Range Link Density ($D_{{ij}} > {SPATIAL_CUTOFF_MM:.0f}$ mm)",
    )
    ax_top.axvline(0.0, color="red", linestyle="--", lw=2.0, label="Seizure Onset ($t = 0$)")
    ax_top.set_xlabel("Time from onset (seconds)", fontsize=10.5)
    ax_top.set_ylabel(f"Active Link Density ($W_{{ij}} \\geq {DEFAULT_THRESHOLD}$) [%]", fontsize=10.5)
    ax_top.set_title("Spatiotemporal Breakdown: Short-Range vs. Long-Range Functional Recruitment", fontsize=12.5, fontweight="bold")
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper left", ncol=3)

    # Bottom Left: Baseline Epoch Scatterplot
    ax_bl = fig2.add_subplot(gs[1, 0])
    ax_bl.scatter(part_base["distances_all"], part_base["weights_all"], alpha=0.12, s=5, color="#1f77b4", edgecolors="none")
    ax_bl.axvline(SPATIAL_CUTOFF_MM, color="black", linestyle="--", alpha=0.75, label=f"Cutoff ({SPATIAL_CUTOFF_MM:.0f} mm)")
    ax_bl.axhline(DEFAULT_THRESHOLD, color="red", linestyle=":", alpha=0.75, label=f"Threshold $\\theta={DEFAULT_THRESHOLD}$")
    ax_bl.axhline(0.0, color="gray", linestyle="-", lw=0.6, alpha=0.5)
    ax_bl.set_ylim(-0.6, 1.0)
    ax_bl.set_xlabel("Euclidean Distance $D_{ij}$ (mm)", fontsize=10.5)
    ax_bl.set_ylabel("Epoch-Mean Signed Correlation $\\langle W_{ij} \\rangle$", fontsize=10.5)
    ax_bl.set_title(
        f"Baseline Epoch {EPOCHS['baseline']} s\nMean Long-Range $W^{{(+)}} = {part_base['mean_pos_long']:.3f}$",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_bl.grid(True, linestyle="--", alpha=0.35)
    ax_bl.legend(loc="upper right", fontsize=9)

    # Bottom Right: Ictal Epoch Scatterplot
    ax_br = fig2.add_subplot(gs[1, 1], sharey=ax_bl)
    ax_br.scatter(part_ictal["distances_all"], part_ictal["weights_all"], alpha=0.12, s=5, color="#d62728", edgecolors="none")
    ax_br.axvline(SPATIAL_CUTOFF_MM, color="black", linestyle="--", alpha=0.75, label=f"Cutoff ({SPATIAL_CUTOFF_MM:.0f} mm)")
    ax_br.axhline(DEFAULT_THRESHOLD, color="red", linestyle=":", alpha=0.75, label=f"Threshold $\\theta={DEFAULT_THRESHOLD}$")
    ax_br.axhline(0.0, color="gray", linestyle="-", lw=0.6, alpha=0.5)
    ax_br.set_xlabel("Euclidean Distance $D_{ij}$ (mm)", fontsize=10.5)
    ax_br.set_title(
        f"Ictal Epoch {EPOCHS['ictal']} s\nMean Long-Range $W^{{(+)}} = {part_ictal['mean_pos_long']:.3f}$",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_br.grid(True, linestyle="--", alpha=0.35)
    ax_br.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out_spat = os.path.join(OUTPUTS_DIR, "03_macro_spatial_dynamics.png")
    plt.savefig(out_spat, dpi=300)
    print(f"[DONE] Saved spatial analysis figure to {out_spat}")
    plt.show()


if __name__ == "__main__":
    main()