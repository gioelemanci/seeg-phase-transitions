import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Adjust path to import src modules cleanly
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import DATA_DIR, OUTPUTS_DIR, TARGET_RECORDING_ID, DEFAULT_THRESHOLD
from src.spatial_analysis import (
    load_distance_matrix,
    compute_contact_overlap,
    partition_short_long_range,
)


def main():
    print(f"[START] Spatial Network Analysis for {TARGET_RECORDING_ID}")

    # 1. Load dynamic functional connectivity tensor
    conn_file = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz")
    if not os.path.exists(conn_file):
        raise FileNotFoundError(f"Connectivity tensor not found: {conn_file}. Run pipeline script 02 first.")

    conn_data = np.load(conn_file, allow_pickle=True)
    W_tensor = conn_data["W"]          # Shape: (n_windows, n_nodes, n_nodes)
    time_windows = conn_data["time"]   # Window center times relative to onset (t=0)
    n_windows, n_nodes, _ = W_tensor.shape

    # 2. Load coordinates & compute distance matrix
    coord_file = os.path.join(DATA_DIR, "dummy_coordinates.csv")
    if not os.path.exists(coord_file):
        raise FileNotFoundError(f"Coordinates file missing at: {coord_file}")

    D = load_distance_matrix(coord_file, expected_n_nodes=n_nodes)
    print(f"[INFO] Loaded {n_nodes} nodes. Max physical distance: {np.max(D):.1f} mm")

    # 3. Select Representative Epochs: Pre-Ictal (e.g., t = -60s) vs Ictal (e.g., t = +20s)
    pre_idx = np.argmin(np.abs(time_windows - (-60.0)))
    ictal_idx = np.argmin(np.abs(time_windows - (20.0)))

    W_pre = W_tensor[pre_idx]
    W_ictal = W_tensor[ictal_idx]
    t_pre = time_windows[pre_idx]
    t_ictal = time_windows[ictal_idx]

    # Binarize with typical correlation threshold (e.g., 0.65) for contact overlap
    corr_threshold = DEFAULT_THRESHOLD
    spatial_cutoff = 5.0  # mm (radius for short-range structural proximity)

    A_pre = (W_pre >= corr_threshold).astype(int)
    np.fill_diagonal(A_pre, 0)
    A_ictal = (W_ictal >= corr_threshold).astype(int)
    np.fill_diagonal(A_ictal, 0)

    # 4. Topological Contact Map Overlap
    overlap_pre = compute_contact_overlap(A_pre, D, distance_cutoff_mm=spatial_cutoff)
    overlap_ictal = compute_contact_overlap(A_ictal, D, distance_cutoff_mm=spatial_cutoff)

    print("\n" + "=" * 65)
    print(" TOPOLOGICAL OVERLAP: FUNCTIONAL EDGES vs SPATIAL PROXIMITY ")
    print("=" * 65)
    print(f"Pre-Ictal  (t = {t_pre:5.1f}s) | Active Links: {overlap_pre['total_active_links']:5d} | "
          f"Short-Range Fraction: {overlap_pre['fraction_short_range']*100:5.1f}% | Jaccard: {overlap_pre['jaccard_overlap']:.4f}")
    print(f"Ictal      (t = {t_ictal:5.1f}s) | Active Links: {overlap_ictal['total_active_links']:5d} | "
          f"Short-Range Fraction: {overlap_ictal['fraction_short_range']*100:5.1f}% | Jaccard: {overlap_ictal['jaccard_overlap']:.4f}")
    print("=" * 65 + "\n")

    # 5. Partition and Diagnostic Scatterplot: Distance vs Correlation
    part_pre = partition_short_long_range(W_pre, D, distance_cutoff_mm=spatial_cutoff)
    part_ictal = partition_short_long_range(W_ictal, D, distance_cutoff_mm=spatial_cutoff)

    triu_idx = np.triu_indices(n_nodes, k=1)
    dist_all = D[triu_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # Pre-ictal scatter
    axes[0].scatter(dist_all, W_pre[triu_idx], alpha=0.15, s=6, color="#1f77b4", edgecolors="none")
    axes[0].axvline(spatial_cutoff, color="black", linestyle="--", alpha=0.7, label=f"Cut-off ({spatial_cutoff:.0f} mm)")
    axes[0].axhline(corr_threshold, color="red", linestyle=":", alpha=0.7, label=f"Threshold $\\theta={corr_threshold}$")
    axes[0].set_title(f"Pre-Ictal Phase (t = {t_pre:.1f} s)\nMean Long-Range $W$: {part_pre['mean_weight_long']:.3f}")
    axes[0].set_xlabel("Euclidean Distance $D_{ij}$ (mm)")
    axes[0].set_ylabel("Pearson Correlation $W_{ij}$")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper right")

    # Ictal scatter
    axes[1].scatter(dist_all, W_ictal[triu_idx], alpha=0.15, s=6, color="#d62728", edgecolors="none")
    axes[1].axvline(spatial_cutoff, color="black", linestyle="--", alpha=0.7, label=f"Cut-off ({spatial_cutoff:.0f} mm)")
    axes[1].axhline(corr_threshold, color="red", linestyle=":", alpha=0.7, label=f"Threshold $\\theta={corr_threshold}$")
    axes[1].set_title(f"Ictal Phase (t = {t_ictal:.1f} s)\nMean Long-Range $W$: {part_ictal['mean_weight_long']:.3f}")
    axes[1].set_xlabel("Euclidean Distance $D_{ij}$ (mm)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    out_plot = os.path.join(OUTPUTS_DIR, f"spatial_transition.png")
    plt.savefig(out_plot, dpi=300)
    print(f"[DONE] Spatial transition scatter plot saved to: {out_plot}")
    plt.close()


if __name__ == "__main__":
    main()