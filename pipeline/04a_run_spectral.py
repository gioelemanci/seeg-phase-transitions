import os
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from src.config import DEFAULT_THRESHOLD, OUTPUTS_DIR, PROCESSED_DIR, TARGET_RECORDING_ID, SNAPSHOT_TIMES
from src.network_analyzer import binarize_adjacency
from src.spectral_metrics import (
    compute_fiedler_and_spectral_gap,
)


def compute_binary_leading_eigenvector(A):
    """Computes the leading eigenvector (Perron-Frobenius vector) of the binary adjacency matrix A."""
    eigvals, eigvecs = la.eigh(A.astype(np.float64))
    leading_idx = np.argmax(eigvals)
    v1 = np.abs(eigvecs[:, leading_idx])
    norm = np.sum(v1)
    return v1 / norm if norm > 0 else v1


def main():
    conn_path = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    chunk_path = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )

    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_run_percolation.py first.")

    data_conn = np.load(conn_path)
    W_tensor = data_conn["W"]
    time_centers = data_conn["time"]

    data_chunk = np.load(chunk_path)
    channel_labels = data_chunk["channels"]

    n_windows, n_nodes, _ = W_tensor.shape
    threshold = DEFAULT_THRESHOLD

    print(
        f"[INFO] Computing spectra and thresholded centrality (theta={threshold}) across {n_windows} windows..."
    )

    fiedler_series = np.zeros(n_windows, dtype=np.float64)

    for t_idx in range(n_windows):
        W = W_tensor[t_idx]
        lambda_2, _ = compute_fiedler_and_spectral_gap(W)
        fiedler_series[t_idx] = lambda_2

    # Snapshots
    idx_pre = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"]))
    idx_crit = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["onset"]))

    # Binary adjacency matrices at theta = 0.65
    A_pre = binarize_adjacency(W_tensor[idx_pre], threshold=threshold)
    A_crit = binarize_adjacency(W_tensor[idx_crit], threshold=threshold)

    v1_pre = compute_binary_leading_eigenvector(A_pre)
    v1_crit = compute_binary_leading_eigenvector(A_crit)
    delta_v1 = v1_crit - v1_pre

    # Plotting
    fig = plt.figure(figsize=(15, 10))

    # Panel 1: Algebraic connectivity trajectory
    ax1 = fig.add_subplot(2, 2, (1, 2))
    ax1.plot(time_centers, fiedler_series, color="#1b9e77", lw=1.8, label="Fiedler Number $\\lambda_2(t)$")
    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax1.axvline(time_centers[idx_pre], color="gray", linestyle=":", label="Baseline snapshot (-20s)")
    ax1.axvline(time_centers[idx_crit], color="crimson", linestyle=":", label="Critical snapshot (0s)")
    ax1.set_ylabel("Algebraic Connectivity $\\lambda_2$")
    ax1.set_title("Evolution of Laplacian Fiedler Number")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel 2: Binary Eigenvector Centrality at t = 0
    ax2 = fig.add_subplot(2, 2, 3)
    ax2.bar(range(n_nodes), v1_crit, color="#d95f02", width=1.0)
    top_hubs_crit = np.argsort(v1_crit)[-3:][::-1]
    for hub in top_hubs_crit:
        label = channel_labels[hub] if len(channel_labels) > hub else f"Ch {hub}"
        ax2.annotate(
            f"{label}\n({v1_crit[hub]:.3f})",
            xy=(hub, v1_crit[hub]),
            xytext=(hub + 5, v1_crit[hub] + 0.005),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=4),
            fontsize=8,
            fontweight="bold",
        )
    ax2.set_xlabel("Channel Index")
    ax2.set_ylabel("Eigenvector Centrality $v_1(i)$")
    ax2.set_title(f"Thresholded Graph Centrality at Onset (t = {time_centers[idx_crit]:.1f} s, $\\theta={threshold}$)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Centrality Shift (Delta v1)
    ax3 = fig.add_subplot(2, 2, 4)
    colors = ["#d95f02" if val > 0 else "#2b5c8f" for val in delta_v1]
    ax3.bar(range(n_nodes), delta_v1, color=colors, width=1.0)

    top_recruited = np.argsort(delta_v1)[-3:][::-1]
    for hub in top_recruited:
        label = channel_labels[hub] if len(channel_labels) > hub else f"Ch {hub}"
        ax3.annotate(
            f"+ {label}",
            xy=(hub, delta_v1[hub]),
            xytext=(hub + 5, delta_v1[hub] + 0.003),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=4),
            fontsize=8,
            fontweight="bold",
        )

    ax3.axhline(0, color="black", lw=0.8, linestyle="--")
    ax3.set_xlabel("Channel Index")
    ax3.set_ylabel("$\\Delta v_1 = v_1(t=0) - v_1(t=-20s)$")
    ax3.set_title("Centrality Shift: Primary Epileptogenic Drivers")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "spectral_fiedler_and_binary_centrality.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] Plot saved to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()