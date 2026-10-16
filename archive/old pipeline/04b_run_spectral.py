import os
import matplotlib.pyplot as plt
import numpy as np
from src.config import OUTPUTS_DIR, PROCESSED_DIR, TARGET_RECORDING_ID, SNAPSHOT_TIMES
from src.spectral_metrics import (
    compute_eigenvector_centrality,
    compute_fiedler_and_spectral_gap,
)


def main():
    conn_path = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    chunk_path = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )

    if not os.path.exists(conn_path):
        raise FileNotFoundError(
            f"Missing {conn_path}. Run 02_run_percolation.py first."
        )

    # 1. Load data
    data_conn = np.load(conn_path)
    W_tensor = data_conn["W"]
    time_centers = data_conn["time"]

    data_chunk = np.load(chunk_path)
    channel_labels = data_chunk["channels"]

    n_windows, n_nodes, _ = W_tensor.shape
    print(
        f"[INFO] Computing Laplacian spectra across {n_windows} temporal windows (N={n_nodes})..."
    )

    fiedler_series = np.zeros(n_windows, dtype=np.float64)
    mean_strength_series = np.zeros(n_windows, dtype=np.float64)

    # 2. Iterate across windows
    for t_idx in range(n_windows):
        W = W_tensor[t_idx]
        mean_strength_series[t_idx] = np.mean(np.sum(W, axis=1))
        lambda_2, _ = compute_fiedler_and_spectral_gap(W)
        fiedler_series[t_idx] = lambda_2

    # 3. Save spectral results
    out_spec_path = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_spectral_results.npz"
    )
    np.savez_compressed(
        out_spec_path,
        time=time_centers,
        fiedler=fiedler_series,
        mean_strength=mean_strength_series,
    )
    print(f"[INFO] Saved spectral trajectories to {out_spec_path}")

    # 4. Extract Centrality at critical snapshot (t approx 0) vs baseline (t approx -20s)
    idx_baseline = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"]))
    idx_critical = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["onset"]))

    eig_centrality_baseline = compute_eigenvector_centrality(W_tensor[idx_baseline])
    eig_centrality_critical = compute_eigenvector_centrality(W_tensor[idx_critical])

    # 5. Plotting
    fig = plt.figure(figsize=(15, 10))

    # Panel 1: Fiedler number dynamics
    ax1 = fig.add_subplot(2, 2, (1, 2))
    ax1.plot(time_centers, fiedler_series, color="#1b9e77", lw=1.8, label="Algebraic Connectivity $\\lambda_2(t)$")
    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Seizure Onset (t = 0)")
    ax1.axvline(time_centers[idx_baseline], color="gray", linestyle=":", label="Baseline snapshot (-20s)")
    ax1.axvline(time_centers[idx_critical], color="crimson", linestyle=":", label="Critical onset snapshot (0s)")
    ax1.set_ylabel("Fiedler Number $\\lambda_2$")
    ax1.set_title("Spectral Graph Theory: Algebraic Connectivity Across Transition")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel 2: Eigenvector Centrality at Baseline
    ax2 = fig.add_subplot(2, 2, 3)
    ax2.bar(range(n_nodes), eig_centrality_baseline, color="gray", width=1.0)
    ax2.set_xlabel("Channel Index")
    ax2.set_ylabel("Eigenvector Centrality $v_1(i)$")
    ax2.set_title(f"Pre-ictal Centrality (t = {time_centers[idx_baseline]:.1f} s)")
    ax2.set_ylim(0, max(np.max(eig_centrality_baseline), np.max(eig_centrality_critical)) * 1.1)
    ax2.grid(True, alpha=0.3)

    # Panel 3: Eigenvector Centrality at Critical Onset
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.bar(range(n_nodes), eig_centrality_critical, color="#d95f02", width=1.0)
    
    # Annotate the top 3 dominant hub nodes
    top_hubs = np.argsort(eig_centrality_critical)[-3:][::-1]
    for hub in top_hubs:
        label = channel_labels[hub] if len(channel_labels) > hub else f"Ch {hub}"
        val = eig_centrality_critical[hub]
        ax3.annotate(
            f"{label} ({val:.3f})",
            xy=(hub, val),
            xytext=(hub + 5, val + 0.005),
            arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=4),
            fontsize=9,
            fontweight="bold"
        )

    ax3.set_xlabel("Channel Index")
    ax3.set_ylabel("Eigenvector Centrality $v_1(i)$")
    ax3.set_title(f"Critical Centrality Hubs at Onset (t = {time_centers[idx_critical]:.1f} s)")
    ax3.set_ylim(0, max(np.max(eig_centrality_baseline), np.max(eig_centrality_critical)) * 1.1)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "spectral_fiedler_and_centrality.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] Figure saved to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()