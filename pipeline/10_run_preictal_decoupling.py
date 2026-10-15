import os
import sys
import numpy as np
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    PROCESSED_DIR,
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
    SLIDING_WINDOW_SEC,
    SLIDING_STEP_SEC,
)
from src.decoupling_analysis import (
    compute_signed_dynamic_connectivity,
    analyze_anticorrelation_dynamics,
    find_premonitory_decoupled_nodes,
)


def main():
    print(f"[START] Pre-ictal Decoupling & Anticorrelation Analysis for {TARGET_RECORDING_ID}")

    # 1. Load extracted time-series chunk from PROCESSED_DIR
    ts_file = os.path.join(PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz")
    if not os.path.exists(ts_file):
        raise FileNotFoundError(
            f"Transition chunk file not found: {ts_file}. Run step 01 first."
        )

    raw_data = np.load(ts_file, allow_pickle=True)
    signals = raw_data["signal"]
    fs = float(raw_data["sfreq"])
    rel_time = raw_data["time"]
    channels = raw_data["channels"] if "channels" in raw_data.files else np.array([])

    # Find exact sample corresponding to t = 0 (seizure onset)
    onset_sample = int(np.argmin(np.abs(rel_time - 0.0)))

    print(
        f"[INFO] Loaded signals: {signals.shape[0]} channels, {signals.shape[1]} samples "
        f"(sfreq={fs} Hz, onset at sample {onset_sample})"
    )

    # 2. Compute SIGNED Dynamic Connectivity W_ij in [-1, 1]
    print("[INFO] Computing signed Pearson correlation matrices (preserving negative links)...")
    W_signed, time_centers = compute_signed_dynamic_connectivity(
        data=signals,
        fs=fs,
        window_sec=SLIDING_WINDOW_SEC,
        step_sec=SLIDING_STEP_SEC,
        onset_sample=onset_sample,
    )

    # 3. Track Positive vs Negative Link Densities
    neg_thresh = -0.35
    pos_thresh = 0.50
    metrics = analyze_anticorrelation_dynamics(
        W_signed, neg_threshold=neg_thresh, pos_threshold=pos_thresh
    )

    # 4. Identify Premonitory Decoupled Nodes in [-15s, 0s]
    top_nodes, decoupling_scores = find_premonitory_decoupled_nodes(
        W_signed, time_centers, pre_window=(-15.0, 0.0), top_k=10
    )
    print("\n" + "=" * 68)
    print(" TOP 10 PREMONITORY DECOUPLED CHANNELS (t in [-15s, 0s])")
    print("=" * 68)
    for rank, node_idx in enumerate(top_nodes, 1):
        ch_label = (
            str(channels[node_idx])
            if len(channels) > node_idx
            else f"Ch_{node_idx:03d}"
        )
        print(
            f"Rank {rank:2d} | Index: {node_idx:3d} ({ch_label:>8s}) | "
            f"Mean Negative Corr: {decoupling_scores[node_idx]:.4f}"
        )
    print("=" * 68 + "\n")

    # 5. Plot Diagnostic Figure
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(
        f"Signed Connectivity & Pre-Ictal Decoupling ({TARGET_RECORDING_ID})",
        fontsize=15,
    )

    # Panel 1: Positive Synchronization Density
    axes[0].plot(
        time_centers,
        metrics["pos_density"] * 100,
        color="#1f77b4",
        lw=1.8,
        label=f"Positive Links ($W_{{ij}} \\geq {pos_thresh}$)",
    )
    axes[0].axvline(0, color="red", linestyle="--", lw=1.5, label="Seizure Onset ($t=0$)")
    axes[0].set_ylabel("Positive Edge\nDensity (%)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Negative Anticorrelation (Decoupling) Density
    axes[1].plot(
        time_centers,
        metrics["neg_density"] * 100,
        color="#d62728",
        lw=1.8,
        label=f"Anticorrelated Links ($W_{{ij}} \\leq {neg_thresh}$)",
    )
    axes[1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[1].axvspan(-15, 0, color="orange", alpha=0.2, label="Pre-ictal Decoupling Window")
    axes[1].set_ylabel("Negative Edge\nDensity (%)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Temporal Evolution of Top 5 Premonitory Nodes' Signed Correlation
    for node_idx in top_nodes[:5]:
        ch_label = (
            str(channels[node_idx])
            if len(channels) > node_idx
            else f"Ch {node_idx}"
        )
        node_trace = np.mean(W_signed[:, node_idx, :], axis=1)
        axes[2].plot(time_centers, node_trace, lw=1.2, alpha=0.85, label=ch_label)

    axes[2].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[2].axhline(0, color="black", linestyle=":", lw=1.0)
    axes[2].axvspan(-15, 0, color="orange", alpha=0.2)
    axes[2].set_xlabel("Time from onset (seconds)")
    axes[2].set_ylabel("Mean Node\nSigned Corr.")
    axes[2].set_title("Trajectory of Top 5 Premonitory Decoupled Channels", fontsize=11)
    axes[2].legend(loc="upper left", ncol=5, fontsize=9)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_plot = os.path.join(OUTPUTS_DIR, f"preictal_decoupling.png")
    plt.savefig(out_plot, dpi=300)
    print(f"[DONE] Plot saved to: {out_plot}")
    plt.show()


if __name__ == "__main__":
    main()