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
    PROCESSED_DIR,
    OUTPUTS_DIR,
    TARGET_RECORDING_ID,
    DEFAULT_THRESHOLD,
    NEG_DECOUPLING_THRESHOLD,
    EPOCHS,
)
from src.network_analyzer import compute_signed_global_metrics
from src.micro_hubs_decoupling import (
    compute_dynamic_node_metrics,
    evaluate_epoch_node_roles,
)


def main():
    print(f"[START] Act III - Microscopic Premonitory Decoupling & Hub Analysis ({TARGET_RECORDING_ID})")

    # 1. Load signed connectivity tensor and channel labels
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_connectivity.npz")
    chunk_path = os.path.join(PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz")

    if not os.path.exists(conn_path) or not os.path.exists(chunk_path):
        raise FileNotFoundError("Missing input archives. Run Steps 01 and 02 first.")

    data_conn = np.load(conn_path)
    W_tensor = data_conn["W"]
    time_centers = data_conn["time"]
    n_windows, n_nodes, _ = W_tensor.shape

    data_chunk = np.load(chunk_path, allow_pickle=True)
    raw_channels = data_chunk["channels"] if "channels" in data_chunk.files else np.array([])
    channel_labels = [
        str(raw_channels[i]).strip(" '\"") if i < len(raw_channels) else f"Ch_{i:03d}"
        for i in range(n_nodes)
    ]

    # 2. Compute dynamic node metrics & epoch-based statistical roles
    print("[INFO] Computing time-resolved node centralities and signed strengths...")
    node_metrics = compute_dynamic_node_metrics(W_tensor, pos_threshold=DEFAULT_THRESHOLD)
    roles = evaluate_epoch_node_roles(node_metrics, time_centers, EPOCHS)
    global_metrics = compute_signed_global_metrics(
        W_tensor, pos_thresh=DEFAULT_THRESHOLD, neg_thresh=NEG_DECOUPLING_THRESHOLD
    )

    # 3. Rank Top Premonitory Decoupled Nodes vs. Top Onset Recruited Hubs
    top_decoupled_idx = np.argsort(roles["premonitory_decoupling"])[::-1][:10]
    top_onset_hubs_idx = np.argsort(roles["delta_v1_epoch"])[::-1][:10]

    print("\n" + "=" * 82)
    print(f" TABLE 1: TOP 10 PREMONITORY DECOUPLED CHANNELS (Epoch {EPOCHS['premonitory']} s)")
    print("=" * 82)
    print(f"{'Rank':<6}{'Index':<8}{'Channel':<12}{'Premon. |W(-)|':<18}{'Onset Delta v1':<18}{'Onset Z-score':<15}")
    print("-" * 82)
    for rank, idx in enumerate(top_decoupled_idx, 1):
        print(
            f"{rank:<6}{idx:<8}{channel_labels[idx]:<12}"
            f"{roles['premonitory_decoupling'][idx]:<18.4f}"
            f"{roles['delta_v1_epoch'][idx]:<+18.4f}"
            f"{roles['z_score_v1'][idx]:<+15.2f}"
        )

    print("\n" + "=" * 82)
    print(f" TABLE 2: TOP 10 ONSET RECRUITED HUBS (Epoch {EPOCHS['onset']} s vs. Baseline {EPOCHS['baseline']} s)")
    print("=" * 82)
    print(f"{'Rank':<6}{'Index':<8}{'Channel':<12}{'Onset Delta v1':<18}{'Onset Z-score':<18}{'Premon. |W(-)|':<15}")
    print("-" * 82)
    for rank, idx in enumerate(top_onset_hubs_idx, 1):
        print(
            f"{rank:<6}{idx:<8}{channel_labels[idx]:<12}"
            f"{roles['delta_v1_epoch'][idx]:<+18.4f}"
            f"{roles['z_score_v1'][idx]:<+18.2f}"
            f"{roles['premonitory_decoupling'][idx]:<15.4f}"
        )
    print("=" * 82 + "\n")

    # =========================================================================
    # FIGURE 05: PRE-ICTAL DECOUPLING & TRAJECTORIES OF PREMONITORY CHANNELS
    # =========================================================================
    fig1, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig1.suptitle(
        f"Microscopic Pre-Ictal Decoupling & Node Trajectories ({TARGET_RECORDING_ID})",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Global Positive vs Negative Edge Density
    axes[0].plot(
        time_centers,
        global_metrics["pos_edge_density"] * 100,
        color="#d62728",
        lw=1.7,
        label=f"Positive Synchronization ($W_{{ij}} \\geq {DEFAULT_THRESHOLD}$)",
    )
    axes[0].plot(
        time_centers,
        global_metrics["neg_edge_density"] * 100,
        color="#1f77b4",
        lw=1.7,
        label=f"Negative Anticorrelation ($W_{{ij}} \\leq {NEG_DECOUPLING_THRESHOLD}$)",
    )
    axes[0].axvline(0.0, color="red", linestyle="--", lw=1.8, label="Seizure Onset ($t = 0$)")
    axes[0].axvspan(EPOCHS["premonitory"][0], EPOCHS["premonitory"][1], color="orange", alpha=0.22, label="Premonitory Window")
    axes[0].set_ylabel("Edge Density (%)", fontsize=10.5)
    axes[0].set_title("Global Competition: Cooperative Synchronization vs. Anticorrelated Decoupling", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper left", ncol=2, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Mean Signed Correlation of Top 5 Premonitory Decoupled Nodes
    for idx in top_decoupled_idx[:5]:
        axes[1].plot(
            time_centers,
            node_metrics["signed_mean"][:, idx],
            lw=1.3,
            alpha=0.9,
            label=f"{channel_labels[idx]}",
        )
    axes[1].axvline(0.0, color="red", linestyle="--", lw=1.8)
    axes[1].axhline(0.0, color="black", linestyle=":", lw=1.0)
    axes[1].axvspan(EPOCHS["premonitory"][0], EPOCHS["premonitory"][1], color="orange", alpha=0.22)
    axes[1].set_ylabel("Mean Signed Corr. $\\bar{W}_i(t)$", fontsize=10.5)
    axes[1].set_title("Trajectories of Top 5 Premonitory Decoupled Channels", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="upper left", ncol=5, fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Eigenvector Centrality Trajectories of Top 5 Onset Hubs
    for idx in top_onset_hubs_idx[:5]:
        axes[2].plot(
            time_centers,
            node_metrics["v1_series"][:, idx],
            lw=1.3,
            alpha=0.9,
            label=f"{channel_labels[idx]}",
        )
    axes[2].axvline(0.0, color="red", linestyle="--", lw=1.8)
    axes[2].axvspan(EPOCHS["baseline"][0], EPOCHS["baseline"][1], color="gray", alpha=0.12, label="Baseline Epoch")
    axes[2].axvspan(EPOCHS["onset"][0], EPOCHS["onset"][1], color="crimson", alpha=0.12, label="Onset Epoch")
    axes[2].set_xlabel("Time from onset (seconds)", fontsize=11)
    axes[2].set_ylabel("Eigenvector Centrality $v_1(t)$", fontsize=10.5)
    axes[2].set_title("Trajectories of Top 5 Onset Recruited Hubs", fontsize=11.5, fontweight="bold")
    axes[2].legend(loc="upper left", ncol=4, fontsize=9)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out_fig1 = os.path.join(OUTPUTS_DIR, "05_micro_premonitory_decoupling.png")
    plt.savefig(out_fig1, dpi=300)
    print(f"[INFO] Saved premonitory decoupling figure to {out_fig1}")
    plt.show()

    # =========================================================================
    # FIGURE 06: EPOCH-BASED HUB RANKING & 2D FUNCTIONAL ROLE MAP
    # =========================================================================
    fig2 = plt.figure(figsize=(16, 7))
    gs = GridSpec(1, 2, width_ratios=[1, 1.15], wspace=0.25)

    # Left Subplot: Top 12 Onset Recruited Hubs (Epoch-Averaged Delta v1)
    ax_bar = fig2.add_subplot(gs[0])
    top12_hubs = top_onset_hubs_idx[:12][::-1]
    top12_names = [channel_labels[i] for i in top12_hubs]
    top12_vals = roles["delta_v1_epoch"][top12_hubs]

    ax_bar.barh(top12_names, top12_vals, color="#d95f02", edgecolor="black", height=0.68, alpha=0.9)
    ax_bar.set_xlabel(
        f"Epoch-Averaged Centrality Gain $\\Delta \\bar{{v}}_1 = \\langle v_1 \\rangle_{{\\mathrm{{onset}}}} - \\langle v_1 \\rangle_{{\\mathrm{{base}}}}$",
        fontsize=10.5,
    )
    ax_bar.set_title("Primary Seizure Onset Hubs\n(Statistical Epoch Comparison)", fontsize=12.5, fontweight="bold")
    ax_bar.grid(True, linestyle="--", alpha=0.35)

    # Rescale X-axis to highlight fine differences between the top hubs
    ax_bar.set_xlim(min(top12_vals) * 0.95, max(top12_vals) * 1.02)

    # Right Subplot: 2D Functional Role Map (Premonitory Decoupling vs Onset Centrality Gain)
    ax_map = fig2.add_subplot(gs[1])
    x_decouple = roles["premonitory_decoupling"]
    y_deltav1 = roles["delta_v1_epoch"]

    point_colors = ["#d95f02" if y > 0 else "#2b5c8f" for y in y_deltav1]
    ax_map.scatter(x_decouple, y_deltav1, c=point_colors, s=28, alpha=0.75, edgecolors="k", linewidths=0.3)

    ax_map.axhline(0.0, color="black", linestyle="--", lw=1.0)
    ax_map.axvline(np.percentile(x_decouple, 90), color="orange", linestyle=":", lw=1.5, label="90th Percentile Decoupling")

    # Annotate key extreme nodes (Top 5 Decoupled + Top 5 Onset Hubs + Most Negative Shift)
    most_neg_shift_idx = np.argsort(y_deltav1)[:3]
    highlight_nodes = set(list(top_decoupled_idx[:5]) + list(top_onset_hubs_idx[:5]) + list(most_neg_shift_idx))

    for idx in highlight_nodes:
        ax_map.annotate(
            channel_labels[idx],
            xy=(x_decouple[idx], y_deltav1[idx]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
        )

    ax_map.set_xlabel(f"Premonitory Decoupling Score $\\langle d_i^{{(-)}}\\rangle_{{\\mathrm{{prem}}}}$ in {EPOCHS['premonitory']} s", fontsize=10.5)
    ax_map.set_ylabel(f"Epoch-Averaged Centrality Gain $\\Delta \\bar{{v}}_1 = \\langle v_1 \\rangle_{{\\mathrm{{onset}}}} - \\langle v_1 \\rangle_{{\\mathrm{{base}}}}$", fontsize=10.5)
    ax_map.set_title("Microscopic Node Role Map:\nPre-Ictal Isolation vs. Ictal Giant Component Recruitment", fontsize=12.5, fontweight="bold")
    ax_map.legend(loc="lower left", fontsize=9.5)
    ax_map.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_fig2 = os.path.join(OUTPUTS_DIR, "06_micro_hub_recruitment_and_roles.png")
    plt.savefig(out_fig2, dpi=300)
    print(f"[DONE] Saved microscopic role map figure to {out_fig2}")
    plt.show()


if __name__ == "__main__":
    main()