import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.config import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    SLIDING_STEP_SEC,
    SLIDING_WINDOW_SEC,
    TARGET_RECORDING_ID,
    SNAPSHOT_TIMES,
    DEFAULT_THRESHOLD,
    NEG_DECOUPLING_THRESHOLD,
)
from src.network_analyzer import (
    compute_dynamic_functional_connectivity,
    compute_signed_global_metrics,
)


def main():
    print(f"[START] Step 02: Signed Dynamic Connectivity for {TARGET_RECORDING_ID}")

    # 1. Load processed chunk from Step 01
    in_file = os.path.join(PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz")
    if not os.path.exists(in_file):
        raise FileNotFoundError(f"Missing {in_file}. Run 01_extract_chunk.py first.")

    data = np.load(in_file, allow_pickle=True)
    signal = data["signal"]
    time_arr = data["time"]
    sfreq = float(data["sfreq"])

    # 2. Compute SIGNED dynamic functional connectivity W(t) in [-1, 1]
    print("[INFO] Computing signed Pearson correlation tensor W(t) in [-1, 1]...")
    W, centers_sec = compute_dynamic_functional_connectivity(
        signal=signal,
        sfreq=sfreq,
        window_sec=SLIDING_WINDOW_SEC,
        step_sec=SLIDING_STEP_SEC,
        abs_val=False,
    )

    # Align window centers with relative time (t=0 at seizure onset)
    time_centers = time_arr[0] + centers_sec

    # 3. Save signed connectivity tensor for all downstream scripts (Acts I, II, III)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_conn = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_connectivity.npz")
    print(f"[INFO] Saving signed connectivity tensor to {out_conn}...")
    np.savez_compressed(out_conn, W=W, time=time_centers)

    # 4. Compute global positive & negative link dynamics
    global_metrics = compute_signed_global_metrics(
        W, pos_thresh=DEFAULT_THRESHOLD, neg_thresh=NEG_DECOUPLING_THRESHOLD
    )

    # 5. Select key snapshots (ensuring onset is >= 0s)
    idx_pre = int(np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"])))
    idx_onset = int(np.where(time_centers >= SNAPSHOT_TIMES["onset"])[0][0])
    idx_ict = int(np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["ictal"])))

    # 6. Plot Figure 01: Signed Adjacency Matrices + Global Positive/Negative Densities
    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 6, height_ratios=[1.3, 1], hspace=0.38, wspace=0.6)

    snapshots = [
        (idx_pre, "Pre-ictal Network", gs[0, 0:2]),
        (idx_onset, "Onset Network", gs[0, 2:4]),
        (idx_ict, "Ictal Network", gs[0, 4:6]),
    ]

    for idx, title_label, grid_pos in snapshots:
        ax = fig.add_subplot(grid_pos)
        im = ax.imshow(W[idx], cmap="coolwarm", vmin=-1.0, vmax=1.0, origin="lower")
        ax.set_title(f"{title_label}\n(t = {time_centers[idx]:.1f} s)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Channel Index")
        if grid_pos == gs[0, 0:2]:
            ax.set_ylabel("Channel Index")

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("$W_{ij}$", fontsize=9)

    # Bottom Panel: Positive Synchronization vs Negative Decoupling Density
    ax_ts = fig.add_subplot(gs[1, 1:5])
    ax_ts.plot(
        time_centers,
        global_metrics["pos_edge_density"] * 100,
        color="#1f77b4",
        lw=1.8,
        label=f"Cooperative Positive Links ($W_{{ij}} \\geq {DEFAULT_THRESHOLD}$)",
    )
    ax_ts.plot(
        time_centers,
        global_metrics["neg_edge_density"] * 100,
        color="#d62728",
        lw=1.6,
        alpha=0.85,
        label=f"Anticorrelated Links ($W_{{ij}} \\leq {NEG_DECOUPLING_THRESHOLD}$)",
    )

    ax_ts.axvline(time_centers[idx_pre], color="teal", linestyle=":", lw=1.5, label="Pre-ictal snapshot")
    ax_ts.axvline(0.0, color="black", linestyle="--", lw=2.0, label="Seizure Onset ($t = 0$)")
    ax_ts.axvline(time_centers[idx_ict], color="purple", linestyle=":", lw=1.5, label="Ictal snapshot")

    ax_ts.set_xlabel("Time from onset (seconds)", fontsize=11)
    ax_ts.set_ylabel("Active Link Density (%)", fontsize=11)
    ax_ts.set_title("Global Network Evolution: In-Phase Synchronization vs. Anticorrelation", fontsize=13, fontweight="bold")
    ax_ts.grid(True, linestyle="--", alpha=0.35)
    ax_ts.legend(loc="upper left", ncol=2, fontsize=9.5)

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "01_signed_connectivity_overview.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[DONE] Saved overview figure to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()