import os
import matplotlib.pyplot as plt
import numpy as np
from src.config import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    SLIDING_STEP_SEC,
    SLIDING_WINDOW_SEC,
    TARGET_RECORDING_ID,
)
from src.network_analyzer import compute_dynamic_functional_connectivity


def main():
    # 1. Load processed chunk
    in_file = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )
    if not os.path.exists(in_file):
        raise FileNotFoundError(f"Run 01_run_preprocessing.py first: {in_file}")

    data = np.load(in_file)
    signal = data["signal"]
    time_arr = data["time"]
    sfreq = float(data["sfreq"])

    # 2. Compute dynamic connectivity
    W, centers_samples = compute_dynamic_functional_connectivity(
        signal=signal,
        sfreq=sfreq,
        window_sec=SLIDING_WINDOW_SEC,
        step_sec=SLIDING_STEP_SEC,
        abs_val=True,
    )

    # Shift window centers to align with relative time (centered on onset at t=0)
    time_offset = time_arr[0]
    time_centers = time_offset + centers_samples

    # 3. Compute macroscopic synchronization (order parameter)
    # Average of off-diagonal elements across time
    n_nodes = W.shape[1]
    order_param = np.sum(W, axis=(1, 2)) / (n_nodes * (n_nodes - 1))

    # 4. Save connectivity tensor for downstream scripts
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_conn = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    print(f"[INFO] Saving connectivity tensor to {out_conn}...")
    np.savez_compressed(out_conn, W=W, time=time_centers)

    # 5. Visual comparison: Pre-ictal vs Ictal Adjacency Matrix
    idx_pre = np.argmin(np.abs(time_centers - (-15.0)))
    idx_ict = np.argmin(np.abs(time_centers - 15.0))

    fig = plt.figure(figsize=(15, 6))

    # Pre-ictal matrix
    ax1 = fig.add_subplot(1, 3, 1)
    im1 = ax1.imshow(
        W[idx_pre], cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    ax1.set_title(f"Pre-ictal Network (t = {time_centers[idx_pre]:.1f} s)")
    ax1.set_xlabel("Channel Index")
    ax1.set_ylabel("Channel Index")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Ictal matrix
    ax2 = fig.add_subplot(1, 3, 2)
    im2 = ax2.imshow(
        W[idx_ict], cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    ax2.set_title(f"Ictal Network (t = {time_centers[idx_ict]:.1f} s)")
    ax2.set_xlabel("Channel Index")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Order parameter time-series
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(time_centers, order_param, color="navy", lw=1.5)
    ax3.axvline(0, color="red", linestyle="--", label="Onset (t = 0)")
    ax3.axvline(
        time_centers[idx_pre],
        color="teal",
        linestyle=":",
        label="Pre-ictal snapshot",
    )
    ax3.axvline(
        time_centers[idx_ict],
        color="purple",
        linestyle=":",
        label="Ictal snapshot",
    )
    ax3.set_xlabel("Time from onset (seconds)")
    ax3.set_ylabel("Mean Synchronization $\\mathcal{O}(t)$")
    ax3.set_title("Evolution of Network Order Parameter")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUTS_DIR, "order_parameter_and_adjacencies.png"),
        dpi=300,
    )
    print(f"[INFO] Plot saved to {OUTPUTS_DIR}/order_parameter_and_adjacencies.png")
    plt.show()


if __name__ == "__main__":
    main()