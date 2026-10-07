import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable

from src.config import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    SLIDING_STEP_SEC,
    SLIDING_WINDOW_SEC,
    TARGET_RECORDING_ID,
    SNAPSHOT_TIMES,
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
    n_nodes = W.shape[1]
    order_param = np.sum(W, axis=(1, 2)) / (n_nodes * (n_nodes - 1))

    # 4. Save connectivity tensor for downstream scripts
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_conn = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    print(f"[INFO] Saving connectivity tensor to {out_conn}...")
    np.savez_compressed(out_conn, W=W, time=time_centers)

    # 5. Visual comparison: Pre-ictal vs Onset vs Ictal Adjacency Matrix
    idx_pre = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"]))
    idx_onset = np.argmin(np.abs(time_centers - 0.0)) # Cerchiamo t=0
    idx_ict = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["ictal"]))

    # Creiamo una figura più larga per accomodare 3 matrici
    fig = plt.figure(figsize=(20, 10))
    
    # Griglia 2 righe, 6 colonne.
    # Matrici in alto: 0:2, 2:4, 4:6
    # Time-series in basso: 1:5 (centrata e larga i 2/3 della figura)
    gs = GridSpec(2, 6, height_ratios=[1.3, 1], hspace=0.35, wspace=0.6)

    # --- Pre-ictal matrix ---
    ax1 = fig.add_subplot(gs[0, 0:2])
    im1 = ax1.imshow(
        W[idx_pre], cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    ax1.set_title(f"Pre-ictal Network\n(t = {time_centers[idx_pre]:.1f} s)")
    ax1.set_xlabel("Channel Index")
    ax1.set_ylabel("Channel Index")
    
    divider1 = make_axes_locatable(ax1)
    cax1 = divider1.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(im1, cax=cax1)

    # --- Onset matrix ---
    ax2 = fig.add_subplot(gs[0, 2:4])
    im2 = ax2.imshow(
        W[idx_onset], cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    ax2.set_title(f"Onset Network\n(t = {time_centers[idx_onset]:.1f} s)")
    ax2.set_xlabel("Channel Index")
    
    divider2 = make_axes_locatable(ax2)
    cax2 = divider2.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(im2, cax=cax2)

    # --- Ictal matrix ---
    ax3 = fig.add_subplot(gs[0, 4:6])
    im3 = ax3.imshow(
        W[idx_ict], cmap="viridis", vmin=0, vmax=1, origin="lower"
    )
    ax3.set_title(f"Ictal Network\n(t = {time_centers[idx_ict]:.1f} s)")
    ax3.set_xlabel("Channel Index")
    
    divider3 = make_axes_locatable(ax3)
    cax3 = divider3.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(im3, cax=cax3)

    # --- Order parameter time-series ---
    ax4 = fig.add_subplot(gs[1, 1:5])  # Prende 4 colonne su 6, centrato
    ax4.plot(time_centers, order_param, color="navy", lw=1.5)
    
    # Linee verticali corrispondenti ai 3 snapshot
    ax4.axvline(
        time_centers[idx_pre],
        color="teal",
        linestyle=":",
        label="Pre-ictal snapshot",
    )
    ax4.axvline(
        time_centers[idx_onset], 
        color="red", 
        linestyle="--", 
        label="Onset snapshot (t = 0)"
    )
    ax4.axvline(
        time_centers[idx_ict],
        color="purple",
        linestyle=":",
        label="Ictal snapshot",
    )
    ax4.set_xlabel("Time from onset (seconds)")
    ax4.set_ylabel("Mean Synchronization $\\mathcal{O}(t)$")
    ax4.set_title("Evolution of Network Order Parameter")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUTS_DIR, "order_parameter_and_adjacencies.png"),
        dpi=300,
    )
    print(f"[INFO] Plot saved to {OUTPUTS_DIR}/order_parameter_and_adjacencies.png")
    plt.show()


if __name__ == "__main__":
    main()