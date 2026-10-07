import os
import matplotlib.pyplot as plt
import numpy as np
from src.config import OUTPUTS_DIR, PROCESSED_DIR, TARGET_RECORDING_ID


def main():
    file_path = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing processed file: {file_path}")

    # Load the lightweight file directly into RAM
    data = np.load(file_path)
    signal = data["signal"]  # Shape: (247, 240000)
    time = data["time"]      # Relative time: -120s to +120s
    channels = data["channels"]

    print("=" * 50)
    print(f"Loaded processed file: {os.path.basename(file_path)}")
    print(f"Signal matrix shape: {signal.shape} (Channels x Samples)")
    print(f"Time span: [{time[0]:.1f}, {time[-1]:.1f}] seconds")
    print("=" * 50)

    # Compute global mean square amplitude (network energy proxy)
    mean_energy = np.mean(signal**2, axis=0)

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Subplot 1: A subset of representative channels
    sample_channels = [0, 15, 20, 50, 100]
    for ch in sample_channels:
        lbl = f"Ch {ch} ({channels[ch]})" if len(channels) > ch else f"Ch {ch}"
        ax1.plot(time, signal[ch] + ch * 0.1, label=lbl, alpha=0.8, linewidth=0.7)

    ax1.axvline(0, color="red", linestyle="--", linewidth=2, label="Onset (t = 0)")
    ax1.set_ylabel("Normalized Amplitude")
    ax1.set_title("Standardized sEEG Traces across Critical Transition")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Global network energy
    ax2.plot(time, mean_energy, color="black", linewidth=1.0)
    ax2.axvline(0, color="red", linestyle="--", linewidth=2, label="Onset (t = 0)")
    ax2.set_xlabel("Time relative to onset (seconds)")
    ax2.set_ylabel("Mean Energy $\\langle x_i^2 \\rangle$")
    ax2.set_title("Macroscopic Network Energy Density")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "processed_inspection.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] inspection figure saved to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()