import os
import matplotlib.pyplot as plt
import numpy as np
from src.config import OUTPUTS_DIR, PROCESSED_DIR, TARGET_RECORDING_ID


def lag1_autocorr(x):
    """Computes sample Pearson autocorrelation at lag 1."""
    if len(x) < 2:
        return 0.0
    x_centered = x - np.mean(x)
    var = np.sum(x_centered**2)
    if var == 0:
        return 0.0
    return np.sum(x_centered[:-1] * x_centered[1:]) / var


def sliding_csd_metrics(time_series, sfreq, win_sec=2.0, step_sec=0.25):
    """Computes rolling variance and Lag-1 Autocorrelation."""
    w_samples = int(win_sec * sfreq)
    s_samples = int(step_sec * sfreq)
    total_samples = len(time_series)

    starts = np.arange(0, total_samples - w_samples + 1, s_samples)
    centers = (starts + w_samples / 2.0) / sfreq

    var_series = np.zeros(len(starts))
    ac1_series = np.zeros(len(starts))

    for i, s in enumerate(starts):
        segment = time_series[s : s + w_samples]
        var_series[i] = np.var(segment)
        ac1_series[i] = lag1_autocorr(segment)

    return centers, var_series, ac1_series


def main():
    chunk_path = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )
    if not os.path.exists(chunk_path):
        raise FileNotFoundError(f"Missing {chunk_path}")

    data = np.load(chunk_path)
    signal = data["signal"]
    time_arr = data["time"]
    sfreq = float(data["sfreq"])
    channel_labels = [str(ch).strip(" '\"") for ch in data["channels"]]

    # Focus specifically on pre-ictal window: [-60s, +5s]
    mask = (time_arr >= -60.0) & (time_arr <= 5.0)
    sub_signal = signal[:, mask]
    sub_time = time_arr[mask]

    # Selected Channels: Top Hubs vs Periphery Control
    # Find exact indices for K'1 and H'18
    target_names = ["K'1", "H'18"]
    target_indices = []
    for name in target_names:
        if name in channel_labels:
            target_indices.append(channel_labels.index(name))
        else:
            target_indices.append(0)

    # Control channels far from onset
    control_idx = 0  # First electrode contact

    ch_list = [target_indices[0], target_indices[1], control_idx]
    ch_tags = [f"Hub: {channel_labels[ch_list[0]]}", f"Hub: {channel_labels[ch_list[1]]}", f"Control: {channel_labels[control_idx]}"]
    colors = ["#d95f02", "#e7298a", "#7570b3"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for ch_idx, tag, col in zip(ch_list, ch_tags, colors):
        c_time, var_curve, ac1_curve = sliding_csd_metrics(
            sub_signal[ch_idx], sfreq=sfreq, win_sec=2.0, step_sec=0.25
        )
        rel_time = sub_time[0] + c_time

        # Plot Variance
        ax1.plot(rel_time, var_curve, label=tag, color=col, lw=1.6)

        # Plot Lag-1 Autocorrelation
        ax2.plot(rel_time, ac1_curve, label=tag, color=col, lw=1.6)

    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax1.set_ylabel("Local Variance $\\sigma^2(t)$")
    ax1.set_title("Early Warning Signals: Variance Amplification Before Transition")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax2.set_xlabel("Time from onset (seconds)")
    ax2.set_ylabel("Lag-1 Autocorrelation $AC_1(t)$")
    ax2.set_title("Critical Slowing Down: Autocorrelation Growth $t \\to 0$")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "critical_slowing_down.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] CSD figure saved to {out_fig}")
    plt.show()


if __name__ == "__main__":
    main()