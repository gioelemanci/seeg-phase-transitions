import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from src.config import TARGET_RECORDING_ID
from src.data_loader import load_metadata, resolve_recording_path


def compute_diagnostic_profiles(signal_arr, sfreq, start_sample, end_sample, win_sec=2.0, step_sec=0.5):
    """
    Computes rolling signal energy (RMS across top active channels) and
    network positive correlation jump across a wide search window.
    """
    chunk = np.array(signal_arr[:, start_sample:end_sample], dtype=np.float64)

    # Channel-wise robust z-score on the search chunk
    means = np.mean(chunk, axis=1, keepdims=True)
    stds = np.std(chunk, axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    chunk_z = (chunk - means) / stds

    win_samples = int(win_sec * sfreq)
    step_samples = int(step_sec * sfreq)
    starts = np.arange(0, chunk_z.shape[1] - win_samples + 1, step_samples)

    abs_times = (start_sample + starts + win_samples / 2.0) / sfreq
    rms_energy = np.zeros(len(starts))
    pos_sync = np.zeros(len(starts))

    n_nodes = chunk_z.shape[0]
    triu_idx = np.triu_indices(n_nodes, k=1)

    for idx, s in enumerate(starts):
        seg = chunk_z[:, s : s + win_samples]

        # 1. RMS Energy of the top 15% most active channels in the window (SOZ proxy)
        ch_rms = np.sqrt(np.mean(seg**2, axis=1))
        top_k = max(5, int(0.15 * n_nodes))
        rms_energy[idx] = np.mean(np.sort(ch_rms)[-top_k:])

        # 2. Positive network synchronization density (W_ij >= 0.50)
        corr = np.corrcoef(seg)
        corr = np.nan_to_num(corr, nan=0.0)
        vals = corr[triu_idx]
        pos_sync[idx] = np.mean(vals >= 0.50) * 100.0

    return abs_times, rms_energy, pos_sync, chunk_z


def estimate_automatic_onset(abs_times, rms_energy, pos_sync):
    """
    Estimates the electrophysiological onset by finding the sharpest upward
    transition (steepest positive gradient over a 5-second horizon) in synchronization and energy.
    """
    # Normalize both curves to [0, 1] to build a combined seizure index
    rms_norm = (rms_energy - np.min(rms_energy)) / (np.ptp(rms_energy) + 1e-8)
    sync_norm = (pos_sync - np.min(pos_sync)) / (np.ptp(pos_sync) + 1e-8)
    combined_score = 0.5 * rms_norm + 0.5 * sync_norm

    # Compute step-difference between post-window (5s ahead) and pre-window (5s behind)
    dt = abs_times[1] - abs_times[0] if len(abs_times) > 1 else 0.5
    horizon = max(1, int(5.0 / dt))

    jump_score = np.zeros_like(combined_score)
    for i in range(horizon, len(combined_score) - horizon):
        pre_mean = np.mean(combined_score[i - horizon : i])
        post_mean = np.mean(combined_score[i : i + horizon])
        jump_score[i] = post_mean - pre_mean

    best_idx = int(np.argmax(jump_score))
    return abs_times[best_idx], combined_score, jump_score


def main():
    parser = argparse.ArgumentParser(description="Interactive & Automatic Seizure Onset Inspector.")
    parser.add_argument("--patient", type=str, default=TARGET_RECORDING_ID, help="Recording ID to inspect")
    parser.add_argument("--margin", type=float, default=240.0, help="Search margin around clinical onset in seconds (default: +/- 240s)")
    args = parser.parse_args()

    rec_id = args.patient
    meta = load_metadata()
    if rec_id not in meta:
        raise KeyError(f"{rec_id} not found in README metadata.")

    clinical_onset = meta[rec_id]["clinical_onset_sec"]
    current_onset = meta[rec_id]["onset_sec"]
    archive_path = resolve_recording_path(file_id=rec_id)

    data = np.load(archive_path, mmap_mode="r")
    sfreq = 1000.0
    for key in ["sfreq", "fs", "srate"]:
        if key in data.files:
            sfreq = float(data[key])
            break

    signal_arr = data[data.files[0]]
    if signal_arr.shape[0] > signal_arr.shape[1]:
        signal_arr = signal_arr.T

    total_channels, total_samples = signal_arr.shape
    total_duration_sec = total_samples / sfreq

    start_sec = max(0.0, clinical_onset - args.margin)
    end_sec = min(total_duration_sec, clinical_onset + args.margin)
    start_sample = int(start_sec * sfreq)
    end_sample = int(end_sec * sfreq)

    print(f"[INFO] Inspecting {rec_id} | Total duration: {total_duration_sec:.1f}s | Window: [{start_sec:.1f}s, {end_sec:.1f}s]")
    abs_times, rms_energy, pos_sync, _ = compute_diagnostic_profiles(
        signal_arr, sfreq, start_sample, end_sample
    )

    auto_onset_sec, _, jump_score = estimate_automatic_onset(abs_times, rms_energy, pos_sync)

    print("\n" + "=" * 72)
    print(f" ONSET DIAGNOSTIC REPORT FOR: {rec_id}")
    print("=" * 72)
    print(f" - Original README Clinical Onset : {clinical_onset:.2f} s")
    print(f" - Active Config Onset            : {current_onset:.2f} s")
    print(f" - Automatic Detected Onset       : {auto_onset_sec:.2f} s (Shift: {auto_onset_sec - clinical_onset:+.2f} s)")
    print("-" * 72)
    print(" -> TIP: Click anywhere on the plot to get the exact timestamp for config.py!")
    print(f' -> Suggested config line:  "{rec_id}": {auto_onset_sec:.1f},')
    print("=" * 72 + "\n")

    # Interactive Plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"Seizure Onset Inspector — Recording: {rec_id} (Click on plot to pick manual timestamp)", fontsize=14, fontweight="bold")

    ax1.plot(abs_times, pos_sync, color="#1f77b4", lw=1.8, label="Positive Network Sync ($W_{ij} \\geq 0.50$) [%]")
    ax1.set_ylabel("Sync Density (%)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(abs_times, rms_energy, color="#d95f02", lw=1.8, label="Top 15% Channels RMS Energy (Z-scored)")
    ax2.set_ylabel("RMS Energy")
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax3.plot(abs_times, jump_score, color="#2ca02c", lw=1.6, label="Transition Jump Detector (Derivative)")
    ax3.set_ylabel("Jump Score")
    ax3.set_xlabel("Absolute Recording Time (seconds from start of file)", fontsize=11)
    ax3.grid(True, linestyle="--", alpha=0.4)

    for ax in (ax1, ax2, ax3):
        ax.axvline(clinical_onset, color="red", linestyle="--", lw=2.0, label=f"README Onset ({clinical_onset:.1f}s)")
        ax.axvline(auto_onset_sec, color="purple", linestyle="-.", lw=2.0, label=f"Auto-Detected ({auto_onset_sec:.1f}s)")
        ax.legend(loc="upper left")

    # Interactive mouse click callback
    def onclick(event):
        if event.xdata is not None:
            clicked_t = event.xdata
            print(f'[MANUAL PICK] Clicked at t = {clicked_t:.2f} s  -->  Add to ONSET_OVERRIDES_SEC:  "{rec_id}": {clicked_t:.1f},')

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()