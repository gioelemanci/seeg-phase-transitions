import argparse
import math
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from src.config import (
    PROCESSED_DIR,
    OUTPUTS_DIR,
    WINDOW_PRE_ONSET_SEC,
    WINDOW_POST_ONSET_SEC,
    SLIDING_WINDOW_SEC,
    SLIDING_STEP_SEC,
)
from src.data_loader import (
    load_metadata,
    resolve_recording_path,
    extract_transition_chunk,
)
from src.network_analyzer import compute_dynamic_functional_connectivity


CANDIDATE_THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
CANDIDATE_NEG_THRESHOLDS = [-0.30, -0.35, -0.40, -0.45]


def load_preprocessed_chunk(rec_id, meta_info):
    """
    Loads the pre-extracted chunk directly from processed/.
    Falls back to extracting from data/ only if the processed file is missing.
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    chunk_path = os.path.join(PROCESSED_DIR, f"{rec_id}_transition_chunk.npz")

    if not os.path.exists(chunk_path):
        print(f"[INFO] Processed chunk not found for {rec_id}. Extracting from data/ using onset={meta_info['onset_sec']}s...")
        archive_path = resolve_recording_path(file_id=rec_id)
        extracted = extract_transition_chunk(
            file_path=archive_path,
            onset_sec=meta_info["onset_sec"],
            pre_sec=WINDOW_PRE_ONSET_SEC,
            post_sec=WINDOW_POST_ONSET_SEC,
        )
        np.savez_compressed(
            chunk_path,
            signal=extracted["signal"],
            time=extracted["time"],
            sfreq=extracted["sfreq"],
            channels=extracted["channels"],
            onset_sec=extracted["onset_sec"],
        )

    data = np.load(chunk_path, allow_pickle=True)
    return data["signal"], data["time"], float(data["sfreq"])


def calibrate_from_chunk(signal, time_arr, sfreq):
    """
    Operates directly on the aligned chunk (t=0 is already the true onset) to find:
    1. The quietest 50s pre-ictal baseline window prior to t = -20s
    2. The optimal positive correlation threshold (targeting ~7% baseline edge density)
    3. The optimal negative decoupling threshold (targeting ~4.5% baseline negative edge density)
    """
    n_nodes, n_samples = signal.shape
    win_samples = int(SLIDING_WINDOW_SEC * sfreq)
    step_samples = int(SLIDING_STEP_SEC * sfreq)
    starts = np.arange(0, n_samples - win_samples + 1, step_samples)

    # 1. Rolling RMS energy of top 15% active channels (to detect and avoid pre-ictal spikes)
    rms_energy = np.zeros(len(starts))
    top_k = max(5, int(0.15 * n_nodes))
    for i, s in enumerate(starts):
        seg = signal[:, s : s + win_samples]
        ch_rms = np.sqrt(np.mean(seg**2, axis=1))
        rms_energy[i] = np.mean(np.sort(ch_rms)[-top_k:])

    # 2. Signed connectivity tensor W(t)
    W, centers_sec = compute_dynamic_functional_connectivity(
        signal=signal,
        sfreq=sfreq,
        window_sec=SLIDING_WINDOW_SEC,
        step_sec=SLIDING_STEP_SEC,
        abs_val=False,
    )
    times = time_arr[0] + centers_sec
    triu_idx = np.triu_indices(n_nodes, k=1)
    n_pairs = len(triu_idx[0])

    pos_densities = {th: np.zeros(len(starts)) for th in CANDIDATE_THRESHOLDS}
    neg_densities = {nth: np.zeros(len(starts)) for nth in CANDIDATE_NEG_THRESHOLDS}

    for t in range(len(starts)):
        vals = W[t][triu_idx]
        for th in CANDIDATE_THRESHOLDS:
            pos_densities[th][t] = (np.sum(vals >= th) / n_pairs) * 100.0
        for nth in CANDIDATE_NEG_THRESHOLDS:
            neg_densities[nth][t] = (np.sum(vals <= nth) / n_pairs) * 100.0

    # 3. Find quietest 50s baseline window in [-115s, -20s]
    dt = times[1] - times[0] if len(times) > 1 else 0.5
    base_duration = 50.0
    win_len_frames = int(base_duration / dt)
    pre_indices = np.where((times >= -115.0) & (times <= -20.0))[0]

    sync_ref = pos_densities[0.50]
    best_base_window = (-90.0, -20.0)

    if len(pre_indices) > win_len_frames:
        min_cost = float("inf")
        for start_i in range(pre_indices[0], pre_indices[-1] - win_len_frames + 1):
            end_i = start_i + win_len_frames
            seg_sync = sync_ref[start_i:end_i]
            seg_rms = rms_energy[start_i:end_i]
            # Penalize high baseline synchronization and sudden inter-ictal spikes
            cost = np.mean(seg_sync) + 2.5 * np.std(seg_sync) + 5.0 * np.std(seg_rms)
            if cost < min_cost:
                min_cost = cost
                t_start = round(float(times[start_i]), 0)
                t_end = round(float(times[end_i]), 0)
                best_base_window = (t_start, t_end)

    # 4. Select optimal positive threshold (target ~7% active links during quiet baseline)
    mask_base = (times >= best_base_window[0]) & (times <= best_base_window[1])
    if not np.any(mask_base):
        mask_base = times < -20.0

    best_pos_th = 0.50
    min_th_err = float("inf")
    for th in CANDIDATE_THRESHOLDS:
        mean_base_dens = np.mean(pos_densities[th][mask_base])
        err = abs(mean_base_dens - 7.0)
        if err < min_th_err:
            min_th_err = err
            best_pos_th = th

    # 5. Select optimal negative threshold (target ~4.5% negative links during baseline)
    best_neg_th = -0.35
    min_neg_err = float("inf")
    for nth in CANDIDATE_NEG_THRESHOLDS:
        mean_neg_dens = np.mean(neg_densities[nth][mask_base])
        err = abs(mean_neg_dens - 4.5)
        if err < min_neg_err:
            min_neg_err = err
            best_neg_th = nth

    return {
        "times": times,
        "rms_energy": rms_energy,
        "pos_densities": pos_densities,
        "neg_densities": neg_densities,
        "recommended_pos_th": best_pos_th,
        "recommended_neg_th": best_neg_th,
        "recommended_baseline": best_base_window,
    }


def plot_single_patient_card(rec_id, cal, out_dir):
    """Saves a clean 2-panel calibration card for a single patient."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    best_th = cal["recommended_pos_th"]
    base_w = cal["recommended_baseline"]
    t = cal["times"]

    fig.suptitle(
        f"Calibration Sheet: {rec_id}  |  Recommended $\\theta_{{pos}} = {best_th:.2f}$  |  "
        f"Recommended Quiet Baseline: {base_w} s",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Multi-Threshold Positive Sync Curves
    cmap = plt.cm.viridis(np.linspace(0.15, 0.9, len(CANDIDATE_THRESHOLDS)))
    for th, col in zip(CANDIDATE_THRESHOLDS, cmap):
        lw = 2.4 if th == best_th else 1.1
        alpha = 1.0 if th == best_th else 0.55
        tag = f"$\\theta = {th:.2f}$ (RECOMMENDED)" if th == best_th else f"$\\theta = {th:.2f}$"
        ax1.plot(t, cal["pos_densities"][th], color=col, lw=lw, alpha=alpha, label=tag)

    ax1.axhline(7.0, color="gray", linestyle=":", lw=1.2, label="Target Sub-Critical Baseline (~7%)")
    ax1.axvline(0.0, color="red", linestyle="--", lw=1.8, label="Aligned Onset ($t=0$)")
    ax1.set_ylabel("Pos. Link Density (%)")
    ax1.set_title("1. Threshold Calibration: Select $\\theta$ keeping Baseline near ~5-10% and Onset sharp", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", ncol=4, fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: RMS Energy & Quiet Baseline Selection
    ax2.plot(t, cal["rms_energy"], color="#d95f02", lw=1.6, label="Top 15% Channels RMS Energy (Z)")
    ax2.axvspan(base_w[0], base_w[1], color="#2ca02c", alpha=0.22, label=f"Recommended Quiet Baseline {base_w}s")
    ax2.axvspan(-15.0, 0.0, color="orange", alpha=0.25, label="Premonitory Window [-15, 0]s")
    ax2.axvline(0.0, color="red", linestyle="--", lw=1.8, label="Aligned Onset ($t=0$)")
    ax2.set_xlabel("Time from Seizure Onset (seconds)", fontsize=11)
    ax2.set_ylabel("RMS Energy (Z)")
    ax2.set_title("2. Baseline Epoch Selection: Green window automatically avoids pre-ictal spikes", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", ncol=4, fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_file = os.path.join(out_dir, f"calib_{rec_id}.png")
    plt.savefig(out_file, dpi=250)
    plt.close(fig)
    return out_file


def plot_master_summary_grid(all_results, out_dir):
    """Generates ONE single compact overview image comparing all calibrated patients."""
    n_pat = len(all_results)
    if n_pat == 0:
        return None

    cols = min(2, n_pat)
    rows = math.ceil(n_pat / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.5 * cols, 4.2 * rows), squeeze=False)
    fig.suptitle("Master Multi-Patient Calibration Overview (Preprocessed Chunks)", fontsize=14, fontweight="bold")

    for idx, (rec_id, cal) in enumerate(all_results.items()):
        r, c = divmod(idx, cols)
        ax = axes[r][c]

        th = cal["recommended_pos_th"]
        nth = cal["recommended_neg_th"]
        base_w = cal["recommended_baseline"]
        t = cal["times"]

        ax.plot(t, cal["pos_densities"][th], color="#1f77b4", lw=1.6, label=f"Pos Sync ($\\theta={th:.2f}$)")
        ax.plot(t, cal["neg_densities"][nth], color="#d62728", lw=1.3, alpha=0.85, label=f"Neg Decouple ($\\theta={nth:.2f}$)")

        ax.axvline(0.0, color="red", linestyle="--", lw=1.8, label="Onset ($t=0$)")
        ax.axvspan(base_w[0], base_w[1], color="#2ca02c", alpha=0.15, label=f"Baseline {base_w}s")
        ax.axvspan(-15.0, 0.0, color="orange", alpha=0.22, label="Premonitory [-15, 0]s")

        ax.set_title(f"{rec_id}  |  $\\theta_{{pos}}={th:.2f}$, $\\theta_{{neg}}={nth:.2f}$, Base: {base_w}s", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time from Seizure Onset (s)", fontsize=9.5)
        ax.set_ylabel("Edge Density (%)", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=7.5, ncol=2)

    for idx in range(n_pat, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    master_path = os.path.join(out_dir, "00_MASTER_CALIBRATION_SUMMARY.png")
    plt.savefig(master_path, dpi=300)
    plt.close(fig)
    return master_path


def main():
    parser = argparse.ArgumentParser(description="Fast multi-patient calibration operating directly on processed chunks.")
    parser.add_argument(
        "--patients",
        nargs="*",
        default=None,
        help="List of recording IDs to calibrate (default: all chunks in processed/ or recordings in data/).",
    )
    args = parser.parse_args()

    meta = load_metadata()
    if args.patients:
        target_ids = [pid for pid in args.patients if pid in meta]
    else:
        # Prioritize all chunks already present in processed/
        target_ids = []
        if os.path.exists(PROCESSED_DIR):
            for fname in sorted(os.listdir(PROCESSED_DIR)):
                if fname.endswith("_transition_chunk.npz"):
                    rec_id = fname.replace("_transition_chunk.npz", "")
                    if rec_id in meta:
                        target_ids.append(rec_id)
        # If processed/ is empty, scan data/
        if not target_ids:
            for rec_id in meta:
                try:
                    resolve_recording_path(file_id=rec_id)
                    target_ids.append(rec_id)
                except FileNotFoundError:
                    continue

    if not target_ids:
        print("[ERROR] No valid patient chunks found in processed/ or data/.")
        sys.exit(1)

    calib_dir = os.path.join(OUTPUTS_DIR, "calibration")
    os.makedirs(calib_dir, exist_ok=True)

    print("=" * 72)
    print(f" CALIBRATING THRESHOLDS & BASELINE EPOCHS ACROSS {len(target_ids)} CHUNKS")
    print("=" * 72)

    all_results = {}
    for rec_id in target_ids:
        print(f"\n[CALIBRATING] {rec_id}...")
        signal, time_arr, sfreq = load_preprocessed_chunk(rec_id, meta[rec_id])
        cal = calibrate_from_chunk(signal, time_arr, sfreq)
        all_results[rec_id] = cal

        card_path = plot_single_patient_card(rec_id, cal, calib_dir)
        print(
            f"  -> Pos Threshold: {cal['recommended_pos_th']:.2f} | "
            f"Neg Threshold: {cal['recommended_neg_th']:.2f} | "
            f"Quiet Baseline: {cal['recommended_baseline']}s"
        )
        print(f"  -> Saved diagnostic card: {card_path}")

    master_fig = plot_master_summary_grid(all_results, calib_dir)
    print(f"\n[DONE] Master multi-patient comparison grid saved to: {master_fig}")

    # Print ready-to-copy Python dictionary for src/config.py (without onset_shift)
    print("\n" + "=" * 78)
    print(" COPY & PASTE THIS BLOCK INTO src/config.py (PATIENT_PROFILES)")
    print("=" * 78)
    print("PATIENT_PROFILES = {")
    for rec_id, cal in all_results.items():
        b_start, b_end = cal["recommended_baseline"]
        print(f'    "{rec_id}": {{')
        print(f'        "pos_threshold": {cal["recommended_pos_th"]:.2f},')
        print(f'        "neg_threshold": {cal["recommended_neg_th"]:.2f},')
        print('        "epochs": {')
        print(f'            "baseline": ({b_start:.1f}, {b_end:.1f}),')
        print('            "premonitory": (-15.0, 0.0),')
        print('            "onset": (0.0, 15.0),')
        print('            "ictal": (15.0, 60.0),')
        print("        },")
        print("    },")
    print("}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()