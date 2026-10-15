import os
import matplotlib.pyplot as plt
import numpy as np


def parse_metadata(readme_path):
    """Parses the README file into a dictionary indexed by file key."""
    print(f"[INFO] Reading metadata from: {readme_path}")
    metadata = {}
    if not os.path.exists(readme_path):
        raise FileNotFoundError(f"Metadata file not found: {readme_path}")

    with open(readme_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue
            parts = [p.strip() for p in clean.split(",")]
            if len(parts) >= 3:
                metadata[parts[1]] = {
                    "patient_id": parts[0],
                    "onset_sec": float(parts[2]),
                }
    print(f"[INFO] Parsed metadata for {len(metadata)} recordings.")
    return metadata


def find_matching_file(data_folder, file_id):
    """Finds the actual filename that contains the file_id substring."""
    print(f"[INFO] Searching for file containing '{file_id}' in '{data_folder}'...")
    for f in os.listdir(data_folder):
        if file_id in f and f.endswith(".npz"):
            resolved = os.path.join(data_folder, f)
            print(f"[INFO] Matched file: {resolved}")
            return resolved
    raise FileNotFoundError(
        f"No .npz file matching key '{file_id}' found in {data_folder}."
    )


def inspect_seeg_file(file_path):
    """Inspects array contents and dimensions without loading everything to RAM."""
    print("[INFO] Opening archive in read-only memory-mapped mode...")
    data = np.load(file_path, mmap_mode="r")
    print("=" * 60)
    print(f"File: {os.path.basename(file_path)}")
    print(f"Archive keys: {data.files}")
    print("=" * 60)

    for key in data.files:
        val = data[key]
        if hasattr(val, "shape"):
            print(
                f"Key: '{key:<18}' | Shape: {str(val.shape):<20} | Dtype: {val.dtype}"
            )
        else:
            print(f"Key: '{key:<18}' | Content: {val}")
    print("=" * 60)
    return data


def plot_transition_window(
    file_path, onset_sec, window_sec=30, sfreq=1000, channels=(0, 5, 10, 15, 20)
):
    """Plots normalized signal traces centered on the seizure onset."""
    print("[INFO] Preparing window extraction...")
    data = np.load(file_path, mmap_mode="r")

    # Autodetect sampling rate if stored in archive
    for candidate in ["fs", "sfreq", "srate", "sampling_rate"]:
        if candidate in data.files:
            sfreq = float(data[candidate])
            print(f"[INFO] Autodetected sampling rate: {sfreq} Hz")
            break

    signal_key = data.files[0]
    signal_arr = data[signal_key]

    # Detect orientation: force format to (channels, time)
    if signal_arr.shape[0] > signal_arr.shape[1]:
        axis_channels, axis_time = 1, 0
    else:
        axis_channels, axis_time = 0, 1

    total_channels = signal_arr.shape[axis_channels]
    total_samples = signal_arr.shape[axis_time]
    duration_sec = total_samples / sfreq

    print(
        f"[INFO] Array configuration: {total_channels} channels, {total_samples} samples (~{duration_sec:.1f} s)"
    )

    start_idx = max(0, int((onset_sec - window_sec) * sfreq))
    end_idx = min(total_samples, int((onset_sec + window_sec) * sfreq))

    valid_channels = [ch for ch in channels if ch < total_channels]
    if not valid_channels:
        raise ValueError(
            f"Requested channels {channels} exceed total channels ({total_channels})."
        )

    print(
        f"[INFO] Slicing samples [{start_idx} : {end_idx}] for channels {valid_channels}..."
    )

    # Slice chunk into memory
    if axis_channels == 0:
        chunk = signal_arr[valid_channels, start_idx:end_idx]
    else:
        chunk = signal_arr[start_idx:end_idx, valid_channels].T

    print(f"[INFO] Extracted chunk shape: {chunk.shape}. Normalizing traces...")

    time_axis = (np.arange(start_idx, end_idx) - int(onset_sec * sfreq)) / sfreq

    plt.figure(figsize=(14, 7))
    for i, ch_idx in enumerate(valid_channels):
        trace = chunk[i]
        std_val = np.std(trace)
        norm_trace = trace / (std_val + 1e-8) if std_val > 0 else trace
        plt.plot(time_axis, norm_trace + i * 6, label=f"Channel {ch_idx}")

    plt.axvline(
        0,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Onset (t = {onset_sec}s)",
    )
    plt.xlabel("Time relative to onset (seconds)")
    plt.ylabel("Normalized amplitude (offset)")
    plt.title(
        f"Pre-ictal to Ictal Transition Window | {os.path.basename(file_path)}"
    )
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    print("[INFO] Rendering plot window...")
    plt.show()
    print("[INFO] Plot closed. Done.")


if __name__ == "__main__":
    data_folder = "CN data"
    readme_path = os.path.join(data_folder, "README.txt")
    target_key = "DB470450"

    print("[START] Starting sEEG inspection pipeline...")
    metadata = parse_metadata(readme_path)

    if target_key in metadata:
        info = metadata[target_key]
        resolved_file = find_matching_file(data_folder, target_key)

        print(
            f"[INFO] Selected Target: {target_key} | Patient: {info['patient_id']} | Onset: {info['onset_sec']}s"
        )

        inspect_seeg_file(resolved_file)

        plot_transition_window(
            file_path=resolved_file,
            onset_sec=info["onset_sec"],
            window_sec=30,
            sfreq=1000,
            channels=[0, 5, 10, 15, 20],
        )
    else:
        print(f"[ERROR] Key '{target_key}' not found in {readme_path}")