import os
import numpy as np
from src.config import DATA_DIR, README_PATH, ONSET_OVERRIDES_SEC


def load_metadata(readme_path=README_PATH):
    """Parses the README file and applies manual onset overrides if defined in config.py."""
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
                rec_id = parts[1]
                clinical_onset = float(parts[2])
                final_onset = ONSET_OVERRIDES_SEC.get(rec_id, clinical_onset)

                metadata[rec_id] = {
                    "patient_id": parts[0],
                    "onset_sec": final_onset,
                    "clinical_onset_sec": clinical_onset,
                }
    return metadata


def resolve_recording_path(data_dir=DATA_DIR, file_id="DB470450"):
    """Finds the full path of the .npz archive corresponding to file_id."""
    for entry in os.listdir(data_dir):
        if file_id in entry and entry.endswith(".npz"):
            return os.path.join(data_dir, entry)
    raise FileNotFoundError(f"No archive containing '{file_id}' found in {data_dir}.")


def extract_transition_chunk(
    file_path, onset_sec, pre_sec=120.0, post_sec=120.0
):
    """Loads a slice centered on the seizure onset using memory mapping,

    applies channel-wise z-score normalization, and returns the chunk.
    """
    data = np.load(file_path, mmap_mode="r")

    # Autodetect sampling rate
    sfreq = 1000.0
    for key in ["sfreq", "fs", "srate"]:
        if key in data.files:
            sfreq = float(data[key])
            break

    signal_key = data.files[0]
    signal_arr = data[signal_key]
    channel_names = (
        data["channels"] if "channels" in data.files else np.array([])
    )

    # Force format to (channels, samples)
    if signal_arr.shape[0] > signal_arr.shape[1]:
        signal_arr = signal_arr.T

    total_channels, total_samples = signal_arr.shape

    start_sample = max(0, int((onset_sec - pre_sec) * sfreq))
    end_sample = min(total_samples, int((onset_sec + post_sec) * sfreq))

    # Pull the window into memory
    print(f"[INFO] Loading samples [{start_sample}:{end_sample}] into RAM...")
    raw_chunk = np.array(signal_arr[:, start_sample:end_sample], dtype=np.float64)

    # Filter out non-intracranial channels (POL, ECG, MK)
    if len(channel_names) > 0:
        valid_indices = [
            i for i, ch in enumerate(channel_names) 
            if "POL" not in str(ch).upper() and "ECG" not in str(ch).upper() and "MK" not in str(ch).upper()
        ]
        # Apply the valid indices to channel names and raw_chunk
        dropped_count = total_channels - len(valid_indices)
        if dropped_count > 0:
            print(f"[INFO] Dropped {dropped_count} non-intracranial channels (POL/ECG/MK). Keeping {len(valid_indices)} channels.")
            raw_chunk = raw_chunk[valid_indices, :]
            channel_names = channel_names[valid_indices]

    # Channel-wise standard z-score: (x - mean) / std
    print("[INFO] Computing channel-wise z-score normalization...")
    means = np.mean(raw_chunk, axis=1, keepdims=True)
    stds = np.std(raw_chunk, axis=1, keepdims=True)
    stds[stds == 0] = 1.0  # Avoid zero-division on flat channels
    normalized_chunk = (raw_chunk - means) / stds

    relative_time = (np.arange(start_sample, end_sample) - int(onset_sec * sfreq)) / sfreq

    return {
        "signal": normalized_chunk,
        "time": relative_time,
        "sfreq": sfreq,
        "channels": channel_names,
        "onset_sec": onset_sec,
    }