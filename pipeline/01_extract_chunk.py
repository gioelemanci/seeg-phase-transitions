import os
import numpy as np
from src.config import (
    TARGET_RECORDING_ID,
    PROCESSED_DIR,
    WINDOW_PRE_ONSET_SEC,
    WINDOW_POST_ONSET_SEC,
)
from src.data_loader import (
    load_metadata,
    resolve_recording_path,
    extract_transition_chunk,
)


def main():
    print(f"[START] Processing recording: {TARGET_RECORDING_ID}")

    # 1. Read metadata
    meta = load_metadata()
    if TARGET_RECORDING_ID not in meta:
        raise KeyError(f"{TARGET_RECORDING_ID} missing from README registry.")

    rec_info = meta[TARGET_RECORDING_ID]
    onset_sec = rec_info["onset_sec"]
    archive_path = resolve_recording_path(file_id=TARGET_RECORDING_ID)

    print(f"[INFO] Archive found: {archive_path}")
    print(
        f"[INFO] Patient: {rec_info['patient_id']} | Onset timestamp: {onset_sec} s"
    )

    # 2. Extract slice centered on onset [-120s, +120s]
    extracted = extract_transition_chunk(
        file_path=archive_path,
        onset_sec=onset_sec,
        pre_sec=WINDOW_PRE_ONSET_SEC,
        post_sec=WINDOW_POST_ONSET_SEC,
    )

    # 3. Save lightweight compressed archive
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_file = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )

    print(f"[INFO] Saving processed slice to: {out_file}")
    np.savez_compressed(
        out_file,
        signal=extracted["signal"],
        time=extracted["time"],
        sfreq=extracted["sfreq"],
        channels=extracted["channels"],
        onset_sec=extracted["onset_sec"],
    )

    print(
        f"[DONE] Saved chunk shape: {extracted['signal'].shape} | Time range: [{extracted['time'][0]:.1f}, {extracted['time'][-1]:.1f}] s"
    )


if __name__ == "__main__":
    main()