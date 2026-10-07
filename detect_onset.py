import os
import numpy as np
from src.config import DATA_DIR, README_PATH
from src.data_loader import load_metadata, resolve_recording_path

def detect_true_onset(file_path, readme_onset_sec, window_sec=2.0):
    """
    Loads a heavy .npz file using memory mapping, computes rolling RMS energy 
    across the entire timeline efficiently, and finds the sharpest energy transition.
    """
    print(f"[INFO] Opening file via memory-mapping (low RAM usage): {os.path.basename(file_path)}")
    data = np.load(file_path, mmap_mode="r")
    
    # Auto-detect signal key and sampling rate
    signal_key = data.files[0]
    signal_arr = data[signal_key]
    
    sfreq = 1000.0
    for key in ["sfreq", "fs", "srate"]:
        if key in data.files:
            sfreq = float(data[key])
            break
            
    # Force shape to (channels, samples)
    if signal_arr.shape[0] > signal_arr.shape[1]:
        signal_arr = signal_arr.T
        
    n_channels, total_samples = signal_arr.shape
    total_duration = total_samples / sfreq
    print(f"[INFO] Channels: {n_channels} | Total Duration: {total_duration:.1f} s | sfreq: {sfreq} Hz")
    
    # To save RAM and speed up, we compute the energy profile using downsampled blocks or sliding window variance.
    # Let's compute downsampled RMS energy with a step of 1 second (or 0.5s)
    step_samples = int(window_sec * sfreq)
    n_steps = total_samples // step_samples
    
    print("[INFO] Scanning timeline for energy spikes (seizure recruitment)...")
    energy_profile = np.zeros(n_steps)
    
    for i in range(n_steps):
        start = i * step_samples
        end = start + step_samples
        # Load only this small chunk into memory
        chunk = signal_arr[:, start:end].astype(np.float32)
        # RMS energy across channels for this time window
        energy_profile[i] = np.mean(np.sqrt(np.mean(chunk**2, axis=1)))
        
    # Time axis for the energy profile
    time_axis = np.arange(n_steps) * window_sec
    
    # Heuristic to find seizure onset: 
    # Look for the maximum gradient or the highest sustained energy peak relative to baseline, or look around the neighborhood of the README onset (e.g., +/- 60 seconds).
    
    # Let's restrict the search around a reasonable window if README onset is trusted within a margin, otherwise look globally for the most prominent burst.
    # Here we look globally for the maximum derivative/peak of energy:
    smoothed_energy = np.convolve(energy_profile, np.ones(5)/5, mode='valid') # smooth out noise
    peak_idx = np.argmax(smoothed_energy)
    detected_onset_sec = time_axis[peak_idx]
    
    return readme_onset_sec, detected_onset_sec, total_duration

def main():
    metadata = load_metadata(README_PATH)
    
    print("="*70)
    print(f"{'RECORDING ID':<15} | {'README ONSET (s)':<18} | {'DETECTED ONSET (s)':<20} | {'DIFF (s)'}")
    print("="*70)
    
    # Test on a few files (or loop through all available in metadata)
    for recording_id in metadata.keys():
        try:
            file_path = resolve_recording_path(data_dir=DATA_DIR, file_id=recording_id)
            readme_onset = metadata[recording_id]["onset_sec"]
            
            readme_t, detected_t, duration = true_onset = detect_true_onset(file_path, readme_onset)
            diff = detected_t - readme_t
            
            print(f"{recording_id:<15} | {readme_t:<18.1f} | {detected_t:<20.1f} | {diff:+.1f}s")
            
        except FileNotFoundError:
            # Skip if raw .npz file is not locally present
            continue
        except Exception as e:
            print(f"Error processing {recording_id}: {e}")
            
    print("="*70)

if __name__ == "__main__":
    main()