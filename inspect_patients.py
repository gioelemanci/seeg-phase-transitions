import os
import numpy as np
import pandas as pd
from src.config import PROCESSED_DIR, OUTPUTS_DIR, TARGET_RECORDING_ID

def inspect_patient_comprehensive(recording_id):
    """Extracts technical metadata, signal statistics, and connectivity metrics."""
    record = {"recording_id": recording_id}
    
    # 1. Load processed chunk data
    chunk_path = os.path.join(PROCESSED_DIR, f"{recording_id}_transition_chunk.npz")
    if os.path.exists(chunk_path):
        try:
            data = np.load(chunk_path, allow_pickle=True)
            if "signal" in data:
                signal = data["signal"]
                record["n_channels"] = signal.shape[0]
                record["n_samples"] = signal.shape[1]
                record["signal_mean_var"] = float(np.mean(np.var(signal, axis=1)))
            if "sfreq" in data:
                sfreq = float(data["sfreq"])
                record["sfreq"] = sfreq
            if "time" in data:
                time_arr = data["time"]
                record["duration_sec"] = float(time_arr[-1] - time_arr[0])
        except Exception as e:
            print(f"[WARNING] Error reading chunk for {recording_id}: {e}")
            
    # 2. Load dynamic connectivity data (if already computed by script 02)
    conn_path = os.path.join(OUTPUTS_DIR, f"{recording_id}_dyn_connectivity.npz")
    if os.path.exists(conn_path):
        try:
            conn_data = np.load(conn_path, allow_pickle=True)
            if "W" in conn_data:
                W = conn_data["W"] # Shape: (n_windows, n_channels, n_channels)
                n_nodes = W.shape[1]
                order_params = np.sum(W, axis=(1, 2)) / (n_nodes * (n_nodes - 1))
                record["mean_global_sync"] = float(np.mean(order_params))
                record["max_global_sync"] = float(np.max(order_params))
        except Exception as e:
            print(f"[WARNING] Error reading connectivity for {recording_id}: {e}")
            
    return record

def main():
    print(f"Current TARGET_RECORDING_ID in config: {TARGET_RECORDING_ID}")
    
    if not os.path.exists(PROCESSED_DIR):
        print(f"[ERROR] Processed directory not found: {PROCESSED_DIR}")
        return

    print(f"\n[INFO] Scanning and extracting comprehensive metadata...")
    patient_records = []
    
    # Scan processed directory for valid IDs
    for fname in os.listdir(PROCESSED_DIR):
        if fname.endswith("_transition_chunk.npz"):
            recording_id = fname.replace("_transition_chunk.npz", "")
            record = inspect_patient_comprehensive(recording_id)
            patient_records.append(record)
                
    if patient_records:
        df_metadata = pd.DataFrame(patient_records)
        
        # Identify group prefix (e.g., DB vs DQ)
        df_metadata["group"] = df_metadata["recording_id"].apply(lambda x: x[:2] if isinstance(x, str) else "Unknown")
        
        # Reorder columns for better readability
        cols = ["recording_id", "group", "n_channels", "sfreq", "duration_sec", 
                "signal_mean_var", "mean_global_sync", "max_global_sync"]
        existing_cols = [c for c in cols if c in df_metadata.columns]
        df_metadata = df_metadata[existing_cols]
        
        print("\n" + "="*80)
        print(" COMPREHENSIVE PATIENT METADATA TABLE ")
        print("="*80)
        print(df_metadata.to_string(index=False))
        print("="*80)
        
        # Save to CSV
        out_csv = os.path.join(OUTPUTS_DIR, "patients_comprehensive_metadata.csv")
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        df_metadata.to_csv(out_csv, index=False)
        print(f"\n[SUCCESS] Comprehensive table saved to: {out_csv}")
    else:
        print("[WARNING] No records found.")

if __name__ == "__main__":
    main()