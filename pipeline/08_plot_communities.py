import os
import numpy as np
import matplotlib.pyplot as plt
from src.config import OUTPUTS_DIR, TARGET_RECORDING_ID, SNAPSHOT_TIMES, DEFAULT_THRESHOLD
from src.community_metrics import plot_network_communities

def main():
    print("[INFO] Starting topological community visualization...")
    
    # 1. Load the dynamic connectivity tensor
    in_file = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz")
    if not os.path.exists(in_file):
        raise FileNotFoundError(f"Run 02_run_percolation.py first! Missing: {in_file}")
        
    data = np.load(in_file)
    W_tensor = data["W"]
    time_centers = data["time"]
    
    # 2. Select three representative snapshots: Pre-ictal, Onset, and Ictal
    t_pre = SNAPSHOT_TIMES["pre_ictal"]
    t_onset = SNAPSHOT_TIMES["onset"]
    t_ict = SNAPSHOT_TIMES["ictal"]
    
    idx_pre = np.argmin(np.abs(time_centers - t_pre))
    idx_onset = np.where(time_centers >= t_onset)[0][0]
    idx_ict = np.argmin(np.abs(time_centers - t_ict))
    
    print(f"[INFO] Selected Pre-ictal window at t = {time_centers[idx_pre]:.1f} s")
    print(f"[INFO] Selected Onset window at t = {time_centers[idx_onset]:.1f} s")
    print(f"[INFO] Selected Ictal window at t = {time_centers[idx_ict]:.1f} s")
    
    # 3. Create the side-by-side figure (1 row, 3 columns)
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle("Topological Network Reorganization at Seizure Onset (Kamada-Kawai Layout)", fontsize=18)
    
    # Plot Pre-ictal Network
    print("[INFO] Computing layout for Pre-ictal network (this may take a few seconds)...")
    plot_network_communities(
        W=W_tensor[idx_pre], 
        time_sec=time_centers[idx_pre], 
        threshold=DEFAULT_THRESHOLD, 
        ax=axes[0], 
        title_suffix="Pre-ictal Phase: Highly Segregated"
    )
    
    # Plot Onset Network
    print("[INFO] Computing layout for Onset network...")
    plot_network_communities(
        W=W_tensor[idx_onset], 
        time_sec=time_centers[idx_onset], 
        threshold=DEFAULT_THRESHOLD, 
        ax=axes[1], 
        title_suffix="Seizure Onset: Transition Phase"
    )
    
    # Plot Ictal Network
    print("[INFO] Computing layout for Ictal network...")
    plot_network_communities(
        W=W_tensor[idx_ict], 
        time_sec=time_centers[idx_ict], 
        threshold=DEFAULT_THRESHOLD, 
        ax=axes[2], 
        title_suffix="Ictal Phase: Giant Component Emergence"
    )
    
    # 4. Save and Show the result
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to fit main title
    
    out_plot = os.path.join(OUTPUTS_DIR, f"community_topology.png")
    plt.savefig(out_plot, dpi=300, bbox_inches='tight')
    print(f"[DONE] Topological community plot saved to: {out_plot}")
    
    plt.show()

if __name__ == "__main__":
    main()