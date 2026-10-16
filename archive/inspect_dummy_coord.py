import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

# ==========================================
# 1. SYNTHETIC DATASET GENERATION (CSV)
# ==========================================
def generate_dummy_seeg_coords(filename="dummy_coordinates.csv", n_channels=247):
    """
    Simulates 3D coordinates of sEEG channels grouped by electrode shafts.
    In sEEG, contacts along the same shaft are spaced approximately 1.5 - 2.0 mm apart along a straight line.
    """
    print(f"[INFO] Generating synthetic coordinates for {n_channels} channels...")
    
    channels = []
    x, y, z = [], [], []
    
    contacts_per_shaft = 12
    n_shafts = int(np.ceil(n_channels / contacts_per_shaft))
    
    ch_idx = 1
    for s in range(n_shafts):
        # Electrode cortical entry point (random location within cranial bounding box in mm)
        start_pos = np.array([
            np.random.uniform(-70, 70),   # X: Left-Right
            np.random.uniform(-100, 70),  # Y: Posterior-Anterior
            np.random.uniform(-50, 70)    # Z: Inferior-Superior
        ])
        
        # Inward trajectory vector pointing approximately toward the brain center
        direction = -start_pos / np.linalg.norm(start_pos)
        
        # Inter-contact spacing (e.g., 2.0 mm)
        spacing = 2.0 
        
        for c in range(contacts_per_shaft):
            if ch_idx > n_channels:
                break
            
            pos = start_pos + direction * (c * spacing)
            
            channels.append(f"CH_{ch_idx:03d}")
            x.append(pos[0])
            y.append(pos[1])
            z.append(pos[2])
            
            ch_idx += 1
            
    df = pd.DataFrame({'channel': channels, 'x': x, 'y': y, 'z': z})
    df.to_csv(filename, index=False)
    print(f"[INFO] File '{filename}' successfully generated.\n")
    return df

# ==========================================
# 2. SPATIOTEMPORAL CONNECTIVITY ANALYSIS
# ==========================================
def analyze_spatial_connectivity(csv_file):
    # A. Load coordinates
    df = pd.read_csv(csv_file)
    coords = df[['x', 'y', 'z']].values
    n_nodes = len(df)
    
    # B. Compute Euclidean Distance Matrix (in millimeters)
    print("[INFO] Computing pairwise Euclidean distance matrix...")
    dist_array = pdist(coords, metric='euclidean')
    D = squareform(dist_array) # N x N distance matrix
    
    # C. Simulate baseline pre-ictal connectivity tensor W(t)
    # Assumes correlation decays exponentially with physical distance during physiological baseline
    print("[INFO] Simulating functional correlation matrix W...")
    W = np.exp(-D / 20.0) + np.random.normal(0, 0.05, size=(n_nodes, n_nodes))
    np.fill_diagonal(W, 1.0)
    
    # D. Volume Conduction Spatial Filter
    # Set weights to zero for contiguous contacts below threshold (e.g., < 15 mm)
    threshold_mm = 15.0
    W_filtered = W.copy()
    
    # Boolean mask for proximity filter (excluding self-connections D == 0)
    mask_close_contacts = (D < threshold_mm) & (D > 0)
    W_filtered[mask_close_contacts] = 0.0
    
    print(f"[INFO] Filtered spurious links for distances < {threshold_mm} mm (Volume Conduction mitigation).")

    # E. Correlation vs. Distance Scatterplot
    print("[INFO] Generating diagnostic figures...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Extract upper triangular indices to prevent duplicate plotting of symmetric pairs
    triu_idx = np.triu_indices(n_nodes, k=1)
    d_values = D[triu_idx]
    w_values = W[triu_idx]
    w_filt_values = W_filtered[triu_idx]
    
    # Subplot 1: Raw Functional Connectivity
    axes[0].scatter(d_values, w_values, alpha=0.1, s=2, color='blue')
    axes[0].set_title("Pre-Ictal: Correlation vs. Distance (Raw)")
    axes[0].set_xlabel("Euclidean Distance $D_{ij}$ (mm)")
    axes[0].set_ylabel("Pearson Correlation $W_{ij}$")
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Subplot 2: Filtered Functional Connectivity
    axes[1].scatter(d_values, w_filt_values, alpha=0.1, s=2, color='red')
    axes[1].axvline(x=threshold_mm, color='black', linestyle='--', label=f'Cut-off {threshold_mm} mm')
    axes[1].set_title("After Volume Conduction Spatial Filter")
    axes[1].set_xlabel("Euclidean Distance $D_{ij}$ (mm)")
    axes[1].set_ylabel("Pearson Correlation $W_{ij}$ (Filtered)")
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Generate CSV archive
    generate_dummy_seeg_coords(filename="dummy_coordinates.csv", n_channels=247)
    
    # Execute spatial analysis
    analyze_spatial_connectivity(csv_file="dummy_coordinates.csv")