import numpy as np
import networkx as nx


def compute_dynamic_functional_connectivity(
    signal, sfreq, window_sec=2.0, step_sec=0.5, abs_val=True
):
    """Computes time-resolved Pearson correlation matrices across sliding windows.

    Parameters:
    -----------
    signal : np.ndarray, shape (N_channels, N_samples)
        Standardized multichannel time-series.
    sfreq : float
        Sampling frequency (Hz).
    window_sec : float
        Duration of each temporal window (seconds).
    step_sec : float
        Step displacement between successive windows (seconds).
    abs_val : bool
        If True, takes the absolute value |r_ij| of correlations.

    Returns:
    --------
    W : np.ndarray, shape (K_windows, N_channels, N_channels)
        3D tensor of dynamic weighted adjacency matrices.
    window_centers : np.ndarray, shape (K_windows,)
        Relative time center for each window.
    """
    n_channels, n_samples = signal.shape
    w_samples = int(window_sec * sfreq)
    step_samples = int(step_sec * sfreq)

    # Compute window starting indices
    start_indices = np.arange(0, n_samples - w_samples + 1, step_samples)
    n_windows = len(start_indices)

    print(
        f"[INFO] Computing dynamic connectivity across {n_windows} windows (N={n_channels})..."
    )

    W = np.zeros((n_windows, n_channels, n_channels), dtype=np.float32)
    window_centers = np.zeros(n_windows, dtype=np.float32)

    for idx, s_idx in enumerate(start_indices):
        e_idx = s_idx + w_samples
        chunk = signal[:, s_idx:e_idx]

        # Pearson correlation matrix between all pairs
        corr = np.corrcoef(chunk)

        # Handle NaNs if a channel has zero variance in that window
        corr = np.nan_to_num(corr, nan=0.0)

        if abs_val:
            corr = np.abs(corr)

        # Eliminate self-loops
        np.fill_diagonal(corr, 0.0)

        W[idx] = corr.astype(np.float32)
        window_centers[idx] = (s_idx + e_idx) / (2.0 * sfreq)

    return W, window_centers


def binarize_adjacency(W, threshold=0.65):
    """Applies a hard threshold to produce binary adjacency matrices A_ij = Theta(W_ij - theta)."""
    A = (W >= threshold).astype(np.uint8)
    return A

def compute_percolation_metrics(W_tensor, thresholds=[0.5, 0.6, 0.7]):
    """
    Computes:
    1. Size of the Giant Connected Component S(t) = N_giant / N
    2. Topological Susceptibility chi(t) = Var(k_i)
    """
    n_windows, n_nodes, _ = W_tensor.shape
    
    giant_components = {th: np.zeros(n_windows) for th in thresholds}
    susceptibility = {th: np.zeros(n_windows) for th in thresholds}
    mean_strength = np.zeros(n_windows)

    print(f"[INFO] Running percolation analysis across {n_windows} windows...")

    for t_idx in range(n_windows):
        W = W_tensor[t_idx]
        # Node strength (weighted degree)
        k = np.sum(W, axis=1)
        mean_strength[t_idx] = np.mean(k)

        for th in thresholds:
            # Binarize adjacency: A_ij = 1 if W_ij >= th
            A = binarize_adjacency(W, threshold=th)
            np.fill_diagonal(A, 0)
            
            # Build graph
            G = nx.from_numpy_array(A)
            
            # Giant connected component size
            if G.number_of_edges() > 0:
                components = list(nx.connected_components(G))
                largest_cc = len(max(components, key=len))
                giant_components[th][t_idx] = largest_cc / n_nodes
            else:
                giant_components[th][t_idx] = 1.0 / n_nodes
            
            # Degree fluctuations (Susceptibility)
            degrees = [d for _, d in G.degree()]
            susceptibility[th][t_idx] = np.var(degrees)

    return giant_components, susceptibility, mean_strength

