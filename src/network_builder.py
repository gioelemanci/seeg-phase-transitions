import numpy as np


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