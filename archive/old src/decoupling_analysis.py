import numpy as np


def compute_signed_dynamic_connectivity(data, fs, window_sec, step_sec, onset_sample):
    """
    Computes the signed Pearson correlation tensor W(t) in [-1, 1] without np.abs().
    data shape: (n_channels, n_samples)
    """
    n_channels, n_samples = data.shape
    win_samples = int(window_sec * fs)
    step_samples = int(step_sec * fs)

    starts = np.arange(0, n_samples - win_samples + 1, step_samples)
    n_windows = len(starts)

    W_signed = np.zeros((n_windows, n_channels, n_channels), dtype=np.float32)
    time_centers = np.zeros(n_windows, dtype=np.float32)

    for idx, s in enumerate(starts):
        e = s + win_samples
        segment = data[:, s:e]

        # Signed Pearson correlation matrix
        corr = np.corrcoef(segment)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 0.0)

        W_signed[idx] = corr
        center_sample = s + win_samples / 2.0
        time_centers[idx] = (center_sample - onset_sample) / fs

    return W_signed, time_centers


def analyze_anticorrelation_dynamics(W_signed, neg_threshold=-0.3, pos_threshold=0.5):
    """
    Tracks positive synchronization and negative decoupling (anticorrelation) across time.
    """
    n_windows, n_nodes, _ = W_signed.shape
    triu_idx = np.triu_indices(n_nodes, k=1)
    n_pairs = len(triu_idx[0])

    pos_density = np.zeros(n_windows)
    neg_density = np.zeros(n_windows)
    mean_neg_strength = np.zeros(n_windows)

    for t in range(n_windows):
        vals = W_signed[t][triu_idx]
        pos_links = vals >= pos_threshold
        neg_links = vals <= neg_threshold

        pos_density[t] = np.sum(pos_links) / n_pairs
        neg_density[t] = np.sum(neg_links) / n_pairs
        mean_neg_strength[t] = np.mean(np.abs(vals[neg_links])) if np.any(neg_links) else 0.0

    return {
        "pos_density": pos_density,
        "neg_density": neg_density,
        "mean_neg_strength": mean_neg_strength,
    }


def find_premonitory_decoupled_nodes(W_signed, time_centers, pre_window=(-15.0, 0.0), top_k=10):
    """
    Identifies channels showing the strongest negative correlation (decoupling)
    immediately before seizure onset (e.g., between -15s and 0s).
    """
    mask_time = (time_centers >= pre_window[0]) & (time_centers < pre_window[1])
    if not np.any(mask_time):
        raise ValueError("No time windows found in the specified pre-ictal range.")

    W_pre_onset = W_signed[mask_time]  # shape: (n_sub_win, n_nodes, n_nodes)

    # Isolate negative weights only: set positive weights to 0
    W_neg_only = np.where(W_pre_onset < 0, W_pre_onset, 0.0)

    # Compute each node's average negative strength across the pre-onset window
    # More negative = stronger decoupling from the rest of the network
    node_decoupling_score = np.mean(np.sum(W_neg_only, axis=2), axis=0) / (W_signed.shape[1] - 1)

    # Sort nodes from most anticorrelated (most negative score) to least
    ranked_indices = np.argsort(node_decoupling_score)
    top_nodes = ranked_indices[:top_k]

    return top_nodes, node_decoupling_score