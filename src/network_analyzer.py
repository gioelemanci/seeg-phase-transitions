import numpy as np
import networkx as nx


def compute_dynamic_functional_connectivity(
    signal, sfreq, window_sec=2.0, step_sec=0.5, abs_val=False
):
    """
    Computes dynamic Pearson correlation tensor W(t) across sliding windows.
    By default, abs_val=False preserves signed correlations in [-1, 1].
    """
    n_channels, n_samples = signal.shape
    win_samples = int(window_sec * sfreq)
    step_samples = int(step_sec * sfreq)

    starts = np.arange(0, n_samples - win_samples + 1, step_samples)
    n_windows = len(starts)

    W = np.zeros((n_windows, n_channels, n_channels), dtype=np.float32)
    centers_sec = np.zeros(n_windows, dtype=np.float32)

    for idx, s in enumerate(starts):
        e = s + win_samples
        segment = signal[:, s:e]

        corr = np.corrcoef(segment)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 0.0)

        if abs_val:
            corr = np.abs(corr)

        W[idx] = corr
        centers_sec[idx] = (s + win_samples / 2.0) / sfreq

    return W, centers_sec


def binarize_adjacency(W_matrix, threshold=0.50, mode="positive"):
    """
    Binarizes a single signed connectivity matrix W_matrix.
    - mode='positive': keeps cooperative in-phase links (W_ij >= threshold)
    - mode='negative': keeps anticorrelated links (W_ij <= -abs(threshold))
    - mode='abs': keeps both (|W_ij| >= threshold)
    """
    if mode == "positive":
        A = (W_matrix >= threshold).astype(int)
    elif mode == "negative":
        A = (W_matrix <= -abs(threshold)).astype(int)
    elif mode == "abs":
        A = (np.abs(W_matrix) >= threshold).astype(int)
    else:
        raise ValueError(f"Unknown binarization mode: {mode}")

    np.fill_diagonal(A, 0)
    return A


def compute_signed_global_metrics(W_tensor, pos_thresh=0.50, neg_thresh=-0.35):
    """
    Computes global positive synchronization and negative decoupling trajectories
    from the signed connectivity tensor W_tensor in [-1, 1].
    """
    n_windows, n_nodes, _ = W_tensor.shape
    triu_idx = np.triu_indices(n_nodes, k=1)
    n_pairs = len(triu_idx[0])

    mean_pos_sync = np.zeros(n_windows)
    pos_edge_density = np.zeros(n_windows)
    neg_edge_density = np.zeros(n_windows)

    for t in range(n_windows):
        vals = W_tensor[t][triu_idx]
        pos_vals = np.maximum(0.0, vals)

        mean_pos_sync[t] = np.mean(pos_vals)
        pos_edge_density[t] = np.sum(vals >= pos_thresh) / n_pairs
        neg_edge_density[t] = np.sum(vals <= neg_thresh) / n_pairs

    return {
        "mean_pos_sync": mean_pos_sync,
        "pos_edge_density": pos_edge_density,
        "neg_edge_density": neg_edge_density,
    }


def compute_percolation_metrics(W_tensor, thresholds):
    """
    Computes Giant Connected Component size S(t) and degree variance Chi(t)
    across multiple positive correlation thresholds.
    """
    n_windows, n_nodes, _ = W_tensor.shape
    giant_comp = {th: np.zeros(n_windows) for th in thresholds}
    chi = {th: np.zeros(n_windows) for th in thresholds}
    mean_k = {th: np.zeros(n_windows) for th in thresholds}

    for th in thresholds:
        for t in range(n_windows):
            A = binarize_adjacency(W_tensor[t], threshold=th, mode="positive")
            degrees = np.sum(A, axis=1)
            mean_k[th][t] = np.mean(degrees)
            chi[th][t] = np.var(degrees)

            G = nx.from_numpy_array(A)
            if G.number_of_edges() > 0:
                largest_cc = max(nx.connected_components(G), key=len)
                giant_comp[th][t] = len(largest_cc) / float(n_nodes)
            else:
                giant_comp[th][t] = 1.0 / float(n_nodes)

    return giant_comp, chi, mean_k