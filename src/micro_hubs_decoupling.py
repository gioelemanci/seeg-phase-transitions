import numpy as np
import scipy.linalg as la
from src.network_analyzer import binarize_adjacency


def compute_binary_leading_eigenvector(A):
    """
    Computes the leading eigenvector (Perron-Frobenius centrality v_1)
    of a binary symmetric adjacency matrix A, normalized via L1 norm.
    """
    if np.sum(A) == 0:
        return np.zeros(A.shape[0], dtype=np.float64)

    eigvals, eigvecs = la.eigh(A.astype(np.float64))
    leading_idx = np.argmax(eigvals)
    v1 = np.abs(eigvecs[:, leading_idx])
    norm = np.sum(v1)
    return v1 / norm if norm > 0 else v1


def compute_dynamic_node_metrics(W_tensor, pos_threshold=0.50):
    """
    Computes time-resolved microscopic node metrics across all sliding windows:
    - v1_series: Binary eigenvector centrality on cooperative links (W_ij >= pos_threshold)
    - pos_strength: Mean positive correlation of each node with the rest of the network
    - neg_strength: Mean negative correlation magnitude (decoupling) of each node
    - signed_mean: Overall mean signed correlation of each node
    """
    n_windows, n_nodes, _ = W_tensor.shape

    v1_series = np.zeros((n_windows, n_nodes), dtype=np.float64)
    pos_strength = np.zeros((n_windows, n_nodes), dtype=np.float64)
    neg_strength = np.zeros((n_windows, n_nodes), dtype=np.float64)
    signed_mean = np.zeros((n_windows, n_nodes), dtype=np.float64)

    for t in range(n_windows):
        W = W_tensor[t]
        A_pos = binarize_adjacency(W, threshold=pos_threshold, mode="positive")
        v1_series[t] = compute_binary_leading_eigenvector(A_pos)

        W_pos = np.where(W > 0, W, 0.0)
        W_neg = np.where(W < 0, -W, 0.0)  # Positive magnitude of negative correlations

        pos_strength[t] = np.sum(W_pos, axis=1) / (n_nodes - 1)
        neg_strength[t] = np.sum(W_neg, axis=1) / (n_nodes - 1)
        signed_mean[t] = np.sum(W, axis=1) / (n_nodes - 1)

    return {
        "v1_series": v1_series,
        "pos_strength": pos_strength,
        "neg_strength": neg_strength,
        "signed_mean": signed_mean,
    }


def evaluate_epoch_node_roles(node_metrics, time_centers, epochs):
    """
    Evaluates statistical node roles across three physiological epochs:
    1. Baseline epoch: reference physiological state
    2. Premonitory epoch: pre-ictal decoupling window (anticorrelation isolation)
    3. Onset epoch: critical seizure recruitment window
    """
    v1 = node_metrics["v1_series"]
    neg_str = node_metrics["neg_strength"]

    mask_base = (time_centers >= epochs["baseline"][0]) & (time_centers <= epochs["baseline"][1])
    mask_prem = (time_centers >= epochs["premonitory"][0]) & (time_centers < epochs["premonitory"][1])
    mask_onset = (time_centers >= epochs["onset"][0]) & (time_centers <= epochs["onset"][1])

    if not (np.any(mask_base) and np.any(mask_prem) and np.any(mask_onset)):
        raise ValueError("One or more statistical epochs do not overlap with time_centers.")

    # Baseline statistics for Eigenvector Centrality
    v1_base_mean = np.mean(v1[mask_base], axis=0)
    v1_base_std = np.std(v1[mask_base], axis=0) + 1e-6  # Avoid division by zero

    # Onset statistics for Eigenvector Centrality
    v1_onset_mean = np.mean(v1[mask_onset], axis=0)

    # Robust Epoch-Averaged Centrality Shift and Z-score
    delta_v1_epoch = v1_onset_mean - v1_base_mean
    z_score_v1 = delta_v1_epoch / v1_base_std

    # Premonitory Decoupling Score (mean negative correlation magnitude in [-15s, 0s])
    premonitory_decoupling = np.mean(neg_str[mask_prem], axis=0)
    baseline_decoupling = np.mean(neg_str[mask_base], axis=0)
    decoupling_gain = premonitory_decoupling - baseline_decoupling

    return {
        "v1_base_mean": v1_base_mean,
        "v1_onset_mean": v1_onset_mean,
        "delta_v1_epoch": delta_v1_epoch,
        "z_score_v1": z_score_v1,
        "premonitory_decoupling": premonitory_decoupling,
        "decoupling_gain": decoupling_gain,
    }