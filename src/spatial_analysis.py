import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def load_distance_matrix(csv_path, expected_n_nodes=None):
    """
    Loads 3D channel coordinates from a CSV file and computes the pairwise
    Euclidean distance matrix in millimeters.
    """
    df = pd.read_csv(csv_path)
    if expected_n_nodes is not None and len(df) != expected_n_nodes:
        df = df.iloc[:expected_n_nodes]

    coords = df[["x", "y", "z"]].values
    dist_vec = pdist(coords, metric="euclidean")
    dist_matrix = squareform(dist_vec)
    return dist_matrix


def compute_contact_overlap(A_functional, D_matrix, distance_cutoff_mm=15.0):
    """
    Compares a binary functional adjacency matrix A_functional with a spatial
    contact map defined by D_ij <= distance_cutoff_mm.
    Returns Jaccard similarity and the fraction of short-range active links.
    """
    n_nodes = A_functional.shape[0]
    triu_idx = np.triu_indices(n_nodes, k=1)

    func_links = A_functional[triu_idx] > 0
    spatial_links = D_matrix[triu_idx] <= distance_cutoff_mm

    intersection = np.logical_and(func_links, spatial_links).sum()
    union = np.logical_or(func_links, spatial_links).sum()

    jaccard = intersection / union if union > 0 else 0.0
    fraction_short = intersection / func_links.sum() if func_links.sum() > 0 else 0.0

    return {
        "jaccard_overlap": float(jaccard),
        "fraction_short_range": float(fraction_short),
        "total_active_links": int(func_links.sum()),
    }


def compute_spatial_range_dynamics(W_tensor, D_matrix, distance_cutoff_mm=15.0, pos_threshold=0.50):
    """
    Tracks the temporal evolution of short-range vs. long-range positive
    connectivity across all sliding windows.
    """
    n_windows, n_nodes, _ = W_tensor.shape
    triu_idx = np.triu_indices(n_nodes, k=1)

    distances = D_matrix[triu_idx]
    short_mask = distances <= distance_cutoff_mm
    long_mask = distances > distance_cutoff_mm

    n_short_pairs = np.sum(short_mask)
    n_long_pairs = np.sum(long_mask)

    short_density = np.zeros(n_windows)
    long_density = np.zeros(n_windows)
    mean_pos_short = np.zeros(n_windows)
    mean_pos_long = np.zeros(n_windows)

    for t in range(n_windows):
        weights = W_tensor[t][triu_idx]
        pos_weights = np.maximum(0.0, weights)

        if n_short_pairs > 0:
            short_density[t] = np.sum(weights[short_mask] >= pos_threshold) / n_short_pairs
            mean_pos_short[t] = np.mean(pos_weights[short_mask])

        if n_long_pairs > 0:
            long_density[t] = np.sum(weights[long_mask] >= pos_threshold) / n_long_pairs
            mean_pos_long[t] = np.mean(pos_weights[long_mask])

    return {
        "short_density": short_density,
        "long_density": long_density,
        "mean_pos_short": mean_pos_short,
        "mean_pos_long": mean_pos_long,
    }


def partition_short_long_range(W_matrix, D_matrix, distance_cutoff_mm=15.0):
    """
    Partitions pairwise correlations of a single (or epoch-averaged) matrix W_matrix
    into short-range and long-range regimes based on Euclidean distance.
    """
    n_nodes = W_matrix.shape[0]
    triu_idx = np.triu_indices(n_nodes, k=1)

    distances = D_matrix[triu_idx]
    weights = W_matrix[triu_idx]
    pos_weights = np.maximum(0.0, weights)

    short_mask = distances <= distance_cutoff_mm
    long_mask = distances > distance_cutoff_mm

    return {
        "distances_all": distances,
        "weights_all": weights,
        "mean_pos_short": float(np.mean(pos_weights[short_mask])) if short_mask.any() else 0.0,
        "mean_pos_long": float(np.mean(pos_weights[long_mask])) if long_mask.any() else 0.0,
    }