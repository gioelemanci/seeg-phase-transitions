import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def load_distance_matrix(csv_path, expected_n_nodes=None):
    """
    Loads channel 3D coordinates from CSV and returns the Euclidean distance matrix.
    Optionally truncates or validates matching with expected network size.
    """
    df = pd.read_csv(csv_path)
    if expected_n_nodes is not None and len(df) != expected_n_nodes:
        # Match channel dimension if coordinate file has different length
        df = df.iloc[:expected_n_nodes]
    
    coords = df[["x", "y", "z"]].values
    dist_vec = pdist(coords, metric="euclidean")
    dist_matrix = squareform(dist_vec)
    return dist_matrix


def compute_contact_overlap(A_functional, D_matrix, distance_cutoff_mm=20.0):
    """
    Compares functional binary network A with structural contact map (D < distance_cutoff_mm).
    Returns Jaccard similarity and structural link retention fraction.
    """
    n_nodes = A_functional.shape[0]
    triu_idx = np.triu_indices(n_nodes, k=1)

    func_links = A_functional[triu_idx] > 0
    spatial_links = (D_matrix[triu_idx] <= distance_cutoff_mm)

    intersection = np.logical_and(func_links, spatial_links).sum()
    union = np.logical_or(func_links, spatial_links).sum()

    jaccard = intersection / union if union > 0 else 0.0
    fraction_short_range = intersection / func_links.sum() if func_links.sum() > 0 else 0.0

    return {
        "jaccard_overlap": float(jaccard),
        "fraction_short_range": float(fraction_short_range),
        "total_active_links": int(func_links.sum()),
    }


def partition_short_long_range(W_matrix, D_matrix, distance_cutoff_mm=25.0):
    """
    Partitions the weighted connectivity values into short-range and long-range pairs.
    """
    n_nodes = W_matrix.shape[0]
    triu_idx = np.triu_indices(n_nodes, k=1)

    distances = D_matrix[triu_idx]
    weights = W_matrix[triu_idx]

    short_mask = distances <= distance_cutoff_mm
    long_mask = distances > distance_cutoff_mm

    return {
        "distances_short": distances[short_mask],
        "weights_short": weights[short_mask],
        "distances_long": distances[long_mask],
        "weights_long": weights[long_mask],
        "mean_weight_short": float(np.mean(weights[short_mask])) if short_mask.any() else 0.0,
        "mean_weight_long": float(np.mean(weights[long_mask])) if long_mask.any() else 0.0,
    }