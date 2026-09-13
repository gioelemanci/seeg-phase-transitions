import numpy as np
import scipy.linalg as la


def compute_laplacian_spectrum(W):
    """Computes the unnormalized graph Laplacian L = D - W and its sorted eigenvalues.

    Parameters:
    -----------
    W : np.ndarray, shape (N, N)
        Weighted symmetric adjacency matrix without self-loops.

    Returns:
    --------
    eigenvalues : np.ndarray, shape (N,)
        Sorted eigenvalues in ascending order: 0 = lambda_1 <= lambda_2 <= ... <= lambda_N.
    eigenvectors : np.ndarray, shape (N, N)
        Orthonormal eigenvectors corresponding to the sorted eigenvalues.
    """
    # Strength / degree vector: d_i = sum_j W_ij
    d = np.sum(W, axis=1)
    D = np.diag(d)

    # Combinatorial Laplacian L = D - W
    L = D - W

    # eigh solves the symmetric eigenvalue problem with guaranteed real eigenvalues
    eigenvalues, eigenvectors = la.eigh(L)

    # Fix small numerical artifacts near zero
    eigenvalues[eigenvalues < 1e-12] = 0.0

    return eigenvalues, eigenvectors


def compute_fiedler_and_spectral_gap(W):
    """Extracts the Fiedler number (lambda_2, algebraic connectivity) and the spectral gap."""
    eigenvalues, eigenvectors = compute_laplacian_spectrum(W)
    lambda_2 = eigenvalues[1]
    fiedler_vector = eigenvectors[:, 1]
    return lambda_2, fiedler_vector


def compute_eigenvector_centrality(W, max_iter=1000, tol=1e-6):
    """Computes the leading eigenvector of the adjacency matrix W (Perron-Frobenius vector)."""
    eigvals, eigvecs = la.eigh(W)
    # The leading eigenvector corresponds to the maximum eigenvalue
    leading_idx = np.argmax(eigvals)
    centrality = np.abs(eigvecs[:, leading_idx])
    # Normalize L1 norm
    norm = np.sum(centrality)
    if norm > 0:
        centrality /= norm
    return centrality