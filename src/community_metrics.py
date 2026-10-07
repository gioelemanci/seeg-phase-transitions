import networkx as nx
import numpy as np


def get_louvain_communities(G):
    """
    Extracts graph communities with cross-version compatibility for NetworkX.
    Falls back to connected components if Louvain algorithm is unavailable.
    """
    try:
        from networkx.algorithms.community.louvain import louvain_communities
        return louvain_communities(G, seed=42)
    except (ImportError, AttributeError):
        pass

    try:
        import networkx.algorithms.community as nx_comm
        return nx_comm.louvain_communities(G, seed=42)
    except (ImportError, AttributeError):
        pass

    return list(nx.connected_components(G))


def compute_newman_modularity(A, communities):
    """
    Computes Newman's modularity Q for a symmetric binary adjacency matrix:
    Q = 1 / (2m) * sum_ij [ A_ij - (k_i * k_j) / (2m) ] * delta(c_i, c_j)
    """
    m = np.sum(A) / 2.0
    if m == 0:
        return 0.0

    k = np.sum(A, axis=1)
    n = A.shape[0]

    comm_assignment = np.zeros(n, dtype=int)
    for comm_id, comm_nodes in enumerate(communities):
        for node in comm_nodes:
            comm_assignment[node] = comm_id

    same_comm = comm_assignment[:, None] == comm_assignment[None, :]
    expected = np.outer(k, k) / (2.0 * m)
    B = A - expected

    Q = np.sum(B[same_comm]) / (2.0 * m)
    return float(Q)


def dynamic_community_analysis(W_tensor, threshold=0.65):
    """
    Tracks community count and Newman modularity across temporal windows.
    """
    n_windows, n_nodes, _ = W_tensor.shape
    modularity_series = np.zeros(n_windows)
    num_communities_series = np.zeros(n_windows)

    for t_idx in range(n_windows):
        A = (W_tensor[t_idx] >= threshold).astype(np.uint8)
        np.fill_diagonal(A, 0)
        G = nx.from_numpy_array(A)

        if G.number_of_edges() < 2:
            modularity_series[t_idx] = 0.0
            num_communities_series[t_idx] = 1
            continue

        comms = get_louvain_communities(G)
        num_communities_series[t_idx] = len(comms)
        modularity_series[t_idx] = compute_newman_modularity(A, comms)

    return modularity_series, num_communities_series