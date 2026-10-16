import networkx as nx
import numpy as np
import matplotlib.pyplot as plt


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


def plot_network_communities(W, time_sec, threshold=0.65, ax=None, title_suffix=""):
    """
    Builds a graph from a weighted adjacency matrix, detects communities using Louvain,
    and plots the network using the Kamada-Kawai layout, coloring nodes by community.
    
    Parameters:
    -----------
    W : np.ndarray, shape (N, N)
        Weighted adjacency matrix for a specific time window.
    time_sec : float
        The time center of the window (used for the title).
    threshold : float
        Threshold to binarize the matrix (default 0.5).
    ax : matplotlib.axes.Axes, optional
        The axis on which to plot. If None, current axis is used.
    title_suffix : str
        Additional string to append to the title to describe the clinical phase.
    """
    if ax is None:
        ax = plt.gca()
        
    # 1. Binarize the correlation matrix to get the Adjacency Matrix
    A = (W >= threshold).astype(int)
    
    # Remove self-loops (diagonal = 0)
    np.fill_diagonal(A, 0)
    
    # Initialize the NetworkX graph
    G = nx.Graph(A)
    
    # 2. Remove isolated nodes for a cleaner visualization
    # Nodes with degree 0 are not participating in the synchronization 
    # and would just float around cluttering the layout.
    isolated = list(nx.isolates(G))
    G.remove_nodes_from(isolated)
    
    # Handle the edge case of an empty graph
    if len(G.nodes()) == 0:
        ax.set_title(f"t = {time_sec:.1f}s\nNo edges above threshold")
        ax.axis('off')
        return
        
    # 3. Detect communities using the Louvain Method
    # This maximizes Newman's Modularity Q
    communities = nx.community.louvain_communities(G, seed=42)
    
    # 4. Compute Kamada-Kawai layout
    # The Kamada-Kawai force-directed algorithm creates optimal distance maps, 
    # visually pushing distinct components apart and pulling dense clusters together.
    try:
        pos = nx.kamada_kawai_layout(G)
    except Exception:
        # Fallback to Spring layout if Kamada-Kawai fails 
        # (it can sometimes happen in older NetworkX versions with highly disconnected components)
        pos = nx.spring_layout(G, seed=42)
        
    # 5. Draw nodes and edges
    # We use a colormap with 20 distinct colors (tab20)
    cmap = plt.colormaps.get_cmap('tab20')
    
    for i, comm in enumerate(communities):
        node_list = list(comm)
        # i % 20 ensures we don't go out of bounds if there are >20 communities (common in pre-ictal)
        color = cmap(i % 20) 
        
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=node_list, 
            node_color=[color], 
            node_size=60, 
            ax=ax, 
            edgecolors='white', 
            linewidths=0.5
        )
        
    # Draw edges with low alpha so the community structure pops out
    nx.draw_networkx_edges(G, pos, alpha=0.15, ax=ax)
    
    # 6. Formatting
    ax.set_title(
        f"{title_suffix}\n(t = {time_sec:.1f} s) - {len(communities)} Communities detected", 
        fontsize=14, pad=10
    )
    ax.axis('off')