import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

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
        Threshold to binarize the matrix (default 0.65).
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