import os
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from src.config import OUTPUTS_DIR, TARGET_RECORDING_ID

def compute_percolation_metrics(W_tensor, thresholds=[0.5, 0.6, 0.7]):
    """
    Computes:
    1. Size of the Giant Connected Component S(t) = N_giant / N
    2. Topological Susceptibility chi(t) = Var(k_i)
    """
    n_windows, n_nodes, _ = W_tensor.shape
    
    giant_components = {th: np.zeros(n_windows) for th in thresholds}
    susceptibility = {th: np.zeros(n_windows) for th in thresholds}
    mean_strength = np.zeros(n_windows)

    print(f"[INFO] Running percolation analysis across {n_windows} windows...")

    for t_idx in range(n_windows):
        W = W_tensor[t_idx]
        # Node strength (weighted degree)
        k = np.sum(W, axis=1)
        mean_strength[t_idx] = np.mean(k)

        for th in thresholds:
            # Binarize adjacency: A_ij = 1 if W_ij >= th
            A = (W >= th).astype(int)
            np.fill_diagonal(A, 0)
            
            # Build graph
            G = nx.from_numpy_array(A)
            
            # Giant connected component size
            if G.number_of_edges() > 0:
                components = list(nx.connected_components(G))
                largest_cc = len(max(components, key=len))
                giant_components[th][t_idx] = largest_cc / n_nodes
            else:
                giant_components[th][t_idx] = 1.0 / n_nodes
            
            # Degree fluctuations (Susceptibility)
            degrees = [d for _, d in G.degree()]
            susceptibility[th][t_idx] = np.var(degrees)

    return giant_components, susceptibility, mean_strength

def main():
    conn_path = os.path.join(OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(f"Missing {conn_path}. Run 02_run_percolation.py first.")

    data = np.load(conn_path)
    W = data["W"]
    time_centers = data["time"]

    thresholds = [0.55, 0.65, 0.75]
    giant_comp, chi, mean_k = compute_percolation_metrics(W, thresholds)

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    colors = ["#2b5c8f", "#d95f02", "#7570b3"]

    # Subplot 1: Order Parameter S(t) across thresholds
    for th, col in zip(thresholds, colors):
        ax1.plot(time_centers, giant_comp[th], label=f"Threshold $\\theta = {th}$", color=col, lw=1.6)
    
    ax1.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax1.set_ylabel("Giant Component Size $S(t) = N_{giant}/N$")
    ax1.set_title("Percolation Transition: Emergence of the Giant Connected Component")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Subplot 2: Susceptibility / Degree fluctuations
    for th, col in zip(thresholds, colors):
        ax2.plot(time_centers, chi[th], label=f"$\\chi(t)$ at $\\theta = {th}$", color=col, lw=1.4)
    
    ax2.axvline(0, color="red", linestyle="--", lw=2, label="Onset (t = 0)")
    ax2.set_xlabel("Time from onset (seconds)")
    ax2.set_ylabel("Degree Fluctuations $\\chi(t) = \\mathrm{Var}(k)$")
    ax2.set_title("Topological Susceptibility across Critical Window")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    out_fig = os.path.join(OUTPUTS_DIR, "percolation_transition_curves.png")
    plt.savefig(out_fig, dpi=300)
    print(f"[INFO] Saved percolation plot to {out_fig}")
    plt.show()

if __name__ == "__main__":
    main()