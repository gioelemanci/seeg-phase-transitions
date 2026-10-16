import os
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
from src.config import (
    DEFAULT_THRESHOLD,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    TARGET_RECORDING_ID,
    SNAPSHOT_TIMES,
)
from src.network_analyzer import binarize_adjacency


def compute_binary_leading_eigenvector(A):
    """Computes the leading eigenvector (Perron-Frobenius vector) of binary matrix A."""
    eigvals, eigvecs = la.eigh(A.astype(np.float64))
    leading_idx = np.argmax(eigvals)
    v1 = np.abs(eigvecs[:, leading_idx])
    norm = np.sum(v1)
    return v1 / norm if norm > 0 else v1


def main():
    conn_path = os.path.join(
        OUTPUTS_DIR, f"{TARGET_RECORDING_ID}_dyn_connectivity.npz"
    )
    chunk_path = os.path.join(
        PROCESSED_DIR, f"{TARGET_RECORDING_ID}_transition_chunk.npz"
    )

    data_conn = np.load(conn_path)
    W_tensor = data_conn["W"]
    time_centers = data_conn["time"]

    data_chunk = np.load(chunk_path)
    channel_labels = [str(ch).strip(" '\"") for ch in data_chunk["channels"]]

    threshold = DEFAULT_THRESHOLD 
    idx_pre = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["pre_ictal"]))
    idx_crit = np.argmin(np.abs(time_centers - SNAPSHOT_TIMES["onset"]))

    # Binary matrices at threshold theta
    A_pre = binarize_adjacency(W_tensor[idx_pre], threshold=threshold)
    A_crit = binarize_adjacency(W_tensor[idx_crit], threshold=threshold)

    # Centralities
    v1_pre = compute_binary_leading_eigenvector(A_pre)
    v1_crit = compute_binary_leading_eigenvector(A_crit)
    delta_v1 = v1_crit - v1_pre

    # Node strengths (weighted degrees)
    k_pre = np.sum(W_tensor[idx_pre], axis=1)
    k_crit = np.sum(W_tensor[idx_crit], axis=1)

    # 1. Print Top-10 Hubs at Critical Transition
    top_crit_indices = np.argsort(v1_crit)[-10:][::-1]
    top_recruited_indices = np.argsort(delta_v1)[-10:][::-1]

    print("\n" + "=" * 70)
    print(f" TOP 10 LEADING HUBS AT CRITICAL ONSET (t = {time_centers[idx_crit]:.1f} s, theta = {threshold})")
    print("=" * 70)
    print(f"{'Rank':<5}{'Index':<7}{'Channel':<12}{'v1(t=0)':<14}{'v1(t=-20s)':<14}{'Strength k(t=0)':<16}")
    print("-" * 70)
    for rank, idx in enumerate(top_crit_indices, 1):
        lbl = channel_labels[idx] if idx < len(channel_labels) else f"Ch_{idx}"
        print(f"{rank:<5}{idx:<7}{lbl:<12}{v1_crit[idx]:<14.4f}{v1_pre[idx]:<14.4f}{k_crit[idx]:<16.2f}")

    print("\n" + "=" * 70)
    print(" TOP 10 RECRUITED NODES (HIGHEST CENTRALITY SHIFT Delta v1)")
    print("=" * 70)
    print(f"{'Rank':<5}{'Index':<7}{'Channel':<12}{'Delta v1':<14}{'v1(t=0)':<14}{'k(t=0) - k(pre)':<16}")
    print("-" * 70)
    for rank, idx in enumerate(top_recruited_indices, 1):
        lbl = channel_labels[idx] if idx < len(channel_labels) else f"Ch_{idx}"
        dk = k_crit[idx] - k_pre[idx]
        print(f"{rank:<5}{idx:<7}{lbl:<12}{delta_v1[idx]:<14.4f}{v1_crit[idx]:<14.4f}{dk:<16.2f}")
    print("=" * 70 + "\n")

    # 2. Publication-Ready Plot: Sorted Shift + Top-15 Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Subplot 1: S-curve of sorted centrality shift
    sorted_order = np.argsort(delta_v1)
    sorted_delta = delta_v1[sorted_order]
    x_coords = np.arange(len(sorted_delta))

    colors = ["#2b5c8f" if val < 0 else "#d95f02" for val in sorted_delta]
    ax1.scatter(x_coords, sorted_delta, c=colors, s=15, alpha=0.8)
    ax1.axhline(0, color="black", linestyle="--", lw=1)
    ax1.set_xlabel("Nodes sorted by $\\Delta v_1$ rank")
    ax1.set_ylabel("Centrality Shift $\\Delta v_1 = v_1(0) - v_1(-20\\mathrm{s})$")
    ax1.set_title("Spectrum of Node Reorganization at Onset")
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Horizontal Bar Chart of Top-12 Recruited Drivers
    top12 = top_recruited_indices[:12][::-1]
    top12_names = [channel_labels[i] if i < len(channel_labels) else f"Ch {i}" for i in top12]
    top12_vals = delta_v1[top12]

    ax2.barh(top12_names, top12_vals, color="#d95f02", edgecolor="black", height=0.65)
    ax2.set_xlabel("$\\Delta v_1$ (Eigenvector Centrality Gain)")
    ax2.set_title("Primary Epileptogenic Hub Candidates (SOZ Drivers)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_img = os.path.join(OUTPUTS_DIR, "top_epileptogenic_hubs.png")
    plt.savefig(out_img, dpi=300)
    print(f"[INFO] Report figure saved to {out_img}")
    plt.show()


if __name__ == "__main__":
    main()