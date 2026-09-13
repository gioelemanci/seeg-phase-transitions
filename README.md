# Phase Transitions and Critical Dynamics in sEEG Networks

A computational project for the **Complex Networks** course (M.Sc. in Theoretical Physics, University of Bologna).

This repository explores the pre-ictal to ictal transition in human stereo-EEG (sEEG) recordings using tools from statistical mechanics and dynamic graph theory.

---

## Research Objectives

- **Dynamic Functional Connectivity:** Quantify temporal variations in Pearson correlation networks across seizure onset.
- **Percolation & Criticality:** Track the emergence of the giant connected component and topological susceptibility ($\chi$) across thresholded graphs.
- **Spectral Graph Theory:** Analyze the dynamic evolution of the Graph Laplacian and the Fiedler eigenvalue ($\lambda_2$) as an indicator of algebraic connectivity.
- **Hub Localization:** Identify putative epileptogenic nodes via eigenvector centrality and node strength around the critical bifurcation.

---

## Project Structure

```text
├── CN data/                 # Raw sEEG files (.npz) and metadata [git-ignored]
├── outputs/                 # Processed numpy arrays, figures, and plots
├── src/                     # Core Python modules
│   ├── config.py            # Global hyper-parameters and file paths
│   ├── data_loader.py       # Metadata parser and memory-mapped reader
│   ├── network_builder.py   # Sliding-window connectivity and adjacency matrices
│   └── spectral_metrics.py  # Laplacian eigenvalues, percolation, and centrality
├── 01_run_preprocessing.py  # Slices transition intervals into lightweight arrays
├── 02_run_percolation.py    # Computes giant component and susceptibility dynamics
├── 03_run_spectral.py       # Computes Laplacian spectra and eigenvector centrality
└── 04_plot_report_figures.py# Generates publication-ready figures for the final report
