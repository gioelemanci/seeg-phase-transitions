# Phase Transitions and Critical Dynamics in sEEG Networks

A computational project for the **Complex Networks** course (M.Sc. in Theoretical Physics, University of Bologna).

This repository explores the pre-ictal to ictal transition in human stereo-EEG (sEEG) recordings using tools from statistical mechanics, dynamic graph theory, percolation, community detection, and signed functional connectivity.

---

## Research Objectives

- **Signed Dynamic Functional Connectivity:** Quantify temporal variations using signed Pearson correlation tensors $W_{ij}(t) \in [-1, 1]$, strictly separating cooperative in-phase synchronization from competitive pre-ictal anticorrelation (decoupling).
- **Macroscopic Percolation & Spatial Constraints:** Track the emergence of the giant connected component $S(t)$, topological susceptibility $\chi(t)$, and evaluate functional edge overlap against real 3D Euclidean distances ($D_{ij}$).
- **Mesoscopic Community Collapse:** Monitor the breakdown of functional segregation via Newman's modularity $Q(t)$ and Louvain community tracking across the critical threshold.
- **Microscopic Pre-Ictal Decoupling & Hub Recruitment:** Identify premonitory decoupled channels and robust epoch-based leading eigenvector centrality hubs ($\bar{v}_1$) around the transition.

---

## Project Directory Structure

```text
progetto_seeg/
├── data/                            # Raw sEEG files (.npz) and metadata [git-ignored]
├── chunks/                          # Processed z-scored [-120s, +120s] chunks (.npz)
├── out/                             # Publication-ready figures and numerical artifacts (.npz)
├── archive/                         # Legacy and deprecated scripts
├── src/                             # Core Python analysis modules
│   ├── config.py                    # Centralized hyper-parameters, thresholds, and epoch definitions
│   ├── data_loader.py               # Metadata parser and memory-mapped chunk extractor
│   ├── network_analyzer.py          # Signed sliding-window correlation tensors and percolation metrics
│   ├── spatial_analysis.py          # 3D Euclidean distances and short/long-range functional partitioning
│   ├── community_metrics.py         # Louvain community detection and Kamada-Kawai network layouts
│   └── micro_hubs_decoupling.py     # Leading eigenvector centrality and epoch-based role evaluators
├── pipeline/
│   ├── 01_extract_chunk.py          # Extracts and normalizes z-scored transition chunks
│   ├── 02_compute_connectivity.py   # Computes and saves the signed dynamic connectivity tensor W(t)
│   ├── 03_macro_percolation_space.py# Act I: Macroscopic percolation transition and spatial constraints
│   ├── 04_meso_communities.py       # Act II: Mesoscopic community dynamics and modularity collapse
│   └── 05_micro_premonitory_hubs.py # Act III: Microscopic pre-ictal decoupling and robust epoch hubs
└── run_pipeline.py                  # CLI orchestrator with step selectors, smart caching, and archiving
```

## Execution Pipeline

You can run the entire analytical pipeline or execute individual acts using the master orchestrator script:

Run the complete pipeline (with smart caching and output archiving)

```text
python run_pipeline.py
```

Run specific acts only (e.g., re-running Acts I, II, and III)

```text
python run_pipeline.py --steps 03 04 05
```

Inspect or process a different patient recording

```text
python run_pipeline.py --patient DB_RECORDING_ID
```
