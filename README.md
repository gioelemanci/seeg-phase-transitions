# Phase Transitions and Critical Dynamics in sEEG Networks

Computational project for the **Complex Networks** course (M.Sc. in Theoretical Physics, University of Bologna).

> **Full Report:** Read the complete thesis and supplementary cohort figures in [**`report.pdf`**](./report.pdf).

This repository investigates the pre-ictal to ictal transition in human stereo-EEG (sEEG) recordings through statistical mechanics and dynamic graph theory, analyzing multiscale topological reorganization across four clinical seizure recordings (`DB470450`, `DB470451`, `DQ0040P6`, `DQ0040WG`) alongside seizure-free inter-ictal negative controls.

---

## Analytical Framework

- **Signed Dynamic Functional Connectivity:** Constructs time-resolved zero-lag Pearson correlation tensors $W_{ij}(\tau) \in [-1, 1]$ over sliding windows ($2.0\text{ s}$ width, $\Delta\tau = 0.5\text{ s}$ step), preserving algebraic sign to separate cooperative in-phase synchronization from pre-ictal counter-phase decoupling.
- **Baseline Selection & Sub-Critical Calibration:** Identifies stationary, spike-free pre-ictal baseline epochs and calibrates subject-specific thresholds $\theta$ to maintain a sparse sub-critical resting density ($<10\%$), ensuring cross-patient comparability.
- **Act I — Macroscopic Percolation:** Tracks the giant connected component $S(\tau)$ and topological susceptibility $\chi(\tau) = \mathrm{Var}(k(\tau))$.
- **Act II — Mesoscopic Modularity Collapse:** Quantifies the breakdown of functional segregation via Newman's modularity $Q(\tau)$, Louvain community counts $N_c(\tau)$, and Kamada–Kawai force-directed graph embeddings.
- **Act III — Microscopic Decoupling & Functional Role Map:** Evaluates epoch-averaged pre-ictal counter-phase decoupling against onset-recruited leading eigenvector centrality ($\bar{v}_1$) to partition channels into a 2D Functional Role Map.
- **Cohort Validation & Inter-Ictal Negative Control:** Assesses intra- and inter-patient reproducibility across the `DB` and `DQ` cohorts and validates critical signatures against seizure-free inter-ictal segments with surrogate onsets.

---

## Repository Structure

```text
progetto_seeg/
├── report.pdf                          # Complete project report and supplementary cohort atlas
├── README.md                           # Project overview and usage
├── run_pipeline.py                     # CLI orchestrator with step selection, caching, and archiving
├── data/                               # Raw sEEG recordings (.npz) and metadata [git-ignored]
├── chunks/                             # Processed z-scored [-120s, +120s] transition chunks (.npz)
├── out/                                # Figures and numerical artifacts (.npz) [git-ignored]
├── archive/                            # Legacy and deprecated scripts
├── src/                                # Core analysis modules
│   ├── config.py                       # Centralized parameters, calibrated thresholds, and epochs
│   ├── data_loader.py                  # Metadata parser and memory-mapped chunk extractor
│   ├── network_analyzer.py             # Signed sliding-window tensors and percolation observables
│   ├── community_metrics.py            # Louvain community detection and Kamada-Kawai layouts
│   └── micro_hubs_decoupling.py        # Eigenvector centrality and epoch-based role evaluators
└── pipeline/                           # Numbered execution stages
    ├── 01_extract_chunk.py             # Extracts and z-scores [-120s, +120s] signal chunks
    ├── 02_compute_connectivity.py      # Computes and caches signed connectivity tensors W(tau)
    ├── 03_macro_percolation.py         # Act I: Macroscopic percolation
    ├── 04_meso_communities.py          # Act II: Mesoscopic modularity and community dynamics
    └── 05_micro_premonitory_hubs.py    # Act III: Microscopic decoupling and 2D role maps
```

## Execution Pipeline

Run the pipeline (with smart caching and output archiving, it does not include step `01_extract_chunk.py`)

```text
python run_pipeline.py
```

Run the complete pipeline (including step `01_extract_chunk.py`)

```text
python run_pipeline.py --force-extract
```

Run specific acts only (e.g., re-running Acts I, II, and III)

```text
python run_pipeline.py --steps 03 04 05
```

Inspect or process a different patient recording

```text
python run_pipeline.py --patient DB_RECORDING_ID
```
