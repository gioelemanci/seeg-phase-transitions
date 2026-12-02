import os

# --- Directory Paths ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
PROCESSED_DIR = os.path.join(ROOT_DIR, "chunks")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "out")
README_PATH = os.path.join(DATA_DIR, "README.txt")  # Verify if the file is named README or README.txt

# --- Target Recording (allows dynamic override from run_pipeline.py via environment variable) ---
TARGET_RECORDING_ID = os.getenv("TARGET_RECORDING_ID", "DQ0040P6")

# --- Manual Onset Overrides (in seconds from recording start) ---
# Overrides inaccurate clinical timestamps from README.txt without modifying raw metadata.
ONSET_OVERRIDES_SEC = {
#    "DB470450": 2000.0,    # Surogate onset override (example)
    "DB470451": 5066.5,
    "DQ0040P6": 6739.5,
    "DQ0040WG": 4535.5,
#    "DQ0040WG": 4554.5,
}

# --- Signal Extraction Parameters (Step 01) ---
WINDOW_PRE_ONSET_SEC = 120.0
WINDOW_POST_ONSET_SEC = 120.0

# --- Sliding Window Parameters (Step 02) ---
SLIDING_WINDOW_SEC = 2.0
SLIDING_STEP_SEC = 0.5

# --- Topological Thresholds ---
DEFAULT_THRESHOLD = 0.55          # Standard threshold for positive synchronization (W_ij >= theta)
NEG_DECOUPLING_THRESHOLD = -0.35  # Threshold for anticorrelation / decoupling (W_ij <= theta_neg)
PERCOLATION_THRESHOLDS = [0.45, 0.55, 0.65]

# --- Representative Snapshots (for matrix and graph visualization) ---
SNAPSHOT_TIMES = {
    "pre_ictal": -60.0,
    "premonitory": -10.0,
    "onset": 0.0,
    "ictal": 20.0,
}

# --- Statistical Epochs (for robust epoch-based analysis avoiding single-frame noise) ---
EPOCHS = {
    "baseline": (-90.0, -20.0),     # Stable physiological pre-ictal state
    "premonitory": (-15.0, 0.0),    # Pre-ictal decoupling window (premonitory isolation)
    "onset": (0.0, 15.0),           # Critical seizure recruitment phase
    "ictal": (15.0, 60.0),          # Established ictal propagation
}

# --- Patient-Specific Adaptive Profiles (Data-Driven Calibration) ---
# Allows adapting critical percolation threshold, onset alignment, and clean baseline
# windows to each recording's baseline connectivity density without altering core algorithms.
PATIENT_PROFILES = {
    "DB470450": {
        "pos_threshold": 0.55,
        "neg_threshold": -0.35,
        "epochs": {
            "baseline": (-80.0, -30.0),
            "premonitory": (-15.0, 0.0),
            "onset": (0.0, 15.0),
            "ictal": (15.0, 60.0),
        },
    },
    "DB470451": {
        "pos_threshold": 0.55,
        "neg_threshold": -0.35,
        "epochs": {
            "baseline": (-70.0, -20.0),
            "premonitory": (-15.0, 0.0),
            "onset": (0.0, 15.0),
            "ictal": (15.0, 60.0),
        },
    },
    "DQ0040P6": {
        "pos_threshold": 0.55,
        "neg_threshold": -0.35,
        "epochs": {
            "baseline": (-100.0, -50.0),
            "premonitory": (-15.0, 0.0),
            "onset": (0.0, 15.0),
            "ictal": (15.0, 60.0),
        },
    },
    "DQ0040WG": {
        #"pos_threshold": 0.60,
        #"neg_threshold": -0.40,
        "pos_threshold": 0.55,
        "neg_threshold": -0.35,
        "epochs": {
            "baseline": (-105.0, -55.0),
            "premonitory": (-15.0, 0.0),
            "onset": (0.0, 15.0),
            "ictal": (15.0, 60.0),
        },
    },
}

# Automatically apply profile if TARGET_RECORDING_ID is registered in PATIENT_PROFILES
if TARGET_RECORDING_ID in PATIENT_PROFILES:
    _prof = PATIENT_PROFILES[TARGET_RECORDING_ID]
    DEFAULT_THRESHOLD = _prof.get("pos_threshold", DEFAULT_THRESHOLD)
    NEG_DECOUPLING_THRESHOLD = _prof.get("neg_threshold", NEG_DECOUPLING_THRESHOLD)
    EPOCHS = _prof.get("epochs", EPOCHS)