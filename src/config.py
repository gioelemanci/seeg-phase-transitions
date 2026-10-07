import os

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "out")
README_PATH = os.path.join(DATA_DIR, "README.txt")

# Target recording to process
TARGET_RECORDING_ID = "DB470450"
# TARGET_RECORDING_ID = "DB470451"
# TARGET_RECORDING_ID = "DQ0040P6"
# TARGET_RECORDING_ID = "DQ0040WG"


# Time slicing settings
# Extract a window of [-120s, +120s] centered on seizure onset
WINDOW_PRE_ONSET_SEC = 120.0
WINDOW_POST_ONSET_SEC = 120.0

# Characteristic snapshot times (in seconds) relative to seizure onset
SNAPSHOT_TIMES = {
    "pre_ictal": -20.0,
    "onset": 0.0,
    "ictal": 20.0,
}

# Network sliding window parameters
# Time length of each window (in seconds)
SLIDING_WINDOW_SEC = 2.0
# Step size between successive windows (there is overlap)
SLIDING_STEP_SEC = 0.5

# Threshold for adjacency percolation filtering
PERCOLATION_THRESHOLDS = [0.5, 0.6, 0.7]
DEFAULT_THRESHOLD = 0.5