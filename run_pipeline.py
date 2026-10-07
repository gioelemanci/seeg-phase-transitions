import os
import shutil
import subprocess
import sys
from src.config import OUTPUTS_DIR, TARGET_RECORDING_ID

# Execution pipeline scripts in logical order
# Usiamo os.path.join per garantire che il percorso "pipeline/..." funzioni su qualsiasi sistema operativo
PIPELINE_SCRIPTS = [
    # os.path.join("pipeline", "01_run_preprocessing.py"),
    os.path.join("pipeline", "02_run_percolation.py"),
    # os.path.join("pipeline", "03_percolation_analysis.py"),
    # os.path.join("pipeline", "04a_run_spectral.py"),
    # os.path.join("pipeline", "04b_run_spectral.py"),
    # os.path.join("pipeline", "05_rank_hubs.py"),
    # os.path.join("pipeline", "06_critical_slowing_down.py"),
    # os.path.join("pipeline", "07_community_modularity.py"),
    # os.path.join("pipeline", "08_plot_communities.py"),
]


def run_command(cmd):
    """Executes a Python command and verifies successful termination."""
    print(f"\n{'-'*60}")
    print(f"[RUNNING] python {cmd}")
    print(f"{'-'*60}")
    
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"  # Disable interactive plot windows, export PNGs only
    # Aggiunta fondamentale: diciamo agli script nella sottocartella "pipeline" 
    # che la radice del progetto per gli import (come "src") è la cartella corrente.
    env["PYTHONPATH"] = os.path.abspath(".") 
    
    res = subprocess.run([sys.executable, cmd], check=True, env=env)
    return res.returncode


def archive_patient_outputs(patient_id):
    """Groups all output artifacts (.png, .npz, .pdf) inside outputs/<patient_id>/."""
    patient_dir = os.path.join(OUTPUTS_DIR, patient_id)
    os.makedirs(patient_dir, exist_ok=True)

    print(f"\n[INFO] Archiving outputs for patient {patient_id}: {patient_dir}")
    count = 0
    for fname in os.listdir(OUTPUTS_DIR):
        src_path = os.path.join(OUTPUTS_DIR, fname)
        # Skip subdirectories, process regular files only
        if os.path.isdir(src_path):
            continue

        dest_path = os.path.join(patient_dir, fname)
        shutil.move(src_path, dest_path)
        count += 1

    print(f"[SUCCESS] Moved {count} files to {patient_dir}")


def main():
    patient_id = sys.argv[1] if len(sys.argv) > 1 else TARGET_RECORDING_ID

    print("=" * 65)
    print(f"  STARTING COMPLETE PIPELINE FOR RECORDING: {patient_id}")
    print("=" * 65)

    # 1. Sequential execution of analytical steps
    for script_name in PIPELINE_SCRIPTS:
        if not os.path.exists(script_name):
            print(f"[ERROR] Script {script_name} not found in root directory!")
            sys.exit(1)
        run_command(script_name)

    # 2. Organize output directory by patient ID
    archive_patient_outputs(patient_id)

    print("\n" + "=" * 65)
    print(f"  PIPELINE COMPLETED SUCCESSFULLY FOR: {patient_id}")
    print("=" * 65)


if __name__ == "__main__":
    main()