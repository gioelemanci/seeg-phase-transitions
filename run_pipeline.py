import argparse
import os
import shutil
import subprocess
import sys
import time
from src.config import OUTPUTS_DIR, PROCESSED_DIR, TARGET_RECORDING_ID

# Complete 5-step pipeline architecture
PIPELINE_STEPS = {
    "01": os.path.join("pipeline", "01_extract_chunk.py"),
    "02": os.path.join("pipeline", "02_compute_connectivity.py"),
    "03": os.path.join("pipeline", "03_macro_percolation_space.py"),
    "04": os.path.join("pipeline", "04_meso_communities.py"),
    "05": os.path.join("pipeline", "05_micro_premonitory_hubs.py"),
}


def run_command(script_path, patient_id):
    """Executes a pipeline script in an isolated subprocess with non-interactive plotting."""
    print(f"\n{'-' * 68}")
    print(f"[RUNNING] {script_path} (Target: {patient_id})")
    print(f"{'-' * 68}")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"  # Suppress interactive GUI windows, save figures directly
    env["PYTHONPATH"] = os.path.abspath(".")
    env["TARGET_RECORDING_ID"] = patient_id

    t0 = time.perf_counter()
    try:
        subprocess.run([sys.executable, script_path], check=True, env=env)
    except subprocess.CalledProcessError as exc:
        print(f"\n[ERROR] Execution failed at {script_path} (Exit code: {exc.returncode})")
        sys.exit(exc.returncode)

    elapsed = time.perf_counter() - t0
    print(f"[COMPLETED] {script_path} finished in {elapsed:.2f} s")
    return elapsed


def archive_patient_outputs(patient_id, keep_npz_in_root=True):
    """
    Organizes generated figures (.png, .pdf) inside outputs/<patient_id>/.
    If keep_npz_in_root=True, keeps the _connectivity.npz tensor in outputs/
    so individual downstream scripts (03, 04, 05) can be re-run standalone anytime.
    """
    patient_dir = os.path.join(OUTPUTS_DIR, patient_id)
    os.makedirs(patient_dir, exist_ok=True)

    print(f"\n[INFO] Organizing output artifacts into: {patient_dir}")
    count = 0
    for fname in os.listdir(OUTPUTS_DIR):
        src_path = os.path.join(OUTPUTS_DIR, fname)
        if os.path.isdir(src_path):
            continue

        dest_path = os.path.join(patient_dir, fname)

        # Keep connectivity tensor in root outputs/ for fast standalone re-runs, copy to archive
        if keep_npz_in_root and fname.endswith(".npz"):
            shutil.copy2(src_path, dest_path)
        else:
            shutil.move(src_path, dest_path)
        count += 1

    print(f"[SUCCESS] Archived {count} artifacts in {patient_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Master execution pipeline for sEEG Network & Phase Transition Analysis."
    )
    parser.add_argument(
        "--patient",
        type=str,
        default=TARGET_RECORDING_ID,
        help=f"Target recording ID (default: {TARGET_RECORDING_ID})",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(PIPELINE_STEPS.keys()),
        default=list(PIPELINE_STEPS.keys()),
        help="Specific pipeline steps to run, e.g., --steps 03 04 05 (default: all)",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-running Step 01 even if the processed transition chunk already exists.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    patient_id = args.patient
    selected_steps = sorted(args.steps)

    print("=" * 68)
    print(f" STARTING sEEG NETWORK PIPELINE | RECORDING: {patient_id}")
    print(f" SELECTED STEPS: {', '.join(selected_steps)}")
    print("=" * 68)

    total_start = time.perf_counter()
    step_timings = {}

    for step_key in selected_steps:
        script_path = PIPELINE_STEPS[step_key]

        if not os.path.exists(script_path):
            print(f"[ERROR] Script not found: {script_path}")
            sys.exit(1)

        # Smart cache check for Step 01
        if step_key == "01" and not args.force_extract:
            expected_chunk = os.path.join(PROCESSED_DIR, f"{patient_id}_transition_chunk.npz")
            if os.path.exists(expected_chunk):
                print(f"\n[SKIP] Step 01: Cached chunk found at {expected_chunk} (use --force-extract to overwrite)")
                continue

        step_timings[step_key] = run_command(script_path, patient_id)

    # Archive outputs into outputs/<patient_id>/
    archive_patient_outputs(patient_id, keep_npz_in_root=True)

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 68)
    print(f" PIPELINE COMPLETED SUCCESSFULLY FOR {patient_id} IN {total_elapsed:.2f} s")
    for k, t_val in step_timings.items():
        print(f"   - Step {k} ({os.path.basename(PIPELINE_STEPS[k])}): {t_val:.2f} s")
    print("=" * 68)


if __name__ == "__main__":
    main()