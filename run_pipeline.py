import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"

PIPELINE_STEPS = [
    "01_extract_data.py",
    "02_preprocess_data.py",
    "03_add_map_features.py",
    "04_add_role_features.py",
    "05_add_death_contribution.py",
    "06_add_advanced_features.py",
    "07_build_gti.py",
    "08_validate_gti.py",
    "09_train_model.py",
    "10_compare_models.py",
    "11_build_paber.py",
    "12_compare_paber_models.py",
    "13_evaluate_paber_significance.py",
]


def main():
    print("=" * 60)
    print("GameSense AI — End-to-End Feature & Modeling Pipeline")
    print("=" * 60)

    total_start = time.time()

    for idx, script_name in enumerate(PIPELINE_STEPS, start=1):
        script_path = SCRIPTS_DIR / script_name
        if not script_path.exists():
            print(f"[{idx}/{len(PIPELINE_STEPS)}] SKIPPED (not found): {script_name}")
            continue

        print(f"\n[{idx}/{len(PIPELINE_STEPS)}] Running {script_name}...")
        step_start = time.time()
        result = subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT))

        if result.returncode != 0:
            print(f"\n❌ Pipeline halted: {script_name} exited with code {result.returncode}")
            sys.exit(result.returncode)

        print(f"✓ Completed {script_name} in {time.time() - step_start:.1f}s")

    print("\n" + "=" * 60)
    print(f"✅ All pipeline stages finished in {time.time() - total_start:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()