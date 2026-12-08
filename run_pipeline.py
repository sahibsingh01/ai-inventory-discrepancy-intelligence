import subprocess
import sys
import importlib.util

from pathlib import Path

# Runs the full project pipeline in the correct order.
# Usage:  python run_pipeline.py
#         python run_pipeline.py --skip-generate   (keep the existing raw data)

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS = PROJECT_ROOT / "src" / "data_processing"

# (script name, optional library it needs)
STEPS = [
    ("generate_data.py", None),
    ("inspect_data.py", None),
    ("clean_data.py", None),
    ("analyzed_data.py", None),
    ("prepare_features.py", None),
    ("train_model.py", None),
    ("train_logistic_regression.py", None),
    ("train_xgboost.py", "xgboost"),
    ("compare_models.py", None),
    ("verification_priority.py", None),
    ("evaluate_priority.py", None),
    ("shap_analysis.py", "shap"),
]


def library_installed(name):
    return importlib.util.find_spec(name) is not None


def main():
    skip_generate = "--skip-generate" in sys.argv
    skipped = []

    for script, needed_library in STEPS:
        if skip_generate and script == "generate_data.py":
            print(f"\n--- Skipping {script} (--skip-generate) ---")
            continue

        if needed_library and not library_installed(needed_library):
            print(
                f"\n--- Skipping {script}: '{needed_library}' is not "
                f"installed (pip install {needed_library}) ---"
            )
            skipped.append(script)
            continue

        print(f"\n========== Running {script} ==========")
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / script)],
            cwd=PROJECT_ROOT
        )

        if result.returncode != 0:
            print(f"\nPipeline stopped: {script} failed.")
            sys.exit(result.returncode)

    print("\n========== Pipeline completed ==========")
    if skipped:
        print("Skipped (missing libraries):", ", ".join(skipped))
    print("Start the dashboard with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
