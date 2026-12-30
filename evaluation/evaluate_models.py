
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR
OUTPUT_FILE = RESULTS_DIR / "consolidated_model_comparison.csv"

# Agent result files
RESULT_FILES = {
    "Academic Performance": "performance_results.csv",
    "Placement": "placement_results.csv",
    "Backlog Risk": "backlog_risk_results.csv",
    "High Risk Detection": "high_risk_flag_results.csv",
    "Behaviour": "behaviour_results.csv",
}


def load_results():
    all_results = []

    for agent, filename in RESULT_FILES.items():
        file_path = RESULTS_DIR / filename

        if not file_path.exists():
            print(f"[WARNING] Missing file: {filename}")
            continue

        try:
            df = pd.read_csv(file_path)

            if df.empty:
                print(f"[WARNING] Empty file: {filename}")
                continue

            df.insert(0, "Agent", agent)
            all_results.append(df)

            print(f"[OK] Loaded: {filename}")

        except Exception as error:
            print(f"[ERROR] {filename}: {error}")

    return all_results


def main():
    print("\n===== AgentTwinEdu Model Evaluation =====\n")

    results = load_results()

    if not results:
        print("No evaluation results found.")
        return

    # Combine all agent evaluation results
    comparison = pd.concat(results, ignore_index=True, sort=False)

    comparison.to_csv(OUTPUT_FILE, index=False)

    print("\n===== Consolidated Evaluation Report =====")
    print(comparison.to_string(index=False))

    print(f"\nReport saved successfully: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
