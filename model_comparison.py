
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent

METRICS_DIR = ROOT / "results" / "metrics"
OUTPUT_DIR = ROOT / "results" / "model_comparison"
PLOT_DIR = ROOT / "results" / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD METRICS DYNAMICALLY
# ==========================================

def load_metrics(filename, model_name, prediction_level):

    path = METRICS_DIR / filename

    if not path.exists():
        print(f"Skipping {model_name}: {filename} not found.")
        return None

    data = pd.read_csv(path)

    if data.empty:
        print(f"Skipping {model_name}: metrics file is empty.")
        return None

    row = data.iloc[0]

    def get_metric(*names):
        for name in names:
            if name in data.columns and pd.notna(row[name]):
                return row[name]
        return np.nan

    return {
        "Model": model_name,
        "Prediction_Level": prediction_level,
        "Accuracy": get_metric("accuracy", "Accuracy"),
        "Precision": get_metric("precision", "Precision"),
        "Recall": get_metric("recall", "Recall"),
        "F1_Score": get_metric("f1_score", "F1_Score"),
        "ROC_AUC": get_metric("roc_auc", "ROC_AUC"),
        "PR_AUC": get_metric(
            "average_precision",
            "PR_AUC_AP",
            "pr_auc"
        ),
        "Test_Samples": get_metric(
            "test_samples",
            "Test_Rows",
            "test_accounts"
        )
    }


# ==========================================
# 3. MODEL CONFIGURATION
# ==========================================

model_files = [
    (
        "centralized_temporal_metrics.csv",
        "Centralized Temporal",
        "Transaction"
    ),
    (
        "xgboost_temporal_metrics.csv",
        "XGBoost Temporal",
        "Transaction"
    ),
    (
        "federated_graphsage_metrics.csv",
        "Federated GraphSAGE",
        "Account"
    )
]

results = []

for filename, model_name, level in model_files:

    result = load_metrics(filename, model_name, level)

    if result is not None:
        results.append(result)

if not results:
    raise FileNotFoundError("No model metrics were loaded.")

df = pd.DataFrame(results)


# ==========================================
# 4. DISPLAY COMPARISON
# ==========================================

print("\n" + "=" * 90)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 90)

print(df.to_string(index=False))


# ==========================================
# 5. SAVE COMPARISON TABLE
# ==========================================

csv_path = OUTPUT_DIR / "final_model_comparison.csv"

df.to_csv(csv_path, index=False)

print("\nComparison table saved:", csv_path)


# ==========================================
# 6. TRANSACTION-LEVEL COMPARISON
# ==========================================

transaction_df = df[
    df["Prediction_Level"] == "Transaction"
].copy()

if not transaction_df.empty:

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "PR_AUC"
    ]

    transaction_df.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Transaction-Level Model Comparison")
    plt.xticks(rotation=0)
    plt.grid(axis="y")
    plt.legend(loc="best")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "temporal_model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Transaction comparison chart saved.")


# ==========================================
# 7. SAVE TEXT REPORT
# ==========================================

report_path = OUTPUT_DIR / "final_model_comparison.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("FINAL MODEL PERFORMANCE COMPARISON\n")
    file.write("=" * 80 + "\n\n")

    file.write(
        "Transaction-level models and account-level models "
        "represent different prediction tasks.\n"
        "Their metrics should not be interpreted as a direct "
        "performance ranking.\n\n"
    )

    file.write(df.to_string(index=False))
    file.write("\n")

print("Text report saved:", report_path)


# ==========================================
# 8. COMPLETION
# ==========================================

print("\n" + "=" * 90)
print("MODEL COMPARISON COMPLETED")
print("=" * 90)
