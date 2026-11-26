from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

METRICS_DIR = BASE_DIR / "results" / "metrics"
PLOTS_DIR = BASE_DIR / "results" / "plots"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# HELPER FUNCTION: LOAD METRICS
# --------------------------------------------------

def load_metrics(file_path, model_name, prediction_level):

    if not file_path.exists():
        print(f"WARNING: Missing file: {file_path}")
        return None

    data = pd.read_csv(file_path)

    if data.empty:
        print(f"WARNING: Empty metrics file: {file_path}")
        return None

    row = data.iloc[0]

    # Handle different column naming conventions.
    normalized = {
        str(column).strip().lower(): row[column]
        for column in data.columns
    }

    def get_metric(*names):
        for name in names:
            value = normalized.get(name.lower())
            if value is not None and pd.notna(value):
                return float(value)
        return np.nan

    return {
        "Model": model_name,
        "Prediction_Level": prediction_level,
        "Accuracy": get_metric("Accuracy"),
        "Precision": get_metric("Precision"),
        "Recall": get_metric("Recall"),
        "F1_Score": get_metric("F1_Score", "f1_score", "F1"),
        "ROC_AUC": get_metric("ROC_AUC", "roc_auc", "roc_auc_score"),
        "Source_File": file_path.name
    }


# --------------------------------------------------
# LOAD ACTUAL EXPERIMENT RESULTS
# --------------------------------------------------

results = []

# 1. Centralized ML
centralized = load_metrics(
    BASE_DIR / "results" / "centralized_results.csv",
    "Centralized ML",
    "Transaction-level"
)

if centralized:
    results.append(centralized)


# 2. GraphSAGE
graphsage = load_metrics(
    METRICS_DIR / "graphsage_evaluation_summary.csv",
    "GraphSAGE",
    "Account-level"
)

if graphsage:
    results.append(graphsage)


# 3. Federated GraphSAGE
federated = load_metrics(
    METRICS_DIR / "federated_graphsage_metrics.csv",
    "Federated GraphSAGE",
    "Account-level"
)

if federated:
    results.append(federated)


# 4. XGBoost
# This file will be loaded automatically when it exists.

xgboost = load_metrics(
    METRICS_DIR / "xgboost_metrics.csv",
    "XGBoost",
    "Transaction-level"
)

if xgboost:
    results.append(xgboost)
else:
    print(
        "\nXGBoost results not included yet. "
        "Expected file: results/metrics/xgboost_metrics.csv"
    )


# --------------------------------------------------
# CREATE COMPARISON DATAFRAME
# --------------------------------------------------

if not results:
    raise RuntimeError("No model evaluation results were found.")

df = pd.DataFrame(results)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]


# --------------------------------------------------
# SAVE COMPARISON CSV
# --------------------------------------------------

csv_path = METRICS_DIR / "final_model_comparison.csv"

df.to_csv(csv_path, index=False)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(df.to_string(index=False))

print("\nComparison CSV saved:")
print(csv_path)


# --------------------------------------------------
# PLOT MODEL COMPARISON
# --------------------------------------------------

plot_df = df.set_index("Model")[metrics]

ax = plot_df.plot(
    kind="bar",
    figsize=(13, 7),
    width=0.8
)

ax.set_ylabel("Score")
ax.set_xlabel("Model")
ax.set_ylim(0, 1)
ax.set_title("Financial Fraud Detection Model Comparison")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=15, ha="right")
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

plot_path = PLOTS_DIR / "final_model_comparison.png"

plt.savefig(plot_path, dpi=300)
plt.close()

print("\nComparison chart saved:")
print(plot_path)


# --------------------------------------------------
# BEST MODEL WITHIN EACH PREDICTION LEVEL
# --------------------------------------------------

print("\n" + "=" * 75)
print("MODEL COMPARISON BY PREDICTION LEVEL")
print("=" * 75)

for level, group in df.groupby("Prediction_Level"):

    print(f"\n{level}:")

    for metric in metrics:

        valid = group.dropna(subset=[metric])

        if valid.empty:
            continue

        best_idx = valid[metric].idxmax()

        print(
            f"{metric}: "
            f"{df.loc[best_idx, 'Model']} "
            f"({df.loc[best_idx, metric]:.4f})"
        )


# --------------------------------------------------
# IMPORTANT METHODOLOGICAL NOTE
# --------------------------------------------------

print("\n" + "=" * 75)
print("IMPORTANT COMPARISON NOTE")
print("=" * 75)

print(
    "Centralized ML and XGBoost perform transaction-level prediction."
)

print(
    "GraphSAGE and Federated GraphSAGE perform account-level prediction."
)

print(
    "Their metrics should not be interpreted as a perfectly "
    "like-for-like comparison because their prediction units differ."
)

print("\nFINAL MODEL COMPARISON COMPLETED!")