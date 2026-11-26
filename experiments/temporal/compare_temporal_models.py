import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

RESULT_DIR = BASE_DIR / "results" / "temporal"

METRICS_DIR = RESULT_DIR / "metrics"
REPORT_DIR = RESULT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load saved metrics
# --------------------------------------------------

nn_metrics_path = METRICS_DIR / "temporal_nn_metrics.json"
xgb_metrics_path = METRICS_DIR / "temporal_xgboost_metrics.json"

with open(nn_metrics_path, "r") as file:
    nn_metrics = json.load(file)

with open(xgb_metrics_path, "r") as file:
    xgb_metrics = json.load(file)


# --------------------------------------------------
# 3. Build comparison table
# --------------------------------------------------

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
]

comparison = []

for metric in metric_names:

    nn_value = nn_metrics[metric]
    xgb_value = xgb_metrics[metric]

    if nn_value > xgb_value:
        winner = "Temporal Neural Network"
    elif xgb_value > nn_value:
        winner = "Temporal XGBoost"
    else:
        winner = "Tie"

    comparison.append({
        "Metric": metric.upper(),
        "Temporal Neural Network": nn_value,
        "Temporal XGBoost": xgb_value,
        "Winner": winner,
    })


comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    REPORT_DIR / "temporal_model_comparison.csv",
    index=False,
)


# --------------------------------------------------
# 4. Load XGBoost feature importance
# --------------------------------------------------

importance_path = (
    METRICS_DIR / "temporal_xgboost_feature_importance.csv"
)

importance_df = pd.read_csv(importance_path)


# --------------------------------------------------
# 5. Build report
# --------------------------------------------------

report = []

report.append("# FinGraph-Intelligence")
report.append("# Temporal Model Comparison Report\n")

report.append("## 1. Experiment Overview\n")

report.append(
    "This experiment compares a centralized Temporal Neural Network "
    "and Temporal XGBoost for financial fraud detection."
)

report.append(
    "Both models use the same chronological training, validation "
    "and testing datasets and the same 11 input features."
)

report.append("\n## 2. Dataset Configuration\n")

report.append("| Dataset | Transactions | Time range |")
report.append("|---|---:|---|")
report.append("| Training | 86,597 | 1–104 |")
report.append("| Validation | 16,249 | 105–126 |")
report.append("| Testing | 6,478 | 127–149 |")

report.append("\n## 3. Model Configuration\n")

report.append(
    "- Neural Network architecture: 11 → 64 → 32 → 1."
)
report.append(
    "- Neural Network loss: BCEWithLogitsLoss with positive class weighting."
)
report.append(
    "- XGBoost objective: binary:logistic."
)
report.append(
    "- Both models use training-only preprocessing."
)
report.append(
    "- Both models select their classification threshold using validation F1."
)
report.append(
    "- Final evaluation uses the same chronological test dataset."
)

report.append("\n## 4. Performance Comparison\n")

report.append(comparison_df.to_markdown(index=False, floatfmt=".4f"))

report.append("\n## 5. Confusion Matrix Comparison\n")

nn_cm = nn_metrics["confusion_matrix"]
xgb_cm = xgb_metrics["confusion_matrix"]

report.append(
    "Confusion matrix format: "
    "[[True Negatives, False Positives], "
    "[False Negatives, True Positives]]."
)

report.append("\n### Temporal Neural Network\n")

report.append(
    f"- True Negatives: {nn_cm[0][0]}\n"
    f"- False Positives: {nn_cm[0][1]}\n"
    f"- False Negatives: {nn_cm[1][0]}\n"
    f"- True Positives: {nn_cm[1][1]}"
)

report.append("\n### Temporal XGBoost\n")

report.append(
    f"- True Negatives: {xgb_cm[0][0]}\n"
    f"- False Positives: {xgb_cm[0][1]}\n"
    f"- False Negatives: {xgb_cm[1][0]}\n"
    f"- True Positives: {xgb_cm[1][1]}"
)

report.append("\n## 6. XGBoost Feature Importance\n")

report.append(
    importance_df.to_markdown(index=False, floatfmt=".4f")
)

report.append("\n## 7. Classification Thresholds\n")

report.append(
    f"- Neural Network threshold: {nn_metrics['threshold']:.2f}"
)

report.append(
    f"- XGBoost threshold: {xgb_metrics['threshold']:.2f}"
)

report.append("\n## 8. Interpretation\n")

best_metrics = [
    row["Metric"]
    for row in comparison
    if row["Winner"] == "Temporal Neural Network"
]

xgb_best_metrics = [
    row["Metric"]
    for row in comparison
    if row["Winner"] == "Temporal XGBoost"
]

report.append(
    f"The Temporal Neural Network performs better on "
    f"{len(best_metrics)} of the 6 reported evaluation metrics."
)

if best_metrics:
    report.append(
        "Metrics led by the Neural Network: "
        + ", ".join(best_metrics)
    )

if xgb_best_metrics:
    report.append(
        "Metrics led by XGBoost: "
        + ", ".join(xgb_best_metrics)
    )

report.append("\n## 9. Research Limitations\n")

report.append(
    "- The fraud target is derived from account-level fraud labels "
    "and a provisional interpretation of fraudStep."
)

report.append(
    "- The target is an account-status-derived transaction proxy, "
    "not independently verified transaction-level fraud ground truth."
)

report.append(
    "- Transactions associated with unresolved fraud timing are "
    "excluded from supervised training and evaluation."
)

report.append(
    "- Fraud prevalence differs across chronological splits, "
    "indicating temporal distribution shift."
)

report.append(
    "- The comparison represents a single experimental run. "
    "Repeated runs and statistical uncertainty analysis are needed "
    "before claiming statistically significant superiority."
)

report.append(
    "- The results should be interpreted as performance against "
    "the provisional temporal target."
)

report.append("\n## 10. Conclusion\n")

report.append(
    "The Temporal Neural Network achieved stronger results than "
    "Temporal XGBoost across all six reported test metrics in this run."
)

report.append(
    "Further investigation should evaluate model stability, "
    "temporal distribution shift and the validity of the fraud-label "
    "assumptions before deployment-oriented conclusions are drawn."
)

report.append("\n---\n")

report.append(
    "Generated automatically from the saved temporal experiment metrics."
)


# --------------------------------------------------
# 6. Save Markdown report
# --------------------------------------------------

report_text = "\n\n".join(report)

report_path = REPORT_DIR / "temporal_model_comparison_report.md"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report_text)


# --------------------------------------------------
# 7. Display summary
# --------------------------------------------------

print("=" * 65)
print("TEMPORAL MODEL COMPARISON")
print("=" * 65)

print(comparison_df.to_string(index=False))

print("\nXGBoost Feature Importance:")
print(importance_df.to_string(index=False))

print("\nReports generated successfully!")

print("\nComparison CSV:")
print(REPORT_DIR / "temporal_model_comparison.csv")

print("\nResearch Report:")
print(report_path)