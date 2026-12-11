
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEARCH_DIRECTORIES = [
    Path("results"),
    Path("experiments"),
]

OUTPUT_DIR = Path("results/model_comparison")

OUTPUT_CSV = OUTPUT_DIR / "final_model_comparison.csv"
OUTPUT_TXT = OUTPUT_DIR / "final_model_comparison.txt"

METRIC_ALIASES = {
    "accuracy": ["accuracy", "acc"],
    "precision": ["precision"],
    "recall": ["recall", "sensitivity"],
    "f1_score": ["f1_score", "f1", "f1-score"],
    "roc_auc": ["roc_auc", "roc-auc", "auc_roc"],
    "average_precision": [
        "average_precision",
        "pr_auc_ap",
        "pr_auc",
        "avg_precision",
    ],
}

MODEL_PATTERNS = {
    "Federated GraphSAGE": ["federated_graphsage"],
    "Historical GraphSAGE": ["graphsage"],
    "XGBoost": ["xgboost", "xgb"],
    "Centralized ML": ["centralized"],
}

PREDICTION_FILES = {
    "Federated GraphSAGE":
        Path("results/metrics/federated_graphsage_predictions.csv"),

    "XGBoost":
        Path("results/metrics/xgboost_test_predictions.csv"),
}

PREDICTION_COLUMNS = {
    "Federated GraphSAGE": {
        "actual": "Actual",
        "probability": "Fraud_Probability",
    },
    "XGBoost": {
        "actual": "actual_label",
        "probability": "fraud_probability",
    },
}


# --------------------------------------------------
# MODEL IDENTIFICATION
# --------------------------------------------------

def identify_model(text):

    text = str(text).lower().replace("-", "_")

    for model, patterns in MODEL_PATTERNS.items():
        if any(pattern in text for pattern in patterns):
            return model

    return None


# --------------------------------------------------
# LOAD METRIC FILES
# --------------------------------------------------

def load_artifact(file_path):

    try:

        if file_path.suffix.lower() == ".json":

            with open(file_path, encoding="utf-8") as file:
                content = json.load(file)

            if isinstance(content, dict):
                return [content]

            if isinstance(content, list):
                return [
                    item for item in content
                    if isinstance(item, dict)
                ]

        elif file_path.suffix.lower() == ".csv":

            df = pd.read_csv(file_path)

            return df.to_dict(orient="records")

    except Exception as error:
        print(f"Could not read {file_path}: {error}")

    return []


# --------------------------------------------------
# METRIC EXTRACTION
# --------------------------------------------------

def normalize_key(key):

    return (
        str(key)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def extract_metric(record, aliases):

    normalized = {
        normalize_key(key): value
        for key, value in record.items()
    }

    for alias in aliases:

        key = normalize_key(alias)

        if key not in normalized:
            continue

        try:

            value = float(normalized[key])

            if pd.notna(value):
                return value

        except (ValueError, TypeError):
            pass

    return None


# --------------------------------------------------
# DISCOVER METRIC FILES
# --------------------------------------------------

def discover_files():

    files = []

    for directory in SEARCH_DIRECTORIES:

        if directory.exists():

            for extension in ("*.json", "*.csv"):
                files.extend(directory.rglob(extension))

    excluded = {
        OUTPUT_CSV.name.lower(),
        "graphsage_training_history.csv",
        "federated_graphsage_predictions.csv",
        "xgboost_test_predictions.csv",
    }

    return sorted(
        file.resolve()
        for file in files
        if file.name.lower() not in excluded
    )


# --------------------------------------------------
# COLLECT STORED METRICS
# --------------------------------------------------

def collect_metrics():

    model_results = {}
    source_files = {}

    for file_path in discover_files():

        for record in load_artifact(file_path):

            model = identify_model(
                str(file_path) + " " +
                str(record.get("model", record.get("model_name", "")))
            )

            if model is None:
                continue

            metrics = {
                name: extract_metric(record, aliases)
                for name, aliases in METRIC_ALIASES.items()
            }

            if all(value is None for value in metrics.values()):
                continue

            existing = model_results.get(model)

            current_count = sum(
                value is not None for value in metrics.values()
            )

            existing_count = (
                sum(value is not None for value in existing.values())
                if existing else -1
            )

            if current_count > existing_count:

                model_results[model] = metrics
                source_files[model] = str(file_path)

    return model_results, source_files


# --------------------------------------------------
# CALCULATE METRICS FROM PREDICTIONS
# --------------------------------------------------

def calculate_prediction_metrics(model, metrics):

    prediction_file = PREDICTION_FILES.get(model)

    if prediction_file is None or not prediction_file.exists():
        return

    columns = PREDICTION_COLUMNS[model]

    try:

        df = pd.read_csv(prediction_file)

        actual = pd.to_numeric(
            df[columns["actual"]],
            errors="coerce"
        )

        probability = pd.to_numeric(
            df[columns["probability"]],
            errors="coerce"
        )

        valid = actual.notna() & probability.notna()

        actual = actual[valid]
        probability = probability[valid]

        if actual.nunique() < 2:
            print(f"Cannot calculate ranking metrics for {model}.")
            return

        if metrics.get("roc_auc") is None:

            metrics["roc_auc"] = roc_auc_score(
                actual,
                probability
            )

        if metrics.get("average_precision") is None:

            metrics["average_precision"] = average_precision_score(
                actual,
                probability
            )

        print(
            f"\nCalculated missing metrics from: {prediction_file}"
        )

    except Exception as error:
        print(f"Prediction metric calculation failed for {model}: {error}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("DYNAMIC FINAL MODEL COMPARISON")
    print("=" * 65)

    model_results, source_files = collect_metrics()

    expected_models = [
        "XGBoost",
        "Centralized ML",
        "Historical GraphSAGE",
        "Federated GraphSAGE",
    ]

    rows = []

    for model in expected_models:

        if model not in model_results:

            print(f"\nNo stored metrics found for {model}")
            continue

        metrics = model_results[model]

        calculate_prediction_metrics(model, metrics)

        row = {
            "model": model,
            **metrics,
            "source_file": source_files[model],
        }

        row["prediction_level"] = (
            "Account-level"
            if "GraphSAGE" in model
            else "Transaction-level"
        )

        rows.append(row)

        print(f"\n{model}")
        print("Source:", source_files[model])

        for name, value in metrics.items():

            if value is not None:
                print(f"{name}: {value:.6f}")
            else:
                print(f"{name}: N/A")

    if not rows:
        raise RuntimeError("No evaluation metrics found.")

    comparison_df = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(OUTPUT_CSV, index=False)

    report = [
        "FINAL MODEL COMPARISON",
        "=" * 65,
        "",
        "Metrics are read from evaluation files.",
        "Missing ROC-AUC and Average Precision are calculated",
        "from saved prediction probabilities where available.",
        "Unavailable metrics are reported as N/A.",
        "",
        "Transaction-level and account-level results are not",
        "necessarily directly comparable.",
        "",
        comparison_df.to_string(index=False),
        "",
        "SOURCE FILES:",
    ]

    for model, source in source_files.items():
        report.append(f"{model}: {source}")

    with open(OUTPUT_TXT, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\nFINAL COMPARISON")
    print(comparison_df.to_string(index=False))

    print("\nSaved:", OUTPUT_CSV)
    print("Saved:", OUTPUT_TXT)

    print("\nSUCCESS: Comparison completed.")


if __name__ == "__main__":
    main()
