"""Evaluate the saved temporal model with a validation-selected threshold."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.model import AMLModel
from model_contract import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    THRESHOLD_SELECTION_METHOD,
    select_f1_threshold,
)

TRAIN_END = 104
VALIDATION_END = 119
DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "centralized_temporal_model.pth"
SCALER_PATH = PROJECT_ROOT / "results" / "models" / "centralized_temporal_scaler.pkl"
CONFIG_PATH = PROJECT_ROOT / "results" / "models" / "centralized_temporal_config.json"
METRICS_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "centralized_temporal_thresholded_metrics.csv"
)
PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "centralized_temporal_thresholded_predictions.csv"
)


def main():
    required_paths = [DATA_PATH, MODEL_PATH, SCALER_PATH, CONFIG_PATH]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Required evaluation files are missing: {missing_paths}")

    data = pd.read_csv(DATA_PATH).sort_values("time").reset_index(drop=True)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, "time"]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Evaluation data is missing columns: {missing_columns}")
    if data[required_columns].isna().any().any():
        raise ValueError("Evaluation data contains missing features or labels.")
    if not np.isfinite(data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).all():
        raise ValueError("Evaluation data contains non-finite features.")
    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Evaluation labels must be binary.")

    validation = data[
        (data["time"] > TRAIN_END) & (data["time"] <= VALIDATION_END)
    ].copy()
    test = data[data["time"] > VALIDATION_END].copy()
    if validation.empty or test.empty:
        raise ValueError("Chronological validation and test partitions must be non-empty.")

    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if config.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError("Saved model feature order does not match the evaluation contract.")

    scaler = joblib.load(SCALER_PATH)
    if getattr(scaler, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ValueError("Saved scaler feature count does not match the model contract.")

    model = AMLModel(input_size=len(FEATURE_COLUMNS))
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    def predict_probabilities(partition):
        scaled = scaler.transform(partition[FEATURE_COLUMNS].to_numpy())
        tensor = torch.as_tensor(scaled, dtype=torch.float32)
        with torch.no_grad():
            return model(tensor).reshape(-1).cpu().numpy()

    validation_probabilities = predict_probabilities(validation)
    threshold = select_f1_threshold(
        validation[TARGET_COLUMN].to_numpy(),
        validation_probabilities,
    )
    configured_threshold = config.get("threshold")
    if configured_threshold is None or not np.isclose(
        threshold, float(configured_threshold), rtol=0, atol=1e-12
    ):
        raise ValueError(
            "Validation-selected threshold does not match the saved model configuration."
        )

    test_probabilities = predict_probabilities(test)
    test_labels = test[TARGET_COLUMN].to_numpy()
    predictions = (test_probabilities >= threshold).astype(int)
    metrics = {
        "model": "Centralized Temporal",
        "train_end_period": TRAIN_END,
        "validation_start_period": TRAIN_END + 1,
        "validation_end_period": VALIDATION_END,
        "test_start_period": int(test["time"].min()),
        "test_end_period": int(test["time"].max()),
        "test_samples": len(test),
        "threshold": threshold,
        "threshold_selection_method": THRESHOLD_SELECTION_METHOD,
        "accuracy": accuracy_score(test_labels, predictions),
        "precision": precision_score(test_labels, predictions, zero_division=0),
        "recall": recall_score(test_labels, predictions, zero_division=0),
        "f1_score": f1_score(test_labels, predictions, zero_division=0),
        "roc_auc": (
            roc_auc_score(test_labels, test_probabilities)
            if len(np.unique(test_labels)) == 2
            else np.nan
        ),
        "average_precision": average_precision_score(
            test_labels, test_probabilities
        ),
    }

    prediction_columns = [
        column
        for column in ("time", "sourceNodeId", "targetNodeId", TARGET_COLUMN)
        if column in test.columns
    ]
    output = test[prediction_columns].copy()
    output["fraud_probability"] = test_probabilities
    output["threshold"] = threshold
    output["predicted_label"] = predictions

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
    output.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Threshold: {threshold:.12g}")
    print(f"Test rows: {len(test)}")
    print(f"F1 score: {metrics['f1_score']:.6f}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
