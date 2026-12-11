"""Evaluate the simulated FedAvg checkpoint on isolated client test subgraphs."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_graph_data import load_federated_partitions, make_local_graph
from graphsage_model import GraphSAGE

DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "graphsage_data.pt"
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "federated_graphsage_simulated_model.pth"
CONFIG_PATH = PROJECT_ROOT / "results" / "models" / "federated_graphsage_simulated_config.json"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "federated_graphsage_simulated_metrics.csv"
PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "federated_graphsage_simulated_predictions.csv"
)
THRESHOLD = 0.5


def main():
    required_paths = (DATA_PATH, MODEL_PATH, CONFIG_PATH)
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Federated evaluation inputs are missing: {missing}")

    graph_data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if config.get("feature_columns") != graph_data.get("feature_columns"):
        raise ValueError("Federated checkpoint feature order does not match graph data.")
    if config.get("training_mode") != "simulated FedAvg on isolated account subgraphs":
        raise ValueError("Federated checkpoint configuration has an unsupported mode.")

    partitions = load_federated_partitions(PROJECT_ROOT, graph_data["x"].shape[0])
    model = GraphSAGE(
        input_dim=graph_data["x"].shape[1],
        hidden_dim=64,
    )
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    all_labels = []
    all_probabilities = []
    prediction_rows = []
    with torch.no_grad():
        for bank, node_indices in partitions.items():
            local_graph = make_local_graph(graph_data, node_indices)
            test_mask = local_graph["test_mask"]
            if not test_mask.any():
                raise ValueError(f"{bank} has no test nodes.")
            probabilities = torch.sigmoid(
                model(local_graph["x"], local_graph["edge_index"])
            )[test_mask].cpu().numpy()
            labels = local_graph["y"][test_mask].cpu().numpy().astype(int)
            account_ids = np.asarray(local_graph["account_ids"], dtype=object)[
                test_mask.numpy()
            ]
            all_labels.extend(labels.tolist())
            all_probabilities.extend(probabilities.tolist())
            prediction_rows.extend({
                "bank": bank,
                "account_id": account_id,
                "actual": int(label),
                "fraud_probability": float(probability),
                "predicted_label": int(probability >= THRESHOLD),
            } for account_id, label, probability in zip(
                account_ids, labels, probabilities
            ))

    labels = np.asarray(all_labels, dtype=int)
    probabilities = np.asarray(all_probabilities, dtype=np.float64)
    predictions = (probabilities >= THRESHOLD).astype(int)
    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced non-finite test probabilities.")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    metrics = {
        "Model": "Federated GraphSAGE (simulated partitions)",
        "Evaluation": "client-local induced test subgraphs",
        "Threshold": THRESHOLD,
        "Test_Accounts": len(labels),
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1_Score": f1_score(labels, predictions, zero_division=0),
        "ROC_AUC": (
            roc_auc_score(labels, probabilities)
            if len(np.unique(labels)) == 2
            else np.nan
        ),
        "Average_Precision": average_precision_score(labels, probabilities),
        "True_Negatives": int(matrix[0, 0]),
        "False_Positives": int(matrix[0, 1]),
        "False_Negatives": int(matrix[1, 0]),
        "True_Positives": int(matrix[1, 1]),
        "Privacy_Notice": (
            "Simulated account partitions; does not establish a real-world privacy guarantee."
        ),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
    pd.DataFrame(prediction_rows).to_csv(PREDICTIONS_PATH, index=False)
    print(f"Test accounts: {len(labels)}")
    print(f"F1 score: {metrics['F1_Score']:.6f}")
    print(f"ROC-AUC: {metrics['ROC_AUC']:.6f}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved predictions: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
