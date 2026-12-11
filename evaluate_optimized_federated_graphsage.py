
import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from federated_graph_data import (
    load_federated_partitions,
    make_local_graph
)

from graphsage_model import GraphSAGE


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data" / "processed" / "graphsage_data.pt"

OPT_DIR = ROOT / "results" / "optimization_federated_graphsage"

MODEL_PATH = OPT_DIR / "best_federated_graphsage.pth"

CONFIG_PATH = OPT_DIR / "best_config.json"

METRICS_PATH = OPT_DIR / "test_metrics.csv"

PREDICTIONS_PATH = OPT_DIR / "test_predictions.csv"


def main():

    print("Loading optimised Federated GraphSAGE...")

    graph_data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False
    )

    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    if config["feature_columns"] != list(graph_data["feature_columns"]):
        raise ValueError("Feature columns do not match.")

    hidden_dim = config["best_parameters"]["hidden_dim"]
    threshold = config["threshold"]

    model = GraphSAGE(
        input_dim=graph_data["x"].shape[1],
        hidden_dim=hidden_dim
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    partitions = load_federated_partitions(
        ROOT,
        graph_data["x"].shape[0]
    )

    all_labels = []
    all_probabilities = []
    prediction_rows = []

    print("Evaluating test accounts...")

    with torch.no_grad():

        for bank, nodes in partitions.items():

            graph = make_local_graph(
                graph_data,
                nodes
            )

            mask = graph["test_mask"]

            if not mask.any():
                raise ValueError(f"{bank} has no test accounts.")

            logits = model(
                graph["x"],
                graph["edge_index"]
            )

            probabilities = torch.sigmoid(logits[mask]).numpy()

            labels = (
                graph["y"][mask].numpy().astype(int)
            )

            account_ids = np.asarray(
                graph["account_ids"],
                dtype=object
            )[mask.numpy()]

            predictions = (
                probabilities >= threshold
            ).astype(int)

            all_labels.extend(labels.tolist())

            all_probabilities.extend(
                probabilities.tolist()
            )

            for account, actual, probability, predicted in zip(
                account_ids,
                labels,
                probabilities,
                predictions
            ):

                prediction_rows.append({
                    "bank": bank,
                    "account_id": account,
                    "actual": int(actual),
                    "fraud_probability": float(probability),
                    "predicted_label": int(predicted)
                })

    y_true = np.asarray(all_labels, dtype=int)

    y_prob = np.asarray(
        all_probabilities,
        dtype=float
    )

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite prediction probabilities.")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    metrics = {
        "Model": "Optimized Federated GraphSAGE",
        "Evaluation": "Client-local test subgraphs",
        "Hidden_Dimension": hidden_dim,
        "Threshold": threshold,
        "Test_Accounts": len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1_Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC_AUC": (
            roc_auc_score(y_true, y_prob)
            if len(np.unique(y_true)) == 2
            else np.nan
        ),
        "Average_Precision": average_precision_score(
            y_true, y_prob
        ),
        "True_Negatives": int(matrix[0, 0]),
        "False_Positives": int(matrix[0, 1]),
        "False_Negatives": int(matrix[1, 0]),
        "True_Positives": int(matrix[1, 1])
    }

    pd.DataFrame([metrics]).to_csv(
        METRICS_PATH,
        index=False
    )

    pd.DataFrame(prediction_rows).to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\n========== TEST RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

    print("\nSaved metrics:", METRICS_PATH)

    print("Saved predictions:", PREDICTIONS_PATH)


if __name__ == "__main__":
    main()
