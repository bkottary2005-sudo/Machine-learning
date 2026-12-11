"""Train a simulated FedAvg GraphSAGE model on isolated account subgraphs."""

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from federated_graph_data import load_federated_partitions, make_local_graph
from graphsage_model import GraphSAGE

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "graphsage_data.pt"
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "federated_graphsage_simulated_model.pth"
CONFIG_PATH = PROJECT_ROOT / "results" / "models" / "federated_graphsage_simulated_config.json"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

NUM_ROUNDS = 5
LOCAL_EPOCHS = 3
LEARNING_RATE = 0.01
HIDDEN_DIM = 64
RANDOM_STATE = 42


def _validation_loss(model, local_graphs):
    total_loss = 0.0
    total_nodes = 0
    model.eval()
    with torch.no_grad():
        for graph in local_graphs.values():
            mask = graph["val_mask"]
            if not mask.any():
                continue
            logits = model(graph["x"], graph["edge_index"])
            loss = F.binary_cross_entropy_with_logits(
                logits[mask],
                graph["y"][mask],
                reduction="sum",
            )
            total_loss += float(loss.item())
            total_nodes += int(mask.sum())
    if not total_nodes:
        raise ValueError("No validation nodes are available across client partitions.")
    return total_loss / total_nodes


def _fedavg(client_weights, client_sizes):
    total_samples = sum(client_sizes)
    if not total_samples:
        raise ValueError("FedAvg cannot aggregate empty client updates.")
    averaged = copy.deepcopy(client_weights[0])
    for name in averaged:
        averaged[name] = sum(
            weights[name] * (size / total_samples)
            for weights, size in zip(client_weights, client_sizes)
        )
    return averaged


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Processed graph is missing: {DATA_PATH}")
    graph_data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    if not isinstance(graph_data, dict) or not {
        "x", "y", "edge_index", "train_mask", "val_mask", "test_mask",
        "account_ids", "feature_columns",
    }.issubset(graph_data):
        raise ValueError("Processed graph has an incomplete schema.")

    partitions = load_federated_partitions(PROJECT_ROOT, graph_data["x"].shape[0])
    local_graphs = {
        bank: make_local_graph(graph_data, nodes)
        for bank, nodes in partitions.items()
    }
    for bank, graph in local_graphs.items():
        if not graph["train_mask"].any() or not graph["val_mask"].any():
            raise ValueError(f"{bank} has no training or validation nodes.")

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    input_dim = graph_data["x"].shape[1]
    global_model = GraphSAGE(input_dim=input_dim, hidden_dim=HIDDEN_DIM)
    global_weights = copy.deepcopy(global_model.state_dict())
    round_results = []
    best_validation_loss = float("inf")
    best_round = 0
    best_weights = None

    for round_index in range(1, NUM_ROUNDS + 1):
        client_weights = []
        client_sizes = []
        for bank, graph in local_graphs.items():
            local_model = GraphSAGE(input_dim=input_dim, hidden_dim=HIDDEN_DIM)
            local_model.load_state_dict(global_weights)
            optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=LEARNING_RATE,
            )
            train_mask = graph["train_mask"]
            labels = graph["y"][train_mask]
            positive_count = int(labels.sum().item())
            negative_count = int(len(labels) - positive_count)
            if positive_count == 0:
                raise ValueError(f"{bank} training partition has no positive labels.")
            criterion = torch.nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(
                    negative_count / positive_count,
                    dtype=torch.float32,
                )
            )

            for _ in range(LOCAL_EPOCHS):
                local_model.train()
                optimizer.zero_grad()
                logits = local_model(graph["x"], graph["edge_index"])
                loss = criterion(logits[train_mask], graph["y"][train_mask])
                loss.backward()
                optimizer.step()

            client_weights.append(
                {
                    name: value.detach().cpu().clone()
                    for name, value in local_model.state_dict().items()
                }
            )
            client_sizes.append(int(train_mask.sum()))

        global_weights = _fedavg(client_weights, client_sizes)
        global_model.load_state_dict(global_weights)
        validation_loss = _validation_loss(global_model, local_graphs)
        round_results.append({
            "round": round_index,
            "local_training_nodes": sum(client_sizes),
            "validation_loss": validation_loss,
        })
        print(
            f"Round {round_index}/{NUM_ROUNDS} | "
            f"validation loss: {validation_loss:.6f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_round = round_index
            best_weights = copy.deepcopy(global_weights)

    if best_weights is None:
        raise RuntimeError("Federated training did not produce a best model.")

    model_path = MODEL_PATH
    config_path = CONFIG_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, model_path)
    with config_path.open("w", encoding="utf-8") as config_file:
        json.dump({
            "model": "Federated GraphSAGE",
            "training_mode": "simulated FedAvg on isolated account subgraphs",
            "partition_source": "Data/bank_partitions/Bank_{A,B,C}_accounts.csv",
            "feature_columns": list(graph_data["feature_columns"]),
            "client_count": len(local_graphs),
            "rounds": NUM_ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "best_round": best_round,
            "best_validation_loss": best_validation_loss,
            "preprocessing": (
                "Features and scaler were prepared centrally before account partitioning."
            ),
            "privacy_claim": (
                "Simulation only; this does not establish a real-world privacy guarantee."
            ),
        }, config_file, indent=2)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    rounds_path = METRICS_DIR / "federated_graphsage_simulated_rounds.csv"
    pd.DataFrame(round_results).to_csv(rounds_path, index=False)
    print(f"Best validation round: {best_round}")
    print(f"Saved simulated federated checkpoint: {model_path}")
    print(f"Saved configuration: {config_path}")
    print(f"Saved round history: {rounds_path}")


if __name__ == "__main__":
    main()
