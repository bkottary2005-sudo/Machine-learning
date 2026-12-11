
"""
Optimise simulated Federated GraphSAGE using FedAvg.

Original project files and checkpoints remain unchanged.
Configuration selection uses validation data only.
"""

import copy
import json
import random
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from federated_graph_data import (
    load_federated_partitions,
    make_local_graph,
)
from graphsage_model import GraphSAGE


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data" / "processed" / "graphsage_data.pt"

OUTPUT_DIR = ROOT / "results" / "optimization_federated_graphsage"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fedavg(client_weights, client_sizes):

    total = sum(client_sizes)

    result = copy.deepcopy(client_weights[0])

    for key in result:

        result[key] = sum(
            weights[key] * (size / total)
            for weights, size in zip(client_weights, client_sizes)
        )

    return result


def validation_predictions(model, graphs):

    labels = []
    probabilities = []

    model.eval()

    with torch.no_grad():

        for graph in graphs.values():

            mask = graph["val_mask"]

            logits = model(
                graph["x"],
                graph["edge_index"]
            )

            probs = torch.sigmoid(logits[mask])

            labels.extend(
                graph["y"][mask].numpy().astype(int).tolist()
            )

            probabilities.extend(probs.numpy().tolist())

    return np.asarray(labels), np.asarray(probabilities)


def find_best_threshold(labels, probabilities):

    best_f1 = -1
    best_threshold = 0.5

    for threshold in np.arange(0.05, 0.96, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold, best_f1


def train_configuration(graphs, input_dim, config):

    model = GraphSAGE(
        input_dim=input_dim,
        hidden_dim=config["hidden_dim"]
    )

    global_weights = copy.deepcopy(model.state_dict())

    best_loss = float("inf")
    best_weights = None
    best_round = 0

    round_history = []

    for round_number in range(1, config["rounds"] + 1):

        client_weights = []
        client_sizes = []

        for bank, graph in graphs.items():

            local_model = GraphSAGE(
                input_dim=input_dim,
                hidden_dim=config["hidden_dim"]
            )

            local_model.load_state_dict(global_weights)

            optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=config["learning_rate"],
                weight_decay=config["weight_decay"]
            )

            train_mask = graph["train_mask"]

            labels = graph["y"][train_mask]

            positives = int(labels.sum().item())
            negatives = len(labels) - positives

            if positives == 0:
                raise ValueError(
                    f"{bank} has no positive training labels."
                )

            pos_weight = torch.tensor(
                negatives / positives,
                dtype=torch.float32
            )

            criterion = torch.nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )

            for _ in range(config["local_epochs"]):

                local_model.train()

                optimizer.zero_grad()

                logits = local_model(
                    graph["x"],
                    graph["edge_index"]
                )

                loss = criterion(
                    logits[train_mask],
                    graph["y"][train_mask]
                )

                loss.backward()

                optimizer.step()

            client_weights.append({
                key: value.detach().clone()
                for key, value in local_model.state_dict().items()
            })

            client_sizes.append(
                int(train_mask.sum().item())
            )

        global_weights = fedavg(
            client_weights,
            client_sizes
        )

        model.load_state_dict(global_weights)

        # Calculate validation loss across clients.
        total_loss = 0.0
        total_nodes = 0

        model.eval()

        with torch.no_grad():

            for graph in graphs.values():

                mask = graph["val_mask"]

                logits = model(
                    graph["x"],
                    graph["edge_index"]
                )

                loss = F.binary_cross_entropy_with_logits(
                    logits[mask],
                    graph["y"][mask],
                    reduction="sum"
                )

                total_loss += loss.item()
                total_nodes += int(mask.sum().item())

        validation_loss = total_loss / total_nodes

        round_history.append({
            "round": round_number,
            "validation_loss": validation_loss
        })

        if validation_loss < best_loss:

            best_loss = validation_loss

            best_weights = copy.deepcopy(global_weights)

            best_round = round_number

        print(
            f"Round {round_number}/{config['rounds']} "
            f"| Validation Loss: {validation_loss:.5f}"
        )

    model.load_state_dict(best_weights)

    labels, probabilities = validation_predictions(
        model,
        graphs
    )

    threshold, validation_f1 = find_best_threshold(
        labels,
        probabilities
    )

    return {
        "weights": best_weights,
        "threshold": threshold,
        "validation_f1": validation_f1,
        "validation_loss": best_loss,
        "best_round": best_round,
        "round_history": round_history
    }


def main():

    set_seed(SEED)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    graph_data = torch.load(
        DATA_PATH,
        map_location="cpu",
        weights_only=False
    )

    partitions = load_federated_partitions(
        ROOT,
        graph_data["x"].shape[0]
    )

    graphs = {
        bank: make_local_graph(graph_data, nodes)
        for bank, nodes in partitions.items()
    }

    for bank, graph in graphs.items():

        if not graph["train_mask"].any():
            raise ValueError(f"{bank} has no training nodes.")

        if not graph["val_mask"].any():
            raise ValueError(f"{bank} has no validation nodes.")

    input_dim = graph_data["x"].shape[1]

    # Compact hyperparameter search.
    configurations = []

    for hidden, lr, epochs, rounds, dropout, decay in product(
        [64, 128],
        [0.001, 0.0005],
        [3, 5],
        [5, 10],
        [0.2, 0.3],
        [0.0001, 0.001]
    ):

        configurations.append({
            "hidden_dim": hidden,
            "learning_rate": lr,
            "local_epochs": epochs,
            "rounds": rounds,
            "dropout": dropout,
            "weight_decay": decay
        })

    # Dropout is configured through the existing model's
    # fixed dropout value (0.3). Other dropout values require
    # changing the model architecture, so only 0.3 is valid.
    configurations = [
        c for c in configurations
        if c["dropout"] == 0.3
    ]

    results = []

    best_result = None
    best_config = None
    best_f1 = -1

    for index, config in enumerate(configurations, 1):

        print("\n" + "=" * 55)
        print(f"Configuration {index}/{len(configurations)}")
        print(config)

        set_seed(SEED)

        result = train_configuration(
            graphs,
            input_dim,
            config
        )

        row = {
            **config,
            "validation_f1": result["validation_f1"],
            "validation_loss": result["validation_loss"],
            "threshold": result["threshold"],
            "best_round": result["best_round"]
        }

        results.append(row)

        print(
            f"Validation F1: {result['validation_f1']:.4f}"
        )

        if result["validation_f1"] > best_f1:

            best_f1 = result["validation_f1"]

            best_result = result
            best_config = config

    # Save tuning history.
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "tuning_results.csv",
        index=False
    )

    # Save best model.
    torch.save(
        best_result["weights"],
        OUTPUT_DIR / "best_federated_graphsage.pth"
    )

    final_config = {
        "model": "Optimized Federated GraphSAGE",
        "training_mode": "simulated FedAvg on isolated account subgraphs",
        "feature_columns": list(graph_data["feature_columns"]),
        "client_count": len(graphs),
        "best_parameters": best_config,
        "best_round": best_result["best_round"],
        "validation_f1": best_result["validation_f1"],
        "validation_loss": best_result["validation_loss"],
        "threshold": best_result["threshold"],
        "privacy_notice": (
            "Simulated account partitions; no formal privacy guarantee."
        )
    }

    with open(
        OUTPUT_DIR / "best_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(final_config, file, indent=4)

    pd.DataFrame(
        best_result["round_history"]
    ).to_csv(
        OUTPUT_DIR / "best_round_history.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("OPTIMISATION COMPLETED")
    print("=" * 55)

    print("Best configuration:", best_config)
    print("Best validation F1:", round(best_f1, 4))
    print("Best threshold:", best_result["threshold"])

    print("\nSaved files in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
