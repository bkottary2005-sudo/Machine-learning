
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
    f1_score,
    precision_score,
    recall_score,
    average_precision_score
)

from federated_graph_data import (
    load_federated_partitions,
    make_local_graph
)

from graphsage_model import GraphSAGE


ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data" / "processed" / "graphsage_data.pt"

OUT = ROOT / "results" / "optimization_federated_graphsage_v2"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def fedavg(weights, sizes):

    total = sum(sizes)

    result = copy.deepcopy(weights[0])

    for key in result:
        result[key] = sum(
            w[key] * (size / total)
            for w, size in zip(weights, sizes)
        )

    return result


def get_predictions(model, graphs, split):

    labels = []
    probabilities = []

    model.eval()

    with torch.no_grad():

        for graph in graphs.values():

            mask = graph[f"{split}_mask"]

            logits = model(
                graph["x"],
                graph["edge_index"]
            )

            probs = torch.sigmoid(logits[mask])

            labels.extend(
                graph["y"][mask].numpy().astype(int)
            )

            probabilities.extend(probs.numpy())

    return np.asarray(labels), np.asarray(probabilities)


def select_threshold(y, probabilities):

    best_score = -1
    best_threshold = 0.5

    for threshold in np.arange(0.05, 0.96, 0.01):

        pred = (probabilities >= threshold).astype(int)

        score = f1_score(
            y,
            pred,
            zero_division=0
        )

        if score > best_score:

            best_score = score
            best_threshold = float(threshold)

    pred = (
        probabilities >= best_threshold
    ).astype(int)

    precision = precision_score(
        y, pred, zero_division=0
    )

    recall = recall_score(
        y, pred, zero_division=0
    )

    return best_threshold, best_score, precision, recall


def train_config(graphs, input_dim, config):

    model = GraphSAGE(
        input_dim=input_dim,
        hidden_dim=config["hidden_dim"]
    )

    global_weights = copy.deepcopy(model.state_dict())

    best_loss = float("inf")
    best_weights = None
    best_round = 0

    history = []

    for round_no in range(1, config["rounds"] + 1):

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

            mask = graph["train_mask"]

            y_train = graph["y"][mask]

            positive = int(y_train.sum().item())
            negative = len(y_train) - positive

            if positive == 0:
                raise ValueError(
                    f"{bank} has no positive training labels."
                )

            # Tune the strength of class imbalance handling.
            pos_weight = (
                negative / positive
            ) * config["class_weight_multiplier"]

            criterion = torch.nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(
                    pos_weight,
                    dtype=torch.float32
                )
            )

            for _ in range(config["local_epochs"]):

                local_model.train()

                optimizer.zero_grad()

                logits = local_model(
                    graph["x"],
                    graph["edge_index"]
                )

                loss = criterion(
                    logits[mask],
                    graph["y"][mask]
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    local_model.parameters(),
                    max_norm=2.0
                )

                optimizer.step()

            client_weights.append({
                key: value.detach().clone()
                for key, value in local_model.state_dict().items()
            })

            client_sizes.append(int(mask.sum().item()))

        global_weights = fedavg(
            client_weights,
            client_sizes
        )

        model.load_state_dict(global_weights)

        # Validation loss across all clients.
        model.eval()

        total_loss = 0.0
        total_nodes = 0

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

        val_loss = total_loss / total_nodes

        history.append({
            "round": round_no,
            "validation_loss": val_loss
        })

        print(
            f"Round {round_no}/{config['rounds']} "
            f"| Validation loss: {val_loss:.5f}"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            best_weights = copy.deepcopy(global_weights)

            best_round = round_no

    model.load_state_dict(best_weights)

    y_val, p_val = get_predictions(
        model,
        graphs,
        "val"
    )

    threshold, f1, precision, recall = select_threshold(
        y_val,
        p_val
    )

    ap = average_precision_score(y_val, p_val)

    return {
        "weights": best_weights,
        "threshold": threshold,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "average_precision": ap,
        "validation_loss": best_loss,
        "best_round": best_round,
        "history": history
    }


def main():

    set_seed()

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

    configurations = []

    for hidden, lr, epochs, rounds, multiplier, decay in product(
        [64, 128],
        [0.001, 0.0005],
        [3, 5],
        [10, 15],
        [0.5, 1.0, 1.5, 2.0],
        [0.0001]
    ):

        configurations.append({
            "hidden_dim": hidden,
            "learning_rate": lr,
            "local_epochs": epochs,
            "rounds": rounds,
            "class_weight_multiplier": multiplier,
            "weight_decay": decay
        })

    results = []

    best_result = None
    best_config = None
    best_f1 = -1

    for index, config in enumerate(configurations, 1):

        print("\n" + "=" * 55)
        print(f"Configuration {index}/{len(configurations)}")
        print(config)

        set_seed()

        result = train_config(
            graphs,
            input_dim,
            config
        )

        row = {
            **config,
            "validation_f1": result["f1"],
            "validation_precision": result["precision"],
            "validation_recall": result["recall"],
            "validation_average_precision": result["average_precision"],
            "validation_loss": result["validation_loss"],
            "threshold": result["threshold"],
            "best_round": result["best_round"]
        }

        results.append(row)

        print(
            f"Validation F1: {result['f1']:.4f} | "
            f"Precision: {result['precision']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"AP: {result['average_precision']:.4f}"
        )

        if result["f1"] > best_f1:

            best_f1 = result["f1"]

            best_result = result
            best_config = config

    pd.DataFrame(results).to_csv(
        OUT / "tuning_results.csv",
        index=False
    )

    torch.save(
        best_result["weights"],
        OUT / "best_federated_graphsage_v2.pth"
    )

    final_config = {
        "model": "Federated GraphSAGE V2",
        "training_mode": "simulated FedAvg on isolated account subgraphs",
        "feature_columns": list(graph_data["feature_columns"]),
        "best_parameters": best_config,
        "threshold": best_result["threshold"],
        "validation_f1": best_result["f1"],
        "validation_precision": best_result["precision"],
        "validation_recall": best_result["recall"],
        "validation_average_precision": best_result["average_precision"],
        "best_round": best_result["best_round"],
        "privacy_notice": "Simulation only; no formal privacy guarantee."
    }

    with open(
        OUT / "best_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(final_config, file, indent=4)

    pd.DataFrame(
        best_result["history"]
    ).to_csv(
        OUT / "best_round_history.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print("SECOND OPTIMISATION COMPLETED")
    print("=" * 55)

    print("Best configuration:", best_config)
    print("Validation F1:", round(best_result["f1"], 4))
    print("Validation precision:", round(best_result["precision"], 4))
    print("Validation recall:", round(best_result["recall"], 4))
    print("Validation AP:", round(best_result["average_precision"], 4))
    print("Threshold:", best_result["threshold"])

    print("Saved results:", OUT)


if __name__ == "__main__":
    main()
