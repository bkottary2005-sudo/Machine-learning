"""Helpers for deterministic account-partitioned GraphSAGE experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_federated_partitions(project_root: Path, node_count: int, num_banks: int = 3):
    partition_dir = project_root / "Data" / "processed" / "federated"
    partitions = {}
    seen_nodes = set()

    for bank_number in range(1, num_banks + 1):
        bank_name = f"Bank_{bank_number}"
        path = partition_dir / f"{bank_name}_nodes.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing generated partition {path}; run "
                "experiments/prepare_federated_partitions.py first."
            )

        frame = pd.read_csv(path)
        if list(frame.columns) != ["node_index"] or frame.empty:
            raise ValueError(f"{path.name} must contain non-empty node_index data.")
        values = pd.to_numeric(frame["node_index"], errors="raise").to_numpy()
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{path.name} contains invalid node indices.")

        nodes = torch.tensor(values.copy(), dtype=torch.long)
        node_set = set(nodes.tolist())
        if len(node_set) != len(nodes):
            raise ValueError(f"{path.name} contains duplicate node indices.")
        if min(node_set) < 0 or max(node_set) >= node_count:
            raise ValueError(f"{path.name} contains out-of-range node indices.")
        if seen_nodes.intersection(node_set):
            raise ValueError("Federated client partitions overlap.")

        seen_nodes.update(node_set)
        partitions[bank_name] = nodes

    if seen_nodes != set(range(node_count)):
        missing = node_count - len(seen_nodes)
        raise ValueError(
            f"Federated partitions must cover every graph node exactly once "
            f"({missing} graph nodes are unassigned)."
        )
    return partitions


def make_local_graph(graph_data, global_node_indices):
    """Build an induced subgraph so client computation never reads peer nodes."""
    global_node_indices = global_node_indices.to(dtype=torch.long, device="cpu")
    node_count = graph_data["x"].shape[0]
    if global_node_indices.numel() == 0:
        raise ValueError("A local graph cannot be empty.")
    if (
        global_node_indices.min().item() < 0
        or global_node_indices.max().item() >= node_count
    ):
        raise ValueError("Local graph contains an out-of-range node index.")

    global_to_local = torch.full((node_count,), -1, dtype=torch.long)
    global_to_local[global_node_indices] = torch.arange(len(global_node_indices))
    global_edges = graph_data["edge_index"].to(dtype=torch.long, device="cpu")
    mapped_edges = global_to_local[global_edges]
    local_edge_index = mapped_edges[:, (mapped_edges >= 0).all(dim=0)]

    return {
        "x": graph_data["x"][global_node_indices].clone(),
        "y": graph_data["y"][global_node_indices].clone(),
        "edge_index": local_edge_index.contiguous(),
        "train_mask": graph_data["train_mask"][global_node_indices].clone(),
        "val_mask": graph_data["val_mask"][global_node_indices].clone(),
        "test_mask": graph_data["test_mask"][global_node_indices].clone(),
        "global_node_indices": global_node_indices.clone(),
        "account_ids": [
            graph_data["account_ids"][index]
            for index in global_node_indices.tolist()
        ],
    }
