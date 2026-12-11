"""Derive simulated GraphSAGE client partitions from the bundled account lists."""

import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_graph_data import load_federated_partitions

GRAPH_PATH = PROJECT_ROOT / "Data" / "processed" / "graphsage_data.pt"
ACCOUNT_PARTITION_DIR = PROJECT_ROOT / "Data" / "bank_partitions"
OUTPUT_DIR = PROJECT_ROOT / "Data" / "processed" / "federated"


def _account_key(value):
    if pd.isna(value):
        raise ValueError("Account partition contains a missing account_id.")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if numeric.is_integer():
        return int(numeric)
    return str(value)


def main():
    if not GRAPH_PATH.is_file():
        raise FileNotFoundError(f"Processed graph is missing: {GRAPH_PATH}")
    graph_data = torch.load(GRAPH_PATH, map_location="cpu", weights_only=False)
    account_ids = graph_data.get("account_ids")
    if not isinstance(account_ids, list) or not account_ids:
        raise ValueError("Graph data must contain a non-empty account_ids list.")

    account_to_node = {}
    for node_index, account_id in enumerate(account_ids):
        key = _account_key(account_id)
        if key in account_to_node:
            raise ValueError(f"Duplicate graph account ID: {account_id}")
        account_to_node[key] = node_index

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assigned_nodes = set()
    excluded_accounts = 0
    for bank_number, bank_letter in enumerate(("A", "B", "C"), start=1):
        source_path = ACCOUNT_PARTITION_DIR / f"Bank_{bank_letter}_accounts.csv"
        if not source_path.is_file():
            raise FileNotFoundError(f"Account partition is missing: {source_path}")

        accounts = pd.read_csv(source_path)
        if "account_id" not in accounts.columns or accounts.empty:
            raise ValueError(
                f"{source_path.name} must contain a non-empty account_id column."
            )
        keys = [_account_key(value) for value in accounts["account_id"]]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{source_path.name} contains duplicate account IDs.")

        node_indices = []
        for key in keys:
            node_index = account_to_node.get(key)
            if node_index is None:
                excluded_accounts += 1
                continue
            if node_index in assigned_nodes:
                raise ValueError(
                    f"Graph account {account_ids[node_index]} appears in multiple banks."
                )
            assigned_nodes.add(node_index)
            node_indices.append(node_index)

        output_path = OUTPUT_DIR / f"Bank_{bank_number}_nodes.csv"
        pd.DataFrame({"node_index": node_indices}).to_csv(output_path, index=False)
        print(f"Bank_{bank_number}: {len(node_indices)} historical graph accounts")

    expected_nodes = set(range(len(account_ids)))
    if assigned_nodes != expected_nodes:
        missing = len(expected_nodes - assigned_nodes)
        raise ValueError(
            f"Account lists do not partition the historical graph: "
            f"{missing} graph accounts are unassigned."
        )

    partitions = load_federated_partitions(PROJECT_ROOT, len(account_ids))
    print(f"Validated {len(partitions)} non-overlapping, complete client partitions.")
    print(
        f"Excluded {excluded_accounts} listed accounts absent from the historical "
        "graph because they have no node in the graph data."
    )
    print("Partition source: bundled benchmark account lists; this is a simulation.")


if __name__ == "__main__":
    main()
