import os
import numpy as np
import pandas as pd
import networkx as nx

# ==================================================
# CONFIGURATION
# ==================================================

TRANSACTIONS_PATH = "Data/processed/transactions_labeled.csv"
OUTPUT_PATH = "Data/processed/graph_features_temporal.csv"

HISTORICAL_CUTOFF = 104

FEATURE_COLUMNS = [
    "in_degree",
    "out_degree",
    "total_degree",
    "unique_in_neighbors",
    "unique_out_neighbors",
    "unique_neighbors",
    "total_incoming_amount",
    "total_outgoing_amount",
    "avg_incoming_amount",
    "avg_outgoing_amount"
]

# ==================================================
# 1. LOAD DATA
# ==================================================

print("=" * 60)
print("HISTORICAL GRAPH FEATURE ENGINEERING")
print("=" * 60)

transactions = pd.read_csv(TRANSACTIONS_PATH)

required_columns = {
    "sourceNodeId",
    "targetNodeId",
    "value",
    "time",
    "sender_is_fraud",
    "receiver_is_fraud"
}

missing = required_columns - set(transactions.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("Transactions loaded:", len(transactions))

# ==================================================
# 2. NORMALIZE ACCOUNT IDS
# ==================================================

for col in ["sourceNodeId", "targetNodeId"]:
    transactions[col] = (
        transactions[col].astype("string").str.strip()
    )

if transactions[
    ["sourceNodeId", "targetNodeId"]
].isna().any().any():
    raise ValueError("Missing account IDs.")

# ==================================================
# 3. EXTRACT ACCOUNT PROXY LABELS
# ==================================================

sender_labels = transactions[
    ["sourceNodeId", "sender_is_fraud"]
].rename(columns={
    "sourceNodeId": "account_id",
    "sender_is_fraud": "label"
})

receiver_labels = transactions[
    ["targetNodeId", "receiver_is_fraud"]
].rename(columns={
    "targetNodeId": "account_id",
    "receiver_is_fraud": "label"
})

all_labels = pd.concat(
    [sender_labels, receiver_labels],
    ignore_index=True
)

all_labels["account_id"] = (
    all_labels["account_id"].astype("string").str.strip()
)

if all_labels["label"].isna().any():
    raise ValueError("Missing account proxy labels.")

if not set(all_labels["label"].unique()).issubset({0, 1}):
    raise ValueError("Account labels must be binary.")

label_counts = (
    all_labels.groupby("account_id")["label"].nunique()
)

if (label_counts > 1).any():
    raise ValueError("Conflicting account labels detected.")

account_labels = (
    all_labels.groupby("account_id")["label"]
    .first()
    .astype(int)
    .to_dict()
)

print("Account proxy labels extracted:", len(account_labels))

# ==================================================
# 4. SELECT HISTORICAL TRANSACTIONS
# ==================================================

transactions["time"] = pd.to_numeric(
    transactions["time"], errors="coerce"
)

transactions["value"] = pd.to_numeric(
    transactions["value"], errors="coerce"
)

historical_df = transactions[
    transactions["time"] <= HISTORICAL_CUTOFF
].copy()

historical_df = historical_df.dropna(
    subset=["sourceNodeId", "targetNodeId", "time", "value"]
)

if historical_df.empty:
    raise ValueError("No historical transactions found.")

if not np.isfinite(
    historical_df[["time", "value"]].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite historical values detected.")

print("Historical transactions:", len(historical_df))

# ==================================================
# 5. CHECK ACCOUNT LABEL AVAILABILITY
# ==================================================

historical_accounts = (
    set(historical_df["sourceNodeId"])
    | set(historical_df["targetNodeId"])
)

missing_accounts = historical_accounts - set(account_labels)

if missing_accounts:
    raise ValueError(
        f"{len(missing_accounts)} historical accounts "
        "have no proxy label."
    )

# ==================================================
# 6. BUILD HISTORICAL GRAPH
# ==================================================

G = nx.MultiDiGraph()

for row in historical_df.itertuples(index=False):

    G.add_edge(
        row.sourceNodeId,
        row.targetNodeId,
        value=float(row.value),
        time=float(row.time)
    )

print("Historical graph accounts:", G.number_of_nodes())
print("Historical graph edges:", G.number_of_edges())

# ==================================================
# 7. STRUCTURAL FEATURES
# ==================================================

in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())
total_degree = dict(G.degree())

unique_in_neighbors = {
    node: len(set(G.predecessors(node)))
    for node in G.nodes()
}

unique_out_neighbors = {
    node: len(set(G.successors(node)))
    for node in G.nodes()
}

unique_neighbors = {
    node: len(
        set(G.predecessors(node))
        | set(G.successors(node))
    )
    for node in G.nodes()
}

# ==================================================
# 8. HISTORICAL AMOUNT FEATURES
# ==================================================

outgoing = historical_df.groupby("sourceNodeId")["value"]
incoming = historical_df.groupby("targetNodeId")["value"]

total_outgoing_amount = outgoing.sum().to_dict()
total_incoming_amount = incoming.sum().to_dict()

avg_outgoing_amount = outgoing.mean().to_dict()
avg_incoming_amount = incoming.mean().to_dict()

# ==================================================
# 9. BUILD FEATURE DATASET
# ==================================================

feature_data = []

for account in G.nodes():

    feature_data.append({

        "account_id": account,

        "in_degree": in_degree.get(account, 0),
        "out_degree": out_degree.get(account, 0),
        "total_degree": total_degree.get(account, 0),

        "unique_in_neighbors": unique_in_neighbors.get(account, 0),
        "unique_out_neighbors": unique_out_neighbors.get(account, 0),
        "unique_neighbors": unique_neighbors.get(account, 0),

        "total_incoming_amount": total_incoming_amount.get(account, 0),
        "total_outgoing_amount": total_outgoing_amount.get(account, 0),

        "avg_incoming_amount": avg_incoming_amount.get(account, 0),
        "avg_outgoing_amount": avg_outgoing_amount.get(account, 0),

        "account_is_fraud": account_labels[account]

    })

graph_features = pd.DataFrame(feature_data)

# ==================================================
# 10. VALIDATION
# ==================================================

if graph_features.empty:
    raise ValueError("Graph feature dataset is empty.")

if graph_features["account_id"].duplicated().any():
    raise ValueError("Duplicate account IDs.")

if graph_features[FEATURE_COLUMNS].isna().any().any():
    raise ValueError("Missing graph feature values.")

if not np.isfinite(
    graph_features[FEATURE_COLUMNS].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite graph features.")

if (graph_features[FEATURE_COLUMNS] < 0).any().any():
    raise ValueError("Negative graph features detected.")

# ==================================================
# 11. SAVE DATASET
# ==================================================

os.makedirs("Data/processed", exist_ok=True)

graph_features.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==================================================
# 12. RESULTS
# ==================================================

print("\n" + "=" * 60)
print("GRAPH FEATURE ENGINEERING RESULTS")
print("=" * 60)

print("Historical cutoff:", HISTORICAL_CUTOFF)
print("Total accounts:", len(graph_features))
print("Total graph edges:", G.number_of_edges())

print("Fraudulent accounts:",
      int(graph_features["account_is_fraud"].sum()))

print("Legitimate accounts:",
      int((graph_features["account_is_fraud"] == 0).sum()))

print("\nFeature columns:")
print(FEATURE_COLUMNS)

print("\nSample:")
print(graph_features.head().to_string(index=False))

print("\nLabel source: transactions_labeled.csv")
print("Label type: Static proxy account labels")
print("Historical feature cutoff:", HISTORICAL_CUTOFF)

print("\nSaved to:", OUTPUT_PATH)
print("SUCCESS: Graph feature engineering completed!")
print("=" * 60)