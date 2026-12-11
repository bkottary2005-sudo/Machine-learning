
import os
import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_PATH = "Data/processed/graph_features_temporal.csv"
TRANSACTIONS_PATH = "Data/processed/transactions_labeled.csv"
OUTPUT_PATH = "Data/processed/graphsage_data.pt"

RANDOM_STATE = 42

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
    "avg_outgoing_amount",
]

TARGET_COLUMN = "account_is_fraud"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("PREPARING TEMPORAL GRAPHSAGE DATA")
print("=" * 60)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

if not os.path.exists(TRANSACTIONS_PATH):
    raise FileNotFoundError(
        f"Missing transaction file: {TRANSACTIONS_PATH}"
    )

features_df = pd.read_csv(INPUT_PATH)
transactions_df = pd.read_csv(TRANSACTIONS_PATH)

required_columns = ["account_id"] + FEATURE_COLUMNS + [TARGET_COLUMN]

missing_columns = set(required_columns) - set(features_df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in graph features: {missing_columns}"
    )

print("Historical accounts loaded:", len(features_df))


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

if features_df["account_id"].duplicated().any():
    raise ValueError("Duplicate account IDs found.")

if features_df[required_columns].isna().any().any():
    raise ValueError("Missing values found in graph feature data.")

if not set(features_df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only binary labels 0 and 1.")

if (features_df[FEATURE_COLUMNS] < 0).any().any():
    raise ValueError("Negative values detected in graph features.")

features_df[TARGET_COLUMN] = features_df[TARGET_COLUMN].astype(int)


# --------------------------------------------------
# ACCOUNT-LEVEL TRAIN / VALIDATION / TEST SPLIT
# 70% TRAIN, 15% VALIDATION, 15% TEST
# --------------------------------------------------

indices = np.arange(len(features_df))
labels = features_df[TARGET_COLUMN].to_numpy()

train_indices, remaining_indices = train_test_split(
    indices,
    test_size=0.30,
    stratify=labels,
    random_state=RANDOM_STATE,
)

remaining_labels = labels[remaining_indices]

val_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.50,
    stratify=remaining_labels,
    random_state=RANDOM_STATE,
)

print("\nAccount split:")
print("Training accounts:", len(train_indices))
print("Validation accounts:", len(val_indices))
print("Testing accounts:", len(test_indices))


# --------------------------------------------------
# CREATE ACCOUNT ID MAPPING
# --------------------------------------------------

account_ids = features_df["account_id"].tolist()

account_to_index = {
    account_id: index
    for index, account_id in enumerate(account_ids)
}


# --------------------------------------------------
# BUILD HISTORICAL EDGE INDEX
# --------------------------------------------------

historical_cutoff = 104

historical_transactions = transactions_df[
    transactions_df["time"] <= historical_cutoff
].copy()

source_ids = set(historical_transactions["sourceNodeId"])
target_ids = set(historical_transactions["targetNodeId"])

feature_account_ids = set(account_ids)

if not source_ids.issubset(feature_account_ids):
    raise ValueError("Some source accounts are missing from graph features.")

if not target_ids.issubset(feature_account_ids):
    raise ValueError("Some target accounts are missing from graph features.")

source_indices = historical_transactions["sourceNodeId"].map(
    account_to_index
).to_numpy()

target_indices = historical_transactions["targetNodeId"].map(
    account_to_index
).to_numpy()

edge_index = torch.tensor(
    np.vstack([source_indices, target_indices]),
    dtype=torch.long,
)


# --------------------------------------------------
# PREPARE FEATURES AND LABELS
# --------------------------------------------------

X = features_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

y = features_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

# Fit scaler ONLY on training accounts.
scaler = StandardScaler()

scaler.fit(X[train_indices])

X_scaled = scaler.transform(X).astype(np.float32)

x_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)


# --------------------------------------------------
# CREATE MASKS
# --------------------------------------------------

train_mask = torch.zeros(len(features_df), dtype=torch.bool)
val_mask = torch.zeros(len(features_df), dtype=torch.bool)
test_mask = torch.zeros(len(features_df), dtype=torch.bool)

train_mask[train_indices] = True
val_mask[val_indices] = True
test_mask[test_indices] = True


# --------------------------------------------------
# CREATE GRAPH DATA OBJECT
# --------------------------------------------------

graph_data = {
    "x": x_tensor,
    "y": y_tensor,
    "edge_index": edge_index,
    "train_mask": train_mask,
    "val_mask": val_mask,
    "test_mask": test_mask,
    "account_ids": account_ids,
    "feature_columns": FEATURE_COLUMNS,
    "historical_cutoff": historical_cutoff,
    "random_state": RANDOM_STATE,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

torch.save(graph_data, OUTPUT_PATH)


# --------------------------------------------------
# VERIFY SAVED DATA
# --------------------------------------------------

loaded_data = torch.load(
    OUTPUT_PATH,
    map_location="cpu",
    weights_only=False
)

assert loaded_data["x"].shape[0] == len(features_df)
assert loaded_data["y"].shape[0] == len(features_df)
assert loaded_data["edge_index"].shape[0] == 2

assert (
    loaded_data["train_mask"].sum()
    + loaded_data["val_mask"].sum()
    + loaded_data["test_mask"].sum()
) == len(features_df)

assert not torch.any(
    loaded_data["train_mask"] & loaded_data["val_mask"]
)

assert not torch.any(
    loaded_data["train_mask"] & loaded_data["test_mask"]
)

assert not torch.any(
    loaded_data["val_mask"] & loaded_data["test_mask"]
)


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("GRAPHSAGE DATA PREPARATION RESULTS")
print("=" * 60)

print("Total accounts:", len(features_df))
print("Historical transactions:", len(historical_transactions))
print("Graph edges:", edge_index.shape[1])
print("Input features:", len(FEATURE_COLUMNS))

print("\nClass distribution:")
print("Fraudulent accounts:", int(y.sum()))
print("Legitimate accounts:", int(len(y) - y.sum()))

print("\nSplit class distribution:")

for split_name, mask in [
    ("Training", train_mask),
    ("Validation", val_mask),
    ("Testing", test_mask),
]:
    split_labels = y_tensor[mask]

    print(
        f"{split_name}: "
        f"{len(split_labels)} accounts, "
        f"{int(split_labels.sum())} fraud, "
        f"{int(len(split_labels) - split_labels.sum())} legitimate"
    )

print("\nFeature columns:")
print(FEATURE_COLUMNS)

print("\nSaved dataset:", OUTPUT_PATH)

print("\nSUCCESS: GraphSAGE dataset prepared successfully!")

print("=" * 60)
