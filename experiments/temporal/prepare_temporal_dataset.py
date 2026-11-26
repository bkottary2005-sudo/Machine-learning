import pandas as pd
import numpy as np
from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRANSACTIONS_PATH = (
    PROJECT_ROOT / "Data" / "raw" / "transactions.csv"
)

NODES_PATH = (
    PROJECT_ROOT / "Data" / "raw" / "nodes.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "Data" / "temporal"


# =====================================================
# 2. TEMPORAL SPLIT CONFIGURATION
# =====================================================

TRAIN_END = 104
VALIDATION_END = 126

# Training:   1-104
# Validation: 105-126
# Testing:    127-149


# =====================================================
# 3. LOAD ORIGINAL DATA
# =====================================================

print("=" * 65)
print("TEMPORAL FRAUD DATASET PREPARATION")
print("=" * 65)

transactions = pd.read_csv(TRANSACTIONS_PATH)
nodes = pd.read_csv(NODES_PATH)

transactions["original_transaction_id"] = np.arange(
    len(transactions)
)

print("\nTransactions loaded:", len(transactions))
print("Accounts loaded:", len(nodes))


# =====================================================
# 4. CREATE ACCOUNT LABEL MAPPING
# =====================================================

node_mapping = nodes.set_index("nodeid")

transactions["sender_is_fraud"] = (
    transactions["sourceNodeId"]
    .map(node_mapping["isFraud"])
)

transactions["receiver_is_fraud"] = (
    transactions["targetNodeId"]
    .map(node_mapping["isFraud"])
)

transactions["sender_fraudStep"] = (
    transactions["sourceNodeId"]
    .map(node_mapping["fraudStep"])
)

transactions["receiver_fraudStep"] = (
    transactions["targetNodeId"]
    .map(node_mapping["fraudStep"])
)

if transactions[
    ["sender_is_fraud", "receiver_is_fraud",
     "sender_fraudStep", "receiver_fraudStep"]
].isnull().any().any():

    raise ValueError(
        "Some transaction accounts do not have matching node records."
    )


# =====================================================
# 5. CREATE TEMPORAL FRAUD LABELS
# =====================================================

# Assumption for this experiment:
# A known-timing fraudulent account is considered active
# from its recorded fraudStep onward.
#
# This interpretation must be verified against AMLSim
# documentation before claiming definitive fraud onset.

sender_active_fraud = (
    (transactions["sender_is_fraud"] == 1)
    & (transactions["sender_fraudStep"] > 0)
    & (transactions["time"] >= transactions["sender_fraudStep"])
)

receiver_active_fraud = (
    (transactions["receiver_is_fraud"] == 1)
    & (transactions["receiver_fraudStep"] > 0)
    & (transactions["time"] >= transactions["receiver_fraudStep"])
)

# Fraud involving an account whose timing is unknown.

sender_unknown_timing = (
    (transactions["sender_is_fraud"] == 1)
    & (transactions["sender_fraudStep"] == -1)
)

receiver_unknown_timing = (
    (transactions["receiver_is_fraud"] == 1)
    & (transactions["receiver_fraudStep"] == -1)
)

# A transaction is positive if at least one account
# is known to be active as fraudulent.

transactions["temporal_isFraud"] = (
    sender_active_fraud | receiver_active_fraud
).astype(int)

# If no known positive exists, but an endpoint has
# unknown fraud timing, its label is uncertain.

transactions["unknown_timing"] = (
    ~(
        sender_active_fraud | receiver_active_fraud
    )
    & (
        sender_unknown_timing | receiver_unknown_timing
    )
)

transactions["label_status"] = np.where(
    transactions["temporal_isFraud"] == 1,
    "known_fraud",
    np.where(
        transactions["unknown_timing"],
        "unknown_timing",
        "known_legitimate"
    )
)


# =====================================================
# 6. TEMPORAL FEATURE ENGINEERING
# =====================================================

# All account activity features use strictly earlier
# time steps. Transactions within the same time step
# cannot use one another as historical information.

print("\nCalculating historical transaction features...")

transactions = transactions.sort_values(
    ["time", "original_transaction_id"]
).reset_index(drop=True)

# Historical account statistics.

sender_count = {}
receiver_count = {}

sender_total = {}
receiver_total = {}

global_amount_sum = 0.0
global_amount_count = 0

feature_columns = [
    "sender_transaction_count",
    "receiver_transaction_count",
    "sender_total_amount",
    "receiver_total_amount",
    "sender_avg_amount",
    "receiver_avg_amount",
    "amount_deviation"
]

for column in feature_columns:
    transactions[column] = 0.0


for time_step, group in transactions.groupby(
    "time", sort=True
):

    indices = group.index

    # Historical global mean before this time step.

    if global_amount_count > 0:
        historical_mean = (
            global_amount_sum / global_amount_count
        )
    else:
        historical_mean = 0.0

    # Calculate features using previous time steps only.

    for idx in indices:

        row = transactions.loc[idx]

        sender = row["sourceNodeId"]
        receiver = row["targetNodeId"]
        amount = float(row["value"])

        s_count = sender_count.get(sender, 0)
        r_count = receiver_count.get(receiver, 0)

        s_total = sender_total.get(sender, 0.0)
        r_total = receiver_total.get(receiver, 0.0)

        transactions.at[
            idx, "sender_transaction_count"
        ] = s_count

        transactions.at[
            idx, "receiver_transaction_count"
        ] = r_count

        transactions.at[
            idx, "sender_total_amount"
        ] = s_total

        transactions.at[
            idx, "receiver_total_amount"
        ] = r_total

        transactions.at[
            idx, "sender_avg_amount"
        ] = (
            s_total / s_count if s_count > 0 else 0.0
        )

        transactions.at[
            idx, "receiver_avg_amount"
        ] = (
            r_total / r_count if r_count > 0 else 0.0
        )

        transactions.at[
            idx, "amount_deviation"
        ] = amount - historical_mean

    # Update account histories only after all transactions
    # at the current time step have been processed.

    for _, row in group.iterrows():

        sender = row["sourceNodeId"]
        receiver = row["targetNodeId"]
        amount = float(row["value"])

        sender_count[sender] = (
            sender_count.get(sender, 0) + 1
        )

        receiver_count[receiver] = (
            receiver_count.get(receiver, 0) + 1
        )

        sender_total[sender] = (
            sender_total.get(sender, 0.0) + amount
        )

        receiver_total[receiver] = (
            receiver_total.get(receiver, 0.0) + amount
        )

        global_amount_sum += amount
        global_amount_count += 1


# Transaction-level features.

transactions["amount_log"] = np.log1p(
    transactions["value"]
)

transactions["time_step"] = transactions["time"]

transactions["is_self_transaction"] = (
    transactions["sourceNodeId"]
    == transactions["targetNodeId"]
).astype(int)


# =====================================================
# 7. CREATE CHRONOLOGICAL DATA SPLITS
# =====================================================

train_data = transactions[
    transactions["time"] <= TRAIN_END
].copy()

validation_data = transactions[
    (transactions["time"] > TRAIN_END)
    & (transactions["time"] <= VALIDATION_END)
].copy()

test_data = transactions[
    transactions["time"] > VALIDATION_END
].copy()


# =====================================================
# 8. EXCLUDE UNKNOWN-TIMING LABELS
# =====================================================

# Keep all transactions in the master dataset.
# Use only transactions with known labels in the
# primary temporal supervised-learning experiment.

train_known = train_data[
    train_data["label_status"] != "unknown_timing"
].copy()

validation_known = validation_data[
    validation_data["label_status"] != "unknown_timing"
].copy()

test_known = test_data[
    test_data["label_status"] != "unknown_timing"
].copy()


# =====================================================
# 9. SAVE TEMPORAL DATASETS
# =====================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

transactions.to_csv(
    OUTPUT_DIR / "transactions_temporal_all.csv",
    index=False
)

train_known.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

validation_known.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_known.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

transactions[
    transactions["label_status"] == "unknown_timing"
].to_csv(
    OUTPUT_DIR / "unknown_timing.csv",
    index=False
)


# =====================================================
# 10. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 65)
print("TEMPORAL DATASET RESULTS")
print("=" * 65)

print("\nOriginal transactions:", len(transactions))

print("\nLabel distribution:")
print(
    transactions["label_status"]
    .value_counts()
    .to_string()
)

print("\nChronological split sizes:")

print("Training:", len(train_data))
print("Validation:", len(validation_data))
print("Testing:", len(test_data))

print("\nKnown-label split sizes:")

print("Training:", len(train_known))
print("Validation:", len(validation_known))
print("Testing:", len(test_known))

print("\nFraud distribution in known-label splits:")

for name, dataset in [
    ("Training", train_known),
    ("Validation", validation_known),
    ("Testing", test_known)
]:

    print(f"\n{name}:")
    print(
        dataset["temporal_isFraud"]
        .value_counts()
        .sort_index()
        .to_string()
    )


print("\nSaved files:")

for file in OUTPUT_DIR.iterdir():
    if file.is_file():
        print(file.name)

print("\nSUCCESS: Temporal dataset preparation completed!")
print("=" * 65)