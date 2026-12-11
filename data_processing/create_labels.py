import pandas as pd
from pathlib import Path

# File paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
transactions_path = PROJECT_ROOT / "Data" / "processed" / "transactions_cleaned.csv"
nodes_path = PROJECT_ROOT / "Data" / "raw" / "nodes.csv"
output_path = PROJECT_ROOT / "Data" / "processed" / "transactions_labeled.csv"

# Load datasets
if not transactions_path.exists():
    raise FileNotFoundError(f"Cleaned transactions not found: {transactions_path}")
if not nodes_path.exists():
    raise FileNotFoundError(f"Node labels not found: {nodes_path}")

transactions = pd.read_csv(transactions_path)
nodes = pd.read_csv(nodes_path)

required_transaction_columns = {"sourceNodeId", "targetNodeId"}
required_node_columns = {"nodeid", "isFraud"}
if missing := required_transaction_columns - set(transactions.columns):
    raise ValueError(f"Transaction columns missing: {sorted(missing)}")
if missing := required_node_columns - set(nodes.columns):
    raise ValueError(f"Node label columns missing: {sorted(missing)}")
if nodes["nodeid"].duplicated().any():
    raise ValueError("Node labels contain duplicate node IDs.")
if nodes["isFraud"].isna().any() or not set(nodes["isFraud"].unique()).issubset({0, 1}):
    raise ValueError("Node fraud labels must contain only binary values 0 and 1.")

# Create account fraud mapping
fraud_mapping = nodes.set_index("nodeid")["isFraud"].to_dict()

unknown_accounts = (
    set(transactions["sourceNodeId"].dropna())
    | set(transactions["targetNodeId"].dropna())
) - set(fraud_mapping)
if unknown_accounts:
    raise ValueError(
        f"Node labels are missing for {len(unknown_accounts)} transaction accounts."
    )

# Label transaction if sender OR receiver is fraudulent
transactions["sender_is_fraud"] = (
    transactions["sourceNodeId"].map(fraud_mapping).astype(int)
)

transactions["receiver_is_fraud"] = (
    transactions["targetNodeId"].map(fraud_mapping).astype(int)
)

transactions["isFraud"] = (
    (transactions["sender_is_fraud"] == 1) |
    (transactions["receiver_is_fraud"] == 1)
).astype(int)

# Save labeled data
transactions.to_csv(output_path, index=False)

print("Labeled dataset created successfully!")
print("Shape:", transactions.shape)
print("\nFraud distribution:")
print(transactions["isFraud"].value_counts())
print("\nFraud percentage:")
print(transactions["isFraud"].value_counts(normalize=True) * 100)
print("\nSaved to:", output_path)