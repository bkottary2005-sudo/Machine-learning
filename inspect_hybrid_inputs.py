import pandas as pd
import torch
import os

ROOT = "."

print("\n========== TRANSACTION DATA ==========")

csv_path = os.path.join(
    ROOT, "Data", "processed", "transactions_features.csv"
)

df = pd.read_csv(csv_path)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 3 rows:")
print(df.head(3).to_string())

print("\n========== GRAPHSAGE DATA ==========")

graph_path = os.path.join(
    ROOT, "Data", "processed", "graphsage_data.pt"
)

try:
    data = torch.load(
        graph_path,
        map_location="cpu",
        weights_only=False
    )

    print("Available keys:", data.keys())

    for key in data.keys():
        value = data[key]

        if torch.is_tensor(value):
            print(key, "Shape:", tuple(value.shape))
        else:
            print(key, "Type:", type(value))

except Exception as e:
    print("Graph loading error:", e)

print("\n========== OPTIMISED MODEL FILES ==========")

folders = [
    "results/optimization_centralized_v3",
    "results/optimization_xgboost",
    "results/optimization_federated_graphsage_v2"
]

for folder in folders:
    print(f"\n{folder}")

    if os.path.exists(folder):
        for file in os.listdir(folder):
            print(" -", file)
    else:
        print("Folder not found!")

print("\n========== ACCOUNT ID COLUMNS ==========")

for col in df.columns:
    if any(word in col.lower() for word in [
        "sender", "receiver", "account", "transaction", "time", "label"
    ]):
        print(col)

print("\n========== INSPECTION COMPLETED ==========")