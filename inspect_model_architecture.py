import torch
import json
import os

ROOT = "."

print("\n========== CENTRALIZED MODEL ==========")

path = "results/optimization_centralized_v3/centralized_v3.pth"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("Keys:", checkpoint.keys())

print("\n========== CENTRALIZED SCALER ==========")

import joblib

scaler = joblib.load(
    "results/optimization_centralized_v3/scaler_v3.pkl"
)

print("Scaler:", type(scaler))
print("Feature count:", scaler.n_features_in_)

print("\n========== XGBOOST MODEL ==========")

import xgboost as xgb

model = xgb.XGBClassifier()
model.load_model(
    "results/optimization_xgboost/optimized_xgboost_model.json"
)

print("XGBoost features:", model.n_features_in_)
print("Feature names:", model.get_booster().feature_names)

print("\n========== GRAPHSAGE V2 CONFIG ==========")

with open(
    "results/optimization_federated_graphsage_v2/best_config.json"
) as f:
    config = json.load(f)

print(json.dumps(config, indent=4))

print("\n========== GRAPHSAGE MODEL STATE ==========")

path = "results/optimization_federated_graphsage_v2/best_federated_graphsage_v2.pth"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("Keys:", checkpoint.keys())

print("\nINSPECTION COMPLETE")