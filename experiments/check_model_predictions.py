
import torch
import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import confusion_matrix, classification_report

from federated_learning.model import AMLModel


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = "Data/processed/transactions_features.csv"

MODEL_PATH = "results/models/centralized_temporal_model.pth"

SCALER_PATH = "results/models/centralized_temporal_scaler.pkl"

CONFIG_PATH = "results/models/centralized_temporal_config.json"


# ==========================================
# LOAD CONFIGURATION
# ==========================================

import json

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

FEATURE_COLUMNS = config["feature_columns"]
THRESHOLD = float(config["threshold"])


# ==========================================
# LOAD DATASET
# ==========================================

data = pd.read_csv(DATA_PATH)

print("\nDataset shape:", data.shape)

X = data[FEATURE_COLUMNS].fillna(0).values
y = data["isFraud"].values


# ==========================================
# LOAD SAVED SCALER
# ==========================================

scaler = joblib.load(SCALER_PATH)

X_scaled = scaler.transform(X)


# ==========================================
# CONVERT TO TENSOR
# ==========================================

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
)


# ==========================================
# LOAD TEMPORAL MODEL
# ==========================================

model = AMLModel(input_size=len(FEATURE_COLUMNS))

state = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

model.load_state_dict(state)
model.eval()


# ==========================================
# PREDICTIONS
# ==========================================

with torch.no_grad():
    probabilities = (
        model(X_tensor)
        .reshape(-1)
        .cpu()
        .numpy()
    )

predictions = (probabilities >= THRESHOLD).astype(int)


# ==========================================
# RESULTS
# ==========================================

print("\n===================================")
print("CENTRALIZED TEMPORAL MODEL RESULTS")
print("===================================")

print("\nThreshold:", THRESHOLD)

print("\nPrediction Distribution:")
print(
    pd.Series(predictions)
    .value_counts()
    .rename(index={0: "Legitimate", 1: "Fraud"})
)

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y,
        predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nProbability Statistics:")
print("Minimum:", probabilities.min())
print("Maximum:", probabilities.max())
print("Mean:", probabilities.mean())
print("Standard deviation:", probabilities.std())

print("\n===================================")
print("VERIFICATION COMPLETED")
print("===================================")
