from pathlib import Path
import sys

import joblib
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.model import AMLModel
from model_contract import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    select_f1_threshold,
)

TRAIN_END = 104
VAL_END = 119

# File paths
data_path = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"
model_path = PROJECT_ROOT / "results" / "models" / "centralized_temporal_model.pth"
scaler_path = PROJECT_ROOT / "results" / "models" / "centralized_temporal_scaler.pkl"

output_path = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "centralized_temporal_validation_predictions.csv"
)

# Check required files
for path in [data_path, model_path, scaler_path]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

# Load dataset
data = pd.read_csv(data_path)

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, "time"]
missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if data[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().any().any():
    raise ValueError("Features or target contain missing values.")

# Recreate the chronological validation split
data = data.sort_values("time").reset_index(drop=True)

validation_data = data[
    (data["time"] > TRAIN_END) &
    (data["time"] <= VAL_END)
].copy()

if validation_data.empty:
    raise ValueError("Validation dataset is empty.")

# Load the scaler fitted during training
scaler = joblib.load(scaler_path)

X_validation = scaler.transform(
    validation_data[FEATURE_COLUMNS].values
)

X_validation_tensor = torch.tensor(
    X_validation,
    dtype=torch.float32
)

# Load the trained model
model = AMLModel(input_size=len(FEATURE_COLUMNS))

model_state = torch.load(
    model_path,
    map_location=torch.device("cpu")
)

model.load_state_dict(model_state)
model.eval()

# Generate validation probabilities
with torch.no_grad():
    probabilities = (
        model(X_validation_tensor)
        .cpu()
        .numpy()
        .flatten()
    )
    threshold = select_f1_threshold(
        validation_data[TARGET_COLUMN].to_numpy(),
        probabilities,
    )

# Prepare output
output_columns = [
    column
    for column in [
        "time",
        "sourceNodeId",
        "targetNodeId",
        TARGET_COLUMN,
    ]
    if column in validation_data.columns
]

predictions = validation_data[output_columns].copy()

predictions["fraud_probability"] = probabilities
predictions["threshold"] = threshold
predictions["predicted_label"] = (probabilities >= threshold).astype(int)

# Save validation predictions
predictions.to_csv(output_path, index=False)

print("\nValidation predictions generated successfully!")
print("Total validation rows:", len(predictions))
print(
    "Validation periods:",
    validation_data["time"].min(),
    "to",
    validation_data["time"].max()
)
print("Actual fraud cases:", int(validation_data[TARGET_COLUMN].sum()))
print("Saved to:", output_path)