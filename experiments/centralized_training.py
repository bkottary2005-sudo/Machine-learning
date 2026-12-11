
import os
import random
import json
import joblib
import numpy as np
import pandas as pd
import torch
import sys

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.model import AMLModel
from model_contract import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    THRESHOLD_SELECTION_METHOD,
    select_f1_threshold,
)


# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")


# ==========================================
# 2. CONFIGURATION
# ==========================================

TRAIN_END = 104
VAL_END = 119
EPOCHS = 50
PATIENCE = 8
BATCH_SIZE = 256
LEARNING_RATE = 0.00005

# ==========================================
# 3. LOAD TEMPORAL FEATURE DATA
# ==========================================

data_path = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"

if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found: {data_path}")

data = pd.read_csv(data_path)

print("Dataset loaded:", data.shape)

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN, "time"]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if data[TARGET_COLUMN].isnull().any():
    raise ValueError("Target column contains missing values.")

if data[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Feature columns contain missing values.")

forbidden_features = {
    "isFraud",
    "sender_is_fraud",
    "receiver_is_fraud"
}

if forbidden_features.intersection(FEATURE_COLUMNS):
    raise ValueError("Target leakage detected in feature list.")

data = data.sort_values("time").reset_index(drop=True)


# ==========================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================

train_data = data[data["time"] <= TRAIN_END].copy()

val_data = data[
    (data["time"] > TRAIN_END) &
    (data["time"] <= VAL_END)
].copy()

test_data = data[data["time"] > VAL_END].copy()

print("\nChronological split:")

for name, part in [
    ("Training", train_data),
    ("Validation", val_data),
    ("Testing", test_data)
]:
    print(
        f"{name}: {len(part)} transactions | "
        f"Fraud: {part[TARGET_COLUMN].sum()} | "
        f"Periods: {part['time'].min()}-{part['time'].max()}"
    )

if min(len(train_data), len(val_data), len(test_data)) == 0:
    raise ValueError("One or more chronological splits are empty.")


# ==========================================
# 5. FEATURES AND LABELS
# ==========================================

X_train = train_data[FEATURE_COLUMNS].values
X_val = val_data[FEATURE_COLUMNS].values
X_test = test_data[FEATURE_COLUMNS].values

y_train = train_data[TARGET_COLUMN].astype(int).values
y_val = val_data[TARGET_COLUMN].astype(int).values
y_test = test_data[TARGET_COLUMN].astype(int).values


# ==========================================
# 6. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# ==========================================
# 7. TENSOR CONVERSION
# ==========================================

def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle
    )


train_loader = make_loader(X_train, y_train, shuffle=True)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)


# ==========================================
# 8. MODEL AND OPTIMIZER
# ==========================================

model = AMLModel(input_size=len(FEATURE_COLUMNS)).to(DEVICE)

criterion = torch.nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 9. TRAINING WITH EARLY STOPPING
# ==========================================

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

training_losses = []
validation_losses = []

os.makedirs(PROJECT_ROOT / "results" / "models", exist_ok=True)
os.makedirs(PROJECT_ROOT / "results" / "metrics", exist_ok=True)

checkpoint_path = PROJECT_ROOT / "results" / "models" / "centralized_temporal_model.pth"

print("\nStarting chronological centralized training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_train_loss = 0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_X)

        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    model.eval()

    with torch.no_grad():

        val_probabilities = model(X_val_tensor)

        val_loss = criterion(
            val_probabilities,
            torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32)
        ).item()

    training_losses.append(avg_train_loss)
    validation_losses.append(val_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.5f} | "
        f"Validation Loss: {val_loss:.5f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(model.state_dict(), checkpoint_path)

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ==========================================
# 10. LOAD BEST MODEL
# ==========================================

model.load_state_dict(
    torch.load(checkpoint_path, map_location=DEVICE)
)

model.eval()

with torch.no_grad():
    validation_probabilities = (
        model(X_val_tensor).cpu().numpy().flatten()
    )
    probabilities = model(X_test_tensor).numpy().flatten()

threshold = select_f1_threshold(y_val, validation_probabilities)
predictions = (probabilities >= threshold).astype(int)


# ==========================================
# 11. FINAL TEST EVALUATION
# ==========================================

metrics = {
    "model": "Centralized",
    "train_end_period": TRAIN_END,
    "validation_end_period": VAL_END,
    "test_start_period": VAL_END + 1,
    "test_end_period": int(test_data["time"].max()),
    "best_epoch": best_epoch,
    "best_validation_loss": best_val_loss,
    "threshold": threshold,
    "threshold_selection_method": THRESHOLD_SELECTION_METHOD,
    "test_samples": len(y_test),
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1_score": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": (
        roc_auc_score(y_test, probabilities)
        if len(np.unique(y_test)) == 2 else np.nan
    ),
    "average_precision": average_precision_score(y_test, probabilities)
}

print("\n==========================================")
print("CENTRALIZED TEMPORAL MODEL RESULTS")
print("==========================================")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# ==========================================
# 12. SAVE MODEL AND SCALER
# ==========================================

torch.save(model.state_dict(), checkpoint_path)

joblib.dump(
    scaler,
    PROJECT_ROOT / "results" / "models" / "centralized_temporal_scaler.pkl"
)

with open(
    PROJECT_ROOT / "results" / "models" / "centralized_temporal_config.json",
    "w",
    encoding="utf-8",
) as config_file:
    json.dump(
        {
            "model": "Centralized Temporal",
            "feature_columns": list(FEATURE_COLUMNS),
            "threshold": threshold,
            "threshold_selection_method": THRESHOLD_SELECTION_METHOD,
            "threshold_validation_periods": {
                "start": TRAIN_END + 1,
                "end": VAL_END,
            },
        },
        config_file,
        indent=2,
    )


# ==========================================
# 13. SAVE METRICS AND PREDICTIONS
# ==========================================

pd.DataFrame([metrics]).to_csv(
    PROJECT_ROOT / "results" / "metrics" / "centralized_temporal_metrics.csv",
    index=False
)

prediction_columns = [
    col for col in ["time", "sourceNodeId", "targetNodeId", TARGET_COLUMN]
    if col in test_data.columns
]

predictions_df = test_data[prediction_columns].copy()

predictions_df["fraud_probability"] = probabilities
predictions_df["predicted_label"] = predictions

predictions_df.to_csv(
    PROJECT_ROOT / "results" / "metrics" / "centralized_temporal_predictions.csv",
    index=False
)

pd.DataFrame({
    "epoch": range(1, len(training_losses) + 1),
    "training_loss": training_losses,
    "validation_loss": validation_losses
}).to_csv(
    PROJECT_ROOT / "results" / "metrics" / "centralized_temporal_training_history.csv",
    index=False
)


# ==========================================
# 14. COMPLETION
# ==========================================

print("\n==========================================")
print("CENTRALIZED TEMPORAL TRAINING COMPLETED")
print("==========================================")

print("Best epoch:", best_epoch)
print("Saved model:", checkpoint_path)
print("Saved scaler: results/models/centralized_temporal_scaler.pkl")
print("Saved metrics: results/metrics/centralized_temporal_metrics.csv")
print("Saved predictions: results/metrics/centralized_temporal_predictions.csv")
print("Saved history: results/metrics/centralized_temporal_training_history.csv")
