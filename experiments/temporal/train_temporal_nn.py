import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from models.temporal_model import TemporalAMLModel


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42
EPOCHS = 50
BATCH_SIZE = 512
LEARNING_RATE = 0.001
PATIENCE = 8

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "Data" / "temporal"
RESULT_DIR = BASE_DIR / "results" / "temporal"

MODEL_DIR = RESULT_DIR / "models"
METRICS_DIR = RESULT_DIR / "metrics"
PREDICTION_DIR = RESULT_DIR / "predictions"

for directory in [MODEL_DIR, METRICS_DIR, PREDICTION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


FEATURE_COLUMNS = [
    "value",
    "amount_log",
    "amount_deviation",
    "time_step",
    "is_self_transaction",
    "sender_transaction_count",
    "receiver_transaction_count",
    "sender_total_amount",
    "receiver_total_amount",
    "sender_avg_amount",
    "receiver_avg_amount",
]

TARGET_COLUMN = "temporal_isFraud"


# --------------------------------------------------
# 2. Reproducibility
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("TEMPORAL CENTRALIZED NEURAL NETWORK")
print("=" * 60)

print("Device:", DEVICE)


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# --------------------------------------------------
# 4. Validate columns and labels
# --------------------------------------------------

for name, df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:
    missing_columns = [
        col for col in FEATURE_COLUMNS + [TARGET_COLUMN]
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"{name} contains missing target labels.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"{name} contains unexpected target labels.")


# --------------------------------------------------
# 5. Prepare features and targets
# --------------------------------------------------

X_train = train_df[FEATURE_COLUMNS].copy()
X_val = val_df[FEATURE_COLUMNS].copy()
X_test = test_df[FEATURE_COLUMNS].copy()

y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float32)


# --------------------------------------------------
# 6. Handle missing feature values
#    Fit imputation values on training data only
# --------------------------------------------------

if not np.isfinite(X_train.to_numpy(dtype=np.float64)).all():
    raise ValueError("Training features contain infinity or invalid values.")

if not np.isfinite(X_val.to_numpy(dtype=np.float64)).all():
    raise ValueError("Validation features contain infinity or invalid values.")

if not np.isfinite(X_test.to_numpy(dtype=np.float64)).all():
    raise ValueError("Test features contain infinity or invalid values.")

imputation_values = X_train.median()

X_train = X_train.fillna(imputation_values)
X_val = X_val.fillna(imputation_values)
X_test = X_test.fillna(imputation_values)


# --------------------------------------------------
# 7. Feature scaling
#    Fit scaler on training data only
# --------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

joblib.dump(
    {
        "imputation_values": imputation_values,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
    },
    MODEL_DIR / "temporal_nn_preprocessor.pkl",
)


# --------------------------------------------------
# 8. Convert to PyTorch tensors
# --------------------------------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(y_train).reshape(-1, 1)
y_val_tensor = torch.tensor(y_val).reshape(-1, 1)
y_test_tensor = torch.tensor(y_test).reshape(-1, 1)

train_dataset = torch.utils.data.TensorDataset(
    X_train, y_train_tensor
)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)


# --------------------------------------------------
# 9. Initialize model
# --------------------------------------------------

model = TemporalAMLModel(
    input_size=len(FEATURE_COLUMNS)
).to(DEVICE)

positive_count = int(y_train.sum())
negative_count = len(y_train) - positive_count

if positive_count == 0:
    raise ValueError("Training data contains no positive fraud samples.")

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=DEVICE,
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

print("\nTraining class distribution:")
print("Legitimate:", negative_count)
print("Fraud:", positive_count)
print("Positive class weight:", pos_weight.item())


# --------------------------------------------------
# 10. Validation loss function
# --------------------------------------------------

def calculate_loss(features, targets):
    model.eval()

    with torch.no_grad():
        features = features.to(DEVICE)
        targets = targets.to(DEVICE)

        logits = model(features)
        loss = criterion(logits, targets)

    return loss.item()


# --------------------------------------------------
# 11. Model training with early stopping
# --------------------------------------------------

best_val_loss = float("inf")
best_state = None
patience_counter = 0

history = []

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    for batch_features, batch_targets in train_loader:

        batch_features = batch_features.to(DEVICE)
        batch_targets = batch_targets.to(DEVICE)

        optimizer.zero_grad()

        logits = model(batch_features)
        loss = criterion(logits, batch_targets)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(batch_features)

    train_loss = total_train_loss / len(train_dataset)

    val_loss = calculate_loss(
        X_val,
        y_val_tensor
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss,
    })

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Validation Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:
        patience_counter += 1

    if patience_counter >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# --------------------------------------------------
# 12. Restore best model
# --------------------------------------------------

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)

torch.save(
    model.state_dict(),
    MODEL_DIR / "temporal_nn_model.pth",
)

pd.DataFrame(history).to_csv(
    METRICS_DIR / "temporal_nn_training_history.csv",
    index=False,
)


# --------------------------------------------------
# 13. Get validation probabilities
# --------------------------------------------------

model.eval()

with torch.no_grad():
    val_logits = model(X_val.to(DEVICE))
    val_probabilities = torch.sigmoid(val_logits).cpu().numpy().ravel()


# --------------------------------------------------
# 14. Select threshold using validation data
# --------------------------------------------------

threshold_results = []

for threshold in np.arange(0.05, 0.96, 0.01):

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0,
    )

    threshold_results.append({
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    METRICS_DIR / "temporal_nn_threshold_search.csv",
    index=False,
)

best_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

best_threshold = float(best_row["threshold"])

print("\nSelected validation threshold:", best_threshold)
print("Validation F1:", round(best_row["f1"], 4))


# --------------------------------------------------
# 15. Final test evaluation
# --------------------------------------------------

with torch.no_grad():
    test_logits = model(X_test.to(DEVICE))
    test_probabilities = (
        torch.sigmoid(test_logits).cpu().numpy().ravel()
    )

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

metrics = {
    "accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),
    "precision": float(
        precision_score(y_test, test_predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, test_predictions, zero_division=0)
    ),
    "f1": float(
        f1_score(y_test, test_predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    ),
    "pr_auc": float(
        average_precision_score(y_test, test_probabilities)
    ),
    "threshold": best_threshold,
    "confusion_matrix": confusion_matrix(
        y_test, test_predictions
    ).tolist(),
    "test_samples": int(len(y_test)),
    "test_fraud_samples": int(y_test.sum()),
    "test_legitimate_samples": int(len(y_test) - y_test.sum()),
    "feature_columns": FEATURE_COLUMNS,
    "target_column": TARGET_COLUMN,
    "best_validation_loss": float(best_val_loss),
}

with open(
    METRICS_DIR / "temporal_nn_metrics.json",
    "w",
) as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 16. Save test predictions
# --------------------------------------------------

prediction_df = test_df[
    ["original_transaction_id", "time", TARGET_COLUMN]
].copy()

prediction_df["fraud_probability"] = test_probabilities
prediction_df["predicted_fraud"] = test_predictions

prediction_df.to_csv(
    PREDICTION_DIR / "temporal_nn_test_predictions.csv",
    index=False,
)


# --------------------------------------------------
# 17. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEMPORAL NEURAL NETWORK TEST RESULTS")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved model:")
print(MODEL_DIR / "temporal_nn_model.pth")

print("\nSaved metrics:")
print(METRICS_DIR / "temporal_nn_metrics.json")

print("\nSaved predictions:")
print(PREDICTION_DIR / "temporal_nn_test_predictions.csv")

print("\nTEMPORAL TRAINING COMPLETED SUCCESSFULLY.")