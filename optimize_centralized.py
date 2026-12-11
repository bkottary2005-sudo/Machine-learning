
import copy
import random
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve
)

from federated_learning.model import AMLModel
from model_contract import FEATURE_COLUMNS, TARGET_COLUMN


# ---------------- CONFIGURATION ----------------

SEED = 42
TRAIN_END = 104
VAL_END = 119
EPOCHS = 50
PATIENCE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data" / "processed" / "transactions_features.csv"

OUTPUT = ROOT / "results" / "optimization_centralized_v3"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ---------------- LOAD DATA ----------------

data = pd.read_csv(DATA_PATH)
data = data.sort_values("time").reset_index(drop=True)

train = data[data["time"] <= TRAIN_END]
val = data[
    (data["time"] > TRAIN_END) &
    (data["time"] <= VAL_END)
]
test = data[data["time"] > VAL_END]

X_train = train[FEATURE_COLUMNS].values
X_val = val[FEATURE_COLUMNS].values
X_test = test[FEATURE_COLUMNS].values

y_train = train[TARGET_COLUMN].values.astype(int)
y_val = val[TARGET_COLUMN].values.astype(int)
y_test = test[TARGET_COLUMN].values.astype(int)

print("Training:", len(train))
print("Validation:", len(val))
print("Testing:", len(test))


# ---------------- SCALING ----------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train_tensor = torch.tensor(
    y_train.reshape(-1, 1), dtype=torch.float32
)


# ---------------- CONFIGURATIONS ----------------

CONFIGS = [
    {"name": "balanced_1", "lr": 0.00005,
     "batch": 256, "pos_weight": 1.0},

    {"name": "balanced_1.5", "lr": 0.0001,
     "batch": 256, "pos_weight": 1.5},

    {"name": "balanced_2", "lr": 0.0001,
     "batch": 256, "pos_weight": 2.0},

    {"name": "balanced_2.5", "lr": 0.0001,
     "batch": 256, "pos_weight": 2.5},

    {"name": "balanced_lr_low", "lr": 0.00005,
     "batch": 512, "pos_weight": 2.0},

    {"name": "balanced_lr_high", "lr": 0.0002,
     "batch": 256, "pos_weight": 2.0},

    {"name": "balanced_regularized", "lr": 0.0001,
     "batch": 256, "pos_weight": 2.0,
     "weight_decay": 0.001}
]


# ---------------- TRAINING ----------------

def train_model(config):

    torch.manual_seed(SEED)

    model = AMLModel(
        input_size=len(FEATURE_COLUMNS)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 0.0001)
    )

    loader = DataLoader(
        TensorDataset(X_train, y_train_tensor),
        batch_size=config["batch"],
        shuffle=True
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_count = 0

    for epoch in range(EPOCHS):

        model.train()

        for bx, by in loader:

            optimizer.zero_grad()

            probabilities = model(bx).clamp(1e-7, 1-1e-7)

            loss_values = -(
                config["pos_weight"] * by * torch.log(probabilities)
                + (1-by) * torch.log(1-probabilities)
            )

            loss = loss_values.mean()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0
            )

            optimizer.step()

        model.eval()

        with torch.no_grad():

            val_prob = model(X_val).clamp(1e-7, 1-1e-7)

            val_loss = torch.nn.functional.binary_cross_entropy(
                val_prob,
                torch.tensor(
                    y_val.reshape(-1, 1),
                    dtype=torch.float32
                )
            ).item()

        if val_loss < best_loss - 1e-6:

            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            patience_count = 0

        else:
            patience_count += 1

        if patience_count >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_prob = model(X_val).numpy().flatten()

    # F1-based threshold selection
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_prob
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
    ) / (
        precision[:-1] + recall[:-1] + 1e-9
    )

    best_idx = int(np.argmax(f1_values))
    threshold = float(thresholds[best_idx])

    predictions = (val_prob >= threshold).astype(int)

    val_precision = precision_score(
        y_val, predictions, zero_division=0
    )

    val_recall = recall_score(
        y_val, predictions, zero_division=0
    )

    val_f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    val_ap = average_precision_score(y_val, val_prob)

    val_accuracy = accuracy_score(y_val, predictions)

    return (
        model, threshold, val_accuracy,
        val_precision, val_recall, val_f1,
        val_ap, best_epoch
    )


# ---------------- OPTIMISATION ----------------

results = []

best_model = None
best_config = None
best_threshold = 0
best_score = -1

for config in CONFIGS:

    print("\nRunning:", config["name"])

    (
        model, threshold, val_accuracy,
        val_precision, val_recall, val_f1,
        val_ap, epoch
    ) = train_model(config)

    print("Accuracy:", round(val_accuracy, 4))
    print("Precision:", round(val_precision, 4))
    print("Recall:", round(val_recall, 4))
    print("F1:", round(val_f1, 4))
    print("AP:", round(val_ap, 4))
    print("Threshold:", round(threshold, 4))

    results.append({
        **config,
        "best_epoch": epoch,
        "validation_accuracy": val_accuracy,
        "validation_precision": val_precision,
        "validation_recall": val_recall,
        "validation_f1": val_f1,
        "validation_ap": val_ap,
        "threshold": threshold
    })

    # Select best model using validation F1
    if val_f1 > best_score:

        best_score = val_f1
        best_model = copy.deepcopy(model)
        best_config = config.copy()
        best_threshold = threshold


# ---------------- FINAL TEST ----------------

best_model.eval()

with torch.no_grad():
    probabilities = best_model(X_test).numpy().flatten()

predictions = (
    probabilities >= best_threshold
).astype(int)

metrics = {
    "model": "Centralized Temporal V3",
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, probabilities),
    "average_precision": average_precision_score(
        y_test, probabilities
    ),
    "threshold": best_threshold
}

print("\n========== V3 FINAL RESULTS ==========")

for key, value in metrics.items():
    print(key, ":", value)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


# ---------------- SAVE ----------------

torch.save(
    best_model.state_dict(),
    OUTPUT / "centralized_v3.pth"
)

joblib.dump(
    scaler,
    OUTPUT / "scaler_v3.pkl"
)

pd.DataFrame(results).to_csv(
    OUTPUT / "tuning_results_v3.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    OUTPUT / "metrics_v3.csv",
    index=False
)

print("\nBest configuration:", best_config)
print("\nResults saved in:", OUTPUT)
print("\nOriginal models remain untouched.")
