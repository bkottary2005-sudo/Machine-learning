
import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "Data/processed/graphsage_data.pt"
MODEL_PATH = "results/models/graphsage_model.pth"
METRICS_JSON = "results/metrics/graphsage_metrics.json"
METRICS_CSV = "results/metrics/graphsage_evaluation_summary.csv"

RANDOM_STATE = 42
HIDDEN_DIM = 64
DROPOUT = 0.3
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
EPOCHS = 200
PATIENCE = 20
THRESHOLD = 0.5


# --------------------------------------------------
# REPRODUCIBILITY AND DEVICE
# --------------------------------------------------

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("HISTORICAL GRAPHSAGE TRAINING")
print("=" * 60)
print("Device:", device)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

class GraphSAGE(nn.Module):

    def __init__(self, input_dim, hidden_dim=64, dropout=0.3):
        super().__init__()

        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)

        self.dropout = dropout
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = self.classifier(x)

        return x.squeeze(-1)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(DATA_PATH)

data = torch.load(
    DATA_PATH,
    map_location="cpu",
    weights_only=False
)

x = data["x"].to(device)
y = data["y"].to(device)
edge_index = data["edge_index"].to(device)

train_mask = data["train_mask"].to(device)
val_mask = data["val_mask"].to(device)
test_mask = data["test_mask"].to(device)

print("\nDataset loaded")
print("Accounts:", x.shape[0])
print("Features:", x.shape[1])
print("Edges:", edge_index.shape[1])

print("Training accounts:", int(train_mask.sum()))
print("Validation accounts:", int(val_mask.sum()))
print("Testing accounts:", int(test_mask.sum()))


# --------------------------------------------------
# CLASS WEIGHT
# --------------------------------------------------

train_labels = y[train_mask]

positive_count = int(train_labels.sum().item())
negative_count = int(len(train_labels) - positive_count)

if positive_count == 0:
    raise ValueError("No positive fraud examples in training data.")

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

model = GraphSAGE(
    input_dim=x.shape[1],
    hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("\nModel initialized")
print("Positive class weight:", float(pos_weight.item()))


# --------------------------------------------------
# TRAINING WITH EARLY STOPPING
# --------------------------------------------------

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

best_model_state = None

history = []

print("\nStarting training...\n")

for epoch in range(1, EPOCHS + 1):

    # Training
    model.train()
    optimizer.zero_grad()

    train_logits = model(x, edge_index)

    train_loss = criterion(
        train_logits[train_mask],
        y[train_mask]
    )

    train_loss.backward()
    optimizer.step()

    # Validation
    model.eval()

    with torch.no_grad():

        val_logits = model(x, edge_index)

        val_loss = criterion(
            val_logits[val_mask],
            y[val_mask]
        )

    train_loss_value = float(train_loss.item())
    val_loss_value = float(val_loss.item())

    history.append({
        "epoch": epoch,
        "train_loss": train_loss_value,
        "validation_loss": val_loss_value,
    })

    if val_loss_value < best_val_loss:

        best_val_loss = val_loss_value
        best_epoch = epoch
        patience_counter = 0

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    else:
        patience_counter += 1

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss_value:.6f} "
            f"Val Loss: {val_loss_value:.6f}"
        )

    if patience_counter >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# --------------------------------------------------
# RESTORE BEST MODEL
# --------------------------------------------------

if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_model_state)
model.eval()

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(os.path.dirname(METRICS_JSON), exist_ok=True)

torch.save(model.state_dict(), MODEL_PATH)

print("\nBest epoch:", best_epoch)
print("Best validation loss:", best_val_loss)


# --------------------------------------------------
# TEST EVALUATION
# --------------------------------------------------

with torch.no_grad():

    test_logits = model(x, edge_index)

    test_probabilities = torch.sigmoid(
        test_logits[test_mask]
    ).cpu().numpy()

    y_true = y[test_mask].cpu().numpy().astype(int)

y_pred = (
    test_probabilities >= THRESHOLD
).astype(int)


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true,
    test_probabilities
)

average_precision = average_precision_score(
    y_true,
    test_probabilities
)

conf_matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = conf_matrix.ravel()


# --------------------------------------------------
# SAVE METRICS
# --------------------------------------------------

metrics = {
    "model": "Historical GraphSAGE",
    "historical_cutoff": data["historical_cutoff"],
    "total_accounts": int(x.shape[0]),
    "historical_edges": int(edge_index.shape[1]),
    "train_accounts": int(train_mask.sum()),
    "validation_accounts": int(val_mask.sum()),
    "test_accounts": int(test_mask.sum()),
    "input_features": int(x.shape[1]),
    "best_epoch": int(best_epoch),
    "best_validation_loss": float(best_val_loss),
    "threshold": float(THRESHOLD),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "average_precision": float(average_precision),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
}

with open(METRICS_JSON, "w") as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    METRICS_CSV,
    index=False
)

history_path = "results/metrics/graphsage_training_history.csv"

pd.DataFrame(history).to_csv(
    history_path,
    index=False
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("HISTORICAL GRAPHSAGE TEST RESULTS")
print("=" * 60)

print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1 Score:          {f1:.4f}")
print(f"ROC-AUC:           {roc_auc:.4f}")
print(f"Average Precision: {average_precision:.4f}")

print("\nConfusion Matrix:")
print(conf_matrix)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nSaved files:")
print("Model:", MODEL_PATH)
print("Metrics JSON:", METRICS_JSON)
print("Metrics CSV:", METRICS_CSV)
print("Training history:", history_path)

print("\nSUCCESS: GraphSAGE training and evaluation completed.")
print("=" * 60)
