
from pathlib import Path

import torch
import pandas as pd
import numpy as np
import joblib

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from federated_learning.model import AMLModel


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data" / "bank_partitions"
RESULTS_DIR = BASE_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = RESULTS_DIR / "models"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("=" * 60)
print("CENTRALIZED FINANCIAL FRAUD DETECTION")
print("=" * 60)

bank_a = pd.read_csv(DATA_DIR / "Bank_A_labeled.csv")
bank_b = pd.read_csv(DATA_DIR / "Bank_B_labeled.csv")
bank_c = pd.read_csv(DATA_DIR / "Bank_C_labeled.csv")

data = pd.concat(
    [bank_a, bank_b, bank_c],
    ignore_index=True
)

print("Dataset loaded:", data.shape)


# ==========================================
# 3. FEATURES AND LABELS
# ==========================================

feature_columns = [
    "value",
    "time",
    "amount_log",
    "amount_deviation",
    "time_step",
    "sender_transaction_count",
    "receiver_transaction_count",
    "sender_total_amount",
    "receiver_total_amount"
]

X = data[feature_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

y = data["isFraud"].to_numpy()


# ==========================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining transactions:", len(X_train))
print("Validation transactions:", len(X_val))
print("Testing transactions:", len(X_test))


# ==========================================
# 5. TRAIN-ONLY IMPUTATION
# ==========================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)


# ==========================================
# 6. TRAIN-ONLY SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# ==========================================
# 7. TENSOR CONVERSION
# ==========================================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.reshape(-1, 1),
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val.reshape(-1, 1),
    dtype=torch.float32
)


# ==========================================
# 8. DATA LOADER
# ==========================================

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)


# ==========================================
# 9. MODEL INITIALIZATION
# ==========================================

torch.manual_seed(42)

model = AMLModel(input_size=9)

criterion = torch.nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.00005
)

epochs = 20
patience = 5

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

training_losses = []
validation_losses = []

best_model_path = MODELS_DIR / "centralized_model.pth"


# ==========================================
# 10. TRAINING
# ==========================================

print("\nStarting centralized training...\n")

for epoch in range(epochs):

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

    training_losses.append(avg_train_loss)

    # Validation
    model.eval()

    with torch.no_grad():

        val_outputs = model(X_val_tensor)

        val_loss = criterion(
            val_outputs,
            y_val_tensor
        ).item()

    validation_losses.append(val_loss)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Training Loss: {avg_train_loss:.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            best_model_path
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:

        print("\nEarly stopping triggered.")
        break


# ==========================================
# 11. LOAD BEST MODEL
# ==========================================

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location="cpu"
    )
)

model.eval()

print("\nBest epoch:", best_epoch)


# ==========================================
# 12. TEST EVALUATION
# ==========================================

with torch.no_grad():

    probabilities = (
        model(X_test_tensor)
        .numpy()
        .flatten()
    )

predictions = (
    probabilities >= 0.5
).astype(int)


accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

cm = confusion_matrix(
    y_test,
    predictions
)


# ==========================================
# 13. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 60)
print("CENTRALIZED ML TEST RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ==========================================
# 14. SAVE METRICS
# ==========================================

metrics = pd.DataFrame([{
    "Model": "Centralized ML",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "Threshold": 0.5,
    "Best_Epoch": best_epoch,
    "Train_Transactions": len(X_train),
    "Validation_Transactions": len(X_val),
    "Test_Transactions": len(X_test)
}])

metrics.to_csv(
    RESULTS_DIR / "centralized_results.csv",
    index=False
)


# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions,
    "Fraud_Probability": probabilities
})

prediction_df.to_csv(
    METRICS_DIR / "centralized_predictions.csv",
    index=False
)


# ==========================================
# 16. SAVE PREPROCESSING OBJECTS
# ==========================================

joblib.dump(
    imputer,
    MODELS_DIR / "centralized_imputer.pkl"
)

joblib.dump(
    scaler,
    MODELS_DIR / "centralized_scaler.pkl"
)


# ==========================================
# 17. SAVE TRAINING HISTORY
# ==========================================

loss_results = pd.DataFrame({
    "Epoch": range(1, len(training_losses) + 1),
    "Training_Loss": training_losses,
    "Validation_Loss": validation_losses
})

loss_results.to_csv(
    RESULTS_DIR / "centralized_training_losses.csv",
    index=False
)


# ==========================================
# 18. COMPLETION
# ==========================================

print("\nSaved files:")

print("- results/centralized_results.csv")
print("- results/centralized_training_losses.csv")
print("- results/metrics/centralized_predictions.csv")
print("- results/models/centralized_model.pth")
print("- results/models/centralized_imputer.pkl")
print("- results/models/centralized_scaler.pkl")

print("\nCENTRALIZED TRAINING COMPLETED SUCCESSFULLY!")