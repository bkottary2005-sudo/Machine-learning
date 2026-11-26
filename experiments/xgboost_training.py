
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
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


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Data/processed/transactions_labeled.csv"

METRICS_DIR = BASE_DIR / "results/metrics"
MODELS_DIR = BASE_DIR / "results/models"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("=" * 60)
print("XGBOOST FRAUD DETECTION")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

FEATURES = [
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

X = df[FEATURES].replace([np.inf, -np.inf], np.nan)
y = df["isFraud"]


# ==========================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ==========================================
# 4. TRAIN-ONLY IMPUTATION
# ==========================================

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=FEATURES
)

X_val = pd.DataFrame(
    imputer.transform(X_val),
    columns=FEATURES
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=FEATURES
)


# ==========================================
# 5. TRAIN XGBOOST
# ==========================================

model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

print("\nTraining XGBoost...")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print("Training completed!")
print("Best iteration:", model.best_iteration)


# ==========================================
# 6. TEST EVALUATION
# ==========================================

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= 0.5).astype(int)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)

cm = confusion_matrix(y_test, predictions)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 60)
print("XGBOOST TEST RESULTS")
print("=" * 60)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# ==========================================
# 8. SAVE METRICS
# ==========================================

metrics = pd.DataFrame([{
    "Model": "XGBoost",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "Threshold": 0.5,
    "Train_Transactions": len(X_train),
    "Validation_Transactions": len(X_val),
    "Test_Transactions": len(X_test),
    "Best_Iteration": model.best_iteration
}])

metrics.to_csv(
    METRICS_DIR / "xgboost_metrics.csv",
    index=False
)


# ==========================================
# 9. SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": predictions,
    "Fraud_Probability": probabilities
})

prediction_df.to_csv(
    METRICS_DIR / "xgboost_predictions.csv",
    index=False
)


# ==========================================
# 10. SAVE MODEL AND IMPUTER
# ==========================================

model.save_model(
    str(MODELS_DIR / "xgboost_model.json")
)

joblib.dump(
    imputer,
    MODELS_DIR / "xgboost_imputer.pkl"
)


print("\nXGBOOST EXPERIMENT COMPLETED!")
print("Metrics:", METRICS_DIR / "xgboost_metrics.csv")
print("Predictions:", METRICS_DIR / "xgboost_predictions.csv")
print("Model:", MODELS_DIR / "xgboost_model.json")
