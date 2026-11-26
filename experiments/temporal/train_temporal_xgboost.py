
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 42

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
# 2. Load datasets
# --------------------------------------------------

print("=" * 60)
print("TEMPORAL XGBOOST FRAUD DETECTION")
print("=" * 60)

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nDataset sizes:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# --------------------------------------------------
# 3. Validate columns and labels
# --------------------------------------------------

for name, df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df),
]:

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"{name} contains missing target labels.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"{name} contains invalid target labels.")


# --------------------------------------------------
# 4. Prepare features and labels
# --------------------------------------------------

X_train = train_df[FEATURE_COLUMNS].copy()
X_val = val_df[FEATURE_COLUMNS].copy()
X_test = test_df[FEATURE_COLUMNS].copy()

y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
y_val = val_df[TARGET_COLUMN].to_numpy(dtype=int)
y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)


# --------------------------------------------------
# 5. Validate feature values
# --------------------------------------------------

for name, features in [
    ("Training", X_train),
    ("Validation", X_val),
    ("Testing", X_test),
]:

    values = features.to_numpy(dtype=np.float64)

    if np.isinf(values).any():
        raise ValueError(f"{name} features contain infinity.")


# --------------------------------------------------
# 6. Imputation
#    Fit only on training data
# --------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

joblib.dump(
    {
        "imputer": imputer,
        "feature_columns": FEATURE_COLUMNS,
    },
    MODEL_DIR / "temporal_xgboost_preprocessor.pkl",
)


# --------------------------------------------------
# 7. Handle class imbalance
# --------------------------------------------------

positive_count = int(y_train.sum())
negative_count = len(y_train) - positive_count

if positive_count == 0:
    raise ValueError("Training data has no positive fraud samples.")

scale_pos_weight = negative_count / positive_count

print("\nTraining class distribution:")
print("Legitimate:", negative_count)
print("Fraud:", positive_count)
print("Scale positive weight:", scale_pos_weight)


# --------------------------------------------------
# 8. Initialize XGBoost
# --------------------------------------------------

model = xgb.XGBClassifier(
    objective="binary:logistic",
    n_estimators=700,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    early_stopping_rounds=40,
    random_state=SEED,
    n_jobs=-1,
    tree_method="hist",
)


# --------------------------------------------------
# 9. Train using chronological validation
# --------------------------------------------------

print("\nStarting XGBoost training...\n")

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=50,
)

print("\nBest iteration:", model.best_iteration)


# --------------------------------------------------
# 10. Save trained model
# --------------------------------------------------

model.save_model(
    MODEL_DIR / "temporal_xgboost_model.json"
)


# --------------------------------------------------
# 11. Validation probabilities
# --------------------------------------------------

val_probabilities = model.predict_proba(X_val)[:, 1]


# --------------------------------------------------
# 12. Select threshold using validation data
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
    METRICS_DIR / "temporal_xgboost_threshold_search.csv",
    index=False,
)

best_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

best_threshold = float(best_row["threshold"])

print("\nSelected threshold:", best_threshold)
print("Validation F1:", round(best_row["f1"], 4))


# --------------------------------------------------
# 13. Final test evaluation
# --------------------------------------------------

test_probabilities = model.predict_proba(X_test)[:, 1]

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
        y_test,
        test_predictions
    ).tolist(),

    "test_samples": int(len(y_test)),
    "test_fraud_samples": int(y_test.sum()),
    "test_legitimate_samples": int(len(y_test) - y_test.sum()),

    "best_iteration": int(model.best_iteration),

    "feature_columns": FEATURE_COLUMNS,
    "target_column": TARGET_COLUMN,
}


# --------------------------------------------------
# 14. Save metrics
# --------------------------------------------------

with open(
    METRICS_DIR / "temporal_xgboost_metrics.json",
    "w",
) as file:

    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 15. Save predictions
# --------------------------------------------------

prediction_df = test_df[
    ["original_transaction_id", "time", TARGET_COLUMN]
].copy()

prediction_df["fraud_probability"] = test_probabilities
prediction_df["predicted_fraud"] = test_predictions

prediction_df.to_csv(
    PREDICTION_DIR / "temporal_xgboost_test_predictions.csv",
    index=False,
)


# --------------------------------------------------
# 16. Save feature importance
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": model.feature_importances_,
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False,
)

importance_df.to_csv(
    METRICS_DIR / "temporal_xgboost_feature_importance.csv",
    index=False,
)


# --------------------------------------------------
# 17. Display results
# --------------------------------------------------

print("\n" + "=" * 60)
print("TEMPORAL XGBOOST TEST RESULTS")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nFeature importance:")
print(importance_df.to_string(index=False))

print("\nSaved model:")
print(MODEL_DIR / "temporal_xgboost_model.json")

print("\nSaved metrics:")
print(METRICS_DIR / "temporal_xgboost_metrics.json")

print("\nTEMPORAL XGBOOST TRAINING COMPLETED SUCCESSFULLY.")
