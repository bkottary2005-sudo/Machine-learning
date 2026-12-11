import json
import numpy as np
import pandas as pd
import xgboost as xgb

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)

from model_contract import FEATURE_COLUMNS, TARGET_COLUMN


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data" / "processed" / "transactions_features.csv"

OUTPUT = ROOT / "results" / "optimization_xgboost"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_END = 104
VAL_END = 119
SEED = 42


# ---------------- LOAD DATA ----------------

data = pd.read_csv(DATA_PATH)

data = data.sort_values("time").reset_index(drop=True)

train = data[data["time"] <= TRAIN_END]
val = data[
    (data["time"] > TRAIN_END) &
    (data["time"] <= VAL_END)
]
test = data[data["time"] > VAL_END]

X_train = train[FEATURE_COLUMNS]
X_val = val[FEATURE_COLUMNS]
X_test = test[FEATURE_COLUMNS]

y_train = train[TARGET_COLUMN].astype(int)
y_val = val[TARGET_COLUMN].astype(int)
y_test = test[TARGET_COLUMN].astype(int)

print("Training:", len(train))
print("Validation:", len(val))
print("Testing:", len(test))


# ---------------- HYPERPARAMETER CONFIGURATIONS ----------------

CONFIGS = [
    {
        "name": "baseline",
        "n_estimators": 700,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 1,
        "scale_pos_weight": 1
    },
    {
        "name": "balanced_2",
        "n_estimators": 700,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2,
        "scale_pos_weight": 2
    },
    {
        "name": "balanced_3",
        "n_estimators": 700,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_lambda": 2,
        "scale_pos_weight": 3
    },
    {
        "name": "regularized",
        "n_estimators": 900,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 5,
        "scale_pos_weight": 2
    },
    {
        "name": "deep_model",
        "n_estimators": 700,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_lambda": 3,
        "scale_pos_weight": 2
    },
    {
        "name": "conservative",
        "n_estimators": 1000,
        "max_depth": 3,
        "learning_rate": 0.02,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 7,
        "reg_lambda": 5,
        "scale_pos_weight": 1.5
    }
]


# ---------------- TRAINING AND VALIDATION ----------------

results = []

best_model = None
best_config = None
best_threshold = 0
best_score = -1

for config in CONFIGS:

    print("\nRunning:", config["name"])

    params = {
        key: value
        for key, value in config.items()
        if key != "name"
    }

    model = xgb.XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    val_prob = model.predict_proba(X_val)[:, 1]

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

    val_pred = (val_prob >= threshold).astype(int)

    val_accuracy = accuracy_score(y_val, val_pred)

    val_precision = precision_score(
        y_val, val_pred, zero_division=0
    )

    val_recall = recall_score(
        y_val, val_pred, zero_division=0
    )

    val_f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    val_ap = average_precision_score(y_val, val_prob)

    val_auc = roc_auc_score(y_val, val_prob)

    print("Accuracy:", round(val_accuracy, 4))
    print("Precision:", round(val_precision, 4))
    print("Recall:", round(val_recall, 4))
    print("F1:", round(val_f1, 4))
    print("ROC-AUC:", round(val_auc, 4))
    print("AP:", round(val_ap, 4))
    print("Threshold:", round(threshold, 4))

    results.append({
        **config,
        "best_iteration": int(model.best_iteration),
        "validation_accuracy": val_accuracy,
        "validation_precision": val_precision,
        "validation_recall": val_recall,
        "validation_f1": val_f1,
        "validation_roc_auc": val_auc,
        "validation_ap": val_ap,
        "threshold": threshold
    })

    if val_f1 > best_score:

        best_score = val_f1
        best_model = model
        best_config = config.copy()
        best_threshold = threshold


# ---------------- FINAL TEST EVALUATION ----------------

test_prob = best_model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

metrics = {
    "model": "Optimized XGBoost Temporal",
    "accuracy": accuracy_score(y_test, test_pred),
    "precision": precision_score(
        y_test, test_pred, zero_division=0
    ),
    "recall": recall_score(
        y_test, test_pred, zero_division=0
    ),
    "f1_score": f1_score(
        y_test, test_pred, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, test_prob),
    "average_precision": average_precision_score(
        y_test, test_prob
    ),
    "threshold": best_threshold
}


# ---------------- DISPLAY RESULTS ----------------

print("\n========== OPTIMIZED XGBOOST RESULTS ==========")

for key, value in metrics.items():
    print(key, ":", value)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nBest configuration:", best_config)


# ---------------- SAVE RESULTS ----------------

best_model.save_model(
    str(OUTPUT / "optimized_xgboost_model.json")
)

pd.DataFrame(results).to_csv(
    OUTPUT / "xgboost_tuning_results.csv",
    index=False
)

pd.DataFrame([metrics]).to_csv(
    OUTPUT / "xgboost_optimized_metrics.csv",
    index=False
)

print("\nResults saved in:", OUTPUT)
print("Original XGBoost model remains untouched.")