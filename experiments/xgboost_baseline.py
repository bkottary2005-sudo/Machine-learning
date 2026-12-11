
"""
Leakage-aware chronological XGBoost transaction fraud model.

Training:   periods 1-104
Validation: periods 105-119
Testing:    periods 120-149
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from model_contract import FEATURE_COLUMNS, TARGET_COLUMN

DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"

MODEL_DIR = PROJECT_ROOT / "results" / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

TRAIN_END = 104
VAL_END = 119

THRESHOLD = 0.5
RANDOM_STATE = 42


def main():

    # ==========================================
    # 1. LOAD DATA
    # ==========================================

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Required columns contain missing values.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    print("Dataset loaded:", df.shape)

    # ==========================================
    # 2. CHRONOLOGICAL SPLIT
    # ==========================================

    df = df.sort_values("time").reset_index(drop=True)

    train_df = df[df["time"] <= TRAIN_END].copy()

    val_df = df[
        (df["time"] > TRAIN_END) &
        (df["time"] <= VAL_END)
    ].copy()

    test_df = df[df["time"] > VAL_END].copy()

    print("\nChronological split:")

    for name, part in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df),
    ]:

        print(
            f"{name}: {len(part)} transactions | "
            f"Fraud: {part[TARGET_COLUMN].sum()} | "
            f"Periods: {part['time'].min()}-{part['time'].max()}"
        )

    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("One or more data splits are empty.")

    # ==========================================
    # 3. FEATURES AND TARGET
    # ==========================================

    X_train = train_df[FEATURE_COLUMNS].astype(float)
    y_train = train_df[TARGET_COLUMN].astype(int)

    X_val = val_df[FEATURE_COLUMNS].astype(float)
    y_val = val_df[TARGET_COLUMN].astype(int)

    X_test = test_df[FEATURE_COLUMNS].astype(float)
    y_test = test_df[TARGET_COLUMN].astype(int)

    # ==========================================
    # 4. CLASS IMBALANCE
    # ==========================================

    scale_pos_weight = float(
        (y_train == 0).sum() / (y_train == 1).sum()
    )

    # ==========================================
    # 5. MODEL
    # ==========================================

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=30,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nStarting chronological XGBoost training...\n")

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    best_iteration = model.best_iteration

    # ==========================================
    # 6. TEST EVALUATION
    # ==========================================

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "Model": "XGBoost",
        "Train_End_Period": TRAIN_END,
        "Validation_End_Period": VAL_END,
        "Test_Start_Period": VAL_END + 1,
        "Test_End_Period": int(test_df["time"].max()),
        "Best_Iteration": int(best_iteration),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "PR_AUC_AP": average_precision_score(
            y_test, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_test, probabilities
        ),
        "Threshold": THRESHOLD,
        "Train_Rows": len(X_train),
        "Validation_Rows": len(X_val),
        "Test_Rows": len(X_test),
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
        "Scale_Pos_Weight": scale_pos_weight,
    }

    # ==========================================
    # 7. SAVE OUTPUTS
    # ==========================================

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    model.save_model(
        MODEL_DIR / "xgboost_temporal_model.json"
    )

    pd.DataFrame([metrics]).to_csv(
        METRICS_DIR / "xgboost_temporal_metrics.csv",
        index=False,
    )

    predictions_df = test_df[
        ["time", "sourceNodeId", "targetNodeId", TARGET_COLUMN]
    ].copy()

    predictions_df["fraud_probability"] = probabilities
    predictions_df["predicted_label"] = predictions

    predictions_df.to_csv(
        METRICS_DIR / "xgboost_temporal_predictions.csv",
        index=False,
    )

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance_df.to_csv(
        METRICS_DIR / "xgboost_temporal_feature_importance.csv",
        index=False,
    )

    # ==========================================
    # 8. DISPLAY RESULTS
    # ==========================================

    print("\n==========================================")
    print("XGBOOST TEMPORAL MODEL RESULTS")
    print("==========================================")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nFeature Importance:")
    print(importance_df.to_string(index=False))

    print("\n==========================================")
    print("XGBOOST TEMPORAL TRAINING COMPLETED")
    print("==========================================")

    print("Model: results/models/xgboost_temporal_model.json")
    print("Metrics: results/metrics/xgboost_temporal_metrics.csv")
    print("Predictions: results/metrics/xgboost_temporal_predictions.csv")
    print("Feature importance: results/metrics/xgboost_temporal_feature_importance.csv")


if __name__ == "__main__":
    main()
