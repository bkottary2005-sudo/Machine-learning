# ============================================================
# FINGRAPH INTELLIGENCE
# LIGHTGBM HYBRID STACKING - CORRECTED VERSION
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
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

from federated_learning.model import AMLModel
from graphsage_model import GraphSAGE

from federated_graph_data import (
    load_federated_partitions,
    make_local_graph
)

from model_contract import (
    FEATURE_COLUMNS,
    TARGET_COLUMN
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "Data/processed/transactions_features.csv"

CENTRAL_MODEL = (
    ROOT / "results/optimization_centralized_v3/"
    "centralized_v3.pth"
)

CENTRAL_SCALER = (
    ROOT / "results/optimization_centralized_v3/"
    "scaler_v3.pkl"
)

XGB_MODEL = (
    ROOT / "results/optimization_xgboost/"
    "optimized_xgboost_model.json"
)

GRAPH_DATA = ROOT / "Data/processed/graphsage_data.pt"

GRAPH_MODEL = (
    ROOT / "results/optimization_federated_graphsage_v2/"
    "best_federated_graphsage_v2.pth"
)

GRAPH_CONFIG = (
    ROOT / "results/optimization_federated_graphsage_v2/"
    "best_config.json"
)

CENTRAL_METRICS = (
    ROOT / "results/optimization_centralized_v3/"
    "metrics_v3.csv"
)

XGB_METRICS = (
    ROOT / "results/optimization_xgboost/"
    "xgboost_optimized_metrics.csv"
)

OUTPUT = ROOT / "results/lightgbm_hybrid"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_END = 104
VAL_END = 119

SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# 2. VALIDATE REQUIRED FILES
# ============================================================

required_files = [
    DATA_PATH,
    CENTRAL_MODEL,
    CENTRAL_SCALER,
    XGB_MODEL,
    GRAPH_DATA,
    GRAPH_MODEL,
    GRAPH_CONFIG,
    CENTRAL_METRICS,
    XGB_METRICS
]

for path in required_files:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# ============================================================
# 3. LOAD TRANSACTION DATA
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRANSACTION DATA")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

required_columns = (
    list(FEATURE_COLUMNS)
    + [
        TARGET_COLUMN,
        "time",
        "sourceNodeId",
        "targetNodeId"
    ]
)

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

if df[TARGET_COLUMN].isna().any():
    raise ValueError("Target contains missing values.")

df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

df = df.sort_values("time").reset_index(drop=True)

# Prevent direct target leakage.
FORBIDDEN_FEATURES = {
    "sender_is_fraud",
    "receiver_is_fraud",
    TARGET_COLUMN
}

if FORBIDDEN_FEATURES.intersection(FEATURE_COLUMNS):
    raise ValueError("Target leakage detected in model features.")


# Chronological transaction split.

train_df = df[df["time"] <= TRAIN_END].copy()

val_df = df[
    (df["time"] > TRAIN_END)
    & (df["time"] <= VAL_END)
].copy()

test_df = df[df["time"] > VAL_END].copy()

if min(len(train_df), len(val_df), len(test_df)) == 0:
    raise ValueError("One or more chronological splits are empty.")

print("Training transactions:", len(train_df))
print("Validation transactions:", len(val_df))
print("Testing transactions:", len(test_df))


# ============================================================
# 4. LOAD CENTRALIZED TEMPORAL MODEL
# ============================================================

print("\nLoading Centralized Temporal V3...")

central_scaler = joblib.load(CENTRAL_SCALER)

central_model = AMLModel(
    input_size=len(FEATURE_COLUMNS)
).to(DEVICE)

central_state = torch.load(
    CENTRAL_MODEL,
    map_location=DEVICE,
    weights_only=True
)

central_model.load_state_dict(central_state)

central_model.eval()


def centralized_predict(frame):

    X = central_scaler.transform(
        frame[FEATURE_COLUMNS]
    )

    X = torch.tensor(
        X,
        dtype=torch.float32
    )

    with torch.no_grad():

        probabilities = central_model(X)

    return (
        probabilities
        .cpu()
        .numpy()
        .reshape(-1)
    )


# ============================================================
# 5. LOAD XGBOOST
# ============================================================

print("\nLoading optimized XGBoost...")

xgb_model = xgb.XGBClassifier()

xgb_model.load_model(str(XGB_MODEL))


def xgboost_predict(frame):

    return xgb_model.predict_proba(
        frame[FEATURE_COLUMNS]
    )[:, 1]


# ============================================================
# 6. LOAD FEDERATED GRAPHSAGE
# ============================================================

print("\nLoading Federated GraphSAGE V2...")

graph_data = torch.load(
    GRAPH_DATA,
    map_location="cpu",
    weights_only=False
)

with open(
    GRAPH_CONFIG,
    encoding="utf-8"
) as file:

    graph_config = json.load(file)


hidden_dim = graph_config[
    "best_parameters"
]["hidden_dim"]


if list(graph_config["feature_columns"]) != list(
    graph_data["feature_columns"]
):
    raise ValueError(
        "GraphSAGE feature columns do not match."
    )


graph_model = GraphSAGE(
    input_dim=graph_data["x"].shape[1],
    hidden_dim=hidden_dim
)

graph_state = torch.load(
    GRAPH_MODEL,
    map_location="cpu",
    weights_only=True
)

graph_model.load_state_dict(graph_state)

graph_model.eval()


# ============================================================
# 7. ACCOUNT ID NORMALIZATION
# ============================================================

def normalize_account_id(account):

    if pd.isna(account):
        return None

    try:

        number = float(account)

        if np.isfinite(number) and number.is_integer():
            return str(int(number))

    except (ValueError, TypeError):

        pass

    return str(account).strip()


# ============================================================
# 8. GENERATE SEPARATE VALIDATION AND TEST GRAPH SCORES
# ============================================================

print("\nGenerating GraphSAGE account-risk predictions...")

partitions = load_federated_partitions(
    ROOT,
    graph_data["x"].shape[0]
)

validation_account_risk = {}
test_account_risk = {}

graph_test_labels = []
graph_test_probabilities = []

with torch.no_grad():

    for bank, nodes in partitions.items():

        print("Processing:", bank)

        local_graph = make_local_graph(
            graph_data,
            nodes
        )

        logits = graph_model(
            local_graph["x"],
            local_graph["edge_index"]
        )

        probabilities = torch.sigmoid(
            logits
        ).cpu().numpy().reshape(-1)

        account_ids = local_graph["account_ids"]

        val_mask = local_graph["val_mask"].numpy()

        test_mask = local_graph["test_mask"].numpy()

        labels = local_graph["y"].numpy().reshape(-1)

        for i, account in enumerate(account_ids):

            account_key = normalize_account_id(account)

            if account_key is None:
                continue

            # Validation account predictions:
            # Used only for LightGBM meta-training
            # and meta-validation.

            if val_mask[i]:

                validation_account_risk[
                    account_key
                ] = float(probabilities[i])

            # Test account predictions:
            # Reserved for final hybrid testing.

            if test_mask[i]:

                test_account_risk[
                    account_key
                ] = float(probabilities[i])

                graph_test_labels.append(
                    int(labels[i])
                )

                graph_test_probabilities.append(
                    float(probabilities[i])
                )


print(
    "\nValidation GraphSAGE accounts:",
    len(validation_account_risk)
)

print(
    "Test GraphSAGE accounts:",
    len(test_account_risk)
)


if not validation_account_risk:
    raise ValueError("No validation account predictions found.")

if not test_account_risk:
    raise ValueError("No test account predictions found.")


# ============================================================
# 9. VERIFY GRAPH TEST ACCOUNT COVERAGE
# ============================================================

expected_test_accounts = int(
    graph_data["test_mask"].sum().item()
)

if len(test_account_risk) != expected_test_accounts:

    raise ValueError(
        "GraphSAGE test account coverage mismatch. "
        f"Expected {expected_test_accounts}, "
        f"received {len(test_account_risk)}."
    )


# ============================================================
# 10. MAP ACCOUNT RISK TO TRANSACTIONS
# ============================================================

def create_hybrid_features(frame, account_risk):

    result = pd.DataFrame(index=frame.index)

    # Centralized Temporal probability.

    result["centralized_probability"] = (
        centralized_predict(frame)
    )

    # XGBoost probability.

    result["xgboost_probability"] = (
        xgboost_predict(frame)
    )

    # Normalize transaction account IDs.

    sender_ids = frame[
        "sourceNodeId"
    ].map(normalize_account_id)

    receiver_ids = frame[
        "targetNodeId"
    ].map(normalize_account_id)

    # GraphSAGE sender risk.

    sender_risk = sender_ids.map(account_risk)

    # GraphSAGE receiver risk.

    receiver_risk = receiver_ids.map(account_risk)

    result["sender_graph_risk"] = sender_risk

    result["receiver_graph_risk"] = receiver_risk

    # Availability indicators.

    result["sender_graph_available"] = (
        sender_risk.notna().astype(int)
    )

    result["receiver_graph_available"] = (
        receiver_risk.notna().astype(int)
    )

    # Combined graph-risk indicators.

    result["max_graph_risk"] = pd.concat(
        [sender_risk, receiver_risk],
        axis=1
    ).max(axis=1)

    result["mean_graph_risk"] = pd.concat(
        [sender_risk, receiver_risk],
        axis=1
    ).mean(axis=1)

    result["graph_risk_difference"] = (
        sender_risk - receiver_risk
    ).abs()

    return result


print("\nGenerating hybrid features...")

val_features = create_hybrid_features(
    val_df,
    validation_account_risk
)

test_features = create_hybrid_features(
    test_df,
    test_account_risk
)

HYBRID_FEATURES = list(val_features.columns)


# ============================================================
# 11. GRAPH FEATURE AVAILABILITY
# ============================================================

print("\nGraphSAGE feature availability:")

for name, features in [
    ("Validation", val_features),
    ("Test", test_features)
]:

    print(f"\n{name}:")

    print(
        "Sender coverage:",
        round(
            features["sender_graph_available"].mean() * 100,
            2
        ),
        "%"
    )

    print(
        "Receiver coverage:",
        round(
            features["receiver_graph_available"].mean() * 100,
            2
        ),
        "%"
    )


# ============================================================
# 12. CHRONOLOGICAL META-TRAINING SPLIT
# ============================================================

print("\nPreparing LightGBM meta-training data...")

validation_times = np.sort(
    val_df["time"].unique()
)

if len(validation_times) < 2:

    raise ValueError(
        "Insufficient validation periods."
    )

cut_position = int(
    len(validation_times) * 0.70
)

cut_position = max(
    1,
    min(cut_position, len(validation_times) - 1)
)

meta_train_end = validation_times[
    cut_position - 1
]

meta_train_mask = (
    val_df["time"].to_numpy() <= meta_train_end
)

meta_val_mask = ~meta_train_mask


X_meta_train = val_features.loc[
    meta_train_mask
].copy()

X_meta_val = val_features.loc[
    meta_val_mask
].copy()


y_meta_train = val_df.loc[
    meta_train_mask,
    TARGET_COLUMN
].astype(int).to_numpy()

y_meta_val = val_df.loc[
    meta_val_mask,
    TARGET_COLUMN
].astype(int).to_numpy()

y_test = test_df[
    TARGET_COLUMN
].astype(int).to_numpy()

X_test = test_features.copy()


if len(np.unique(y_meta_train)) < 2:
    raise ValueError("Meta-training data must contain both classes.")

if len(np.unique(y_meta_val)) < 2:
    raise ValueError("Meta-validation data must contain both classes.")


print("Meta-training transactions:", len(X_meta_train))

print("Meta-validation transactions:", len(X_meta_val))

print("Final test transactions:", len(X_test))


# ============================================================
# 13. TRAIN LIGHTGBM META-LEARNER
# ============================================================

print("\nTraining LightGBM Hybrid Meta-Learner...")

positive = int(y_meta_train.sum())

negative = len(y_meta_train) - positive

model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=2.0,
    scale_pos_weight=negative / positive,
    random_state=SEED,
    verbosity=-1,
    n_jobs=-1
)

model.fit(
    X_meta_train,
    y_meta_train
)


# ============================================================
# 14. SELECT THRESHOLD ON META-VALIDATION
# ============================================================

print("\nSelecting classification threshold...")

val_probabilities = model.predict_proba(
    X_meta_val
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_meta_val,
    val_probabilities
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
) / (
    precision[:-1] + recall[:-1] + 1e-9
)

best_index = int(
    np.argmax(f1_values)
)

best_threshold = float(
    thresholds[best_index]
)

print("Selected threshold:", round(best_threshold, 4))

print(
    "Meta-validation F1:",
    round(float(f1_values[best_index]), 4)
)


# ============================================================
# 15. FINAL HYBRID TEST PREDICTIONS
# ============================================================

print("\nGenerating final hybrid predictions...")

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# ============================================================
# 16. METRIC CALCULATION
# ============================================================

def calculate_metrics(
    name,
    evaluation_unit,
    y_true,
    probabilities,
    threshold
):

    y_true = np.asarray(y_true).astype(int)

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    return {
        "Model": name,
        "Evaluation_Unit": evaluation_unit,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "F1_Score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "ROC_AUC": (
            roc_auc_score(y_true, probabilities)
            if len(np.unique(y_true)) == 2
            else np.nan
        ),
        "Average_Precision": average_precision_score(
            y_true, probabilities
        ),
        "Threshold": threshold,
        "TN": int(matrix[0, 0]),
        "FP": int(matrix[0, 1]),
        "FN": int(matrix[1, 0]),
        "TP": int(matrix[1, 1])
    }


# ============================================================
# 17. HYBRID TEST METRICS
# ============================================================

hybrid_metrics = calculate_metrics(
    "LightGBM Hybrid",
    "Transaction",
    y_test,
    test_probabilities,
    best_threshold
)


# ============================================================
# 18. CENTRALIZED TEMPORAL TEST METRICS
# ============================================================

central_probabilities = centralized_predict(test_df)

central_metrics_df = pd.read_csv(CENTRAL_METRICS)

central_threshold = float(
    central_metrics_df["threshold"].iloc[0]
)

central_metrics = calculate_metrics(
    "Centralized Temporal V3",
    "Transaction",
    y_test,
    central_probabilities,
    central_threshold
)


# ============================================================
# 19. XGBOOST TEST METRICS
# ============================================================

xgb_probabilities = xgboost_predict(test_df)

xgb_metrics_df = pd.read_csv(XGB_METRICS)

xgb_threshold = float(
    xgb_metrics_df["threshold"].iloc[0]
)

xgb_metrics = calculate_metrics(
    "Optimized XGBoost",
    "Transaction",
    y_test,
    xgb_probabilities,
    xgb_threshold
)


# ============================================================
# 20. GRAPHSAGE ACCOUNT TEST METRICS
# ============================================================

graph_threshold = float(
    graph_config.get(
        "threshold",
        graph_config.get("best_threshold", 0.73)
    )
)

graph_metrics = calculate_metrics(
    "Federated GraphSAGE V2",
    "Account",
    graph_test_labels,
    graph_test_probabilities,
    graph_threshold
)


# ============================================================
# 21. FOUR-MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame([
    central_metrics,
    xgb_metrics,
    graph_metrics,
    hybrid_metrics
])

print("\n" + "=" * 75)
print("FOUR-MODEL PERFORMANCE COMPARISON")
print("=" * 75)

print(
    comparison[
        [
            "Model",
            "Evaluation_Unit",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]
    ].to_string(index=False)
)

print(
    "\nNote: GraphSAGE uses account-level proxy labels. "
    "Other models use transaction-level proxy labels."
)


# ============================================================
# 22. SAVE HYBRID MODEL
# ============================================================

joblib.dump(
    model,
    OUTPUT / "lightgbm_hybrid_model.pkl"
)


# ============================================================
# 23. SAVE CONFIGURATION
# ============================================================

configuration = {
    "model": "LightGBM Hybrid Stacking",
    "base_models": [
        "Centralized Temporal V3",
        "Optimized XGBoost",
        "Federated GraphSAGE V2"
    ],
    "hybrid_features": HYBRID_FEATURES,
    "threshold": best_threshold,
    "meta_training_end_period": int(meta_train_end),
    "meta_validation_start_period": int(
        validation_times[cut_position]
    ),
    "meta_validation_end_period": int(
        validation_times[-1]
    ),
    "test_start_period": int(test_df["time"].min()),
    "test_end_period": int(test_df["time"].max()),
    "graph_risk_policy": (
        "Validation account predictions used for "
        "meta-training and meta-validation; "
        "test account predictions reserved for final testing."
    ),
    "missing_graph_risk": (
        "NaN values retained for native LightGBM handling; "
        "availability indicators included."
    ),
    "label_definition": (
        "Proxy transaction labels derived from sender "
        "and receiver account labels."
    ),
    "evaluation_limitation": (
        "Test partition has been inspected in previous experiments "
        "and is not an untouched final holdout."
    )
}

with open(
    OUTPUT / "hybrid_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# ============================================================
# 24. SAVE MODEL COMPARISON
# ============================================================

comparison.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)


# ============================================================
# 25. SAVE HYBRID TEST PREDICTIONS
# ============================================================

prediction_results = pd.DataFrame({

    "time": test_df["time"].to_numpy(),

    "sourceNodeId": test_df[
        "sourceNodeId"
    ].to_numpy(),

    "targetNodeId": test_df[
        "targetNodeId"
    ].to_numpy(),

    "actual": y_test,

    "centralized_probability": (
        central_probabilities
    ),

    "xgboost_probability": (
        xgb_probabilities
    ),

    "sender_graph_risk": (
        test_features["sender_graph_risk"].to_numpy()
    ),

    "receiver_graph_risk": (
        test_features["receiver_graph_risk"].to_numpy()
    ),

    "fraud_probability": test_probabilities,

    "predicted_label": test_predictions

})

prediction_results.to_csv(
    OUTPUT / "hybrid_test_predictions.csv",
    index=False
)


# ============================================================
# 26. SAVE HYBRID METRICS
# ============================================================

pd.DataFrame([
    hybrid_metrics
]).to_csv(
    OUTPUT / "hybrid_test_metrics.csv",
    index=False
)


# ============================================================
# 27. SAVE FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({

    "feature": HYBRID_FEATURES,

    "importance": model.feature_importances_

}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    index=False
)


# ============================================================
# 28. SAVE GRAPH COVERAGE
# ============================================================

coverage = pd.DataFrame({

    "Dataset": [
        "Validation",
        "Test"
    ],

    "Sender_Coverage": [
        val_features["sender_graph_available"].mean(),
        test_features["sender_graph_available"].mean()
    ],

    "Receiver_Coverage": [
        val_features["receiver_graph_available"].mean(),
        test_features["receiver_graph_available"].mean()
    ]

})

coverage.to_csv(
    OUTPUT / "graph_feature_coverage.csv",
    index=False
)


# ============================================================
# 29. COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("LIGHTGBM HYBRID COMPLETED")
print("=" * 60)

print("\nHybrid Test Metrics:")

for key, value in hybrid_metrics.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.4f}")

    else:
        print(f"{key}: {value}")


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )
)


print("\nSaved output files:")

for path in sorted(OUTPUT.iterdir()):

    if path.is_file():
        print("-", path.name)


print("\nOutput directory:", OUTPUT)

print("\nSUCCESS: FOUR-MODEL HYBRID PIPELINE COMPLETED")