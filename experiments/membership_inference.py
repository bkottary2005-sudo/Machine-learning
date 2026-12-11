"""Run a held-out black-box loss/confidence membership attack diagnostic."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.model import AMLModel
from model_contract import FEATURE_COLUMNS, TARGET_COLUMN

TRAIN_END = 104
TEST_START = 120
DATA_PATH = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "centralized_temporal_model.pth"
SCALER_PATH = PROJECT_ROOT / "results" / "models" / "centralized_temporal_scaler.pkl"
OUTPUT_PATH = PROJECT_ROOT / "results" / "privacy" / "mia_black_box_results.csv"
RANDOM_STATE = 42


def _attack_features(probabilities, labels):
    probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
    labels = labels.astype(int)
    true_class_probability = np.where(labels == 1, probabilities, 1 - probabilities)
    loss = -np.log(true_class_probability)
    confidence = np.maximum(probabilities, 1 - probabilities)
    correct = ((probabilities >= 0.5).astype(int) == labels).astype(float)
    return np.column_stack((loss, confidence, correct))


def main():
    for path in (DATA_PATH, MODEL_PATH, SCALER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required attack input is missing: {path}")

    data = pd.read_csv(DATA_PATH).sort_values("time").reset_index(drop=True)
    required = FEATURE_COLUMNS + [TARGET_COLUMN, "time"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Attack data is missing columns: {missing}")
    if data[required].isna().any().any():
        raise ValueError("Attack data contains missing features or labels.")
    if not np.isfinite(data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)).all():
        raise ValueError("Attack data contains non-finite features.")
    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Attack target labels must be binary.")

    members = data[data["time"] <= TRAIN_END].copy()
    nonmembers = data[data["time"] >= TEST_START].copy()
    if members.empty or nonmembers.empty:
        raise ValueError("Temporal member and non-member partitions must both be non-empty.")

    # Identical feature/label rows in both groups cannot provide reliable membership
    # evidence, so exclude those non-member duplicates from the attack sample.
    signature_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    member_signatures = set(
        map(tuple, members[signature_columns].to_numpy())
    )
    nonmember_signatures = list(map(tuple, nonmembers[signature_columns].to_numpy()))
    duplicate_mask = np.fromiter(
        (signature in member_signatures for signature in nonmember_signatures),
        dtype=bool,
        count=len(nonmember_signatures),
    )
    removed_cross_partition_duplicates = int(duplicate_mask.sum())
    nonmembers = nonmembers.loc[~duplicate_mask].copy()
    sample_count = min(len(members), len(nonmembers))
    if sample_count < 4:
        raise ValueError(
            "At least four distinct member and non-member samples are required."
        )

    members = members.sample(sample_count, random_state=RANDOM_STATE)
    nonmembers = nonmembers.sample(sample_count, random_state=RANDOM_STATE)

    scaler = joblib.load(SCALER_PATH)
    if getattr(scaler, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise ValueError("Saved scaler feature count does not match the model contract.")
    model = AMLModel(input_size=len(FEATURE_COLUMNS))
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    def target_probabilities(partition):
        scaled = scaler.transform(partition[FEATURE_COLUMNS].to_numpy())
        features = torch.as_tensor(scaled, dtype=torch.float32)
        with torch.no_grad():
            return model(features).reshape(-1).cpu().numpy()

    member_attack_features = _attack_features(
        target_probabilities(members),
        members[TARGET_COLUMN].to_numpy(),
    )
    nonmember_attack_features = _attack_features(
        target_probabilities(nonmembers),
        nonmembers[TARGET_COLUMN].to_numpy(),
    )
    X = np.vstack((member_attack_features, nonmember_attack_features))
    y = np.concatenate((np.ones(sample_count), np.zeros(sample_count))).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    attack = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    attack.fit(X_train, y_train)
    attack_scores = attack.predict_proba(X_test)[:, 1]
    attack_predictions = (attack_scores >= 0.5).astype(int)
    result = {
        "attack": "black-box logistic regression using per-example loss, confidence, and correctness",
        "attack_train_examples": len(y_train),
        "attack_test_examples": len(y_test),
        "member_examples": sample_count,
        "nonmember_examples": sample_count,
        "member_period_end": TRAIN_END,
        "nonmember_period_start": TEST_START,
        "removed_cross_partition_duplicates": removed_cross_partition_duplicates,
        "attack_accuracy": accuracy_score(y_test, attack_predictions),
        "attack_precision": precision_score(y_test, attack_predictions, zero_division=0),
        "attack_recall": recall_score(y_test, attack_predictions, zero_division=0),
        "attack_f1": f1_score(y_test, attack_predictions, zero_division=0),
        "attack_auc": roc_auc_score(y_test, attack_scores),
        "random_baseline_accuracy": 0.5,
        "random_baseline_auc": 0.5,
        "interpretation": (
            "Diagnostic only: the attack assumes candidate labels are known to "
            "compute per-example loss. Members are from periods 1-104 and "
            "non-members from periods 120 onward, so temporal distribution "
            "shift can affect attack performance. This result is not a privacy guarantee."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(OUTPUT_PATH, index=False)
    print(f"Attack test examples: {len(y_test)}")
    print(f"Attack accuracy: {result['attack_accuracy']:.4f}")
    print(f"Attack AUC: {result['attack_auc']:.4f}")
    print(f"Saved diagnostic result: {OUTPUT_PATH}")
    print(result["interpretation"])


if __name__ == "__main__":
    main()
