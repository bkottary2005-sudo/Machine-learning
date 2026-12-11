
import csv
import io
import json
import logging
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from federated_learning.model import AMLModel
from model_contract import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "results" / "models" / "centralized_temporal_model.pth"
SCALER_PATH = ROOT / "results" / "models" / "centralized_temporal_scaler.pkl"
CONFIG_PATH = ROOT / "results" / "models" / "centralized_temporal_config.json"
TRANSACTIONS_PATH = ROOT / "Data" / "processed" / "transactions_labeled.csv"
METRICS_DIR = ROOT / "results" / "metrics"
PRIVACY_DIR = ROOT / "results" / "privacy"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_CSV_ROWS = 10000
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

model = None
scaler = None
threshold = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="FinGraph Intelligence API",
    description="Temporal financial fraud detection API with CSV batch prediction",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:5500",
        "http://127.0.0.1:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_model():
    global model, scaler, threshold

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    if not SCALER_PATH.exists():
        raise RuntimeError(f"Scaler file not found: {SCALER_PATH}")

    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Model configuration not found: {CONFIG_PATH}")

    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        model_config = json.load(config_file)

    if model_config.get("feature_columns") != list(FEATURE_COLUMNS):
        raise RuntimeError("Model configuration feature order does not match the API.")

    configured_threshold = model_config.get("threshold")
    if (
        not isinstance(configured_threshold, (int, float))
        or not np.isfinite(configured_threshold)
        or not 0 <= configured_threshold <= 1
    ):
        raise RuntimeError("Model configuration contains an invalid threshold.")

    model = AMLModel(input_size=len(FEATURE_COLUMNS))

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    if getattr(scaler, "n_features_in_", None) != len(FEATURE_COLUMNS):
        raise RuntimeError("Scaler feature count does not match the API contract.")

    threshold = float(configured_threshold)
    logger.info("Temporal model, scaler, and threshold loaded.")


class Transaction(BaseModel):
    value: float = Field(ge=0, allow_inf_nan=False)
    time: int = Field(ge=0)
    amount_log: float = Field(ge=0, allow_inf_nan=False)
    amount_deviation: float = Field(allow_inf_nan=False)
    sender_transaction_count: float = Field(ge=0, allow_inf_nan=False)
    receiver_transaction_count: float = Field(ge=0, allow_inf_nan=False)
    sender_total_amount: float = Field(ge=0, allow_inf_nan=False)
    receiver_total_amount: float = Field(ge=0, allow_inf_nan=False)


@app.get("/")
def home():
    return {
        "message": "FinGraph Intelligence API is running!",
        "status": "success",
        "model": "Centralized Temporal Fraud Detection Model"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "threshold": threshold
    }


@lru_cache(maxsize=1)
def _load_dashboard_transactions():
    if not TRANSACTIONS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Processed transaction dataset is unavailable.",
        )

    data = pd.read_csv(TRANSACTIONS_PATH)
    required = {
        "time",
        "sourceNodeId",
        "targetNodeId",
        "value",
        "isFraud",
        "sender_is_fraud",
        "receiver_is_fraud",
    }
    missing = required - set(data.columns)
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Processed dataset is missing columns: {sorted(missing)}",
        )
    if data[list(required)].isna().any().any():
        raise HTTPException(
            status_code=500,
            detail="Processed dataset contains missing dashboard fields.",
        )
    return data


def _read_metric_row(path: Path):
    if not path.exists():
        return None
    data = pd.read_csv(path)
    if data.empty:
        return None
    return data.iloc[0].to_dict()


def _model_metrics(path: Path, label: str, aliases: dict[str, tuple[str, ...]]):
    row = _read_metric_row(path)
    if row is None:
        return {
            "name": label,
            "status": "unavailable",
            "reason": f"Saved metrics are missing or empty: {path.name}",
        }

    metrics = {}
    for metric, columns in aliases.items():
        value = next((row[column] for column in columns if column in row), None)
        if value is not None and pd.notna(value):
            metrics[metric] = float(value)

    missing_metrics = set(aliases) - set(metrics)
    if missing_metrics:
        return {
            "name": label,
            "status": "unavailable",
            "reason": f"Saved metrics lack values for: {sorted(missing_metrics)}",
        }
    return {
        "name": label,
        "status": "saved_evaluation",
        "metrics": metrics,
        "source": path.name,
    }


@app.get("/dashboard/summary")
def dashboard_summary():
    data = _load_dashboard_transactions()
    activity = (
        data.groupby("time", sort=True)
        .agg(
            transactions=("isFraud", "size"),
            proxy_fraud=("isFraud", "sum"),
            unique_senders=("sourceNodeId", "nunique"),
            unique_receivers=("targetNodeId", "nunique"),
        )
        .reset_index()
    )

    central = _model_metrics(
        METRICS_DIR / "centralized_temporal_thresholded_metrics.csv",
        "Centralized Temporal",
        {
            "accuracy": ("accuracy",),
            "precision": ("precision",),
            "recall": ("recall",),
            "f1_score": ("f1_score",),
            "roc_auc": ("roc_auc",),
            "average_precision": ("average_precision",),
            "threshold": ("threshold",),
        },
    )
    xgboost = _model_metrics(
        METRICS_DIR / "xgboost_temporal_metrics.csv",
        "XGBoost Temporal",
        {
            "accuracy": ("Accuracy", "accuracy"),
            "precision": ("Precision", "precision"),
            "recall": ("Recall", "recall"),
            "f1_score": ("F1_Score", "f1_score"),
            "roc_auc": ("ROC_AUC", "roc_auc"),
            "average_precision": ("PR_AUC_AP", "average_precision"),
            "threshold": ("Threshold", "threshold"),
        },
    )

    federated_model_dir = METRICS_DIR.parent / "models"
    federated_checkpoint = (
        federated_model_dir / "federated_graphsage_simulated_model.pth"
    )
    federated_config = (
        federated_model_dir / "federated_graphsage_simulated_config.json"
    )
    federated_partitions = [
        ROOT / "Data" / "processed" / "federated" / f"Bank_{index}_nodes.csv"
        for index in range(1, 4)
    ]
    federated = {
        "name": "Federated GraphSAGE",
        "status": "unavailable",
        "reason": (
            "The saved metric is not shown as reproducible because the "
            "simulated federated checkpoint, configuration, or reproducible "
            "client partitions are absent."
        ),
    }
    if (
        federated_checkpoint.is_file()
        and federated_config.is_file()
        and all(partition.is_file() for partition in federated_partitions)
    ):
        with federated_config.open(encoding="utf-8") as config_file:
            federated_config_data = json.load(config_file)
        if federated_config_data.get("training_mode") != (
            "simulated FedAvg on isolated account subgraphs"
        ):
            raise HTTPException(
                status_code=500,
                detail="Saved federated model configuration has an unsupported mode.",
            )
        federated = _model_metrics(
            METRICS_DIR / "federated_graphsage_simulated_metrics.csv",
            "Federated GraphSAGE",
            {
                "accuracy": ("Accuracy", "accuracy"),
                "precision": ("Precision", "precision"),
                "recall": ("Recall", "recall"),
                "f1_score": ("F1_Score", "f1_score"),
                "roc_auc": ("ROC_AUC", "roc_auc"),
                "threshold": ("Threshold", "threshold"),
            },
        )

    importance_path = METRICS_DIR / "xgboost_temporal_feature_importance.csv"
    feature_importance = []
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        if not {"feature", "importance"}.issubset(importance.columns):
            raise HTTPException(
                status_code=500,
                detail="Saved feature-importance data has an invalid schema.",
            )
        feature_importance = importance[
            ["feature", "importance"]
        ].to_dict(orient="records")

    training_history_path = METRICS_DIR / "centralized_temporal_training_history.csv"
    training_history = []
    if training_history_path.exists():
        history = pd.read_csv(training_history_path)
        if {"epoch", "training_loss", "validation_loss"}.issubset(history.columns):
            training_history = history[
                ["epoch", "training_loss", "validation_loss"]
            ].to_dict(orient="records")

    membership_row = _read_metric_row(PRIVACY_DIR / "mia_black_box_results.csv")
    membership_metrics = None
    membership_reason = (
        "No validated membership-inference evaluation is available."
    )
    membership_status = "not_validated"
    if membership_row:
        expected_membership_metrics = {
            "attack_accuracy",
            "attack_precision",
            "attack_recall",
            "attack_auc",
        }
        if expected_membership_metrics.issubset(membership_row):
            membership_metrics = {
                metric: float(membership_row[metric])
                for metric in expected_membership_metrics
                if pd.notna(membership_row[metric])
            }
            if expected_membership_metrics.issubset(membership_metrics):
                membership_status = "diagnostic_only"
                membership_reason = str(membership_row.get(
                    "interpretation",
                    "Diagnostic only: temporal training and non-member periods differ; "
                    "this is not a privacy guarantee.",
                ))

    privacy = {
        "differential_privacy": {
            "status": "not_validated",
            "metrics": None,
            "notice": (
                "The legacy dp_results.csv contains hard-coded placeholder values; "
                "no validated differential-privacy result is available."
            ),
        },
        "membership_inference": {
            "status": membership_status,
            "metrics": membership_metrics,
            "reason": membership_reason,
        },
    }

    return {
        "dataset": {
            "total_transactions": int(len(data)),
            "proxy_fraud_transactions": int(data["isFraud"].sum()),
            "proxy_non_fraud_transactions": int((data["isFraud"] == 0).sum()),
            "exact_duplicate_rows": int(data.duplicated().sum()),
            "time_periods": int(data["time"].nunique()),
            "minimum_time": int(data["time"].min()),
            "maximum_time": int(data["time"].max()),
            "label_definition": (
                "Proxy label: sender_is_fraud OR receiver_is_fraud."
            ),
        },
        "activity": activity.to_dict(orient="records"),
        "models": [central, xgboost, federated],
        "feature_importance": feature_importance,
        "training_history": training_history,
        "privacy": privacy,
    }


@app.get("/dashboard/network")
def dashboard_network(limit: int = Query(default=200, ge=1, le=250)):
    data = _load_dashboard_transactions()
    stride = max(1, len(data) // limit)
    transactions = data.iloc[::stride].head(limit)

    account_labels = {}
    edges = []
    for row in transactions.itertuples(index=False):
        source = str(row.sourceNodeId)
        target = str(row.targetNodeId)
        source_label = int(row.sender_is_fraud)
        target_label = int(row.receiver_is_fraud)

        for account, label in ((source, source_label), (target, target_label)):
            previous = account_labels.setdefault(account, label)
            if previous != label:
                raise HTTPException(
                    status_code=500,
                    detail="Conflicting account proxy labels in transaction data.",
                )

        edges.append({
            "source": source,
            "target": target,
            "value": float(row.value),
            "time": int(row.time),
        })

    nodes = [
        {"id": account, "fraud_proxy_label": label}
        for account, label in account_labels.items()
    ]
    return {
        "status": "sampled_transaction_data",
        "sampled_transactions": len(edges),
        "nodes": nodes,
        "edges": edges,
    }


@app.post("/predict")
def predict_fraud(transaction: Transaction):

    if model is None or scaler is None or threshold is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    features = np.asarray(
        [[getattr(transaction, name) for name in FEATURE_COLUMNS]],
        dtype=np.float32,
    )

    try:
        scaled_features = scaler.transform(features)

        input_tensor = torch.tensor(
            scaled_features,
            dtype=torch.float32
        )

        with torch.no_grad():
            probability = float(model(input_tensor).reshape(-1)[0].item())

        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("Model returned an invalid probability.")

    except Exception as error:
        logger.exception("Individual prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from error

    prediction = int(probability >= threshold)

    return {
        "fraud_probability": probability,
        "prediction": prediction,
        "classification": "FRAUD" if prediction else "LEGITIMATE",
        "risk_level": "HIGH" if prediction else "LOW",
        "threshold": threshold
    }


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):

    if model is None or scaler is None or threshold is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    try:
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail="Please upload a CSV file."
            )

        contents = await file.read(MAX_UPLOAD_BYTES + 1)

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV is empty."
            )

        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="CSV file exceeds the 20 MB limit."
            )

        text = contents.decode("utf-8-sig")

        reader = csv.DictReader(io.StringIO(text))

        if not reader.fieldnames:
            raise HTTPException(
                status_code=400,
                detail="CSV column headers are missing."
            )

        fieldnames = [name.strip() for name in reader.fieldnames]
        if not all(fieldnames) or len(fieldnames) != len(set(fieldnames)):
            raise HTTPException(
                status_code=400,
                detail="CSV headers must be non-empty and unique.",
            )
        reader.fieldnames = fieldnames

        missing = [
            name for name in FEATURE_COLUMNS
            if name not in reader.fieldnames
        ]

        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {', '.join(missing)}"
            )

        rows = list(reader)

        if not rows:
            raise HTTPException(
                status_code=400,
                detail="No transactions found in the CSV."
            )

        if len(rows) > MAX_CSV_ROWS:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {MAX_CSV_ROWS:,} transactions per upload."
            )

        feature_data = []

        for index, row in enumerate(rows, start=1):

            try:
                if None in row:
                    raise ValueError("Unexpected extra CSV values")
                values = [
                    float(row[name])
                    for name in FEATURE_COLUMNS
                ]

                if not np.isfinite(values).all():
                    raise ValueError("Non-finite feature value")

                if any(values[i] < 0 for i in [0, 2, 4, 5, 6, 7]):
                    raise ValueError("Negative value in non-negative feature")

                if values[1] < 0 or not values[1].is_integer():
                    raise ValueError("Time must be a non-negative integer")

                feature_data.append(values)

            except (ValueError, TypeError, KeyError):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid or missing feature value in CSV row {index + 1}."
                )

        features = np.asarray(feature_data, dtype=np.float32)

        # Confirm that the uploaded values can be transformed safely.
        if features.ndim != 2 or features.shape[1] != len(FEATURE_COLUMNS):
            raise RuntimeError("CSV feature matrix does not match the model contract.")

        scaled_features = scaler.transform(features)

        if not np.isfinite(scaled_features).all():
            raise RuntimeError("Scaler produced non-finite feature values.")

        # Diagnostics: compare uploaded feature values with the model's
        # expected input scale. These logs do not change predictions.
        logger.info(
            "CSV FEATURE DIAGNOSTICS | rows=%d | columns=%d | "
            "raw_min=%.6f | raw_max=%.6f | scaled_min=%.6f | scaled_max=%.6f",
            features.shape[0],
            features.shape[1],
            float(features.min()),
            float(features.max()),
            float(scaled_features.min()),
            float(scaled_features.max()),
        )

        for feature_index, feature_name in enumerate(FEATURE_COLUMNS):
            logger.info(
                "CSV FEATURE | %s | raw_min=%.6f | raw_mean=%.6f | "
                "raw_max=%.6f | scaled_mean=%.6f",
                feature_name,
                float(features[:, feature_index].min()),
                float(features[:, feature_index].mean()),
                float(features[:, feature_index].max()),
                float(scaled_features[:, feature_index].mean()),
            )

        input_tensor = torch.tensor(
            scaled_features,
            dtype=torch.float32
        )

        with torch.no_grad():
            probabilities = (
                model(input_tensor)
                .reshape(-1)
                .cpu()
                .numpy()
            )

        if len(probabilities) != len(rows):
            raise RuntimeError("Prediction count does not match CSV row count.")

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Model returned non-finite probabilities.")

        if ((probabilities < 0) | (probabilities > 1)).any():
            raise RuntimeError(
                "Model output is outside [0, 1]; verify that the model returns probabilities."
            )

        fraud_count = int((probabilities >= threshold).sum())
        legitimate_count = int(len(probabilities) - fraud_count)

        logger.info(
            "CSV PROBABILITY DIAGNOSTICS | min=%.8f | max=%.8f | "
            "mean=%.8f | std=%.8f | threshold=%.8f",
            float(probabilities.min()),
            float(probabilities.max()),
            float(probabilities.mean()),
            float(probabilities.std()),
            float(threshold),
        )
        logger.info(
            "CSV PREDICTION COUNTS | fraud=%d | legitimate=%d | total=%d",
            fraud_count,
            legitimate_count,
            len(probabilities),
        )

        results = []
        suspicious_count = 0

        for original_row, probability in zip(rows, probabilities):

            probability = float(probability)

            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError("Model returned an invalid probability.")

            prediction = int(probability >= threshold)

            if prediction:
                suspicious_count += 1

            result = dict(original_row)

            result.update({
                "fraud_probability": probability,
                "fraud_probability_percent": round(probability * 100, 2),
                "prediction": prediction,
                "classification": (
                    "FRAUD" if prediction else "LEGITIMATE"
                ),
                "risk_level": (
                    "HIGH" if prediction else "LOW"
                )
            })

            results.append(result)

        return {
            "status": "success",
            "filename": file.filename,
            "total_transactions": len(results),
            "suspicious_transactions": suspicious_count,
            "lower_risk_transactions": len(results) - suspicious_count,
            "threshold": threshold,
            "results": results
        }

    except HTTPException:
        raise

    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="CSV must use UTF-8 encoding."
        )

    except Exception as error:
        logger.exception("CSV prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="CSV prediction failed."
        ) from error

    finally:
        await file.close()
