import io
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from federated_learning.model import AMLModel
from graphsage_model import GraphSAGE
from model_contract import FEATURE_COLUMNS

from federated_graph_data import (
    load_federated_partitions,
    make_local_graph
)

# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "Data" / "processed"

CENTRAL_MODEL = RESULTS / "optimization_centralized_v3" / "centralized_v3.pth"
CENTRAL_SCALER = RESULTS / "optimization_centralized_v3" / "scaler_v3.pkl"

XGB_MODEL = RESULTS / "optimization_xgboost" / "optimized_xgboost_model.json"

GRAPH_DATA = DATA / "graphsage_data.pt"
GRAPH_MODEL = RESULTS / "optimization_federated_graphsage_v2" / "best_federated_graphsage_v2.pth"
GRAPH_CONFIG = RESULTS / "optimization_federated_graphsage_v2" / "best_config.json"

HYBRID_MODEL = RESULTS / "lightgbm_hybrid" / "lightgbm_hybrid_model.pkl"
HYBRID_CONFIG = RESULTS / "lightgbm_hybrid" / "hybrid_config.json"

MAX_UPLOAD_SIZE = 20 * 1024 * 1024
MAX_ROWS = 100000

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("FinGraph")

models = {}
historical_graph_risk = {}
last_upload = None

GRAPH_FEATURES = [
    "in_degree",
    "out_degree",
    "total_degree",
    "unique_in_neighbors",
    "unique_out_neighbors",
    "unique_neighbors",
    "total_incoming_amount",
    "total_outgoing_amount",
    "avg_incoming_amount",
    "avg_outgoing_amount"
]

HYBRID_FEATURES = [
    "centralized_probability",
    "xgboost_probability",
    "sender_graph_risk",
    "receiver_graph_risk",
    "sender_graph_available",
    "receiver_graph_available",
    "max_graph_risk",
    "mean_graph_risk",
    "graph_risk_difference"
]


# =========================================================
# ACCOUNT ID NORMALIZATION
# =========================================================

def normalize_id(value):

    if pd.isna(value):
        return None

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

    except Exception:
        pass

    return str(value).strip()


# =========================================================
# LOAD GRAPHSAGE HISTORICAL ACCOUNT SCORES
# =========================================================

def load_graph_risk():

    graph_data = torch.load(
        GRAPH_DATA,
        map_location="cpu",
        weights_only=False
    )

    with open(GRAPH_CONFIG, encoding="utf-8") as f:
        config = json.load(f)

    partitions = load_federated_partitions(
        ROOT,
        graph_data["x"].shape[0]
    )

    result = {}

    with torch.no_grad():

        for nodes in partitions.values():

            local = make_local_graph(
                graph_data,
                nodes
            )

            probabilities = torch.sigmoid(
                models["graph"](
                    local["x"],
                    local["edge_index"]
                )
            ).numpy()

            eligible = (
                local["val_mask"] |
                local["test_mask"]
            ).numpy()

            for account, probability, include in zip(
                local["account_ids"],
                probabilities,
                eligible
            ):

                key = normalize_id(account)

                if key is not None and include:
                    result[key] = float(probability)

    return result


# =========================================================
# LOAD ALL FOUR MODELS
# =========================================================

def load_models():

    required = [
        CENTRAL_MODEL,
        CENTRAL_SCALER,
        XGB_MODEL,
        GRAPH_DATA,
        GRAPH_MODEL,
        GRAPH_CONFIG,
        HYBRID_MODEL,
        HYBRID_CONFIG
    ]

    missing = [str(p) for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing model files:\n" + "\n".join(missing)
        )

    # 1. Centralized Temporal V3

    models["central_scaler"] = joblib.load(
        CENTRAL_SCALER
    )

    central = AMLModel(
        input_size=len(FEATURE_COLUMNS)
    )

    central.load_state_dict(
        torch.load(
            CENTRAL_MODEL,
            map_location="cpu",
            weights_only=True
        )
    )

    central.eval()

    models["central"] = central

    # 2. Optimized XGBoost

    xgb_model = xgb.XGBClassifier()

    xgb_model.load_model(str(XGB_MODEL))

    models["xgb"] = xgb_model

    # 3. Federated GraphSAGE V2

    graph_data = torch.load(
        GRAPH_DATA,
        map_location="cpu",
        weights_only=False
    )

    with open(GRAPH_CONFIG, encoding="utf-8") as f:
        graph_config = json.load(f)

    graph = GraphSAGE(
        input_dim=graph_data["x"].shape[1],
        hidden_dim=graph_config[
            "best_parameters"
        ]["hidden_dim"]
    )

    graph.load_state_dict(
        torch.load(
            GRAPH_MODEL,
            map_location="cpu",
            weights_only=True
        )
    )

    graph.eval()

    models["graph"] = graph
    models["graph_data"] = graph_data

    # 4. LightGBM Hybrid

    models["hybrid"] = joblib.load(
        HYBRID_MODEL
    )

    with open(HYBRID_CONFIG, encoding="utf-8") as f:
        models["hybrid_config"] = json.load(f)

    expected = models["hybrid_config"]["hybrid_features"]

    if expected != HYBRID_FEATURES:
        raise ValueError(
            "LightGBM feature order mismatch."
        )

    # Historical GraphSAGE mapping used by training pipeline

    historical_graph_risk.clear()
    historical_graph_risk.update(load_graph_risk())

    logger.info("All four models loaded successfully.")

    logger.info(
        "Historical GraphSAGE accounts: %s",
        len(historical_graph_risk)
    )


# =========================================================
# FASTAPI LIFESPAN
# =========================================================

@asynccontextmanager
async def lifespan(app):

    try:
        load_models()
        app.state.model_error = None

    except Exception as e:
        logger.exception("Model loading failed")
        app.state.model_error = str(e)

    yield


app = FastAPI(
    title="FinGraph Intelligence",
    description="Four-model financial fraud detection system",
    version="2.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# REQUEST MODEL
# =========================================================

class Transaction(BaseModel):

    value: float = Field(ge=0)
    time: float = Field(ge=0)
    amount_log: float
    amount_deviation: float

    sender_transaction_count: float = Field(ge=0)
    receiver_transaction_count: float = Field(ge=0)

    sender_total_amount: float = Field(ge=0)
    receiver_total_amount: float = Field(ge=0)

    sourceNodeId: str | int | None = None
    targetNodeId: str | int | None = None


# =========================================================
# VALIDATION
# =========================================================

def check_models():

    if not models:
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. Check backend terminal."
        )


def validate_frame(df):

    missing = [
        c for c in FEATURE_COLUMNS
        if c not in df.columns
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features: {missing}"
        )

    if len(df) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV is empty."
        )

    if len(df) > MAX_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Maximum allowed rows: {MAX_ROWS}"
        )

    numeric = df[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if numeric.isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="Missing or invalid numerical features."
        )

    if not np.isfinite(numeric.to_numpy()).all():
        raise HTTPException(
            status_code=400,
            detail="Infinite feature values are not allowed."
        )

    df = df.copy()
    df[FEATURE_COLUMNS] = numeric

    return df


# =========================================================
# BUILD DYNAMIC ACCOUNT GRAPH
# =========================================================

def build_graph_features(df):

    required = {
        "sourceNodeId",
        "targetNodeId",
        "value"
    }

    if not required.issubset(df.columns):
        return pd.DataFrame(), [], torch.empty((2, 0), dtype=torch.long)

    work = df[
        ["sourceNodeId", "targetNodeId", "value"]
    ].copy()

    work["source"] = work["sourceNodeId"].map(normalize_id)
    work["target"] = work["targetNodeId"].map(normalize_id)

    work["value"] = pd.to_numeric(
        work["value"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    work = work.dropna(
        subset=["source", "target"]
    )

    accounts = pd.unique(
        pd.concat(
            [work["source"], work["target"]],
            ignore_index=True
        )
    ).tolist()

    account_index = {
        account: i
        for i, account in enumerate(accounts)
    }

    stats = {
        account: {
            "in_degree": 0,
            "out_degree": 0,
            "incoming": 0.0,
            "outgoing": 0.0,
            "in_neighbors": set(),
            "out_neighbors": set()
        }
        for account in accounts
    }

    edges = []

    for row in work.itertuples(index=False):

        s = row.source
        t = row.target
        amount = float(row.value)

        stats[s]["out_degree"] += 1
        stats[t]["in_degree"] += 1

        stats[s]["outgoing"] += amount
        stats[t]["incoming"] += amount

        stats[s]["out_neighbors"].add(t)
        stats[t]["in_neighbors"].add(s)

        edges.append((
            account_index[s],
            account_index[t]
        ))

    rows = []

    for account in accounts:

        item = stats[account]

        indeg = item["in_degree"]
        outdeg = item["out_degree"]

        unique_in = len(item["in_neighbors"])
        unique_out = len(item["out_neighbors"])

        rows.append({

            "in_degree": indeg,
            "out_degree": outdeg,

            "total_degree": indeg + outdeg,

            "unique_in_neighbors": unique_in,
            "unique_out_neighbors": unique_out,

            "unique_neighbors": len(
                item["in_neighbors"] |
                item["out_neighbors"]
            ),

            "total_incoming_amount": item["incoming"],
            "total_outgoing_amount": item["outgoing"],

            "avg_incoming_amount": (
                item["incoming"] / indeg if indeg else 0
            ),

            "avg_outgoing_amount": (
                item["outgoing"] / outdeg if outdeg else 0
            )
        })

    features = pd.DataFrame(
        rows,
        columns=GRAPH_FEATURES
    )

    edge_index = torch.tensor(
        np.asarray(edges, dtype=np.int64).T,
        dtype=torch.long
    ) if edges else torch.empty((2, 0), dtype=torch.long)

    return features, accounts, edge_index


# =========================================================
# DYNAMIC GRAPHSAGE PREDICTION
# =========================================================

def dynamic_graph_prediction(df):

    features, accounts, edge_index = build_graph_features(df)

    if not accounts:
        return {}, {
            "nodes": [],
            "edges": []
        }

    graph_data = models["graph_data"]

    mean = np.asarray(
        graph_data["scaler_mean"],
        dtype=np.float32
    )

    scale = np.asarray(
        graph_data["scaler_scale"],
        dtype=np.float32
    )

    X = features[GRAPH_FEATURES].to_numpy(
        dtype=np.float32
    )

    X = (X - mean) / np.where(
        scale == 0,
        1,
        scale
    )

    X = torch.tensor(
        X,
        dtype=torch.float32
    )

    with torch.no_grad():

        probabilities = torch.sigmoid(
            models["graph"](X, edge_index)
        ).numpy()

    risk = {
        account: float(probability)
        for account, probability in zip(
            accounts,
            probabilities
        )
    }

    nodes = []

    for i, account in enumerate(accounts):

        probability = risk[account]

        nodes.append({

            "id": account,

            "risk": probability,

            "risk_level": (
                "high" if probability >= 0.7
                else "medium" if probability >= 0.4
                else "low"
            ),

            "in_degree": int(
                features.iloc[i]["in_degree"]
            ),

            "out_degree": int(
                features.iloc[i]["out_degree"]
            ),

            "total_incoming_amount": float(
                features.iloc[i]["total_incoming_amount"]
            ),

            "total_outgoing_amount": float(
                features.iloc[i]["total_outgoing_amount"]
            )
        })

    edges = []

    for row in df.itertuples(index=False):

        source = normalize_id(row.sourceNodeId)
        target = normalize_id(row.targetNodeId)

        if source is None or target is None:
            continue

        edges.append({

            "source": source,
            "target": target,

            "value": float(row.value),

            "time": float(
                getattr(row, "time", 0)
            )
        })

    return risk, {
        "nodes": nodes,
        "edges": edges
    }


# =========================================================
# FOUR-MODEL TRANSACTION PREDICTION
# =========================================================

def predict_transactions(df):

    check_models()

    df = validate_frame(df)

    # MODEL 1: CENTRALIZED TEMPORAL V3

    scaled = models["central_scaler"].transform(
        df[FEATURE_COLUMNS]
    )

    with torch.no_grad():

        central_probability = models["central"](
            torch.tensor(
                scaled,
                dtype=torch.float32
            )
        ).numpy().reshape(-1)

    # MODEL 2: XGBOOST

    xgb_probability = models["xgb"].predict_proba(
        df[FEATURE_COLUMNS]
    )[:, 1]

    # MODEL 3: HISTORICAL GRAPHSAGE ACCOUNT RISK
    # Exact mapping policy used during LightGBM training.

    if {
        "sourceNodeId",
        "targetNodeId"
    }.issubset(df.columns):

        sender_ids = df["sourceNodeId"].map(normalize_id)
        receiver_ids = df["targetNodeId"].map(normalize_id)

        sender_risk = sender_ids.map(
            historical_graph_risk
        )

        receiver_risk = receiver_ids.map(
            historical_graph_risk
        )

    else:

        sender_risk = pd.Series(
            np.nan,
            index=df.index
        )

        receiver_risk = pd.Series(
            np.nan,
            index=df.index
        )

    # MODEL 4: LIGHTGBM HYBRID

    hybrid_features = pd.DataFrame(index=df.index)

    hybrid_features["centralized_probability"] = central_probability
    hybrid_features["xgboost_probability"] = xgb_probability

    hybrid_features["sender_graph_risk"] = sender_risk
    hybrid_features["receiver_graph_risk"] = receiver_risk

    hybrid_features["sender_graph_available"] = (
        sender_risk.notna().astype(int)
    )

    hybrid_features["receiver_graph_available"] = (
        receiver_risk.notna().astype(int)
    )

    hybrid_features["max_graph_risk"] = pd.concat(
        [sender_risk, receiver_risk],
        axis=1
    ).max(axis=1)

    hybrid_features["mean_graph_risk"] = pd.concat(
        [sender_risk, receiver_risk],
        axis=1
    ).mean(axis=1)

    hybrid_features["graph_risk_difference"] = (
        sender_risk - receiver_risk
    ).abs()

    hybrid_features = hybrid_features[
        HYBRID_FEATURES
    ]

    final_probability = models["hybrid"].predict_proba(
        hybrid_features
    )[:, 1]

    threshold = float(
        models["hybrid_config"]["threshold"]
    )

    predictions = (
        final_probability >= threshold
    ).astype(int)

    result = df.copy()

    result["centralized_probability"] = central_probability
    result["xgboost_probability"] = xgb_probability

    result["sender_graph_risk"] = sender_risk.to_numpy()
    result["receiver_graph_risk"] = receiver_risk.to_numpy()

    result["fraud_probability"] = final_probability
    result["predicted_label"] = predictions

    result["risk_level"] = np.where(
        predictions == 1,
        "high",
        "low"
    )

    # Separate dynamic GraphSAGE graph for uploaded CSV.

    dynamic_risk, graph = dynamic_graph_prediction(
        df
    )

    total = len(result)
    fraud_count = int(predictions.sum())

    summary = {

        "total_transactions": total,

        "predicted_fraud": fraud_count,

        "predicted_legitimate": total - fraud_count,

        "fraud_percentage": round(
            fraud_count / total * 100,
            2
        ) if total else 0,

        "average_fraud_probability": float(
            np.mean(final_probability)
        ),

        "threshold": threshold
    }

    return {

        "predictions": result.replace(
            {np.nan: None}
        ).to_dict(orient="records"),

        "summary": summary,

        "graph": graph,

        "dynamic_account_risk": dynamic_risk,

        "hybrid_graph_coverage": {

            "sender": float(
                sender_risk.notna().mean()
            ),

            "receiver": float(
                receiver_risk.notna().mean()
            )
        }
    }


# =========================================================
# API ENDPOINTS
# =========================================================

@app.get("/")
def home():

    return {
        "project": "FinGraph Intelligence",
        "status": "online",
        "models_loaded": list(models.keys()),
        "model_error": getattr(
            app.state,
            "model_error",
            None
        )
    }


@app.get("/health")
def health():

    return {

        "status": (
            "healthy" if models else "degraded"
        ),

        "models_loaded": [
            name for name in [
                "central",
                "xgb",
                "graph",
                "hybrid"
            ] if name in models
        ],

        "model_error": getattr(
            app.state,
            "model_error",
            None
        )
    }


@app.post("/predict")
def predict(transaction: Transaction):

    data = transaction.model_dump() if hasattr(
        transaction,
        "model_dump"
    ) else transaction.dict()

    result = predict_transactions(
        pd.DataFrame([data])
    )

    return result["predictions"][0]


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):

    global last_upload

    check_models()

    if not file.filename.lower().endswith(".csv"):

        raise HTTPException(
            status_code=400,
            detail="Upload a CSV file."
        )

    content = await file.read()

    if len(content) > MAX_UPLOAD_SIZE:

        raise HTTPException(
            status_code=413,
            detail="File exceeds 20 MB."
        )

    try:

        df = pd.read_csv(
            io.BytesIO(content)
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"CSV reading error: {e}"
        )

    result = predict_transactions(df)

    last_upload = result

    return {

        "filename": file.filename,

        "count": len(result["predictions"]),

        **result
    }


@app.get("/dashboard/summary")
def dashboard_summary():

    check_models()

    if last_upload:

        return {
            **last_upload["summary"],
            "source": "uploaded_csv",
            "model_count": 4,
            "hybrid_graph_coverage": last_upload[
                "hybrid_graph_coverage"
            ]
        }

    comparison_path = (
        RESULTS / "lightgbm_hybrid" / "model_comparison.csv"
    )

    comparison = []

    if comparison_path.exists():

        comparison = pd.read_csv(
            comparison_path
        ).replace(
            {np.nan: None}
        ).to_dict(
            orient="records"
        )

    return {

        "source": "saved_training_metrics",

        "total_transactions": None,

        "predicted_fraud": None,

        "predicted_legitimate": None,

        "fraud_percentage": None,

        "model_count": 4,

        "model_comparison": comparison,

        "message": "Upload a CSV to generate live predictions."
    }


@app.get("/dashboard/network")
def dashboard_network():

    check_models()

    if last_upload:
        return last_upload["graph"]

    return {
        "nodes": [],
        "edges": []
    }


@app.get("/dashboard/models")
def dashboard_models():

    path = (
        RESULTS / "lightgbm_hybrid" / "model_comparison.csv"
    )

    if not path.exists():

        return {
            "models": []
        }

    comparison = pd.read_csv(
        path
    ).replace(
        {np.nan: None}
    ).to_dict(
        orient="records"
    )

    return {
        "models": comparison
    }


@app.get("/dashboard/last-upload")
def last_upload_data():

    if not last_upload:

        return {
            "available": False
        }

    return {

        "available": True,

        "summary": last_upload["summary"],

        "graph": last_upload["graph"],

        "hybrid_graph_coverage": last_upload[
            "hybrid_graph_coverage"
        ]
    }