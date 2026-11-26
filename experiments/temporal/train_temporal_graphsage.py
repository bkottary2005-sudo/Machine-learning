"""
Causal chronological transaction-level GraphSAGE.
Run from project root:
python experiments/temporal/train_temporal_graphsage.py

For each 7-time-step window, message-passing graph and account features
contain only transactions with time < window_start.
"""
import copy, json, random, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import coalesce

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data" / "temporal"
OUT = ROOT / "results" / "temporal"
MODEL_DIR, METRIC_DIR = OUT / "models", OUT / "metrics"
PRED_DIR, REPORT_DIR = OUT / "predictions", OUT / "reports"
for p in (MODEL_DIR, METRIC_DIR, PRED_DIR, REPORT_DIR):
    p.mkdir(parents=True, exist_ok=True)

SEED, WINDOW, HIDDEN, EPOCHS, PATIENCE = 42, 7, 64, 60, 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TX = ["value", "amount_log", "amount_deviation", "time_step",
      "is_self_transaction", "sender_transaction_count",
      "receiver_transaction_count", "sender_total_amount",
      "receiver_total_amount", "sender_avg_amount", "receiver_avg_amount"]
NF = ["in_degree", "out_degree", "total_degree", "unique_in_neighbors",
      "unique_out_neighbors", "unique_neighbors", "total_incoming_amount",
      "total_outgoing_amount", "avg_incoming_amount", "avg_outgoing_amount"]
TARGET = "temporal_isFraud"


class TemporalGraphSAGE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(len(NF), HIDDEN)
        self.conv2 = SAGEConv(HIDDEN, HIDDEN)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN * 2 + len(TX), HIDDEN), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(HIDDEN, HIDDEN // 2), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(HIDDEN // 2, 1))

    def forward(self, x, edge_index, sender, receiver, tx):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.3, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        pair = torch.cat([h[sender], h[receiver], tx], dim=1)
        return self.head(pair).squeeze(-1)


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def make_node_features(hist, n, account_map):
    """Historical-only 10-dimensional account features."""
    x = np.zeros((n, len(NF)), dtype=np.float32)
    if hist.empty:
        return x
    s = hist.sourceNodeId.map(account_map).to_numpy(dtype=np.int64)
    d = hist.targetNodeId.map(account_map).to_numpy(dtype=np.int64)
    a = hist.value.to_numpy(dtype=np.float64)
    od = np.bincount(s, minlength=n).astype(float)
    ind = np.bincount(d, minlength=n).astype(float)
    osum = np.bincount(s, weights=a, minlength=n)
    isum = np.bincount(d, weights=a, minlength=n)
    out_nbr, in_nbr = [set() for _ in range(n)], [set() for _ in range(n)]
    for u, v in zip(s, d):
        out_nbr[u].add(int(v))
        in_nbr[v].add(int(u))
    oi = np.array([len(z) for z in in_nbr], dtype=float)
    oo = np.array([len(z) for z in out_nbr], dtype=float)
    un = np.array([len(in_nbr[i] | out_nbr[i]) for i in range(n)], dtype=float)
    avgi = np.divide(isum, ind, out=np.zeros(n), where=ind > 0)
    avgo = np.divide(osum, od, out=np.zeros(n), where=od > 0)
    x[:, :] = np.column_stack([ind, od, ind + od, oi, oo, un,
                               isum, osum, avgi, avgo]).astype(np.float32)
    return x


def make_windows(all_df, splits, account_map, n):
    result = []
    for split_name in ("train", "validation", "test"):
        frame = splits[split_name]
        if frame.empty:
            continue
        lo, hi = int(frame.time.min()), int(frame.time.max())
        for start in range(lo, hi + 1, WINDOW):
            end = min(start + WINDOW - 1, hi)
            cur = frame[(frame.time >= start) & (frame.time <= end)].copy()
            if cur.empty:
                continue
            # Strictly prior transactions only; current-window edges are excluded.
            hist = all_df[all_df.time < start]
            s = cur.sourceNodeId.map(account_map).to_numpy(dtype=np.int64)
            d = cur.targetNodeId.map(account_map).to_numpy(dtype=np.int64)
            if hist.empty:
                edges = np.empty((2, 0), dtype=np.int64)
            else:
                es = hist.sourceNodeId.map(account_map).to_numpy(dtype=np.int64)
                ed = hist.targetNodeId.map(account_map).to_numpy(dtype=np.int64)
                edges = np.vstack([es, ed])
            result.append({
                "split": split_name, "start": start, "end": end, "frame": cur,
                "nx": make_node_features(hist, n, account_map),
                "edges": edges, "s": s, "d": d,
                "tx": cur[TX].to_numpy(dtype=np.float32),
                "y": cur[TARGET].to_numpy(dtype=np.float32)
            })
    return result


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_score": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "pr_auc": float(average_precision_score(y, p)),
        "threshold": float(threshold), "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "rows": int(len(y)), "positive_rows": int(y.sum()),
        "negative_rows": int(len(y) - y.sum())
    }


def main():
    seed_everything()
    print("Device:", DEVICE)
    all_df = pd.read_csv(DATA / "transactions_temporal_all.csv")
    splits = {k: pd.read_csv(DATA / f"{k}.csv")
              for k in ("train", "validation", "test")}
    needed = set(TX + ["sourceNodeId", "targetNodeId", "time", TARGET])
    missing = needed - set(all_df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Exclude uncertain-timing rows; they are not known legitimate examples.
    for k, df in splits.items():
        if "unknown_timing" in df.columns:
            df = df[df.unknown_timing == 0].copy()
        splits[k] = df.sort_values("time").reset_index(drop=True)

    account_ids = pd.Index(pd.unique(pd.concat(
        [all_df.sourceNodeId, all_df.targetNodeId], ignore_index=True)))
    account_map = {v: i for i, v in enumerate(account_ids)}
    n = len(account_map)
    print("Accounts:", n)
    print("Supervised split sizes:", {k: len(v) for k, v in splits.items()})

    windows = make_windows(all_df, splits, account_map, n)
    train_w = [w for w in windows if w["split"] == "train"]
    val_w = [w for w in windows if w["split"] == "validation"]
    test_w = [w for w in windows if w["split"] == "test"]
    print("Windows:", len(train_w), "train,", len(val_w), "validation,", len(test_w), "test")
    if not train_w or not val_w or not test_w:
        raise RuntimeError("A chronological split has no windows.")

    # Fit both preprocessing pipelines on training windows only.
    ni, ns = SimpleImputer(strategy="median"), StandardScaler()
    ti, ts = SimpleImputer(strategy="median"), StandardScaler()
    ni.fit(np.concatenate([w["nx"] for w in train_w]))
    ns.fit(ni.transform(np.concatenate([w["nx"] for w in train_w])))
    ti.fit(np.concatenate([w["tx"] for w in train_w]))
    ts.fit(ti.transform(np.concatenate([w["tx"] for w in train_w])))

    for w in windows:
        w["nx_t"] = torch.tensor(ns.transform(ni.transform(w["nx"])),
                                  dtype=torch.float32, device=DEVICE)
        w["tx_t"] = torch.tensor(ts.transform(ti.transform(w["tx"])),
                                  dtype=torch.float32, device=DEVICE)
        e = torch.tensor(w["edges"], dtype=torch.long)
        if e.numel():
            e = coalesce(e, num_nodes=n)
        w["e_t"] = e.to(DEVICE)
        w["s_t"] = torch.tensor(w["s"], dtype=torch.long, device=DEVICE)
        w["d_t"] = torch.tensor(w["d"], dtype=torch.long, device=DEVICE)
        w["y_t"] = torch.tensor(w["y"], dtype=torch.float32, device=DEVICE)

    joblib.dump({
        "node_imputer": ni, "node_scaler": ns,
        "transaction_imputer": ti, "transaction_scaler": ts,
        "node_features": NF, "transaction_features": TX,
        "window_size": WINDOW, "account_ids": list(account_ids)
    }, MODEL_DIR / "temporal_graphsage_preprocessor.pkl")

    positives = sum(w["y"].sum() for w in train_w)
    total = sum(len(w["y"]) for w in train_w)
    if positives <= 0:
        raise RuntimeError("Training split has no positive rows.")
    pos_weight = torch.tensor((total - positives) / positives,
                              dtype=torch.float32, device=DEVICE)
    print(f"Train fraud: {int(positives)} / {total}; pos_weight={pos_weight.item():.4f}")

    model = TemporalGraphSAGE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_loss, best_epoch, patience, best_state = float("inf"), 0, 0, None
    hist_rows = []

    print("\nTraining causal Temporal GraphSAGE...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(train_w)
        sum_loss, seen = 0.0, 0
        for w in train_w:
            opt.zero_grad()
            logits = model(w["nx_t"], w["e_t"], w["s_t"], w["d_t"], w["tx_t"])
            loss = loss_fn(logits, w["y_t"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sum_loss += loss.item() * len(w["y"])
            seen += len(w["y"])
        train_loss = sum_loss / max(seen, 1)

        model.eval()
        v_sum, v_seen = 0.0, 0
        with torch.no_grad():
            for w in val_w:
                z = model(w["nx_t"], w["e_t"], w["s_t"], w["d_t"], w["tx_t"])
                v_sum += loss_fn(z, w["y_t"]).item() * len(w["y"])
                v_seen += len(w["y"])
        val_loss = v_sum / max(v_seen, 1)
        hist_rows.append({"epoch": epoch, "train_loss": train_loss,
                          "validation_loss": val_loss})
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:03d} | train={train_loss:.5f} | val={val_loss:.5f}")
        if patience >= PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("No best model state was produced.")
    model.load_state_dict(best_state)
    torch.save(best_state, MODEL_DIR / "temporal_graphsage_model.pth")
    pd.DataFrame(hist_rows).to_csv(
        METRIC_DIR / "temporal_graphsage_training_history.csv", index=False)

    # Validation threshold selection.
    model.eval()
    vp, vy = [], []
    with torch.no_grad():
        for w in val_w:
            z = model(w["nx_t"], w["e_t"], w["s_t"], w["d_t"], w["tx_t"])
            vp.extend(torch.sigmoid(z).cpu().numpy().tolist())
            vy.extend(w["y"].astype(int).tolist())
    vp, vy = np.asarray(vp), np.asarray(vy)
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    search = pd.DataFrame([
        {"threshold": float(t),
         "validation_f1": float(f1_score(vy, vp >= t, zero_division=0))}
        for t in thresholds
    ])
    search.to_csv(METRIC_DIR / "temporal_graphsage_threshold_search.csv", index=False)
    best_threshold = float(search.sort_values(
        ["validation_f1", "threshold"], ascending=[False, False]
    ).iloc[0].threshold)
    val_metrics = metrics(vy, vp, best_threshold)

    # One chronological test evaluation after model and threshold selection.
    tp, ty, pred_parts = [], [], []
    with torch.no_grad():
        for w in test_w:
            z = model(w["nx_t"], w["e_t"], w["s_t"], w["d_t"], w["tx_t"])
            prob = torch.sigmoid(z).cpu().numpy()
            tp.extend(prob.tolist())
            ty.extend(w["y"].astype(int).tolist())
            part = w["frame"][["sourceNodeId", "targetNodeId", "time", TARGET]].copy()
            part["probability"] = prob
            part["prediction"] = (prob >= best_threshold).astype(int)
            part["window_start"], part["window_end"] = w["start"], w["end"]
            pred_parts.append(part)
    tp, ty = np.asarray(tp), np.asarray(ty)
    test_metrics = metrics(ty, tp, best_threshold)
    pd.concat(pred_parts, ignore_index=True).to_csv(
        PRED_DIR / "temporal_graphsage_test_predictions.csv", index=False)

    # Save full audit metadata and explicit proxy-label caveat.
    ranges = {k: [int(v.time.min()), int(v.time.max())] for k, v in splits.items()}
    result = {
        "experiment": "Causal chronological transaction-level GraphSAGE",
        "seed": SEED, "window_size_time_steps": WINDOW,
        "best_epoch": best_epoch, "best_validation_loss": float(best_loss),
        "selected_threshold_from_validation": best_threshold,
        "validation": val_metrics, "test": test_metrics,
        "protocol": {
            "graph_edges": "Only transactions with time strictly earlier than each window start",
            "node_features": NF, "transaction_features": TX,
            "fraud_labels_used_as_input": False,
            "unknown_timing_rows": "Excluded from supervised train/validation/test",
            "split_time_ranges": ranges,
            "label_caveat": "Temporal transaction target is a provisional account-status-derived proxy. The meaning of fraudStep=-1 remains unresolved."
        }
    }
    with open(METRIC_DIR / "temporal_graphsage_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print("\n" + "=" * 52)
    print("TEMPORAL GRAPHSAGE TEST RESULTS")
    print("=" * 52)
    for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
        print(f"{k:12s}: {test_metrics[k]}")
    print("Threshold:", best_threshold)
    print("Confusion matrix:\n", test_metrics["confusion_matrix"])
    print("Best epoch:", best_epoch)

    # Combine previously saved temporal baselines, if available.
    rows = []
    for name, path in [
        ("Temporal Neural Network", METRIC_DIR / "temporal_nn_metrics.json"),
        ("Temporal XGBoost", METRIC_DIR / "temporal_xgboost_metrics.json")
    ]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
            m = m.get("test", m)
            rows.append({"model": name, **{k: m.get(k) for k in
                         ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc")}})
    rows.append({"model": "Temporal GraphSAGE", **{k: test_metrics[k] for k in
                 ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc")}})
    pd.DataFrame(rows).to_csv(REPORT_DIR / "temporal_three_model_comparison.csv", index=False)

    print("\nSaved model, preprocessor, metrics, history and predictions.")
    print("Comparison:", REPORT_DIR / "temporal_three_model_comparison.csv")
    print("TEMPORAL GRAPHSAGE COMPLETED.")


if __name__ == "__main__":
    main()
