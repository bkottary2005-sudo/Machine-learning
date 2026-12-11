
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "Data" / "processed" / "transactions_labeled.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"
)

TRAIN_END_PERIOD = 104


def create_temporal_features(df):
    df = df.copy()

    required_columns = {
        "sourceNodeId",
        "targetNodeId",
        "value",
        "time",
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing transaction columns: {sorted(missing_columns)}")

    df["value"] = pd.to_numeric(df["value"], errors="raise")
    df["time"] = pd.to_numeric(df["time"], errors="raise")

    if df[["sourceNodeId", "targetNodeId", "value", "time"]].isna().any().any():
        raise ValueError("Transaction IDs, values, and times must not be missing.")
    if not np.isfinite(df[["value", "time"]].to_numpy(dtype=np.float64)).all():
        raise ValueError("Transaction values and times must be finite.")
    if (df["value"] < 0).any():
        raise ValueError("Transaction values must be non-negative.")
    if (df["time"] < 0).any() or (df["time"] % 1 != 0).any():
        raise ValueError("Transaction time must be a non-negative integer.")

    if "isFraud" in df:
        if df["isFraud"].isna().any() or not set(df["isFraud"].unique()).issubset({0, 1}):
            raise ValueError("Transaction labels must contain only binary values 0 and 1.")

    # Ensure chronological ordering
    df = df.sort_values(
        ["time", "sourceNodeId", "targetNodeId"],
        kind="stable"
    ).reset_index(drop=True)

    # Basic transaction features
    df["amount_log"] = np.log1p(df["value"].clip(lower=0))
    df["time_step"] = df["time"]

    df["is_self_transaction"] = (
        df["sourceNodeId"] == df["targetNodeId"]
    ).astype(int)

    # Training-period mean for amount deviation
    training_mean = df.loc[
        df["time"] <= TRAIN_END_PERIOD, "value"
    ].mean()
    if not np.isfinite(training_mean):
        raise ValueError("No valid training-period transactions are available.")

    df["amount_deviation"] = df["value"] - training_mean

    # Initialize historical activity features
    historical_columns = [
        "sender_transaction_count",
        "receiver_transaction_count",
        "sender_total_amount",
        "receiver_total_amount"
    ]

    for column in historical_columns:
        df[column] = 0.0

    # Account activity accumulated strictly before each period
    sender_count = {}
    receiver_count = {}
    sender_amount = {}
    receiver_amount = {}

    for period in sorted(df["time"].unique()):

        period_mask = df["time"] == period
        period_data = df.loc[period_mask]

        # Calculate using only previous periods
        df.loc[period_mask, "sender_transaction_count"] = (
            period_data["sourceNodeId"]
            .map(sender_count)
            .fillna(0)
        )

        df.loc[period_mask, "receiver_transaction_count"] = (
            period_data["targetNodeId"]
            .map(receiver_count)
            .fillna(0)
        )

        df.loc[period_mask, "sender_total_amount"] = (
            period_data["sourceNodeId"]
            .map(sender_amount)
            .fillna(0)
        )

        df.loc[period_mask, "receiver_total_amount"] = (
            period_data["targetNodeId"]
            .map(receiver_amount)
            .fillna(0)
        )

        # Update history only after processing the entire period
        sender_updates = period_data.groupby("sourceNodeId").agg(
            transaction_count=("value", "size"),
            total_amount=("value", "sum")
        )

        receiver_updates = period_data.groupby("targetNodeId").agg(
            transaction_count=("value", "size"),
            total_amount=("value", "sum")
        )

        for account, row in sender_updates.iterrows():
            sender_count[account] = (
                sender_count.get(account, 0)
                + row["transaction_count"]
            )
            sender_amount[account] = (
                sender_amount.get(account, 0)
                + row["total_amount"]
            )

        for account, row in receiver_updates.iterrows():
            receiver_count[account] = (
                receiver_count.get(account, 0)
                + row["transaction_count"]
            )
            receiver_amount[account] = (
                receiver_amount.get(account, 0)
                + row["total_amount"]
            )

    return df


def main():
    print("=" * 60)
    print("TEMPORAL FEATURE ENGINEERING")
    print("=" * 60)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("Original dataset shape:", df.shape)

    df = create_temporal_features(df)

    # Save without modifying the original labeled dataset
    df.to_csv(OUTPUT_PATH, index=False)

    print("\nFinal dataset shape:", df.shape)
    print("Training-period mean:", df.loc[
        df["time"] <= TRAIN_END_PERIOD, "value"
    ].mean())

    print("\nTemporal feature verification:")
    print(
        df.groupby("time")[
            [
                "sender_transaction_count",
                "receiver_transaction_count",
                "sender_total_amount",
                "receiver_total_amount"
            ]
        ].min().head(5)
    )

    print("\nSaved successfully to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
