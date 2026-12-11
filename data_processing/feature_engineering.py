"""Compatibility entry point for the canonical temporal feature pipeline."""

from pathlib import Path
import pandas as pd

if __package__:
    from .temporal_feature_engineering import create_temporal_features
else:
    from temporal_feature_engineering import create_temporal_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "transactions_labeled.csv"
OUTPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "transactions_features.csv"


def load_cleaned_data():
    """Load labeled transactions for the canonical temporal feature stage."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Labeled transactions not found: {INPUT_PATH}")
    return pd.read_csv(INPUT_PATH)


def create_transaction_features(df):
    return create_temporal_features(df)


def create_account_activity_features(df):
    return create_temporal_features(df)


def main():
    data = create_temporal_features(load_cleaned_data())
    data.to_csv(OUTPUT_PATH, index=False)
    print("Temporal feature dataset saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
