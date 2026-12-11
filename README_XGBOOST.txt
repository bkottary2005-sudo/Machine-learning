FinGraph Intelligence - Temporal XGBoost experiment

The current script is experiments/xgboost_baseline.py. Despite the historical
filename, it uses the chronological temporal pipeline:

- Training: periods 1-104
- Validation: periods 105-119 (early stopping only)
- Testing: periods 120 onward
- Input: Data/processed/transactions_features.csv
- Features: the same eight ordered transaction features as model_contract.py
- Target: isFraud, a proxy label derived from sender/receiver account labels
- Decision threshold: fixed at 0.5; it is not selected using test labels

Run from the Machine-learning project root after generating the temporal
feature file:

    python data_processing/temporal_feature_engineering.py
    python experiments/xgboost_baseline.py

The script writes:

- results/models/xgboost_temporal_model.json
- results/metrics/xgboost_temporal_metrics.csv
- results/metrics/xgboost_temporal_predictions.csv
- results/metrics/xgboost_temporal_feature_importance.csv

PR_AUC_AP is average precision, not trapezoidal area under the
precision-recall curve. The dashboard reads saved XGBoost metrics and feature
importance, but the live prediction endpoint uses the centralized temporal
model, not the XGBoost model.

Older files such as xgboost_metrics.csv and xgboost_test_predictions.csv are
legacy artifacts from a stratified baseline and should not be mixed with the
current chronological evaluation.
