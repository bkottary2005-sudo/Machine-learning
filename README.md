# FinGraph Intelligence

The `Machine-learning` folder is the active project. `FinGraph-Intelligence` is
a separate scaffold and is not required to run this application.

FinGraph Intelligence combines a static dashboard, a FastAPI prediction
service, temporal transaction features, centralized fraud prediction, and
account-level GraphSAGE experiments. Transaction fraud labels in the supplied
data are proxy labels derived from the sender and receiver account labels;
they are not independent ground-truth transaction outcomes.

## Requirements

- Python 3.14 (the current project environment was validated with Python 3.14)
- Packages in `requirements.txt`
- For tests, packages in `requirements-test.txt`
- Internet access for the dashboard's Google Fonts, Chart.js, and Three.js CDN
  resources

From the project directory in PowerShell:

```powershell
py -3.14 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The supplied model and scaler artifacts are required by the API. Do not retrain
or regenerate datasets unless you intend to replace the corresponding generated
files.

## Run the application

Start the API in one terminal:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Serve the frontend from the project directory in another terminal:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`. The API is available at
`http://127.0.0.1:8000/docs`; its health endpoint is `/health`.

The dashboard loads dataset summaries and saved model evaluations from
`/dashboard/summary`, and the sampled account network from `/dashboard/network`.
It shows missing evaluations as unavailable rather than substituting fabricated
values.

## Prediction API

- `POST /predict`: JSON transaction using the model's eight ordered features.
- `POST /predict-csv`: CSV upload with those same feature columns. Uploads are
  limited to 20 MB and 10,000 rows.

The feature contract is defined in `model_contract.py`:

1. `value`
2. `time`
3. `amount_log`
4. `amount_deviation`
5. `sender_transaction_count`
6. `receiver_transaction_count`
7. `sender_total_amount`
8. `receiver_total_amount`

`time` is a non-negative integer. Amounts and count/total features must be
non-negative; `amount_deviation` may be negative. The decision threshold is
selected from validation-period probabilities (maximum F1, highest threshold
on ties), then evaluated on later test periods.

## Rebuild and evaluate models

The temporal transaction pipeline uses chronological history and writes
generated files under `Data/processed`:

```powershell
python data_processing/temporal_feature_engineering.py
python experiments/centralized_training.py
python experiments/evaluate_centralized_threshold.py
```

The evaluation script uses validation periods 105-119 to select the threshold
and test periods 120 onward for final metrics. It writes separate
`centralized_temporal_thresholded_*` artifacts and preserves the earlier
metrics and predictions.

The account-level GraphSAGE experiment uses a historical graph and simulated
bank partitions:

```powershell
python graph_feature_engineering.py
python prepare_graph_data.py
python experiments/prepare_federated_partitions.py
python federated_graphsage.py
python evaluate_federated_graphsage.py
```

The partition script derives three deterministic account partitions from the
bundled `Data/bank_partitions/Bank_{A,B,C}_accounts.csv` lists. Federated
training uses induced client-local subgraphs, but this remains a simulation:
the graph preparation and feature scaling are centralized, no separate
institutions communicate over a private protocol, and no real-world privacy
guarantee is established. Simulated results are saved under filenames
containing `federated_graphsage_simulated`; older federated result files are
preserved.

The membership-inference script is a black-box loss/confidence diagnostic:

```powershell
python experiments/membership_inference.py
```

It trains and evaluates the attack on separate samples but uses member
transactions from periods 1-104 and non-members from periods 120 onward.
The loss feature assumes the candidate transaction labels are known to the
attacker. Temporal distribution shift can also affect the result. The output
is diagnostic only and is not evidence of a privacy guarantee. The legacy
`mia_results.csv` is not used as a valid attack result.

Optional scripts using Flower, Opacus, or PySpark have additional dependencies
listed in `requirements-experiments.txt`; PySpark also requires a compatible
Java runtime.

## Tests

Install the test dependency and run the focused unit and API integration tests:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest
python -m unittest discover -s tests -v
```

Check frontend JavaScript syntax from PowerShell:

```powershell
Get-ChildItem frontend -Recurse -File -Filter *.js |
    ForEach-Object { node --check $_.FullName }
```

## Objectives and implemented scope

The project demonstrates transaction-risk classification from temporal
transaction and account-activity features, exposes individual and CSV batch
predictions through an API, and presents saved dataset/model/graph/privacy
experiment results in a dashboard. The prediction service currently uses the
centralized temporal PyTorch model. XGBoost and simulated federated GraphSAGE
are evaluation experiments; neither is the live prediction model.

The dashboard includes a saved-data overview, financial analytics, model
evaluation, global XGBoost feature importance, a sampled transaction network,
individual prediction, CSV prediction, and a membership-inference diagnostic.
The feature-importance plot is global model importance, not SHAP or a
transaction-level explanation. GraphSAGE partitions and privacy values are
demonstration artifacts, not evidence of deployment across institutions or
formal privacy guarantees.

## Architecture and project layout

```text
Machine-learning/
|-- backend/main.py                 FastAPI app, model loading, API and dashboard data
|-- frontend/
|   |-- index.html                  Active dashboard
|   |-- css/style.css               Dashboard styles
|   `-- js/dashboard.js             Navigation, charts, API and prediction UI
|-- data_processing/                Cleaning, labels and temporal features
|-- experiments/                    Centralized/XGBoost evaluation and diagnostics
|-- federated_learning/             GraphSAGE model and older Flower client utilities
|-- boundary_exchange/              Separate experimental boundary-exchange code
|-- Data/
|   |-- processed/                  Processed transactions and graph tensors
|   `-- bank_partitions/             Account lists used for simulated partitions
|-- results/
|   |-- models/                     Model, scaler and configuration artifacts
|   |-- metrics/                    Saved metrics and prediction outputs
|   `-- privacy/                    Saved privacy diagnostic outputs
|-- tests/                          Pytest/unittest API and pipeline tests
|-- model_contract.py               Ordered model feature/threshold contract
|-- federated_graph_data.py         Client partition and local-graph helpers
|-- federated_graphsage.py          Simulated FedAvg training entry point
`-- evaluate_federated_graphsage.py Simulated federated evaluation
```

`backend/backend/main.py` is an older health-only API scaffold; run the active
application with `backend.main:app`. `frontend/index_backup.html` is a
preserved prototype, not the dashboard served by the documented commands.
`data_processing/__init__.py` is an empty package marker.
`experiments/final_model_comparison.py` is an empty placeholder; the populated
comparison script is at the project root. `experiments/mia_visualization.py`
plots the current black-box diagnostic to
`results/privacy/mia_black_box_visualization.png`; the existing
`mia_visualization.png` is a preserved legacy plot. The old `save_*_results.py`
scripts are disabled because they wrote fixed placeholders. These files and
artifacts are retained and are not part of the active prediction path. Older
Flower/Opacus and baseline artifacts are also preserved; they are not
equivalent to the active temporal model or the simulated GraphSAGE workflow.

`FinGraph-Intelligence` is a separate scaffold folder and is not required by
the active project in `Machine-learning`.

## Dataset and label limitations

The bundled processed transaction datasets contain 118,250 rows across periods
1-149, have no missing cells, and contain 254 exact duplicate rows. The
processed target counts are 98,241 non-fraud proxy labels and 20,009 fraud
proxy labels. No `Data/original/` raw-data directory is present in this
checkout.
The current transaction target is a proxy label formed from the sender and
receiver account labels (`sender_is_fraud OR receiver_is_fraud`), not
independently adjudicated transaction fraud ground truth. Reported
classification metrics therefore measure agreement with this proxy target.
The bundled account lists are used to assign accounts to three deterministic
simulation partitions; they are not separate institutional datasets.

Temporal activity counts and totals are calculated from transactions in
strictly earlier periods. The amount-deviation feature uses a training-period
mean as a fixed reference statistic; it is not an online, per-transaction
historical mean. Validation and test periods are later than the training
period, but this distinction should be kept in mind when interpreting claims
about strictly past-only feature generation. The API accepts already-derived
features; it does not reconstruct account histories from a raw transaction
request.

## Saved evaluation results

The following are evaluations reproduced from the supplied model artifacts
and chronological data in this verification. Centralized and XGBoost
checkpoints were loaded and evaluated; simulated GraphSAGE was retrained and
evaluated in temporary outputs, without replacing the saved artifacts.

| Model / experiment | Test size | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centralized temporal | 11,353 transactions | 0.250488 | 0.82278 | 0.55284 | 0.58844 | 0.57009 | 0.79952 | 0.61334 |
| XGBoost temporal | 11,353 transactions | 0.5 | 0.75953 | 0.43890 | 0.73357 | 0.54921 | 0.82339 | 0.69697 |
| Simulated federated GraphSAGE | 2,996 accounts | 0.5 | 0.82443 | 0.13800 | 0.51049 | 0.21726 | 0.73227 | 0.24462 |

Centralized and XGBoost metrics use periods 1-104 for training, 105-119 for
validation/early stopping or threshold selection, and periods 120 onward for
testing. The centralized threshold maximizes validation F1, preferring the
higher threshold on ties. The XGBoost threshold is fixed at 0.5. The
federated result is a CPU simulation using induced client-local subgraphs and
FedAvg; preprocessing and graph construction were centralized.

The black-box membership diagnostic reports attack accuracy 0.54602 and AUC
0.56851 on its held-out attack examples. It distinguishes members from periods
1-104 and non-members from periods 120 onward, and its loss feature assumes
candidate labels are known. Temporal distribution shift limits interpretation.
It is a limited diagnostic, not a validated privacy guarantee. The legacy
`dp_results.csv` and `mia_results.csv` files contain fixed placeholder values
written by the old `save_*_results.py` scripts; the API/dashboard exclude those
values. The Opacus training script is not part of the active pipeline, its
dependency is not installed in the verified environment, and no
differential-privacy result is claimed.

Confusion matrices (TN, FP, FN, TP) from these evaluations were: centralized
`(8007, 1079, 933, 1334)`, XGBoost `(6960, 2126, 604, 1663)`, and simulated
GraphSAGE `(2397, 456, 70, 73)`.

## API usage

`POST /predict` accepts the eight model features in the order listed above.
Example:

```powershell
$body = @{
    value = 10
    time = 120
    amount_log = 2.4
    amount_deviation = -1
    sender_transaction_count = 1
    receiver_transaction_count = 2
    sender_total_amount = 10
    receiver_total_amount = 20
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
    -ContentType 'application/json' -Body $body
```

`POST /predict-csv` accepts `.csv` files with those same columns, a maximum
size of 20 MiB, and at most 10,000 rows. The response includes row predictions,
probabilities, the configured threshold, and matching fraud/legitimate
counts. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Security and operational limitations

The API is unauthenticated and is intended for loopback demonstration only;
do not bind it to a public interface without adding authentication,
authorization, rate limiting, and deployment hardening. Upload size, row
count, extension, CSV structure, feature values, finite values, and numeric
ranges are validated, but these controls do not replace production file
scanning or a deployment security review. The dashboard depends on external
Google Fonts, Chart.js, and Three.js resources, so those visuals may be
unavailable without internet access. Dataset labels are proxies, models are
research/demo artifacts, and the project has no demonstrated live financial
institution integration.

The project also contains separate Flower and Opacus scripts with additional
dependencies in `requirements-experiments.txt`. Their presence does not mean
that a live multi-institution federated run or a formally validated
differential-privacy experiment has been completed. An empty
`experiments/final_model_comparison.py` and older nested API/HTML prototypes
are intentionally retained as inactive files and should not be used as
entrypoints.
