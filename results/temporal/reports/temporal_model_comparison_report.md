# FinGraph-Intelligence

# Temporal Model Comparison Report


## 1. Experiment Overview


This experiment compares a centralized Temporal Neural Network and Temporal XGBoost for financial fraud detection.

Both models use the same chronological training, validation and testing datasets and the same 11 input features.


## 2. Dataset Configuration


| Dataset | Transactions | Time range |

|---|---:|---|

| Training | 86,597 | 1–104 |

| Validation | 16,249 | 105–126 |

| Testing | 6,478 | 127–149 |


## 3. Model Configuration


- Neural Network architecture: 11 → 64 → 32 → 1.

- Neural Network loss: BCEWithLogitsLoss with positive class weighting.

- XGBoost objective: binary:logistic.

- Both models use training-only preprocessing.

- Both models select their classification threshold using validation F1.

- Final evaluation uses the same chronological test dataset.


## 4. Performance Comparison


| Metric    |   Temporal Neural Network |   Temporal XGBoost | Winner                  |
|:----------|--------------------------:|-------------------:|:------------------------|
| ACCURACY  |                    0.9188 |             0.9126 | Temporal Neural Network |
| PRECISION |                    0.6683 |             0.6614 | Temporal Neural Network |
| RECALL    |                    0.6947 |             0.6156 | Temporal Neural Network |
| F1        |                    0.6812 |             0.6376 | Temporal Neural Network |
| ROC_AUC   |                    0.8993 |             0.8850 | Temporal Neural Network |
| PR_AUC    |                    0.7652 |             0.7201 | Temporal Neural Network |


## 5. Confusion Matrix Comparison


Confusion matrix format: [[True Negatives, False Positives], [False Negatives, True Positives]].


### Temporal Neural Network


- True Negatives: 5390
- False Positives: 279
- False Negatives: 247
- True Positives: 562


### Temporal XGBoost


- True Negatives: 5414
- False Positives: 255
- False Negatives: 311
- True Positives: 498


## 6. XGBoost Feature Importance


| feature                    |   importance |
|:---------------------------|-------------:|
| sender_transaction_count   |       0.2003 |
| amount_log                 |       0.1805 |
| value                      |       0.1652 |
| receiver_transaction_count |       0.1095 |
| sender_avg_amount          |       0.0905 |
| receiver_total_amount      |       0.0725 |
| amount_deviation           |       0.0525 |
| sender_total_amount        |       0.0514 |
| receiver_avg_amount        |       0.0393 |
| time_step                  |       0.0383 |
| is_self_transaction        |       0.0000 |


## 7. Classification Thresholds


- Neural Network threshold: 0.94

- XGBoost threshold: 0.68


## 8. Interpretation


The Temporal Neural Network performs better on 6 of the 6 reported evaluation metrics.

Metrics led by the Neural Network: ACCURACY, PRECISION, RECALL, F1, ROC_AUC, PR_AUC


## 9. Research Limitations


- The fraud target is derived from account-level fraud labels and a provisional interpretation of fraudStep.

- The target is an account-status-derived transaction proxy, not independently verified transaction-level fraud ground truth.

- Transactions associated with unresolved fraud timing are excluded from supervised training and evaluation.

- Fraud prevalence differs across chronological splits, indicating temporal distribution shift.

- The comparison represents a single experimental run. Repeated runs and statistical uncertainty analysis are needed before claiming statistically significant superiority.

- The results should be interpreted as performance against the provisional temporal target.


## 10. Conclusion


The Temporal Neural Network achieved stronger results than Temporal XGBoost across all six reported test metrics in this run.

Further investigation should evaluate model stability, temporal distribution shift and the validity of the fraud-label assumptions before deployment-oriented conclusions are drawn.


---


Generated automatically from the saved temporal experiment metrics.