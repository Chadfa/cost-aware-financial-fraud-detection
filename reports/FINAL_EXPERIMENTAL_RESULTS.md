# Final Experimental Results

## Project
**Title:** Cost-Aware Financial Transaction Fraud Detection Using Hybrid Quantum–Classical Machine Learning

**Domain:** Quantum Computing / Quantum Machine Learning  
**Application:** Banking and Financial Fraud Detection

---

## 1. Research Objective

The objective is to investigate financial transaction fraud detection using classical machine learning and a hybrid quantum–classical machine learning model.

The experiments compare predictive performance and investigate whether probability calibration and cost-sensitive decision policies can support transaction decisions.

The proposed decision system considers three actions:

- APPROVE
- REVIEW
- BLOCK

---

## 2. Dataset

Dataset: European Credit Card Fraud Detection Dataset.

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Features: 30 input features and one target label
- Fraud prevalence: approximately 0.173%
- Missing values: None

Exact duplicate rows were investigated. Identical rows were kept within the same data partition to reduce duplicate leakage.

### Final data split

| Partition | Transactions | Fraud cases |
|---|---:|---:|
| Training | 199,391 | 347 |
| Validation | 42,688 | 73 |
| Final testing | 42,728 | 72 |

The final testing partition is reserved for the final evaluation.

---

## 3. Classical Machine Learning Models

The classical models include:

1. Logistic Regression
2. Random Forest
3. XGBoost

The full-feature classical models were trained separately from the controlled four-feature comparison.

### Controlled comparison

For a more comparable QML experiment, the following four features were selected:

- V17
- V14
- V10
- V12

The QML training experiment used 3,817 training transactions, consisting of 347 fraudulent and 3,470 legitimate transactions.

The same sampled training data, selected features and original-prevalence validation data were used for the classical baselines.

### Validation results

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.675953 | 0.950299 |
| XGBoost | 0.711110 | 0.958942 |
| Hybrid Quantum–Classical | 0.374204 | 0.955565 |

### Results at threshold 0.95

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.6905 | 0.7945 | 0.7389 |
| XGBoost | 0.7308 | 0.7808 | 0.7550 |
| Hybrid Quantum–Classical | 0.3354 | 0.7397 | 0.4615 |

XGBoost achieved the strongest PR-AUC and F1-score in this comparison.

---

## 4. Hybrid Quantum–Classical Model

The hybrid model combines a parameterized quantum circuit with a classical neural network component.

### Circuit configuration

- Quantum simulator: PennyLane Lightning Qubit
- Qubits: 4
- Variational layers: 2
- Feature encoding: Angle encoding
- Quantum measurements: Pauli-Z expectation values
- Classical component: PyTorch linear layer
- Optimizer: Adam
- Learning rate: 0.01
- Training epochs: 10
- Batch size: 32

### Validation performance at threshold 0.5

| Metric | Result |
|---|---:|
| Accuracy | 0.965142 |
| Precision | 0.040286 |
| Recall | 0.849315 |
| F1-score | 0.076923 |
| PR-AUC | 0.374204 |
| ROC-AUC | 0.955565 |

The model achieved high recall but generated many false positives. Increasing the threshold improved precision but reduced recall.

The experiment does not establish quantum advantage. The circuit was executed using a classical simulator rather than quantum hardware.

---

## 5. Validation Threshold Selection

The following thresholds were selected using the current validation procedure.

| Model | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.988025 | 0.835821 | 0.767123 | 0.800000 |
| XGBoost | 0.994600 | 0.887097 | 0.753425 | 0.814815 |
| Hybrid Quantum–Classical | 0.950000 | 0.335404 | 0.739726 | 0.461538 |

The classical thresholds were selected from the full precision-recall curves. The QML threshold was selected from the tested threshold grid. Therefore, these threshold-selection procedures are not completely equivalent.

These thresholds are validation selections and must remain fixed during final testing.

---

## 6. Probability Calibration

A controlled sigmoid calibration experiment was conducted separately.

The controlled XGBoost model was trained on a reduced training subset, with a separate calibration subset used to fit the sigmoid calibrator.

### Results

| Model | Brier Score | Log Loss | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Original XGBoost | 0.00045288 | 0.00290104 | 0.841055 | 0.974875 |
| Controlled Sigmoid XGBoost | 0.00043526 | 0.00286236 | 0.841055 | 0.974875 |

The sigmoid calibration experiment reduced Brier score and log loss while preserving PR-AUC and ROC-AUC.

This is a separate controlled experiment and should not be confused with the full-training XGBoost model.

---

## 7. Cost-Aware Decision Experiment

The decision engine estimates the expected cost of approving, reviewing or blocking a transaction.

The model uses configurable assumptions:

- Fraud loss fraction
- False-block cost
- Review cost
- Review detection rate
- Review false-decline rate

The cost assumptions are illustrative and are not measured bank operating costs.

### Controlled decision comparison

| False-block cost | Original estimated cost | Calibrated estimated cost |
|---:|---:|---:|
| 25 | 690.38 | 480.76 |
| 100 | 719.38 | 585.06 |
| 500 | 1250.24 | 719.25 |

The calibrated model produced lower estimated costs in these tested scenarios.

These are retrospective scenario-based estimates using validation labels and assumed review outcomes. They do not represent verified financial savings or actual bank performance.

---

## 8. Main Findings

1. XGBoost achieved the strongest PR-AUC in the controlled three-model comparison.
2. The hybrid quantum–classical model achieved relatively high recall but lower precision and PR-AUC.
3. Threshold selection substantially changes the precision-recall trade-off.
4. Controlled sigmoid calibration improved Brier score and log loss slightly.
5. Calibration affected cost-sensitive transaction decisions in the tested scenarios.
6. The cost-aware decision engine provides a configurable approach to balancing fraud risk and operational costs.

---

## 9. Research Limitations

1. The hybrid model was evaluated on a class-balanced training sample rather than the full training dataset.
2. The QML model was run on a classical quantum simulator.
3. No quantum computational advantage has been demonstrated.
4. Validation contains only 73 fraudulent transactions, so performance estimates have uncertainty.
5. Cost parameters are assumptions, not real banking cost measurements.
6. The transaction Amount field is not necessarily the actual recoverable or lost amount.
7. QML threshold selection used a finite tested grid, unlike the full precision-recall threshold search used for classical models.
8. The controlled calibration experiment used a reduced training subset.

---

## 10. Final Testing Protocol

Before final testing:

- Freeze the model configurations.
- Freeze the selected thresholds.
- Confirm the exact preprocessing pipeline.
- Confirm that no test data was used for model or threshold selection.

Evaluate the reserved final test partition only after these choices are finalized.

Report:

- Accuracy
- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Confusion matrix
- False-positive and false-negative counts

Do not change the model or thresholds after examining final test results and then report the same test results as an unbiased final evaluation.

---

## 11. Conclusion

The experiments demonstrate the feasibility of combining classical machine learning, hybrid quantum–classical learning, probability calibration and cost-sensitive decision analysis for financial transaction fraud detection.

In the controlled predictive comparison, XGBoost performed better than the implemented hybrid quantum–classical model in PR-AUC and F1-score.

The hybrid model provides an experimental QML comparison, while the cost-aware decision engine demonstrates how configurable financial and review assumptions can influence transaction decisions.

Further work is required to improve QML predictive performance, evaluate calibration under realistic fraud prevalence and validate the decision-cost assumptions using real operational data.

---

## 12. Final Held-Out Test Evaluation

The selected full-feature XGBoost model was evaluated on the independent final test dataset. The model was loaded from `models/final_xgboost.pkl` without retraining or modifying its parameters.

The final test dataset contained 42,728 transactions:
- Legitimate transactions: 42,656
- Fraudulent transactions: 72
- Fraud prevalence: approximately 0.1685%

The classification threshold was fixed at 0.5.

### Final Test Metrics

| Metric | Result |
|---|---:|
| Accuracy | 0.999368 |
| Precision | 0.826087 |
| Recall | 0.791667 |
| F1-score | 0.808511 |
| PR-AUC | 0.790758 |
| ROC-AUC | 0.972692 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 42,644 | 12 |
| Fraud | 15 | 57 |

The model correctly identified 57 of the 72 fraudulent transactions and missed 15. It incorrectly classified 12 legitimate transactions as fraudulent.

### Interpretation

The final test results indicate that the full-feature XGBoost model maintains useful fraud-detection performance on previously unseen data. Its recall was 79.17%, while its PR-AUC was 0.790758.

Compared with validation results, the final test results show a decrease in precision and PR-AUC. This indicates a generalisation gap and highlights the importance of evaluating fraud models on independent data.

The final test evaluation was conducted using the fixed 0.5 threshold. The test results were not used for model or threshold tuning.

### Final Evaluation Limitation

The final test set contains only 72 fraudulent transactions. Therefore, the reported fraud-detection metrics should be interpreted with awareness of the limited number of positive cases. These results are based on the selected dataset and experimental setup and do not establish real-world banking performance or financial savings.

