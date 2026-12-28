
import pandas as pd
import joblib

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)

FEATURES = ["V17", "V14", "V10", "V12"]

# Load validation data
validation = pd.read_csv(
    "dataset/processed/qml_validation.csv"
)

X = validation[FEATURES]
y = validation["Class"].values

# Load classical models
lr = joblib.load(
    "models/classical_logistic_regression_qml_features.pkl"
)

xgb = joblib.load(
    "models/classical_xgboost_qml_features.pkl"
)

# Get classical probabilities
probabilities = {
    "Logistic Regression": lr.predict_proba(X)[:, 1],
    "XGBoost": xgb.predict_proba(X)[:, 1]
}

# Reuse previously generated QML threshold results
qml_results = pd.read_csv(
    "reports/qml_threshold_analysis.csv"
)

# The threshold script already calculated QML precision,
# recall and F1. Use its highest-F1 tested threshold.
best_qml = qml_results.loc[
    qml_results["F1"].idxmax()
]

results = []

# Calculate classical best-F1 thresholds
for name, probs in probabilities.items():

    precision_values, recall_values, thresholds = (
        precision_recall_curve(y, probs)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1]
            + recall_values[:-1]
            + 1e-12
        )
    )

    best_index = f1_values.argmax()
    threshold = thresholds[best_index]

    predictions = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Model": name,
        "Best_Threshold": threshold,
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "PR_AUC": average_precision_score(y, probs),
        "ROC_AUC": roc_auc_score(y, probs),
        "False_Positives": fp,
        "True_Positives": tp,
        "False_Negatives": fn
    })

# Add QML result from the saved threshold experiment
results.append({
    "Model": "Hybrid Quantum-Classical",
    "Best_Threshold": best_qml["Threshold"],
    "Precision": best_qml["Precision"],
    "Recall": best_qml["Recall"],
    "F1": best_qml["F1"],
    "PR_AUC": 0.374204,
    "ROC_AUC": 0.955565,
    "False_Positives": int(best_qml["False_Positives"]),
    "True_Positives": int(best_qml["True_Positives"]),
    "False_Negatives": int(best_qml["False_Negatives"])
})

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/selected_model_thresholds.csv",
    index=False
)

print("\nOPTIMAL VALIDATION THRESHOLDS")
print("=============================")

print(results_df.to_string(index=False))

print("\nSaved:")
print("reports/selected_model_thresholds.csv")
