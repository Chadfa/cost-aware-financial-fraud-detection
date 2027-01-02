
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# 1. Load the untouched final test dataset and saved model
print("Loading final test dataset and XGBoost model...")

test_df = pd.read_csv("dataset/processed/final_test.csv")
model = joblib.load("models/final_xgboost.pkl")

# 2. Separate features and target
X_test = test_df.drop(columns=["Class"])
y_test = test_df["Class"]

# 3. Verify feature compatibility
if hasattr(model, "n_features_in_"):
    if X_test.shape[1] != model.n_features_in_:
        raise ValueError("Model and test feature counts do not match!")

print("\nTest dataset shape:", test_df.shape)
print("Legitimate transactions:", int((y_test == 0).sum()))
print("Fraudulent transactions:", int((y_test == 1).sum()))

# 4. Generate predictions using the fixed 0.5 threshold
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# 5. Calculate evaluation metrics
results = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1 Score": f1_score(y_test, y_pred, zero_division=0),
    "PR-AUC": average_precision_score(y_test, y_prob),
    "ROC-AUC": roc_auc_score(y_test, y_prob)
}

print("\n========== FINAL XGBOOST TEST RESULTS ==========")

for metric, value in results.items():
    print(f"{metric}: {value:.6f}")

# 6. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)

print("\nDetailed Classification Results:")
print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

# 7. Save final results
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame([
    {"Metric": metric, "Value": value}
    for metric, value in results.items()
])

results_df.to_csv(
    "reports/final_xgboost_test_results.csv",
    index=False
)

print("\nResults saved to reports/final_xgboost_test_results.csv")
print("\nFINAL TEST EVALUATION COMPLETED!")
