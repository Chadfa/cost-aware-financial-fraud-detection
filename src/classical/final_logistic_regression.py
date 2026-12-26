
import os
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# Load final training and validation datasets
train_df = pd.read_csv("dataset/processed/final_train.csv")
val_df = pd.read_csv("dataset/processed/validation.csv")

X_train = train_df.drop(columns=["Class"])
y_train = train_df["Class"]

X_val = val_df.drop(columns=["Class"])
y_val = val_df["Class"]

# Create model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train
print("Training final Logistic Regression...")
model.fit(X_train, y_train)

# Validation predictions
y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

# Evaluation
print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Precision:", round(precision_score(y_val, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_val, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_val, y_pred, zero_division=0), 4))
print("PR-AUC:", round(average_precision_score(y_val, y_prob), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, y_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/final_logistic_regression.pkl"
)

print("\nModel saved successfully!")
print("FINAL LOGISTIC REGRESSION COMPLETED!")
