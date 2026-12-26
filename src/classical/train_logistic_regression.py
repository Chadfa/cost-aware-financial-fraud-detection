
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
    confusion_matrix,
    classification_report
)

# 1. Load processed datasets
train_df = pd.read_csv("dataset/processed/train.csv")
test_df = pd.read_csv("dataset/processed/test.csv")

X_train = train_df.drop(columns=["Class"])
y_train = train_df["Class"]

X_test = test_df.drop(columns=["Class"])
y_test = test_df["Class"]

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 2. Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# 3. Train model
print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)

# 4. Make predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 5. Evaluate model
print("\n========== LOGISTIC REGRESSION RESULTS ==========")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, zero_division=0), 4))
print("PR-AUC:", round(average_precision_score(y_test, y_prob), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 6. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/logistic_regression.pkl"
)

print("\nModel saved: models/logistic_regression.pkl")
print("\nLOGISTIC REGRESSION TRAINING COMPLETED!")
