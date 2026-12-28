
import os
import time
import joblib
import numpy as np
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

from xgboost import XGBClassifier

# =====================================
# 1. Configuration
# =====================================

SEED = 42

FEATURES = ["V17", "V14", "V10", "V12"]

TRAIN_PATH = "dataset/processed/qml_train.csv"
VALIDATION_PATH = "dataset/processed/qml_validation.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# =====================================
# 2. Load identical QML datasets
# =====================================

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)

X_train = train[FEATURES]
y_train = train["Class"]

X_val = validation[FEATURES]
y_val = validation["Class"]

print("CLASSICAL BASELINE EXPERIMENT")
print("=============================")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Training fraud cases:", int(y_train.sum()))
print("Validation fraud cases:", int(y_val.sum()))
print("Features:", FEATURES)

# =====================================
# 3. Define models
# =====================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=1.0,
        scale_pos_weight=10.0,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=4
    )
}

all_results = []
saved_models = {}

# =====================================
# 4. Train and evaluate
# =====================================

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    # Measure full validation inference time
    start = time.perf_counter()
    probabilities = model.predict_proba(X_val)[:, 1]
    inference_time = time.perf_counter() - start

    saved_models[model_name] = model

    pr_auc = average_precision_score(y_val, probabilities)
    roc_auc = roc_auc_score(y_val, probabilities)

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Inference time: {inference_time:.4f} seconds")
    print(f"PR-AUC: {pr_auc:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")

    # Compare at both thresholds
    for threshold in [0.50, 0.95]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        result = {
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_val, predictions),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "PR_AUC": pr_auc,
            "ROC_AUC": roc_auc,
            "True_Negatives": tn,
            "False_Positives": fp,
            "False_Negatives": fn,
            "True_Positives": tp,
            "Training_Time_Seconds": training_time,
            "Inference_Time_Seconds": inference_time
        }

        all_results.append(result)

        print(f"\nThreshold: {threshold}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1: {f1:.4f}")
        print(f"False positives: {fp}")
        print(f"True positives: {tp}")
        print(f"False negatives: {fn}")

    # Save trained model
    filename = (
        "models/classical_"
        + model_name.lower().replace(" ", "_")
        + "_qml_features.pkl"
    )

    joblib.dump(model, filename)
    print("\nSaved:", filename)

# =====================================
# 5. Save comparison results
# =====================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "reports/classical_baseline_results.csv",
    index=False
)

print("\nFINAL CLASSICAL BASELINE RESULTS")
print("================================")

print(
    results_df[
        [
            "Model",
            "Threshold",
            "Precision",
            "Recall",
            "F1",
            "PR_AUC",
            "ROC_AUC",
            "False_Positives",
            "True_Positives",
            "False_Negatives"
        ]
    ].to_string(index=False)
)

print("\nResults saved:")
print("reports/classical_baseline_results.csv")
