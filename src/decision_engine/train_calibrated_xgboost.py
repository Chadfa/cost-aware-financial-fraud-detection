
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    average_precision_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. Load training and validation data
# --------------------------------------------------

print("Loading training and validation datasets...")

train_df = pd.read_csv("dataset/processed/final_train.csv")
valid_df = pd.read_csv("dataset/processed/validation.csv")

X_train = train_df.drop(columns=["Class"])
y_train = train_df["Class"].to_numpy()

X_valid = valid_df.drop(columns=["Class"])
y_valid = valid_df["Class"].to_numpy()

print("Training shape:", X_train.shape)
print("Validation shape:", X_valid.shape)


# --------------------------------------------------
# 2. Create duplicate-safe cross-validation folds
# --------------------------------------------------

groups = pd.util.hash_pandas_object(
    train_df,
    index=False
).to_numpy()

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(
    cv.split(X_train, y_train, groups)
)

print("\nCreated 5 duplicate-safe calibration folds.")


# --------------------------------------------------
# 3. Build the original XGBoost configuration
# --------------------------------------------------

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

base_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 4. Train sigmoid-calibrated XGBoost
# --------------------------------------------------

print("\nTraining sigmoid-calibrated XGBoost...")
print("This may take some time.")

calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=folds
)

calibrated_model.fit(X_train, y_train)

print("Calibration training completed!")


# --------------------------------------------------
# 5. Generate validation probabilities
# --------------------------------------------------

original_model = joblib.load(
    "models/final_xgboost.pkl"
)

original_probabilities = (
    original_model.predict_proba(X_valid)[:, 1]
)

calibrated_probabilities = (
    calibrated_model.predict_proba(X_valid)[:, 1]
)


# --------------------------------------------------
# 6. Compare calibration metrics
# --------------------------------------------------

results = []

for name, probabilities in [
    ("Original XGBoost", original_probabilities),
    ("Sigmoid Calibrated XGBoost", calibrated_probabilities)
]:

    results.append({
        "Model": name,
        "Brier Score": brier_score_loss(
            y_valid, probabilities
        ),
        "Log Loss": log_loss(
            y_valid, probabilities, labels=[0, 1]
        ),
        "PR-AUC": average_precision_score(
            y_valid, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_valid, probabilities
        )
    })

results_df = pd.DataFrame(results)

print("\n========== CALIBRATION MODEL COMPARISON ==========\n")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. Plot calibration curves
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for name, probabilities in [
    ("Original XGBoost", original_probabilities),
    ("Sigmoid Calibrated XGBoost", calibrated_probabilities)
]:

    fraction_positive, mean_predicted = calibration_curve(
        y_valid,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Fraud Probability")
plt.ylabel("Actual Fraud Frequency")
plt.title("Original vs Calibrated XGBoost")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/calibrated_xgboost_comparison.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 8. Save model and results
# --------------------------------------------------

joblib.dump(
    calibrated_model,
    "models/calibrated_xgboost.pkl"
)

results_df.to_csv(
    "reports/calibrated_xgboost_comparison.csv",
    index=False
)

print("\nSaved:")
print("models/calibrated_xgboost.pkl")
print("reports/calibrated_xgboost_comparison.csv")
print("reports/figures/calibrated_xgboost_comparison.png")

print("\nCALIBRATED XGBOOST TRAINING COMPLETED!")
