
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    average_precision_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

print("Loading training and validation datasets...")

train_df = pd.read_csv(
    "dataset/processed/final_train.csv"
)

valid_df = pd.read_csv(
    "dataset/processed/validation.csv"
)

X_train = train_df.drop(columns=["Class"])
y_train = train_df["Class"].to_numpy()

X_valid = valid_df.drop(columns=["Class"])
y_valid = valid_df["Class"].to_numpy()

print("Training shape:", X_train.shape)
print("Validation shape:", X_valid.shape)


# --------------------------------------------------
# 2. Duplicate-safe training/calibration split
# --------------------------------------------------

groups = pd.util.hash_pandas_object(
    train_df,
    index=False
).to_numpy()

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model_indices, calibration_indices = next(
    splitter.split(X_train, y_train, groups)
)

X_model_train = X_train.iloc[model_indices]
y_model_train = y_train[model_indices]

X_calibration = X_train.iloc[calibration_indices]
y_calibration = y_train[calibration_indices]

print("\n========== DATA SPLIT ==========")

print("Model training:", X_model_train.shape)
print("Calibration:", X_calibration.shape)
print("Validation:", X_valid.shape)

print(
    "Model training fraud cases:",
    int(y_model_train.sum())
)

print(
    "Calibration fraud cases:",
    int(y_calibration.sum())
)


# --------------------------------------------------
# 3. Train one XGBoost model
# --------------------------------------------------

print("\nTraining XGBoost model...")

scale_pos_weight = (
    (y_model_train == 0).sum()
    / (y_model_train == 1).sum()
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

base_model.fit(
    X_model_train,
    y_model_train
)

print("XGBoost training completed!")


# --------------------------------------------------
# 4. Generate calibration probabilities
# --------------------------------------------------

print("\nGenerating calibration probabilities...")

calibration_probabilities = (
    base_model.predict_proba(X_calibration)[:, 1]
)

# Convert probabilities to logits for Platt scaling
epsilon = 1e-7

calibration_logits = np.log(
    np.clip(
        calibration_probabilities,
        epsilon,
        1 - epsilon
    ) /
    (
        1 - np.clip(
            calibration_probabilities,
            epsilon,
            1 - epsilon
        )
    )
).reshape(-1, 1)


# --------------------------------------------------
# 5. Fit sigmoid calibration function
# --------------------------------------------------

print("\nFitting sigmoid calibration...")

sigmoid_calibrator = LogisticRegression(
    C=1e6,
    solver="lbfgs",
    max_iter=1000
)

sigmoid_calibrator.fit(
    calibration_logits,
    y_calibration
)

print("Sigmoid calibration completed!")


# --------------------------------------------------
# 6. Generate validation probabilities
# --------------------------------------------------

print("\nGenerating validation predictions...")

original_probabilities = (
    base_model.predict_proba(X_valid)[:, 1]
)

original_logits = np.log(
    np.clip(
        original_probabilities,
        epsilon,
        1 - epsilon
    ) /
    (
        1 - np.clip(
            original_probabilities,
            epsilon,
            1 - epsilon
        )
    )
).reshape(-1, 1)

calibrated_probabilities = (
    sigmoid_calibrator.predict_proba(
        original_logits
    )[:, 1]
)


# --------------------------------------------------
# 7. Evaluate both probability sets
# --------------------------------------------------

results = []

for name, probabilities in [
    ("Original XGBoost", original_probabilities),
    ("Controlled Sigmoid XGBoost", calibrated_probabilities)
]:

    results.append({
        "Model": name,
        "Brier Score": brier_score_loss(
            y_valid, probabilities
        ),
        "Log Loss": log_loss(
            y_valid,
            probabilities,
            labels=[0, 1]
        ),
        "PR-AUC": average_precision_score(
            y_valid, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_valid, probabilities
        )
    })

results_df = pd.DataFrame(results)

print("\n========== CONTROLLED CALIBRATION RESULTS ==========\n")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 8. Plot calibration curves
# --------------------------------------------------

plt.figure(figsize=(8, 6))

for name, probabilities in [
    ("Original XGBoost", original_probabilities),
    ("Controlled Sigmoid XGBoost", calibrated_probabilities)
]:

    # Use the same binning approach for both models
    from sklearn.calibration import calibration_curve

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
plt.title("Controlled XGBoost Calibration Comparison")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/controlled_calibration.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 9. Save model and calibration artifacts
# --------------------------------------------------

joblib.dump(
    base_model,
    "models/controlled_xgboost.pkl"
)

joblib.dump(
    sigmoid_calibrator,
    "models/controlled_sigmoid_calibrator.pkl"
)

results_df.to_csv(
    "reports/controlled_calibration_results.csv",
    index=False
)

print("\nSaved:")
print("models/controlled_xgboost.pkl")
print("models/controlled_sigmoid_calibrator.pkl")
print("reports/controlled_calibration_results.csv")
print("reports/figures/controlled_calibration.png")

print("\nCONTROLLED CALIBRATION EXPERIMENT COMPLETED!")
