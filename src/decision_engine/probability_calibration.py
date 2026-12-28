
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve


# --------------------------------------------------
# 1. Load model and validation data
# --------------------------------------------------

print("Loading XGBoost model and validation data...")

model = joblib.load("models/final_xgboost.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

print("Generating fraud probabilities...")

probabilities = model.predict_proba(X)[:, 1]


# --------------------------------------------------
# 2. Calculate calibration metrics
# --------------------------------------------------

brier = brier_score_loss(y_true, probabilities)

loss = log_loss(
    y_true,
    probabilities,
    labels=[0, 1]
)

# Baseline: always predict the fraud prevalence
fraud_prevalence = y_true.mean()

baseline_probabilities = np.full(
    len(y_true),
    fraud_prevalence
)

baseline_brier = brier_score_loss(
    y_true,
    baseline_probabilities
)

baseline_log_loss = log_loss(
    y_true,
    baseline_probabilities,
    labels=[0, 1]
)

print("\n========== PROBABILITY CALIBRATION ==========")

print(f"Validation fraud prevalence: {fraud_prevalence:.6f}")
print(f"XGBoost Brier Score:         {brier:.6f}")
print(f"Baseline Brier Score:        {baseline_brier:.6f}")
print(f"XGBoost Log Loss:            {loss:.6f}")
print(f"Baseline Log Loss:           {baseline_log_loss:.6f}")


# --------------------------------------------------
# 3. Generate calibration curve
# --------------------------------------------------

fraction_positive, mean_predicted = calibration_curve(
    y_true,
    probabilities,
    n_bins=10,
    strategy="quantile"
)

calibration_df = pd.DataFrame({
    "Mean Predicted Probability": mean_predicted,
    "Actual Fraud Frequency": fraction_positive
})

# Approximate Expected Calibration Error (ECE)
# Weighted by the number of transactions in each bin.
bin_edges = np.percentile(
    probabilities,
    np.linspace(0, 100, 11)
)

bin_edges = np.unique(bin_edges)

ece = 0.0

for i in range(len(bin_edges) - 1):

    lower = bin_edges[i]
    upper = bin_edges[i + 1]

    if i == len(bin_edges) - 2:
        mask = (
            (probabilities >= lower)
            & (probabilities <= upper)
        )
    else:
        mask = (
            (probabilities >= lower)
            & (probabilities < upper)
        )

    if mask.sum() == 0:
        continue

    average_prediction = probabilities[mask].mean()
    actual_frequency = y_true[mask].mean()

    ece += (
        mask.sum() / len(y_true)
    ) * abs(average_prediction - actual_frequency)

print(f"Approximate ECE:             {ece:.6f}")


# --------------------------------------------------
# 4. Plot calibration curve
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="XGBoost"
)

plt.xlabel("Mean Predicted Fraud Probability")
plt.ylabel("Actual Fraud Frequency")
plt.title("XGBoost Probability Calibration Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/xgboost_calibration_curve.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 5. Save calibration results
# --------------------------------------------------

calibration_df.to_csv(
    "reports/xgboost_calibration_results.csv",
    index=False
)

metrics_df = pd.DataFrame([{
    "Fraud Prevalence": fraud_prevalence,
    "XGBoost Brier Score": brier,
    "Baseline Brier Score": baseline_brier,
    "XGBoost Log Loss": loss,
    "Baseline Log Loss": baseline_log_loss,
    "Approximate ECE": ece
}])

metrics_df.to_csv(
    "reports/xgboost_calibration_metrics.csv",
    index=False
)

print("\nReports saved:")
print("reports/xgboost_calibration_results.csv")
print("reports/xgboost_calibration_metrics.csv")
print("reports/figures/xgboost_calibration_curve.png")

print("\nPROBABILITY CALIBRATION ANALYSIS COMPLETED!")
