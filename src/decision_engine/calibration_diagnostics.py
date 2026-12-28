
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss


# Load validation data and model
model = joblib.load("models/final_xgboost.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y = df["Class"].to_numpy()

probabilities = model.predict_proba(X)[:, 1]


# 1. Probability distribution
print("\n========== PROBABILITY DISTRIBUTION ==========")

print(f"Minimum probability: {probabilities.min():.8f}")
print(f"Maximum probability: {probabilities.max():.8f}")
print(f"Mean probability:    {probabilities.mean():.8f}")
print(f"Unique probabilities: {len(np.unique(probabilities))}")

print("\nProbability percentiles:")

for percentile in [0, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 100]:
    value = np.percentile(probabilities, percentile)
    print(f"{percentile:5.1f}%: {value:.8f}")


# 2. Compare probabilities by actual class
print("\n========== CLASS-WISE PROBABILITIES ==========")

print(
    f"Legitimate mean probability: "
    f"{probabilities[y == 0].mean():.8f}"
)

print(
    f"Fraud mean probability:      "
    f"{probabilities[y == 1].mean():.8f}"
)


# 3. Create probability groups
diagnostics = pd.DataFrame({
    "Probability": probabilities,
    "Actual": y
})

diagnostics["Probability Group"] = pd.qcut(
    diagnostics["Probability"],
    q=10,
    duplicates="drop"
)

calibration_table = diagnostics.groupby(
    "Probability Group",
    observed=True
).agg(
    Transactions=("Actual", "size"),
    Actual_Fraud=("Actual", "sum"),
    Mean_Predicted_Probability=("Probability", "mean"),
    Actual_Fraud_Rate=("Actual", "mean")
).reset_index()

print("\n========== CALIBRATION GROUP ANALYSIS ==========")

print(calibration_table.to_string(index=False))

calibration_table.to_csv(
    "reports/calibration_diagnostics.csv",
    index=False
)

print("\nBrier Score:", round(
    brier_score_loss(y, probabilities), 6
))

print("\nSaved: reports/calibration_diagnostics.csv")
print("\nCALIBRATION DIAGNOSTICS COMPLETED!")
