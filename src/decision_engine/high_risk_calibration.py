
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load model and validation data
model = joblib.load("models/final_xgboost.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y = df["Class"].to_numpy()

probabilities = model.predict_proba(X)[:, 1]

# Define fixed probability ranges
bins = [
    0,
    0.00001,
    0.00005,
    0.0001,
    0.0005,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.5,
    1.000001
]

labels = [
    "0 - 0.00001",
    "0.00001 - 0.00005",
    "0.00005 - 0.0001",
    "0.0001 - 0.0005",
    "0.0005 - 0.001",
    "0.001 - 0.005",
    "0.005 - 0.01",
    "0.01 - 0.05",
    "0.05 - 0.1",
    "0.1 - 0.5",
    "0.5 - 1.0"
]

diagnostics = pd.DataFrame({
    "Probability": probabilities,
    "Actual": y
})

diagnostics["Risk Group"] = pd.cut(
    diagnostics["Probability"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Calculate calibration statistics
results = diagnostics.groupby(
    "Risk Group",
    observed=False
).agg(
    Transactions=("Actual", "size"),
    Actual_Fraud=("Actual", "sum"),
    Mean_Predicted_Probability=("Probability", "mean"),
    Actual_Fraud_Rate=("Actual", "mean")
).reset_index()

results["Mean_Predicted_Percent"] = (
    results["Mean_Predicted_Probability"] * 100
)

results["Actual_Fraud_Percent"] = (
    results["Actual_Fraud_Rate"] * 100
)

print("\n========== HIGH-RISK CALIBRATION ==========\n")

print(
    results[
        [
            "Risk Group",
            "Transactions",
            "Actual_Fraud",
            "Mean_Predicted_Percent",
            "Actual_Fraud_Percent"
        ]
    ].to_string(index=False)
)

# Save report
results.to_csv(
    "reports/high_risk_calibration.csv",
    index=False
)

# Plot bins containing transactions
nonempty = results[results["Transactions"] > 0]

plt.figure(figsize=(9, 6))

plt.plot(
    nonempty["Mean_Predicted_Percent"],
    nonempty["Actual_Fraud_Percent"],
    marker="o",
    label="XGBoost"
)

plt.plot(
    [0, 100],
    [0, 100],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Fraud Probability (%)")
plt.ylabel("Actual Fraud Frequency (%)")
plt.title("High-Risk Probability Calibration")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/high_risk_calibration.png",
    dpi=300
)

plt.show()

print("\nSaved:")
print("reports/high_risk_calibration.csv")
print("reports/figures/high_risk_calibration.png")

print("\nHIGH-RISK CALIBRATION COMPLETED!")
