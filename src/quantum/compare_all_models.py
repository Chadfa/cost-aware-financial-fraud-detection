
import pandas as pd
import os

os.makedirs("reports/figures", exist_ok=True)

# Load classical results
classical = pd.read_csv(
    "reports/classical_baseline_results.csv"
)

# Load QML threshold results
qml = pd.read_csv(
    "reports/qml_threshold_analysis.csv"
)

# Add QML model identity
qml["Model"] = "Hybrid Quantum-Classical"

# Add QML metrics from the completed validation experiment
qml["PR_AUC"] = 0.374204
qml["ROC_AUC"] = 0.955565
qml["Training_Time_Seconds"] = 259.62

# Keep common comparison fields
columns = [
    "Model",
    "Threshold",
    "Precision",
    "Recall",
    "F1",
    "PR_AUC",
    "ROC_AUC",
    "False_Positives",
    "True_Positives",
    "False_Negatives",
    "Training_Time_Seconds"
]

combined = pd.concat(
    [
        classical[columns],
        qml[columns]
    ],
    ignore_index=True
)

combined = combined.sort_values(
    by=["Threshold", "F1"],
    ascending=[True, False]
)

combined.to_csv(
    "reports/three_model_comparison.csv",
    index=False
)

print("\nTHREE-MODEL COMPARISON")
print("======================")

print(
    combined[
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

print("\nSaved: reports/three_model_comparison.csv")
