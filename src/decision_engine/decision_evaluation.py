
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# --------------------------------------------------
# 1. Load validation data and trained model
# --------------------------------------------------

print("Loading model and validation dataset...")

model = joblib.load("models/final_xgboost.pkl")
scaler = joblib.load("models/final_standard_scaler.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

print("Generating fraud predictions...")

probabilities = model.predict_proba(X)[:, 1]

# Recover original transaction amounts
amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)


# --------------------------------------------------
# 2. Define cost scenarios
# --------------------------------------------------

false_block_costs = [25, 50, 100, 250, 500]

results = []
detailed_results = []

fraud_loss_fraction = 0.50
review_cost = 10.0
review_detection_rate = 0.90
review_false_decline_rate = 0.02


# --------------------------------------------------
# 3. Evaluate each scenario
# --------------------------------------------------

for false_block_cost in false_block_costs:

    costs = CostParameters(
        fraud_loss_fraction=fraud_loss_fraction,
        false_block_cost=false_block_cost,
        review_cost=review_cost,
        review_detection_rate=review_detection_rate,
        review_false_decline_rate=review_false_decline_rate
    )

    decisions = [
        make_decision(
            float(probability),
            float(amount),
            costs=costs
        )["decision"]
        for probability, amount in zip(probabilities, amounts)
    ]

    # Count actual fraud and legitimate transactions by action
    fraud_approved = sum(
        (y == 1 and action == "APPROVE")
        for y, action in zip(y_true, decisions)
    )

    fraud_reviewed = sum(
        (y == 1 and action == "REVIEW")
        for y, action in zip(y_true, decisions)
    )

    fraud_blocked = sum(
        (y == 1 and action == "BLOCK")
        for y, action in zip(y_true, decisions)
    )

    legitimate_approved = sum(
        (y == 0 and action == "APPROVE")
        for y, action in zip(y_true, decisions)
    )

    legitimate_reviewed = sum(
        (y == 0 and action == "REVIEW")
        for y, action in zip(y_true, decisions)
    )

    legitimate_blocked = sum(
        (y == 0 and action == "BLOCK")
        for y, action in zip(y_true, decisions)
    )

    total_fraud = int((y_true == 1).sum())
    total_legitimate = int((y_true == 0).sum())

    # Percentage of actual fraud caught or flagged
    fraud_flagged = fraud_reviewed + fraud_blocked

    fraud_detection_rate = (
        fraud_flagged / total_fraud * 100
        if total_fraud else 0
    )

    # Percentage of legitimate transactions incorrectly blocked
    false_block_rate = (
        legitimate_blocked / total_legitimate * 100
        if total_legitimate else 0
    )

    results.append({
        "False Block Cost": false_block_cost,
        "Fraud Approved": fraud_approved,
        "Fraud Reviewed": fraud_reviewed,
        "Fraud Blocked": fraud_blocked,
        "Legitimate Approved": legitimate_approved,
        "Legitimate Reviewed": legitimate_reviewed,
        "Legitimate Blocked": legitimate_blocked,
        "Fraud Flagged (%)": round(fraud_detection_rate, 2),
        "Legitimate False Block (%)": round(false_block_rate, 4)
    })

    # Save transaction-level decisions for detailed analysis
    for actual, probability, amount, action in zip(
        y_true, probabilities, amounts, decisions
    ):
        detailed_results.append({
            "False Block Cost": false_block_cost,
            "Actual Class": int(actual),
            "Fraud Probability": float(probability),
            "Transaction Amount": float(amount),
            "Recommended Action": action
        })


# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== DECISION EVALUATION RESULTS ==========\n")
print(results_df.to_string(index=False))

print("\n========== INTERPRETATION ==========")

print(
    "\nFraud Approved = Actual fraudulent transactions "
    "that the system recommended approving."
)

print(
    "Fraud Reviewed = Actual fraudulent transactions "
    "that the system sent for review."
)

print(
    "Fraud Blocked = Actual fraudulent transactions "
    "that the system recommended blocking."
)

print(
    "Legitimate Blocked = Legitimate transactions "
    "that the system incorrectly recommended blocking."
)


# --------------------------------------------------
# 5. Save reports
# --------------------------------------------------

results_df.to_csv(
    "reports/decision_evaluation_results.csv",
    index=False
)

detailed_df = pd.DataFrame(detailed_results)

detailed_df.to_csv(
    "reports/decision_evaluation_details.csv",
    index=False
)

print("\nReports saved:")
print("reports/decision_evaluation_results.csv")
print("reports/decision_evaluation_details.csv")

print("\nDECISION EVALUATION COMPLETED!")
