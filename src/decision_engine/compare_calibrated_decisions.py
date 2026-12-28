
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# --------------------------------------------------
# 1. Load models and validation data
# --------------------------------------------------

print("Loading original and calibrated models...")

original_model = joblib.load(
    "models/final_xgboost.pkl"
)

calibrated_model = joblib.load(
    "models/calibrated_xgboost.pkl"
)

scaler = joblib.load(
    "models/final_standard_scaler.pkl"
)

df = pd.read_csv(
    "dataset/processed/validation.csv"
)

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

# Recover original transaction amounts
amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)


# --------------------------------------------------
# 2. Generate probabilities
# --------------------------------------------------

print("Generating predictions...")

model_probabilities = {
    "Original XGBoost": (
        original_model.predict_proba(X)[:, 1]
    ),
    "Calibrated XGBoost": (
        calibrated_model.predict_proba(X)[:, 1]
    )
}


# --------------------------------------------------
# 3. Define cost assumptions
# --------------------------------------------------

false_block_scenarios = [25, 100, 500]

fraud_loss_fraction = 0.50
review_cost = 10.0
review_detection_rate = 0.90
review_false_decline_rate = 0.02

results = []


# --------------------------------------------------
# 4. Evaluate decisions
# --------------------------------------------------

def evaluate_decisions(
    model_name,
    false_block_cost,
    probabilities
):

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
        for probability, amount in zip(
            probabilities, amounts
        )
    ]

    fraud_blocked = 0
    fraud_reviewed = 0
    fraud_approved = 0

    legitimate_blocked = 0
    legitimate_reviewed = 0

    total_cost = 0.0

    for actual, amount, action in zip(
        y_true, amounts, decisions
    ):

        if actual == 1 and action == "BLOCK":
            fraud_blocked += 1

        elif actual == 1 and action == "REVIEW":
            fraud_reviewed += 1

        elif actual == 1 and action == "APPROVE":
            fraud_approved += 1

        elif actual == 0 and action == "BLOCK":
            legitimate_blocked += 1

        elif actual == 0 and action == "REVIEW":
            legitimate_reviewed += 1

        # Estimated retrospective cost
        if action == "APPROVE" and actual == 1:
            total_cost += (
                amount * fraud_loss_fraction
            )

        elif action == "BLOCK" and actual == 0:
            total_cost += false_block_cost

        elif action == "REVIEW":

            total_cost += review_cost

            if actual == 1:
                total_cost += (
                    amount
                    * fraud_loss_fraction
                    * (1 - review_detection_rate)
                )
            else:
                total_cost += (
                    false_block_cost
                    * review_false_decline_rate
                )

    total_fraud = int((y_true == 1).sum())
    total_legitimate = int((y_true == 0).sum())

    fraud_flagged = fraud_blocked + fraud_reviewed

    fraud_flagged_rate = (
        fraud_flagged / total_fraud * 100
    )

    false_block_rate = (
        legitimate_blocked / total_legitimate * 100
    )

    results.append({
        "Model": model_name,
        "False Block Cost": false_block_cost,
        "Fraud Blocked": fraud_blocked,
        "Fraud Reviewed": fraud_reviewed,
        "Fraud Approved": fraud_approved,
        "Legitimate Blocked": legitimate_blocked,
        "Legitimate Reviewed": legitimate_reviewed,
        "Fraud Flagged (%)": round(
            fraud_flagged_rate, 2
        ),
        "False Block Rate (%)": round(
            false_block_rate, 4
        ),
        "Estimated Total Cost": round(
            total_cost, 2
        )
    })


# --------------------------------------------------
# 5. Run all experiments
# --------------------------------------------------

for false_block_cost in false_block_scenarios:

    print(
        f"\nEvaluating cost scenario: {false_block_cost}"
    )

    for model_name, probabilities in model_probabilities.items():

        evaluate_decisions(
            model_name,
            false_block_cost,
            probabilities
        )


# --------------------------------------------------
# 6. Display comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== CALIBRATED DECISION COMPARISON ==========\n")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. Calculate cost difference
# --------------------------------------------------

comparison = []

for false_block_cost in false_block_scenarios:

    scenario = results_df[
        results_df["False Block Cost"] == false_block_cost
    ]

    original_cost = scenario[
        scenario["Model"] == "Original XGBoost"
    ]["Estimated Total Cost"].iloc[0]

    calibrated_cost = scenario[
        scenario["Model"] == "Calibrated XGBoost"
    ]["Estimated Total Cost"].iloc[0]

    comparison.append({
        "False Block Cost": false_block_cost,
        "Original Cost": original_cost,
        "Calibrated Cost": calibrated_cost,
        "Cost Difference": round(
            calibrated_cost - original_cost, 2
        ),
        "Lower Cost Model": (
            "Calibrated XGBoost"
            if calibrated_cost < original_cost
            else "Original XGBoost"
            if original_cost < calibrated_cost
            else "Equal"
        )
    })

comparison_df = pd.DataFrame(comparison)

print("\n========== COST COMPARISON ==========\n")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

results_df.to_csv(
    "reports/calibrated_decision_comparison.csv",
    index=False
)

comparison_df.to_csv(
    "reports/calibrated_decision_cost_comparison.csv",
    index=False
)

print("\nReports saved:")
print("reports/calibrated_decision_comparison.csv")
print("reports/calibrated_decision_cost_comparison.csv")

print("\nCALIBRATED DECISION COMPARISON COMPLETED!")
