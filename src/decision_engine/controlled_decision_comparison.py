
import joblib
import numpy as np
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# --------------------------------------------------
# 1. Load controlled models and validation data
# --------------------------------------------------

print("Loading controlled XGBoost and calibrator...")

model = joblib.load(
    "models/controlled_xgboost.pkl"
)

calibrator = joblib.load(
    "models/controlled_sigmoid_calibrator.pkl"
)

scaler = joblib.load(
    "models/final_standard_scaler.pkl"
)

df = pd.read_csv(
    "dataset/processed/validation.csv"
)

X = df.drop(columns=["Class"])
y = df["Class"].to_numpy()

# Recover original transaction amounts
amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)


# --------------------------------------------------
# 2. Generate original and calibrated probabilities
# --------------------------------------------------

print("Generating predictions...")

original_probs = model.predict_proba(X)[:, 1]

epsilon = 1e-7

clipped_probs = np.clip(
    original_probs,
    epsilon,
    1 - epsilon
)

logits = np.log(
    clipped_probs / (1 - clipped_probs)
).reshape(-1, 1)

calibrated_probs = calibrator.predict_proba(
    logits
)[:, 1]

model_probabilities = {
    "Controlled Original": original_probs,
    "Controlled Calibrated": calibrated_probs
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
# 4. Evaluate a decision strategy
# --------------------------------------------------

def evaluate_strategy(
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
        y, amounts, decisions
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

        # Retrospective estimated cost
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

    fraud_total = int((y == 1).sum())
    legitimate_total = int((y == 0).sum())

    fraud_flagged = fraud_blocked + fraud_reviewed

    results.append({
        "Model": model_name,
        "False Block Cost": false_block_cost,
        "Fraud Blocked": fraud_blocked,
        "Fraud Reviewed": fraud_reviewed,
        "Fraud Approved": fraud_approved,
        "Legitimate Blocked": legitimate_blocked,
        "Legitimate Reviewed": legitimate_reviewed,
        "Fraud Flagged (%)": round(
            fraud_flagged / fraud_total * 100, 2
        ),
        "False Block Rate (%)": round(
            legitimate_blocked / legitimate_total * 100, 4
        ),
        "Estimated Total Cost": round(total_cost, 2)
    })


# --------------------------------------------------
# 5. Run controlled comparisons
# --------------------------------------------------

for false_block_cost in false_block_scenarios:

    print(
        f"\nEvaluating false-block cost: {false_block_cost}"
    )

    for model_name, probabilities in model_probabilities.items():

        evaluate_strategy(
            model_name,
            false_block_cost,
            probabilities
        )


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== CONTROLLED DECISION COMPARISON ==========\n")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. Compare estimated costs
# --------------------------------------------------

comparison = []

for false_block_cost in false_block_scenarios:

    scenario = results_df[
        results_df["False Block Cost"] == false_block_cost
    ]

    original_cost = scenario[
        scenario["Model"] == "Controlled Original"
    ]["Estimated Total Cost"].iloc[0]

    calibrated_cost = scenario[
        scenario["Model"] == "Controlled Calibrated"
    ]["Estimated Total Cost"].iloc[0]

    comparison.append({
        "False Block Cost": false_block_cost,
        "Original Cost": original_cost,
        "Calibrated Cost": calibrated_cost,
        "Cost Difference": round(
            calibrated_cost - original_cost, 2
        ),
        "Lower Cost Model": (
            "Controlled Calibrated"
            if calibrated_cost < original_cost
            else "Controlled Original"
            if original_cost < calibrated_cost
            else "Equal"
        )
    })

comparison_df = pd.DataFrame(comparison)

print("\n========== CONTROLLED COST COMPARISON ==========\n")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 8. Save reports
# --------------------------------------------------

results_df.to_csv(
    "reports/controlled_decision_comparison.csv",
    index=False
)

comparison_df.to_csv(
    "reports/controlled_decision_cost_comparison.csv",
    index=False
)

print("\nReports saved:")
print("reports/controlled_decision_comparison.csv")
print("reports/controlled_decision_cost_comparison.csv")

print("\nCONTROLLED DECISION COMPARISON COMPLETED!")
