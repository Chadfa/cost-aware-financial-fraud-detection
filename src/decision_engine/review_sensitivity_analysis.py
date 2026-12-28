
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# --------------------------------------------------
# 1. Load models and validation data
# --------------------------------------------------

print("Loading models and validation data...")

models = {
    "Original XGBoost": joblib.load(
        "models/final_xgboost.pkl"
    ),
    "Calibrated XGBoost": joblib.load(
        "models/calibrated_xgboost.pkl"
    )
}

scaler = joblib.load(
    "models/final_standard_scaler.pkl"
)

df = pd.read_csv(
    "dataset/processed/validation.csv"
)

X = df.drop(columns=["Class"])
y = df["Class"].to_numpy()

amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)

probabilities = {
    name: model.predict_proba(X)[:, 1]
    for name, model in models.items()
}


# --------------------------------------------------
# 2. Define sensitivity scenarios
# --------------------------------------------------

false_block_costs = [25, 100, 500]
review_detection_rates = [0.50, 0.70, 0.90, 0.99]

fraud_loss_fraction = 0.50
review_cost = 10.0
review_false_decline_rate = 0.02

results = []


# --------------------------------------------------
# 3. Evaluate each combination
# --------------------------------------------------

for detection_rate in review_detection_rates:

    for false_block_cost in false_block_costs:

        costs = CostParameters(
            fraud_loss_fraction=fraud_loss_fraction,
            false_block_cost=false_block_cost,
            review_cost=review_cost,
            review_detection_rate=detection_rate,
            review_false_decline_rate=review_false_decline_rate
        )

        for model_name, model_probs in probabilities.items():

            decisions = [
                make_decision(
                    float(p),
                    float(amount),
                    costs=costs
                )["decision"]
                for p, amount in zip(model_probs, amounts)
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
                            * (1 - detection_rate)
                        )
                    else:
                        total_cost += (
                            false_block_cost
                            * review_false_decline_rate
                        )

            fraud_flagged = (
                fraud_blocked + fraud_reviewed
            )

            results.append({
                "Review Detection Rate": detection_rate,
                "False Block Cost": false_block_cost,
                "Model": model_name,
                "Fraud Blocked": fraud_blocked,
                "Fraud Reviewed": fraud_reviewed,
                "Fraud Approved": fraud_approved,
                "Legitimate Blocked": legitimate_blocked,
                "Legitimate Reviewed": legitimate_reviewed,
                "Fraud Flagged (%)": round(
                    fraud_flagged / (y == 1).sum() * 100,
                    2
                ),
                "Estimated Total Cost": round(
                    total_cost, 2
                )
            })


# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== REVIEW DETECTION SENSITIVITY ==========\n")

print(results_df.to_string(index=False))


# --------------------------------------------------
# 5. Compare model costs
# --------------------------------------------------

comparison = []

for detection_rate in review_detection_rates:

    for false_block_cost in false_block_costs:

        scenario = results_df[
            (results_df["Review Detection Rate"] == detection_rate)
            & (results_df["False Block Cost"] == false_block_cost)
        ]

        original_cost = scenario[
            scenario["Model"] == "Original XGBoost"
        ]["Estimated Total Cost"].iloc[0]

        calibrated_cost = scenario[
            scenario["Model"] == "Calibrated XGBoost"
        ]["Estimated Total Cost"].iloc[0]

        comparison.append({
            "Review Detection Rate": detection_rate,
            "False Block Cost": false_block_cost,
            "Original Cost": original_cost,
            "Calibrated Cost": calibrated_cost,
            "Lower Cost Model": (
                "Calibrated XGBoost"
                if calibrated_cost < original_cost
                else "Original XGBoost"
                if original_cost < calibrated_cost
                else "Equal"
            )
        })

comparison_df = pd.DataFrame(comparison)

print("\n========== MODEL COST COMPARISON ==========\n")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------

results_df.to_csv(
    "reports/review_sensitivity_results.csv",
    index=False
)

comparison_df.to_csv(
    "reports/review_sensitivity_comparison.csv",
    index=False
)

print("\nReports saved:")
print("reports/review_sensitivity_results.csv")
print("reports/review_sensitivity_comparison.csv")

print("\nREVIEW SENSITIVITY ANALYSIS COMPLETED!")
