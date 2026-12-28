
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# 1. Load model and validation data
model = joblib.load("models/final_xgboost.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

scaler = joblib.load("models/final_standard_scaler.pkl")

# 2. Generate fraud probabilities
print("Generating validation predictions...")

probabilities = model.predict_proba(X)[:, 1]

# 3. Recover original transaction amounts
amount_index = 1

amounts = (
    X["Amount"].to_numpy() * scaler.scale_[amount_index]
    + scaler.mean_[amount_index]
)

# 4. Define cost scenarios
false_block_costs = [25, 50, 100, 250, 500]

results = []

for false_block_cost in false_block_costs:

    parameters = CostParameters(
        fraud_loss_fraction=0.50,
        false_block_cost=false_block_cost,
        review_cost=10.0,
        review_detection_rate=0.90,
        review_false_decline_rate=0.02
    )

    decisions = []

    for probability, amount in zip(probabilities, amounts):

        result = make_decision(
            fraud_probability=float(probability),
            transaction_amount=float(amount),
            costs=parameters
        )

        decisions.append(result["decision"])

    # 5. Calculate action counts
    decisions = pd.Series(decisions)

    approve_count = int((decisions == "APPROVE").sum())
    review_count = int((decisions == "REVIEW").sum())
    block_count = int((decisions == "BLOCK").sum())

    # 6. Estimate realized cost using known validation labels
    # These are expected costs under the assumed review outcomes.
    total_cost = 0.0

    for actual_class, amount, action in zip(
        y_true, amounts, decisions
    ):

        if action == "APPROVE" and actual_class == 1:
            total_cost += amount * parameters.fraud_loss_fraction

        elif action == "BLOCK" and actual_class == 0:
            total_cost += parameters.false_block_cost

        elif action == "REVIEW":
            total_cost += parameters.review_cost

            if actual_class == 1:
                total_cost += (
                    amount
                    * parameters.fraud_loss_fraction
                    * (1 - parameters.review_detection_rate)
                )

            else:
                total_cost += (
                    parameters.false_block_cost
                    * parameters.review_false_decline_rate
                )

    results.append({
        "False Block Cost": false_block_cost,
        "Approve": approve_count,
        "Review": review_count,
        "Block": block_count,
        "Estimated Total Cost": round(total_cost, 2),
        "Average Cost Per Transaction": round(
            total_cost / len(df), 4
        )
    })


# 7. Display comparison
results_df = pd.DataFrame(results)

print("\n========== COST SENSITIVITY RESULTS ==========")
print(results_df.to_string(index=False))

# 8. Save results
results_df.to_csv(
    "reports/cost_sensitivity_results.csv",
    index=False
)

print("\nResults saved:")
print("reports/cost_sensitivity_results.csv")

print("\nCOST SENSITIVITY ANALYSIS COMPLETED!")
