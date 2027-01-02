
import os
import sys
import joblib
import pandas as pd

# Allow importing the existing decision engine.
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(
    0,
    os.path.join(PROJECT_ROOT, "src", "decision_engine")
)

from cost_optimizer import CostParameters, make_decision


print("Loading final test data and trained XGBoost model...")

model = joblib.load("models/final_xgboost.pkl")
scaler = joblib.load("models/final_standard_scaler.pkl")

df = pd.read_csv("dataset/processed/final_test.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

# Predict fraud probabilities using the frozen model.
probabilities = model.predict_proba(X)[:, 1]

# Recover original transaction amounts.
amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)

print("Test transactions:", len(df))
print("Fraudulent transactions:", int((y_true == 1).sum()))
print("Legitimate transactions:", int((y_true == 0).sum()))

# Previously defined illustrative cost scenarios.
false_block_scenarios = [25, 50, 100, 250, 500]

fraud_loss_fraction = 0.50
review_cost = 10.0
review_detection_rate = 0.90
review_false_decline_rate = 0.02

summary_rows = []
detail_rows = []


def evaluate_strategy(strategy_name, decisions, false_block_cost):

    fraud_blocked = 0
    fraud_reviewed = 0
    fraud_approved = 0

    legitimate_blocked = 0
    legitimate_reviewed = 0
    legitimate_approved = 0

    estimated_total_cost = 0.0

    for actual, amount, probability, action in zip(
        y_true, amounts, probabilities, decisions
    ):

        if actual == 1:

            if action == "BLOCK":
                fraud_blocked += 1
                estimated_total_cost += 0.0

            elif action == "REVIEW":
                fraud_reviewed += 1
                estimated_total_cost += (
                    review_cost
                    + amount
                    * fraud_loss_fraction
                    * (1 - review_detection_rate)
                )

            else:
                fraud_approved += 1
                estimated_total_cost += (
                    amount * fraud_loss_fraction
                )

        else:

            if action == "BLOCK":
                legitimate_blocked += 1
                estimated_total_cost += false_block_cost

            elif action == "REVIEW":
                legitimate_reviewed += 1
                estimated_total_cost += (
                    review_cost
                    + false_block_cost
                    * review_false_decline_rate
                )

            else:
                legitimate_approved += 1

        detail_rows.append({
            "False Block Cost": false_block_cost,
            "Strategy": strategy_name,
            "Actual Class": int(actual),
            "Fraud Probability": float(probability),
            "Transaction Amount": float(amount),
            "Recommended Action": action
        })

    total_fraud = int((y_true == 1).sum())
    total_legitimate = int((y_true == 0).sum())

    fraud_flagged = fraud_blocked + fraud_reviewed

    estimated_fraud_intercepted = (
        fraud_blocked
        + fraud_reviewed * review_detection_rate
    )

    estimated_fraud_escaping = (
        fraud_approved
        + fraud_reviewed * (1 - review_detection_rate)
    )

    estimated_legitimate_false_declines = (
        legitimate_blocked
        + legitimate_reviewed * review_false_decline_rate
    )

    return {
        "False Block Cost": false_block_cost,
        "Strategy": strategy_name,
        "Fraud Blocked": fraud_blocked,
        "Fraud Reviewed": fraud_reviewed,
        "Fraud Approved": fraud_approved,
        "Legitimate Blocked": legitimate_blocked,
        "Legitimate Reviewed": legitimate_reviewed,
        "Legitimate Approved": legitimate_approved,
        "Fraud Flagged (%)": round(
            fraud_flagged / total_fraud * 100, 2
        ),
        "Estimated Fraud Intercepted (%)": round(
            estimated_fraud_intercepted / total_fraud * 100, 2
        ),
        "Estimated Fraud Escaping": round(
            estimated_fraud_escaping, 2
        ),
        "Estimated Legitimate False Declines": round(
            estimated_legitimate_false_declines, 2
        ),
        "Estimated Total Cost": round(
            estimated_total_cost, 2
        ),
        "Average Estimated Cost": round(
            estimated_total_cost / len(y_true), 6
        )
    }


for false_block_cost in false_block_scenarios:

    print(
        f"\nEvaluating false-block cost: {false_block_cost}"
    )

    # Strategy 1: Standard XGBoost at fixed threshold 0.5.
    standard_decisions = [
        "BLOCK" if probability >= 0.5 else "APPROVE"
        for probability in probabilities
    ]

    summary_rows.append(
        evaluate_strategy(
            "Standard XGBoost",
            standard_decisions,
            false_block_cost
        )
    )

    # Strategy 2: Existing cost-aware decision engine.
    parameters = CostParameters(
        fraud_loss_fraction=fraud_loss_fraction,
        false_block_cost=false_block_cost,
        review_cost=review_cost,
        review_detection_rate=review_detection_rate,
        review_false_decline_rate=review_false_decline_rate
    )

    cost_aware_decisions = [
        make_decision(
            float(probability),
            float(amount),
            costs=parameters
        )["decision"]
        for probability, amount in zip(
            probabilities, amounts
        )
    ]

    summary_rows.append(
        evaluate_strategy(
            "Cost-Aware",
            cost_aware_decisions,
            false_block_cost
        )
    )


# Build result tables.
summary_df = pd.DataFrame(summary_rows)
details_df = pd.DataFrame(detail_rows)

# Compare estimated costs.
comparison_rows = []

for scenario in false_block_scenarios:

    scenario_df = summary_df[
        summary_df["False Block Cost"] == scenario
    ]

    standard_cost = scenario_df.loc[
        scenario_df["Strategy"] == "Standard XGBoost",
        "Estimated Total Cost"
    ].iloc[0]

    cost_aware_cost = scenario_df.loc[
        scenario_df["Strategy"] == "Cost-Aware",
        "Estimated Total Cost"
    ].iloc[0]

    comparison_rows.append({
        "False Block Cost": scenario,
        "Standard XGBoost Cost": standard_cost,
        "Cost-Aware Cost": cost_aware_cost,
        "Estimated Cost Difference": round(
            standard_cost - cost_aware_cost, 2
        ),
        "Lower Estimated Cost": (
            "Cost-Aware"
            if cost_aware_cost < standard_cost
            else "Standard XGBoost"
            if standard_cost < cost_aware_cost
            else "Equal"
        )
    })

comparison_df = pd.DataFrame(comparison_rows)

# Save results.
os.makedirs("reports", exist_ok=True)

summary_df.to_csv(
    "reports/final_decision_system_summary.csv",
    index=False
)

details_df.to_csv(
    "reports/final_decision_system_details.csv",
    index=False
)

comparison_df.to_csv(
    "reports/final_decision_system_cost_comparison.csv",
    index=False
)

print("\n========== FINAL DECISION SYSTEM SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\n========== ESTIMATED COST COMPARISON ==========")
print(comparison_df.to_string(index=False))

print("\nReports saved:")
print("reports/final_decision_system_summary.csv")
print("reports/final_decision_system_details.csv")
print("reports/final_decision_system_cost_comparison.csv")

print(
    "\nNOTE: Costs and review outcomes are based on "
    "illustrative assumptions, not measured bank expenses."
)

print("\nFINAL DECISION SYSTEM EVALUATION COMPLETED!")
