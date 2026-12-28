
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# --------------------------------------------------
# 1. Load model and validation dataset
# --------------------------------------------------

print("Loading XGBoost model and validation data...")

model = joblib.load("models/final_xgboost.pkl")
scaler = joblib.load("models/final_standard_scaler.pkl")

df = pd.read_csv("dataset/processed/validation.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"].to_numpy()

print("Generating predictions...")

probabilities = model.predict_proba(X)[:, 1]

# Recover original transaction amounts
amounts = (
    X["Amount"].to_numpy() * scaler.scale_[1]
    + scaler.mean_[1]
)


# --------------------------------------------------
# 2. Common cost assumptions
# --------------------------------------------------

false_block_scenarios = [25, 100, 500]

fraud_loss_fraction = 0.50
review_cost = 10.0
review_detection_rate = 0.90
review_false_decline_rate = 0.02

all_results = []


# --------------------------------------------------
# 3. Function to calculate strategy cost
# --------------------------------------------------

def evaluate_strategy(strategy_name, decisions, false_block_cost):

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

        # Calculate estimated cost using actual labels
        if action == "APPROVE" and actual == 1:
            total_cost += amount * fraud_loss_fraction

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

    fraud_detection_rate = (
        fraud_flagged / total_fraud * 100
    )

    false_block_rate = (
        legitimate_blocked / total_legitimate * 100
    )

    return {
        "Strategy": strategy_name,
        "Fraud Blocked": fraud_blocked,
        "Fraud Reviewed": fraud_reviewed,
        "Fraud Approved": fraud_approved,
        "Legitimate Blocked": legitimate_blocked,
        "Legitimate Reviewed": legitimate_reviewed,
        "Fraud Flagged (%)": round(fraud_detection_rate, 2),
        "False Block Rate (%)": round(false_block_rate, 4),
        "Estimated Total Cost": round(total_cost, 2)
    }


# --------------------------------------------------
# 4. Compare both strategies under each cost scenario
# --------------------------------------------------

for false_block_cost in false_block_scenarios:

    print(
        f"\nEvaluating false-block cost: {false_block_cost}"
    )

    # Standard XGBoost: fixed probability threshold
    standard_decisions = [
        "BLOCK" if probability >= 0.5 else "APPROVE"
        for probability in probabilities
    ]

    standard_result = evaluate_strategy(
        "Standard XGBoost",
        standard_decisions,
        false_block_cost
    )

    all_results.append({
        "False Block Cost": false_block_cost,
        **standard_result
    })

    # Cost-aware strategy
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
        for probability, amount in zip(probabilities, amounts)
    ]

    cost_aware_result = evaluate_strategy(
        "Cost-Aware",
        cost_aware_decisions,
        false_block_cost
    )

    all_results.append({
        "False Block Cost": false_block_cost,
        **cost_aware_result
    })


# --------------------------------------------------
# 5. Display detailed comparison
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

print("\n========== FAIR STRATEGY COMPARISON ==========\n")

print(results_df.to_string(index=False))


# --------------------------------------------------
# 6. Calculate cost savings
# --------------------------------------------------

comparison_rows = []

for false_block_cost in false_block_scenarios:

    scenario = results_df[
        results_df["False Block Cost"] == false_block_cost
    ]

    standard_cost = scenario[
        scenario["Strategy"] == "Standard XGBoost"
    ]["Estimated Total Cost"].iloc[0]

    cost_aware_cost = scenario[
        scenario["Strategy"] == "Cost-Aware"
    ]["Estimated Total Cost"].iloc[0]

    savings = standard_cost - cost_aware_cost

    comparison_rows.append({
        "False Block Cost": false_block_cost,
        "Standard XGBoost Cost": standard_cost,
        "Cost-Aware Cost": cost_aware_cost,
        "Cost-Aware Savings": round(savings, 2),
        "Better Strategy": (
            "Cost-Aware" if savings > 0
            else "Standard XGBoost" if savings < 0
            else "Equal"
        )
    })

comparison_df = pd.DataFrame(comparison_rows)

print("\n========== COST SAVINGS ANALYSIS ==========\n")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 7. Save reports
# --------------------------------------------------

results_df.to_csv(
    "reports/fair_strategy_comparison.csv",
    index=False
)

comparison_df.to_csv(
    "reports/fair_cost_savings.csv",
    index=False
)

print("\nReports saved:")
print("reports/fair_strategy_comparison.csv")
print("reports/fair_cost_savings.csv")

print("\nFAIR STRATEGY COMPARISON COMPLETED!")
