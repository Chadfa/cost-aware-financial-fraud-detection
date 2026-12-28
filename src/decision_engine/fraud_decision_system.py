
import joblib
import pandas as pd

from cost_optimizer import CostParameters, make_decision


# 1. Load trained XGBoost model
model = joblib.load("models/final_xgboost.pkl")

# 2. Load validation dataset
validation_df = pd.read_csv(
    "dataset/processed/validation.csv"
)

# 3. Load final scaler
scaler = joblib.load(
    "models/final_standard_scaler.pkl"
)

# 4. Separate features and actual labels
X_validation = validation_df.drop(columns=["Class"])
y_validation = validation_df["Class"]

# 5. Predict fraud probabilities
print("Generating fraud probabilities...")

fraud_probabilities = model.predict_proba(
    X_validation
)[:, 1]

# 6. Recover original transaction amounts
# Scaler columns were ordered as Time, Amount.
amount_index = 1

original_amounts = (
    X_validation["Amount"].to_numpy()
    * scaler.scale_[amount_index]
    + scaler.mean_[amount_index]
)

# 7. Configure illustrative costs
cost_parameters = CostParameters(
    fraud_loss_fraction=0.50,
    false_block_cost=100.0,
    review_cost=10.0,
    review_detection_rate=0.90,
    review_false_decline_rate=0.02
)

# 8. Run decision engine on validation transactions
print("\n========== FRAUD DECISION SYSTEM ==========")

decision_results = []

for probability, amount in zip(
    fraud_probabilities,
    original_amounts
):
    result = make_decision(
        fraud_probability=float(probability),
        transaction_amount=float(amount),
        costs=cost_parameters
    )

    decision_results.append(result)

# 9. Display first 10 transaction decisions
print("\nFIRST 10 TRANSACTION DECISIONS")

for index, result in enumerate(decision_results[:10], start=1):

    print(f"\nTransaction {index}")
    print("Amount: ₹", round(result["transaction_amount"], 2))
    print(
        "Fraud probability:",
        f'{result["fraud_probability"]:.2%}'
    )
    print("Decision:", result["decision"])
    print(
        "Expected cost:",
        round(result["minimum_expected_cost"], 2)
    )

# 10. Summarize decisions
decision_summary = pd.Series(
    [result["decision"] for result in decision_results]
).value_counts()

print("\n========== DECISION SUMMARY ==========")

for action in ["APPROVE", "REVIEW", "BLOCK"]:
    print(
        f"{action}:",
        int(decision_summary.get(action, 0))
    )

print("\nTOTAL TRANSACTIONS:", len(decision_results))

print("\nFRAUD DECISION SYSTEM COMPLETED!")
