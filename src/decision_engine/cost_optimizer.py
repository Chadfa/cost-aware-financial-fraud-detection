
from dataclasses import dataclass


@dataclass
class CostParameters:
    """
    Illustrative cost assumptions.

    These are configurable research assumptions, not
    measured costs from a real bank.
    """

    fraud_loss_fraction: float = 0.50
    false_block_cost: float = 100.0
    review_cost: float = 10.0
    review_detection_rate: float = 0.90
    review_false_decline_rate: float = 0.02


def calculate_expected_costs(
    fraud_probability: float,
    transaction_amount: float,
    costs: CostParameters
):
    """
    Calculate the expected cost of Approve, Block and Review.
    """

    if not 0 <= fraud_probability <= 1:
        raise ValueError("Fraud probability must be between 0 and 1.")

    if transaction_amount < 0:
        raise ValueError("Transaction amount cannot be negative.")

    if not 0 <= costs.fraud_loss_fraction <= 1:
        raise ValueError("Fraud loss fraction must be between 0 and 1.")

    if not 0 <= costs.review_detection_rate <= 1:
        raise ValueError("Review detection rate must be between 0 and 1.")

    if not 0 <= costs.review_false_decline_rate <= 1:
        raise ValueError("Review false decline rate must be between 0 and 1.")

    legitimate_probability = 1 - fraud_probability

    # Option 1: Approve the transaction
    approve_cost = (
        fraud_probability
        * transaction_amount
        * costs.fraud_loss_fraction
    )

    # Option 2: Block the transaction
    block_cost = (
        legitimate_probability
        * costs.false_block_cost
    )

    # Option 3: Send the transaction for review
    remaining_fraud_risk = (
        fraud_probability
        * (1 - costs.review_detection_rate)
        * transaction_amount
        * costs.fraud_loss_fraction
    )

    legitimate_review_impact = (
        legitimate_probability
        * costs.review_false_decline_rate
        * costs.false_block_cost
    )

    review_cost = (
        costs.review_cost
        + remaining_fraud_risk
        + legitimate_review_impact
    )

    return {
        "APPROVE": approve_cost,
        "BLOCK": block_cost,
        "REVIEW": review_cost
    }


def make_decision(
    fraud_probability: float,
    transaction_amount: float,
    costs: CostParameters = None
):
    """
    Choose the action with the lowest expected cost.
    """

    if costs is None:
        costs = CostParameters()

    expected_costs = calculate_expected_costs(
        fraud_probability,
        transaction_amount,
        costs
    )

    recommended_action = min(
        expected_costs,
        key=expected_costs.get
    )

    return {
        "fraud_probability": fraud_probability,
        "transaction_amount": transaction_amount,
        "decision": recommended_action,
        "expected_costs": expected_costs,
        "minimum_expected_cost": expected_costs[recommended_action]
    }


# Test the decision engine independently
if __name__ == "__main__":

    sample_transactions = [
        {"probability": 0.02, "amount": 1000},
        {"probability": 0.45, "amount": 5000},
        {"probability": 0.80, "amount": 10000},
    ]

    parameters = CostParameters()

    print("========== COST-AWARE DECISION ENGINE ==========")

    for transaction in sample_transactions:

        result = make_decision(
            fraud_probability=transaction["probability"],
            transaction_amount=transaction["amount"],
            costs=parameters
        )

        print("\nTransaction amount:", transaction["amount"])
        print(
            "Fraud probability:",
            f'{result["fraud_probability"]:.2%}'
        )
        print("Expected costs:")

        for action, cost in result["expected_costs"].items():
            print(f"  {action}: {cost:.2f} cost units")

        print("Recommended decision:", result["decision"])
        print(
            "Minimum expected cost:",
            round(result["minimum_expected_cost"], 2)
        )

    print("\nDECISION ENGINE TEST COMPLETED!")
