
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. Load original dataset
print("Loading dataset...")

df = pd.read_csv("dataset/raw/creditcard.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

print("Original dataset shape:", df.shape)


# 2. Create groups for identical records
print("\nIdentifying duplicate groups...")

groups = pd.util.hash_pandas_object(df, index=False)

# Create one record per unique group.
# Identical rows have the same Class label.
group_table = pd.DataFrame({
    "group": groups,
    "Class": y
}).drop_duplicates(subset="group")

group_ids = group_table["group"].to_numpy()
group_labels = group_table["Class"].to_numpy()


# 3. First split: 70% training, 30% temporary
print("\nCreating training and temporary splits...")

train_groups, temporary_groups = train_test_split(
    group_ids,
    test_size=0.30,
    random_state=42,
    stratify=group_labels
)


# 4. Second split: 15% validation, 15% testing
temporary_labels = (
    group_table
    .set_index("group")
    .loc[temporary_groups, "Class"]
    .to_numpy()
)

validation_groups, test_groups = train_test_split(
    temporary_groups,
    test_size=0.50,
    random_state=42,
    stratify=temporary_labels
)


# 5. Assign complete groups to each dataset
print("\nAssigning transactions to datasets...")

train_mask = groups.isin(train_groups)
val_mask = groups.isin(validation_groups)
test_mask = groups.isin(test_groups)

train_indices = train_mask.to_numpy().nonzero()[0]
val_indices = val_mask.to_numpy().nonzero()[0]
test_indices = test_mask.to_numpy().nonzero()[0]

X_train = X.iloc[train_indices].copy()
y_train = y.iloc[train_indices].copy()

X_val = X.iloc[val_indices].copy()
y_val = y.iloc[val_indices].copy()

X_test = X.iloc[test_indices].copy()
y_test = y.iloc[test_indices].copy()


# 6. Verify no duplicate groups overlap
train_group_set = set(groups.iloc[train_indices])
val_group_set = set(groups.iloc[val_indices])
test_group_set = set(groups.iloc[test_indices])

assert train_group_set.isdisjoint(val_group_set)
assert train_group_set.isdisjoint(test_group_set)
assert val_group_set.isdisjoint(test_group_set)

print("\nDuplicate group leakage check: PASSED")


# 7. Scale Time and Amount
print("\nScaling features...")

columns_to_scale = ["Time", "Amount"]

scaler = StandardScaler()

X_train[columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

X_val[columns_to_scale] = scaler.transform(
    X_val[columns_to_scale]
)

X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)


# 8. Save datasets
os.makedirs("dataset/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

train_df = X_train.copy()
train_df["Class"] = y_train

val_df = X_val.copy()
val_df["Class"] = y_val

test_df = X_test.copy()
test_df["Class"] = y_test

train_df.to_csv(
    "dataset/processed/final_train.csv",
    index=False
)

val_df.to_csv(
    "dataset/processed/validation.csv",
    index=False
)

test_df.to_csv(
    "dataset/processed/final_test.csv",
    index=False
)

joblib.dump(
    scaler,
    "models/final_standard_scaler.pkl"
)


# 9. Print final summary
print("\n========== FINAL DATASET SPLIT ==========")

for name, dataset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Final Testing", test_df)
]:
    fraud_count = int(dataset["Class"].sum())
    total = len(dataset)

    print(f"\n{name} dataset:")
    print("Transactions:", total)
    print("Legitimate:", total - fraud_count)
    print("Fraudulent:", fraud_count)
    print(
        "Fraud percentage:",
        round(fraud_count / total * 100, 4),
        "%"
    )

print("\nSaved files:")
print("dataset/processed/final_train.csv")
print("dataset/processed/validation.csv")
print("dataset/processed/final_test.csv")
print("models/final_standard_scaler.pkl")

print("\nFINAL DATASET SPLIT COMPLETED!")
