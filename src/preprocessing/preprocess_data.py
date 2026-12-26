
import os
import joblib
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


# 1. Load original dataset
df = pd.read_csv("dataset/raw/creditcard.csv")

print("Original dataset shape:", df.shape)


# 2. Separate features and target
X = df.drop(columns=["Class"])
y = df["Class"]


# 3. Create groups for identical records
# Identical records will always stay in the same split.
groups = pd.util.hash_pandas_object(df, index=False)


# 4. Create an 80:20 stratified group split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()


# 5. Verify that duplicate groups do not cross splits
train_groups = set(groups.iloc[train_indices])
test_groups = set(groups.iloc[test_indices])

overlap = train_groups.intersection(test_groups)

if overlap:
    raise ValueError("Data leakage detected: duplicate groups overlap!")

print("\nNo duplicate groups shared between training and testing.")


# 6. Scale Time and Amount
# Fit the scaler only on training data.
scaler = StandardScaler()

columns_to_scale = ["Time", "Amount"]

X_train[columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)


# 7. Save processed datasets
os.makedirs("dataset/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

train_df = X_train.copy()
train_df["Class"] = y_train

test_df = X_test.copy()
test_df["Class"] = y_test

train_df.to_csv(
    "dataset/processed/train.csv",
    index=False
)

test_df.to_csv(
    "dataset/processed/test.csv",
    index=False
)

joblib.dump(
    scaler,
    "models/standard_scaler.pkl"
)


# 8. Display final results
print("\n========== PREPROCESSING SUMMARY ==========")

print("\nTraining dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining fraud percentage:",
      round(y_train.mean() * 100, 4), "%")

print("Testing fraud percentage:",
      round(y_test.mean() * 100, 4), "%")

print("\nSaved files:")
print("dataset/processed/train.csv")
print("dataset/processed/test.csv")
print("models/standard_scaler.pkl")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
