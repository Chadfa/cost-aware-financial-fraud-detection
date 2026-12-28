
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

FEATURES = ["V17", "V14", "V10", "V12"]

TRAIN_PATH = "dataset/processed/final_train.csv"
VALIDATION_PATH = "dataset/processed/validation.csv"

OUTPUT_DIR = "dataset/processed"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def encode_features(data, scaler):
    values = scaler.transform(data[FEATURES])
    return np.pi * np.tanh(values / 3.0)


# Load the original training and validation datasets
train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)

# Separate fraud and legitimate transactions
fraud = train[train["Class"] == 1]

legitimate = train[train["Class"] == 0].sample(
    n=len(fraud) * 10,
    random_state=RANDOM_STATE
)

# Create the 1:10 training sample
qml_train = pd.concat([fraud, legitimate]).sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Fit scaler ONLY on the QML training sample
scaler = StandardScaler()
scaler.fit(qml_train[FEATURES])

# Transform training and validation features
X_train = encode_features(qml_train, scaler)
X_validation = encode_features(validation, scaler)

# Save processed datasets
train_output = pd.DataFrame(X_train, columns=FEATURES)
train_output["Class"] = qml_train["Class"].to_numpy()

validation_output = pd.DataFrame(
    X_validation,
    columns=FEATURES
)
validation_output["Class"] = validation["Class"].to_numpy()

train_output.to_csv(
    f"{OUTPUT_DIR}/qml_train.csv",
    index=False
)

validation_output.to_csv(
    f"{OUTPUT_DIR}/qml_validation.csv",
    index=False
)

joblib.dump(
    scaler,
    f"{MODEL_DIR}/qml_feature_scaler.pkl"
)

print("QML DATA PREPARATION SUCCESSFUL")
print("--------------------------------")
print("Selected features:", FEATURES)
print("Training shape:", train_output.shape)
print("Validation shape:", validation_output.shape)

print("\nTraining class distribution:")
print(train_output["Class"].value_counts())

print("\nValidation class distribution:")
print(validation_output["Class"].value_counts())

print("\nTraining feature range:")
print(train_output[FEATURES].agg(["min", "max"]))

print("\nSaved:")
print("dataset/processed/qml_train.csv")
print("dataset/processed/qml_validation.csv")
print("models/qml_feature_scaler.pkl")
