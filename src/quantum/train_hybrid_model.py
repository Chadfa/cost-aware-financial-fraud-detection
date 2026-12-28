
import os
import time
import random
import joblib
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

# -------------------------------
# 1. Reproducibility and settings
# -------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

N_QUBITS = 4
N_LAYERS = 2
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.01

TRAIN_PATH = "dataset/processed/qml_train.csv"
VALIDATION_PATH = "dataset/processed/qml_validation.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# -------------------------------
# 2. Load prepared datasets
# -------------------------------

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

feature_names = ["V17", "V14", "V10", "V12"]

X_train = torch.tensor(
    train_df[feature_names].values,
    dtype=torch.float32
)
y_train = torch.tensor(
    train_df["Class"].values,
    dtype=torch.float32
)

X_validation = torch.tensor(
    validation_df[feature_names].values,
    dtype=torch.float32
)
y_validation = validation_df["Class"].values

train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(validation_df))

# -------------------------------
# 3. Define quantum circuit
# -------------------------------

device = qml.device("lightning.qubit", wires=N_QUBITS)

@qml.qnode(device, interface="torch", diff_method="adjoint")
def quantum_circuit(inputs, weights):

    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


weight_shapes = {
    "weights": (N_LAYERS, N_QUBITS, 3)
}


# -------------------------------
# 4. Hybrid classifier
# -------------------------------

class HybridQuantumClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum = qml.qnn.TorchLayer(
            quantum_circuit,
            weight_shapes
        )

        self.classical = nn.Linear(N_QUBITS, 1)

    def forward(self, x):
        quantum_output = self.quantum(x)
        return self.classical(quantum_output).squeeze(-1)


model = HybridQuantumClassifier()

# Weighted loss: sampled training ratio is 10:1
positive_weight = torch.tensor([10.0])

criterion = nn.BCEWithLogitsLoss(
    pos_weight=positive_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# -------------------------------
# 5. Train the model
# -------------------------------

print("\nStarting hybrid model training...")
start_time = time.time()

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(batch_X)

        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.6f}"
    )

training_time = time.time() - start_time

# -------------------------------
# 6. Full validation evaluation
# -------------------------------

print("\nEvaluating on full validation dataset...")

model.eval()
validation_logits = []

with torch.no_grad():

    for start in range(0, len(X_validation), 256):

        batch = X_validation[start:start + 256]

        logits = model(batch)

        validation_logits.extend(
            logits.cpu().numpy().tolist()
        )

validation_logits = np.array(validation_logits)

probabilities = 1 / (1 + np.exp(-validation_logits))

predictions = (probabilities >= 0.5).astype(int)

# -------------------------------
# 7. Calculate metrics
# -------------------------------

accuracy = accuracy_score(y_validation, predictions)
precision = precision_score(
    y_validation, predictions, zero_division=0
)
recall = recall_score(
    y_validation, predictions, zero_division=0
)
f1 = f1_score(
    y_validation, predictions, zero_division=0
)
pr_auc = average_precision_score(
    y_validation, probabilities
)
roc_auc = roc_auc_score(
    y_validation, probabilities
)

cm = confusion_matrix(y_validation, predictions)

print("\nHYBRID QUANTUM-CLASSICAL RESULTS")
print("--------------------------------")
print(f"Accuracy:  {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall:    {recall:.6f}")
print(f"F1 Score:  {f1:.6f}")
print(f"PR-AUC:    {pr_auc:.6f}")
print(f"ROC-AUC:   {roc_auc:.6f}")

print("\nConfusion Matrix:")
print(cm)

print(f"\nTraining time: {training_time:.2f} seconds")

# -------------------------------
# 8. Save model and results
# -------------------------------

torch.save(
    model.state_dict(),
    "models/hybrid_quantum_classifier.pth"
)

results = pd.DataFrame([{
    "Model": "Hybrid Quantum-Classical",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "PR_AUC": pr_auc,
    "ROC_AUC": roc_auc,
    "Training_Time_Seconds": training_time
}])

results.to_csv(
    "reports/hybrid_quantum_results.csv",
    index=False
)

print("\nSaved model:")
print("models/hybrid_quantum_classifier.pth")

print("\nSaved results:")
print("reports/hybrid_quantum_results.csv")
