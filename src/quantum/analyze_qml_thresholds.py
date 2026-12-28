
import numpy as np
import pandas as pd
import torch
import pennylane as qml

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

N_QUBITS = 4
N_LAYERS = 2
FEATURES = ["V17", "V14", "V10", "V12"]

# Load validation data
df = pd.read_csv("dataset/processed/qml_validation.csv")

X = torch.tensor(
    df[FEATURES].values,
    dtype=torch.float32
)

y = df["Class"].values

# Recreate the same quantum circuit
dev = qml.device("lightning.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method=None)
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


class HybridQuantumClassifier(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum = qml.qnn.TorchLayer(
            quantum_circuit,
            {"weights": (N_LAYERS, N_QUBITS, 3)}
        )

        self.classical = torch.nn.Linear(N_QUBITS, 1)

    def forward(self, x):
        return self.classical(
            self.quantum(x)
        ).squeeze(-1)


# Load trained model
model = HybridQuantumClassifier()

model.load_state_dict(
    torch.load(
        "models/hybrid_quantum_classifier.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Generate validation probabilities
all_logits = []

with torch.inference_mode():
    for start in range(0, len(X), 256):
        batch = X[start:start + 256]
        logits = model(batch)
        all_logits.extend(logits.cpu().numpy().tolist())

        if start % 2048 == 0:
            print(f"Processed {min(start + 256, len(X))}/{len(X)}")

logits = np.array(all_logits)
probabilities = 1 / (1 + np.exp(-logits))

print("Validation PR-AUC:",
      round(average_precision_score(y, probabilities), 6))

# Examine several thresholds
thresholds = [
    0.50, 0.60, 0.70, 0.80,
    0.90, 0.95, 0.98, 0.99,
    0.995, 0.999
]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "False_Positives": fp,
        "True_Positives": tp,
        "False_Negatives": fn
    })

result_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(result_df.to_string(index=False))

result_df.to_csv(
    "reports/qml_threshold_analysis.csv",
    index=False
)

print("\nSaved: reports/qml_threshold_analysis.csv")
