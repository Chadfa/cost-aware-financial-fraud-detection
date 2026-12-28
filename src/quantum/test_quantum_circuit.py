
import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 4
N_LAYERS = 2

# Create the quantum simulator
dev = qml.device("lightning.qubit", wires=N_QUBITS)

# Define the quantum circuit
@qml.qnode(dev, interface="torch", diff_method="adjoint")
def quantum_circuit(inputs, weights):

    # Encode the four transaction features
    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # Trainable entangling layers
    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    # Measure all four qubits
    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


# Define quantum layer parameters
weight_shapes = {
    "weights": (N_LAYERS, N_QUBITS, 3)
}

quantum_layer = qml.qnn.TorchLayer(
    quantum_circuit,
    weight_shapes
)


# Hybrid quantum-classical model
class HybridQuantumClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.quantum = quantum_layer
        self.classical = nn.Linear(N_QUBITS, 1)

    def forward(self, x):
        quantum_output = self.quantum(x)
        logits = self.classical(quantum_output)
        return logits.squeeze(-1)


# Test the model
if __name__ == "__main__":

    model = HybridQuantumClassifier()

    # Four transaction features
    sample = torch.tensor(
        [[0.2, -0.4, 0.7, 0.1]],
        dtype=torch.float32
    )

    # Forward pass
    output = model(sample)

    print("QUANTUM CIRCUIT TEST")
    print("--------------------")
    print("Qubits:", N_QUBITS)
    print("Variational layers:", N_LAYERS)
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Model logit:", output.item())

    # Test gradient calculation
    target = torch.tensor([1.0])

    loss = nn.BCEWithLogitsLoss()(output, target)
    loss.backward()

    print("Loss:", loss.item())
    print("Gradient calculation: SUCCESS")
    print("Quantum circuit: SUCCESS")
