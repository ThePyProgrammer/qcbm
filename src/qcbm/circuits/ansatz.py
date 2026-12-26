import pennylane as qml

def build_ansatz(n_layers: int, n_qubits: int):
    def circuit(weights):
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.RZ(weights[layer, q, 0], wires=q)
                qml.RY(weights[layer, q, 1], wires=q)
                qml.RZ(weights[layer, q, 2], wires=q)

            for q in range(n_qubits):
                # Connect CNOT gate (i.e. entangle) with next wire (flush to 0)
                qml.CNOT(wires=[q, (q + 1) % n_qubits])


        return qml.probs(wires=range(n_qubits))
    
    return circuit