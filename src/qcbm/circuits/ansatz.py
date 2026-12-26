import pennylane as qml

_VALID_TOPOLOGIES = [
    "star", "chain", "circle", "fcn"
]

def build_ansatz(n_layers: int, n_qubits: int, topology: str = "circle"):
    if topology not in _VALID_TOPOLOGIES:
        raise ValueError(f"Topology must be one of {_VALID_TOPOLOGIES}")
    
    def circuit(weights):
        for layer in range(n_layers):
            for q in range(n_qubits):
                qml.RZ(weights[layer, q, 0], wires=q)
                qml.RY(weights[layer, q, 1], wires=q)
                qml.RZ(weights[layer, q, 2], wires=q)

            for q in range(n_qubits):
                if topology == "star":
                    # Connect CNOT gate (i.e. entangle) from 0 to current wire
                    if q != 0:
                        qml.CNOT(wires=[0, q])
                elif topology == "chain":
                    # Connect CNOT gate (i.e. entangle) with next wire (exclude last one)
                    if q != n_qubits - 1:
                        qml.CNOT(wires=[q, q + 1])
                elif topology == "circle":
                    # Connect CNOT gate (i.e. entangle) with next wire (flush to 0)
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
                elif topology == "fcn":
                    # Connect CNOT gates to all following wires
                    for qprime in range(q + 1, n_qubits):
                        qml.CNOT(wires=[q, qprime])


        return qml.probs(wires=range(n_qubits))
    
    return circuit