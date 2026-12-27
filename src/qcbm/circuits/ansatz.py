import pennylane as qml
import torch

_VALID_TOPOLOGIES = [
    "star", "chain", "circle", "fcn"
]

def build_ansatz(n_layers: int, n_qubits: int,
                 topology: str = "circle",
                 use_ry_optimization: bool = False,
                 use_spin_sym: bool = False):
    if topology not in _VALID_TOPOLOGIES:
        raise ValueError(f"Topology must be one of {_VALID_TOPOLOGIES}")
    
    weights_shape = (n_layers, n_qubits, 3)
    if use_ry_optimization:
        weights_shape = weights_shape[:2]
    
    def circuit(weights):
        for layer in range(n_layers):
            if use_spin_sym:
                qml.PauliRot(
                    torch.pi/2, "Y"+"X"*(n_qubits-1),
                    wires=range(n_qubits)
                )
            
            for q in range(n_qubits):
                if use_ry_optimization:
                    qml.RY(weights[layer, q], wires=q)
                else:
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
    
    return circuit, [weights_shape]