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
    
    edges = []
    
    if topology == "star":
        # Connect CNOT gate from 0 to every other wire
        edges = [(0, q) for q in range(1, n_qubits)]
    elif topology == "chain":
        # Connect CNOT gate between pairwire wires (excluding last one)
        edges = [(q, q+1) for q in range(n_qubits-1)]
    elif topology == "circle":
        # Connect CNOT gate between pairwire wires (flush to 0)
        edges = [(q, (q+1)%n_qubits) for q in range(n_qubits)]
    elif topology == "fcn":
        # Connect CNOT gate between every wire
        edges = [(q1, q2) for q1 in range(n_qubits) for q2 in range(q1+1, n_qubits)]
    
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
            
            for a, b in edges:
                qml.CNOT(wires=[a, b])

        return qml.probs(wires=range(n_qubits))
    
    return circuit, [weights_shape]