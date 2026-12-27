import torch
from torch import nn
import pennylane as qml
from typing import Callable, Optional


class QCBM(nn.Module):
    def __init__(self, n_layers: int, n_qubits: int,
                 circuit: Callable, device,
                 weights_shape: Optional[tuple[int, ...]] = None):
        super().__init__()
        
        self.n_layers = n_layers
        self.n_qubits = n_qubits
        
        if weights_shape is None:
            weights_shape = (n_layers, n_qubits, 3)
        
        self.weights = nn.Parameter(
            torch.randn(
                weights_shape,
                dtype=torch.float64
            )
        )
        
        self.circuit = qml.QNode(circuit, device,
                                 interface="torch",
                                 diff_method="backprop")
    
    def forward(self):
        return self.circuit(self.weights)
    
    def sample(self, num_samples: int):
        probs = self()
        samples = torch.multinomial(
            probs, num_samples=num_samples,
            replacement=True
        )
        bits = (
            samples[:, None]
            >> torch.arange(self.n_qubits - 1, -1, -1)
        ) & 1
        
        return bits