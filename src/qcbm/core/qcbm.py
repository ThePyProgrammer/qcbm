import torch
from torch import nn
import pennylane as qml
from typing import Callable


class QCBM(nn.Module):
    def __init__(self, n_layers: int, n_qubits: int,
                 circuit: Callable, device):
        super().__init__()
        
        self.n_layers = n_layers
        self.n_qubits = n_qubits
        
        self.weights = nn.Parameter(
            torch.randn(
                n_layers, n_qubits, 3,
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