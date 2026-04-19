"""Neural network modules used by value-based agents."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    """Multilayer perceptron that maps observations to action values."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        input_dim = state_dim
        for hidden_size in hidden_sizes:
            layer = nn.Linear(input_dim, hidden_size)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.extend([layer, nn.ReLU()])
            input_dim = hidden_size

        output_layer = nn.Linear(input_dim, action_dim)
        nn.init.xavier_uniform_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)

        self.model = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.model(states)

