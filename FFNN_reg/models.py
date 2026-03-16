from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn


@dataclass
class ForwardArtifacts:
    logits: torch.Tensor
    preactivations: List[torch.Tensor]
    gates: List[torch.Tensor]


class SVHNFFNN(nn.Module):
    """Fully connected ReLU network for SVHN with gate extraction support."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden_dim: int = 1024,
        depth: int = 6,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_classes = num_classes

        hidden_layers: List[nn.Linear] = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            hidden_layers.append(layer)
            dim = hidden_dim

        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = torch.relu(layer(x))
        return self.output_layer(x)

    def forward_with_artifacts(self, x: torch.Tensor) -> ForwardArtifacts:
        x = x.view(x.size(0), -1)
        preacts: List[torch.Tensor] = []
        gates: List[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            g = (z > 0).to(torch.uint8)
            preacts.append(z)
            gates.append(g)
            x = torch.relu(z)
        logits = self.output_layer(x)
        return ForwardArtifacts(logits=logits, preactivations=preacts, gates=gates)

    @torch.no_grad()
    def hidden_weight_norms(self) -> List[torch.Tensor]:
        norms = []
        for layer in self.hidden_layers:
            w = layer.weight
            norms.append(torch.linalg.norm(w, ord=2, dim=1).clamp_min(1e-12))
        return norms

    def state_dict_with_config(self) -> Dict[str, object]:
        return {
            "model_state": self.state_dict(),
            "model_config": {
                "input_dim": self.input_dim,
                "hidden_dim": self.hidden_dim,
                "depth": self.depth,
                "num_classes": self.num_classes,
            },
        }
