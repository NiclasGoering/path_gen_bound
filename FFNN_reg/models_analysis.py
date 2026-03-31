from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_ACTIVATIONS = {"relu", "silu", "swish", "gelu", "tanh", "gaussian"}


@dataclass
class LayerAnalysisArtifacts:
    preactivation: torch.Tensor
    activation: torch.Tensor
    gate_feature: torch.Tensor
    signed_gate: torch.Tensor
    magnitude: torch.Tensor
    intervention_magnitude: torch.Tensor


@dataclass
class ForwardAnalysisArtifacts:
    logits: torch.Tensor
    layers: list[LayerAnalysisArtifacts]


def resolve_activation_name(name: str | None) -> str:
    activation = "relu" if name is None else str(name).strip().lower()
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation '{name}'. Expected one of: {sorted(SUPPORTED_ACTIVATIONS)}"
        )
    return activation


def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "relu":
        return F.relu(x)
    if activation in {"silu", "swish"}:
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "gaussian":
        return torch.exp(-(x.square()))
    return torch.tanh(x)


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
    elif activation == "gelu":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
    elif activation == "gaussian":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
    else:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    nn.init.zeros_(layer.bias)


def signed_sign(x: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(x)
    return torch.where(sign == 0, torch.ones_like(sign), sign)


def relu_gate(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).to(torch.float32)


class AnalysisFFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str = "relu",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.activation = resolve_activation_name(activation)
        self.num_classes = int(num_classes)

        hidden_layers: list[nn.Linear] = []
        dim = self.input_dim
        for _ in range(self.depth):
            layer = nn.Linear(dim, self.hidden_dim)
            init_hidden_layer(layer, self.activation)
            hidden_layers.append(layer)
            dim = self.hidden_dim

        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(dim, self.num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = apply_activation(layer(x), self.activation)
        return self.output_layer(x)

    def forward_with_clean_cache(self, x: torch.Tensor) -> ForwardAnalysisArtifacts:
        return self.forward_with_analysis(x)

    def forward_with_analysis(self, x: torch.Tensor) -> ForwardAnalysisArtifacts:
        hidden = x.view(x.size(0), -1)
        layers: list[LayerAnalysisArtifacts] = []
        for layer in self.hidden_layers:
            preactivation = layer(hidden)
            activation = apply_activation(preactivation, self.activation)
            if self.activation == "relu":
                gate_feature = relu_gate(preactivation)
                signed_gate = gate_feature
                magnitude = activation.abs()
                intervention_magnitude = magnitude
            else:
                gate_feature = (activation > 0).to(torch.float32)
                signed_gate = signed_sign(activation)
                magnitude = activation.abs()
                intervention_magnitude = magnitude
            layers.append(
                LayerAnalysisArtifacts(
                    preactivation=preactivation,
                    activation=activation,
                    gate_feature=gate_feature,
                    signed_gate=signed_gate,
                    magnitude=magnitude,
                    intervention_magnitude=intervention_magnitude,
                )
            )
            hidden = activation
        logits = self.output_layer(hidden)
        return ForwardAnalysisArtifacts(logits=logits, layers=layers)

    def compose_hidden_from_routing_and_magnitude(
        self,
        layer_artifact: LayerAnalysisArtifacts,
        magnitude: torch.Tensor,
    ) -> torch.Tensor:
        if self.activation == "relu":
            return layer_artifact.gate_feature.to(magnitude.dtype) * magnitude
        return layer_artifact.signed_gate.to(magnitude.dtype) * magnitude

    def compose_hidden_from_preactivation_and_routing(
        self,
        preactivation: torch.Tensor,
        routing_layer: LayerAnalysisArtifacts,
        override_magnitude: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if override_magnitude is None:
            if self.activation == "relu":
                magnitude = preactivation.abs()
            else:
                magnitude = apply_activation(preactivation, self.activation).abs()
        else:
            magnitude = override_magnitude.to(device=preactivation.device, dtype=preactivation.dtype)
        return self.compose_hidden_from_routing_and_magnitude(routing_layer, magnitude)

    def project_preactivation_to_clean_routing(
        self,
        preactivation: torch.Tensor,
        clean_layer: LayerAnalysisArtifacts,
    ) -> torch.Tensor:
        return self.compose_hidden_from_preactivation_and_routing(
            preactivation=preactivation,
            routing_layer=clean_layer,
        )

    def forward_with_gate_flip(
        self,
        x: torch.Tensor,
        flip_prob: float,
        flip_layers: Sequence[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        # This is a propagating intervention: each modified hidden state is fed
        # into subsequent layers, so downstream routing can change.
        hidden = x.view(x.size(0), -1)
        target_layers = set(range(self.depth) if flip_layers is None else flip_layers)
        for layer_idx, layer in enumerate(self.hidden_layers):
            preactivation = layer(hidden)
            activation = apply_activation(preactivation, self.activation)
            if layer_idx in target_layers and flip_prob > 0.0:
                if self.activation == "relu":
                    gate = relu_gate(preactivation)
                    magnitude = preactivation.abs()
                    mask = torch.rand(
                        gate.shape,
                        generator=generator,
                        device=gate.device,
                        dtype=torch.float32,
                    ) < flip_prob
                    flipped_gate = torch.where(mask, 1.0 - gate, gate)
                    hidden = flipped_gate * magnitude
                else:
                    sign = signed_sign(activation)
                    magnitude = activation.abs()
                    mask = torch.rand(
                        sign.shape,
                        generator=generator,
                        device=sign.device,
                        dtype=torch.float32,
                    ) < flip_prob
                    flipped_sign = torch.where(mask, -sign, sign)
                    hidden = flipped_sign * magnitude
            else:
                hidden = activation
        return self.output_layer(hidden)

    def logits_from_clean_mean_magnitude(
        self,
        clean_artifacts: ForwardAnalysisArtifacts,
        mu: float,
    ) -> torch.Tensor:
        if not clean_artifacts.layers:
            batch_size = clean_artifacts.logits.size(0)
            return self.output_layer(torch.zeros(batch_size, self.output_layer.in_features, device=clean_artifacts.logits.device, dtype=clean_artifacts.logits.dtype))
        reference = clean_artifacts.layers[-1].activation
        mu_tensor = torch.tensor(float(mu), device=reference.device, dtype=reference.dtype)
        for layer_artifact in clean_artifacts.layers:
            if self.activation == "relu":
                hidden = layer_artifact.gate_feature.to(reference.dtype) * mu_tensor
            else:
                hidden = layer_artifact.signed_gate.to(reference.dtype) * mu_tensor
        return self.output_layer(hidden)

    def forward_with_mean_magnitude(self, x: torch.Tensor, mu: float) -> torch.Tensor:
        clean_artifacts = self.forward_with_analysis(x)
        return self.logits_from_clean_mean_magnitude(clean_artifacts, mu)

    def logits_from_clean_partial_mean_magnitude(
        self,
        clean_artifacts: ForwardAnalysisArtifacts,
        mu: float,
        replace_prob: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if not clean_artifacts.layers:
            batch_size = clean_artifacts.logits.size(0)
            zeros = torch.zeros(
                batch_size,
                self.output_layer.in_features,
                device=clean_artifacts.logits.device,
                dtype=clean_artifacts.logits.dtype,
            )
            return self.output_layer(zeros)
        reference = clean_artifacts.layers[-1].activation
        hidden = reference
        mu_tensor = torch.tensor(float(mu), device=reference.device, dtype=reference.dtype)
        for layer_artifact in clean_artifacts.layers:
            base_magnitude = layer_artifact.magnitude.to(reference.dtype)
            if replace_prob > 0.0:
                mask = torch.rand(
                    base_magnitude.shape,
                    generator=generator,
                    device=base_magnitude.device,
                    dtype=torch.float32,
                ) < replace_prob
                magnitude = torch.where(mask, mu_tensor, base_magnitude)
            else:
                magnitude = base_magnitude
            if self.activation == "relu":
                hidden = layer_artifact.gate_feature.to(reference.dtype) * magnitude
            else:
                hidden = layer_artifact.signed_gate.to(reference.dtype) * magnitude
        return self.output_layer(hidden)

    def forward_with_projected_magnitude_replacement(
        self,
        x: torch.Tensor,
        clean_cache: ForwardAnalysisArtifacts,
        routing_cache: ForwardAnalysisArtifacts,
        replacement_magnitudes: Mapping[int, torch.Tensor],
        target_layers: Sequence[int],
    ) -> torch.Tensor:
        if not clean_cache.layers:
            return clean_cache.logits
        target_layer_set = set(target_layers)
        first_target = min(target_layer_set) if target_layer_set else self.depth
        current = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(self.hidden_layers):
            preactivation = layer(current)
            routing_layer = routing_cache.layers[layer_idx]
            if layer_idx in target_layer_set:
                current = self.compose_hidden_from_preactivation_and_routing(
                    preactivation=preactivation,
                    routing_layer=routing_layer,
                    override_magnitude=replacement_magnitudes[layer_idx],
                )
            elif layer_idx < first_target:
                current = clean_cache.layers[layer_idx].activation
            else:
                current = self.project_preactivation_to_clean_routing(
                    preactivation=preactivation,
                    clean_layer=routing_layer,
                )
        return self.output_layer(current)

    def forward_with_projected_transplant(
        self,
        x: torch.Tensor,
        recipient_cache: ForwardAnalysisArtifacts,
        sign_cache: ForwardAnalysisArtifacts,
        magnitude_cache: ForwardAnalysisArtifacts,
        target_layers: Sequence[int],
    ) -> torch.Tensor:
        replacement_magnitudes = {
            layer_idx: magnitude_cache.layers[layer_idx].intervention_magnitude
            for layer_idx in target_layers
        }
        return self.forward_with_projected_magnitude_replacement(
            x=x,
            clean_cache=recipient_cache,
            routing_cache=sign_cache,
            replacement_magnitudes=replacement_magnitudes,
            target_layers=target_layers,
        )


def build_model_from_checkpoint_dict(checkpoint: dict[str, Any]) -> AnalysisFFNN:
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint is missing a valid 'model_config' mapping")
    model = AnalysisFFNN(
        input_dim=int(model_config["input_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        depth=int(model_config["depth"]),
        activation=resolve_activation_name(model_config.get("activation", "relu")),
        num_classes=int(model_config.get("num_classes", 10)),
    )
    state = checkpoint.get("model_state")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing a valid 'model_state'")
    model.load_state_dict(state)
    return model
