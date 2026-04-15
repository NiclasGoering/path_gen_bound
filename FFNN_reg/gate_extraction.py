from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_ACTIVATIONS = {"relu", "silu", "swish", "gelu", "tanh", "gaussian"}


@dataclass
class LayerGateArtifacts:
    layer_index: int
    preactivation: torch.Tensor
    activation: torch.Tensor
    sign: torch.Tensor
    magnitude: torch.Tensor


@dataclass
class FFNNGateArtifacts:
    logits: torch.Tensor
    layers: List[LayerGateArtifacts]


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), -torch.ones_like(x))


def resolve_activation_name(name: str) -> str:
    activation = str(name).strip().lower()
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation '{name}'. Expected one of: {sorted(SUPPORTED_ACTIVATIONS)}"
        )
    return activation


def resolve_activation_spec(activation: str | nn.Module | Callable[..., torch.Tensor]) -> str:
    if isinstance(activation, str):
        return resolve_activation_name(activation)
    if isinstance(activation, nn.ReLU):
        return "relu"
    if isinstance(activation, nn.SiLU):
        return "silu"
    if isinstance(activation, nn.GELU):
        return "gelu"
    if isinstance(activation, nn.Tanh):
        return "tanh"
    if activation is F.relu:
        return "relu"
    if activation is F.silu:
        return "silu"
    if activation is F.gelu:
        return "gelu"
    if activation is torch.tanh:
        return "tanh"
    raise TypeError(
        "Unsupported activation specification. Expected one of: "
        "string, nn.ReLU, nn.SiLU, nn.GELU, nn.Tanh, F.relu, F.silu, F.gelu, torch.tanh."
    )


def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    name = resolve_activation_name(activation)
    if name == "relu":
        return F.relu(x)
    if name in {"silu", "swish"}:
        return F.silu(x)
    if name == "gelu":
        return F.gelu(x)
    if name == "gaussian":
        return torch.exp(-(x.square()))
    return torch.tanh(x)


def validate_ffnn_extractor_contract(model: nn.Module) -> None:
    if not hasattr(model, "hidden_layers") or not hasattr(model, "output_layer"):
        raise TypeError("Expected an FFNN-like model with 'hidden_layers' and 'output_layer'")
    if not isinstance(model.hidden_layers, nn.ModuleList):
        raise TypeError("Expected 'hidden_layers' to be an nn.ModuleList of affine layers")
    for layer_index, layer in enumerate(model.hidden_layers):
        if not isinstance(layer, nn.Linear):
            raise TypeError(
                "FFNN gate extraction only supports models of the form "
                "'flatten -> Linear -> activation -> ... -> output_layer'. "
                f"hidden_layers[{layer_index}] is {type(layer).__name__}, not nn.Linear."
            )
    if not isinstance(model.output_layer, nn.Linear):
        raise TypeError("FFNN gate extraction expects 'output_layer' to be nn.Linear")


def extract_ffnn_gates(
    model: nn.Module,
    x: torch.Tensor,
    activation: str | nn.Module | Callable[..., torch.Tensor] | None = None,
) -> FFNNGateArtifacts:
    """Extract sign-magnitude states for FFNNs with shared post-linear activations.

    This is intentionally restricted to architectures of the form:
    flatten -> Linear -> activation -> Linear -> activation -> ... -> output_layer
    """
    validate_ffnn_extractor_contract(model)

    if activation is None and not hasattr(model, "activation"):
        raise TypeError("Pass 'activation' explicitly when the model does not expose a shared 'activation' attribute")
    activation_name = resolve_activation_spec(
        activation if activation is not None else getattr(model, "activation")
    )

    preactivations: List[torch.Tensor] = []
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def make_hook() -> callable:
        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            preactivations.append(output)

        return hook

    for layer in model.hidden_layers:
        handles.append(layer.register_forward_hook(make_hook()))

    try:
        logits = model(x)
    finally:
        for handle in handles:
            handle.remove()

    if len(preactivations) != len(model.hidden_layers):
        raise RuntimeError("Failed to capture all FFNN hidden-layer preactivations")

    layers: List[LayerGateArtifacts] = []
    for layer_index, preactivation in enumerate(preactivations):
        activation_tensor = apply_activation(preactivation, activation_name)
        magnitude = preactivation.abs() if activation_name == "relu" else activation_tensor.abs()
        layers.append(
            LayerGateArtifacts(
                layer_index=layer_index,
                preactivation=preactivation,
                activation=activation_tensor,
                sign=sign_minus(activation_tensor),
                magnitude=magnitude,
            )
        )
    return FFNNGateArtifacts(logits=logits, layers=layers)
