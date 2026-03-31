from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn


@dataclass
class TransformerBlockGateArtifacts:
    block_index: int
    block_input: torch.Tensor
    block_input_sign: torch.Tensor
    block_input_magnitude: torch.Tensor
    attention_residual: torch.Tensor
    attention_residual_sign: torch.Tensor
    attention_residual_magnitude: torch.Tensor
    mlp_hidden_activation: torch.Tensor
    mlp_hidden_sign: torch.Tensor
    mlp_hidden_magnitude: torch.Tensor
    output_activation: torch.Tensor
    output_sign: torch.Tensor
    output_magnitude: torch.Tensor


@dataclass
class ViTGateArtifacts:
    logits: torch.Tensor
    input_tokens: torch.Tensor
    input_sign: torch.Tensor
    input_magnitude: torch.Tensor
    blocks: List[TransformerBlockGateArtifacts]


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), -torch.ones_like(x))


def _resolve_token_indices(hidden: torch.Tensor, token_indices: Optional[List[int]]) -> Optional[torch.Tensor]:
    if token_indices is None:
        return None
    resolved: list[int] = []
    token_count = hidden.size(1)
    for token_index in token_indices:
        resolved_index = token_index if token_index >= 0 else token_count + token_index
        if resolved_index < 0 or resolved_index >= token_count:
            raise IndexError(f"Token index {token_index} resolves outside [0, {token_count})")
        resolved.append(resolved_index)
    return torch.tensor(resolved, device=hidden.device, dtype=torch.long)


def _select_tokens(hidden: torch.Tensor, token_indices: Optional[List[int]]) -> torch.Tensor:
    indices = _resolve_token_indices(hidden, token_indices)
    if indices is None:
        return hidden
    return hidden.index_select(dim=1, index=indices)


def _find_mlp_activation_module(block: nn.Module) -> nn.Module:
    if not hasattr(block, "mlp"):
        raise TypeError("Expected transformer block to have an 'mlp' submodule")
    for module in block.mlp.modules():
        if module is block.mlp:
            continue
        if isinstance(module, (nn.GELU, nn.ReLU, nn.SiLU, nn.Tanh)):
            return module
    raise TypeError("Could not find a supported activation module inside block.mlp")


def validate_vit_extractor_contract(model: nn.Module) -> None:
    required_attrs = ("patch_embed", "cls_token", "pos_embed", "pos_drop", "blocks", "norm", "head")
    if any(not hasattr(model, attr) for attr in required_attrs):
        raise TypeError("Expected the local VisionTransformer model from ViT/train_vit.py")

    for block_index, block in enumerate(model.blocks):
        if not hasattr(block, "norm1") or not hasattr(block, "attn") or not hasattr(block, "norm2") or not hasattr(block, "mlp"):
            raise TypeError(f"Transformer block {block_index} is missing required submodules")
        _find_mlp_activation_module(block)


def extract_vit_gates(
    model: nn.Module,
    x: torch.Tensor,
    token_indices: Optional[List[int]] = None,
) -> ViTGateArtifacts:
    validate_vit_extractor_contract(model)

    input_cache: Dict[str, torch.Tensor] = {}
    block_inputs: Dict[int, torch.Tensor] = {}
    attention_residuals: Dict[int, torch.Tensor] = {}
    mlp_hidden_activations: Dict[int, torch.Tensor] = {}
    block_outputs: Dict[int, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def input_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        input_cache["tokens"] = output

    handles.append(model.pos_drop.register_forward_hook(input_hook))

    for block_index, block in enumerate(model.blocks):
        activation_module = _find_mlp_activation_module(block)

        def make_block_pre_hook(index: int):
            def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                block_inputs[index] = inputs[0]

            return hook

        def make_norm2_pre_hook(index: int):
            def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                attention_residuals[index] = inputs[0]

            return hook

        def make_mlp_activation_hook(index: int):
            def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                mlp_hidden_activations[index] = output

            return hook

        def make_block_output_hook(index: int):
            def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                block_outputs[index] = output

            return hook

        handles.append(block.register_forward_pre_hook(make_block_pre_hook(block_index)))
        handles.append(block.norm2.register_forward_pre_hook(make_norm2_pre_hook(block_index)))
        handles.append(activation_module.register_forward_hook(make_mlp_activation_hook(block_index)))
        handles.append(block.register_forward_hook(make_block_output_hook(block_index)))

    try:
        logits = model(x)
    finally:
        for handle in handles:
            handle.remove()

    if "tokens" not in input_cache:
        raise RuntimeError("Failed to capture the true ViT input token sequence after pos_drop")

    input_tokens = _select_tokens(input_cache["tokens"], token_indices)
    blocks: List[TransformerBlockGateArtifacts] = []
    for block_index, _block in enumerate(model.blocks):
        if (
            block_index not in block_inputs
            or block_index not in attention_residuals
            or block_index not in mlp_hidden_activations
            or block_index not in block_outputs
        ):
            raise RuntimeError(f"Failed to capture all hooked tensors for transformer block {block_index}")

        block_input = _select_tokens(block_inputs[block_index], token_indices)
        attention_residual = _select_tokens(attention_residuals[block_index], token_indices)
        mlp_hidden_activation = _select_tokens(mlp_hidden_activations[block_index], token_indices)
        output_activation = _select_tokens(block_outputs[block_index], token_indices)
        blocks.append(
            TransformerBlockGateArtifacts(
                block_index=block_index,
                block_input=block_input,
                block_input_sign=sign_minus(block_input),
                block_input_magnitude=block_input.abs(),
                attention_residual=attention_residual,
                attention_residual_sign=sign_minus(attention_residual),
                attention_residual_magnitude=attention_residual.abs(),
                mlp_hidden_activation=mlp_hidden_activation,
                mlp_hidden_sign=sign_minus(mlp_hidden_activation),
                mlp_hidden_magnitude=mlp_hidden_activation.abs(),
                output_activation=output_activation,
                output_sign=sign_minus(output_activation),
                output_magnitude=output_activation.abs(),
            )
        )

    return ViTGateArtifacts(
        logits=logits,
        input_tokens=input_tokens,
        input_sign=sign_minus(input_tokens),
        input_magnitude=input_tokens.abs(),
        blocks=blocks,
    )
