from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn


@dataclass
class TransformerBlockGateArtifacts:
    block_index: int
    attention_residual: torch.Tensor
    attention_sign: torch.Tensor
    attention_magnitude: torch.Tensor
    mlp_hidden_activation: torch.Tensor
    mlp_hidden_sign: torch.Tensor
    mlp_hidden_magnitude: torch.Tensor
    output_activation: torch.Tensor
    output_sign: torch.Tensor
    output_magnitude: torch.Tensor


@dataclass
class ViTGateArtifacts:
    logits: torch.Tensor
    patch_tokens: torch.Tensor
    patch_sign: torch.Tensor
    patch_magnitude: torch.Tensor
    blocks: List[TransformerBlockGateArtifacts]


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), -torch.ones_like(x))


def select_patch_tokens(tensor: torch.Tensor, token_indices: Sequence[int] | None) -> torch.Tensor:
    if token_indices is None:
        return tensor
    index_tensor = torch.as_tensor(token_indices, device=tensor.device, dtype=torch.long)
    index_tensor = torch.where(index_tensor < 0, index_tensor + tensor.size(1), index_tensor)
    if torch.any(index_tensor < 0) or torch.any(index_tensor >= tensor.size(1)):
        raise IndexError(
            f"token_indices out of range for {tensor.size(1)} patch tokens: {list(token_indices)}"
        )
    return tensor.index_select(dim=1, index=index_tensor)


def select_sequence_tokens(tensor: torch.Tensor, token_indices: Sequence[int] | None) -> torch.Tensor:
    if token_indices is None:
        return tensor
    cls_token = tensor[:, :1, :]
    patch_tokens = select_patch_tokens(tensor[:, 1:, :], token_indices)
    return torch.cat([cls_token, patch_tokens], dim=1)


def extract_vit_gates(
    model: nn.Module,
    x: torch.Tensor,
    token_indices: Sequence[int] | None = None,
) -> ViTGateArtifacts:
    required_attrs = (
        "patch_embed",
        "cls_token",
        "pos_embed",
        "pos_drop",
        "blocks",
        "norm",
        "head",
    )
    if any(not hasattr(model, attr) for attr in required_attrs):
        raise TypeError("Expected a local ViT model exposing patch_embed/cls_token/pos_embed/blocks/norm/head")

    patch_tokens = model.patch_embed(x)
    if patch_tokens.ndim == 4:
        tokens = patch_tokens.flatten(2).transpose(1, 2)
    elif patch_tokens.ndim == 3:
        tokens = patch_tokens
    else:
        raise ValueError(f"Unexpected patch embedding shape: {tuple(patch_tokens.shape)}")
    batch_size = tokens.size(0)
    cls_token = model.cls_token.expand(batch_size, -1, -1)
    hidden = torch.cat([cls_token, tokens], dim=1)
    hidden = model.pos_drop(hidden + model.pos_embed)

    blocks: List[TransformerBlockGateArtifacts] = []
    for block_index, block in enumerate(model.blocks):
        attn_input = block.norm1(hidden)
        attn_output, _ = block.attn(attn_input, attn_input, attn_input, need_weights=False)
        attention_residual = hidden + attn_output

        mlp_input = block.norm2(attention_residual)
        mlp_hidden_linear = block.mlp[0](mlp_input)
        activation_module = block.mlp[1]
        mlp_hidden_activation = activation_module(mlp_hidden_linear)
        mlp_hidden_dropout = block.mlp[2](mlp_hidden_activation)
        mlp_output = block.mlp[3](mlp_hidden_dropout)
        mlp_output = block.mlp[4](mlp_output)
        hidden = attention_residual + mlp_output

        blocks.append(
            TransformerBlockGateArtifacts(
                block_index=block_index,
                attention_residual=attention_residual,
                attention_sign=sign_minus(attention_residual),
                attention_magnitude=attention_residual.abs(),
                mlp_hidden_activation=mlp_hidden_activation,
                mlp_hidden_sign=sign_minus(mlp_hidden_activation),
                mlp_hidden_magnitude=mlp_hidden_activation.abs(),
                output_activation=hidden,
                output_sign=sign_minus(hidden),
                output_magnitude=hidden.abs(),
            )
        )

    hidden = model.norm(hidden)
    logits = model.head(hidden[:, 0])
    selected_patch_tokens = select_patch_tokens(tokens, token_indices)
    selected_blocks = [
        TransformerBlockGateArtifacts(
            block_index=block.block_index,
            attention_residual=select_sequence_tokens(block.attention_residual, token_indices),
            attention_sign=select_sequence_tokens(block.attention_sign, token_indices),
            attention_magnitude=select_sequence_tokens(block.attention_magnitude, token_indices),
            mlp_hidden_activation=select_sequence_tokens(block.mlp_hidden_activation, token_indices),
            mlp_hidden_sign=select_sequence_tokens(block.mlp_hidden_sign, token_indices),
            mlp_hidden_magnitude=select_sequence_tokens(block.mlp_hidden_magnitude, token_indices),
            output_activation=select_sequence_tokens(block.output_activation, token_indices),
            output_sign=select_sequence_tokens(block.output_sign, token_indices),
            output_magnitude=select_sequence_tokens(block.output_magnitude, token_indices),
        )
        for block in blocks
    ]
    return ViTGateArtifacts(
        logits=logits,
        patch_tokens=selected_patch_tokens,
        patch_sign=sign_minus(selected_patch_tokens),
        patch_magnitude=selected_patch_tokens.abs(),
        blocks=selected_blocks,
    )
