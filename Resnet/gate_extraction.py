from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
from torchvision.models.resnet import BasicBlock, ResNet


@dataclass
class ResidualBlockGateArtifacts:
    block_name: str
    branch_activation: torch.Tensor
    branch_sign: torch.Tensor
    branch_magnitude: torch.Tensor
    residual_sum: torch.Tensor
    residual_sum_sign: torch.Tensor
    residual_sum_magnitude: torch.Tensor
    output_activation: torch.Tensor
    output_sign: torch.Tensor
    output_magnitude: torch.Tensor


@dataclass
class ResNetGateArtifacts:
    logits: torch.Tensor
    stem_activation: torch.Tensor
    stem_sign: torch.Tensor
    stem_magnitude: torch.Tensor
    blocks: List[ResidualBlockGateArtifacts]


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), -torch.ones_like(x))


def extract_resnet_gates(model: ResNet, x: torch.Tensor) -> ResNetGateArtifacts:
    """Extract sign-magnitude states for torchvision post-activation BasicBlock ResNets.

    Supported models are BasicBlock-based torchvision ResNets such as resnet18 and resnet34.
    """
    if not isinstance(model, ResNet):
        raise TypeError("Expected a torchvision.models.resnet.ResNet instance")

    stem_cache: Dict[str, torch.Tensor] = {}
    block_inputs: Dict[str, torch.Tensor] = {}
    block_bn2: Dict[str, torch.Tensor] = {}
    block_identity: Dict[str, torch.Tensor] = {}
    block_relu_outputs: Dict[str, List[torch.Tensor]] = {}
    block_outputs: Dict[str, torch.Tensor] = {}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def stem_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        stem_cache["activation"] = output

    handles.append(model.relu.register_forward_hook(stem_hook))

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            if not isinstance(block, BasicBlock):
                raise TypeError(
                    "This extractor currently supports torchvision BasicBlock ResNets such as resnet18/resnet34"
                )
            block_name = f"{layer_name}.{block_index}"
            block_relu_outputs[block_name] = []

            def make_pre_hook(name: str):
                def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    block_inputs[name] = inputs[0]

                return hook

            def make_bn2_hook(name: str):
                def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    block_bn2[name] = output

                return hook

            def make_identity_hook(name: str):
                def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    block_identity[name] = output

                return hook

            def make_relu_hook(name: str):
                def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    block_relu_outputs[name].append(output)

                return hook

            def make_block_hook(name: str):
                def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    block_outputs[name] = output

                return hook

            handles.append(block.register_forward_pre_hook(make_pre_hook(block_name)))
            handles.append(block.bn2.register_forward_hook(make_bn2_hook(block_name)))
            if block.downsample is not None:
                handles.append(block.downsample.register_forward_hook(make_identity_hook(block_name)))
            handles.append(block.relu.register_forward_hook(make_relu_hook(block_name)))
            handles.append(block.register_forward_hook(make_block_hook(block_name)))

    try:
        logits = model(x)
    finally:
        for handle in handles:
            handle.remove()

    if "activation" not in stem_cache:
        raise RuntimeError("Failed to capture the ResNet stem activation")

    stem = stem_cache["activation"]
    stem_sign = sign_minus(stem)
    stem_magnitude = stem.abs()

    blocks: List[ResidualBlockGateArtifacts] = []
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            block_name = f"{layer_name}.{block_index}"
            branch_outputs = block_relu_outputs[block_name]
            if len(branch_outputs) != 2:
                raise RuntimeError(
                    f"Expected two ReLU calls for block '{block_name}', got {len(branch_outputs)}"
                )

            hidden_in = block_inputs[block_name]
            identity = hidden_in if block.downsample is None else block_identity[block_name]
            branch_activation = branch_outputs[0]
            residual_sum = block_bn2[block_name] + identity
            block_output = block_outputs[block_name]

            blocks.append(
                ResidualBlockGateArtifacts(
                    block_name=block_name,
                    branch_activation=branch_activation,
                    branch_sign=sign_minus(branch_activation),
                    branch_magnitude=branch_activation.abs(),
                    residual_sum=residual_sum,
                    residual_sum_sign=sign_minus(residual_sum),
                    residual_sum_magnitude=residual_sum.abs(),
                    output_activation=block_output,
                    output_sign=sign_minus(block_output),
                    output_magnitude=block_output.abs(),
                )
            )
    return ResNetGateArtifacts(
        logits=logits,
        stem_activation=stem,
        stem_sign=stem_sign,
        stem_magnitude=stem_magnitude,
        blocks=blocks,
    )


extract_basicblock_resnet_gates = extract_resnet_gates
