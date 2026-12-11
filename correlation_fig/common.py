from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18, resnet50
from torchvision.models.resnet import BasicBlock, ResNet, conv1x1


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from FFNN_reg.gate_extraction import extract_ffnn_gates
from Resnet.gate_extraction import extract_basicblock_resnet_gates
from ViT.gate_extraction import extract_vit_gates


SUPPORTED_DATASETS = {"mnist", "svhn", "cifar10", "cifar100"}
SUPPORTED_FAMILIES = {"ffnn", "resnet18", "resnet18_scaled", "resnet50", "vit"}
SUPPORTED_ACTIVATIONS = {"relu", "silu", "gelu", "tanh"}


@dataclass
class ExperimentSpec:
    family: str
    dataset: str
    subset_size: int
    seed: int
    activation: str
    batch_size: int
    eval_batch_size: int
    max_epochs: int
    lr: float
    min_lr: float
    tanh_lr_scale: float
    weight_decay: float
    optimizer: str
    momentum: float
    scheduler: str
    warmup_epochs: int
    label_smoothing: float
    no_amp: bool
    early_stop_train_accuracy: float
    eval_every_epochs: int
    log_every_epochs: int
    knn_k: int
    purity_k_values: list[int]
    knn_test_chunk_size: int
    knn_train_block_size: int
    use_fp16_distance: bool
    last_layer_spans: list[int]
    max_saved_layers: int
    num_workers: int
    ffnn_hidden_dim: int
    ffnn_depth: int
    ffnn_auto_lr_scaling: bool
    ffnn_lr_reference_width: int
    ffnn_lr_reference_depth: int
    ffnn_lr_width_power: float
    ffnn_lr_depth_power: float
    ffnn_lr_scale_min: float
    ffnn_lr_scale_max: float
    ffnn_reg10: bool
    ffnn_reg10_weight: float
    ffnn_reg10_tau: float
    ffnn_reg10_eps: float
    ffnn_reg10_layers: str
    ffnn_reg10_use_tanh_proxy: bool
    ffnn_reg10_ramp_start_epoch: int
    ffnn_reg10_ramp_epochs: int
    ffnn_reg_erase: bool
    ffnn_reg_erase_weight: float
    ffnn_reg_erase_tau: float
    ffnn_reg_erase_eps: float
    ffnn_reg_erase_layers: str
    ffnn_reg_erase_use_tanh_proxy: bool
    ffnn_reg_erase_ramp_start_epoch: int
    ffnn_reg_erase_ramp_epochs: int
    resnet_pool_size: int
    resnet_base_width: int
    resnet_width_mult: int
    resnet_blocks_per_stage: int
    resnet_stage_blocks: list[int]
    resnet_branch_beta: float
    vit_patch_size: int
    vit_embed_dim: int
    vit_depth: int
    vit_num_heads: int
    vit_mlp_ratio: float
    vit_dropout: float
    vit_token_indices: Optional[list[int]]
    theory_rho_m_assumed: float
    theory_nu_floor: float
    output_path: str
    active_sign_entropy_threshold_bits: float = 0.01
    active_sign_knn_k: int = 5
    active_sign_informative_var_c_threshold: float = 0.01
    active_sign_entropy_threshold_sweep_min_bits: float = 0.01
    active_sign_entropy_threshold_sweep_max_bits: float = 0.5
    active_sign_entropy_threshold_sweep_num_points: int = 10
    vit_auto_lr_scaling: bool = False
    vit_lr_reference_width: int = 1024
    vit_lr_reference_depth: int = 6
    vit_lr_width_power: float = 1.0
    vit_lr_depth_power: float = 0.5
    vit_lr_scale_min: float = 0.125
    vit_lr_scale_max: float = 1.0
    vit_auto_batch_scaling: bool = False
    vit_batch_reference_width: int = 1024
    vit_batch_reference_depth: int = 6
    vit_batch_width_power: float = 1.0
    vit_batch_depth_power: float = 0.5
    vit_batch_size_min: int = 8
    vit_eval_batch_size_min: int = 16
    gradient_clip_norm: float = 0.0
    projected_sign_knn_dim: int = 512
    projected_sign_knn_repeats: int = 5
    projected_sign_knn_input_block_size: int = 4096
    compute_magnitude_knn: bool = False
    magnitude_knn_metric: str = "euclidean"
    magnitude_knn_standardize: bool = True
    magnitude_last_layer_spans: list[int] | None = None
    magnitude_knn_test_chunk_size: int = 1024
    magnitude_knn_train_block_size: int = 8192
    save_epoch: bool = False
    save_final_model: bool = False


def normalize_metric_k_values(raw_values: Any, *, default: list[int]) -> list[int]:
    values = raw_values if raw_values is not None else default
    if not isinstance(values, (list, tuple)):
        values = [values]
    normalized: list[int] = []
    seen: set[int] = set()
    for item in values:
        k = int(item)
        if k <= 0 or k in seen:
            continue
        normalized.append(k)
        seen.add(k)
    if not normalized:
        raise ValueError("Expected at least one positive k value")
    normalized.sort()
    return normalized

def _resolve_sweep_values(
    config: dict[str, Any],
    dataset_overrides: dict[str, Any],
    *,
    list_key: str,
    scalar_key: str,
    cast: Callable[[Any], int | float],
) -> list[int | float]:
    raw_values = dataset_overrides.get(list_key, config.get(list_key))
    if raw_values is None:
        return [cast(dataset_overrides.get(scalar_key, config[scalar_key]))]
    if isinstance(raw_values, (list, tuple)):
        values = [cast(item) for item in raw_values]
    else:
        values = [cast(raw_values)]
    deduped: list[int | float] = []
    seen: set[int | float] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def resolve_family_architecture_grid(
    config: dict[str, Any],
    dataset_overrides: dict[str, Any],
    family: str,
) -> dict[str, Any]:
    config_grid = config.get("architecture_grid", {})
    if config_grid is None:
        config_grid = {}
    if not isinstance(config_grid, dict):
        raise ValueError("architecture_grid must be a mapping when provided")

    family_grid = config_grid.get(family, {})
    if family_grid is None:
        family_grid = {}
    if not isinstance(family_grid, dict):
        raise ValueError(f"architecture_grid.{family} must be a mapping")

    override_grid = dataset_overrides.get("architecture_grid", {})
    if override_grid is None:
        override_grid = {}
    if not isinstance(override_grid, dict):
        raise ValueError(f"profile_overrides.{family}.<dataset>.architecture_grid must be a mapping")

    merged = dict(family_grid)
    merged.update(override_grid)
    return merged


def resolve_resnet_stage_layouts_from_grid(family_grid: dict[str, Any]) -> list[list[int]]:
    raw_layouts = family_grid.get("stage_layouts")
    if raw_layouts is None:
        return []
    if not isinstance(raw_layouts, (list, tuple)):
        raise ValueError("architecture_grid.resnet18_scaled.stage_layouts must be a list")
    layouts: list[list[int]] = []
    for raw_layout in raw_layouts:
        if not isinstance(raw_layout, (list, tuple)):
            raise ValueError("Each resnet stage layout must be a 4-element list")
        stage_blocks = [int(item) for item in raw_layout]
        if len(stage_blocks) != 4:
            raise ValueError("Each resnet stage layout must contain exactly 4 stage counts")
        if any(item < 0 for item in stage_blocks):
            raise ValueError("ResNet stage layout entries must be non-negative")
        if sum(stage_blocks) <= 0:
            raise ValueError("Each ResNet stage layout must contain at least one non-zero block count")
        layouts.append(stage_blocks)
    return layouts


def depth_to_resnet_stage_layout(total_blocks: int) -> list[int]:
    if total_blocks <= 0:
        raise ValueError("ResNet depth must be positive")
    stage_blocks = [0, 0, 0, 0]
    for index in range(int(total_blocks)):
        stage_blocks[index % 4] += 1
    return stage_blocks


def resolve_resnet_stage_layouts_from_depths(family_grid: dict[str, Any]) -> list[list[int]] | None:
    raw_depths = family_grid.get("depths")
    if raw_depths is None:
        return None
    if not isinstance(raw_depths, (list, tuple)):
        raise ValueError("architecture_grid.resnet18_scaled.depths must be a list")
    layouts: list[list[int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for raw_depth in raw_depths:
        depth = int(raw_depth)
        if depth <= 0:
            raise ValueError("ResNet depths must be positive")
        layout = depth_to_resnet_stage_layout(depth)
        key = tuple(layout)
        if key in seen:
            continue
        seen.add(key)
        layouts.append(layout)
    return layouts


def resolve_resnet_width_mults_from_grid(
    family_grid: dict[str, Any],
    *,
    base_width: int,
) -> list[int] | None:
    raw_widths = family_grid.get("widths")
    if raw_widths is None:
        return None
    if not isinstance(raw_widths, (list, tuple)):
        raise ValueError("architecture_grid.resnet18_scaled.widths must be a list")
    values: list[int] = []
    seen: set[int] = set()
    for raw_width in raw_widths:
        width = int(raw_width)
        if width <= 0:
            raise ValueError("ResNet widths must be positive")
        if width % int(base_width) != 0:
            raise ValueError(
                f"ResNet widths must be divisible by resnet_base_width={int(base_width)}"
            )
        width_mult = width // int(base_width)
        if width_mult in seen:
            continue
        seen.add(width_mult)
        values.append(width_mult)
    return values


def standard_resnet_stage_blocks(family: str) -> list[int]:
    normalized = str(family).lower()
    if normalized in {"resnet18", "resnet18_scaled"}:
        return [2, 2, 2, 2]
    if normalized in {"resnet34", "resnet50"}:
        return [3, 4, 6, 3]
    raise ValueError(f"Unsupported ResNet family '{family}'")


def resolve_resnet_stage_blocks(
    config: dict[str, Any],
    dataset_overrides: dict[str, Any],
    default_blocks_per_stage: int,
) -> list[int]:
    raw_stage_blocks = dataset_overrides.get("resnet_stage_blocks", config.get("resnet_stage_blocks"))
    if raw_stage_blocks is None:
        return [int(default_blocks_per_stage)] * 4
    if not isinstance(raw_stage_blocks, (list, tuple)):
        raise ValueError("resnet_stage_blocks must be a 4-element list when provided")
    stage_blocks = [int(item) for item in raw_stage_blocks]
    if len(stage_blocks) != 4:
        raise ValueError("resnet_stage_blocks must contain exactly 4 stage counts")
    if any(item < 0 for item in stage_blocks):
        raise ValueError("resnet_stage_blocks entries must be non-negative")
    if sum(stage_blocks) <= 0:
        raise ValueError("resnet_stage_blocks must contain at least one non-zero block count")
    return stage_blocks


def resnet_architecture_metadata(base_width: int, width_mult: int, stage_blocks: list[int]) -> dict[str, object]:
    depth = int(sum(int(item) for item in stage_blocks))
    width = int(base_width) * int(width_mult)
    return {
        "arch_width": width,
        "arch_depth": depth,
        "arch_width_name": "width",
        "arch_depth_name": "blocks",
        "arch_label": f"w{width}_d{depth}",
    }


def architecture_metadata_from_spec(spec: ExperimentSpec) -> dict[str, object]:
    if spec.family == "ffnn":
        width = int(spec.ffnn_hidden_dim)
        depth = int(spec.ffnn_depth)
        return {
            "arch_width": width,
            "arch_depth": depth,
            "arch_width_name": "hidden_dim",
            "arch_depth_name": "depth",
            "arch_label": f"w{width}_d{depth}",
        }
    if spec.family == "vit":
        width = int(spec.vit_embed_dim)
        depth = int(spec.vit_depth)
        return {
            "arch_width": width,
            "arch_depth": depth,
            "arch_width_name": "embed_dim",
            "arch_depth_name": "depth",
            "arch_label": f"w{width}_d{depth}",
        }
    if spec.family.startswith("resnet"):
        if spec.family == "resnet18_scaled":
            return resnet_architecture_metadata(int(spec.resnet_base_width), int(spec.resnet_width_mult), list(spec.resnet_stage_blocks))
        return resnet_architecture_metadata(64, 1, standard_resnet_stage_blocks(spec.family))
    return {
        "arch_width": 0,
        "arch_depth": 0,
        "arch_width_name": "width",
        "arch_depth_name": "depth",
        "arch_label": "w0_d0",
    }


def experiment_size_priority(spec: ExperimentSpec) -> tuple[int, int, int]:
    arch = architecture_metadata_from_spec(spec)
    width = int(arch["arch_width"])
    depth = int(arch["arch_depth"])
    # Use a simple architecture-agnostic proxy that strongly favors wider models
    # while still preferring deeper ones within the same width scale.
    size_proxy = depth * width * width
    return size_proxy, width, depth


def experiment_queue_sort_key(spec: ExperimentSpec) -> tuple[int, int, int, str, str, int, str, int]:
    size_proxy, width, depth = experiment_size_priority(spec)
    return (
        -size_proxy,
        -width,
        -depth,
        str(spec.family),
        str(spec.dataset),
        int(spec.subset_size),
        str(spec.activation),
        int(spec.seed),
    )


def architecture_metadata_from_result(item: dict[str, object]) -> dict[str, object]:
    family = str(item["family"])
    if "arch_width" in item and "arch_depth" in item and "arch_label" in item:
        return {
            "arch_width": int(item["arch_width"]),
            "arch_depth": int(item["arch_depth"]),
            "arch_width_name": str(item.get("arch_width_name", "width")),
            "arch_depth_name": str(item.get("arch_depth_name", "depth")),
            "arch_label": str(item["arch_label"]),
        }

    hyperparameters = item.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        hyperparameters = {}

    if family == "ffnn":
        width = int(hyperparameters["ffnn_hidden_dim"])
        depth = int(hyperparameters["ffnn_depth"])
        return {
            "arch_width": width,
            "arch_depth": depth,
            "arch_width_name": "hidden_dim",
            "arch_depth_name": "depth",
            "arch_label": f"w{width}_d{depth}",
        }
    if family == "vit":
        width = int(hyperparameters["vit_embed_dim"])
        depth = int(hyperparameters["vit_depth"])
        return {
            "arch_width": width,
            "arch_depth": depth,
            "arch_width_name": "embed_dim",
            "arch_depth_name": "depth",
            "arch_label": f"w{width}_d{depth}",
        }
    if family.startswith("resnet"):
        stage_blocks_raw = hyperparameters.get("resnet_stage_blocks")
        if isinstance(stage_blocks_raw, list) and stage_blocks_raw:
            stage_blocks = [int(item) for item in stage_blocks_raw]
        elif "resnet_blocks_per_stage" in hyperparameters:
            stage_blocks = [int(hyperparameters["resnet_blocks_per_stage"])] * 4
        else:
            stage_blocks = standard_resnet_stage_blocks(family)
        width_mult = int(hyperparameters.get("resnet_width_mult", 1))
        base_width = int(hyperparameters.get("resnet_base_width", 64))
        return resnet_architecture_metadata(base_width, width_mult, stage_blocks)
    return {
        "arch_width": 0,
        "arch_depth": 0,
        "arch_width_name": "width",
        "arch_depth_name": "depth",
        "arch_label": "w0_d0",
    }


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), -torch.ones_like(x))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(path)


def activation_name_to_module(name: str) -> nn.Module:
    normalized = str(name).strip().lower()
    if normalized == "relu":
        return nn.ReLU(inplace=False)
    if normalized == "silu":
        return nn.SiLU(inplace=False)
    if normalized == "gelu":
        return nn.GELU()
    if normalized == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation '{name}'")


def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    normalized = str(activation).strip().lower()
    if normalized == "relu":
        return F.relu(x)
    if normalized == "silu":
        return F.silu(x)
    if normalized == "gelu":
        return F.gelu(x)
    if normalized == "tanh":
        return torch.tanh(x)
    raise ValueError(f"Unsupported activation '{activation}'")


def replace_activations(module: nn.Module, activation: str) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.ReLU):
            setattr(module, name, activation_name_to_module(activation))
        else:
            replace_activations(child, activation)


def build_dataset(dataset_name: str, family: str) -> tuple[Dataset[Any], Dataset[Any], int, int, int]:
    dataset = str(dataset_name).lower()
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'")

    image_size = 28 if dataset == "mnist" else 32
    if dataset == "mnist":
        mean, std = (0.1307,), (0.3081,)
        in_channels = 1
        num_classes = 10
    elif dataset == "svhn":
        mean, std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
        in_channels = 3
        num_classes = 10
    elif dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        in_channels = 3
        num_classes = 10
    else:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        in_channels = 3
        num_classes = 100

    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    root = str(ROOT / "data")

    if dataset == "mnist":
        train_ds = datasets.MNIST(root=root, train=True, transform=test_transform, download=True)
        test_ds = datasets.MNIST(root=root, train=False, transform=test_transform, download=True)
    elif dataset == "svhn":
        train_ds = datasets.SVHN(root=root, split="train", transform=test_transform, download=True)
        test_ds = datasets.SVHN(root=root, split="test", transform=test_transform, download=True)
    elif dataset == "cifar10":
        train_ds = datasets.CIFAR10(root=root, train=True, transform=test_transform, download=True)
        test_ds = datasets.CIFAR10(root=root, train=False, transform=test_transform, download=True)
    else:
        train_ds = datasets.CIFAR100(root=root, train=True, transform=test_transform, download=True)
        test_ds = datasets.CIFAR100(root=root, train=False, transform=test_transform, download=True)

    return train_ds, test_ds, in_channels, num_classes, image_size


def build_training_transform(dataset_name: str, family: str, image_size: int) -> transforms.Compose | None:
    dataset = str(dataset_name).lower()
    normalized_family = str(family).lower()
    if dataset == "mnist":
        return None

    stats = {
        "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    }
    if dataset not in stats:
        return None

    mean, std = stats[dataset]
    if normalized_family.startswith("resnet") or normalized_family == "vit":
        train_ops: list[transforms.Transform] = [transforms.RandomCrop(image_size, padding=4)]
        if dataset != "svhn":
            train_ops.append(transforms.RandomHorizontalFlip())
        train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return transforms.Compose(train_ops)
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def build_training_subset(base_subset: Subset[Any], dataset_name: str, family: str, image_size: int) -> Subset[Any]:
    train_transform = build_training_transform(dataset_name, family, image_size)
    if train_transform is None:
        return base_subset

    augmented_dataset = copy.copy(base_subset.dataset)
    if not hasattr(augmented_dataset, "transform"):
        return base_subset
    augmented_dataset.transform = train_transform
    return Subset(augmented_dataset, list(base_subset.indices))


def sample_subset(dataset: Dataset[Any], subset_size: int, seed: int) -> Subset[Any]:
    if subset_size > len(dataset):
        raise ValueError(f"subset_size={subset_size} exceeds dataset size {len(dataset)}")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


def build_loader(dataset: Dataset[Any], batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


class ExperimentFFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.activation = activation
        self.num_classes = num_classes

        layers: list[nn.Linear] = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            if activation == "tanh":
                nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            dim = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(dim, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            hidden = apply_activation(layer(hidden), self.activation)
        return self.output_layer(hidden)

    def forward_with_hidden_states(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        hidden = x.view(x.size(0), -1)
        preactivations: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = []
        for layer in self.hidden_layers:
            preactivation = layer(hidden)
            preactivations.append(preactivation)
            hidden = apply_activation(preactivation, self.activation)
            hidden_states.append(hidden)
        return self.output_layer(hidden), preactivations, hidden_states

    def forward_with_preactivations(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, preactivations, _hidden_states = self.forward_with_hidden_states(x)
        return logits, preactivations


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float, activation: str) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            activation_name_to_module(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformerSmall(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout, activation)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(tokens.size(0), -1, -1)
        hidden = torch.cat([cls_token, tokens], dim=1)
        hidden = self.pos_drop(hidden + self.pos_embed)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.norm(hidden)
        return self.head(hidden[:, 0])


class ScaledBasicBlock(BasicBlock):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        *,
        activation: str,
        branch_scale: float,
        norm_layer: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__(
            inplanes,
            planes,
            stride=stride,
            downsample=downsample,
            groups=1,
            base_width=64,
            dilation=1,
            norm_layer=norm_layer,
        )
        self.relu = activation_name_to_module(activation)
        self.branch_scale = float(branch_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = identity + self.branch_scale * out
        out = self.relu(out)
        return out


class ScaledResNet18(ResNet):
    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        activation: str,
        base_width: int,
        width_mult: int,
        stage_blocks: list[int],
        branch_beta: float,
    ) -> None:
        nn.Module.__init__(self)
        self._norm_layer = nn.BatchNorm2d
        self.base_stage_width = int(base_width)
        self.inplanes = self.base_stage_width * int(width_mult)
        self.dilation = 1
        self.groups = 1
        self.base_width = 64
        self.num_classes = int(num_classes)
        self.width_mult = int(width_mult)
        self.stage_blocks = [int(item) for item in stage_blocks]
        self.total_blocks = int(sum(self.stage_blocks))
        branch_scale = float(branch_beta) / math.sqrt(float(max(self.total_blocks, 1)))
        stage_widths = [
            self.base_stage_width * self.width_mult,
            2 * self.base_stage_width * self.width_mult,
            4 * self.base_stage_width * self.width_mult,
            8 * self.base_stage_width * self.width_mult,
        ]

        self.conv1 = nn.Conv2d(in_channels, stage_widths[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = self._norm_layer(stage_widths[0])
        self.relu = activation_name_to_module(activation)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_scaled_layer(stage_widths[0], self.stage_blocks[0], stride=1, activation=activation, branch_scale=branch_scale)
        self.layer2 = self._make_scaled_layer(stage_widths[1], self.stage_blocks[1], stride=2, activation=activation, branch_scale=branch_scale)
        self.layer3 = self._make_scaled_layer(stage_widths[2], self.stage_blocks[2], stride=2, activation=activation, branch_scale=branch_scale)
        self.layer4 = self._make_scaled_layer(stage_widths[3], self.stage_blocks[3], stride=2, activation=activation, branch_scale=branch_scale)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # The classifier input must match the deepest stage that actually exists.
        self.fc = nn.Linear(self.inplanes, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def _make_scaled_layer(
        self,
        planes: int,
        blocks: int,
        *,
        stride: int,
        activation: str,
        branch_scale: float,
    ) -> nn.Sequential:
        if int(blocks) <= 0:
            return nn.Sequential()

        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * ScaledBasicBlock.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * ScaledBasicBlock.expansion, stride),
                self._norm_layer(planes * ScaledBasicBlock.expansion),
            )

        layers: list[nn.Module] = [
            ScaledBasicBlock(
                self.inplanes,
                planes,
                stride=stride,
                downsample=downsample,
                activation=activation,
                branch_scale=branch_scale,
                norm_layer=self._norm_layer,
            )
        ]
        self.inplanes = planes * ScaledBasicBlock.expansion
        for _ in range(1, int(blocks)):
            layers.append(
                ScaledBasicBlock(
                    self.inplanes,
                    planes,
                    activation=activation,
                    branch_scale=branch_scale,
                    norm_layer=self._norm_layer,
                )
            )
        return nn.Sequential(*layers)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)


@torch.no_grad()
def extract_last_linear_head_batch(
    model: nn.Module,
    x: torch.Tensor,
    *,
    family: str,
    theory_variant: str = "default",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if family == "ffnn":
        artifacts = extract_ffnn_gates(model, x)
        last_layer = artifacts.layers[-1]
        features = last_layer.activation.to(torch.float32)
        signs = last_layer.sign.to(torch.float32)
        return signs, features.abs(), artifacts.logits.to(torch.float32)

    if family == "vit":
        if not isinstance(model, VisionTransformerSmall):
            raise TypeError("Expected VisionTransformerSmall for family='vit'")
        tokens = model.patch_embed(x).flatten(2).transpose(1, 2)
        cls_token = model.cls_token.expand(tokens.size(0), -1, -1)
        hidden = torch.cat([cls_token, tokens], dim=1)
        hidden = model.pos_drop(hidden + model.pos_embed)
        for block in model.blocks:
            hidden = block(hidden)
        features = model.norm(hidden)[:, 0].to(torch.float32)
        logits = model.head(features).to(torch.float32)
        return torch.where(features > 0, torch.ones_like(features), -torch.ones_like(features)), features.abs(), logits

    if family.startswith("resnet"):
        if theory_variant == "pre_avgpool":
            artifacts = extract_basicblock_resnet_gates(model, x)
            if not artifacts.blocks:
                raise RuntimeError("Expected at least one residual block for ResNet pre-avgpool theory variant")
            last_block = artifacts.blocks[-1]
            residual_sum = last_block.residual_sum.to(torch.float32)
            block_output = last_block.output_activation.to(torch.float32)
            return (
                torch.where(residual_sum > 0, torch.ones_like(residual_sum), -torch.ones_like(residual_sum)).flatten(1),
                block_output.abs().flatten(1),
                artifacts.logits.to(torch.float32),
            )
        if not all(hasattr(model, attr) for attr in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc")):
            raise TypeError("Expected a ResNet-like model exposing conv1/bn1/relu/maxpool/layer1-4/avgpool/fc")
        hidden = model.conv1(x)
        hidden = model.bn1(hidden)
        hidden = model.relu(hidden)
        hidden = model.maxpool(hidden)
        hidden = model.layer1(hidden)
        hidden = model.layer2(hidden)
        hidden = model.layer3(hidden)
        hidden = model.layer4(hidden)
        hidden = model.avgpool(hidden)
        features = torch.flatten(hidden, 1).to(torch.float32)
        logits = model.fc(features).to(torch.float32)
        return torch.where(features > 0, torch.ones_like(features), -torch.ones_like(features)), features.abs(), logits

    raise ValueError(f"Unsupported family '{family}' for last-layer theory extraction")


def classifier_weight_bias(
    model: nn.Module,
    family: str,
    *,
    theory_variant: str = "default",
    feature_dim_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if family == "ffnn":
        layer = model.output_layer
    elif family == "vit":
        layer = model.head
    elif family.startswith("resnet"):
        layer = model.fc
    else:
        raise ValueError(f"Unsupported family '{family}' for last-layer theory extraction")
    if not isinstance(layer, nn.Linear):
        raise TypeError(f"Expected final classifier layer to be nn.Linear, got {type(layer).__name__}")
    weight = layer.weight.detach().cpu().numpy().astype(np.float32)
    bias = layer.bias.detach().cpu().numpy().astype(np.float32)

    if family.startswith("resnet") and theory_variant == "pre_avgpool":
        if feature_dim_override is None:
            raise ValueError("feature_dim_override is required for ResNet pre_avgpool theory variant")
        in_features = int(layer.in_features)
        if feature_dim_override % in_features != 0:
            raise ValueError(
                f"feature_dim_override={feature_dim_override} is not divisible by classifier input size {in_features}"
            )
        spatial_factor = feature_dim_override // in_features
        weight = np.repeat(weight / float(spatial_factor), spatial_factor, axis=1).astype(np.float32, copy=False)

    return weight, bias


def build_model(spec: ExperimentSpec, in_channels: int, num_classes: int, image_size: int) -> nn.Module:
    if spec.family == "ffnn":
        return ExperimentFFNN(
            input_dim=in_channels * image_size * image_size,
            hidden_dim=spec.ffnn_hidden_dim,
            depth=spec.ffnn_depth,
            activation=spec.activation,
            num_classes=num_classes,
        )
    if spec.family in {"resnet18", "resnet50"}:
        model = resnet18(weights=None, num_classes=num_classes) if spec.family == "resnet18" else resnet50(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        replace_activations(model, spec.activation)
        return model
    if spec.family == "resnet18_scaled":
        return ScaledResNet18(
            in_channels=in_channels,
            num_classes=num_classes,
            activation=spec.activation,
            base_width=spec.resnet_base_width,
            width_mult=spec.resnet_width_mult,
            stage_blocks=list(spec.resnet_stage_blocks),
            branch_beta=spec.resnet_branch_beta,
        )
    if spec.family == "vit":
        return VisionTransformerSmall(
            image_size=image_size,
            patch_size=spec.vit_patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=spec.vit_embed_dim,
            depth=spec.vit_depth,
            num_heads=spec.vit_num_heads,
            mlp_ratio=spec.vit_mlp_ratio,
            dropout=spec.vit_dropout,
            activation=spec.activation,
        )
    raise ValueError(f"Unsupported family '{spec.family}'")


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


def parse_ffnn_reg10_layers(spec: str, depth: int) -> list[int]:
    resolved = spec.strip().lower()
    if resolved == "all":
        return list(range(depth))
    if resolved == "last":
        return [depth - 1]
    layers: list[int] = []
    for token in resolved.split(","):
        token = token.strip()
        if not token:
            continue
        idx = int(token) - 1
        if idx < 0 or idx >= depth:
            raise ValueError(f"Invalid FFNN Reg10 layer id '{token}' for depth={depth}")
        layers.append(idx)
    if not layers:
        raise ValueError("FFNN Reg10 layers resolved to an empty set")
    return sorted(set(layers))


def compute_ffnn_reg10_loss(
    preacts_by_layer: list[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: list[int],
    tau: float,
    eps: float,
    use_tanh_proxy: bool,
) -> torch.Tensor:
    proxy_fn = torch.tanh if use_tanh_proxy else torch.sigmoid
    gate_parts = [proxy_fn(preacts_by_layer[idx] / max(float(tau), 1.0e-8)) for idx in layer_indices]
    gates = torch.cat(gate_parts, dim=1)
    gates = gates / (gates.norm(dim=1, keepdim=True) + float(eps))

    total = gates.new_tensor(0.0)
    pair_count = 0
    for cls in torch.unique(labels):
        indices = torch.where(labels == cls)[0]
        n = int(indices.numel())
        if n <= 1:
            continue
        cls_gates = gates[indices]
        sim_sq = (cls_gates @ cls_gates.T).square()
        total = total + (sim_sq.sum() - torch.diagonal(sim_sq).sum())
        pair_count += n * (n - 1)
    if pair_count == 0:
        return gates.new_tensor(0.0)
    return total / float(pair_count)


def compute_ffnn_reg_erase_loss(
    preacts_by_layer: list[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: list[int],
    tau: float,
    eps: float,
    use_tanh_proxy: bool,
) -> torch.Tensor:
    proxy_fn = torch.tanh if use_tanh_proxy else torch.sigmoid
    sign_parts = [proxy_fn(preacts_by_layer[idx] / max(float(tau), 1.0e-8)) for idx in layer_indices]
    signs = torch.cat(sign_parts, dim=1)
    signs = signs / (signs.norm(dim=1, keepdim=True) + float(eps))

    global_centroid = signs.mean(dim=0)
    total = signs.new_tensor(0.0)
    for cls in torch.unique(labels):
        indices = torch.where(labels == cls)[0]
        if int(indices.numel()) == 0:
            continue
        class_centroid = signs[indices].mean(dim=0)
        total = total + (class_centroid - global_centroid).square().sum()
    return total


def compute_ffnn_reg10_strength(epoch: int, spec: ExperimentSpec) -> float:
    if not bool(spec.ffnn_reg10):
        return 0.0
    start_epoch = int(spec.ffnn_reg10_ramp_start_epoch)
    ramp_epochs = int(spec.ffnn_reg10_ramp_epochs)
    if epoch <= start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return float(spec.ffnn_reg10_weight)
    ramp_progress = float(epoch - start_epoch) / float(ramp_epochs)
    ramp = min(1.0, max(0.0, ramp_progress))
    return float(spec.ffnn_reg10_weight) * ramp


def compute_ffnn_reg_erase_strength(epoch: int, spec: ExperimentSpec) -> float:
    if not bool(spec.ffnn_reg_erase):
        return 0.0
    start_epoch = int(spec.ffnn_reg_erase_ramp_start_epoch)
    ramp_epochs = int(spec.ffnn_reg_erase_ramp_epochs)
    if epoch <= start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return float(spec.ffnn_reg_erase_weight)
    ramp_progress = float(epoch - start_epoch) / float(ramp_epochs)
    ramp = min(1.0, max(0.0, ramp_progress))
    return float(spec.ffnn_reg_erase_weight) * ramp


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader | None,
    device: torch.device,
    spec: ExperimentSpec,
    epoch_eval_callback: Optional[Callable[[int, float, float], Optional[dict[str, object]]]] = None,
) -> dict[str, object]:
    model.to(device)
    lr, lr_scale = compute_effective_learning_rate(spec)
    optimizer_name = str(spec.optimizer).strip().lower()
    if optimizer_name == "adamw":
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=spec.weight_decay)
    elif optimizer_name == "sgd":
        optimizer = SGD(model.parameters(), lr=lr, momentum=spec.momentum, weight_decay=spec.weight_decay, nesterov=True)
    else:
        raise ValueError(f"Unsupported optimizer '{spec.optimizer}'")

    scheduler = None
    scheduler_name = str(spec.scheduler).strip().lower()
    if scheduler_name == "cosine":
        warmup_epochs = max(int(spec.warmup_epochs), 0)
        total_epochs = max(int(spec.max_epochs), 1)
        min_lr = float(spec.min_lr)
        min_lr_ratio = min_lr / lr if lr > 0 else 0.0

        def lr_lambda(epoch_index: int) -> float:
            if warmup_epochs > 0 and epoch_index < warmup_epochs:
                return float(epoch_index + 1) / float(warmup_epochs)
            if total_epochs <= warmup_epochs:
                return min_lr_ratio
            progress = float(epoch_index - warmup_epochs + 1) / float(total_epochs - warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    elif scheduler_name not in {"none", ""}:
        raise ValueError(f"Unsupported scheduler '{spec.scheduler}'")

    use_amp = (not spec.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    eval_every_epochs = max(int(spec.eval_every_epochs), 1)
    log_every_epochs = max(int(spec.log_every_epochs), 1)
    use_ffnn_reg10 = spec.family == "ffnn" and bool(spec.ffnn_reg10)
    use_ffnn_reg_erase = spec.family == "ffnn" and bool(spec.ffnn_reg_erase)
    ffnn_reg10_layers = parse_ffnn_reg10_layers(str(spec.ffnn_reg10_layers), int(spec.ffnn_depth)) if use_ffnn_reg10 else []
    ffnn_reg_erase_layers = (
        parse_ffnn_reg10_layers(str(spec.ffnn_reg_erase_layers), int(spec.ffnn_depth)) if use_ffnn_reg_erase else []
    )

    train_accuracy = 0.0
    test_accuracy = 0.0
    epochs_trained = 0
    last_reg10_strength = 0.0
    last_reg_erase_strength = 0.0
    eval_history: list[dict[str, object]] = []
    for epoch in range(1, spec.max_epochs + 1):
        model.train()
        reg10_strength = compute_ffnn_reg10_strength(epoch, spec) if use_ffnn_reg10 else 0.0
        reg_erase_strength = compute_ffnn_reg_erase_strength(epoch, spec) if use_ffnn_reg_erase else 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if use_ffnn_reg10 or use_ffnn_reg_erase:
                    if not isinstance(model, ExperimentFFNN):
                        raise TypeError("FFNN regularizers require ExperimentFFNN")
                    logits, preacts_by_layer = model.forward_with_preactivations(x)
                else:
                    logits = model(x)
                    preacts_by_layer = []
                reg10_loss = None
                if use_ffnn_reg10:
                    reg10_loss = compute_ffnn_reg10_loss(
                        preacts_by_layer=preacts_by_layer,
                        labels=y,
                        layer_indices=ffnn_reg10_layers,
                        tau=float(spec.ffnn_reg10_tau),
                        eps=float(spec.ffnn_reg10_eps),
                        use_tanh_proxy=bool(spec.ffnn_reg10_use_tanh_proxy),
                    )
                reg_erase_loss = None
                if use_ffnn_reg_erase:
                    reg_erase_loss = compute_ffnn_reg_erase_loss(
                        preacts_by_layer=preacts_by_layer,
                        labels=y,
                        layer_indices=ffnn_reg_erase_layers,
                        tau=float(spec.ffnn_reg_erase_tau),
                        eps=float(spec.ffnn_reg_erase_eps),
                        use_tanh_proxy=bool(spec.ffnn_reg_erase_use_tanh_proxy),
                    )
                loss = F.cross_entropy(logits, y, label_smoothing=float(spec.label_smoothing))
                if reg10_loss is not None:
                    loss = loss + reg10_strength * reg10_loss
                if reg_erase_loss is not None:
                    loss = loss + reg_erase_strength * reg_erase_loss
            scaler.scale(loss).backward()
            if float(spec.gradient_clip_norm) > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(spec.gradient_clip_norm))
            scaler.step(optimizer)
            scaler.update()

        epochs_trained = epoch
        last_reg10_strength = float(reg10_strength)
        last_reg_erase_strength = float(reg_erase_strength)
        if scheduler is not None:
            scheduler.step()
        should_evaluate = (
            epoch == 1
            or epoch % eval_every_epochs == 0
            or (use_ffnn_reg_erase and epoch % 10 == 0)
            or epoch == spec.max_epochs
        )
        if should_evaluate:
            train_accuracy = evaluate_accuracy(model, train_eval_loader, device)
            if test_loader is not None:
                test_accuracy = evaluate_accuracy(model, test_loader, device)
            if epoch_eval_callback is not None:
                history_entry = epoch_eval_callback(epoch, train_accuracy, test_accuracy)
                if history_entry is not None:
                    eval_history.append(history_entry)
            should_log = epoch % log_every_epochs == 0 or epoch == 1 or epoch == spec.max_epochs
            if use_ffnn_reg_erase and epoch % 10 == 0:
                should_log = True
            if should_log:
                print(
                    f"[train] family={spec.family} dataset={spec.dataset} activation={spec.activation} "
                    f"seed={spec.seed} epoch={epoch}/{spec.max_epochs} "
                    f"train_error={1.0 - train_accuracy:.4f} test_error={1.0 - test_accuracy:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.6g} "
                    f"ffnn_reg10_strength={reg10_strength:.6g} "
                    f"ffnn_reg_erase_strength={reg_erase_strength:.6g}",
                    flush=True,
                )
            if train_accuracy >= float(spec.early_stop_train_accuracy):
                break

    if epochs_trained > 0 and epochs_trained % eval_every_epochs != 0 and epochs_trained != 1:
        train_accuracy = evaluate_accuracy(model, train_eval_loader, device)
        if test_loader is not None:
            test_accuracy = evaluate_accuracy(model, test_loader, device)
        if epoch_eval_callback is not None and (
            not eval_history or int(eval_history[-1].get("epoch", -1)) != int(epochs_trained)
        ):
            history_entry = epoch_eval_callback(epochs_trained, train_accuracy, test_accuracy)
            if history_entry is not None:
                eval_history.append(history_entry)

    return {
        "epochs_trained": float(epochs_trained),
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "learning_rate_scale": float(lr_scale),
        "ffnn_reg10_strength": float(last_reg10_strength),
        "ffnn_reg_erase_strength": float(last_reg_erase_strength),
        "eval_history": eval_history,
    }


def resolve_model_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_suffix(".pt")


def save_final_model_checkpoint(model: nn.Module, spec: ExperimentSpec, output_path: Path) -> Path:
    checkpoint_path = resolve_model_output_path(output_path)
    if checkpoint_path is None:
        raise ValueError("Expected an output path when saving the final model")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save(
        {
            "model_state": state_dict,
            "family": spec.family,
            "spec": asdict(spec),
            "output_json": str(output_path),
        },
        checkpoint_path,
    )
    return checkpoint_path


def reduce_resnet_sign_tensor(sign_tensor: torch.Tensor, pool_size: int) -> torch.Tensor:
    pooled = F.adaptive_avg_pool2d(sign_tensor.to(torch.float32), (pool_size, pool_size))
    return sign_minus(pooled).flatten(1)


def reduce_resnet_avg_tensor(tensor: torch.Tensor, pool_size: int) -> torch.Tensor:
    pooled = F.adaptive_avg_pool2d(tensor.to(torch.float32), (pool_size, pool_size))
    return pooled.flatten(1)


def tensor_to_sign_feature(tensor: torch.Tensor) -> torch.Tensor:
    return sign_minus(tensor).flatten(1)


def reduce_resnet_gate_tensor(tensor: torch.Tensor, pool_size: int) -> torch.Tensor:
    return sign_minus(reduce_resnet_avg_tensor(tensor, pool_size))


def compute_effective_learning_rate(spec: ExperimentSpec) -> tuple[float, float]:
    lr = float(spec.lr)
    if spec.activation == "tanh":
        lr *= float(spec.tanh_lr_scale)

    lr_scale = 1.0
    if spec.family == "ffnn" and bool(spec.ffnn_auto_lr_scaling):
        reference_width = max(int(spec.ffnn_lr_reference_width), 1)
        reference_depth = max(int(spec.ffnn_lr_reference_depth), 1)
        width_ratio = reference_width / max(int(spec.ffnn_hidden_dim), 1)
        depth_ratio = reference_depth / max(int(spec.ffnn_depth), 1)
        lr_scale = (width_ratio ** float(spec.ffnn_lr_width_power)) * (depth_ratio ** float(spec.ffnn_lr_depth_power))
        lr_scale = min(max(lr_scale, float(spec.ffnn_lr_scale_min)), float(spec.ffnn_lr_scale_max))
    elif spec.family == "vit" and bool(spec.vit_auto_lr_scaling):
        reference_width = max(int(spec.vit_lr_reference_width), 1)
        reference_depth = max(int(spec.vit_lr_reference_depth), 1)
        width_ratio = reference_width / max(int(spec.vit_embed_dim), 1)
        depth_ratio = reference_depth / max(int(spec.vit_depth), 1)
        lr_scale = (width_ratio ** float(spec.vit_lr_width_power)) * (depth_ratio ** float(spec.vit_lr_depth_power))
        lr_scale = min(max(lr_scale, float(spec.vit_lr_scale_min)), float(spec.vit_lr_scale_max))

    return lr * lr_scale, float(lr_scale)


def compute_effective_batch_sizes(spec: ExperimentSpec) -> tuple[int, int, float]:
    batch_size = int(spec.batch_size)
    eval_batch_size = int(spec.eval_batch_size)
    batch_scale = 1.0

    if spec.family == "vit" and bool(spec.vit_auto_batch_scaling):
        reference_width = max(int(spec.vit_batch_reference_width), 1)
        reference_depth = max(int(spec.vit_batch_reference_depth), 1)
        width_ratio = reference_width / max(int(spec.vit_embed_dim), 1)
        depth_ratio = reference_depth / max(int(spec.vit_depth), 1)
        batch_scale = (width_ratio ** float(spec.vit_batch_width_power)) * (depth_ratio ** float(spec.vit_batch_depth_power))
        batch_scale = min(batch_scale, 1.0)
        batch_size = min(
            batch_size,
            max(int(spec.vit_batch_size_min), int(math.floor(float(spec.batch_size) * batch_scale))),
        )
        eval_batch_size = min(
            eval_batch_size,
            max(int(spec.vit_eval_batch_size_min), int(math.floor(float(spec.eval_batch_size) * batch_scale))),
        )

    return max(batch_size, 1), max(eval_batch_size, 1), float(batch_scale)


def collect_tail_sign_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    family: str,
    max_saved_layers: int,
    resnet_pool_size: int,
    vit_token_indices: Optional[list[int]],
) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor, list[str]]:
    model.eval()
    feature_chunks: Optional[dict[str, list[list[torch.Tensor]]]] = None
    labels: list[torch.Tensor] = []
    layer_names: list[str] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            if family == "ffnn":
                artifacts = extract_ffnn_gates(model, x)
                batch_feature_map = {
                    "default": [layer.sign.flatten(1).to(torch.int8).cpu() for layer in artifacts.layers]
                }
                batch_names = [f"layer_{layer.layer_index}" for layer in artifacts.layers]
            elif family.startswith("resnet"):
                artifacts = extract_basicblock_resnet_gates(model, x)
                batch_feature_map = {
                    "default": [
                        torch.cat(
                            [
                                reduce_resnet_gate_tensor(block.branch_activation, resnet_pool_size),
                                reduce_resnet_gate_tensor(block.output_activation, resnet_pool_size),
                            ],
                            dim=1,
                        ).to(torch.int8).cpu()
                        for block in artifacts.blocks
                    ]
                }
                batch_names = [f"{block.block_name}:branch+output" for block in artifacts.blocks]
            elif family == "vit":
                artifacts = extract_vit_gates(model, x, token_indices=vit_token_indices)
                batch_feature_map = {
                    "block_output_sign": [block.output_sign.flatten(1).to(torch.int8).cpu() for block in artifacts.blocks],
                    "attention_residual_sign": [
                        block.attention_sign.flatten(1).to(torch.int8).cpu() for block in artifacts.blocks
                    ],
                    "mlp_hidden_sign": [block.mlp_hidden_sign.flatten(1).to(torch.int8).cpu() for block in artifacts.blocks],
                }
                batch_names = [f"block_{block.block_index}_output" for block in artifacts.blocks]
            else:
                raise ValueError(f"Unsupported family '{family}'")

            tail_feature_map = {
                feature_name: layers[-max_saved_layers:]
                for feature_name, layers in batch_feature_map.items()
            }
            tail_names = batch_names[-max_saved_layers:]
            if feature_chunks is None:
                feature_chunks = {
                    feature_name: [[] for _ in layers]
                    for feature_name, layers in tail_feature_map.items()
                }
                layer_names = tail_names
            for feature_name, layers in tail_feature_map.items():
                for idx, layer_feature in enumerate(layers):
                    feature_chunks[feature_name][idx].append(layer_feature)
            labels.append(y.to(torch.long).cpu())

    if feature_chunks is None:
        raise RuntimeError("Failed to collect any sign features")
    stacked = {
        feature_name: [torch.cat(chunks, dim=0) for chunks in layer_chunk_lists]
        for feature_name, layer_chunk_lists in feature_chunks.items()
    }
    return stacked, torch.cat(labels, dim=0), layer_names


def collect_tail_magnitude_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    family: str,
    max_saved_layers: int,
    resnet_pool_size: int,
    vit_token_indices: Optional[list[int]],
) -> tuple[dict[str, list[torch.Tensor]], torch.Tensor, list[str]]:
    model.eval()
    feature_chunks: Optional[dict[str, list[list[torch.Tensor]]]] = None
    labels: list[torch.Tensor] = []
    layer_names: list[str] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            if family == "ffnn":
                artifacts = extract_ffnn_gates(model, x)
                batch_feature_map = {
                    "default": [layer.magnitude.flatten(1).to(torch.float32).cpu() for layer in artifacts.layers]
                }
                batch_names = [f"layer_{layer.layer_index}" for layer in artifacts.layers]
            elif family.startswith("resnet"):
                artifacts = extract_basicblock_resnet_gates(model, x)
                batch_feature_map = {
                    "default": [
                        torch.cat(
                            [
                                reduce_resnet_avg_tensor(block.branch_magnitude, resnet_pool_size),
                                reduce_resnet_avg_tensor(block.output_magnitude, resnet_pool_size),
                            ],
                            dim=1,
                        ).to(torch.float32).cpu()
                        for block in artifacts.blocks
                    ]
                }
                batch_names = [f"{block.block_name}:branch+output" for block in artifacts.blocks]
            elif family == "vit":
                artifacts = extract_vit_gates(model, x, token_indices=vit_token_indices)
                batch_feature_map = {
                    "block_output_magnitude": [
                        block.output_magnitude.flatten(1).to(torch.float32).cpu() for block in artifacts.blocks
                    ],
                    "attention_residual_magnitude": [
                        block.attention_magnitude.flatten(1).to(torch.float32).cpu() for block in artifacts.blocks
                    ],
                    "mlp_hidden_magnitude": [
                        block.mlp_hidden_magnitude.flatten(1).to(torch.float32).cpu() for block in artifacts.blocks
                    ],
                }
                batch_names = [f"block_{block.block_index}_output" for block in artifacts.blocks]
            else:
                raise ValueError(f"Unsupported family '{family}'")

            tail_feature_map = {
                feature_name: layers[-max_saved_layers:]
                for feature_name, layers in batch_feature_map.items()
            }
            tail_names = batch_names[-max_saved_layers:]
            if feature_chunks is None:
                feature_chunks = {
                    feature_name: [[] for _ in layers]
                    for feature_name, layers in tail_feature_map.items()
                }
                layer_names = tail_names
            for feature_name, layers in tail_feature_map.items():
                for idx, layer_feature in enumerate(layers):
                    feature_chunks[feature_name][idx].append(layer_feature)
            labels.append(y.to(torch.long).cpu())

    if feature_chunks is None:
        raise RuntimeError("Failed to collect any magnitude features")
    stacked = {
        feature_name: [torch.cat(chunks, dim=0) for chunks in layer_chunk_lists]
        for feature_name, layer_chunk_lists in feature_chunks.items()
    }
    return stacked, torch.cat(labels, dim=0), layer_names


def collect_full_ffnn_sign_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor, list[str]]:
    model.eval()
    feature_chunks: Optional[list[list[torch.Tensor]]] = None
    labels: list[torch.Tensor] = []
    layer_names: list[str] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            artifacts = extract_ffnn_gates(model, x)
            batch_layers = [layer.sign.flatten(1).to(torch.int8).cpu() for layer in artifacts.layers]
            batch_names = [f"layer_{layer.layer_index}" for layer in artifacts.layers]
            if feature_chunks is None:
                feature_chunks = [[] for _ in batch_layers]
                layer_names = batch_names
            for idx, layer_feature in enumerate(batch_layers):
                feature_chunks[idx].append(layer_feature)
            labels.append(y.to(torch.long).cpu())

    if feature_chunks is None:
        raise RuntimeError("Failed to collect any FFNN sign features")
    return [torch.cat(chunks, dim=0) for chunks in feature_chunks], torch.cat(labels, dim=0), layer_names


def collect_full_vit_mlp_hidden_sign_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    vit_token_indices: Optional[list[int]],
) -> tuple[list[torch.Tensor], torch.Tensor, list[str]]:
    model.eval()
    feature_chunks: Optional[list[list[torch.Tensor]]] = None
    labels: list[torch.Tensor] = []
    layer_names: list[str] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            artifacts = extract_vit_gates(model, x, token_indices=vit_token_indices)
            batch_layers = [block.mlp_hidden_sign.flatten(1).to(torch.int8).cpu() for block in artifacts.blocks]
            batch_names = [f"block_{block.block_index}_mlp_hidden" for block in artifacts.blocks]
            if feature_chunks is None:
                feature_chunks = [[] for _ in batch_layers]
                layer_names = batch_names
            for idx, layer_feature in enumerate(batch_layers):
                feature_chunks[idx].append(layer_feature)
            labels.append(y.to(torch.long).cpu())

    if feature_chunks is None:
        raise RuntimeError("Failed to collect any ViT MLP hidden sign features")
    return [torch.cat(chunks, dim=0) for chunks in feature_chunks], torch.cat(labels, dim=0), layer_names


def majority_vote(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    ones = torch.ones_like(neighbor_labels, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, ones)
    return counts.argmax(dim=1)


def standardize_feature_pair(
    train_features: torch.Tensor,
    test_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
    return (
        ((train_features - mean) / std).to(torch.float32),
        ((test_features - mean) / std).to(torch.float32),
    )


def stable_text_seed(text: str) -> int:
    value = 17
    for byte in text.encode("utf-8"):
        value = ((value * 131) + int(byte)) % 2_147_483_647
    return max(value, 1)


def project_feature_matrix(
    features: torch.Tensor,
    target_dim: int,
    *,
    seed: int,
    input_block_size: int,
) -> tuple[torch.Tensor, int]:
    if features.ndim != 2:
        raise ValueError("Expected a 2D feature matrix for random projection")

    input_dim = int(features.size(1))
    requested_dim = int(target_dim)
    if requested_dim <= 0:
        raise ValueError("Random projection target_dim must be positive")

    effective_dim = min(requested_dim, input_dim)
    if effective_dim == input_dim:
        return features.to(torch.float32), effective_dim

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    projected = torch.zeros((features.size(0), effective_dim), dtype=torch.float32)
    scale = 1.0 / math.sqrt(float(effective_dim))
    block_size = max(1, int(input_block_size))

    for start in range(0, input_dim, block_size):
        end = min(start + block_size, input_dim)
        feature_block = features[:, start:end].to(torch.float32)
        projection_block = torch.empty((end - start, effective_dim), dtype=torch.float32)
        projection_block.bernoulli_(0.5, generator=generator)
        projection_block.mul_(2.0).sub_(1.0).mul_(scale)
        projected += feature_block @ projection_block

    return projected, effective_dim


def count_unique_sign_rows(features: torch.Tensor) -> int:
    if features.ndim != 2:
        raise ValueError("Expected a 2D sign-feature matrix")

    sign_bits = (features > 0).to(torch.uint8).cpu().numpy()
    packed_bits = np.packbits(sign_bits, axis=1)
    return int(np.unique(packed_bits, axis=0).shape[0])


def binary_entropy_bits(probabilities: torch.Tensor) -> torch.Tensor:
    probs = probabilities.to(torch.float32)
    entropy = torch.zeros_like(probs)
    valid = (probs > 0.0) & (probs < 1.0)
    if valid.any():
        p = probs[valid]
        entropy[valid] = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
    return entropy


def pad_feature_matrix_for_int8_mm(features: torch.Tensor, *, multiple: int = 16) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("Expected a 2D feature matrix")
    if features.size(1) <= 0 or features.size(1) % multiple == 0:
        return features
    pad_width = multiple - (features.size(1) % multiple)
    padding = torch.zeros((features.size(0), pad_width), dtype=features.dtype, device=features.device)
    return torch.cat([features, padding], dim=1)


def logspace_thresholds(min_value: float, max_value: float, num_points: int) -> list[float]:
    lo = float(min_value)
    hi = float(max_value)
    count = max(int(num_points), 1)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("Threshold sweep bounds must be finite")
    if lo <= 0.0 or hi <= 0.0:
        raise ValueError("Threshold sweep bounds must be positive for log spacing")
    if hi < lo:
        lo, hi = hi, lo
    if count == 1 or math.isclose(lo, hi):
        return [lo]
    return [float(value) for value in np.geomspace(lo, hi, num=count)]


def summarize_last_layer_active_sign_metrics(
    train_sign_codes: torch.Tensor,
    train_labels: torch.Tensor,
    test_sign_codes: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    device: torch.device,
    full_sign_knn_accuracy: float,
    full_sign_knn_k: int,
    active_sign_knn_k: int,
    active_entropy_threshold_bits: float,
    informative_var_c_threshold: float,
    entropy_threshold_sweep_min_bits: float,
    entropy_threshold_sweep_max_bits: float,
    entropy_threshold_sweep_num_points: int,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> dict[str, object]:
    if train_sign_codes.ndim != 2 or test_sign_codes.ndim != 2:
        raise ValueError("Expected sign-code matrices with shape (n, d)")
    if train_labels.ndim != 1 or test_labels.ndim != 1:
        raise ValueError("Expected label vectors with shape (n,)")
    if train_sign_codes.size(1) != test_sign_codes.size(1):
        raise ValueError("Train/test sign-code matrices must have matching width")

    width = int(train_sign_codes.size(1))
    threshold_bits = float(active_entropy_threshold_bits)
    informative_threshold = float(informative_var_c_threshold)
    train_sign_codes_f32 = train_sign_codes.to(torch.float32)
    p_plus = ((train_sign_codes_f32.mean(dim=0) + 1.0) * 0.5).clamp(0.0, 1.0)
    bit_entropy_bits = binary_entropy_bits(p_plus)
    active_mask = bit_entropy_bits > threshold_bits
    active_indices = active_mask.nonzero(as_tuple=True)[0]
    num_active_bits = int(active_indices.numel())
    num_frozen_bits = max(width - num_active_bits, 0)

    num_classes = int(train_labels.max().item()) + 1
    class_counts = torch.bincount(train_labels.to(torch.long), minlength=num_classes)
    valid_class_mask = class_counts > 0
    sign_sum_by_class = torch.zeros((num_classes, width), dtype=torch.float64)
    sign_sum_by_class.index_add_(0, train_labels.to(torch.long), train_sign_codes.to(torch.float64))
    class_means = sign_sum_by_class[valid_class_mask] / class_counts[valid_class_mask].to(torch.float64).unsqueeze(1)
    per_bit_var_c = class_means.var(dim=0, correction=0).to(torch.float32)
    informative_mask = per_bit_var_c > informative_threshold
    informative_active_mask = active_mask & informative_mask
    num_informative_active_bits = int(informative_active_mask.sum().item())

    active_mean_var_c = 0.0
    active_var_c_median = 0.0
    active_var_c_max = 0.0
    active_only_sign_knn_accuracy = float("nan")
    if num_active_bits > 0:
        active_class_means = class_means[:, active_mask]
        active_per_bit_var_c = active_class_means.var(dim=0, correction=0).to(torch.float32)
        active_mean_var_c = float(active_per_bit_var_c.mean().item())
        active_var_c_median = float(active_per_bit_var_c.median().item())
        active_var_c_max = float(active_per_bit_var_c.max().item())

        active_train_codes = train_sign_codes.index_select(1, active_indices).contiguous()
        active_test_codes = test_sign_codes.index_select(1, active_indices).contiguous()
        active_train_codes = pad_feature_matrix_for_int8_mm(active_train_codes)
        active_test_codes = pad_feature_matrix_for_int8_mm(active_test_codes)
        active_predictions = knn_predict_sign(
            train_features=active_train_codes,
            train_labels=train_labels,
            test_features=active_test_codes,
            k=active_sign_knn_k,
            device=device,
            test_chunk_size=test_chunk_size,
            train_block_size=train_block_size,
            use_fp16_distance=use_fp16_distance,
        )
        active_only_sign_knn_accuracy = float(
            (active_predictions == test_labels).to(torch.float32).mean().item()
        )

    threshold_sweep = logspace_thresholds(
        entropy_threshold_sweep_min_bits,
        entropy_threshold_sweep_max_bits,
        entropy_threshold_sweep_num_points,
    )
    threshold_sweep_rows: list[dict[str, float | int]] = []
    for sweep_threshold in threshold_sweep:
        sweep_active_mask = bit_entropy_bits > float(sweep_threshold)
        sweep_num_active_bits = int(sweep_active_mask.sum().item())
        sweep_informative_active_mask = sweep_active_mask & informative_mask
        sweep_num_informative_active_bits = int(sweep_informative_active_mask.sum().item())
        sweep_active_mean_var_c = float(per_bit_var_c[sweep_active_mask].mean().item()) if sweep_num_active_bits > 0 else 0.0
        threshold_sweep_rows.append(
            {
                "entropy_threshold_bits": float(sweep_threshold),
                "num_active_bits": sweep_num_active_bits,
                "active_fraction": float(sweep_num_active_bits / max(width, 1)),
                "num_informative_active_bits": sweep_num_informative_active_bits,
                "informative_active_fraction": float(sweep_num_informative_active_bits / max(width, 1)),
                "active_mean_var_c": sweep_active_mean_var_c,
            }
        )

    return {
        "entropy_threshold_bits": threshold_bits,
        "informative_var_c_threshold": informative_threshold,
        "num_active_bits": num_active_bits,
        "num_frozen_bits": num_frozen_bits,
        "active_fraction": float(num_active_bits / max(width, 1)),
        "num_informative_active_bits": num_informative_active_bits,
        "informative_active_fraction": float(num_informative_active_bits / max(width, 1)),
        "mean_bit_entropy_bits": float(bit_entropy_bits.mean().item()) if bit_entropy_bits.numel() else 0.0,
        "median_bit_entropy_bits": float(bit_entropy_bits.median().item()) if bit_entropy_bits.numel() else 0.0,
        "p10_bit_entropy_bits": (
            float(torch.quantile(bit_entropy_bits, 0.1).item()) if bit_entropy_bits.numel() else 0.0
        ),
        "p90_bit_entropy_bits": (
            float(torch.quantile(bit_entropy_bits, 0.9).item()) if bit_entropy_bits.numel() else 0.0
        ),
        "full_sign_knn_accuracy": float(full_sign_knn_accuracy),
        "full_sign_knn_test_error": float(1.0 - full_sign_knn_accuracy),
        "full_sign_knn_k": int(full_sign_knn_k),
        "active_only_sign_knn_accuracy": float(active_only_sign_knn_accuracy),
        "active_only_sign_knn_test_error": (
            float(1.0 - active_only_sign_knn_accuracy)
            if math.isfinite(active_only_sign_knn_accuracy)
            else float("nan")
        ),
        "active_only_sign_knn_k": int(active_sign_knn_k),
        "active_mean_var_c": float(active_mean_var_c),
        "active_median_var_c": float(active_var_c_median),
        "active_max_var_c": float(active_var_c_max),
        "active_entropy_threshold_sweep": threshold_sweep_rows,
    }


def knn_predict_sign(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    neighbor_labels = knn_topk_neighbor_labels_sign(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        k=k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    num_classes = int(train_labels.max().item()) + 1
    return majority_vote(neighbor_labels, num_classes=num_classes)


def knn_topk_neighbor_labels_l2(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    effective_k = max(1, min(int(k), int(train_features.size(0))))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []

    for test_start in range(0, test_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.size(0))
        query = test_features[test_start:test_end].to(device=device, dtype=compute_dtype, non_blocking=True)
        query_norm = (query.to(torch.float32).square()).sum(dim=1)
        best_distances = torch.full((query.size(0), effective_k), float("inf"), device=device, dtype=torch.float32)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(device=device, dtype=compute_dtype, non_blocking=True)
            bank_norm = (bank.to(torch.float32).square()).sum(dim=1)
            distances = query_norm[:, None] + bank_norm[None, :] - 2.0 * (query @ bank.T).to(torch.float32)
            distances = distances.clamp_min_(0.0)
            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            merged_distances = torch.cat([best_distances, distances], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_distances, topk_indices = torch.topk(
                merged_distances,
                k=effective_k,
                dim=1,
                largest=False,
                sorted=True,
            )
            best_distances = topk_distances
            best_labels = merged_labels.gather(1, topk_indices)
        neighbor_labels.append(best_labels.cpu())
    return torch.cat(neighbor_labels, dim=0)


def knn_predict_l2(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    neighbor_labels = knn_topk_neighbor_labels_l2(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        k=k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    num_classes = int(train_labels.max().item()) + 1
    return majority_vote(neighbor_labels, num_classes=num_classes)


def knn_topk_neighbor_labels_sign(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    effective_k = max(1, min(int(k), int(train_features.size(0))))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    prefer_int8_matmul = (
        train_features.dtype == torch.int8
        and test_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and test_features.ndim == 2
        and train_features.size(1) == test_features.size(1)
        and train_features.size(1) % 16 == 0
    )
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []
    use_int8_matmul = bool(prefer_int8_matmul)

    for test_start in range(0, test_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.size(0))
        query = test_features[test_start:test_end].to(
            device=device,
            dtype=(torch.int8 if use_int8_matmul else compute_dtype),
            non_blocking=True,
        )
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(
                device=device,
                dtype=(torch.int8 if use_int8_matmul else compute_dtype),
                non_blocking=True,
            )
            if use_int8_matmul:
                try:
                    scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
                except RuntimeError:
                    use_int8_matmul = False
                    query = query.to(dtype=compute_dtype)
                    bank = bank.to(dtype=compute_dtype)
                    scores = (query @ bank.T).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)
            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)
        neighbor_labels.append(best_labels.cpu())
    return torch.cat(neighbor_labels, dim=0)


def knn_predict_sign_loo(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    neighbor_labels, _same_scores, _diff_scores = scan_train_neighbors_loo_sign(
        train_features=train_features,
        train_labels=train_labels,
        k=k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    num_classes = int(train_labels.max().item()) + 1
    return majority_vote(neighbor_labels, num_classes=num_classes)


def knn_topk_neighbor_labels_l2_loo(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    if train_features.size(0) <= 1:
        raise ValueError("LOO kNN requires at least two training examples")

    effective_k = max(1, min(int(k), int(train_features.size(0)) - 1))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []

    for test_start in range(0, train_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, train_features.size(0))
        query = train_features[test_start:test_end].to(device=device, dtype=compute_dtype, non_blocking=True)
        query_norm = (query.to(torch.float32).square()).sum(dim=1)
        best_distances = torch.full((query.size(0), effective_k), float("inf"), device=device, dtype=torch.float32)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)

        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(device=device, dtype=compute_dtype, non_blocking=True)
            bank_norm = (bank.to(torch.float32).square()).sum(dim=1)
            distances = query_norm[:, None] + bank_norm[None, :] - 2.0 * (query @ bank.T).to(torch.float32)
            distances = distances.clamp_min_(0.0)

            overlap_start = max(test_start, train_start)
            overlap_end = min(test_end, train_end)
            if overlap_start < overlap_end:
                overlap_size = overlap_end - overlap_start
                row_indices = torch.arange(overlap_size, device=device) + (overlap_start - test_start)
                col_indices = torch.arange(overlap_size, device=device) + (overlap_start - train_start)
                distances[row_indices, col_indices] = float("inf")

            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            merged_distances = torch.cat([best_distances, distances], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_distances, topk_indices = torch.topk(
                merged_distances,
                k=effective_k,
                dim=1,
                largest=False,
                sorted=True,
            )
            best_distances = topk_distances
            best_labels = merged_labels.gather(1, topk_indices)

        neighbor_labels.append(best_labels.cpu())
    return torch.cat(neighbor_labels, dim=0)


def knn_predict_l2_loo(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    neighbor_labels = knn_topk_neighbor_labels_l2_loo(
        train_features=train_features,
        train_labels=train_labels,
        k=k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    num_classes = int(train_labels.max().item()) + 1
    return majority_vote(neighbor_labels, num_classes=num_classes)


def knn_topk_neighbor_labels_sign_loo(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    neighbor_labels, _same_scores, _diff_scores = scan_train_neighbors_loo_sign(
        train_features=train_features,
        train_labels=train_labels,
        k=k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    return neighbor_labels


def scan_train_neighbors_loo_sign(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if train_features.size(0) <= 1:
        raise ValueError("LOO kNN requires at least two training examples")

    effective_k = max(1, min(int(k), int(train_features.size(0)) - 1))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    prefer_int8_matmul = (
        train_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and train_features.size(1) % 16 == 0
    )
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []
    nearest_same_scores: list[torch.Tensor] = []
    nearest_diff_scores: list[torch.Tensor] = []
    use_int8_matmul = bool(prefer_int8_matmul)

    for test_start in range(0, train_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, train_features.size(0))
        query = train_features[test_start:test_end].to(
            device=device,
            dtype=(torch.int8 if use_int8_matmul else compute_dtype),
            non_blocking=True,
        )
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        query_labels = train_labels_device[test_start:test_end]
        best_same_scores = torch.full((query.size(0),), -float("inf"), device=device)
        best_diff_scores = torch.full((query.size(0),), -float("inf"), device=device)

        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(
                device=device,
                dtype=(torch.int8 if use_int8_matmul else compute_dtype),
                non_blocking=True,
            )
            if use_int8_matmul:
                try:
                    scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
                except RuntimeError:
                    use_int8_matmul = False
                    query = query.to(dtype=compute_dtype)
                    bank = bank.to(dtype=compute_dtype)
                    scores = (query @ bank.T).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)

            overlap_start = max(test_start, train_start)
            overlap_end = min(test_end, train_end)
            if overlap_start < overlap_end:
                overlap_size = overlap_end - overlap_start
                row_indices = torch.arange(overlap_size, device=device) + (overlap_start - test_start)
                col_indices = torch.arange(overlap_size, device=device) + (overlap_start - train_start)
                scores[row_indices, col_indices] = -float("inf")

            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            same_mask = candidate_labels == query_labels.unsqueeze(1)
            diff_mask = ~same_mask
            block_same_scores = scores.masked_fill(~same_mask, -float("inf")).max(dim=1).values
            block_diff_scores = scores.masked_fill(~diff_mask, -float("inf")).max(dim=1).values
            best_same_scores = torch.maximum(best_same_scores, block_same_scores)
            best_diff_scores = torch.maximum(best_diff_scores, block_diff_scores)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)

        neighbor_labels.append(best_labels.cpu())
        nearest_same_scores.append(best_same_scores.cpu())
        nearest_diff_scores.append(best_diff_scores.cpu())

    return (
        torch.cat(neighbor_labels, dim=0),
        torch.cat(nearest_same_scores, dim=0),
        torch.cat(nearest_diff_scores, dim=0),
    )


def summarize_neighbor_label_purity(
    *,
    test_neighbor_labels: torch.Tensor,
    test_reference_labels: torch.Tensor,
    train_loo_neighbor_labels: torch.Tensor,
    train_reference_labels: torch.Tensor,
    k_values: list[int],
) -> dict[str, object]:
    requested_k_values = normalize_metric_k_values(k_values, default=[1, 5, 15])
    test_labels = test_reference_labels.to(torch.long).cpu()
    train_labels = train_reference_labels.to(torch.long).cpu()
    test_summary = summarize_neighbor_label_purity_split(
        neighbor_labels=test_neighbor_labels,
        reference_labels=test_labels,
        requested_k_values=requested_k_values,
    )
    train_summary = summarize_neighbor_label_purity_split(
        neighbor_labels=train_loo_neighbor_labels,
        reference_labels=train_labels,
        requested_k_values=requested_k_values,
    )
    return {
        "requested_k_values": [int(value) for value in requested_k_values],
        "effective_k_values": {
            "test": list(test_summary["effective_k_values"]),
            "train_loo": list(train_summary["effective_k_values"]),
        },
        "test": dict(test_summary["mean_by_k"]),
        "train_loo": dict(train_summary["mean_by_k"]),
        "test_p10": dict(test_summary["p10_by_k"]),
        "train_loo_p10": dict(train_summary["p10_by_k"]),
        "test_curve_auc_mean": float(test_summary["curve_auc_mean"]),
        "train_loo_curve_auc_mean": float(train_summary["curve_auc_mean"]),
        "test_curve_auc_p10": float(test_summary["curve_auc_p10"]),
        "train_loo_curve_auc_p10": float(train_summary["curve_auc_p10"]),
        "test_curve_auc_normalized_mean": float(test_summary["curve_auc_normalized_mean"]),
        "train_loo_curve_auc_normalized_mean": float(train_summary["curve_auc_normalized_mean"]),
        "test_curve_auc_normalized_p10": float(test_summary["curve_auc_normalized_p10"]),
        "train_loo_curve_auc_normalized_p10": float(train_summary["curve_auc_normalized_p10"]),
    }


def summarize_neighbor_label_purity_split(
    *,
    neighbor_labels: torch.Tensor,
    reference_labels: torch.Tensor,
    requested_k_values: list[int],
) -> dict[str, object]:
    if neighbor_labels.ndim != 2:
        raise ValueError("neighbor_labels must have shape (n, k)")
    if reference_labels.ndim != 1:
        raise ValueError("reference_labels must have shape (n,)")
    if neighbor_labels.size(0) != reference_labels.size(0):
        raise ValueError("neighbor_labels and reference_labels must have matching first dimension")

    same_label = (neighbor_labels == reference_labels.unsqueeze(1)).to(torch.float32)
    cumulative_matches = torch.cumsum(same_label, dim=1)
    effective_k_values: list[int] = []
    mean_by_k: dict[str, float] = {}
    p10_by_k: dict[str, float] = {}
    unique_effective_k_values: list[int] = []
    unique_curve_columns: list[torch.Tensor] = []

    for requested_k in requested_k_values:
        effective_k = max(1, min(int(requested_k), int(neighbor_labels.size(1))))
        effective_k_values.append(int(effective_k))
        purity_at_k = cumulative_matches[:, effective_k - 1] / float(effective_k)
        mean_by_k[f"k_{requested_k}"] = float(purity_at_k.mean().item())
        p10_by_k[f"k_{requested_k}"] = float(torch.quantile(purity_at_k, 0.1).item())
        if not unique_effective_k_values or effective_k != unique_effective_k_values[-1]:
            unique_effective_k_values.append(int(effective_k))
            unique_curve_columns.append(purity_at_k)

    purity_curve = torch.stack(unique_curve_columns, dim=1)
    curve_auc = trapezoid_area_columns(
        x_values=unique_effective_k_values,
        y_columns=purity_curve,
    )
    curve_auc_normalized = normalize_curve_auc(
        curve_auc=curve_auc,
        x_values=unique_effective_k_values,
    )
    return {
        "effective_k_values": effective_k_values,
        "mean_by_k": mean_by_k,
        "p10_by_k": p10_by_k,
        "curve_auc_mean": float(curve_auc.mean().item()),
        "curve_auc_p10": float(torch.quantile(curve_auc, 0.1).item()),
        "curve_auc_normalized_mean": float(curve_auc_normalized.mean().item()),
        "curve_auc_normalized_p10": float(torch.quantile(curve_auc_normalized, 0.1).item()),
    }


def trapezoid_area_columns(*, x_values: list[int], y_columns: torch.Tensor) -> torch.Tensor:
    if y_columns.ndim != 2:
        raise ValueError("y_columns must have shape (n, m)")
    if y_columns.size(1) != len(x_values):
        raise ValueError("x_values length must match the second dimension of y_columns")
    if len(x_values) == 1:
        return y_columns[:, 0]
    x_tensor = torch.tensor(x_values, dtype=torch.float32)
    dx = x_tensor[1:] - x_tensor[:-1]
    avg_height = 0.5 * (y_columns[:, 1:] + y_columns[:, :-1])
    return (avg_height * dx.unsqueeze(0)).sum(dim=1)


def normalize_curve_auc(*, curve_auc: torch.Tensor, x_values: list[int]) -> torch.Tensor:
    if curve_auc.ndim != 1:
        raise ValueError("curve_auc must be a vector")
    if len(x_values) <= 1:
        return curve_auc
    x_range = float(x_values[-1] - x_values[0])
    if x_range <= 0.0:
        return curve_auc
    return curve_auc / x_range


def summarize_train_local_hamming_margin(
    *,
    nearest_same_scores: torch.Tensor,
    nearest_diff_scores: torch.Tensor,
    code_width_bits: int,
) -> dict[str, object]:
    if nearest_same_scores.ndim != 1 or nearest_diff_scores.ndim != 1:
        raise ValueError("Expected 1D nearest-neighbor score vectors")
    if nearest_same_scores.size(0) != nearest_diff_scores.size(0):
        raise ValueError("Nearest-neighbor score vectors must have matching lengths")

    same_scores = nearest_same_scores.to(torch.float32)
    diff_scores = nearest_diff_scores.to(torch.float32)
    valid_mask = torch.isfinite(same_scores) & torch.isfinite(diff_scores)
    valid_count = int(valid_mask.sum().item())
    if valid_count <= 0:
        return {
            "distance_unit": "hamming_bits",
            "num_points": int(nearest_same_scores.numel()),
            "valid_count": 0,
            "valid_fraction": 0.0,
            "margin_median_bits": float("nan"),
            "margin_p05_bits": float("nan"),
            "positive_fraction": float("nan"),
        }

    width = float(code_width_bits)
    same_distances = 0.5 * (width - same_scores[valid_mask])
    diff_distances = 0.5 * (width - diff_scores[valid_mask])
    margins = diff_distances - same_distances
    return {
        "distance_unit": "hamming_bits",
        "num_points": int(nearest_same_scores.numel()),
        "valid_count": valid_count,
        "valid_fraction": float(valid_count / max(int(nearest_same_scores.numel()), 1)),
        "margin_median_bits": float(torch.quantile(margins, 0.5).item()),
        "margin_p05_bits": float(torch.quantile(margins, 0.05).item()),
        "positive_fraction": float((margins > 0).to(torch.float32).mean().item()),
    }


def compute_per_bit_gate_label_mi_bits(
    gate_features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
    feature_chunk_size: int = 4096,
    eps: float = 1e-12,
) -> torch.Tensor:
    if gate_features.ndim != 2:
        raise ValueError("gate_features must have shape (n, d)")
    if labels.ndim != 1:
        raise ValueError("labels must have shape (n,)")
    if gate_features.size(0) != labels.size(0):
        raise ValueError("gate_features and labels must have matching first dimension")

    num_samples = int(gate_features.size(0))
    if num_samples <= 0:
        raise ValueError("gate_features must contain at least one sample")

    labels_device = labels.to(device=device, dtype=torch.long, non_blocking=True)
    num_classes = int(labels.max().item()) + 1
    class_counts = torch.bincount(labels_device, minlength=num_classes).to(torch.float32)
    class_probs = class_counts / float(num_samples)
    h_y_bits = -(
        class_probs * torch.log2(class_probs.clamp_min(eps))
    ).sum()
    label_one_hot = F.one_hot(labels_device, num_classes=num_classes).to(torch.float32)

    feature_chunk_size = max(int(feature_chunk_size), 1)
    mi_chunks: list[torch.Tensor] = []
    for feature_start in range(0, gate_features.size(1), feature_chunk_size):
        feature_end = min(feature_start + feature_chunk_size, gate_features.size(1))
        gate_chunk = gate_features[:, feature_start:feature_end]
        gate_chunk = (gate_chunk > 0).to(device=device, dtype=torch.float32, non_blocking=True)

        counts_1 = label_one_hot.transpose(0, 1) @ gate_chunk
        counts_0 = class_counts.unsqueeze(1) - counts_1

        bit_1 = counts_1.sum(dim=0)
        bit_0 = float(num_samples) - bit_1
        p1 = bit_1 / float(num_samples)
        p0 = bit_0 / float(num_samples)
        h_g_bits = -(
            p1 * torch.log2(p1.clamp_min(eps))
            + p0 * torch.log2(p0.clamp_min(eps))
        )

        p_1k = counts_1 / float(num_samples)
        p_0k = counts_0 / float(num_samples)
        h_joint_bits = -(
            (p_1k * torch.log2(p_1k.clamp_min(eps))).sum(dim=0)
            + (p_0k * torch.log2(p_0k.clamp_min(eps))).sum(dim=0)
        )
        mi_chunks.append((h_y_bits + h_g_bits - h_joint_bits).clamp_min(0.0).cpu())

    return torch.cat(mi_chunks, dim=0)


def summarize_gate_label_mi_bits(
    gate_features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
    feature_chunk_size: int = 4096,
    informative_threshold_bits: float = 0.01,
) -> dict[str, object]:
    mi_bits = compute_per_bit_gate_label_mi_bits(
        gate_features,
        labels,
        device=device,
        feature_chunk_size=feature_chunk_size,
    )
    mi_mean = mi_bits.mean()
    num_bits = int(mi_bits.numel())
    informative_mask = mi_bits > float(informative_threshold_bits)
    return {
        "mean_mi_bits": float(mi_mean.item()),
        "median_mi_bits": float(mi_bits.median().item()),
        "max_mi_bits": float(mi_bits.max().item()),
        "min_mi_bits": float(mi_bits.min().item()),
        "variance_mi_bits": float(((mi_bits - mi_mean) ** 2).mean().item()),
        "std_mi_bits": float(mi_bits.std(unbiased=False).item()),
        "p90_mi_bits": float(torch.quantile(mi_bits, 0.9).item()),
        "num_bits": num_bits,
        "informative_threshold_bits": float(informative_threshold_bits),
        "num_informative_bits": int(informative_mask.sum().item()),
        "informative_fraction": float(informative_mask.to(torch.float32).mean().item()),
    }


def summarize_gate_atlas_quantities(
    gate_features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
    max_sample_pairs_per_class: int = 20000,
    pair_batch_size: int = 512,
) -> dict[str, object]:
    if gate_features.ndim != 2:
        raise ValueError("gate_features must have shape (n, d)")
    if labels.ndim != 1:
        raise ValueError("labels must have shape (n,)")
    if gate_features.size(0) != labels.size(0):
        raise ValueError("gate_features and labels must have matching first dimension")

    gate_bits = (gate_features > 0).to(device=device, dtype=torch.bool, non_blocking=True)
    labels_device = labels.to(device=device, dtype=torch.long, non_blocking=True)
    num_bits = max(int(gate_bits.size(1)), 1)
    num_classes = int(labels.max().item()) + 1

    per_class_within_hamming: list[float] = []
    per_class_n_eff: list[float] = []
    classes_used: list[int] = []

    max_sample_pairs_per_class = max(int(max_sample_pairs_per_class), 1)
    pair_batch_size = max(int(pair_batch_size), 1)

    for class_index in range(num_classes):
        class_indices = torch.nonzero(labels_device == class_index, as_tuple=False).flatten()
        class_count = int(class_indices.numel())
        if class_count < 2:
            continue

        codes_c = gate_bits.index_select(0, class_indices)
        num_sample_pairs = min(max_sample_pairs_per_class, class_count * (class_count - 1) // 2)
        if num_sample_pairs <= 0:
            continue

        idx_i = torch.randint(0, class_count, (num_sample_pairs,), device=device)
        idx_j = torch.randint(0, class_count, (num_sample_pairs,), device=device)
        same_mask = idx_i == idx_j
        if same_mask.any():
            idx_j[same_mask] = (idx_j[same_mask] + 1) % class_count

        sampled_distances: list[torch.Tensor] = []
        for pair_start in range(0, num_sample_pairs, pair_batch_size):
            pair_end = min(pair_start + pair_batch_size, num_sample_pairs)
            codes_i = codes_c.index_select(0, idx_i[pair_start:pair_end])
            codes_j = codes_c.index_select(0, idx_j[pair_start:pair_end])
            d_h = (codes_i != codes_j).to(torch.float32).sum(dim=1)
            sampled_distances.append(d_h)

        distances = torch.cat(sampled_distances, dim=0)
        normalized_mean_distance = float((distances.mean() / float(num_bits)).item())
        per_class_within_hamming.append(normalized_mean_distance)

        median_distance = float(distances.median().item())
        if median_distance <= 0.0:
            n_eff = 1.0
        else:
            kernel_values = torch.exp(-(distances ** 2) / (2.0 * (median_distance ** 2)))
            mean_kernel = float(kernel_values.mean().item())
            n_eff = min(1.0 / max(mean_kernel, 1e-12), float(class_count))
        per_class_n_eff.append(float(n_eff))
        classes_used.append(class_index)

    if not per_class_within_hamming:
        return {
            "num_bits": int(gate_bits.size(1)),
            "num_classes_used": 0,
            "classes_used": [],
            "sampled_pairs_per_class_cap": max_sample_pairs_per_class,
            "mean_within_class_hamming": float("nan"),
            "median_within_class_hamming": float("nan"),
            "max_within_class_hamming": float("nan"),
            "per_class_within_hamming": [],
            "mean_n_eff_prototypes": float("nan"),
            "median_n_eff_prototypes": float("nan"),
            "max_n_eff_prototypes": float("nan"),
            "total_n_eff_prototypes": float("nan"),
            "per_class_n_eff_prototypes": [],
        }

    within_hamming_tensor = torch.tensor(per_class_within_hamming, dtype=torch.float32)
    n_eff_tensor = torch.tensor(per_class_n_eff, dtype=torch.float32)
    return {
        "num_bits": int(gate_bits.size(1)),
        "num_classes_used": len(classes_used),
        "classes_used": classes_used,
        "sampled_pairs_per_class_cap": max_sample_pairs_per_class,
        "mean_within_class_hamming": float(within_hamming_tensor.mean().item()),
        "median_within_class_hamming": float(within_hamming_tensor.median().item()),
        "max_within_class_hamming": float(within_hamming_tensor.max().item()),
        "per_class_within_hamming": [float(value) for value in per_class_within_hamming],
        "mean_n_eff_prototypes": float(n_eff_tensor.mean().item()),
        "median_n_eff_prototypes": float(n_eff_tensor.median().item()),
        "max_n_eff_prototypes": float(n_eff_tensor.max().item()),
        "total_n_eff_prototypes": float(n_eff_tensor.sum().item()),
        "per_class_n_eff_prototypes": [float(value) for value in per_class_n_eff],
    }


@torch.no_grad()
def evaluate_ffnn_accuracy_with_neuron_masks(
    model: ExperimentFFNN,
    loader: DataLoader,
    device: torch.device,
    activation: str,
    layer_keep_masks: list[torch.Tensor],
) -> float:
    model.eval()
    correct = 0
    total = 0

    typed_masks = [mask.to(device=device, dtype=torch.float32, non_blocking=True) for mask in layer_keep_masks]
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        hidden = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(model.hidden_layers):
            hidden = apply_activation(layer(hidden), activation)
            hidden = hidden * typed_masks[layer_idx].unsqueeze(0).to(hidden.dtype)
        logits = model.output_layer(hidden)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    return correct / max(total, 1)


def compute_ffnn_bit_flip_robustness(
    model: ExperimentFFNN,
    train_layers: list[torch.Tensor],
    train_labels: torch.Tensor,
    test_loader: DataLoader,
    device: torch.device,
    *,
    activation: str,
    layer_names: list[str],
    num_ablation_steps: int = 50,
    tau_levels: tuple[float, ...] = (0.25, 0.5, 0.75),
    mi_feature_chunk_size: int = 4096,
) -> dict[str, object]:
    if not train_layers:
        raise ValueError("train_layers must not be empty")

    mi_bits = torch.cat(
        [
            compute_per_bit_gate_label_mi_bits(
                layer_features,
                train_labels,
                device=device,
                feature_chunk_size=mi_feature_chunk_size,
            )
            for layer_features in train_layers
        ],
        dim=0,
    )

    layer_widths = [int(layer.size(1)) for layer in train_layers]
    num_total_bits = int(sum(layer_widths))
    if num_total_bits <= 0:
        raise ValueError("FFNN robustness requires at least one gate bit")

    bit_to_layer_neuron: list[tuple[int, int]] = []
    for layer_pos, width in enumerate(layer_widths):
        bit_to_layer_neuron.extend((layer_pos, neuron_idx) for neuron_idx in range(width))
    if len(bit_to_layer_neuron) != num_total_bits:
        raise RuntimeError("Bit-to-layer mapping size mismatch in FFNN robustness computation")

    sorted_indices = torch.argsort(mi_bits, descending=True).tolist()
    ablation_counts = np.unique(np.linspace(0, num_total_bits, num_ablation_steps + 1, dtype=int)).tolist()

    current_keep_masks = [
        torch.ones(width, device=device, dtype=torch.float32)
        for width in layer_widths
    ]
    ablation_fractions: list[float] = []
    test_accuracies: list[float] = []

    previous_count = 0
    for ablation_count in ablation_counts:
        for bit_rank in range(previous_count, int(ablation_count)):
            global_idx = int(sorted_indices[bit_rank])
            layer_pos, neuron_idx = bit_to_layer_neuron[global_idx]
            current_keep_masks[layer_pos][neuron_idx] = 0.0
        previous_count = int(ablation_count)

        accuracy = evaluate_ffnn_accuracy_with_neuron_masks(
            model=model,
            loader=test_loader,
            device=device,
            activation=activation,
            layer_keep_masks=current_keep_masks,
        )
        ablation_fractions.append(float(ablation_count) / float(num_total_bits))
        test_accuracies.append(float(accuracy))

    original_test_accuracy = float(test_accuracies[0])
    robustness_values: dict[str, float] = {}
    for tau in tau_levels:
        threshold = float(tau) * original_test_accuracy
        r_tau = 1.0
        for fraction, accuracy in zip(ablation_fractions, test_accuracies):
            if accuracy < threshold:
                r_tau = float(fraction)
                break
        robustness_values[f"r_{int(round(float(tau) * 100.0))}"] = r_tau

    return {
        **robustness_values,
        "tau_levels": [float(value) for value in tau_levels],
        "ablation_counts": [int(value) for value in ablation_counts],
        "ablation_fractions": ablation_fractions,
        "test_accuracies": test_accuracies,
        "original_test_accuracy": original_test_accuracy,
        "num_total_bits": num_total_bits,
        "num_layers": len(layer_names),
        "layer_widths": layer_widths,
        "layers": list(layer_names),
        "num_ablation_steps": int(num_ablation_steps),
    }


@torch.no_grad()
def evaluate_vit_accuracy_with_mlp_masks(
    model: VisionTransformerSmall,
    loader: DataLoader,
    device: torch.device,
    block_keep_masks: list[torch.Tensor],
    selected_sequence_positions: list[int],
) -> float:
    model.eval()
    correct = 0
    total = 0

    position_tensor = torch.tensor(selected_sequence_positions, device=device, dtype=torch.long)
    typed_masks = [mask.to(device=device, dtype=torch.float32, non_blocking=True) for mask in block_keep_masks]
    apply_full_sequence_mask = position_tensor.numel() == int(model.num_patches + 1)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        tokens = model.patch_embed(x).flatten(2).transpose(1, 2)
        cls_token = model.cls_token.expand(tokens.size(0), -1, -1)
        hidden = torch.cat([cls_token, tokens], dim=1)
        hidden = model.pos_drop(hidden + model.pos_embed)

        for block_idx, block in enumerate(model.blocks):
            attn_input = block.norm1(hidden)
            attn_output, _ = block.attn(attn_input, attn_input, attn_input, need_weights=False)
            attention_residual = hidden + attn_output

            mlp_input = block.norm2(attention_residual)
            mlp_hidden_linear = block.mlp[0](mlp_input)
            mlp_hidden_activation = block.mlp[1](mlp_hidden_linear)
            keep_mask = typed_masks[block_idx]
            if apply_full_sequence_mask:
                mlp_hidden_activation = mlp_hidden_activation * keep_mask.unsqueeze(0).to(mlp_hidden_activation.dtype)
            else:
                masked_selected = (
                    mlp_hidden_activation.index_select(1, position_tensor)
                    * keep_mask.unsqueeze(0).to(mlp_hidden_activation.dtype)
                )
                mlp_hidden_activation = mlp_hidden_activation.clone()
                mlp_hidden_activation[:, position_tensor, :] = masked_selected

            mlp_hidden_dropout = block.mlp[2](mlp_hidden_activation)
            mlp_output = block.mlp[3](mlp_hidden_dropout)
            mlp_output = block.mlp[4](mlp_output)
            hidden = attention_residual + mlp_output

        hidden = model.norm(hidden)
        logits = model.head(hidden[:, 0])
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))

    return correct / max(total, 1)


def compute_vit_mlp_bit_flip_robustness(
    model: VisionTransformerSmall,
    train_layers: list[torch.Tensor],
    train_labels: torch.Tensor,
    test_loader: DataLoader,
    device: torch.device,
    *,
    layer_names: list[str],
    vit_token_indices: Optional[list[int]],
    num_ablation_steps: int = 50,
    tau_levels: tuple[float, ...] = (0.25, 0.5, 0.75),
    mi_feature_chunk_size: int = 4096,
) -> dict[str, object]:
    if not train_layers:
        raise ValueError("train_layers must not be empty")

    mi_bits = torch.cat(
        [
            compute_per_bit_gate_label_mi_bits(
                layer_features,
                train_labels,
                device=device,
                feature_chunk_size=mi_feature_chunk_size,
            )
            for layer_features in train_layers
        ],
        dim=0,
    )

    hidden_dim = int(model.blocks[0].mlp[0].out_features)
    if vit_token_indices is None:
        selected_sequence_positions = list(range(int(model.num_patches) + 1))
    else:
        selected_sequence_positions = [0]
        for raw_index in vit_token_indices:
            patch_index = int(raw_index)
            if patch_index < 0:
                patch_index += int(model.num_patches)
            if patch_index < 0 or patch_index >= int(model.num_patches):
                raise IndexError(
                    f"vit_token_indices out of range for {int(model.num_patches)} patches: {vit_token_indices}"
                )
            selected_sequence_positions.append(patch_index + 1)
    num_selected_positions = len(selected_sequence_positions)
    block_width = hidden_dim * num_selected_positions
    layer_widths = [block_width for _ in train_layers]
    num_total_bits = int(sum(layer_widths))
    if num_total_bits <= 0:
        raise ValueError("ViT robustness requires at least one gate bit")

    bit_to_block_token_hidden: list[tuple[int, int, int]] = []
    for block_pos in range(len(train_layers)):
        for token_pos in range(num_selected_positions):
            for hidden_idx in range(hidden_dim):
                bit_to_block_token_hidden.append((block_pos, token_pos, hidden_idx))
    if len(bit_to_block_token_hidden) != num_total_bits:
        raise RuntimeError("Bit-to-block mapping size mismatch in ViT robustness computation")

    sorted_indices = torch.argsort(mi_bits, descending=True).tolist()
    ablation_counts = np.unique(np.linspace(0, num_total_bits, num_ablation_steps + 1, dtype=int)).tolist()

    current_keep_masks = [
        torch.ones((num_selected_positions, hidden_dim), device=device, dtype=torch.float32)
        for _ in train_layers
    ]
    ablation_fractions: list[float] = []
    test_accuracies: list[float] = []

    previous_count = 0
    for ablation_count in ablation_counts:
        for bit_rank in range(previous_count, int(ablation_count)):
            global_idx = int(sorted_indices[bit_rank])
            block_pos, token_pos, hidden_idx = bit_to_block_token_hidden[global_idx]
            current_keep_masks[block_pos][token_pos, hidden_idx] = 0.0
        previous_count = int(ablation_count)

        accuracy = evaluate_vit_accuracy_with_mlp_masks(
            model=model,
            loader=test_loader,
            device=device,
            block_keep_masks=current_keep_masks,
            selected_sequence_positions=selected_sequence_positions,
        )
        ablation_fractions.append(float(ablation_count) / float(num_total_bits))
        test_accuracies.append(float(accuracy))

    original_test_accuracy = float(test_accuracies[0])
    robustness_values: dict[str, float] = {}
    for tau in tau_levels:
        threshold = float(tau) * original_test_accuracy
        r_tau = 1.0
        for fraction, accuracy in zip(ablation_fractions, test_accuracies):
            if accuracy < threshold:
                r_tau = float(fraction)
                break
        robustness_values[f"r_{int(round(float(tau) * 100.0))}"] = r_tau

    return {
        **robustness_values,
        "tau_levels": [float(value) for value in tau_levels],
        "ablation_counts": [int(value) for value in ablation_counts],
        "ablation_fractions": ablation_fractions,
        "test_accuracies": test_accuracies,
        "original_test_accuracy": original_test_accuracy,
        "num_total_bits": num_total_bits,
        "num_layers": len(layer_names),
        "num_selected_positions": num_selected_positions,
        "selected_sequence_positions": selected_sequence_positions,
        "hidden_dim": hidden_dim,
        "layer_widths": layer_widths,
        "layers": list(layer_names),
        "num_ablation_steps": int(num_ablation_steps),
    }


def compute_last_layer_epsilon1_z1_summary(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    *,
    family: str,
    rho_m_assumed: float = 0.0,
    nu_floor: float = 1.0e-6,
    theory_variant: str = "default",
) -> dict[str, object]:
    model.eval()
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None
    num_classes: int | None = None
    feature_dim: int | None = None
    pos_counts: np.ndarray | None = None
    neg_counts: np.ndarray | None = None
    pos_abs_sums: np.ndarray | None = None
    neg_abs_sums: np.ndarray | None = None
    pos_abs_sq_sums: np.ndarray | None = None
    neg_abs_sq_sums: np.ndarray | None = None
    for x, _y in train_loader:
        x = x.to(device, non_blocking=True)
        signs, magnitudes, _logits = extract_last_linear_head_batch(model, x, family=family, theory_variant=theory_variant)
        signs_np = signs.cpu().numpy().astype(np.float32, copy=False)
        magnitudes_np = magnitudes.cpu().numpy().astype(np.float32, copy=False)
        if feature_dim is None:
            feature_dim = int(signs_np.shape[1])
            pos_counts = np.zeros(feature_dim, dtype=np.float64)
            neg_counts = np.zeros(feature_dim, dtype=np.float64)
            pos_abs_sums = np.zeros(feature_dim, dtype=np.float64)
            neg_abs_sums = np.zeros(feature_dim, dtype=np.float64)
            pos_abs_sq_sums = np.zeros(feature_dim, dtype=np.float64)
            neg_abs_sq_sums = np.zeros(feature_dim, dtype=np.float64)
            weight, bias = classifier_weight_bias(
                model,
                family,
                theory_variant=theory_variant,
                feature_dim_override=feature_dim,
            )
            num_classes = int(weight.shape[0])
        pos_mask = (signs_np > 0).astype(np.float32, copy=False)
        neg_mask = 1.0 - pos_mask
        abs_sq = magnitudes_np * magnitudes_np

        pos_counts += pos_mask.sum(axis=0, dtype=np.float64)
        neg_counts += neg_mask.sum(axis=0, dtype=np.float64)
        pos_abs_sums += (pos_mask * magnitudes_np).sum(axis=0, dtype=np.float64)
        neg_abs_sums += (neg_mask * magnitudes_np).sum(axis=0, dtype=np.float64)
        pos_abs_sq_sums += (pos_mask * abs_sq).sum(axis=0, dtype=np.float64)
        neg_abs_sq_sums += (neg_mask * abs_sq).sum(axis=0, dtype=np.float64)

    if feature_dim is None or weight is None or bias is None or num_classes is None:
        raise RuntimeError("No training examples were processed for last-layer theory summary")

    mu_pos = np.divide(
        pos_abs_sums,
        np.clip(pos_counts, 1.0, None),
        out=np.zeros_like(pos_abs_sums, dtype=np.float64),
        where=pos_counts > 0,
    ).astype(np.float32)
    mu_neg = np.divide(
        neg_abs_sums,
        np.clip(neg_counts, 1.0, None),
        out=np.zeros_like(neg_abs_sums, dtype=np.float64),
        where=neg_counts > 0,
    ).astype(np.float32)
    var_pos = np.divide(
        pos_abs_sq_sums,
        np.clip(pos_counts, 1.0, None),
        out=np.zeros_like(pos_abs_sq_sums, dtype=np.float64),
        where=pos_counts > 0,
    ) - mu_pos.astype(np.float64) ** 2
    var_neg = np.divide(
        neg_abs_sq_sums,
        np.clip(neg_counts, 1.0, None),
        out=np.zeros_like(neg_abs_sq_sums, dtype=np.float64),
        where=neg_counts > 0,
    ) - mu_neg.astype(np.float64) ** 2
    var_pos = np.clip(var_pos, 0.0, None).astype(np.float32)
    var_neg = np.clip(var_neg, 0.0, None).astype(np.float32)

    eps1_sum = 0.0
    gate_correct_sum = 0.0
    total_test = 0
    z1_all: list[np.ndarray] = []
    sigma_r_all: list[np.ndarray] = []
    gate_margin_all: list[np.ndarray] = []

    rho_m_term = max(1.0 + float(rho_m_assumed), 1.0e-12)
    for x, y in test_loader:
        x = x.to(device, non_blocking=True)
        signs, _magnitudes, logits = extract_last_linear_head_batch(model, x, family=family, theory_variant=theory_variant)
        signs_np = signs.cpu().numpy().astype(np.float32, copy=False)
        logits_np = logits.cpu().numpy().astype(np.float32, copy=False)
        labels_np = y.numpy().astype(np.int64, copy=False)

        expected_features = np.where(signs_np > 0.0, mu_pos[None, :], -mu_neg[None, :]).astype(np.float32, copy=False)
        gate_logits = expected_features @ weight.T + bias[None, :]
        full_pred = logits_np.argmax(axis=1).astype(np.int64, copy=False)
        gate_pred = gate_logits.argmax(axis=1).astype(np.int64, copy=False)

        eps1_sum += float(np.not_equal(full_pred, gate_pred).sum())
        gate_correct_sum += float(np.equal(gate_pred, labels_np).sum())
        total_test += int(labels_np.shape[0])

        cond_var = np.where(signs_np > 0.0, var_pos[None, :], var_neg[None, :]).astype(np.float32, copy=False)
        z1_min = np.full(labels_np.shape[0], np.inf, dtype=np.float32)
        sigma_min = np.full(labels_np.shape[0], np.nan, dtype=np.float32)
        gate_margin_min = np.full(labels_np.shape[0], np.nan, dtype=np.float32)
        for competitor in range(num_classes):
            valid = full_pred != competitor
            if not np.any(valid):
                continue
            v_ac = weight[full_pred] - weight[competitor][None, :]
            gate_margin = gate_logits[np.arange(labels_np.shape[0]), full_pred] - gate_logits[:, competitor]
            sigma_pair_sq = (v_ac * v_ac * cond_var).sum(axis=1) * rho_m_term
            sigma_pair = np.sqrt(np.clip(sigma_pair_sq, float(nu_floor), None)).astype(np.float32, copy=False)
            z1_pair = (np.abs(gate_margin) / sigma_pair).astype(np.float32, copy=False)
            better = valid & (z1_pair < z1_min)
            z1_min = np.where(better, z1_pair, z1_min)
            sigma_min = np.where(better, sigma_pair, sigma_min)
            gate_margin_min = np.where(better, np.abs(gate_margin).astype(np.float32, copy=False), gate_margin_min)
        z1_min = np.where(np.isfinite(z1_min), z1_min, 0.0).astype(np.float32, copy=False)

        z1_all.append(z1_min)
        sigma_r_all.append(sigma_min.astype(np.float32, copy=False))
        gate_margin_all.append(gate_margin_min.astype(np.float32, copy=False))

    if total_test <= 0:
        raise RuntimeError("No test examples were processed for last-layer theory summary")

    z1_values = np.concatenate(z1_all, axis=0) if z1_all else np.empty(0, dtype=np.float32)
    sigma_r_values = np.concatenate(sigma_r_all, axis=0) if sigma_r_all else np.empty(0, dtype=np.float32)
    gate_margin_values = np.concatenate(gate_margin_all, axis=0) if gate_margin_all else np.empty(0, dtype=np.float32)
    if family == "ffnn":
        feature_source = "last_hidden_activation"
    elif family.startswith("resnet") and theory_variant == "pre_avgpool":
        feature_source = "last_block_output_activation_with_pre_relu_sign"
    else:
        feature_source = "final_linear_head_features"

    return {
        "feature_source": feature_source,
        "theory_variant": theory_variant,
        "gauge": "mmse_conditional_expectation_given_sign",
        "epsilon_1_true": float(eps1_sum / float(total_test)),
        "agreement_full_vs_gate": float(1.0 - (eps1_sum / float(total_test))),
        "gate_only_accuracy": float(gate_correct_sum / float(total_test)),
        "z1_median": float(np.median(z1_values)) if z1_values.size else float("nan"),
        "z1_p10": float(np.percentile(z1_values, 10.0)) if z1_values.size else float("nan"),
        "z1_p90": float(np.percentile(z1_values, 90.0)) if z1_values.size else float("nan"),
        "sigma_r_mean": float(np.mean(sigma_r_values)) if sigma_r_values.size else float("nan"),
        "sigma_r_median": float(np.median(sigma_r_values)) if sigma_r_values.size else float("nan"),
        "gate_margin_mean": float(np.mean(gate_margin_values)) if gate_margin_values.size else float("nan"),
        "gate_margin_median": float(np.median(gate_margin_values)) if gate_margin_values.size else float("nan"),
        "rho_m_assumed": float(rho_m_assumed),
        "nu_floor": float(nu_floor),
        "mu_pos_mean": float(np.mean(mu_pos)) if mu_pos.size else float("nan"),
        "mu_neg_mean": float(np.mean(mu_neg)) if mu_neg.size else float("nan"),
        "var_pos_mean": float(np.mean(var_pos)) if var_pos.size else float("nan"),
        "var_neg_mean": float(np.mean(var_neg)) if var_neg.size else float("nan"),
        "inactive_or_unobserved_fraction": float(np.mean((pos_counts <= 0.0) | (neg_counts <= 0.0))),
        "num_features": int(feature_dim),
        "num_classes": int(num_classes),
        "num_test_examples": int(total_test),
    }


def compute_gate_knn_errors(
    train_layers_by_feature: dict[str, list[torch.Tensor]],
    train_labels: torch.Tensor,
    test_layers_by_feature: dict[str, list[torch.Tensor]],
    test_labels: torch.Tensor,
    device: torch.device,
    spec: ExperimentSpec,
    layer_names: list[str],
    *,
    include_mi: bool = True,
    include_atlas_quantities: bool = True,
    include_active_sign_metrics: bool = True,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    results: dict[str, object] = {}
    mi_results: dict[str, object] = {}
    atlas_results: dict[str, object] = {}
    for feature_name, train_layers in train_layers_by_feature.items():
        test_layers = test_layers_by_feature[feature_name]
        feature_results: dict[str, object] = {}
        feature_mi_results: dict[str, object] = {}
        feature_atlas_results: dict[str, object] = {}
        for span in spec.last_layer_spans:
            train_sign_codes = torch.cat(train_layers[-span:], dim=1)
            train_features = train_sign_codes.to(torch.float32)
            test_sign_codes = torch.cat(test_layers[-span:], dim=1)
            test_features = test_sign_codes.to(torch.float32)
            num_unique_train_sign_codes = count_unique_sign_rows(train_sign_codes)
            purity_k_values = normalize_metric_k_values(spec.purity_k_values, default=[1, 5, 15])
            max_metric_k = max([int(spec.knn_k), *purity_k_values])
            test_neighbor_labels = knn_topk_neighbor_labels_sign(
                train_features=train_features,
                train_labels=train_labels,
                test_features=test_features,
                k=max_metric_k,
                device=device,
                test_chunk_size=spec.knn_test_chunk_size,
                train_block_size=spec.knn_train_block_size,
                use_fp16_distance=spec.use_fp16_distance,
            )
            loo_neighbor_labels, nearest_same_scores, nearest_diff_scores = scan_train_neighbors_loo_sign(
                train_features=train_features,
                train_labels=train_labels,
                k=max_metric_k,
                device=device,
                test_chunk_size=spec.knn_test_chunk_size,
                train_block_size=spec.knn_train_block_size,
                use_fp16_distance=spec.use_fp16_distance,
            )
            mi_summary: dict[str, object] | None = None
            if include_mi:
                mi_summary = summarize_gate_label_mi_bits(
                    train_features,
                    train_labels,
                    device=device,
                )
            num_classes = int(train_labels.max().item()) + 1
            effective_knn_k_test = max(1, min(int(spec.knn_k), int(test_neighbor_labels.size(1))))
            effective_knn_k_train = max(1, min(int(spec.knn_k), int(loo_neighbor_labels.size(1))))
            test_predictions = majority_vote(test_neighbor_labels[:, :effective_knn_k_test], num_classes=num_classes)
            loo_predictions = majority_vote(loo_neighbor_labels[:, :effective_knn_k_train], num_classes=num_classes)
            accuracy = float((test_predictions == test_labels).to(torch.float32).mean().item())
            train_loo_accuracy = float((loo_predictions == train_labels).to(torch.float32).mean().item())
            label_purity_summary = summarize_neighbor_label_purity(
                test_neighbor_labels=test_neighbor_labels,
                test_reference_labels=test_labels,
                train_loo_neighbor_labels=loo_neighbor_labels,
                train_reference_labels=train_labels,
                k_values=purity_k_values,
            )
            local_hamming_margin_summary = summarize_train_local_hamming_margin(
                nearest_same_scores=nearest_same_scores,
                nearest_diff_scores=nearest_diff_scores,
                code_width_bits=int(train_sign_codes.size(1)),
            )
            atlas_summary: dict[str, object] | None = None
            if span == 1:
                atlas_summary_parts: dict[str, object] = {}
                if include_atlas_quantities:
                    atlas_summary_parts.update(
                        summarize_gate_atlas_quantities(
                            train_features,
                            train_labels,
                            device=device,
                        )
                    )
                if include_active_sign_metrics:
                    atlas_summary_parts.update(
                        summarize_last_layer_active_sign_metrics(
                            train_sign_codes=train_sign_codes,
                            train_labels=train_labels,
                            test_sign_codes=test_sign_codes,
                            test_labels=test_labels,
                            device=device,
                            full_sign_knn_accuracy=accuracy,
                            full_sign_knn_k=int(spec.knn_k),
                            active_sign_knn_k=int(spec.active_sign_knn_k),
                            active_entropy_threshold_bits=float(spec.active_sign_entropy_threshold_bits),
                            informative_var_c_threshold=float(spec.active_sign_informative_var_c_threshold),
                            entropy_threshold_sweep_min_bits=float(spec.active_sign_entropy_threshold_sweep_min_bits),
                            entropy_threshold_sweep_max_bits=float(spec.active_sign_entropy_threshold_sweep_max_bits),
                            entropy_threshold_sweep_num_points=int(spec.active_sign_entropy_threshold_sweep_num_points),
                            test_chunk_size=spec.knn_test_chunk_size,
                            train_block_size=spec.knn_train_block_size,
                            use_fp16_distance=spec.use_fp16_distance,
                        )
                    )
                if atlas_summary_parts:
                    atlas_summary = atlas_summary_parts
            projected_summary: dict[str, object] | None = None
            if int(spec.projected_sign_knn_repeats) > 0 and int(spec.projected_sign_knn_dim) > 0:
                projected_test_accuracies: list[float] = []
                projected_train_loo_accuracies: list[float] = []
                effective_projection_dim: int | None = None
                seed_base = (
                    int(spec.seed) * 1_000_003
                    + int(span) * 10_007
                    + stable_text_seed(feature_name)
                ) % 2_147_483_647
                for repeat_index in range(int(spec.projected_sign_knn_repeats)):
                    projection_seed = (seed_base + (repeat_index + 1) * 97) % 2_147_483_647
                    if projection_seed <= 0:
                        projection_seed += 1
                    projected_train_features, repeat_projection_dim = project_feature_matrix(
                        train_features,
                        int(spec.projected_sign_knn_dim),
                        seed=projection_seed,
                        input_block_size=int(spec.projected_sign_knn_input_block_size),
                    )
                    projected_test_features, _ = project_feature_matrix(
                        test_features,
                        int(spec.projected_sign_knn_dim),
                        seed=projection_seed,
                        input_block_size=int(spec.projected_sign_knn_input_block_size),
                    )
                    effective_projection_dim = repeat_projection_dim
                    projected_test_predictions = knn_predict_sign(
                        train_features=projected_train_features,
                        train_labels=train_labels,
                        test_features=projected_test_features,
                        k=spec.knn_k,
                        device=device,
                        test_chunk_size=spec.knn_test_chunk_size,
                        train_block_size=spec.knn_train_block_size,
                        use_fp16_distance=spec.use_fp16_distance,
                    )
                    projected_loo_predictions = knn_predict_sign_loo(
                        train_features=projected_train_features,
                        train_labels=train_labels,
                        k=spec.knn_k,
                        device=device,
                        test_chunk_size=spec.knn_test_chunk_size,
                        train_block_size=spec.knn_train_block_size,
                        use_fp16_distance=spec.use_fp16_distance,
                    )
                    projected_test_accuracies.append(
                        float((projected_test_predictions == test_labels).to(torch.float32).mean().item())
                    )
                    projected_train_loo_accuracies.append(
                        float((projected_loo_predictions == train_labels).to(torch.float32).mean().item())
                    )
            key = f"last_{span}"
            feature_results[key] = {
                "accuracy": accuracy,
                "test_error": 1.0 - accuracy,
                "train_loo_accuracy": train_loo_accuracy,
                "train_loo_error": 1.0 - train_loo_accuracy,
                "label_purity": label_purity_summary,
                "local_hamming_margin": local_hamming_margin_summary,
                "num_unique_train_sign_codes": int(num_unique_train_sign_codes),
                "layers": layer_names[-span:],
            }
            if projected_summary is None and int(spec.projected_sign_knn_repeats) > 0 and int(spec.projected_sign_knn_dim) > 0:
                projected_test_errors = [1.0 - value for value in projected_test_accuracies]
                projected_train_loo_errors = [1.0 - value for value in projected_train_loo_accuracies]
                projected_summary = {
                    "requested_projection_dim": int(spec.projected_sign_knn_dim),
                    "effective_projection_dim": int(effective_projection_dim or int(spec.projected_sign_knn_dim)),
                    "num_repeats": int(spec.projected_sign_knn_repeats),
                    "accuracies": projected_test_accuracies,
                    "test_errors": projected_test_errors,
                    "train_loo_accuracies": projected_train_loo_accuracies,
                    "train_loo_errors": projected_train_loo_errors,
                    "mean_accuracy": float(np.mean(projected_test_accuracies)),
                    "mean_test_error": float(np.mean(projected_test_errors)),
                    "mean_train_loo_accuracy": float(np.mean(projected_train_loo_accuracies)),
                    "mean_train_loo_error": float(np.mean(projected_train_loo_errors)),
                    "std_accuracy": float(np.std(projected_test_accuracies)),
                    "std_train_loo_accuracy": float(np.std(projected_train_loo_accuracies)),
                }
            if projected_summary is not None:
                feature_results[key]["projected_sign_knn"] = projected_summary
            if mi_summary is not None:
                feature_mi_results[key] = {
                    **mi_summary,
                    "layers": layer_names[-span:],
                }
            if atlas_summary is not None:
                feature_atlas_results[key] = {
                    **atlas_summary,
                    "layers": layer_names[-span:],
                }
        results[feature_name] = feature_results
        if feature_mi_results:
            mi_results[feature_name] = feature_mi_results
        if feature_atlas_results:
            atlas_results[feature_name] = feature_atlas_results
    return results, mi_results, atlas_results


def compute_magnitude_knn_errors(
    train_layers_by_feature: dict[str, list[torch.Tensor]],
    train_labels: torch.Tensor,
    test_layers_by_feature: dict[str, list[torch.Tensor]],
    test_labels: torch.Tensor,
    device: torch.device,
    spec: ExperimentSpec,
    layer_names: list[str],
) -> dict[str, object]:
    metric = str(spec.magnitude_knn_metric).strip().lower()
    if metric != "euclidean":
        raise ValueError(f"Unsupported magnitude_knn_metric '{spec.magnitude_knn_metric}'")

    raw_spans = spec.magnitude_last_layer_spans
    span_values = raw_spans if raw_spans else spec.last_layer_spans
    spans = normalize_metric_k_values(span_values, default=list(spec.last_layer_spans))
    results: dict[str, object] = {}

    for feature_name, train_layers in train_layers_by_feature.items():
        test_layers = test_layers_by_feature[feature_name]
        feature_results: dict[str, object] = {}
        for span in spans:
            train_features = torch.cat(train_layers[-span:], dim=1).to(torch.float32)
            test_features = torch.cat(test_layers[-span:], dim=1).to(torch.float32)
            if bool(spec.magnitude_knn_standardize):
                train_features, test_features = standardize_feature_pair(train_features, test_features)
            test_predictions = knn_predict_l2(
                train_features=train_features,
                train_labels=train_labels,
                test_features=test_features,
                k=spec.knn_k,
                device=device,
                test_chunk_size=int(spec.magnitude_knn_test_chunk_size),
                train_block_size=int(spec.magnitude_knn_train_block_size),
                use_fp16_distance=bool(spec.use_fp16_distance),
            )
            loo_predictions = knn_predict_l2_loo(
                train_features=train_features,
                train_labels=train_labels,
                k=spec.knn_k,
                device=device,
                test_chunk_size=int(spec.magnitude_knn_test_chunk_size),
                train_block_size=int(spec.magnitude_knn_train_block_size),
                use_fp16_distance=bool(spec.use_fp16_distance),
            )
            accuracy = float((test_predictions == test_labels).to(torch.float32).mean().item())
            train_loo_accuracy = float((loo_predictions == train_labels).to(torch.float32).mean().item())
            feature_results[f"last_{span}"] = {
                "accuracy": accuracy,
                "test_error": 1.0 - accuracy,
                "train_loo_accuracy": train_loo_accuracy,
                "train_loo_error": 1.0 - train_loo_accuracy,
                "metric": metric,
                "standardized": bool(spec.magnitude_knn_standardize),
                "layers": layer_names[-span:],
            }
        results[feature_name] = feature_results
    return results


def build_epoch_metric_snapshot(
    model: nn.Module,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    spec: ExperimentSpec,
    *,
    family: str,
    train_accuracy: float,
    test_accuracy: float,
    epoch: int,
    resnet_pool_size: int,
    vit_token_indices: Optional[list[int]],
) -> dict[str, object]:
    train_layers_by_feature, train_labels, layer_names = collect_tail_sign_features(
        model=model,
        loader=train_eval_loader,
        device=device,
        family=family,
        max_saved_layers=spec.max_saved_layers,
        resnet_pool_size=resnet_pool_size,
        vit_token_indices=vit_token_indices,
    )
    test_layers_by_feature, test_labels, _ = collect_tail_sign_features(
        model=model,
        loader=test_loader,
        device=device,
        family=family,
        max_saved_layers=spec.max_saved_layers,
        resnet_pool_size=resnet_pool_size,
        vit_token_indices=vit_token_indices,
    )
    gate_knn_results, _gate_mi_results, gate_atlas_results = compute_gate_knn_errors(
        train_layers_by_feature=train_layers_by_feature,
        train_labels=train_labels,
        test_layers_by_feature=test_layers_by_feature,
        test_labels=test_labels,
        device=device,
        spec=spec,
        layer_names=layer_names,
        include_mi=False,
        include_atlas_quantities=False,
        include_active_sign_metrics=True,
    )
    magnitude_knn_results: dict[str, object] = {}
    if bool(spec.compute_magnitude_knn):
        train_magnitude_layers_by_feature, _train_mag_labels, _ = collect_tail_magnitude_features(
            model=model,
            loader=train_eval_loader,
            device=device,
            family=family,
            max_saved_layers=spec.max_saved_layers,
            resnet_pool_size=resnet_pool_size,
            vit_token_indices=vit_token_indices,
        )
        test_magnitude_layers_by_feature, _test_mag_labels, _ = collect_tail_magnitude_features(
            model=model,
            loader=test_loader,
            device=device,
            family=family,
            max_saved_layers=spec.max_saved_layers,
            resnet_pool_size=resnet_pool_size,
            vit_token_indices=vit_token_indices,
        )
        magnitude_knn_results = compute_magnitude_knn_errors(
            train_layers_by_feature=train_magnitude_layers_by_feature,
            train_labels=train_labels,
            test_layers_by_feature=test_magnitude_layers_by_feature,
            test_labels=test_labels,
            device=device,
            spec=spec,
            layer_names=layer_names,
        )
    if family == "vit":
        preferred_feature_name = "block_output_sign"
        preferred_magnitude_feature_name = "block_output_magnitude"
    else:
        preferred_feature_name = "default"
        preferred_magnitude_feature_name = "default"
    preferred_feature_payload = gate_knn_results.get(preferred_feature_name)
    if not isinstance(preferred_feature_payload, dict):
        preferred_feature_name = next(iter(gate_knn_results))
        preferred_feature_payload = gate_knn_results[preferred_feature_name]
    preferred_magnitude_payload = magnitude_knn_results.get(preferred_magnitude_feature_name, {})
    if magnitude_knn_results and not isinstance(preferred_magnitude_payload, dict):
        preferred_magnitude_feature_name = next(iter(magnitude_knn_results))
        preferred_magnitude_payload = magnitude_knn_results[preferred_magnitude_feature_name]
    last_layer_payload = preferred_feature_payload.get("last_1", {})
    if not isinstance(last_layer_payload, dict):
        last_layer_payload = {}
    last_layer_magnitude_payload = (
        preferred_magnitude_payload.get("last_1", {})
        if isinstance(preferred_magnitude_payload, dict)
        else {}
    )
    if not isinstance(last_layer_magnitude_payload, dict):
        last_layer_magnitude_payload = {}
    last_layer_label_purity = last_layer_payload.get("label_purity", {})
    if not isinstance(last_layer_label_purity, dict):
        last_layer_label_purity = {}
    return {
        "epoch": int(epoch),
        "train_accuracy": float(train_accuracy),
        "train_error": 1.0 - float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_error": 1.0 - float(test_accuracy),
        "last_layer_feature_name": preferred_feature_name,
        "last_layer_sign_knn_accuracy": float(last_layer_payload.get("accuracy", float("nan"))),
        "last_layer_sign_knn_test_error": float(last_layer_payload.get("test_error", float("nan"))),
        "last_layer_sign_knn_train_loo_accuracy": float(last_layer_payload.get("train_loo_accuracy", float("nan"))),
        "last_layer_sign_knn_train_loo_error": float(last_layer_payload.get("train_loo_error", float("nan"))),
        "last_layer_gate_knn_accuracy": float(last_layer_payload.get("accuracy", float("nan"))),
        "last_layer_gate_knn_test_error": float(last_layer_payload.get("test_error", float("nan"))),
        "last_layer_gate_knn_train_loo_accuracy": float(last_layer_payload.get("train_loo_accuracy", float("nan"))),
        "last_layer_gate_knn_train_loo_error": float(last_layer_payload.get("train_loo_error", float("nan"))),
        "last_layer_magnitude_knn_accuracy": float(last_layer_magnitude_payload.get("accuracy", float("nan"))),
        "last_layer_magnitude_knn_test_error": float(last_layer_magnitude_payload.get("test_error", float("nan"))),
        "last_layer_magnitude_knn_train_loo_accuracy": float(
            last_layer_magnitude_payload.get("train_loo_accuracy", float("nan"))
        ),
        "last_layer_magnitude_knn_train_loo_error": float(
            last_layer_magnitude_payload.get("train_loo_error", float("nan"))
        ),
        "last_layer_test_purity": dict(last_layer_label_purity.get("test", {})),
        "last_layer_train_loo_purity": dict(last_layer_label_purity.get("train_loo", {})),
        "last_layer_test_purity_p10": dict(last_layer_label_purity.get("test_p10", {})),
        "last_layer_train_loo_purity_p10": dict(last_layer_label_purity.get("train_loo_p10", {})),
        "last_layer_label_purity": last_layer_label_purity,
        "gate_knn": gate_knn_results,
        "magnitude_knn": magnitude_knn_results,
        "gate_atlas": gate_atlas_results,
    }


def run_single_experiment(
    spec: ExperimentSpec,
    device: torch.device,
    output_path: Path | None = None,
) -> dict[str, object]:
    gate_robustness_num_ablation_steps = 50
    gate_robustness_tau_levels = (0.25, 0.5, 0.75)

    seed_everything(spec.seed)
    train_full, test_ds, in_channels, num_classes, image_size = build_dataset(spec.dataset, spec.family)
    train_eval_ds = sample_subset(train_full, spec.subset_size, spec.seed)
    train_ds = build_training_subset(train_eval_ds, spec.dataset, spec.family, image_size)
    effective_batch_size, effective_eval_batch_size, batch_size_scale = compute_effective_batch_sizes(spec)
    train_loader = build_loader(train_ds, effective_batch_size, True, spec.num_workers)
    train_eval_loader = build_loader(train_eval_ds, effective_eval_batch_size, False, spec.num_workers)
    test_loader = build_loader(test_ds, effective_eval_batch_size, False, spec.num_workers)
    vit_token_indices = spec.vit_token_indices
    if spec.family == "vit" and vit_token_indices is None:
        vit_token_indices = [-1]

    model = build_model(spec, in_channels=in_channels, num_classes=num_classes, image_size=image_size)
    epoch_eval_callback: Optional[Callable[[int, float, float], Optional[dict[str, object]]]] = None
    if spec.save_epoch:
        def capture_epoch_metrics(epoch: int, train_accuracy: float, test_accuracy: float) -> dict[str, object]:
            return build_epoch_metric_snapshot(
                model=model,
                train_eval_loader=train_eval_loader,
                test_loader=test_loader,
                device=device,
                spec=spec,
                family=spec.family,
                train_accuracy=train_accuracy,
                test_accuracy=test_accuracy,
                epoch=epoch,
                resnet_pool_size=spec.resnet_pool_size,
                vit_token_indices=vit_token_indices,
            )

        epoch_eval_callback = capture_epoch_metrics
    train_metrics = train_model(
        model=model,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=test_loader,
        device=device,
        spec=spec,
        epoch_eval_callback=epoch_eval_callback,
    )
    final_model_path: str | None = None
    if spec.save_final_model:
        resolved_output_path = output_path if output_path is not None else Path(spec.output_path)
        final_model_path = str(save_final_model_checkpoint(model, spec, resolved_output_path))

    train_layers_by_feature, train_labels, layer_names = collect_tail_sign_features(
        model=model,
        loader=train_eval_loader,
        device=device,
        family=spec.family,
        max_saved_layers=spec.max_saved_layers,
        resnet_pool_size=spec.resnet_pool_size,
        vit_token_indices=vit_token_indices,
    )
    test_layers_by_feature, test_labels, _ = collect_tail_sign_features(
        model=model,
        loader=test_loader,
        device=device,
        family=spec.family,
        max_saved_layers=spec.max_saved_layers,
        resnet_pool_size=spec.resnet_pool_size,
        vit_token_indices=vit_token_indices,
    )
    gate_knn_results, gate_mi_results, gate_atlas_results = compute_gate_knn_errors(
        train_layers_by_feature=train_layers_by_feature,
        train_labels=train_labels,
        test_layers_by_feature=test_layers_by_feature,
        test_labels=test_labels,
        device=device,
        spec=spec,
        layer_names=layer_names,
    )
    magnitude_knn_results: dict[str, object] = {}
    if bool(spec.compute_magnitude_knn):
        train_magnitude_layers_by_feature, _train_magnitude_labels, _ = collect_tail_magnitude_features(
            model=model,
            loader=train_eval_loader,
            device=device,
            family=spec.family,
            max_saved_layers=spec.max_saved_layers,
            resnet_pool_size=spec.resnet_pool_size,
            vit_token_indices=vit_token_indices,
        )
        test_magnitude_layers_by_feature, _test_magnitude_labels, _ = collect_tail_magnitude_features(
            model=model,
            loader=test_loader,
            device=device,
            family=spec.family,
            max_saved_layers=spec.max_saved_layers,
            resnet_pool_size=spec.resnet_pool_size,
            vit_token_indices=vit_token_indices,
        )
        magnitude_knn_results = compute_magnitude_knn_errors(
            train_layers_by_feature=train_magnitude_layers_by_feature,
            train_labels=train_labels,
            test_layers_by_feature=test_magnitude_layers_by_feature,
            test_labels=test_labels,
            device=device,
            spec=spec,
            layer_names=layer_names,
        )
    gate_theory_results = compute_last_layer_epsilon1_z1_summary(
        model=model,
        train_loader=train_eval_loader,
        test_loader=test_loader,
        device=device,
        family=spec.family,
        rho_m_assumed=spec.theory_rho_m_assumed,
        nu_floor=spec.theory_nu_floor,
        theory_variant="default",
    )
    if spec.family.startswith("resnet"):
        gate_theory_results = {
            **gate_theory_results,
            "variants": {
                "final_head": dict(gate_theory_results),
                "pre_avgpool": compute_last_layer_epsilon1_z1_summary(
                    model=model,
                    train_loader=train_eval_loader,
                    test_loader=test_loader,
                    device=device,
                    family=spec.family,
                    rho_m_assumed=spec.theory_rho_m_assumed,
                    nu_floor=spec.theory_nu_floor,
                    theory_variant="pre_avgpool",
                ),
            },
        }
    gate_robustness_results: dict[str, object] = {}
    if spec.family == "ffnn":
        full_train_layers, full_train_labels, full_layer_names = collect_full_ffnn_sign_features(
            model=model,
            loader=train_eval_loader,
            device=device,
        )
        gate_robustness_results = {
            "default": {
                "full": compute_ffnn_bit_flip_robustness(
                    model=model,
                    train_layers=full_train_layers,
                    train_labels=full_train_labels,
                    test_loader=test_loader,
                    device=device,
                    activation=spec.activation,
                    layer_names=full_layer_names,
                    num_ablation_steps=gate_robustness_num_ablation_steps,
                    tau_levels=gate_robustness_tau_levels,
                )
            }
        }
    elif spec.family == "vit":
        full_train_layers, full_train_labels, full_layer_names = collect_full_vit_mlp_hidden_sign_features(
            model=model,
            loader=train_eval_loader,
            device=device,
            vit_token_indices=vit_token_indices,
        )
        gate_robustness_results = {
            "mlp_hidden_sign": {
                "full": compute_vit_mlp_bit_flip_robustness(
                    model=model,
                    train_layers=full_train_layers,
                    train_labels=full_train_labels,
                    test_loader=test_loader,
                    device=device,
                    layer_names=full_layer_names,
                    vit_token_indices=vit_token_indices,
                    num_ablation_steps=gate_robustness_num_ablation_steps,
                    tau_levels=gate_robustness_tau_levels,
                )
            }
        }
    arch = architecture_metadata_from_spec(spec)
    preferred_gate_feature_name = "block_output_sign" if spec.family == "vit" else "default"
    preferred_magnitude_feature_name = "block_output_magnitude" if spec.family == "vit" else "default"
    preferred_gate_payload = gate_knn_results.get(preferred_gate_feature_name, {})
    if not isinstance(preferred_gate_payload, dict):
        preferred_gate_feature_name = next(iter(gate_knn_results))
        preferred_gate_payload = gate_knn_results[preferred_gate_feature_name]
    preferred_magnitude_payload = magnitude_knn_results.get(preferred_magnitude_feature_name, {})
    if magnitude_knn_results and not isinstance(preferred_magnitude_payload, dict):
        preferred_magnitude_feature_name = next(iter(magnitude_knn_results))
        preferred_magnitude_payload = magnitude_knn_results[preferred_magnitude_feature_name]
    model_test_error = 1.0 - float(train_metrics["test_accuracy"])

    def span_payload(container: dict[str, object], span: int) -> dict[str, object]:
        if not isinstance(container, dict):
            return {}
        payload = container.get(f"last_{span}", {})
        return payload if isinstance(payload, dict) else {}

    gate_last1 = span_payload(preferred_gate_payload, 1)
    magnitude_last1 = span_payload(preferred_magnitude_payload, 1)
    magnitude_last2 = span_payload(preferred_magnitude_payload, 2)
    magnitude_last3 = span_payload(preferred_magnitude_payload, 3)

    return {
        "family": spec.family,
        "dataset": spec.dataset,
        "subset_size": spec.subset_size,
        "seed": spec.seed,
        "activation": spec.activation,
        "arch_width": arch["arch_width"],
        "arch_depth": arch["arch_depth"],
        "arch_width_name": arch["arch_width_name"],
        "arch_depth_name": arch["arch_depth_name"],
        "arch_label": arch["arch_label"],
        "epochs_trained": int(train_metrics["epochs_trained"]),
        "train_accuracy": train_metrics["train_accuracy"],
        "train_error": 1.0 - float(train_metrics["train_accuracy"]),
        "test_accuracy": train_metrics["test_accuracy"],
        "test_error": 1.0 - float(train_metrics["test_accuracy"]),
        "learning_rate": train_metrics["learning_rate"],
        "learning_rate_scale": train_metrics["learning_rate_scale"],
        "knn_k": spec.knn_k,
        "purity_k_values": list(spec.purity_k_values),
        "batch_size_scale": float(batch_size_scale),
        "gate_feature_layers": layer_names,
        "magnitude_feature_layers": layer_names,
        "last_layer_gate_feature_name": preferred_gate_feature_name,
        "last_layer_magnitude_feature_name": preferred_magnitude_feature_name if magnitude_knn_results else None,
        "last_layer_sign_knn_accuracy": float(gate_last1.get("accuracy", float("nan"))),
        "last_layer_sign_knn_test_error": float(gate_last1.get("test_error", float("nan"))),
        "last_layer_magnitude_knn_accuracy": float(magnitude_last1.get("accuracy", float("nan"))),
        "last_layer_magnitude_knn_test_error": float(magnitude_last1.get("test_error", float("nan"))),
        "magnitude_knn_gap_last_1": float(magnitude_last1.get("test_error", float("nan"))) - model_test_error,
        "magnitude_knn_gap_last_2": float(magnitude_last2.get("test_error", float("nan"))) - model_test_error,
        "magnitude_knn_gap_last_3": float(magnitude_last3.get("test_error", float("nan"))) - model_test_error,
        "gate_knn": gate_knn_results,
        "magnitude_knn": magnitude_knn_results,
        "gate_mi": gate_mi_results,
        "gate_atlas": gate_atlas_results,
        "gate_theory": gate_theory_results,
        "gate_robustness": gate_robustness_results,
        "final_model_path": final_model_path,
        "eval_history": list(train_metrics["eval_history"]) if spec.save_epoch else [],
        "hyperparameters": {
            "batch_size": effective_batch_size,
            "eval_batch_size": effective_eval_batch_size,
            "requested_batch_size": spec.batch_size,
            "requested_eval_batch_size": spec.eval_batch_size,
            "max_epochs": spec.max_epochs,
            "early_stop_train_accuracy": spec.early_stop_train_accuracy,
            "eval_every_epochs": spec.eval_every_epochs,
            "log_every_epochs": spec.log_every_epochs,
            "gradient_clip_norm": spec.gradient_clip_norm,
            "weight_decay": spec.weight_decay,
            "tanh_lr_scale": spec.tanh_lr_scale,
            "ffnn_hidden_dim": spec.ffnn_hidden_dim,
            "ffnn_depth": spec.ffnn_depth,
            "ffnn_auto_lr_scaling": spec.ffnn_auto_lr_scaling,
            "ffnn_lr_reference_width": spec.ffnn_lr_reference_width,
            "ffnn_lr_reference_depth": spec.ffnn_lr_reference_depth,
            "ffnn_lr_width_power": spec.ffnn_lr_width_power,
            "ffnn_lr_depth_power": spec.ffnn_lr_depth_power,
            "ffnn_lr_scale_min": spec.ffnn_lr_scale_min,
            "ffnn_lr_scale_max": spec.ffnn_lr_scale_max,
            "ffnn_reg10": spec.ffnn_reg10,
            "ffnn_reg10_weight": spec.ffnn_reg10_weight,
            "ffnn_reg10_tau": spec.ffnn_reg10_tau,
            "ffnn_reg10_eps": spec.ffnn_reg10_eps,
            "ffnn_reg10_layers": spec.ffnn_reg10_layers,
            "ffnn_reg10_use_tanh_proxy": spec.ffnn_reg10_use_tanh_proxy,
            "ffnn_reg10_ramp_start_epoch": spec.ffnn_reg10_ramp_start_epoch,
            "ffnn_reg10_ramp_epochs": spec.ffnn_reg10_ramp_epochs,
            "ffnn_reg10_strength_final": train_metrics["ffnn_reg10_strength"],
            "ffnn_reg_erase": spec.ffnn_reg_erase,
            "ffnn_reg_erase_weight": spec.ffnn_reg_erase_weight,
            "ffnn_reg_erase_tau": spec.ffnn_reg_erase_tau,
            "ffnn_reg_erase_eps": spec.ffnn_reg_erase_eps,
            "ffnn_reg_erase_layers": spec.ffnn_reg_erase_layers,
            "ffnn_reg_erase_use_tanh_proxy": spec.ffnn_reg_erase_use_tanh_proxy,
            "ffnn_reg_erase_ramp_start_epoch": spec.ffnn_reg_erase_ramp_start_epoch,
            "ffnn_reg_erase_ramp_epochs": spec.ffnn_reg_erase_ramp_epochs,
            "ffnn_reg_erase_strength_final": train_metrics["ffnn_reg_erase_strength"],
            "resnet_pool_size": spec.resnet_pool_size,
            "resnet_base_width": spec.resnet_base_width,
            "resnet_width_mult": spec.resnet_width_mult,
            "resnet_blocks_per_stage": spec.resnet_blocks_per_stage,
            "resnet_stage_blocks": list(spec.resnet_stage_blocks),
            "resnet_branch_beta": spec.resnet_branch_beta,
            "vit_patch_size": spec.vit_patch_size,
            "vit_embed_dim": spec.vit_embed_dim,
            "vit_depth": spec.vit_depth,
            "vit_num_heads": spec.vit_num_heads,
            "vit_mlp_ratio": spec.vit_mlp_ratio,
            "vit_dropout": spec.vit_dropout,
            "vit_token_indices": vit_token_indices,
            "vit_auto_lr_scaling": spec.vit_auto_lr_scaling,
            "vit_lr_reference_width": spec.vit_lr_reference_width,
            "vit_lr_reference_depth": spec.vit_lr_reference_depth,
            "vit_lr_width_power": spec.vit_lr_width_power,
            "vit_lr_depth_power": spec.vit_lr_depth_power,
            "vit_lr_scale_min": spec.vit_lr_scale_min,
            "vit_lr_scale_max": spec.vit_lr_scale_max,
            "vit_auto_batch_scaling": spec.vit_auto_batch_scaling,
            "vit_batch_reference_width": spec.vit_batch_reference_width,
            "vit_batch_reference_depth": spec.vit_batch_reference_depth,
            "vit_batch_width_power": spec.vit_batch_width_power,
            "vit_batch_depth_power": spec.vit_batch_depth_power,
            "vit_batch_size_min": spec.vit_batch_size_min,
            "vit_eval_batch_size_min": spec.vit_eval_batch_size_min,
            "theory_rho_m_assumed": spec.theory_rho_m_assumed,
            "theory_nu_floor": spec.theory_nu_floor,
            "projected_sign_knn_dim": spec.projected_sign_knn_dim,
            "projected_sign_knn_repeats": spec.projected_sign_knn_repeats,
            "projected_sign_knn_input_block_size": spec.projected_sign_knn_input_block_size,
            "compute_magnitude_knn": spec.compute_magnitude_knn,
            "magnitude_knn_metric": spec.magnitude_knn_metric,
            "magnitude_knn_standardize": spec.magnitude_knn_standardize,
            "magnitude_last_layer_spans": list(spec.magnitude_last_layer_spans or []),
            "magnitude_knn_test_chunk_size": spec.magnitude_knn_test_chunk_size,
            "magnitude_knn_train_block_size": spec.magnitude_knn_train_block_size,
            "save_epoch": spec.save_epoch,
            "save_final_model": spec.save_final_model,
            "active_sign_entropy_threshold_bits": spec.active_sign_entropy_threshold_bits,
            "active_sign_knn_k": spec.active_sign_knn_k,
            "purity_k_values": list(spec.purity_k_values),
            "active_sign_informative_var_c_threshold": spec.active_sign_informative_var_c_threshold,
            "active_sign_entropy_threshold_sweep_min_bits": spec.active_sign_entropy_threshold_sweep_min_bits,
            "active_sign_entropy_threshold_sweep_max_bits": spec.active_sign_entropy_threshold_sweep_max_bits,
            "active_sign_entropy_threshold_sweep_num_points": spec.active_sign_entropy_threshold_sweep_num_points,
            "gate_robustness_num_ablation_steps": gate_robustness_num_ablation_steps,
            "gate_robustness_tau_levels": list(gate_robustness_tau_levels),
        },
    }


def load_spec(path: Path) -> ExperimentSpec:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ExperimentSpec(**payload)


def parse_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def run_model_experiment_cli(family: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if spec.family != family:
        raise ValueError(f"Spec family '{spec.family}' does not match runner family '{family}'")
    result = run_single_experiment(spec, device=parse_device(args.device), output_path=args.output)
    write_json(args.output, result)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def expand_experiments(config: dict[str, Any]) -> list[ExperimentSpec]:
    output_dir = Path(str(config["output_json"])).with_suffix("")
    specs: list[ExperimentSpec] = []
    families = [str(item).lower() for item in config["families"]]
    raw_subset_sizes = list(config["subset_sizes"])
    profile_overrides = config.get("profile_overrides", {})
    global_max_dataset_size = config.get("max_dataset_size")
    per_dataset_max_sizes = config.get("max_dataset_sizes", {})
    if not isinstance(profile_overrides, dict):
        raise ValueError("profile_overrides must be a mapping when provided")
    if global_max_dataset_size is not None:
        global_max_dataset_size = int(global_max_dataset_size)
    if not isinstance(per_dataset_max_sizes, dict):
        raise ValueError("max_dataset_sizes must be a mapping when provided")
    for family in families:
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported family '{family}'")
    for dataset in [str(item).lower() for item in config["datasets"]]:
        dataset_full_size = len(build_dataset(dataset, families[0])[0])
        dataset_cap = per_dataset_max_sizes.get(dataset, global_max_dataset_size)
        if dataset_cap is not None:
            dataset_cap = int(dataset_cap)
        effective_subset_sizes: list[int] = []
        seen_subset_sizes: set[int] = set()
        for raw_subset_size in raw_subset_sizes:
            if isinstance(raw_subset_size, str) and raw_subset_size.strip().lower() in {
                "max_dataset_size",
                "max_dataset_sizes",
                "max",
                "full",
                "full_dataset",
                "full_dataset_size",
            }:
                requested_size = dataset_full_size
            else:
                requested_size = int(raw_subset_size)
            effective_size = min(requested_size, dataset_cap) if dataset_cap is not None else requested_size
            if effective_size not in seen_subset_sizes:
                seen_subset_sizes.add(effective_size)
                effective_subset_sizes.append(effective_size)
        for subset_size in effective_subset_sizes:
            for seed in [int(item) for item in config["seeds"]]:
                for activation in [str(item).lower() for item in config["activations"]]:
                    if activation not in SUPPORTED_ACTIVATIONS:
                        raise ValueError(f"Unsupported activation '{activation}'")
                    for family in families:
                        family_overrides = profile_overrides.get(family, {})
                        if family_overrides is None:
                            family_overrides = {}
                        if not isinstance(family_overrides, dict):
                            raise ValueError(f"profile_overrides.{family} must be a mapping")
                        dataset_overrides = family_overrides.get(dataset, {})
                        if dataset_overrides is None:
                            dataset_overrides = {}
                        if not isinstance(dataset_overrides, dict):
                            raise ValueError(f"profile_overrides.{family}.{dataset} must be a mapping")
                        family_grid = resolve_family_architecture_grid(config, dataset_overrides, family)
                        resnet_base_width = int(dataset_overrides.get("resnet_base_width", config.get("resnet_base_width", 64)))
                        ffnn_hidden_dims = _resolve_sweep_values(
                            {**config, "ffnn_hidden_dims": family_grid.get("widths", config.get("ffnn_hidden_dims"))},
                            dataset_overrides,
                            list_key="ffnn_hidden_dims",
                            scalar_key="ffnn_hidden_dim",
                            cast=int,
                        )
                        ffnn_depths = _resolve_sweep_values(
                            {**config, "ffnn_depths": family_grid.get("depths", config.get("ffnn_depths"))},
                            dataset_overrides,
                            list_key="ffnn_depths",
                            scalar_key="ffnn_depth",
                            cast=int,
                        )
                        vit_embed_dims = _resolve_sweep_values(
                            {**config, "vit_embed_dims": family_grid.get("widths", config.get("vit_embed_dims"))},
                            dataset_overrides,
                            list_key="vit_embed_dims",
                            scalar_key="vit_embed_dim",
                            cast=int,
                        )
                        vit_depths = _resolve_sweep_values(
                            {**config, "vit_depths": family_grid.get("depths", config.get("vit_depths"))},
                            dataset_overrides,
                            list_key="vit_depths",
                            scalar_key="vit_depth",
                            cast=int,
                        )
                        resnet_width_mults = _resolve_sweep_values(
                            {
                                **config,
                                "resnet_width_mults": (
                                    resolve_resnet_width_mults_from_grid(family_grid, base_width=resnet_base_width)
                                    if family_grid.get("widths") is not None
                                    else family_grid.get("multipliers", config.get("resnet_width_mults"))
                                ),
                            },
                            dataset_overrides,
                            list_key="resnet_width_mults",
                            scalar_key="resnet_width_mult",
                            cast=int,
                        )

                        if family == "ffnn":
                            architecture_variants = [
                                {"ffnn_hidden_dim": int(hidden_dim), "ffnn_depth": int(depth)}
                                for hidden_dim in ffnn_hidden_dims
                                for depth in ffnn_depths
                            ]
                        elif family == "resnet18_scaled":
                            explicit_stage_layouts = resolve_resnet_stage_layouts_from_grid(family_grid)
                            explicit_stage_blocks = dataset_overrides.get("resnet_stage_blocks", config.get("resnet_stage_blocks"))
                            if explicit_stage_layouts:
                                architecture_variants = [
                                    {"resnet_width_mult": int(width_mult), "resnet_stage_blocks": list(stage_blocks)}
                                    for width_mult in resnet_width_mults
                                    for stage_blocks in explicit_stage_layouts
                                ]
                            elif family_grid.get("depths") is not None:
                                layouts_from_depths = resolve_resnet_stage_layouts_from_depths(family_grid)
                                architecture_variants = [
                                    {"resnet_width_mult": int(width_mult), "resnet_stage_blocks": list(stage_blocks)}
                                    for width_mult in resnet_width_mults
                                    for stage_blocks in (layouts_from_depths or [])
                                ]
                            elif explicit_stage_blocks is not None:
                                resnet_blocks_per_stage_values = _resolve_sweep_values(
                                    {**config, "resnet_blocks_per_stage_values": config.get("resnet_blocks_per_stage_values")},
                                    dataset_overrides,
                                    list_key="resnet_blocks_per_stage_values",
                                    scalar_key="resnet_blocks_per_stage",
                                    cast=int,
                                )
                                stage_blocks = resolve_resnet_stage_blocks(
                                    config,
                                    dataset_overrides,
                                    default_blocks_per_stage=int(resnet_blocks_per_stage_values[0]),
                                )
                                architecture_variants = [
                                    {"resnet_width_mult": int(width_mult), "resnet_stage_blocks": list(stage_blocks)}
                                    for width_mult in resnet_width_mults
                                ]
                            else:
                                resnet_blocks_per_stage_values = _resolve_sweep_values(
                                    {**config, "resnet_blocks_per_stage_values": config.get("resnet_blocks_per_stage_values")},
                                    dataset_overrides,
                                    list_key="resnet_blocks_per_stage_values",
                                    scalar_key="resnet_blocks_per_stage",
                                    cast=int,
                                )
                                architecture_variants = [
                                    {
                                        "resnet_width_mult": int(width_mult),
                                        "resnet_stage_blocks": [int(blocks_per_stage)] * 4,
                                    }
                                    for width_mult in resnet_width_mults
                                    for blocks_per_stage in resnet_blocks_per_stage_values
                                ]
                        elif family == "vit":
                            architecture_variants = [
                                {"vit_embed_dim": int(embed_dim), "vit_depth": int(depth)}
                                for embed_dim in vit_embed_dims
                                for depth in vit_depths
                            ]
                        else:
                            architecture_variants = [{}]

                        for architecture_variant in architecture_variants:
                            ffnn_hidden_dim = int(
                                architecture_variant.get(
                                    "ffnn_hidden_dim",
                                    dataset_overrides.get("ffnn_hidden_dim", config["ffnn_hidden_dim"]),
                                )
                            )
                            ffnn_depth = int(
                                architecture_variant.get(
                                    "ffnn_depth",
                                    dataset_overrides.get("ffnn_depth", config["ffnn_depth"]),
                                )
                            )
                            vit_embed_dim = int(
                                architecture_variant.get(
                                    "vit_embed_dim",
                                    dataset_overrides.get("vit_embed_dim", config["vit_embed_dim"]),
                                )
                            )
                            vit_depth = int(
                                architecture_variant.get(
                                    "vit_depth",
                                    dataset_overrides.get("vit_depth", config["vit_depth"]),
                                )
                            )
                            resnet_width_mult = int(
                                architecture_variant.get(
                                    "resnet_width_mult",
                                    dataset_overrides.get("resnet_width_mult", config.get("resnet_width_mult", 1)),
                                )
                            )
                            if "resnet_stage_blocks" in architecture_variant:
                                resnet_stage_blocks = [int(item) for item in architecture_variant["resnet_stage_blocks"]]
                            elif family == "resnet18_scaled":
                                resnet_stage_blocks = resolve_resnet_stage_blocks(
                                    config,
                                    dataset_overrides,
                                    default_blocks_per_stage=int(
                                        dataset_overrides.get(
                                            "resnet_blocks_per_stage",
                                            config.get("resnet_blocks_per_stage", 2),
                                        )
                                    ),
                                )
                            elif family.startswith("resnet"):
                                resnet_stage_blocks = standard_resnet_stage_blocks(family)
                            else:
                                resnet_stage_blocks = standard_resnet_stage_blocks("resnet18")

                            resnet_blocks_per_stage = (
                                int(resnet_stage_blocks[0]) if len(set(resnet_stage_blocks)) == 1 else -1
                            )
                            if family == "resnet18_scaled" and len(set(resnet_stage_blocks)) == 1:
                                resnet_blocks_per_stage = int(resnet_stage_blocks[0])

                            arch_suffix = ""
                            if family == "ffnn":
                                arch_suffix = f"_w{ffnn_hidden_dim}_d{ffnn_depth}"
                            elif family == "resnet18_scaled":
                                arch_suffix = f"_w{resnet_base_width * resnet_width_mult}_d{sum(resnet_stage_blocks)}"
                            elif family == "vit":
                                arch_suffix = f"_w{vit_embed_dim}_d{vit_depth}"

                            stem = f"{family}_{dataset}_{subset_size}_{activation}{arch_suffix}_seed{seed}"
                            specs.append(
                                ExperimentSpec(
                                    family=family,
                                    dataset=dataset,
                                    subset_size=subset_size,
                                    seed=seed,
                                    activation=activation,
                                    batch_size=int(dataset_overrides.get("batch_size", config["batch_size"])),
                                    eval_batch_size=int(dataset_overrides.get("eval_batch_size", config["eval_batch_size"])),
                                    max_epochs=int(dataset_overrides.get("max_epochs", config["max_epochs"])),
                                    lr=float(dataset_overrides.get("lr", config["lr"])),
                                    min_lr=float(dataset_overrides.get("min_lr", config.get("min_lr", 0.0))),
                                    tanh_lr_scale=float(dataset_overrides.get("tanh_lr_scale", config["tanh_lr_scale"])),
                                    weight_decay=float(dataset_overrides.get("weight_decay", config["weight_decay"])),
                                    optimizer=str(dataset_overrides.get("optimizer", config.get("optimizer", "adamw"))),
                                    momentum=float(dataset_overrides.get("momentum", config.get("momentum", 0.9))),
                                    scheduler=str(dataset_overrides.get("scheduler", config.get("scheduler", "none"))),
                                    warmup_epochs=int(dataset_overrides.get("warmup_epochs", config.get("warmup_epochs", 0))),
                                    label_smoothing=float(dataset_overrides.get("label_smoothing", config.get("label_smoothing", 0.0))),
                                    no_amp=bool(config.get("no_amp", False)),
                                    early_stop_train_accuracy=float(dataset_overrides.get("early_stop_train_accuracy", config.get("early_stop_train_accuracy", 1.0))),
                                    eval_every_epochs=int(dataset_overrides.get("eval_every_epochs", config.get("eval_every_epochs", 1))),
                                    log_every_epochs=int(dataset_overrides.get("log_every_epochs", config.get("log_every_epochs", 50))),
                                    knn_k=int(config["knn_k"]),
                                    purity_k_values=normalize_metric_k_values(
                                        dataset_overrides.get("purity_k_values", config.get("purity_k_values")),
                                        default=[1, 5, int(config["knn_k"])],
                                    ),
                                    knn_test_chunk_size=int(config["knn_test_chunk_size"]),
                                    knn_train_block_size=int(config["knn_train_block_size"]),
                                    use_fp16_distance=bool(config.get("use_fp16_distance", True)),
                                    last_layer_spans=[int(item) for item in config["last_layer_spans"]],
                                    max_saved_layers=max(int(item) for item in config["last_layer_spans"]),
                                    num_workers=int(config.get("num_workers", 0)),
                                    ffnn_hidden_dim=ffnn_hidden_dim,
                                    ffnn_depth=ffnn_depth,
                                    ffnn_auto_lr_scaling=bool(dataset_overrides.get("ffnn_auto_lr_scaling", config.get("ffnn_auto_lr_scaling", False))),
                                    ffnn_lr_reference_width=int(dataset_overrides.get("ffnn_lr_reference_width", config.get("ffnn_lr_reference_width", config["ffnn_hidden_dim"]))),
                                    ffnn_lr_reference_depth=int(dataset_overrides.get("ffnn_lr_reference_depth", config.get("ffnn_lr_reference_depth", config["ffnn_depth"]))),
                                    ffnn_lr_width_power=float(dataset_overrides.get("ffnn_lr_width_power", config.get("ffnn_lr_width_power", 0.5))),
                                    ffnn_lr_depth_power=float(dataset_overrides.get("ffnn_lr_depth_power", config.get("ffnn_lr_depth_power", 0.5))),
                                    ffnn_lr_scale_min=float(dataset_overrides.get("ffnn_lr_scale_min", config.get("ffnn_lr_scale_min", 0.1))),
                                    ffnn_lr_scale_max=float(dataset_overrides.get("ffnn_lr_scale_max", config.get("ffnn_lr_scale_max", 1.0))),
                                    ffnn_reg10=bool(dataset_overrides.get("ffnn_reg10", config.get("ffnn_reg10", False))),
                                    ffnn_reg10_weight=float(dataset_overrides.get("ffnn_reg10_weight", config.get("ffnn_reg10_weight", 2500.0))),
                                    ffnn_reg10_tau=float(dataset_overrides.get("ffnn_reg10_tau", config.get("ffnn_reg10_tau", 0.005))),
                                    ffnn_reg10_eps=float(dataset_overrides.get("ffnn_reg10_eps", config.get("ffnn_reg10_eps", 1.0e-8))),
                                    ffnn_reg10_layers=str(dataset_overrides.get("ffnn_reg10_layers", config.get("ffnn_reg10_layers", "all"))),
                                    ffnn_reg10_use_tanh_proxy=bool(dataset_overrides.get("ffnn_reg10_use_tanh_proxy", config.get("ffnn_reg10_use_tanh_proxy", False))),
                                    ffnn_reg10_ramp_start_epoch=int(dataset_overrides.get("ffnn_reg10_ramp_start_epoch", config.get("ffnn_reg10_ramp_start_epoch", 5))),
                                    ffnn_reg10_ramp_epochs=int(dataset_overrides.get("ffnn_reg10_ramp_epochs", config.get("ffnn_reg10_ramp_epochs", 500))),
                                    ffnn_reg_erase=bool(dataset_overrides.get("ffnn_reg_erase", config.get("ffnn_reg_erase", False))),
                                    ffnn_reg_erase_weight=float(dataset_overrides.get("ffnn_reg_erase_weight", config.get("ffnn_reg_erase_weight", 1000.0))),
                                    ffnn_reg_erase_tau=float(dataset_overrides.get("ffnn_reg_erase_tau", config.get("ffnn_reg_erase_tau", 0.1))),
                                    ffnn_reg_erase_eps=float(dataset_overrides.get("ffnn_reg_erase_eps", config.get("ffnn_reg_erase_eps", 1.0e-8))),
                                    ffnn_reg_erase_layers=str(dataset_overrides.get("ffnn_reg_erase_layers", config.get("ffnn_reg_erase_layers", "all"))),
                                    ffnn_reg_erase_use_tanh_proxy=bool(dataset_overrides.get("ffnn_reg_erase_use_tanh_proxy", config.get("ffnn_reg_erase_use_tanh_proxy", True))),
                                    ffnn_reg_erase_ramp_start_epoch=int(dataset_overrides.get("ffnn_reg_erase_ramp_start_epoch", config.get("ffnn_reg_erase_ramp_start_epoch", 5))),
                                    ffnn_reg_erase_ramp_epochs=int(dataset_overrides.get("ffnn_reg_erase_ramp_epochs", config.get("ffnn_reg_erase_ramp_epochs", 500))),
                                    resnet_pool_size=int(dataset_overrides.get("resnet_pool_size", config["resnet_pool_size"])),
                                    resnet_base_width=resnet_base_width,
                                    resnet_width_mult=resnet_width_mult,
                                    resnet_blocks_per_stage=resnet_blocks_per_stage,
                                    resnet_stage_blocks=list(resnet_stage_blocks),
                                    resnet_branch_beta=float(dataset_overrides.get("resnet_branch_beta", config.get("resnet_branch_beta", 1.0))),
                                    vit_patch_size=int(dataset_overrides.get("vit_patch_size", config["vit_patch_size"])),
                                    vit_embed_dim=vit_embed_dim,
                                    vit_depth=vit_depth,
                                    vit_num_heads=int(dataset_overrides.get("vit_num_heads", config["vit_num_heads"])),
                                    vit_mlp_ratio=float(dataset_overrides.get("vit_mlp_ratio", config["vit_mlp_ratio"])),
                                    vit_dropout=float(dataset_overrides.get("vit_dropout", config["vit_dropout"])),
                                    vit_token_indices=(
                                        [int(item) for item in dataset_overrides["vit_token_indices"]]
                                        if dataset_overrides.get("vit_token_indices") is not None
                                        else [int(item) for item in config["vit_token_indices"]]
                                        if config.get("vit_token_indices") is not None
                                        else None
                                    ),
                                    vit_auto_lr_scaling=bool(dataset_overrides.get("vit_auto_lr_scaling", config.get("vit_auto_lr_scaling", False))),
                                    vit_lr_reference_width=int(dataset_overrides.get("vit_lr_reference_width", config.get("vit_lr_reference_width", config["vit_embed_dim"]))),
                                    vit_lr_reference_depth=int(dataset_overrides.get("vit_lr_reference_depth", config.get("vit_lr_reference_depth", config["vit_depth"]))),
                                    vit_lr_width_power=float(dataset_overrides.get("vit_lr_width_power", config.get("vit_lr_width_power", 1.0))),
                                    vit_lr_depth_power=float(dataset_overrides.get("vit_lr_depth_power", config.get("vit_lr_depth_power", 0.5))),
                                    vit_lr_scale_min=float(dataset_overrides.get("vit_lr_scale_min", config.get("vit_lr_scale_min", 0.125))),
                                    vit_lr_scale_max=float(dataset_overrides.get("vit_lr_scale_max", config.get("vit_lr_scale_max", 1.0))),
                                    vit_auto_batch_scaling=bool(dataset_overrides.get("vit_auto_batch_scaling", config.get("vit_auto_batch_scaling", False))),
                                    vit_batch_reference_width=int(dataset_overrides.get("vit_batch_reference_width", config.get("vit_batch_reference_width", config["vit_embed_dim"]))),
                                    vit_batch_reference_depth=int(dataset_overrides.get("vit_batch_reference_depth", config.get("vit_batch_reference_depth", config["vit_depth"]))),
                                    vit_batch_width_power=float(dataset_overrides.get("vit_batch_width_power", config.get("vit_batch_width_power", 1.0))),
                                    vit_batch_depth_power=float(dataset_overrides.get("vit_batch_depth_power", config.get("vit_batch_depth_power", 0.5))),
                                    vit_batch_size_min=int(dataset_overrides.get("vit_batch_size_min", config.get("vit_batch_size_min", 8))),
                                    vit_eval_batch_size_min=int(dataset_overrides.get("vit_eval_batch_size_min", config.get("vit_eval_batch_size_min", 16))),
                                    gradient_clip_norm=float(dataset_overrides.get("gradient_clip_norm", config.get("gradient_clip_norm", 0.0))),
                                    theory_rho_m_assumed=float(dataset_overrides.get("theory_rho_m_assumed", config.get("theory_rho_m_assumed", 0.0))),
                                    theory_nu_floor=float(dataset_overrides.get("theory_nu_floor", config.get("theory_nu_floor", 1.0e-6))),
                                    output_path=str(output_dir / "runs" / f"{stem}.json"),
                                    active_sign_entropy_threshold_bits=float(
                                        dataset_overrides.get(
                                            "active_sign_entropy_threshold_bits",
                                            config.get("active_sign_entropy_threshold_bits", 0.01),
                                        )
                                    ),
                                    active_sign_knn_k=int(
                                        dataset_overrides.get(
                                            "active_sign_knn_k",
                                            config.get("active_sign_knn_k", 5),
                                        )
                                    ),
                                    active_sign_informative_var_c_threshold=float(
                                        dataset_overrides.get(
                                            "active_sign_informative_var_c_threshold",
                                            config.get("active_sign_informative_var_c_threshold", 0.01),
                                        )
                                    ),
                                    active_sign_entropy_threshold_sweep_min_bits=float(
                                        dataset_overrides.get(
                                            "active_sign_entropy_threshold_sweep_min_bits",
                                            config.get("active_sign_entropy_threshold_sweep_min_bits", 0.01),
                                        )
                                    ),
                                    active_sign_entropy_threshold_sweep_max_bits=float(
                                        dataset_overrides.get(
                                            "active_sign_entropy_threshold_sweep_max_bits",
                                            config.get("active_sign_entropy_threshold_sweep_max_bits", 0.5),
                                        )
                                    ),
                                    active_sign_entropy_threshold_sweep_num_points=int(
                                        dataset_overrides.get(
                                            "active_sign_entropy_threshold_sweep_num_points",
                                            config.get("active_sign_entropy_threshold_sweep_num_points", 10),
                                        )
                                    ),
                                    projected_sign_knn_dim=int(dataset_overrides.get("projected_sign_knn_dim", config.get("projected_sign_knn_dim", 512))),
                                    projected_sign_knn_repeats=int(dataset_overrides.get("projected_sign_knn_repeats", config.get("projected_sign_knn_repeats", 5))),
                                    projected_sign_knn_input_block_size=int(dataset_overrides.get("projected_sign_knn_input_block_size", config.get("projected_sign_knn_input_block_size", 4096))),
                                    compute_magnitude_knn=bool(
                                        dataset_overrides.get(
                                            "compute_magnitude_knn",
                                            config.get("compute_magnitude_knn", False),
                                        )
                                    ),
                                    magnitude_knn_metric=str(
                                        dataset_overrides.get(
                                            "magnitude_knn_metric",
                                            config.get("magnitude_knn_metric", "euclidean"),
                                        )
                                    ),
                                    magnitude_knn_standardize=bool(
                                        dataset_overrides.get(
                                            "magnitude_knn_standardize",
                                            config.get("magnitude_knn_standardize", True),
                                        )
                                    ),
                                    magnitude_last_layer_spans=normalize_metric_k_values(
                                        dataset_overrides.get(
                                            "magnitude_last_layer_spans",
                                            config.get("magnitude_last_layer_spans"),
                                        ),
                                        default=[int(item) for item in config["last_layer_spans"]],
                                    ),
                                    magnitude_knn_test_chunk_size=int(
                                        dataset_overrides.get(
                                            "magnitude_knn_test_chunk_size",
                                            config.get(
                                                "magnitude_knn_test_chunk_size",
                                                config.get("knn_test_chunk_size", 1024),
                                            ),
                                        )
                                    ),
                                    magnitude_knn_train_block_size=int(
                                        dataset_overrides.get(
                                            "magnitude_knn_train_block_size",
                                            config.get(
                                                "magnitude_knn_train_block_size",
                                                config.get("knn_train_block_size", 8192),
                                            ),
                                        )
                                    ),
                                    save_epoch=bool(dataset_overrides.get("save_epoch", config.get("save_epoch", False))),
                                    save_final_model=bool(config.get("save_final_model", False)),
                                )
                            )
    specs.sort(key=experiment_queue_sort_key)
    return specs


def summarize_results(results: list[dict[str, object]]) -> list[dict[str, object]]:
    def safe_nanmean(values: list[float]) -> float:
        array = np.asarray(values, dtype=np.float64)
        if np.isnan(array).all():
            return float("nan")
        return float(np.nanmean(array))

    def last_span_error(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_knn = row["gate_knn"]
        if "last_1" in gate_knn:
            return float(gate_knn[f"last_{span}"]["test_error"])
        return float(gate_knn[feature_name][f"last_{span}"]["test_error"])

    def last_span_train_loo_error(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_knn = row["gate_knn"]
        if "last_1" in gate_knn:
            return float(gate_knn[f"last_{span}"]["train_loo_error"])
        return float(gate_knn[feature_name][f"last_{span}"]["train_loo_error"])

    def last_span_magnitude_error(row: dict[str, object], feature_name: str, span: int) -> float:
        magnitude_knn = row.get("magnitude_knn")
        if not isinstance(magnitude_knn, dict):
            return float("nan")
        feature_payload = magnitude_knn.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        span_payload = feature_payload.get(f"last_{span}")
        if not isinstance(span_payload, dict):
            return float("nan")
        return float(span_payload["test_error"])

    def last_span_gate_mi_mean_bits(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_mi = row.get("gate_mi")
        if not isinstance(gate_mi, dict):
            return float("nan")
        if "last_1" in gate_mi:
            return float(gate_mi[f"last_{span}"]["mean_mi_bits"])
        return float(gate_mi[feature_name][f"last_{span}"]["mean_mi_bits"])

    def last_span_gate_mi_variance_bits(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_mi = row.get("gate_mi")
        if not isinstance(gate_mi, dict):
            return float("nan")
        if "last_1" in gate_mi:
            return float(gate_mi[f"last_{span}"]["variance_mi_bits"])
        return float(gate_mi[feature_name][f"last_{span}"]["variance_mi_bits"])

    def last_span_gate_atlas_within_hamming(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_atlas = row.get("gate_atlas")
        if not isinstance(gate_atlas, dict):
            return float("nan")
        feature_payload = gate_atlas.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        span_payload = feature_payload.get(f"last_{span}")
        if not isinstance(span_payload, dict):
            return float("nan")
        return float(span_payload["mean_within_class_hamming"])

    def last_span_gate_atlas_n_eff(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_atlas = row.get("gate_atlas")
        if not isinstance(gate_atlas, dict):
            return float("nan")
        feature_payload = gate_atlas.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        span_payload = feature_payload.get(f"last_{span}")
        if not isinstance(span_payload, dict):
            return float("nan")
        return float(span_payload["mean_n_eff_prototypes"])

    def last_span_gate_atlas_scalar(row: dict[str, object], feature_name: str, span: int, key: str) -> float:
        gate_atlas = row.get("gate_atlas")
        if not isinstance(gate_atlas, dict):
            return float("nan")
        feature_payload = gate_atlas.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        span_payload = feature_payload.get(f"last_{span}")
        if not isinstance(span_payload, dict):
            return float("nan")
        value = span_payload.get(key)
        if value is None:
            return float("nan")
        return float(value)

    def last_span_num_unique_train_sign_codes(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_knn = row.get("gate_knn")
        if not isinstance(gate_knn, dict):
            return float("nan")
        if "last_1" in gate_knn:
            return float(gate_knn[f"last_{span}"]["num_unique_train_sign_codes"])
        feature_payload = gate_knn.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        span_payload = feature_payload.get(f"last_{span}")
        if not isinstance(span_payload, dict):
            return float("nan")
        value = span_payload.get("num_unique_train_sign_codes")
        if value is None:
            return float("nan")
        return float(value)

    def gate_theory_value(row: dict[str, object], key: str) -> float:
        gate_theory = row.get("gate_theory")
        if not isinstance(gate_theory, dict):
            return float("nan")
        value = gate_theory.get(key)
        if value is None:
            return float("nan")
        return float(value)

    def gate_robustness_value(row: dict[str, object], feature_name: str, key: str) -> float:
        gate_robustness = row.get("gate_robustness")
        if not isinstance(gate_robustness, dict):
            return float("nan")
        feature_payload = gate_robustness.get(feature_name)
        if not isinstance(feature_payload, dict):
            return float("nan")
        full_payload = feature_payload.get("full")
        if not isinstance(full_payload, dict):
            return float("nan")
        value = full_payload.get(key)
        if value is None:
            return float("nan")
        return float(value)

    grouped: dict[tuple[str, str, int, str, int, int, str], list[dict[str, object]]] = {}
    for item in results:
        arch = architecture_metadata_from_result(item)
        key = (
            str(item["family"]),
            str(item["dataset"]),
            int(item["subset_size"]),
            str(item["activation"]),
            int(arch["arch_width"]),
            int(arch["arch_depth"]),
            str(arch["arch_label"]),
        )
        grouped.setdefault(key, []).append(item)

    summary: list[dict[str, object]] = []
    for key, rows in sorted(grouped.items()):
        feature_name = "block_output_sign" if key[0] == "vit" else "default"
        magnitude_feature_name = "block_output_magnitude" if key[0] == "vit" else "default"
        test_errors = [float(row["test_error"]) for row in rows]
        last1_errors = [last_span_error(row, feature_name, 1) for row in rows]
        last2_errors = [last_span_error(row, feature_name, 2) for row in rows]
        last3_errors = [last_span_error(row, feature_name, 3) for row in rows]
        last1_accuracies = [1.0 - value for value in last1_errors]
        last1_magnitude_errors = [last_span_magnitude_error(row, magnitude_feature_name, 1) for row in rows]
        last2_magnitude_errors = [last_span_magnitude_error(row, magnitude_feature_name, 2) for row in rows]
        last3_magnitude_errors = [last_span_magnitude_error(row, magnitude_feature_name, 3) for row in rows]
        last1_magnitude_accuracies = [1.0 - value for value in last1_magnitude_errors]
        last1_train_loo_errors = [last_span_train_loo_error(row, feature_name, 1) for row in rows]
        last2_train_loo_errors = [last_span_train_loo_error(row, feature_name, 2) for row in rows]
        last3_train_loo_errors = [last_span_train_loo_error(row, feature_name, 3) for row in rows]
        last1_gate_mi_mean_bits = [last_span_gate_mi_mean_bits(row, feature_name, 1) for row in rows]
        last2_gate_mi_mean_bits = [last_span_gate_mi_mean_bits(row, feature_name, 2) for row in rows]
        last3_gate_mi_mean_bits = [last_span_gate_mi_mean_bits(row, feature_name, 3) for row in rows]
        last1_gate_mi_variance_bits = [last_span_gate_mi_variance_bits(row, feature_name, 1) for row in rows]
        last2_gate_mi_variance_bits = [last_span_gate_mi_variance_bits(row, feature_name, 2) for row in rows]
        last3_gate_mi_variance_bits = [last_span_gate_mi_variance_bits(row, feature_name, 3) for row in rows]
        last1_gate_atlas_within_hamming = [last_span_gate_atlas_within_hamming(row, feature_name, 1) for row in rows]
        last1_gate_atlas_n_eff = [last_span_gate_atlas_n_eff(row, feature_name, 1) for row in rows]
        last1_gate_atlas_num_active_bits = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "num_active_bits") for row in rows
        ]
        last1_gate_atlas_num_informative_active_bits = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "num_informative_active_bits") for row in rows
        ]
        last1_gate_atlas_active_fraction = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "active_fraction") for row in rows
        ]
        last1_gate_atlas_mean_bit_entropy_bits = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "mean_bit_entropy_bits") for row in rows
        ]
        last1_gate_atlas_active_only_sign_knn_accuracy = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "active_only_sign_knn_accuracy") for row in rows
        ]
        last1_gate_atlas_active_mean_var_c = [
            last_span_gate_atlas_scalar(row, feature_name, 1, "active_mean_var_c") for row in rows
        ]
        last1_num_unique_train_sign_codes = [last_span_num_unique_train_sign_codes(row, feature_name, 1) for row in rows]
        last2_num_unique_train_sign_codes = [last_span_num_unique_train_sign_codes(row, feature_name, 2) for row in rows]
        last3_num_unique_train_sign_codes = [last_span_num_unique_train_sign_codes(row, feature_name, 3) for row in rows]
        gate_theory_eps1 = [gate_theory_value(row, "epsilon_1_true") for row in rows]
        gate_theory_z1 = [gate_theory_value(row, "z1_median") for row in rows]
        robustness_feature_name = "mlp_hidden_sign" if key[0] == "vit" else "default"
        gate_robustness_r25 = [gate_robustness_value(row, robustness_feature_name, "r_25") for row in rows]
        gate_robustness_r50 = [gate_robustness_value(row, robustness_feature_name, "r_50") for row in rows]
        gate_robustness_r75 = [gate_robustness_value(row, robustness_feature_name, "r_75") for row in rows]
        summary.append(
            {
                "family": key[0],
                "dataset": key[1],
                "subset_size": key[2],
                "activation": key[3],
                "arch_width": key[4],
                "arch_depth": key[5],
                "arch_label": key[6],
                "arch_width_name": str(architecture_metadata_from_result(rows[0])["arch_width_name"]),
                "arch_depth_name": str(architecture_metadata_from_result(rows[0])["arch_depth_name"]),
                "num_seeds": len(rows),
                "mean_test_error": float(np.mean(test_errors)),
                "mean_gate_knn_accuracy_last_1": float(np.mean(last1_accuracies)),
                "mean_gate_knn_test_error_last_1": float(np.mean(last1_errors)),
                "mean_gate_knn_test_error_last_2": float(np.mean(last2_errors)),
                "mean_gate_knn_test_error_last_3": float(np.mean(last3_errors)),
                "mean_magnitude_knn_accuracy_last_1": safe_nanmean(last1_magnitude_accuracies),
                "mean_magnitude_knn_test_error_last_1": safe_nanmean(last1_magnitude_errors),
                "mean_magnitude_knn_test_error_last_2": safe_nanmean(last2_magnitude_errors),
                "mean_magnitude_knn_test_error_last_3": safe_nanmean(last3_magnitude_errors),
                "mean_gate_knn_train_loo_error_last_1": float(np.mean(last1_train_loo_errors)),
                "mean_gate_knn_train_loo_error_last_2": float(np.mean(last2_train_loo_errors)),
                "mean_gate_knn_train_loo_error_last_3": float(np.mean(last3_train_loo_errors)),
                "mean_gate_mi_mean_bits_last_1": safe_nanmean(last1_gate_mi_mean_bits),
                "mean_gate_mi_mean_bits_last_2": safe_nanmean(last2_gate_mi_mean_bits),
                "mean_gate_mi_mean_bits_last_3": safe_nanmean(last3_gate_mi_mean_bits),
                "mean_gate_mi_variance_bits_last_1": safe_nanmean(last1_gate_mi_variance_bits),
                "mean_gate_mi_variance_bits_last_2": safe_nanmean(last2_gate_mi_variance_bits),
                "mean_gate_mi_variance_bits_last_3": safe_nanmean(last3_gate_mi_variance_bits),
                "mean_gate_atlas_within_hamming_last_1": safe_nanmean(last1_gate_atlas_within_hamming),
                "mean_gate_atlas_n_eff_prototypes_last_1": safe_nanmean(last1_gate_atlas_n_eff),
                "mean_gate_atlas_num_active_bits_last_1": safe_nanmean(last1_gate_atlas_num_active_bits),
                "mean_gate_atlas_num_informative_active_bits_last_1": safe_nanmean(
                    last1_gate_atlas_num_informative_active_bits
                ),
                "mean_gate_atlas_active_fraction_last_1": safe_nanmean(last1_gate_atlas_active_fraction),
                "mean_gate_atlas_mean_bit_entropy_bits_last_1": safe_nanmean(last1_gate_atlas_mean_bit_entropy_bits),
                "mean_gate_atlas_active_only_sign_knn_accuracy_last_1": safe_nanmean(
                    last1_gate_atlas_active_only_sign_knn_accuracy
                ),
                "mean_gate_atlas_active_mean_var_c_last_1": safe_nanmean(last1_gate_atlas_active_mean_var_c),
                "mean_num_unique_train_sign_codes_last_1": safe_nanmean(last1_num_unique_train_sign_codes),
                "mean_num_unique_train_sign_codes_last_2": safe_nanmean(last2_num_unique_train_sign_codes),
                "mean_num_unique_train_sign_codes_last_3": safe_nanmean(last3_num_unique_train_sign_codes),
                "mean_gate_theory_epsilon_1_true": safe_nanmean(gate_theory_eps1),
                "mean_gate_theory_z1_median": safe_nanmean(gate_theory_z1),
                "mean_gate_robustness_r_25": safe_nanmean(gate_robustness_r25),
                "mean_gate_robustness_r_50": safe_nanmean(gate_robustness_r50),
                "mean_gate_robustness_r_75": safe_nanmean(gate_robustness_r75),
            }
        )
    return summary


def spec_to_json(spec: ExperimentSpec) -> str:
    return json.dumps(asdict(spec), indent=2)
