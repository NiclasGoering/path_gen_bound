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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from FFNN_reg.gate_extraction import extract_ffnn_gates
from Resnet.gate_extraction import extract_basicblock_resnet_gates
from ViT.gate_extraction import extract_vit_gates


SUPPORTED_DATASETS = {"mnist", "cifar10", "cifar100"}
SUPPORTED_FAMILIES = {"ffnn", "resnet18", "resnet50", "vit"}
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
    knn_k: int
    knn_test_chunk_size: int
    knn_train_block_size: int
    use_fp16_distance: bool
    last_layer_spans: list[int]
    max_saved_layers: int
    num_workers: int
    ffnn_hidden_dim: int
    ffnn_depth: int
    resnet_pool_size: int
    vit_patch_size: int
    vit_embed_dim: int
    vit_depth: int
    vit_num_heads: int
    vit_mlp_ratio: float
    vit_dropout: float
    vit_token_indices: Optional[list[int]]
    output_path: str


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
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    }
    if dataset not in stats:
        return None

    mean, std = stats[dataset]
    if normalized_family in {"resnet18", "resnet50", "vit"}:
        return transforms.Compose(
            [
                transforms.RandomCrop(image_size, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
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


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader | None,
    device: torch.device,
    spec: ExperimentSpec,
) -> dict[str, float]:
    model.to(device)
    lr = spec.lr * (spec.tanh_lr_scale if spec.activation == "tanh" else 1.0)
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

    train_accuracy = 0.0
    test_accuracy = 0.0
    epochs_trained = 0
    for epoch in range(1, spec.max_epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=float(spec.label_smoothing))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        epochs_trained = epoch
        if scheduler is not None:
            scheduler.step()
        train_accuracy = evaluate_accuracy(model, train_eval_loader, device)
        if test_loader is not None:
            test_accuracy = evaluate_accuracy(model, test_loader, device)
        if train_accuracy >= 1.0:
            break

    return {
        "epochs_trained": float(epochs_trained),
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
    }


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
            elif family in {"resnet18", "resnet50"}:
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


def majority_vote(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    ones = torch.ones_like(neighbor_labels, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, ones)
    return counts.argmax(dim=1)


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
    effective_k = max(1, min(int(k), int(train_features.size(0))))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    use_int8_matmul = (
        train_features.dtype == torch.int8
        and test_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and test_features.ndim == 2
        and train_features.size(1) == test_features.size(1)
        and train_features.size(1) % 16 == 0
    )
    feature_dtype = torch.int8 if use_int8_matmul else compute_dtype
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    num_classes = int(train_labels.max().item()) + 1
    predictions: list[torch.Tensor] = []

    for test_start in range(0, test_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.size(0))
        query = test_features[test_start:test_end].to(device=device, dtype=feature_dtype, non_blocking=True)
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(device=device, dtype=feature_dtype, non_blocking=True)
            if use_int8_matmul:
                scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)
            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)
        predictions.append(majority_vote(best_labels, num_classes=num_classes).cpu())
    return torch.cat(predictions, dim=0)


def compute_gate_knn_errors(
    train_layers_by_feature: dict[str, list[torch.Tensor]],
    train_labels: torch.Tensor,
    test_layers_by_feature: dict[str, list[torch.Tensor]],
    test_labels: torch.Tensor,
    device: torch.device,
    spec: ExperimentSpec,
    layer_names: list[str],
) -> dict[str, object]:
    results: dict[str, object] = {}
    for feature_name, train_layers in train_layers_by_feature.items():
        test_layers = test_layers_by_feature[feature_name]
        feature_results: dict[str, object] = {}
        for span in spec.last_layer_spans:
            train_features = torch.cat(train_layers[-span:], dim=1).to(torch.float32)
            test_features = torch.cat(test_layers[-span:], dim=1).to(torch.float32)
            predictions = knn_predict_sign(
                train_features=train_features,
                train_labels=train_labels,
                test_features=test_features,
                k=spec.knn_k,
                device=device,
                test_chunk_size=spec.knn_test_chunk_size,
                train_block_size=spec.knn_train_block_size,
                use_fp16_distance=spec.use_fp16_distance,
            )
            accuracy = float((predictions == test_labels).to(torch.float32).mean().item())
            key = f"last_{span}"
            feature_results[key] = {
                "accuracy": accuracy,
                "test_error": 1.0 - accuracy,
                "layers": layer_names[-span:],
            }
        results[feature_name] = feature_results
    return results


def run_single_experiment(spec: ExperimentSpec, device: torch.device) -> dict[str, object]:
    seed_everything(spec.seed)
    train_full, test_ds, in_channels, num_classes, image_size = build_dataset(spec.dataset, spec.family)
    train_eval_ds = sample_subset(train_full, spec.subset_size, spec.seed)
    train_ds = build_training_subset(train_eval_ds, spec.dataset, spec.family, image_size)
    train_loader = build_loader(train_ds, spec.batch_size, True, spec.num_workers)
    train_eval_loader = build_loader(train_eval_ds, spec.eval_batch_size, False, spec.num_workers)
    test_loader = build_loader(test_ds, spec.eval_batch_size, False, spec.num_workers)

    model = build_model(spec, in_channels=in_channels, num_classes=num_classes, image_size=image_size)
    train_metrics = train_model(
        model=model,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=test_loader,
        device=device,
        spec=spec,
    )

    vit_token_indices = spec.vit_token_indices
    if spec.family == "vit" and vit_token_indices is None:
        vit_token_indices = [-1]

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
    gate_knn_results = compute_gate_knn_errors(
        train_layers_by_feature=train_layers_by_feature,
        train_labels=train_labels,
        test_layers_by_feature=test_layers_by_feature,
        test_labels=test_labels,
        device=device,
        spec=spec,
        layer_names=layer_names,
    )

    return {
        "family": spec.family,
        "dataset": spec.dataset,
        "subset_size": spec.subset_size,
        "seed": spec.seed,
        "activation": spec.activation,
        "epochs_trained": int(train_metrics["epochs_trained"]),
        "train_accuracy": train_metrics["train_accuracy"],
        "train_error": 1.0 - float(train_metrics["train_accuracy"]),
        "test_accuracy": train_metrics["test_accuracy"],
        "test_error": 1.0 - float(train_metrics["test_accuracy"]),
        "learning_rate": train_metrics["learning_rate"],
        "knn_k": spec.knn_k,
        "gate_feature_layers": layer_names,
        "gate_knn": gate_knn_results,
        "hyperparameters": {
            "batch_size": spec.batch_size,
            "eval_batch_size": spec.eval_batch_size,
            "max_epochs": spec.max_epochs,
            "weight_decay": spec.weight_decay,
            "tanh_lr_scale": spec.tanh_lr_scale,
            "ffnn_hidden_dim": spec.ffnn_hidden_dim,
            "ffnn_depth": spec.ffnn_depth,
            "resnet_pool_size": spec.resnet_pool_size,
            "vit_patch_size": spec.vit_patch_size,
            "vit_embed_dim": spec.vit_embed_dim,
            "vit_depth": spec.vit_depth,
            "vit_num_heads": spec.vit_num_heads,
            "vit_mlp_ratio": spec.vit_mlp_ratio,
            "vit_dropout": spec.vit_dropout,
            "vit_token_indices": vit_token_indices,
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
    result = run_single_experiment(spec, device=parse_device(args.device))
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
                        stem = f"{family}_{dataset}_{subset_size}_{activation}_seed{seed}"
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
                                knn_k=int(config["knn_k"]),
                                knn_test_chunk_size=int(config["knn_test_chunk_size"]),
                                knn_train_block_size=int(config["knn_train_block_size"]),
                                use_fp16_distance=bool(config.get("use_fp16_distance", True)),
                                last_layer_spans=[int(item) for item in config["last_layer_spans"]],
                                max_saved_layers=max(int(item) for item in config["last_layer_spans"]),
                                num_workers=int(config.get("num_workers", 0)),
                                ffnn_hidden_dim=int(dataset_overrides.get("ffnn_hidden_dim", config["ffnn_hidden_dim"])),
                                ffnn_depth=int(dataset_overrides.get("ffnn_depth", config["ffnn_depth"])),
                                resnet_pool_size=int(dataset_overrides.get("resnet_pool_size", config["resnet_pool_size"])),
                                vit_patch_size=int(dataset_overrides.get("vit_patch_size", config["vit_patch_size"])),
                                vit_embed_dim=int(dataset_overrides.get("vit_embed_dim", config["vit_embed_dim"])),
                                vit_depth=int(dataset_overrides.get("vit_depth", config["vit_depth"])),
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
                                output_path=str(output_dir / "runs" / f"{stem}.json"),
                            )
                        )
    return specs


def summarize_results(results: list[dict[str, object]]) -> list[dict[str, object]]:
    def last_span_error(row: dict[str, object], feature_name: str, span: int) -> float:
        gate_knn = row["gate_knn"]
        if "last_1" in gate_knn:
            return float(gate_knn[f"last_{span}"]["test_error"])
        return float(gate_knn[feature_name][f"last_{span}"]["test_error"])

    grouped: dict[tuple[str, str, int, str], list[dict[str, object]]] = {}
    for item in results:
        key = (
            str(item["family"]),
            str(item["dataset"]),
            int(item["subset_size"]),
            str(item["activation"]),
        )
        grouped.setdefault(key, []).append(item)

    summary: list[dict[str, object]] = []
    for key, rows in sorted(grouped.items()):
        feature_name = "block_output_sign" if key[0] == "vit" else "default"
        test_errors = [float(row["test_error"]) for row in rows]
        last1_errors = [last_span_error(row, feature_name, 1) for row in rows]
        last2_errors = [last_span_error(row, feature_name, 2) for row in rows]
        last3_errors = [last_span_error(row, feature_name, 3) for row in rows]
        summary.append(
            {
                "family": key[0],
                "dataset": key[1],
                "subset_size": key[2],
                "activation": key[3],
                "num_seeds": len(rows),
                "mean_test_error": float(np.mean(test_errors)),
                "mean_gate_knn_test_error_last_1": float(np.mean(last1_errors)),
                "mean_gate_knn_test_error_last_2": float(np.mean(last2_errors)),
                "mean_gate_knn_test_error_last_3": float(np.mean(last3_errors)),
            }
        )
    return summary


def spec_to_json(spec: ExperimentSpec) -> str:
    return json.dumps(asdict(spec), indent=2)
