#!/usr/bin/env python3
"""
Zhang-style corruption experiment comparing distributed agreement Delta against
standard complexity measures on CIFAR-10 and SVHN.

The script is self-contained and designed for a single GPU run. It trains
multiple ResNet-18 and FFNN variants, extracts pre-ReLU sign codes, computes
complexity metrics, saves results incrementally to JSON, and generates plots.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import multiprocessing as mp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
NUM_CLASSES = 10
DEFAULT_SEED = 42
CORRUPTION_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
FAST_CORRUPTION_LEVELS = [0.0, 0.5, 1.0]
FFNN_CORRUPTION_LEVELS = [0.0, 0.5, 1.0]
FFNN_CONFIGS = [
     (1, 128),
    (1, 512),
    (1, 2048),
    (2, 128),
    (2, 512),
    (2, 2048),
    (4, 256),
    (4, 512),
    (4, 1024),
    (4, 2048),
    (6, 512),
    (6, 1024),
    (8, 512),
    (8, 1024),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_fast_kernels() -> None:
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def set_eval_determinism(enabled: bool) -> None:
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled


def as_python_float(value: float) -> float:
    if isinstance(value, (np.floating,)):
        value = float(value)
    if math.isnan(value) or math.isinf(value):
        return float(value)
    return float(value)


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(x_arr)
    if n < 2:
        return float("nan")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        dx = x_arr[i + 1 :] - x_arr[i]
        dy = y_arr[i + 1 :] - y_arr[i]
        sx = np.sign(dx)
        sy = np.sign(dy)
        concordant += int(np.sum((sx * sy) > 0))
        discordant += int(np.sum((sx * sy) < 0))
        ties_x += int(np.sum((sx == 0) & (sy != 0)))
        ties_y += int(np.sum((sx != 0) & (sy == 0)))
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0:
        return float("nan")
    return (concordant - discordant) / denom


@dataclass(frozen=True)
class ExperimentConfig:
    arch: str
    dataset: str
    corruption: float
    width_mult: Optional[float] = None
    depth: Optional[int] = None
    width: Optional[int] = None

    def key(self) -> Tuple:
        return (
            self.arch,
            self.dataset,
            None if self.width_mult is None else round(self.width_mult, 6),
            self.depth,
            self.width,
            round(self.corruption, 6),
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "arch": self.arch,
            "dataset": self.dataset,
            "width_mult": self.width_mult,
            "depth": self.depth,
            "width": self.width,
            "corruption": self.corruption,
        }


class CorruptedLabeledDataset(Dataset):
    """
    Dataset wrapper that returns image, corrupted_label, clean_label, index.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        clean_labels: Sequence[int],
        corrupted_labels: Sequence[int],
        transform=None,
    ) -> None:
        self.base_dataset = base_dataset
        self.clean_labels = np.asarray(clean_labels, dtype=np.int64)
        self.corrupted_labels = np.asarray(corrupted_labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.clean_labels)

    def __getitem__(self, index: int):
        image, _ = self.base_dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return (
            image,
            int(self.corrupted_labels[index]),
            int(self.clean_labels[index]),
            index,
        )


def get_targets(dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        targets = dataset.targets
    elif hasattr(dataset, "labels"):
        targets = dataset.labels
    else:
        raise AttributeError("Dataset has no targets/labels attribute.")
    if isinstance(targets, list):
        return np.asarray(targets, dtype=np.int64)
    if torch.is_tensor(targets):
        return targets.cpu().numpy().astype(np.int64)
    return np.asarray(targets, dtype=np.int64)


def build_base_datasets(root: Path) -> Dict[str, Dict[str, Dataset]]:
    return {
        "cifar10": {
            "train": datasets.CIFAR10(root=root, train=True, download=True, transform=None),
            "test": datasets.CIFAR10(root=root, train=False, download=True, transform=None),
        },
        "svhn": {
            "train": datasets.SVHN(root=root, split="train", download=True, transform=None),
            "test": datasets.SVHN(root=root, split="test", download=True, transform=None),
        },
    }


def build_transforms(dataset_name: str) -> Tuple[transforms.Compose, transforms.Compose]:
    if dataset_name == "cifar10":
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
            ]
        )
        eval_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
        )
    elif dataset_name == "svhn":
        train_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)]
        )
        eval_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)]
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return train_transform, eval_transform


def config_seed(base_seed: int, config: ExperimentConfig) -> int:
    text = json.dumps(config.as_dict(), sort_keys=True)
    hashed = 0
    for char in text:
        hashed = (hashed * 131 + ord(char)) % (2**31 - 1)
    return (base_seed + hashed) % (2**31 - 1)


def worker_init_fn(worker_id: int) -> None:
    worker_seed = (torch.initial_seed() % (2**32)) + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_corrupted_labels(
    clean_labels: np.ndarray,
    corruption: float,
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    clean_labels = np.asarray(clean_labels, dtype=np.int64)
    corrupted = clean_labels.copy()
    n = len(clean_labels)
    num_corrupt = int(round(corruption * n))
    if num_corrupt == 0:
        return corrupted, np.empty(0, dtype=np.int64)
    corrupt_idx = rng.choice(n, size=num_corrupt, replace=False)
    corrupted[corrupt_idx] = rng.integers(0, num_classes, size=num_corrupt, endpoint=False)
    return corrupted, np.sort(corrupt_idx)


def make_dataloaders(
    base_datasets: Dict[str, Dict[str, Dataset]],
    dataset_name: str,
    corruption: float,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray, np.ndarray, np.ndarray]:
    base_train = base_datasets[dataset_name]["train"]
    base_test = base_datasets[dataset_name]["test"]
    clean_train_labels = get_targets(base_train)
    clean_test_labels = get_targets(base_test)
    corrupted_labels, corrupt_idx = make_corrupted_labels(clean_train_labels, corruption, seed)
    train_transform, eval_transform = build_transforms(dataset_name)

    train_dataset = CorruptedLabeledDataset(
        base_dataset=base_train,
        clean_labels=clean_train_labels,
        corrupted_labels=corrupted_labels,
        transform=train_transform,
    )
    train_eval_dataset = CorruptedLabeledDataset(
        base_dataset=base_train,
        clean_labels=clean_train_labels,
        corrupted_labels=corrupted_labels,
        transform=eval_transform,
    )
    test_dataset = CorruptedLabeledDataset(
        base_dataset=base_test,
        clean_labels=clean_test_labels,
        corrupted_labels=clean_test_labels,
        transform=eval_transform,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn,
    )

    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_kwargs
    )
    train_eval_loader = DataLoader(
        train_eval_dataset, shuffle=False, **loader_kwargs
    )
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return (
        train_loader,
        train_eval_loader,
        test_loader,
        corrupted_labels,
        clean_train_labels,
        corrupt_idx,
    )


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.pre_relu: Optional[Tensor] = None

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        self.pre_relu = out
        out = F.relu(out, inplace=False)
        return out


class CIFARResNet(nn.Module):
    def __init__(self, width_mult: float = 1.0, num_classes: int = NUM_CLASSES):
        super().__init__()
        base_channels = [64, 128, 256, 512]
        channels = [max(1, int(round(c * width_mult))) for c in base_channels]
        self.channels = channels
        self.width_mult = width_mult
        self.conv1 = nn.Conv2d(3, channels[0], 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.layer1 = self._make_layer(channels[0], channels[0], num_blocks=2, stride=1)
        self.layer2 = self._make_layer(channels[0], channels[1], num_blocks=2, stride=2)
        self.layer3 = self._make_layer(channels[1], channels[2], num_blocks=2, stride=2)
        self.layer4 = self._make_layer(channels[2], channels[3], num_blocks=2, stride=2)
        self.fc = nn.Linear(channels[3], num_classes)

    def _make_layer(self, in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)

    def forward_with_features(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor], Tensor]:
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        layer2_pre = self.layer2[-1].pre_relu
        layer3_pre = self.layer3[-1].pre_relu
        layer4_pre = self.layer4[-1].pre_relu
        assert layer2_pre is not None and layer3_pre is not None and layer4_pre is not None

        # We intentionally threshold the spatially averaged PRE-ReLU tensor here.
        # Each bit therefore records whether a channel's mean pre-activation is
        # positive, which is consistent with the pooled representation scale used
        # at the classifier while avoiding the post-ReLU all-nonnegative bug.
        pooled = F.adaptive_avg_pool2d(layer4_pre, 1).flatten(1)
        logits = self.fc(F.adaptive_avg_pool2d(out, 1).flatten(1))
        features = {
            "layer2": F.adaptive_avg_pool2d(layer2_pre, 1).flatten(1),
            "layer3": F.adaptive_avg_pool2d(layer3_pre, 1).flatten(1),
            "last": pooled,
        }
        return logits, features, pooled

    def classifier_weight(self) -> Tensor:
        return self.fc.weight


class FFNN(nn.Module):
    def __init__(self, input_dim: int, hidden_widths: Sequence[int], num_classes: int):
        super().__init__()
        dims = [input_dim] + list(hidden_widths)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(hidden_widths))]
        )
        self.output_layer = nn.Linear(hidden_widths[-1], num_classes)
        self.pre_activations: List[Tensor] = []

    def forward(self, x: Tensor) -> Tensor:
        h = x.flatten(1)
        self.pre_activations = []
        for layer in self.hidden_layers:
            z = layer(h)
            self.pre_activations.append(z)
            h = F.relu(z, inplace=False)
        return self.output_layer(h)

    def forward_with_features(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor], Tensor]:
        logits = self.forward(x)
        features = {
            f"layer{i + 1}": z for i, z in enumerate(self.pre_activations)
        }
        last = self.pre_activations[-1]
        features["last"] = last
        return logits, features, last

    def classifier_weight(self) -> Tensor:
        return self.output_layer.weight


def maybe_compile(model: nn.Module) -> nn.Module:
    if not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model)
    except Exception as exc:
        print(f"[warn] torch.compile unavailable: {exc}")
        return model


def build_model(config: ExperimentConfig) -> nn.Module:
    if config.arch == "resnet18":
        return CIFARResNet(width_mult=float(config.width_mult), num_classes=NUM_CLASSES)
    if config.arch == "ffnn":
        input_dim = 3 * 32 * 32
        hidden_widths = [int(config.width)] * int(config.depth)
        return FFNN(input_dim=input_dim, hidden_widths=hidden_widths, num_classes=NUM_CLASSES)
    raise ValueError(f"Unknown architecture: {config.arch}")


def unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def _asam_scale(param: Tensor, eta: float) -> Tensor:
    if param.ndim <= 1:
        return torch.ones_like(param)
    return param.abs().add(eta)


def _asam_perturb_(model: nn.Module, rho: float, eta: float) -> List[Tensor]:
    grad_norm_sq = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        scale = _asam_scale(param, eta)
        grad_norm_sq += torch.sum((scale * param.grad) ** 2)
    grad_norm = torch.sqrt(grad_norm_sq) + 1e-12

    epsilons: List[Tensor] = []
    for param in model.parameters():
        if param.grad is None:
            epsilons.append(torch.zeros_like(param))
            continue
        scale = _asam_scale(param, eta)
        epsilon = (scale ** 2) * param.grad * (rho / grad_norm)
        param.add_(epsilon)
        epsilons.append(epsilon)
    return epsilons


def _asam_restore_(model: nn.Module, epsilons: List[Tensor]) -> None:
    for param, epsilon in zip(model.parameters(), epsilons):
        if param.grad is None:
            continue
        param.sub_(epsilon)


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    arch: str,
    early_stop_acc: Optional[float],
    early_stop_patience: int,
    use_asam: bool,
    asam_rho: float,
    asam_eta: float,
) -> Tuple[float, int]:
    model.to(device)
    if arch == "resnet18":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=False,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler(device="cuda", enabled=device.type == "cuda")
    train_start = time.time()
    epochs_run = 0
    if early_stop_acc is not None:
        patience_left = max(1, early_stop_patience)
    else:
        patience_left = 0
    for epoch in range(epochs):
        model.train()
        running_correct = 0
        running_total = 0
        for images, corrupted_labels, _, _ in train_loader:
            images = images.to(device, non_blocking=True)
            corrupted_labels = corrupted_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_asam:
                with autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits_orig = model(images)
                    loss = F.cross_entropy(logits_orig, corrupted_labels)
                scaler.scale(loss).backward()
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                epsilons = _asam_perturb_(model, asam_rho, asam_eta)
                optimizer.zero_grad(set_to_none=True)
                with autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits_pert = model(images)
                    loss = F.cross_entropy(logits_pert, corrupted_labels)
                scaler.scale(loss).backward()
                _asam_restore_(model, epsilons)
                scaler.step(optimizer)
                scaler.update()
                logits = logits_orig
            else:
                with autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = model(images)
                    loss = F.cross_entropy(logits, corrupted_labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            running_correct += (logits.argmax(dim=1) == corrupted_labels).sum().item()
            running_total += corrupted_labels.numel()
        scheduler.step()
        train_acc = running_correct / max(1, running_total)
        current_lr = scheduler.get_last_lr()[0]
        if ((epoch + 1) % 20 == 0) or ((epoch + 1) == epochs):
            print(
                f"    epoch {epoch + 1:03d}/{epochs} "
                f"train_acc_corrupted={train_acc:.4f} lr={current_lr:.4e}"
            )
        epochs_run = epoch + 1
        if early_stop_acc is not None:
            if train_acc >= early_stop_acc:
                patience_left -= 1
                if patience_left <= 0:
                    print(
                        f"    early stop at epoch {epochs_run}/{epochs} "
                        f"(train_acc_corrupted={train_acc:.4f} >= {early_stop_acc:.2f})"
                    )
                    break
            else:
                patience_left = max(1, early_stop_patience)
    return time.time() - train_start, epochs_run


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    corrupted_correct = 0
    clean_correct = 0
    total = 0
    for images, corrupted_labels, clean_labels, _ in loader:
        images = images.to(device, non_blocking=True)
        corrupted_labels = corrupted_labels.to(device, non_blocking=True)
        clean_labels = clean_labels.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
        preds = logits.argmax(dim=1)
        corrupted_correct += (preds == corrupted_labels).sum().item()
        clean_correct += (preds == clean_labels).sum().item()
        total += clean_labels.numel()
    return {
        "acc_corrupted": corrupted_correct / max(1, total),
        "acc_clean": clean_correct / max(1, total),
    }


@torch.no_grad()
def collect_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    labels_clean: List[Tensor] = []
    labels_corrupt: List[Tensor] = []
    logits_all: List[Tensor] = []
    preacts_by_layer: Dict[str, List[Tensor]] = {}
    signs_by_layer: Dict[str, List[Tensor]] = {}

    for images, corrupted_labels, clean_labels, _ in loader:
        images = images.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, feature_map, last_preact = model.forward_with_features(images)
        labels_clean.append(clean_labels.clone())
        labels_corrupt.append(corrupted_labels.clone())
        logits_all.append(logits.float().cpu())
        for name, preact in feature_map.items():
            preact_cpu = preact.float().cpu()
            sign_cpu = (preact_cpu > 0).float()
            preacts_by_layer.setdefault(name, []).append(preact_cpu)
            signs_by_layer.setdefault(name, []).append(sign_cpu)

    preacts = {k: torch.cat(v, dim=0) for k, v in preacts_by_layer.items()}
    signs = {k: torch.cat(v, dim=0) for k, v in signs_by_layer.items()}
    logits = torch.cat(logits_all, dim=0)
    clean = torch.cat(labels_clean, dim=0).long()
    corrupt = torch.cat(labels_corrupt, dim=0).long()

    active_frac = signs["last"].mean().item()
    print(f"    extracted sign codes: active_frac={active_frac:.4f}")
    if active_frac > 0.95:
        raise RuntimeError(
            f"BAD: active_frac={active_frac:.6f} — almost all neurons active. "
            "This means you are extracting POST-ReLU activations (all non-negative). "
            "Fix the sign code extraction to use PRE-ReLU values."
        )
    if active_frac < 0.01:
        print(
            f"    [warn] active_frac={active_frac:.6f} — almost all neurons dead. "
            "Sign codes will be mostly zeros. Delta may be unreliable."
        )

    return {
        "preacts": preacts,
        "signs": signs,
        "logits": logits,
        "labels_clean": clean,
        "labels_corrupt": corrupt,
    }


def compute_delta(labels: Tensor, gates: Tensor, num_classes: int) -> float:
    labels = labels.long()
    gates = gates.float()
    class_rates = []
    for c in range(num_classes):
        mask = labels == c
        if not torch.any(mask):
            class_rates.append(torch.zeros(gates.shape[1], dtype=gates.dtype))
        else:
            class_rates.append(gates[mask].mean(dim=0))
    rates = torch.stack(class_rates, dim=0)
    variances = rates.var(dim=0, unbiased=False)
    scale = 2.0 * num_classes / (num_classes - 1)
    return float((scale * variances).mean().item())


def compute_knn_accuracy(
    train_signs: Tensor,
    train_labels: Tensor,
    test_signs: Tensor,
    test_labels: Tensor,
    k: int = 10,
    chunk_size: int = 256,
) -> float:
    train_pm = train_signs.mul(2.0).sub(1.0).float()
    test_pm = test_signs.mul(2.0).sub(1.0).float()
    train_pm_t = train_pm.t().contiguous()
    preds = []
    for start in range(0, test_pm.shape[0], chunk_size):
        end = min(start + chunk_size, test_pm.shape[0])
        sims = test_pm[start:end] @ train_pm_t
        _, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=False)
        topk_labels = train_labels[topk_idx]
        one_hot = F.one_hot(topk_labels, num_classes=NUM_CLASSES).sum(dim=1)
        preds.append(one_hot.argmax(dim=1))
    pred = torch.cat(preds, dim=0)
    return float((pred == test_labels).float().mean().item())


def compute_continuous_knn_accuracy(
    train_preacts: Tensor,
    train_labels: Tensor,
    test_preacts: Tensor,
    test_labels: Tensor,
    k: int = 10,
    chunk_size: int = 256,
) -> float:
    train_normed = F.normalize(train_preacts.float(), dim=1)
    test_normed = F.normalize(test_preacts.float(), dim=1)
    train_normed_t = train_normed.t().contiguous()
    preds = []
    for start in range(0, test_normed.shape[0], chunk_size):
        end = min(start + chunk_size, test_normed.shape[0])
        sims = test_normed[start:end] @ train_normed_t
        _, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=False)
        topk_labels = train_labels[topk_idx]
        one_hot = F.one_hot(topk_labels, num_classes=NUM_CLASSES).sum(dim=1)
        preds.append(one_hot.argmax(dim=1))
    pred = torch.cat(preds, dim=0)
    return float((pred == test_labels).float().mean().item())


def compute_epsilon_and_cv(
    z_train: Tensor,
    train_signs: Tensor,
    classifier_weight: Tensor,
) -> Tuple[float, float]:
    magnitudes = z_train.abs()
    active_mask = train_signs > 0
    n_samples = float(magnitudes.shape[0])

    # mu_bar_j = (1/n) sum_i g_{ij} * m_{ij}
    mu_bar = (magnitudes * active_mask.float()).sum(dim=0) / n_samples

    # epsilon_c(x) = sum_j w_c[j] * g_j(x) * (m_j(x) - mu_bar_j)
    deviations = (magnitudes - mu_bar.unsqueeze(0)) * active_mask.float()
    eps = deviations @ classifier_weight.t().cpu().float()
    epsilon_max = float(eps.abs().max().item())

    active_counts = active_mask.sum(dim=0).clamp_min(1).float()
    mean_m_given_active = (magnitudes * active_mask.float()).sum(dim=0) / active_counts
    var_m = (
        (magnitudes - mean_m_given_active.unsqueeze(0)).pow(2) * active_mask.float()
    ).sum(dim=0) / active_counts
    std_m = torch.sqrt(torch.clamp(var_m, min=0.0))
    valid = mean_m_given_active > 1e-12
    cv = torch.zeros_like(mean_m_given_active)
    cv[valid] = std_m[valid] / mean_m_given_active[valid]
    cv_m = float(cv[valid].mean().item()) if torch.any(valid) else 0.0
    return epsilon_max, cv_m


def compute_margins(logits: Tensor, labels: Tensor) -> Tuple[float, float]:
    n = logits.shape[0]
    correct_logits = logits[torch.arange(n), labels]
    masked = logits.clone()
    masked[torch.arange(n), labels] = -1e9
    margin = correct_logits - masked.max(dim=1).values
    return float(margin.min().item()), float(margin.mean().item())


def iter_weight_tensors(model: nn.Module) -> Iterable[Tensor]:
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            yield module.weight.detach().float().cpu()


def compute_log_norm_products(model: nn.Module) -> Tuple[float, float]:
    spectral_logs = []
    frob_logs = []
    for weight in iter_weight_tensors(model):
        matrix = weight.reshape(weight.shape[0], -1)
        sigma = torch.linalg.svdvals(matrix)[0].item()
        frob = torch.linalg.norm(matrix, ord="fro").item()
        spectral_logs.append(math.log(max(sigma, 1e-30)))
        frob_logs.append(math.log(max(frob, 1e-30)))
    return float(sum(spectral_logs)), float(sum(frob_logs))


def flatten_tensors(tensors: Sequence[Tensor]) -> Tensor:
    return torch.cat([t.reshape(-1) for t in tensors if t is not None])


def model_parameter_tensors(model: nn.Module) -> List[Tensor]:
    return [p for p in model.parameters() if p.requires_grad]


def subset_from_loader_dataset(loader: DataLoader, max_samples: int, seed: int) -> Dataset:
    dataset = loader.dataset
    n = len(dataset)
    if n <= max_samples:
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=max_samples, replace=False)
    return Subset(dataset, indices.tolist())


def make_subset_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn,
    )


def compute_sharpness(
    model: nn.Module,
    train_eval_loader: DataLoader,
    device: torch.device,
    seed: int,
    num_workers: int,
    max_samples: int = 1024,
    iters: int = 20,
) -> float:
    model.eval()
    dataset = subset_from_loader_dataset(train_eval_loader, max_samples=max_samples, seed=seed)
    loader = make_subset_loader(dataset, batch_size=128, num_workers=0, pin_memory=False)
    params = model_parameter_tensors(model)
    total_dim = sum(p.numel() for p in params)
    v = torch.randn(total_dim, device=device)
    v = v / (v.norm() + 1e-12)

    def hvp(vec: Tensor) -> Tensor:
        hv_accum = torch.zeros_like(vec)
        count = 0
        for images, corrupted_labels, _, _ in loader:
            images = images.to(device, non_blocking=True)
            corrupted_labels = corrupted_labels.to(device, non_blocking=True)
            with autocast(device_type=device.type, enabled=False):
                logits = model(images.float())
                loss = F.cross_entropy(logits, corrupted_labels)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            grad_flat = flatten_tensors(grads)
            grad_dot = torch.dot(grad_flat, vec)
            hv = torch.autograd.grad(grad_dot, params, retain_graph=False)
            hv_flat = flatten_tensors(hv).detach()
            hv_accum += hv_flat * images.shape[0]
            count += images.shape[0]
        return hv_accum / max(1, count)

    eigval = 0.0
    for _ in range(iters):
        hv = hvp(v)
        eigval = torch.dot(v, hv).item()
        norm_hv = hv.norm().item()
        if norm_hv < 1e-12:
            return float(abs(eigval))
        v = hv / norm_hv
    return float(abs(eigval))


@torch.no_grad()
def noisy_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, corrupted_labels, _, _ in loader:
        images = images.to(device, non_blocking=True)
        corrupted_labels = corrupted_labels.to(device, non_blocking=True)
        logits = model(images)
        correct += (logits.argmax(dim=1) == corrupted_labels).sum().item()
        total += corrupted_labels.numel()
    return correct / max(1, total)


def compute_pac_bayes_flatness(
    model: nn.Module,
    train_eval_loader: DataLoader,
    device: torch.device,
    seed: int,
    num_workers: int,
    original_train_acc: float,
) -> Dict[str, object]:
    del original_train_acc
    sigma_grid = np.logspace(-4, -1, num=13).tolist()
    dataset = subset_from_loader_dataset(train_eval_loader, max_samples=2048, seed=seed + 7)
    loader = make_subset_loader(dataset, batch_size=128, num_workers=0, pin_memory=False)
    params = [p for p in model.parameters()]
    reference_acc = noisy_accuracy(model, loader, device)
    if reference_acc <= 0:
        return {
            "pac_bayes_flatness": 0.0,
            "pac_bayes_reference_acc": 0.0,
            "pac_bayes_curve_sigmas": sigma_grid,
            "pac_bayes_curve_accs": [0.0 for _ in sigma_grid],
        }
    best_sigma = 0.0
    curve_accs: List[float] = []
    for sigma in sigma_grid:
        trial_accs = []
        state_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for trial in range(3):
            generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
            generator.manual_seed(seed + 1000 * int(round(sigma * 1e6)) + trial)
            with torch.no_grad():
                for p in params:
                    noise = torch.randn(
                        p.shape,
                        generator=generator,
                        device=p.device,
                        dtype=p.dtype,
                    ) * sigma
                    p.add_(noise)
            trial_accs.append(noisy_accuracy(model, loader, device))
            model.load_state_dict(state_backup)
        mean_acc = float(np.mean(trial_accs))
        curve_accs.append(mean_acc)
        if mean_acc >= 0.9 * reference_acc:
            best_sigma = sigma
    return {
        "pac_bayes_flatness": float(best_sigma),
        "pac_bayes_reference_acc": float(reference_acc),
        "pac_bayes_curve_sigmas": [float(s) for s in sigma_grid],
        "pac_bayes_curve_accs": [float(a) for a in curve_accs],
    }


def compute_path_norm_log(model: nn.Module) -> float:
    weights = list(iter_weight_tensors(model))
    if not weights:
        return 0.0
    log_norms = []
    for weight in weights:
        mat = weight.reshape(weight.shape[0], -1)
        log_norms.append(math.log(max(mat.norm(p=1).item(), 1e-30)))
    return float(sum(log_norms))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def extract_metric_bundle(
    model: nn.Module,
    train_features: Dict[str, object],
    test_features: Dict[str, object],
    config: ExperimentConfig,
    train_acc_corrupted: float,
    num_workers: int,
    device: torch.device,
    train_eval_loader: DataLoader,
    seed: int,
) -> Dict[str, object]:
    labels_clean = train_features["labels_clean"]
    labels_corrupt = train_features["labels_corrupt"]
    train_signs = train_features["signs"]
    train_preacts = train_features["preacts"]
    train_logits = train_features["logits"]
    test_signs = test_features["signs"]
    test_labels = test_features["labels_clean"]

    deltas = {}
    if config.arch == "resnet18":
        deltas["Delta_layer2"] = compute_delta(labels_clean, train_signs["layer2"], NUM_CLASSES)
        deltas["Delta_layer3"] = compute_delta(labels_clean, train_signs["layer3"], NUM_CLASSES)
    else:
        for layer_name, signs in train_signs.items():
            if layer_name != "last":
                deltas[f"Delta_{layer_name}"] = compute_delta(labels_clean, signs, NUM_CLASSES)
    deltas["Delta_last"] = compute_delta(labels_clean, train_signs["last"], NUM_CLASSES)

    if config.corruption >= 0.999 and deltas["Delta_last"] >= 0.01:
        print(
            f"[warn] corruption=1.0 but Delta_last={deltas['Delta_last']:.6f} "
            "is not close to 0; verify clean-label Delta interpretation."
        )

    gate_knn_acc = compute_knn_accuracy(
        train_signs=train_signs["last"],
        train_labels=labels_clean,
        test_signs=test_signs["last"],
        test_labels=test_labels,
        k=10,
        chunk_size=256,
    )
    continuous_knn_acc = compute_continuous_knn_accuracy(
        train_preacts=train_preacts["last"],
        train_labels=labels_clean,
        test_preacts=test_features["preacts"]["last"],
        test_labels=test_labels,
        k=10,
        chunk_size=256,
    )

    classifier_weight = model.classifier_weight().detach().float().cpu()
    epsilon_max, cv_m = compute_epsilon_and_cv(
        z_train=train_preacts["last"],
        train_signs=train_signs["last"],
        classifier_weight=classifier_weight,
    )
    gamma_min_corrupt, gamma_mean_corrupt = compute_margins(train_logits, labels_corrupt)
    gamma_min_clean, gamma_mean_clean = compute_margins(train_logits, labels_clean)
    spectral_log, frob_log = compute_log_norm_products(model)
    sharpness = compute_sharpness(
        model=model,
        train_eval_loader=train_eval_loader,
        device=device,
        seed=seed + 17,
        num_workers=num_workers,
        max_samples=1024,
        iters=20,
    )
    pac_bayes = compute_pac_bayes_flatness(
        model=model,
        train_eval_loader=train_eval_loader,
        device=device,
        seed=seed + 23,
        num_workers=num_workers,
        original_train_acc=train_acc_corrupted,
    )
    path_norm_log = compute_path_norm_log(model)
    active_frac = float(train_signs["last"].mean().item())
    dead_neurons = int((train_signs["last"].sum(dim=0) == 0).sum().item())
    gate_only_margin = max(0.0, gamma_min_clean - 2.0 * epsilon_max)

    metrics = {
        **deltas,
        "gate_knn_acc": gate_knn_acc,
        "continuous_knn_acc": continuous_knn_acc,
        "epsilon_max": epsilon_max,
        "CV_m": cv_m,
        "gamma_min": gamma_min_corrupt,
        "gamma_mean": gamma_mean_corrupt,
        "gamma_min_clean": gamma_min_clean,
        "gamma_mean_clean": gamma_mean_clean,
        "gate_only_margin": gate_only_margin,
        "spectral_product_log": spectral_log,
        "frobenius_product_log": frob_log,
        "sharpness": sharpness,
        "pac_bayes_flatness": pac_bayes["pac_bayes_flatness"],
        "pac_bayes_reference_acc": pac_bayes["pac_bayes_reference_acc"],
        "pac_bayes_curve_sigmas": pac_bayes["pac_bayes_curve_sigmas"],
        "pac_bayes_curve_accs": pac_bayes["pac_bayes_curve_accs"],
        "path_norm_log": path_norm_log,
        "active_frac": active_frac,
        "dead_neurons": dead_neurons,
    }
    return metrics


def load_results(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}")
    return data


def save_results(path: Path, results: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)


def result_key(result: Dict[str, object]) -> Tuple:
    return (
        result["arch"],
        result["dataset"],
        None if result.get("width_mult") is None else round(float(result["width_mult"]), 6),
        result.get("depth"),
        result.get("width"),
        round(float(result["corruption"]), 6),
        result.get("optimizer", "base"),
    )


def build_experiments(skip_resnet: bool, skip_ffnn: bool, fast: bool) -> List[ExperimentConfig]:
    experiments: List[ExperimentConfig] = []
    if not skip_resnet:
        resnet_corruptions = FAST_CORRUPTION_LEVELS if fast else CORRUPTION_LEVELS
        for dataset in ["cifar10", "svhn"]:
            for width_mult in [0.25, 0.5, 1.0, 2.0]:
                for corruption in resnet_corruptions:
                    experiments.append(
                        ExperimentConfig(
                            arch="resnet18",
                            dataset=dataset,
                            width_mult=width_mult,
                            corruption=corruption,
                        )
                    )
    if not skip_ffnn:
        for dataset in ["cifar10"]:
            for depth, width in FFNN_CONFIGS:
                for corruption in FFNN_CORRUPTION_LEVELS:
                    experiments.append(
                        ExperimentConfig(
                            arch="ffnn",
                            dataset=dataset,
                            depth=depth,
                            width=width,
                            corruption=corruption,
                        )
                    )
    return experiments


def normalize_series(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    min_v = arr[finite].min()
    max_v = arr[finite].max()
    if max_v - min_v < 1e-12:
        out = np.zeros_like(arr)
        out[finite] = 0.5
        return out
    out = np.zeros_like(arr)
    out[finite] = (arr[finite] - min_v) / (max_v - min_v)
    return out


def plot_zhang_figure(results: List[Dict[str, object]], outdir: Path) -> None:
    datasets_order = ["cifar10", "svhn"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    if len(datasets_order) == 1:
        axes = [axes]
    for ax, dataset_name in zip(axes, datasets_order):
        subset = [
            r
            for r in results
            if r["dataset"] == dataset_name and r["arch"] == "resnet18" and float(r["width_mult"]) == 1.0
        ]
        subset.sort(key=lambda x: x["corruption"])
        if not subset:
            ax.set_visible(False)
            continue
        x = [r["corruption"] for r in subset]
        curves = {
            "test_acc": normalize_series([r["test_acc"] for r in subset]),
            "Delta_last": normalize_series([r["Delta_last"] for r in subset]),
            "spectral_product_log": normalize_series([r["spectral_product_log"] for r in subset]),
            "sharpness": normalize_series([r["sharpness"] for r in subset]),
            "pac_bayes_flatness": normalize_series([r["pac_bayes_flatness"] for r in subset]),
        }
        for name, y in curves.items():
            ax.plot(x, y, marker="o", linewidth=2, label=name)
        ax.set_title(dataset_name.upper())
        ax.set_xlabel("Label corruption fraction")
        ax.set_ylabel("Normalized metric value")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("The Zhang Figure")
    fig.tight_layout()
    fig.savefig(outdir / "plot1_zhang_figure.png", dpi=200)
    plt.close(fig)


def plot_delta_vs_test(results: List[Dict[str, object]], outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    x = [r["Delta_last"] for r in results]
    y = [r["test_acc"] for r in results]
    c = [r["corruption"] for r in results]
    scatter = ax.scatter(x, y, c=c, cmap="viridis", s=36, alpha=0.85)
    ax.set_xlabel("Delta")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Delta vs Test Accuracy")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Corruption")
    fig.tight_layout()
    fig.savefig(outdir / "plot2_delta_vs_test.png", dpi=200)
    plt.close(fig)


def plot_measure_competition(results: List[Dict[str, object]], outdir: Path) -> None:
    measures = [
        ("Delta_last", "Delta"),
        ("gate_knn_acc", "Gate kNN"),
        ("continuous_knn_acc", "Continuous kNN"),
        ("spectral_product_log", "Spectral log product"),
        ("frobenius_product_log", "Frobenius log product"),
        ("sharpness", "Sharpness"),
        ("pac_bayes_flatness", "PAC-Bayes flatness"),
        ("path_norm_log", "Path norm log"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for ax, (key, title) in zip(axes, measures):
        x = [r[key] for r in results]
        y = [r["test_acc"] for r in results]
        c = [r["corruption"] for r in results]
        tau = kendall_tau(x, y)
        scatter = ax.scatter(x, y, c=c, cmap="viridis", s=30, alpha=0.8)
        ax.set_title(f"{title}\nKendall tau={tau:.3f}")
        ax.set_xlabel(title)
        ax.set_ylabel("Test accuracy")
        ax.grid(alpha=0.25)
    fig.colorbar(scatter, ax=axes.tolist(), shrink=0.85, label="Corruption")
    fig.tight_layout()
    fig.savefig(outdir / "plot3_measure_competition.png", dpi=200)
    plt.close(fig)


def plot_delta_layers(results: List[Dict[str, object]], outdir: Path) -> None:
    subset = [r for r in results if r["arch"] == "resnet18" and float(r["width_mult"]) == 1.0]
    if not subset:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    datasets_order = ["cifar10", "svhn"]
    for ax, dataset_name in zip(axes, datasets_order):
        cur = [r for r in subset if r["dataset"] == dataset_name]
        cur.sort(key=lambda x: x["corruption"])
        if not cur:
            ax.set_visible(False)
            continue
        x = [r["corruption"] for r in cur]
        ax.plot(x, [r["Delta_layer2"] for r in cur], marker="o", label="Delta_layer2")
        ax.plot(x, [r["Delta_layer3"] for r in cur], marker="o", label="Delta_layer3")
        ax.plot(x, [r["Delta_last"] for r in cur], marker="o", label="Delta_last")
        ax.set_title(dataset_name.upper())
        ax.set_xlabel("Label corruption fraction")
        ax.set_ylabel("Delta")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Delta Across Layers")
    fig.tight_layout()
    fig.savefig(outdir / "plot4_delta_layers.png", dpi=200)
    plt.close(fig)


def generate_plots(results: List[Dict[str, object]], outdir: Path) -> None:
    if not results:
        return
    plt.style.use("seaborn-v0_8-whitegrid")
    plot_zhang_figure(results, outdir)
    plot_delta_vs_test(results, outdir)
    plot_measure_competition(results, outdir)
    plot_delta_layers(results, outdir)


def make_result_record(
    config: ExperimentConfig,
    epochs_trained: int,
    train_acc_corrupted: float,
    train_acc_clean: float,
    test_acc: float,
    n_params: int,
    train_time: float,
    seed: int,
    optimizer_name: str,
    metrics: Dict[str, float],
) -> Dict[str, object]:
    record = {
        "arch": config.arch,
        "dataset": config.dataset,
        "width_mult": config.width_mult,
        "corruption": config.corruption,
        "depth": config.depth,
        "width": config.width,
        "epochs_trained": epochs_trained,
        "n_params": n_params,
        "train_acc_corrupted": as_python_float(train_acc_corrupted),
        "train_acc_clean": as_python_float(train_acc_clean),
        "test_acc": as_python_float(test_acc),
        "train_time": as_python_float(train_time),
        "seed": seed,
        "optimizer": optimizer_name,
    }
    for key, value in metrics.items():
        if isinstance(value, (float, int, np.floating, np.integer)):
            record[key] = as_python_float(value) if not isinstance(value, int) else int(value)
        else:
            record[key] = value
    return record


def evaluate_stage(
    eval_model: nn.Module,
    config: ExperimentConfig,
    epochs_trained: int,
    train_time: float,
    n_params: int,
    exp_seed: int,
    num_corrupted: int,
    optimizer_name: str,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    num_workers: int,
    device: torch.device,
) -> Dict[str, object]:
    set_eval_determinism(True)
    eval_model.to(device)
    train_eval = evaluate_loader(eval_model, train_eval_loader, device)
    test_eval = evaluate_loader(eval_model, test_loader, device)
    train_features = collect_features(eval_model, train_eval_loader, device)
    test_features = collect_features(eval_model, test_loader, device)
    metrics = extract_metric_bundle(
        model=eval_model,
        train_features=train_features,
        test_features=test_features,
        config=config,
        train_acc_corrupted=train_eval["acc_corrupted"],
        num_workers=num_workers,
        device=device,
        train_eval_loader=train_eval_loader,
        seed=exp_seed + epochs_trained,
    )
    set_eval_determinism(False)

    result = make_result_record(
        config=config,
        epochs_trained=epochs_trained,
        train_acc_corrupted=train_eval["acc_corrupted"],
        train_acc_clean=train_eval["acc_clean"],
        test_acc=test_eval["acc_clean"],
        n_params=n_params,
        train_time=train_time,
        seed=exp_seed,
        optimizer_name=optimizer_name,
        metrics=metrics,
    )
    result["num_corrupted"] = num_corrupted
    return result


def print_progress(
    completed: int,
    total: int,
    result: Dict[str, object],
    elapsed_total: float,
) -> None:
    avg = elapsed_total / max(1, completed)
    eta = avg * max(0, total - completed)
    desc = (
        f"{result['arch']}:{result['dataset']}:"
        f"corr={result['corruption']}"
    )
    if result["arch"] == "resnet18":
        desc += f":w={result['width_mult']}"
    else:
        desc += f":d={result['depth']}:w={result['width']}"
    print(
        f"[done {completed}/{total}] {desc}:epochs={result.get('epochs_trained', 'na')} "
        f"test_acc={result['test_acc']:.4f} Delta={result['Delta_last']:.4f} "
        f"elapsed={format_seconds(elapsed_total)} eta={format_seconds(eta)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Zhang corruption experiment.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", default=None)
    parser.add_argument("--outdir", default="results_zhang2")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--high-corr-epochs", type=int, default=400)
    parser.add_argument("--high-corr-threshold", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--early-stop-acc", type=float, default=0.98)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--asam", action="store_true")
    parser.add_argument("--asam-rho", type=float, default=0.5)
    parser.add_argument("--asam-eta", type=float, default=0.01)
    parser.add_argument("--skip-resnet", action="store_true")
    parser.add_argument("--skip-ffnn", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data-root", default="data")
    return parser.parse_args()


def run_experiments(
    args: argparse.Namespace,
    device_str: str,
    experiments: List[ExperimentConfig],
    results_path: Path,
) -> None:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    base_datasets = build_base_datasets(Path(args.data_root))
    results = load_results(results_path) if args.resume else []
    completed_keys = {result_key(r) for r in results}

    total = len(experiments)
    start_total = time.time()
    print(f"[{device_str}] running {total} configs -> {results_path}")

    for index, config in enumerate(experiments, start=1):
        optimizer_tag = "asam" if args.asam else "base"
        run_key = config.key() + (optimizer_tag,)
        if args.resume and run_key in completed_keys:
            print(f"[{device_str}] [skip {index}/{total}] {config.as_dict()}")
            continue

        exp_seed = config_seed(args.seed, config)
        print(f"[{device_str}] [start {index}/{total}] {config.as_dict()} seed={exp_seed}")
        set_seed(exp_seed)

        (
            train_loader,
            train_eval_loader,
            test_loader,
            corrupted_labels,
            clean_train_labels,
            corrupt_idx,
        ) = make_dataloaders(
            base_datasets=base_datasets,
            dataset_name=config.dataset,
            corruption=config.corruption,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=exp_seed,
        )

        model = build_model(config)
        model = maybe_compile(model)
        n_params = count_parameters(unwrap_model(model))

        max_epochs = args.epochs
        if config.corruption >= args.high_corr_threshold:
            max_epochs = max(args.epochs, args.high_corr_epochs)
        early_stop_acc = None if args.no_early_stop else args.early_stop_acc
        train_time, epochs_run = train_one_model(
            model=model,
            train_loader=train_loader,
            device=device,
            epochs=max_epochs,
            arch=config.arch,
            early_stop_acc=early_stop_acc,
            early_stop_patience=args.early_stop_patience,
            use_asam=args.asam,
            asam_rho=args.asam_rho,
            asam_eta=args.asam_eta,
        )

        eval_model = unwrap_model(model)
        optimizer_name = optimizer_tag
        final_result = evaluate_stage(
            eval_model=eval_model,
            config=config,
            epochs_trained=epochs_run,
            train_time=train_time,
            n_params=n_params,
            exp_seed=exp_seed,
            num_corrupted=int(len(corrupt_idx)),
            optimizer_name=optimizer_name,
            train_eval_loader=train_eval_loader,
            test_loader=test_loader,
            num_workers=args.num_workers,
            device=device,
        )
        results.append(final_result)
        completed_keys.add(run_key)
        save_results(results_path, results)
        elapsed_total = time.time() - start_total
        print_progress(len(results), total, final_result, elapsed_total)

        del model, train_loader, train_eval_loader, test_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "results_zhang.json"
    set_seed(args.seed)
    enable_fast_kernels()

    experiments = build_experiments(args.skip_resnet, args.skip_ffnn, args.fast)

    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        devices = [args.device]

    if len(devices) == 1:
        run_experiments(args, devices[0], experiments, results_path)
        results = load_results(results_path)
        generate_plots(results, outdir)
        print(f"Saved {len(results)} results to {results_path}")
        print(f"Plots written to {outdir}")
        return

    mp.set_start_method("spawn", force=True)
    shards = [[] for _ in devices]
    for idx, config in enumerate(experiments):
        shards[idx % len(devices)].append(config)

    procs = []
    shard_paths = []
    for rank, (device_str, shard) in enumerate(zip(devices, shards)):
        shard_path = outdir / f"results_zhang_{rank}.json"
        shard_paths.append(shard_path)
        proc = mp.Process(
            target=run_experiments,
            args=(args, device_str, shard, shard_path),
        )
        proc.start()
        procs.append(proc)

    for proc in procs:
        proc.join()

    merged: List[Dict[str, object]] = []
    for shard_path in shard_paths:
        if shard_path.exists():
            merged.extend(load_results(shard_path))
    save_results(results_path, merged)
    generate_plots(merged, outdir)
    print(f"Saved {len(merged)} results to {results_path}")
    print(f"Plots written to {outdir}")


if __name__ == "__main__":
    main()
