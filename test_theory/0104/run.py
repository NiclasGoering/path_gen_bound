#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
HELPER_DIR = PROJECT_ROOT / "svhn_sign_code_theory"
if not HELPER_DIR.exists():
    for parent in [SCRIPT_DIR, *SCRIPT_DIR.parents]:
        candidate = parent / "svhn_sign_code_theory"
        if candidate.exists():
            PROJECT_ROOT = parent
            HELPER_DIR = candidate
            break
if not HELPER_DIR.exists():
    raise ModuleNotFoundError(f"Could not locate 'svhn_sign_code_theory' relative to {SCRIPT_DIR}")
if str(HELPER_DIR) not in sys.path:
    sys.path.insert(0, str(HELPER_DIR))

from utils import FFNN


BASE_ARTIFACT_DIR = SCRIPT_DIR / "artifacts"
CURRENT_DATASET = "svhn"
ARTIFACT_DIR = BASE_ARTIFACT_DIR / CURRENT_DATASET
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
CACHE_DIR = ARTIFACT_DIR / "cache"
RESULTS_DIR = ARTIFACT_DIR / "results"
PLOTS_DIR = ARTIFACT_DIR / "plots"
DATA_DIR = ARTIFACT_DIR / "data"
SHARD_DIR = ARTIFACT_DIR / "shards"
LOG_DIR = ARTIFACT_DIR / "logs"

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "svhn": {
        "num_classes": 10,
        "input_dim": 3 * 32 * 32,
        "train_ctor": datasets.SVHN,
        "test_ctor": datasets.SVHN,
        "train_kwargs": {"split": "train"},
        "test_kwargs": {"split": "test"},
        "transform": transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
            ]
        ),
    },
    "mnist": {
        "num_classes": 10,
        "input_dim": 1 * 32 * 32,
        "train_ctor": datasets.MNIST,
        "test_ctor": datasets.MNIST,
        "train_kwargs": {"train": True},
        "test_kwargs": {"train": False},
        "transform": transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,)),
            ]
        ),
    },
    "cifar100": {
        "num_classes": 100,
        "input_dim": 3 * 32 * 32,
        "train_ctor": datasets.CIFAR100,
        "test_ctor": datasets.CIFAR100,
        "train_kwargs": {"train": True},
        "test_kwargs": {"train": False},
        "transform": transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ]
        ),
    },
}

DEFAULT_DEPTHS = [2, 3, 4, 6, 8, 10]
DEFAULT_WIDTHS = [32, 64, 128, 256, 512, 1024]
DEFAULT_FINE_WIDTHS = [32, 64, 128, 256, 512, 1024]
DEFAULT_STAGES = ["train", "extract", "exp1", "exp2", "exp3", "exp4", "exp5"]
JSON_INDENT = 2


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


@dataclass
class Bundle:
    last_signs: np.ndarray
    last_magnitudes: np.ndarray
    logits: np.ndarray
    labels: np.ndarray

    @property
    def features(self) -> np.ndarray:
        return np.where(self.last_signs > 0, self.last_magnitudes, 0.0).astype(np.float32)


def set_dataset_context(dataset_name: str) -> None:
    global CURRENT_DATASET, ARTIFACT_DIR, CHECKPOINT_DIR, CACHE_DIR, RESULTS_DIR, PLOTS_DIR, DATA_DIR, SHARD_DIR, LOG_DIR
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'")
    CURRENT_DATASET = dataset_name
    ARTIFACT_DIR = BASE_ARTIFACT_DIR / dataset_name
    CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
    CACHE_DIR = ARTIFACT_DIR / "cache"
    RESULTS_DIR = ARTIFACT_DIR / "results"
    PLOTS_DIR = ARTIFACT_DIR / "plots"
    DATA_DIR = ARTIFACT_DIR / "data"
    SHARD_DIR = ARTIFACT_DIR / "shards"
    LOG_DIR = ARTIFACT_DIR / "logs"


def current_num_classes() -> int:
    return int(DATASET_SPECS[CURRENT_DATASET]["num_classes"])


def current_input_dim() -> int:
    return int(DATASET_SPECS[CURRENT_DATASET]["input_dim"])


def ensure_dirs() -> None:
    for path in [ARTIFACT_DIR, CHECKPOINT_DIR, CACHE_DIR, RESULTS_DIR, PLOTS_DIR, DATA_DIR, SHARD_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=JSON_INDENT, sort_keys=True, cls=NumpyEncoder), encoding="utf-8")


def load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_int_list(text: str | None, fallback: Sequence[int]) -> list[int]:
    if text is None or not text.strip():
        return list(fallback)
    return [int(token.strip()) for token in text.split(",") if token.strip()]


def parse_float_list(text: str | None, fallback: Sequence[float]) -> list[float]:
    if text is None or not text.strip():
        return [float(v) for v in fallback]
    return [float(token.strip()) for token in text.split(",") if token.strip()]


def parse_stage_list(text: str | None) -> list[str]:
    if text is None or not text.strip():
        return list(DEFAULT_STAGES)
    return [token.strip().lower() for token in text.split(",") if token.strip()]


def config_key(depth: int, width: int) -> str:
    return f"L{depth}_D{width}"


def parse_config_csv(text: str) -> list[tuple[int, int]]:
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    configs: list[tuple[int, int]] = []
    for token in tokens:
        if "x" in token.lower():
            depth_str, width_str = token.lower().split("x", maxsplit=1)
        elif token.upper().startswith("L") and "_D" in token.upper():
            depth_str, width_str = token.upper()[1:].split("_D", maxsplit=1)
        else:
            raise ValueError(f"Unsupported config token '{token}'")
        configs.append((int(depth_str), int(width_str)))
    return configs


def format_config_csv(configs: Sequence[tuple[int, int]]) -> str:
    return ",".join(f"{depth}x{width}" for depth, width in configs)


def parse_config(text: str | None, default: tuple[int, int]) -> tuple[int, int]:
    if text is None or not text.strip():
        return default
    raw = text.strip().upper().replace("-", "_")
    if raw.startswith("L") and "_D" in raw:
        depth_str, width_str = raw[1:].split("_D", maxsplit=1)
        return int(depth_str), int(width_str)
    if "X" in raw:
        depth_str, width_str = raw.split("X", maxsplit=1)
        return int(depth_str), int(width_str)
    if "," in raw:
        depth_str, width_str = raw.split(",", maxsplit=1)
        return int(depth_str), int(width_str)
    raise ValueError(f"Could not parse config '{text}'")


def estimate_config_cost(depth: int, width: int, epochs: int) -> int:
    return int(epochs * width * width * max(depth, 1))


def shard_configs(configs: Sequence[tuple[int, int]], num_shards: int, epochs: int) -> list[list[tuple[int, int]]]:
    shards: list[list[tuple[int, int]]] = [[] for _ in range(num_shards)]
    loads = [0 for _ in range(num_shards)]
    for depth, width in sorted(configs, key=lambda item: estimate_config_cost(*item, epochs), reverse=True):
        shard_idx = min(range(num_shards), key=lambda idx: loads[idx])
        shards[shard_idx].append((depth, width))
        loads[shard_idx] += estimate_config_cost(depth, width, epochs)
    for shard in shards:
        shard.sort()
    return shards


def shard_path(stage: str, key: str) -> Path:
    return SHARD_DIR / stage / f"{key}.json"


def save_shard(stage: str, key: str, payload: dict[str, Any]) -> None:
    save_json(shard_path(stage, key), payload)


def load_all_shards(stage: str) -> dict[str, Any]:
    stage_dir = SHARD_DIR / stage
    merged: dict[str, Any] = {}
    if not stage_dir.exists():
        return merged
    for file_path in sorted(stage_dir.glob("*.json")):
        merged[file_path.stem] = load_json(file_path, default={})
    return merged


def checkpoint_path(depth: int, width: int) -> Path:
    return CHECKPOINT_DIR / f"{config_key(depth, width)}.pt"


def bundle_path(depth: int, width: int, split: str) -> Path:
    return CACHE_DIR / f"{config_key(depth, width)}_{split}.npz"


def get_dataset_labels(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64)
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    if isinstance(dataset, Subset):
        return get_dataset_labels(dataset.dataset)[np.asarray(dataset.indices, dtype=np.int64)]
    raise TypeError("Unsupported dataset type")


def subset_index_path(split: str, count: int, seed: int) -> Path:
    return RESULTS_DIR / f"{split}_subset_n{count}_seed{seed}.npy"


def stratified_subset_indices(labels: np.ndarray, subset_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    take_base = subset_size // len(classes)
    remainder = subset_size % len(classes)
    picked: list[int] = []
    for pos, cls in enumerate(classes):
        cls_idx = np.flatnonzero(labels == cls)
        take = take_base + (1 if pos < remainder else 0)
        if cls_idx.size < take:
            raise ValueError(f"class {cls} has only {cls_idx.size} samples, need {take}")
        chosen = rng.choice(cls_idx, size=take, replace=False)
        picked.extend(int(v) for v in chosen.tolist())
    out = np.asarray(picked, dtype=np.int64)
    rng.shuffle(out)
    return out


def maybe_subset_dataset(dataset: Dataset, split: str, max_samples: int, seed: int) -> Dataset:
    if max_samples <= 0:
        return dataset
    labels = get_dataset_labels(dataset)
    if labels.shape[0] <= max_samples:
        return dataset
    path = subset_index_path(split, max_samples, seed)
    if path.exists():
        indices = np.load(path).astype(np.int64)
    else:
        indices = stratified_subset_indices(labels, max_samples, seed=seed)
        np.save(path, indices)
    return Subset(dataset, indices.tolist())


def maybe_subset_arrays(labels: np.ndarray, max_samples: int, seed: int, name: str) -> np.ndarray:
    if max_samples <= 0 or labels.shape[0] <= max_samples:
        return np.arange(labels.shape[0], dtype=np.int64)
    path = RESULTS_DIR / f"{name}_subset_n{max_samples}_seed{seed}.npy"
    if path.exists():
        return np.load(path).astype(np.int64)
    indices = stratified_subset_indices(labels, max_samples, seed=seed)
    np.save(path, indices)
    return indices


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    num_workers = min(8, os.cpu_count() or 1)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    return DataLoader(dataset, **kwargs)


def get_datasets(dataset_name: str, train_cap: int, test_cap: int, seed: int) -> tuple[Dataset, Dataset]:
    spec = DATASET_SPECS[dataset_name]
    transform = spec["transform"]
    train_set = spec["train_ctor"](root=str(DATA_DIR), download=True, transform=transform, **spec["train_kwargs"])
    test_set = spec["test_ctor"](root=str(DATA_DIR), download=True, transform=transform, **spec["test_kwargs"])
    return (
        maybe_subset_dataset(train_set, "train", train_cap, seed),
        maybe_subset_dataset(test_set, "test", test_cap, seed),
    )


def evaluate_model(model: FFNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += y.size(0)
    return correct / max(total, 1)


def train_epoch(
    model: FFNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            assert scaler is not None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        batch = y.size(0)
        total_loss += float(loss.item()) * batch
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_seen += batch
    return total_loss / max(total_seen, 1), total_correct / max(total_seen, 1)


def count_parameters(model: nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters()))


def train_single_config_onthefly(
    depth: int,
    width: int,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[FFNN, dict[str, Any]]:
    model = FFNN(
        input_dim=current_input_dim(),
        num_classes=current_num_classes(),
        depth=depth,
        width=width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float | int]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_acc = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = evaluate_model(model, test_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "test_acc": float(test_acc),
            }
        )
        print(
            f"[onthefly-train] {config_key(depth, width)} epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}",
            flush=True,
        )
        if test_acc >= best_acc:
            best_acc = float(test_acc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError(f"No best state recorded for {config_key(depth, width)}")
    model.load_state_dict(best_state)
    record = {
        "depth": depth,
        "width": width,
        "dataset": CURRENT_DATASET,
        "best_test_acc": float(best_acc),
        "best_epoch": int(best_epoch),
        "final_train_acc": float(evaluate_model(model, train_eval_loader, device)),
        "final_test_acc": float(evaluate_model(model, test_loader, device)),
        "parameter_count": count_parameters(model),
        "history": history,
        "mode": "onthefly_multi_gpu",
    }
    return model, record


def train_config(
    depth: int,
    width: int,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    ckpt = checkpoint_path(depth, width)
    if ckpt.exists() and not args.force:
        payload = torch.load(ckpt, map_location="cpu")
        return {"skipped": True, "best_test_acc": float(payload.get("best_test_acc", float("nan")))}

    model = FFNN(
        input_dim=current_input_dim(),
        num_classes=current_num_classes(),
        depth=depth,
        width=width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float | int]] = []
    best_state = None
    best_acc = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = evaluate_model(model, test_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "test_acc": float(test_acc),
            }
        )
        print(
            f"[train] {config_key(depth, width)} epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}",
            flush=True,
        )
        if test_acc >= best_acc:
            best_acc = float(test_acc)
            best_epoch = epoch
            best_state = {
                "model_state": model.state_dict(),
                "depth": depth,
                "width": width,
                "dataset": CURRENT_DATASET,
                "input_dim": current_input_dim(),
                "num_classes": current_num_classes(),
                "best_test_acc": best_acc,
                "best_epoch": best_epoch,
                "parameter_count": count_parameters(model),
                "history": history,
            }
    assert best_state is not None
    best_state["final_train_acc"] = float(evaluate_model(model, train_eval_loader, device))
    best_state["final_test_acc"] = float(evaluate_model(model, test_loader, device))
    torch.save(best_state, ckpt)
    return best_state


def load_model(depth: int, width: int, device: torch.device) -> tuple[FFNN, dict[str, Any]]:
    payload = torch.load(checkpoint_path(depth, width), map_location=device)
    model = FFNN(
        input_dim=int(payload.get("input_dim", current_input_dim())),
        num_classes=int(payload.get("num_classes", current_num_classes())),
        depth=depth,
        width=width,
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def verify_ffnn_contract(device: torch.device) -> dict[str, Any]:
    model = FFNN(
        input_dim=current_input_dim(),
        num_classes=current_num_classes(),
        depth=2,
        width=8,
    ).to(device)
    x = torch.randn(4, *([1, 32, 32] if CURRENT_DATASET == "mnist" else [3, 32, 32]), device=device)
    cache = model.forward_with_cache(x)
    logits = model(x)
    preacts = cache.get("preacts", [])
    activations = cache.get("activations", [])
    gates = cache.get("gates")
    has_valid_gate_cache = isinstance(gates, Sequence) and len(gates) == len(preacts)
    gates_match = False
    if has_valid_gate_cache:
        gates_match = all(
            gate.shape == preact.shape and torch.equal(gate > 0, preact > 0)
            for gate, preact in zip(gates, preacts, strict=True)
        )
    fixed_gate_replay = False
    if has_valid_gate_cache and hasattr(model, "forward_with_fixed_gates"):
        replay_logits = model.forward_with_fixed_gates(
            x,
            fixed_gates=[gate.detach() for gate in gates],
            replace_layers=set(),
            replacement_values={},
        )
        fixed_gate_replay = bool(torch.allclose(logits, replay_logits, atol=1.0e-5, rtol=1.0e-5))
    checks = {
        "ffnn_uses_relu_forward": bool(torch.allclose(logits, cache["logits"], atol=1.0e-5, rtol=1.0e-5)),
        "cache_returns_preacts": bool(torch.allclose(torch.relu(preacts[-1]), activations[-1], atol=1.0e-5, rtol=1.0e-5)),
        "sign_from_preact_differs_from_sign_from_postact_possible": bool(torch.any(preacts[-1] < 0)),
        "cache_exposes_gates": bool(has_valid_gate_cache),
        "gates_match_preact_sign": bool(gates_match),
        "supports_forward_with_fixed_gates": bool(hasattr(model, "forward_with_fixed_gates")),
        "fixed_gates_replay_matches_forward": bool(fixed_gate_replay),
    }
    return checks


@torch.no_grad()
def compute_positive_activation_means_local(model: FFNN, loader: DataLoader, device: torch.device) -> tuple[float, dict[int, float], dict[int, np.ndarray]]:
    total_sum = 0.0
    total_count = 0
    layer_sums: dict[int, torch.Tensor | None] = {idx: None for idx in range(model.depth)}
    layer_counts: dict[int, torch.Tensor | None] = {idx: None for idx in range(model.depth)}
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        for idx, z in enumerate(cache["preacts"]):
            z_cpu = z.detach().cpu()
            active = z_cpu > 0
            if layer_sums[idx] is None:
                layer_sums[idx] = torch.zeros(z_cpu.shape[1], dtype=torch.float64)
                layer_counts[idx] = torch.zeros(z_cpu.shape[1], dtype=torch.float64)
            layer_sums[idx] += z_cpu.clamp_min(0).sum(dim=0).to(torch.float64)
            layer_counts[idx] += active.sum(dim=0).to(torch.float64)
            total_sum += float(z_cpu.clamp_min(0).sum().item())
            total_count += int(active.sum().item())
    global_mean = total_sum / max(total_count, 1)
    layer_scalar_means: dict[int, float] = {}
    layer_vector_means: dict[int, np.ndarray] = {}
    for idx in range(model.depth):
        sums = layer_sums[idx]
        counts = layer_counts[idx]
        assert sums is not None and counts is not None
        vec = (sums / counts.clamp_min(1.0)).numpy().astype(np.float32)
        layer_vector_means[idx] = vec
        layer_scalar_means[idx] = float(vec.mean())
    return global_mean, layer_scalar_means, layer_vector_means


@torch.no_grad()
def magnitude_replacement_accuracy_local(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
    replace_layers: set[int],
    replacement_values: dict[int, float],
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        logits = model.forward_with_fixed_gates(
            x,
            fixed_gates=[gate.detach() for gate in cache["gates"]],
            replace_layers=replace_layers,
            replacement_values=replacement_values,
        )
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def extract_last_layer_bundle(model: FFNN, loader: DataLoader, device: torch.device) -> Bundle:
    model.eval()
    signs_list: list[np.ndarray] = []
    mags_list: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        z = cache["preacts"][-1]
        logits = cache["logits"]
        signs_list.append(torch.where(z > 0, torch.ones_like(z), -torch.ones_like(z)).to(torch.int8).cpu().numpy())
        mags_list.append(z.abs().to(torch.float32).cpu().numpy())
        logits_list.append(logits.to(torch.float32).cpu().numpy())
        labels_list.append(y.numpy().astype(np.int64))

    return Bundle(
        last_signs=np.concatenate(signs_list, axis=0),
        last_magnitudes=np.concatenate(mags_list, axis=0),
        logits=np.concatenate(logits_list, axis=0),
        labels=np.concatenate(labels_list, axis=0),
    )


def save_bundle(path: Path, bundle: Bundle, metadata: dict[str, Any]) -> None:
    np.savez_compressed(
        path,
        last_signs=bundle.last_signs.astype(np.int8),
        last_magnitudes=bundle.last_magnitudes.astype(np.float32),
        logits=bundle.logits.astype(np.float32),
        labels=bundle.labels.astype(np.int64),
        metadata_json=np.asarray(json.dumps(metadata), dtype=np.str_),
    )


def load_bundle(path: Path) -> tuple[Bundle, dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
    return (
        Bundle(
            last_signs=data["last_signs"],
            last_magnitudes=data["last_magnitudes"],
            logits=data["logits"],
            labels=data["labels"],
        ),
        metadata,
    )


def ensure_cached_config(
    depth: int,
    width: int,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    helper_checks = verify_ffnn_contract(device)
    if not all(bool(value) for value in helper_checks.values()):
        raise RuntimeError(f"FFNN contract failed: {helper_checks}")
    if not checkpoint_path(depth, width).exists() or args.force:
        train_config(depth, width, train_loader, train_eval_loader, test_loader, args, device)

    for split, loader in [("train", train_eval_loader), ("test", test_loader)]:
        path = bundle_path(depth, width, split)
        if path.exists() and not args.force:
            continue
        model, payload = load_model(depth, width, device)
        bundle = extract_last_layer_bundle(model, loader, device)
        metadata = {
            "depth": depth,
            "width": width,
            "dataset": CURRENT_DATASET,
            "split": split,
            "num_samples": int(bundle.labels.shape[0]),
            "checkpoint_best_test_acc": float(payload.get("best_test_acc", float("nan"))),
            "helper_contract_checks": helper_checks,
            "magnitude_dtype": "float32",
        }
        save_bundle(path, bundle, metadata)


def signs_to_binary(signs: np.ndarray) -> np.ndarray:
    return (signs > 0).astype(np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1.0e-12, None)


def phi_with_bias(features: np.ndarray) -> np.ndarray:
    return np.concatenate([features.astype(np.float32), np.ones((features.shape[0], 1), dtype=np.float32)], axis=1)


def mean_squared_feature_norm(features: np.ndarray) -> float:
    phi = phi_with_bias(features)
    return float(np.mean(np.sum(phi * phi, axis=1)))


def mean_softmax_uncertainty(logits: np.ndarray) -> float:
    probs = softmax_np(logits)
    return float(np.mean(1.0 - np.sum(probs * probs, axis=1)))


def hessian_trace(features: np.ndarray, logits: np.ndarray) -> float:
    probs = softmax_np(logits)
    phi = phi_with_bias(features).astype(np.float64)
    uncertainty = np.sum(probs * (1.0 - probs), axis=1)
    norms = np.sum(phi * phi, axis=1)
    return float(np.mean(uncertainty * norms))


def row_view(arr: np.ndarray) -> np.ndarray:
    contig = np.ascontiguousarray(arr)
    return contig.view(np.dtype((np.void, contig.dtype.itemsize * contig.shape[1]))).reshape(-1)


def count_unique_rows(arr: np.ndarray) -> int:
    return int(np.unique(row_view(arr)).shape[0])


def hamming_topk(
    train_signs: np.ndarray,
    query_signs: np.ndarray,
    k: int,
    chunk_size: int,
    exclude_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, train_signs.shape[0] - (1 if exclude_self else 0))
    if k <= 0:
        raise ValueError("k must be positive")

    def _run(device: torch.device) -> tuple[np.ndarray, np.ndarray]:
        dtype = torch.float32
        train_bin = torch.from_numpy(signs_to_binary(train_signs)).to(device=device, dtype=dtype)
        train_ones = train_bin.sum(dim=1)
        query_bin = torch.from_numpy(signs_to_binary(query_signs)).to(device=device, dtype=dtype)
        all_indices = np.empty((query_signs.shape[0], k), dtype=np.int64)
        all_distances = np.empty((query_signs.shape[0], k), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, query_signs.shape[0], chunk_size):
                chunk = query_bin[start : start + chunk_size]
                dot = chunk @ train_bin.T
                chunk_ones = chunk.sum(dim=1, keepdim=True)
                distances = chunk_ones + train_ones.unsqueeze(0) - 2.0 * dot
                if exclude_self and query_signs.shape[0] == train_signs.shape[0]:
                    rows = torch.arange(chunk.shape[0], device=device)
                    cols = start + rows
                    distances[rows, cols] = float("inf")
                vals, idx = torch.topk(distances, k=k, dim=1, largest=False)
                all_indices[start : start + chunk.shape[0]] = idx.cpu().numpy()
                all_distances[start : start + chunk.shape[0]] = vals.cpu().numpy()
        return all_indices, all_distances

    try:
        preferred = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        return _run(preferred)
    except RuntimeError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _run(torch.device("cpu"))


def majority_vote(neighbor_labels: np.ndarray) -> np.ndarray:
    num_classes = current_num_classes()
    preds = np.empty(neighbor_labels.shape[0], dtype=np.int64)
    for idx, row in enumerate(neighbor_labels):
        preds[idx] = int(np.bincount(row, minlength=num_classes).argmax())
    return preds


def local_purity_stats(
    signs: np.ndarray,
    labels: np.ndarray,
    k: int,
    seed: int,
    cap: int,
    subset_name: str,
    chunk_size: int,
) -> dict[str, Any]:
    subset_idx = maybe_subset_arrays(labels, cap, seed, subset_name)
    signs_sub = signs[subset_idx]
    labels_sub = labels[subset_idx]
    nn_idx, nn_dist = hamming_topk(signs_sub, signs_sub, k=k, chunk_size=chunk_size, exclude_self=True)
    neighbor_labels = labels_sub[nn_idx]
    per_point_purity = np.mean(neighbor_labels == labels_sub[:, None], axis=1)
    knn_pred = majority_vote(neighbor_labels)
    return {
        "subset_size": int(labels_sub.shape[0]),
        "purity_fraction": float(np.mean(per_point_purity)),
        "impurity_fraction": float(1.0 - np.mean(per_point_purity)),
        "knn_accuracy": float(np.mean(knn_pred == labels_sub)),
        "knn_error": float(np.mean(knn_pred != labels_sub)),
        "mean_nn_hamming": float(np.mean(nn_dist[:, 0] / signs_sub.shape[1])),
    }


def gate_knn_test_stats(
    train_signs: np.ndarray,
    train_labels: np.ndarray,
    train_logits: np.ndarray,
    test_signs: np.ndarray,
    test_labels: np.ndarray,
    k: int,
    train_cap: int,
    test_cap: int,
    seed: int,
    chunk_size: int,
) -> dict[str, Any]:
    train_idx = maybe_subset_arrays(train_labels, train_cap, seed, f"gate_knn_train_k{k}")
    test_idx = maybe_subset_arrays(test_labels, test_cap, seed, f"gate_knn_test_k{k}")
    train_signs_sub = train_signs[train_idx]
    train_labels_sub = train_labels[train_idx]
    train_logits_sub = train_logits[train_idx]
    test_signs_sub = test_signs[test_idx]
    test_labels_sub = test_labels[test_idx]

    nn_idx, nn_dist = hamming_topk(train_signs_sub, test_signs_sub, k=k, chunk_size=chunk_size, exclude_self=False)
    neighbor_labels = train_labels_sub[nn_idx]
    knn_pred = majority_vote(neighbor_labels)
    nn0_idx = nn_idx[:, 0]
    coverage_pred = train_logits_sub[nn0_idx].argmax(axis=1)
    return {
        "train_subset_size": int(train_signs_sub.shape[0]),
        "test_subset_size": int(test_signs_sub.shape[0]),
        "gate_knn_accuracy": float(np.mean(knn_pred == test_labels_sub)),
        "coverage_rate": float(np.mean(coverage_pred == test_labels_sub)),
        "nearest_neighbor_hamming": float(np.mean(nn_dist[:, 0] / train_signs_sub.shape[1])),
        "train_subset_indices": train_idx,
        "nearest_neighbor_indices": nn0_idx,
        "test_subset_indices": test_idx,
    }


def compute_active_mean(train_signs: np.ndarray, train_magnitudes: np.ndarray) -> np.ndarray:
    active = (train_signs > 0).astype(np.float32)
    active_count = np.clip(active.sum(axis=0), 1.0, None)
    return (active * train_magnitudes.astype(np.float32)).sum(axis=0) / active_count


def global_residuals(
    test_signs: np.ndarray,
    test_magnitudes: np.ndarray,
    output_weight: np.ndarray,
    mu_bar: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    gates = (test_signs > 0).astype(np.float32)
    mags = test_magnitudes.astype(np.float32)
    residuals = np.empty(test_signs.shape[0], dtype=np.float32)
    for start in range(0, test_signs.shape[0], chunk_size):
        gate_chunk = gates[start : start + chunk_size]
        mag_chunk = mags[start : start + chunk_size]
        delta = gate_chunk * (mag_chunk - mu_bar[None, :])
        scores = np.abs(delta @ output_weight.T)
        residuals[start : start + gate_chunk.shape[0]] = scores.max(axis=1)
    return residuals


def local_logit_decomposition(
    query_signs: np.ndarray,
    query_magnitudes: np.ndarray,
    query_logits: np.ndarray,
    ref_signs: np.ndarray,
    ref_magnitudes: np.ndarray,
    ref_logits: np.ndarray,
    output_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query_gates = (query_signs > 0).astype(np.float32)
    ref_gates = (ref_signs > 0).astype(np.float32)
    query_features = query_gates * query_magnitudes.astype(np.float32)
    ref_features = ref_gates * ref_magnitudes.astype(np.float32)
    agreement_mask = query_signs == ref_signs
    flip_mask = ~agreement_mask
    agreement_delta = agreement_mask.astype(np.float32) * (query_features - ref_features)
    flip_delta = flip_mask.astype(np.float32) * (query_features - ref_features)
    agreement_scores = np.abs(agreement_delta @ output_weight.T).max(axis=1)
    flip_scores = np.abs(flip_delta @ output_weight.T).max(axis=1)
    total_scores = np.abs(query_logits - ref_logits).max(axis=1)
    return total_scores, agreement_scores, flip_scores


def fit_curve_r2(x: np.ndarray, y: np.ndarray, degree: int) -> dict[str, Any]:
    if x.shape[0] < degree + 2:
        coeffs = np.zeros(degree + 1, dtype=np.float64)
        return {"coeffs": coeffs.tolist(), "r2": float("nan")}
    coeffs = np.polyfit(x, y, deg=degree)
    pred = np.polyval(coeffs, x)
    return {"coeffs": coeffs.tolist(), "r2": float(r2_score(y, pred))}


def sample_random_pairs(labels: np.ndarray, num_pairs: int, relation: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    class_to_indices = {int(cls): np.flatnonzero(labels == cls) for cls in np.unique(labels)}
    classes = np.array(sorted(class_to_indices), dtype=np.int64)
    left = np.empty(num_pairs, dtype=np.int64)
    right = np.empty(num_pairs, dtype=np.int64)
    for idx in range(num_pairs):
        if relation == "all":
            a, b = rng.choice(labels.shape[0], size=2, replace=False)
        elif relation == "same":
            cls = int(rng.choice(classes))
            cls_idx = class_to_indices[cls]
            if cls_idx.shape[0] < 2:
                raise ValueError(f"class {cls} needs at least two samples")
            a, b = rng.choice(cls_idx, size=2, replace=False)
        elif relation == "cross":
            cls_a, cls_b = rng.choice(classes, size=2, replace=False)
            a = int(rng.choice(class_to_indices[int(cls_a)]))
            b = int(rng.choice(class_to_indices[int(cls_b)]))
        else:
            raise ValueError(f"unknown relation '{relation}'")
        left[idx] = int(a)
        right[idx] = int(b)
    return left, right


def sample_small_r_pairs(signs: np.ndarray, labels: np.ndarray, relation: str, k: int, anchor_cap: int, seed: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    subset_idx = maybe_subset_arrays(labels, anchor_cap, seed, f"small_r_{relation}_{signs.shape[0]}_{k}")
    signs_sub = signs[subset_idx]
    labels_sub = labels[subset_idx]
    nn_idx, _ = hamming_topk(signs_sub, signs_sub, k=min(k, max(1, signs_sub.shape[0] - 1)), chunk_size=chunk_size, exclude_self=True)
    left: list[int] = []
    right: list[int] = []
    for row_idx, neighbors in enumerate(nn_idx):
        for neighbor in neighbors:
            same_class = labels_sub[row_idx] == labels_sub[neighbor]
            if relation == "same" and not same_class:
                continue
            if relation == "cross" and same_class:
                continue
            if relation == "all" or (relation == "same" and same_class) or (relation == "cross" and not same_class):
                left.append(int(subset_idx[row_idx]))
                right.append(int(subset_idx[neighbor]))
    if not left:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def coherence_statistics(
    signs: np.ndarray,
    magnitudes: np.ndarray,
    labels: np.ndarray,
    num_pairs: int,
    bins: int,
    seed: int,
    small_r_k: int,
    small_r_anchor_cap: int,
    chunk_size: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"num_pairs": int(num_pairs), "bins": int(bins)}
    features = np.where(signs > 0, magnitudes.astype(np.float32), 0.0).astype(np.float32)
    for relation in ["all", "same", "cross"]:
        relation_seed = seed + {"all": 0, "same": 1, "cross": 2}[relation]
        left_rand, right_rand = sample_random_pairs(labels, num_pairs, relation, relation_seed)
        left_near, right_near = sample_small_r_pairs(
            signs,
            labels,
            relation=relation,
            k=small_r_k,
            anchor_cap=small_r_anchor_cap,
            seed=relation_seed,
            chunk_size=chunk_size,
        )
        left = np.concatenate([left_rand, left_near], axis=0)
        right = np.concatenate([right_rand, right_near], axis=0)
        hamming = np.mean(signs[left] != signs[right], axis=1).astype(np.float32)
        sqdiff = np.sum((features[left] - features[right]) ** 2, axis=1).astype(np.float64)
        linear = fit_curve_r2(hamming.astype(np.float64), sqdiff, degree=1)
        quadratic = fit_curve_r2(hamming.astype(np.float64), sqdiff, degree=2)
        edges = np.linspace(0.0, 1.0, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_ids = np.clip(np.digitize(hamming, edges, right=True) - 1, 0, bins - 1)
        curve = []
        for bin_idx, center in enumerate(centers):
            mask = bin_ids == bin_idx
            if not np.any(mask):
                continue
            curve.append(
                {
                    "hamming_center": float(center),
                    "count": int(mask.sum()),
                    "mean_sq_magnitude_diff": float(np.mean(sqdiff[mask])),
                }
            )
        slope = float(linear["coeffs"][0]) if linear["coeffs"] else float("nan")
        out[relation] = {
            "pair_count_total": int(left.shape[0]),
            "pair_count_small_r": int(left_near.shape[0]),
            "slope_linear": slope,
            "linear_r2": float(linear["r2"]),
            "quadratic_r2": float(quadratic["r2"]),
            "curves": curve,
            "uses_relu_features": True,
        }
    return out


def build_feature_loader(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    feature_tensor = torch.from_numpy(features.astype(np.float32))
    label_tensor = torch.from_numpy(labels.astype(np.int64))
    return DataLoader(TensorDataset(feature_tensor, label_tensor), batch_size=batch_size, shuffle=shuffle)


def predict_linear(
    layer: nn.Linear,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(torch.from_numpy(features.astype(np.float32)), batch_size=batch_size, shuffle=False)
    outputs: list[np.ndarray] = []
    layer.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            outputs.append(layer(batch).cpu().numpy().astype(np.float32))
    return np.concatenate(outputs, axis=0)


def fit_frozen_readout(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray | None,
    test_labels: np.ndarray | None,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    init_weight: np.ndarray | None = None,
    init_bias: np.ndarray | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    device = get_device()
    layer = nn.Linear(train_features.shape[1], current_num_classes()).to(device)
    if init_weight is not None:
        layer.weight.data.copy_(torch.from_numpy(init_weight.astype(np.float32)))
    if init_bias is not None:
        layer.bias.data.copy_(torch.from_numpy(init_bias.astype(np.float32)))

    optimizer = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    train_loader = build_feature_loader(train_features, train_labels, batch_size=batch_size, shuffle=True)

    best_state = None
    best_train_acc = -1.0
    for _ in range(epochs):
        layer.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = layer(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        train_logits = predict_linear(layer, train_features, device=device, batch_size=batch_size)
        train_acc = float(np.mean(train_logits.argmax(axis=1) == train_labels))
        if train_acc >= best_train_acc:
            best_train_acc = train_acc
            best_state = {
                "weight": layer.weight.detach().cpu().numpy().astype(np.float32),
                "bias": layer.bias.detach().cpu().numpy().astype(np.float32),
                "train_logits": train_logits,
                "train_acc": train_acc,
            }
    assert best_state is not None

    test_logits = None
    test_acc = None
    if test_features is not None and test_labels is not None:
        layer.weight.data.copy_(torch.from_numpy(best_state["weight"]))
        layer.bias.data.copy_(torch.from_numpy(best_state["bias"]))
        test_logits = predict_linear(layer, test_features, device=device, batch_size=batch_size)
        test_acc = float(np.mean(test_logits.argmax(axis=1) == test_labels))

    return {
        "weight": best_state["weight"],
        "bias": best_state["bias"],
        "train_logits": best_state["train_logits"],
        "train_acc": float(best_state["train_acc"]),
        "test_logits": test_logits,
        "test_acc": test_acc,
        "hessian_trace": float(hessian_trace(train_features, best_state["train_logits"])),
    }


def corrupt_labels(labels: np.ndarray, corruption_rate: float, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    corrupted = labels.copy()
    mask = rng.random(labels.shape[0]) < float(corruption_rate)
    if np.any(mask):
        replacement = rng.integers(0, current_num_classes(), size=int(mask.sum()))
        keep_mask = replacement == corrupted[mask]
        if np.any(keep_mask):
            replacement[keep_mask] = (replacement[keep_mask] + 1) % current_num_classes()
        corrupted[mask] = replacement.astype(np.int64)
    return corrupted, float(np.mean(corrupted != labels))


def corrupt_last_layer_route(signs: np.ndarray, magnitudes: np.ndarray, corruption: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = rng.random(signs.shape) < float(corruption)
    corrupted_signs = np.where(mask, -signs, signs).astype(np.int8)
    corrupted_features = np.where(corrupted_signs > 0, magnitudes, 0.0).astype(np.float32)
    return corrupted_signs, corrupted_features


def find_transition_width(widths: Sequence[int], values: Sequence[float], threshold: float, direction: str) -> float | None:
    xs = np.asarray(widths, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    for idx in range(1, xs.shape[0]):
        left_y, right_y = ys[idx - 1], ys[idx]
        crosses = False
        if direction == "up":
            crosses = left_y < threshold <= right_y
        elif direction == "down":
            crosses = left_y > threshold >= right_y
        if not crosses:
            continue
        alpha = (threshold - left_y) / max(right_y - left_y, 1.0e-12)
        logx = (1.0 - alpha) * math.log2(xs[idx - 1]) + alpha * math.log2(xs[idx])
        return float(2.0 ** logx)
    return None


def run_train_stage(
    configs: Sequence[tuple[int, int]],
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    results = load_json(RESULTS_DIR / "training.json", default={"meta": {}})
    results["meta"] = {
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
    }
    for depth, width in configs:
        payload = train_config(depth, width, train_loader, train_eval_loader, test_loader, args, device)
        results[config_key(depth, width)] = payload
        save_json(RESULTS_DIR / "training.json", results)


def run_extract_stage(
    configs: Sequence[tuple[int, int]],
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    results = load_json(RESULTS_DIR / "extraction.json", default={"meta": {}})
    for depth, width in configs:
        ensure_cached_config(depth, width, train_loader, train_eval_loader, test_loader, args, device)
        train_bundle, train_meta = load_bundle(bundle_path(depth, width, "train"))
        test_bundle, test_meta = load_bundle(bundle_path(depth, width, "test"))
        results[config_key(depth, width)] = {
            "depth": depth,
            "width": width,
            "train_samples": int(train_bundle.labels.shape[0]),
            "test_samples": int(test_bundle.labels.shape[0]),
            "train_meta": train_meta,
            "test_meta": test_meta,
        }
        save_json(RESULTS_DIR / "extraction.json", results)


def run_experiment1(configs: Sequence[tuple[int, int]], args: argparse.Namespace) -> None:
    results = load_json(RESULTS_DIR / "exp1_local_vs_global.json", default={"meta": {}})
    results["meta"] = {
        "knn_k": int(args.knn_k),
        "knn_train_cap": int(args.knn_cap),
        "knn_test_cap": int(args.test_knn_cap),
        "residual_chunk_size": int(args.matrix_chunk_size),
        "code_space": "last-layer sign code",
        "local_residual_note": "reports total logit difference and its agreement/flip decomposition",
        "dataset": CURRENT_DATASET,
    }

    depth_ratio_summary: dict[int, list[float]] = {}
    for depth, width in configs:
        train_bundle, _ = load_bundle(bundle_path(depth, width, "train"))
        test_bundle, _ = load_bundle(bundle_path(depth, width, "test"))
        payload = torch.load(checkpoint_path(depth, width), map_location="cpu")
        output_weight = payload["model_state"]["output_layer.weight"].cpu().numpy().astype(np.float32)

        mu_bar = compute_active_mean(train_bundle.last_signs, train_bundle.last_magnitudes)
        test_stats = gate_knn_test_stats(
            train_bundle.last_signs,
            train_bundle.labels,
            train_bundle.logits,
            test_bundle.last_signs,
            test_bundle.labels,
            k=args.knn_k,
            train_cap=args.knn_cap,
            test_cap=args.test_knn_cap,
            seed=args.seed,
            chunk_size=args.knn_chunk_size,
        )

        test_subset = test_stats["test_subset_indices"]
        train_subset = test_stats["train_subset_indices"]
        nn_idx = test_stats["nearest_neighbor_indices"]
        global_eps = global_residuals(
            test_bundle.last_signs[test_subset],
            test_bundle.last_magnitudes[test_subset],
            output_weight,
            mu_bar,
            chunk_size=args.matrix_chunk_size,
        )
        local_eps, agreement_eps, flip_eps = local_logit_decomposition(
            test_bundle.last_signs[test_subset],
            test_bundle.last_magnitudes[test_subset],
            test_bundle.logits[test_subset],
            train_bundle.last_signs[train_subset[nn_idx]],
            train_bundle.last_magnitudes[train_subset[nn_idx]],
            train_bundle.logits[train_subset[nn_idx]],
            output_weight,
        )
        ratio = local_eps / np.clip(global_eps, 1.0e-8, None)
        depth_ratio_summary.setdefault(depth, []).append(float(np.mean(ratio)))
        results[config_key(depth, width)] = {
            "depth": depth,
            "width": width,
            "mean_global_residual": float(np.mean(global_eps)),
            "mean_local_residual": float(np.mean(local_eps)),
            "mean_agreement_residual": float(np.mean(agreement_eps)),
            "mean_flip_residual": float(np.mean(flip_eps)),
            "mean_ratio": float(np.mean(ratio)),
            "median_ratio": float(np.median(ratio)),
            "p90_ratio": float(np.quantile(ratio, 0.9)),
            "gate_knn_accuracy": float(test_stats["gate_knn_accuracy"]),
            "coverage_rate": float(test_stats["coverage_rate"]),
            "nearest_neighbor_hamming": float(test_stats["nearest_neighbor_hamming"]),
        }
        save_json(RESULTS_DIR / "exp1_local_vs_global.json", results)
        print(
            f"[exp1] {config_key(depth, width)} ratio_mean={results[config_key(depth, width)]['mean_ratio']:.4f} "
            f"gate_knn={results[config_key(depth, width)]['gate_knn_accuracy']:.4f}",
            flush=True,
        )

    if depth_ratio_summary:
        depth_values = np.asarray(sorted(depth_ratio_summary), dtype=np.float64)
        mean_ratios = np.asarray([np.mean(depth_ratio_summary[int(depth)]) for depth in depth_values], dtype=np.float64)
        corr = np.corrcoef(depth_values, mean_ratios)[0, 1] if depth_values.shape[0] >= 2 else float("nan")
        results["summary"] = {
            "per_depth_mean_ratio": {f"L{int(depth)}": float(np.mean(depth_ratio_summary[int(depth)])) for depth in depth_values},
            "depth_vs_ratio_corr": float(corr),
        }
        save_json(RESULTS_DIR / "exp1_local_vs_global.json", results)

    plot_heatmap_from_results(results, "mean_ratio", "Experiment 1: local/global residual ratio", PLOTS_DIR / "exp1_ratio_heatmap.png")
    plot_scatter_from_results(
        results,
        x_field="gate_knn_accuracy",
        y_field="coverage_rate",
        title="Experiment 1: coverage vs gate-kNN accuracy",
        path=PLOTS_DIR / "exp1_coverage_vs_knn.png",
        xlabel="Gate-kNN accuracy",
        ylabel="Nearest-neighbor coverage rate",
    )


def run_experiment2(configs: Sequence[tuple[int, int]], args: argparse.Namespace) -> None:
    results = load_json(RESULTS_DIR / "exp2_coherence.json", default={"meta": {}})
    results["meta"] = {
        "pair_samples": int(args.pair_samples),
        "bins": int(args.coherence_bins),
        "train_cap": int(args.coherence_cap),
        "code_space": "last-layer sign code",
        "distance_signal": "relu_last_hidden_feature_difference",
        "small_r_neighbor_k": int(args.coherence_neighbor_k),
        "small_r_anchor_cap": int(args.coherence_neighbor_cap),
        "dataset": CURRENT_DATASET,
    }

    for depth, width in configs:
        train_bundle, _ = load_bundle(bundle_path(depth, width, "train"))
        subset_idx = maybe_subset_arrays(train_bundle.labels, args.coherence_cap, args.seed, f"coherence_{config_key(depth, width)}")
        stats = coherence_statistics(
            train_bundle.last_signs[subset_idx],
            train_bundle.last_magnitudes[subset_idx],
            train_bundle.labels[subset_idx],
            num_pairs=args.pair_samples,
            bins=args.coherence_bins,
            seed=args.seed,
            small_r_k=args.coherence_neighbor_k,
            small_r_anchor_cap=args.coherence_neighbor_cap,
            chunk_size=args.knn_chunk_size,
        )
        results[config_key(depth, width)] = {
            "depth": depth,
            "width": width,
            **stats,
        }
        save_json(RESULTS_DIR / "exp2_coherence.json", results)
        print(
            f"[exp2] {config_key(depth, width)} slope={stats['all']['slope_linear']:.4f} "
            f"r2_lin={stats['all']['linear_r2']:.4f} r2_quad={stats['all']['quadratic_r2']:.4f}",
            flush=True,
        )

    slope_grid = {}
    same_cross_gap = {}
    for depth, width in configs:
        key = config_key(depth, width)
        record = results.get(key, {})
        if not isinstance(record, dict) or "all" not in record:
            continue
        slope_grid[key] = {"slope_linear": record["all"]["slope_linear"]}
        same_cross_gap[key] = {"same_cross_slope_gap": record["cross"]["slope_linear"] - record["same"]["slope_linear"]}
    plot_heatmap_from_results(slope_grid, "slope_linear", "Experiment 2: coherence slope", PLOTS_DIR / "exp2_slope_heatmap.png")
    plot_heatmap_from_results(
        same_cross_gap,
        "same_cross_slope_gap",
        "Experiment 2: cross-class minus same-class slope",
        PLOTS_DIR / "exp2_same_cross_gap_heatmap.png",
    )


def choose_bad_config(configs: Sequence[tuple[int, int]], args: argparse.Namespace) -> tuple[int, int]:
    if args.bad_config:
        return parse_config(args.bad_config, configs[0])
    candidate_scores: list[tuple[float, tuple[int, int]]] = []
    fallback_scores: list[tuple[float, tuple[int, int]]] = []
    for depth, width in configs:
        train_bundle, _ = load_bundle(bundle_path(depth, width, "train"))
        test_bundle, _ = load_bundle(bundle_path(depth, width, "test"))
        purity = local_purity_stats(
            train_bundle.last_signs,
            train_bundle.labels,
            k=args.knn_k,
            seed=args.seed,
            cap=args.intervention_cap,
            subset_name=f"purity_bad_{config_key(depth, width)}",
            chunk_size=args.knn_chunk_size,
        )
        test_acc = float(np.mean(test_bundle.logits.argmax(axis=1) == test_bundle.labels))
        fallback_scores.append((purity["knn_accuracy"], (depth, width)))
        if test_acc >= args.bad_model_min_accuracy:
            candidate_scores.append((purity["knn_accuracy"], (depth, width)))
    selected = candidate_scores if candidate_scores else fallback_scores
    selected.sort(key=lambda item: item[0])
    return selected[0][1]


def run_experiment3(configs: Sequence[tuple[int, int]], args: argparse.Namespace) -> None:
    reference = parse_config(args.reference_config, (6, 1024))
    if reference not in set(configs):
        reference = configs[0]
    bad_config = choose_bad_config(configs, args)

    ref_train, _ = load_bundle(bundle_path(*reference, "train"))
    ref_test, _ = load_bundle(bundle_path(*reference, "test"))
    ref_payload = torch.load(checkpoint_path(*reference), map_location="cpu")
    ref_weight = ref_payload["model_state"]["output_layer.weight"].cpu().numpy().astype(np.float32)
    ref_bias = ref_payload["model_state"]["output_layer.bias"].cpu().numpy().astype(np.float32)
    ref_subset = maybe_subset_arrays(ref_train.labels, args.intervention_cap, args.seed, f"exp3_ref_train_{config_key(*reference)}")
    ref_test_subset = maybe_subset_arrays(ref_test.labels, args.test_knn_cap, args.seed, f"exp3_ref_test_{config_key(*reference)}")

    train_features = ref_train.features[ref_subset]
    train_signs = ref_train.last_signs[ref_subset]
    train_mags = ref_train.last_magnitudes[ref_subset].astype(np.float32)
    train_labels = ref_train.labels[ref_subset]
    test_features = ref_test.features[ref_test_subset]
    test_labels = ref_test.labels[ref_test_subset]

    baseline_purity = local_purity_stats(
        train_signs,
        train_labels,
        k=args.knn_k,
        seed=args.seed,
        cap=0,
        subset_name=f"exp3_baseline_{config_key(*reference)}",
        chunk_size=args.knn_chunk_size,
    )
    baseline_trace = hessian_trace(train_features, ref_train.logits[ref_subset])

    label_corruption_levels = parse_float_list(args.label_corruption_levels, [0.0, 0.05, 0.1, 0.2, 0.4])
    intervention_a = []
    for idx, corruption_rate in enumerate(label_corruption_levels):
        corrupted_labels, realized_fraction = corrupt_labels(train_labels, corruption_rate=corruption_rate, seed=args.seed + idx)
        corrupted_purity = local_purity_stats(
            train_signs,
            corrupted_labels,
            k=args.knn_k,
            seed=args.seed,
            cap=0,
            subset_name=f"exp3_label_corr_{idx}",
            chunk_size=args.knn_chunk_size,
        )
        retrained = fit_frozen_readout(
            train_features,
            corrupted_labels,
            test_features,
            test_labels,
            epochs=args.readout_epochs,
            lr=args.readout_lr,
            weight_decay=args.readout_weight_decay,
            batch_size=args.readout_batch_size,
            seed=args.seed + idx,
            init_weight=ref_weight,
            init_bias=ref_bias,
        )
        intervention_a.append(
            {
                "label_corruption_rate": float(corruption_rate),
                "realized_corruption_fraction": float(realized_fraction),
                "purity_knn_accuracy": float(corrupted_purity["knn_accuracy"]),
                "purity_fraction": float(corrupted_purity["purity_fraction"]),
                "retrained_hessian_trace": float(retrained["hessian_trace"]),
                "retrained_train_acc": float(retrained["train_acc"]),
                "retrained_test_acc": float(retrained["test_acc"]) if retrained["test_acc"] is not None else float("nan"),
            }
        )

    bad_train, _ = load_bundle(bundle_path(*bad_config, "train"))
    bad_test, _ = load_bundle(bundle_path(*bad_config, "test"))
    bad_payload = torch.load(checkpoint_path(*bad_config), map_location="cpu")
    bad_weight = bad_payload["model_state"]["output_layer.weight"].cpu().numpy().astype(np.float32)
    bad_bias = bad_payload["model_state"]["output_layer.bias"].cpu().numpy().astype(np.float32)
    bad_subset = maybe_subset_arrays(bad_train.labels, args.intervention_cap, args.seed, f"exp3_bad_train_{config_key(*bad_config)}")
    bad_test_subset = maybe_subset_arrays(bad_test.labels, args.test_knn_cap, args.seed, f"exp3_bad_test_{config_key(*bad_config)}")
    bad_features = bad_train.features[bad_subset]
    bad_labels = bad_train.labels[bad_subset]
    bad_signs = bad_train.last_signs[bad_subset]
    bad_test_features = bad_test.features[bad_test_subset]
    bad_test_labels = bad_test.labels[bad_test_subset]
    bad_purity = local_purity_stats(
        bad_signs,
        bad_labels,
        k=args.knn_k,
        seed=args.seed,
        cap=0,
        subset_name=f"exp3_bad_purity_{config_key(*bad_config)}",
        chunk_size=args.knn_chunk_size,
    )
    intervention_b = fit_frozen_readout(
        bad_features,
        bad_labels,
        bad_test_features,
        bad_test_labels,
        epochs=args.readout_epochs,
        lr=args.readout_lr,
        weight_decay=args.readout_weight_decay,
        batch_size=args.readout_batch_size,
        seed=args.seed,
        init_weight=bad_weight,
        init_bias=bad_bias,
    )
    bad_baseline_trace = hessian_trace(bad_features, bad_train.logits[bad_subset])

    corruption_levels = parse_float_list(args.corruption_levels, [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5])
    intervention_c = []
    for idx, corruption in enumerate(corruption_levels):
        corrupted_signs, corrupted_features = corrupt_last_layer_route(train_signs, train_mags, corruption=corruption, seed=args.seed + idx)
        test_corr_signs, test_corr_features = corrupt_last_layer_route(
            ref_test.last_signs[ref_test_subset],
            ref_test.last_magnitudes[ref_test_subset].astype(np.float32),
            corruption=corruption,
            seed=args.seed + 100 + idx,
        )
        purity = local_purity_stats(
            corrupted_signs,
            train_labels,
            k=args.knn_k,
            seed=args.seed,
            cap=0,
            subset_name=f"exp3_corr_{idx}",
            chunk_size=args.knn_chunk_size,
        )
        retrained = fit_frozen_readout(
            corrupted_features,
            train_labels,
            test_corr_features,
            test_labels,
            epochs=args.readout_epochs,
            lr=args.readout_lr,
            weight_decay=args.readout_weight_decay,
            batch_size=args.readout_batch_size,
            seed=args.seed + idx,
            init_weight=ref_weight,
            init_bias=ref_bias,
        )
        intervention_c.append(
            {
                "corruption": float(corruption),
                "purity_knn_accuracy": float(purity["knn_accuracy"]),
                "purity_fraction": float(purity["purity_fraction"]),
                "hessian_trace": float(retrained["hessian_trace"]),
                "train_acc": float(retrained["train_acc"]),
                "test_acc": float(retrained["test_acc"]) if retrained["test_acc"] is not None else float("nan"),
                "mean_feature_norm": float(np.mean(np.sum(corrupted_features * corrupted_features, axis=1))),
                "mean_test_hamming": float(np.mean(test_corr_signs != ref_test.last_signs[ref_test_subset])),
            }
        )

    results = {
        "meta": {
            "reference_config": config_key(*reference),
            "bad_config": config_key(*bad_config),
            "readout_epochs": int(args.readout_epochs),
            "readout_lr": float(args.readout_lr),
            "intervention_cap": int(args.intervention_cap),
            "code_space": "last-layer sign code / last hidden features",
            "dataset": CURRENT_DATASET,
            "intervention_a_design": "controlled label corruption on fixed sign neighborhoods with readout retraining",
        },
        "baseline": {
            "purity_knn_accuracy": float(baseline_purity["knn_accuracy"]),
            "purity_fraction": float(baseline_purity["purity_fraction"]),
            "hessian_trace": float(baseline_trace),
        },
        "intervention_a_label_corruption": intervention_a,
        "intervention_b_retrain_bad_readout": {
            "bad_config": config_key(*bad_config),
            "purity_knn_accuracy": float(bad_purity["knn_accuracy"]),
            "baseline_hessian_trace": float(bad_baseline_trace),
            "retrained_hessian_trace": float(intervention_b["hessian_trace"]),
            "baseline_test_acc": float(np.mean(bad_test.logits[bad_test_subset].argmax(axis=1) == bad_test_labels)),
            "retrained_test_acc": float(intervention_b["test_acc"]) if intervention_b["test_acc"] is not None else float("nan"),
        },
        "intervention_c_progressive_corruption": intervention_c,
    }
    save_json(RESULTS_DIR / "exp3_purity_flatness.json", results)

    plt.figure(figsize=(8, 6))
    plt.plot([point["purity_knn_accuracy"] for point in intervention_c], [point["hessian_trace"] for point in intervention_c], marker="o", label="Route corruption")
    plt.plot(
        [point["purity_knn_accuracy"] for point in intervention_a],
        [point["retrained_hessian_trace"] for point in intervention_a],
        marker="s",
        label="Label corruption",
    )
    plt.xlabel("Purity kNN accuracy")
    plt.ylabel("Hessian trace")
    plt.title("Experiment 3: purity destruction trajectory")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_purity_vs_trace.png", dpi=150)
    plt.close()


def run_experiment4(configs: Sequence[tuple[int, int]], args: argparse.Namespace) -> None:
    exp1 = load_json(RESULTS_DIR / "exp1_local_vs_global.json", default={})
    results = load_json(RESULTS_DIR / "exp4_bound.json", default={"meta": {}})
    results["meta"] = {
        "delta": float(args.delta),
        "knn_k": int(args.knn_k),
        "bound_cap": int(args.bound_cap),
        "heuristic_description": "evaluation heuristic: test gate-kNN error + sqrt((tr(H_out) + D log 2)/(2n)) + confidence",
        "route_c_description": "uniform convergence baseline: train model error + sqrt((D log 2 + log(2/delta))/(2n))",
        "parameter_heuristic_description": "same heuristic but replacing D by parameter count P",
        "epsilon_k_used": "test gate-kNN error from experiment 1",
        "D_used": "architectural total sign bits = depth * width",
        "dataset": CURRENT_DATASET,
    }

    bound_values = []
    test_errors = []
    baseline_values = []
    for depth, width in configs:
        train_bundle, _ = load_bundle(bundle_path(depth, width, "train"))
        test_bundle, _ = load_bundle(bundle_path(depth, width, "test"))
        subset_idx = maybe_subset_arrays(train_bundle.labels, args.bound_cap, args.seed, f"bound_{config_key(depth, width)}")
        train_features = train_bundle.features[subset_idx]
        train_logits = train_bundle.logits[subset_idx]
        train_signs = train_bundle.last_signs[subset_idx]
        train_labels = train_bundle.labels[subset_idx]

        purity = local_purity_stats(
            train_signs,
            train_labels,
            k=args.knn_k,
            seed=args.seed,
            cap=0,
            subset_name=f"exp4_purity_{config_key(depth, width)}",
            chunk_size=args.knn_chunk_size,
        )
        phi = mean_squared_feature_norm(train_features)
        upsilon = mean_softmax_uncertainty(train_logits)
        trace = hessian_trace(train_features, train_logits)
        n = train_features.shape[0]
        n_train_full = int(train_bundle.labels.shape[0])
        d_total = depth * width
        model, _ = load_model(depth, width, torch.device("cpu"))
        p_total = count_parameters(model)
        conf = math.sqrt(math.log(1.0 / args.delta) / (2.0 * max(n, 1)))
        model_train_error = float(1.0 - np.mean(train_bundle.logits.argmax(axis=1) == train_bundle.labels))
        test_error = float(1.0 - np.mean(test_bundle.logits.argmax(axis=1) == test_bundle.labels))
        exp1_record = exp1.get(config_key(depth, width), {})
        gate_knn_test_accuracy = float(exp1_record.get("gate_knn_accuracy", float("nan")))
        if not np.isfinite(gate_knn_test_accuracy):
            gate_knn_stats = gate_knn_test_stats(
                train_bundle.last_signs,
                train_bundle.labels,
                train_bundle.logits,
                test_bundle.last_signs,
                test_bundle.labels,
                k=args.knn_k,
                train_cap=args.knn_cap,
                test_cap=args.test_knn_cap,
                seed=args.seed,
                chunk_size=args.knn_chunk_size,
            )
            gate_knn_test_accuracy = float(gate_knn_stats["gate_knn_accuracy"])
        gate_knn_test_error = float(1.0 - gate_knn_test_accuracy)
        heuristic_bound = gate_knn_test_error + math.sqrt((trace + d_total * math.log(2.0)) / (2.0 * max(n, 1))) + conf
        parameter_heuristic = gate_knn_test_error + math.sqrt((trace + p_total * math.log(2.0)) / (2.0 * max(n, 1))) + conf
        route_c_bound = model_train_error + math.sqrt((d_total * math.log(2.0) + math.log(2.0 / args.delta)) / (2.0 * max(n_train_full, 1)))

        results[config_key(depth, width)] = {
            "depth": depth,
            "width": width,
            "train_epsilon_k": float(purity["knn_error"]),
            "train_purity_knn_accuracy": float(purity["knn_accuracy"]),
            "test_gate_knn_error": gate_knn_test_error,
            "phi": float(phi),
            "upsilon": float(upsilon),
            "phi_times_upsilon": float(phi * upsilon),
            "hessian_trace": float(trace),
            "D_total": int(d_total),
            "P_total": int(p_total),
            "n_eff": int(n),
            "n_train_full": int(n_train_full),
            "heuristic_bound": float(heuristic_bound),
            "parameter_count_heuristic": float(parameter_heuristic),
            "route_c_uniform_bound": float(route_c_bound),
            "test_error": float(test_error),
            "gate_knn_test_error": gate_knn_test_error,
            "model_train_error": model_train_error,
            "non_vacuous": bool(heuristic_bound < 1.0),
            "route_c_non_vacuous": bool(route_c_bound < 1.0),
            "tighter_than_parameter_baseline": bool(heuristic_bound < parameter_heuristic),
            "phi_times_upsilon_matches_trace": bool(np.isclose(phi * upsilon, trace, rtol=1.0e-3, atol=1.0e-3)),
        }
        bound_values.append(float(heuristic_bound))
        baseline_values.append(float(parameter_heuristic))
        test_errors.append(float(test_error))
        save_json(RESULTS_DIR / "exp4_bound.json", results)
        print(
            f"[exp4] {config_key(depth, width)} heuristic={heuristic_bound:.4f} route_c={route_c_bound:.4f} "
            f"test_error={test_error:.4f}",
            flush=True,
        )

    finite_pairs = [(b, t) for b, t in zip(bound_values, test_errors, strict=True) if np.isfinite(b) and np.isfinite(t)]
    if finite_pairs:
        b_arr = np.asarray([pair[0] for pair in finite_pairs], dtype=np.float64)
        t_arr = np.asarray([pair[1] for pair in finite_pairs], dtype=np.float64)
        coeffs = np.polyfit(b_arr, t_arr, deg=1) if b_arr.size >= 2 else np.array([0.0, 0.0])
        line = np.polyval(coeffs, b_arr)
        r2 = float(r2_score(t_arr, line)) if b_arr.size >= 2 else float("nan")
        results["summary"] = {
            "non_vacuous_fraction": float(
                np.mean(
                    [
                        bool(results[config_key(d, w)].get("non_vacuous", False))
                        for d, w in configs
                        if isinstance(results.get(config_key(d, w)), dict)
                    ]
                )
            ),
            "route_c_non_vacuous_fraction": float(
                np.mean(
                    [
                        bool(results[config_key(d, w)].get("route_c_non_vacuous", False))
                        for d, w in configs
                        if isinstance(results.get(config_key(d, w)), dict)
                    ]
                )
            ),
            "mean_heuristic_bound": float(np.mean(b_arr)),
            "mean_test_error": float(np.mean(t_arr)),
            "linear_fit_r2": r2,
            "mean_parameter_heuristic": float(np.mean(np.asarray(baseline_values, dtype=np.float64))),
        }
        save_json(RESULTS_DIR / "exp4_bound.json", results)

        plt.figure(figsize=(8, 6))
        plt.scatter(b_arr, t_arr, s=80, edgecolors="black", linewidths=0.4)
        x_line = np.linspace(b_arr.min(), b_arr.max(), 200)
        plt.plot(x_line, np.polyval(coeffs, x_line), linestyle="--", color="black")
        plt.xlabel("Heuristic bound")
        plt.ylabel("Observed test error")
        plt.title("Experiment 4: bound vs observed test error")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "exp4_bound_vs_error.png", dpi=150)
        plt.close()

    plot_heatmap_from_results(results, "heuristic_bound", "Experiment 4: heuristic bound", PLOTS_DIR / "exp4_bound_heatmap.png")


def run_experiment5(
    configs: Sequence[tuple[int, int]],
    train_dataset: Dataset,
    test_dataset: Dataset,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    results = load_json(RESULTS_DIR / "exp5_phase_transition.json", default={"meta": {}})
    results["meta"] = {
        "purity_threshold": float(args.purity_threshold),
        "magnitude_drop_threshold": float(args.drop_threshold),
        "phase_widths": [width for _, width in configs],
        "code_space": "last-layer sign code",
        "dataset": CURRENT_DATASET,
        "effective_n_cap_for_purity": int(args.phase_cap),
    }
    train_loader = make_loader(train_dataset, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=args.eval_batch_size, shuffle=False)

    for depth, width in configs:
        train_bundle, _ = load_bundle(bundle_path(depth, width, "train"))
        test_bundle, _ = load_bundle(bundle_path(depth, width, "test"))
        purity = local_purity_stats(
            train_bundle.last_signs,
            train_bundle.labels,
            k=args.knn_k,
            seed=args.seed,
            cap=args.phase_cap,
            subset_name=f"phase_purity_{config_key(depth, width)}",
            chunk_size=args.knn_chunk_size,
        )
        gate_knn = gate_knn_test_stats(
            train_bundle.last_signs,
            train_bundle.labels,
            train_bundle.logits,
            test_bundle.last_signs,
            test_bundle.labels,
            k=args.knn_k,
            train_cap=args.phase_cap,
            test_cap=args.test_knn_cap,
            seed=args.seed,
            chunk_size=args.knn_chunk_size,
        )
        occupied = count_unique_rows(train_bundle.last_signs)
        model, _ = load_model(depth, width, device)
        global_mean, _, _ = compute_positive_activation_means_local(model, train_loader, device)
        replaced_acc = magnitude_replacement_accuracy_local(
            model,
            test_loader,
            device,
            replace_layers=set(range(depth)),
            replacement_values={layer_idx: global_mean for layer_idx in range(depth)},
        )
        model_acc = float(np.mean(test_bundle.logits.argmax(axis=1) == test_bundle.labels))
        results[config_key(depth, width)] = {
            "depth": depth,
            "width": width,
            "purity_knn_accuracy": float(purity["knn_accuracy"]),
            "purity_fraction": float(purity["purity_fraction"]),
            "gate_knn_accuracy": float(gate_knn["gate_knn_accuracy"]),
            "magnitude_drop": float(model_acc - replaced_acc),
            "occupied_cells": int(occupied),
            "model_accuracy": float(model_acc),
            "replaced_accuracy": float(replaced_acc),
        }
        save_json(RESULTS_DIR / "exp5_phase_transition.json", results)
        print(
            f"[exp5] {config_key(depth, width)} purity={results[config_key(depth, width)]['purity_knn_accuracy']:.4f} "
            f"drop={results[config_key(depth, width)]['magnitude_drop']:.4f} occupied={occupied}",
            flush=True,
        )

    per_depth_summary = {}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for depth, width in configs:
        key = config_key(depth, width)
        record = results.get(key)
        if isinstance(record, dict):
            grouped.setdefault(depth, []).append(record)
    for depth, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["width"])
        widths = [int(row["width"]) for row in rows]
        purities = [float(row["purity_knn_accuracy"]) for row in rows]
        drops = [float(row["magnitude_drop"]) for row in rows]
        per_depth_summary[f"L{depth}"] = {
            "purity_transition_width": find_transition_width(widths, purities, args.purity_threshold, direction="up"),
            "drop_transition_width": find_transition_width(widths, drops, args.drop_threshold, direction="down"),
        }
    results["phase_transition_summary"] = per_depth_summary
    save_json(RESULTS_DIR / "exp5_phase_transition.json", results)

    plt.figure(figsize=(8, 6))
    for depth, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["width"])
        plt.plot([row["width"] for row in rows], [row["purity_knn_accuracy"] for row in rows], marker="o", label=f"L={depth}")
    plt.axhline(args.purity_threshold, linestyle="--", color="black", linewidth=1)
    plt.xscale("log", base=2)
    plt.xlabel("Width")
    plt.ylabel("Purity kNN accuracy")
    plt.title("Experiment 5: purity phase transition")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_purity_transition.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    for depth, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row["width"])
        plt.plot([row["width"] for row in rows], [row["magnitude_drop"] for row in rows], marker="o", label=f"L={depth}")
    plt.axhline(args.drop_threshold, linestyle="--", color="black", linewidth=1)
    plt.xscale("log", base=2)
    plt.xlabel("Width")
    plt.ylabel("Magnitude replacement drop")
    plt.title("Experiment 5: magnitude relevance transition")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_drop_transition.png", dpi=150)
    plt.close()


def clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def analyze_exp1_onthefly(
    model: FFNN,
    train_bundle: Bundle,
    test_bundle: Bundle,
    args: argparse.Namespace,
    depth: int,
    width: int,
) -> dict[str, Any]:
    output_weight = model.output_layer.weight.detach().cpu().numpy().astype(np.float32)
    mu_bar = compute_active_mean(train_bundle.last_signs, train_bundle.last_magnitudes)
    test_stats = gate_knn_test_stats(
        train_bundle.last_signs,
        train_bundle.labels,
        train_bundle.logits,
        test_bundle.last_signs,
        test_bundle.labels,
        k=args.knn_k,
        train_cap=args.knn_cap,
        test_cap=args.test_knn_cap,
        seed=args.seed,
        chunk_size=args.knn_chunk_size,
    )
    test_subset = test_stats["test_subset_indices"]
    train_subset = test_stats["train_subset_indices"]
    nn_idx = test_stats["nearest_neighbor_indices"]
    global_eps = global_residuals(
        test_bundle.last_signs[test_subset],
        test_bundle.last_magnitudes[test_subset],
        output_weight,
        mu_bar,
        chunk_size=args.matrix_chunk_size,
    )
    local_eps, agreement_eps, flip_eps = local_logit_decomposition(
        test_bundle.last_signs[test_subset],
        test_bundle.last_magnitudes[test_subset],
        test_bundle.logits[test_subset],
        train_bundle.last_signs[train_subset[nn_idx]],
        train_bundle.last_magnitudes[train_subset[nn_idx]],
        train_bundle.logits[train_subset[nn_idx]],
        output_weight,
    )
    ratio = local_eps / np.clip(global_eps, 1.0e-8, None)
    return {
        "depth": depth,
        "width": width,
        "dataset": CURRENT_DATASET,
        "mean_global_residual": float(np.mean(global_eps)),
        "mean_local_residual": float(np.mean(local_eps)),
        "mean_agreement_residual": float(np.mean(agreement_eps)),
        "mean_flip_residual": float(np.mean(flip_eps)),
        "mean_ratio": float(np.mean(ratio)),
        "median_ratio": float(np.median(ratio)),
        "p90_ratio": float(np.quantile(ratio, 0.9)),
        "gate_knn_accuracy": float(test_stats["gate_knn_accuracy"]),
        "coverage_rate": float(test_stats["coverage_rate"]),
        "nearest_neighbor_hamming": float(test_stats["nearest_neighbor_hamming"]),
    }


def analyze_exp2_onthefly(train_bundle: Bundle, args: argparse.Namespace, depth: int, width: int) -> dict[str, Any]:
    subset_idx = maybe_subset_arrays(train_bundle.labels, args.coherence_cap, args.seed, f"coherence_{CURRENT_DATASET}_{config_key(depth, width)}")
    stats = coherence_statistics(
        train_bundle.last_signs[subset_idx],
        train_bundle.last_magnitudes[subset_idx],
        train_bundle.labels[subset_idx],
        num_pairs=args.pair_samples,
        bins=args.coherence_bins,
        seed=args.seed,
        small_r_k=args.coherence_neighbor_k,
        small_r_anchor_cap=args.coherence_neighbor_cap,
        chunk_size=args.knn_chunk_size,
    )
    return {"depth": depth, "width": width, "dataset": CURRENT_DATASET, **stats}


def analyze_exp4_onthefly(
    model: FFNN,
    train_bundle: Bundle,
    test_bundle: Bundle,
    exp1_record: dict[str, Any],
    args: argparse.Namespace,
    depth: int,
    width: int,
) -> dict[str, Any]:
    subset_idx = maybe_subset_arrays(train_bundle.labels, args.bound_cap, args.seed, f"bound_{CURRENT_DATASET}_{config_key(depth, width)}")
    train_features = train_bundle.features[subset_idx]
    train_logits = train_bundle.logits[subset_idx]
    train_signs = train_bundle.last_signs[subset_idx]
    train_labels = train_bundle.labels[subset_idx]
    purity = local_purity_stats(
        train_signs,
        train_labels,
        k=args.knn_k,
        seed=args.seed,
        cap=0,
        subset_name=f"exp4_purity_{CURRENT_DATASET}_{config_key(depth, width)}",
        chunk_size=args.knn_chunk_size,
    )
    phi = mean_squared_feature_norm(train_features)
    upsilon = mean_softmax_uncertainty(train_logits)
    trace = hessian_trace(train_features, train_logits)
    n = train_features.shape[0]
    n_train_full = int(train_bundle.labels.shape[0])
    d_total = depth * width
    p_total = count_parameters(model)
    conf = math.sqrt(math.log(1.0 / args.delta) / (2.0 * max(n, 1)))
    model_train_error = float(1.0 - np.mean(train_bundle.logits.argmax(axis=1) == train_bundle.labels))
    test_error = float(1.0 - np.mean(test_bundle.logits.argmax(axis=1) == test_bundle.labels))
    gate_knn_test_error = float(1.0 - float(exp1_record["gate_knn_accuracy"]))
    heuristic_bound = gate_knn_test_error + math.sqrt((trace + d_total * math.log(2.0)) / (2.0 * max(n, 1))) + conf
    parameter_heuristic = gate_knn_test_error + math.sqrt((trace + p_total * math.log(2.0)) / (2.0 * max(n, 1))) + conf
    route_c_bound = model_train_error + math.sqrt((d_total * math.log(2.0) + math.log(2.0 / args.delta)) / (2.0 * max(n_train_full, 1)))
    return {
        "depth": depth,
        "width": width,
        "dataset": CURRENT_DATASET,
        "train_epsilon_k": float(purity["knn_error"]),
        "train_purity_knn_accuracy": float(purity["knn_accuracy"]),
        "test_gate_knn_error": gate_knn_test_error,
        "phi": float(phi),
        "upsilon": float(upsilon),
        "phi_times_upsilon": float(phi * upsilon),
        "hessian_trace": float(trace),
        "D_total": int(d_total),
        "P_total": int(p_total),
        "n_eff": int(n),
        "n_train_full": int(n_train_full),
        "heuristic_bound": float(heuristic_bound),
        "parameter_count_heuristic": float(parameter_heuristic),
        "route_c_uniform_bound": float(route_c_bound),
        "test_error": float(test_error),
        "gate_knn_test_error": gate_knn_test_error,
        "model_train_error": model_train_error,
        "non_vacuous": bool(heuristic_bound < 1.0),
        "route_c_non_vacuous": bool(route_c_bound < 1.0),
        "tighter_than_parameter_baseline": bool(heuristic_bound < parameter_heuristic),
    }


def analyze_exp5_onthefly(
    model: FFNN,
    train_bundle: Bundle,
    test_bundle: Bundle,
    train_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    depth: int,
    width: int,
) -> dict[str, Any]:
    purity = local_purity_stats(
        train_bundle.last_signs,
        train_bundle.labels,
        k=args.knn_k,
        seed=args.seed,
        cap=args.phase_cap,
        subset_name=f"phase_purity_{CURRENT_DATASET}_{config_key(depth, width)}",
        chunk_size=args.knn_chunk_size,
    )
    gate_knn = gate_knn_test_stats(
        train_bundle.last_signs,
        train_bundle.labels,
        train_bundle.logits,
        test_bundle.last_signs,
        test_bundle.labels,
        k=args.knn_k,
        train_cap=args.phase_cap,
        test_cap=args.test_knn_cap,
        seed=args.seed,
        chunk_size=args.knn_chunk_size,
    )
    occupied = count_unique_rows(train_bundle.last_signs)
    global_mean, _, _ = compute_positive_activation_means_local(model, train_loader, device)
    replaced_acc = magnitude_replacement_accuracy_local(
        model,
        test_loader,
        device,
        replace_layers=set(range(depth)),
        replacement_values={layer_idx: global_mean for layer_idx in range(depth)},
    )
    model_acc = float(np.mean(test_bundle.logits.argmax(axis=1) == test_bundle.labels))
    return {
        "depth": depth,
        "width": width,
        "dataset": CURRENT_DATASET,
        "purity_knn_accuracy": float(purity["knn_accuracy"]),
        "purity_fraction": float(purity["purity_fraction"]),
        "gate_knn_accuracy": float(gate_knn["gate_knn_accuracy"]),
        "magnitude_drop": float(model_acc - replaced_acc),
        "occupied_cells": int(occupied),
        "model_accuracy": float(model_acc),
        "replaced_accuracy": float(replaced_acc),
    }


def build_extract_loader(dataset: Dataset, batch_size: int) -> DataLoader:
    return make_loader(dataset, batch_size=batch_size, shuffle=False)


def worker_main(args: argparse.Namespace) -> None:
    set_dataset_context(args.dataset)
    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    contract_checks = verify_ffnn_contract(device)
    if not all(bool(value) for value in contract_checks.values()):
        raise RuntimeError(f"FFNN contract failed: {contract_checks}")
    configs = parse_config_csv(args.configs)
    stages = parse_stage_list(args.stages)
    if not configs:
        raise ValueError("Worker received no configs.")

    print(f"[onthefly-worker] dataset={CURRENT_DATASET} device={device} configs={', '.join(config_key(d, w) for d, w in configs)}", flush=True)
    train_dataset, test_dataset = get_datasets(CURRENT_DATASET, args.train_data_cap, args.test_data_cap, args.seed)
    train_loader = make_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = make_loader(train_dataset, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=args.eval_batch_size, shuffle=False)
    train_extract_loader = build_extract_loader(train_dataset, args.eval_batch_size)
    test_extract_loader = build_extract_loader(test_dataset, args.eval_batch_size)

    for depth, width in configs:
        key = config_key(depth, width)
        shard_targets = ["training"] + [stage for stage in ["exp1", "exp2", "exp4", "exp5"] if stage in stages]
        if not args.force and all(shard_path(stage, key).exists() for stage in shard_targets):
            print(f"[onthefly-worker] skipping {key}; result shards already exist", flush=True)
            continue

        print(f"[onthefly-worker] starting {key}", flush=True)
        model, training_record = train_single_config_onthefly(depth, width, train_loader, train_eval_loader, test_loader, args, device)
        train_bundle = extract_last_layer_bundle(model, train_extract_loader, device)
        test_bundle = extract_last_layer_bundle(model, test_extract_loader, device)

        save_shard("training", key, training_record)
        exp1_record = None
        if "exp1" in stages or "exp4" in stages:
            exp1_record = analyze_exp1_onthefly(model, train_bundle, test_bundle, args, depth, width)
            if "exp1" in stages:
                save_shard("exp1", key, exp1_record)
        if "exp2" in stages:
            exp2_record = analyze_exp2_onthefly(train_bundle, args, depth, width)
            save_shard("exp2", key, exp2_record)
        if "exp4" in stages:
            if exp1_record is None:
                exp1_record = analyze_exp1_onthefly(model, train_bundle, test_bundle, args, depth, width)
            exp4_record = analyze_exp4_onthefly(model, train_bundle, test_bundle, exp1_record, args, depth, width)
            save_shard("exp4", key, exp4_record)
        if "exp5" in stages:
            exp5_record = analyze_exp5_onthefly(model, train_bundle, test_bundle, train_eval_loader, test_loader, args, device, depth, width)
            save_shard("exp5", key, exp5_record)

        del model, train_bundle, test_bundle
        clear_cuda()
        print(f"[onthefly-worker] finished {key}", flush=True)


def worker_exp3_main(args: argparse.Namespace) -> None:
    set_dataset_context(args.dataset)
    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    contract_checks = verify_ffnn_contract(device)
    if not all(bool(value) for value in contract_checks.values()):
        raise RuntimeError(f"FFNN contract failed: {contract_checks}")
    depths = parse_int_list(args.depths, DEFAULT_DEPTHS)
    widths = parse_int_list(args.widths, DEFAULT_WIDTHS)
    configs = [(depth, width) for depth in depths for width in widths]
    reference = parse_config(args.reference_config, (6, 1024))
    if reference not in set(configs):
        reference = configs[0]

    train_dataset, test_dataset = get_datasets(CURRENT_DATASET, args.train_data_cap, args.test_data_cap, args.seed)
    train_loader = make_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = make_loader(train_dataset, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=args.eval_batch_size, shuffle=False)

    print(
        "[onthefly-exp3] retraining reference and bad models independently because on-the-fly mode does not save checkpoints",
        flush=True,
    )

    ref_model, _ = train_single_config_onthefly(reference[0], reference[1], train_loader, train_eval_loader, test_loader, args, device)
    ref_train = extract_last_layer_bundle(ref_model, train_eval_loader, device)
    ref_test = extract_last_layer_bundle(ref_model, test_loader, device)

    bad_config = choose_bad_config_from_exp1(args, configs)
    bad_model, _ = train_single_config_onthefly(bad_config[0], bad_config[1], train_loader, train_eval_loader, test_loader, args, device)
    bad_train = extract_last_layer_bundle(bad_model, train_eval_loader, device)
    bad_test = extract_last_layer_bundle(bad_model, test_loader, device)

    results = analyze_exp3_from_bundles(ref_model, ref_train, ref_test, bad_model, bad_train, bad_test, args, reference, bad_config)
    save_json(RESULTS_DIR / "exp3_purity_flatness.json", results)
    save_compact_results_summary(args, configs)
    clear_cuda()


def choose_bad_config_from_exp1(args: argparse.Namespace, configs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    if args.bad_config:
        return parse_config(args.bad_config, configs[0])
    exp1 = load_all_shards("exp1")
    if not exp1:
        print("[onthefly-exp3] warning: no exp1 shards found; falling back to arbitrary bad-config selection", flush=True)
    candidate_scores: list[tuple[float, tuple[int, int]]] = []
    fallback_scores: list[tuple[float, tuple[int, int]]] = []
    training = load_all_shards("training")
    for depth, width in configs:
        key = config_key(depth, width)
        record = exp1.get(key)
        if not isinstance(record, dict):
            continue
        score = float(record.get("gate_knn_accuracy", float("nan")))
        test_acc = float(training.get(key, {}).get("best_test_acc", float("nan")))
        fallback_scores.append((score, (depth, width)))
        if np.isfinite(test_acc) and test_acc >= args.bad_model_min_accuracy:
            candidate_scores.append((score, (depth, width)))
    selected = candidate_scores if candidate_scores else fallback_scores
    if not selected:
        return configs[0]
    if not candidate_scores and fallback_scores:
        print(
            "[onthefly-exp3] warning: no bad config met the minimum accuracy threshold; using lowest-purity fallback",
            flush=True,
        )
    selected.sort(key=lambda item: item[0])
    return selected[0][1]


def analyze_exp3_from_bundles(
    ref_model: FFNN,
    ref_train: Bundle,
    ref_test: Bundle,
    bad_model: FFNN,
    bad_train: Bundle,
    bad_test: Bundle,
    args: argparse.Namespace,
    reference: tuple[int, int],
    bad_config: tuple[int, int],
) -> dict[str, Any]:
    ref_weight = ref_model.output_layer.weight.detach().cpu().numpy().astype(np.float32)
    ref_bias = ref_model.output_layer.bias.detach().cpu().numpy().astype(np.float32)
    ref_subset = maybe_subset_arrays(ref_train.labels, args.intervention_cap, args.seed, f"exp3_ref_train_{CURRENT_DATASET}_{config_key(*reference)}")
    ref_test_subset = maybe_subset_arrays(ref_test.labels, args.test_knn_cap, args.seed, f"exp3_ref_test_{CURRENT_DATASET}_{config_key(*reference)}")
    train_features = ref_train.features[ref_subset]
    train_signs = ref_train.last_signs[ref_subset]
    train_mags = ref_train.last_magnitudes[ref_subset].astype(np.float32)
    train_labels = ref_train.labels[ref_subset]
    test_features = ref_test.features[ref_test_subset]
    test_labels = ref_test.labels[ref_test_subset]
    baseline_purity = local_purity_stats(
        train_signs,
        train_labels,
        k=args.knn_k,
        seed=args.seed,
        cap=0,
        subset_name=f"exp3_baseline_{CURRENT_DATASET}_{config_key(*reference)}",
        chunk_size=args.knn_chunk_size,
    )
    baseline_trace = hessian_trace(train_features, ref_train.logits[ref_subset])

    label_corruption_levels = parse_float_list(args.label_corruption_levels, [0.0, 0.05, 0.1, 0.2, 0.4])
    intervention_a = []
    for idx, corruption_rate in enumerate(label_corruption_levels):
        corrupted_labels, realized_fraction = corrupt_labels(train_labels, corruption_rate=corruption_rate, seed=args.seed + idx)
        corrupted_purity = local_purity_stats(
            train_signs,
            corrupted_labels,
            k=args.knn_k,
            seed=args.seed,
            cap=0,
            subset_name=f"exp3_label_corr_{CURRENT_DATASET}_{idx}",
            chunk_size=args.knn_chunk_size,
        )
        retrained = fit_frozen_readout(
            train_features,
            corrupted_labels,
            test_features,
            test_labels,
            epochs=args.readout_epochs,
            lr=args.readout_lr,
            weight_decay=args.readout_weight_decay,
            batch_size=args.readout_batch_size,
            seed=args.seed + idx,
            init_weight=ref_weight,
            init_bias=ref_bias,
        )
        intervention_a.append(
            {
                "label_corruption_rate": float(corruption_rate),
                "realized_corruption_fraction": float(realized_fraction),
                "purity_knn_accuracy": float(corrupted_purity["knn_accuracy"]),
                "purity_fraction": float(corrupted_purity["purity_fraction"]),
                "retrained_hessian_trace": float(retrained["hessian_trace"]),
                "retrained_train_acc": float(retrained["train_acc"]),
                "retrained_test_acc": float(retrained["test_acc"]) if retrained["test_acc"] is not None else float("nan"),
            }
        )

    bad_weight = bad_model.output_layer.weight.detach().cpu().numpy().astype(np.float32)
    bad_bias = bad_model.output_layer.bias.detach().cpu().numpy().astype(np.float32)
    bad_subset = maybe_subset_arrays(bad_train.labels, args.intervention_cap, args.seed, f"exp3_bad_train_{CURRENT_DATASET}_{config_key(*bad_config)}")
    bad_test_subset = maybe_subset_arrays(bad_test.labels, args.test_knn_cap, args.seed, f"exp3_bad_test_{CURRENT_DATASET}_{config_key(*bad_config)}")
    bad_features = bad_train.features[bad_subset]
    bad_labels = bad_train.labels[bad_subset]
    bad_signs = bad_train.last_signs[bad_subset]
    bad_test_features = bad_test.features[bad_test_subset]
    bad_test_labels = bad_test.labels[bad_test_subset]
    bad_purity = local_purity_stats(
        bad_signs,
        bad_labels,
        k=args.knn_k,
        seed=args.seed,
        cap=0,
        subset_name=f"exp3_bad_purity_{CURRENT_DATASET}_{config_key(*bad_config)}",
        chunk_size=args.knn_chunk_size,
    )
    intervention_b = fit_frozen_readout(
        bad_features,
        bad_labels,
        bad_test_features,
        bad_test_labels,
        epochs=args.readout_epochs,
        lr=args.readout_lr,
        weight_decay=args.readout_weight_decay,
        batch_size=args.readout_batch_size,
        seed=args.seed,
        init_weight=bad_weight,
        init_bias=bad_bias,
    )
    bad_baseline_trace = hessian_trace(bad_features, bad_train.logits[bad_subset])

    corruption_levels = parse_float_list(args.corruption_levels, [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5])
    intervention_c = []
    for idx, corruption in enumerate(corruption_levels):
        corrupted_signs, corrupted_features = corrupt_last_layer_route(train_signs, train_mags, corruption=corruption, seed=args.seed + 100 + idx)
        test_corr_signs, test_corr_features = corrupt_last_layer_route(
            ref_test.last_signs[ref_test_subset],
            ref_test.last_magnitudes[ref_test_subset].astype(np.float32),
            corruption=corruption,
            seed=args.seed + 200 + idx,
        )
        purity = local_purity_stats(
            corrupted_signs,
            train_labels,
            k=args.knn_k,
            seed=args.seed,
            cap=0,
            subset_name=f"exp3_corr_{CURRENT_DATASET}_{idx}",
            chunk_size=args.knn_chunk_size,
        )
        retrained = fit_frozen_readout(
            corrupted_features,
            train_labels,
            test_corr_features,
            test_labels,
            epochs=args.readout_epochs,
            lr=args.readout_lr,
            weight_decay=args.readout_weight_decay,
            batch_size=args.readout_batch_size,
            seed=args.seed + idx,
            init_weight=ref_weight,
            init_bias=ref_bias,
        )
        intervention_c.append(
            {
                "corruption": float(corruption),
                "purity_knn_accuracy": float(purity["knn_accuracy"]),
                "purity_fraction": float(purity["purity_fraction"]),
                "hessian_trace": float(retrained["hessian_trace"]),
                "train_acc": float(retrained["train_acc"]),
                "test_acc": float(retrained["test_acc"]) if retrained["test_acc"] is not None else float("nan"),
                "mean_feature_norm": float(np.mean(np.sum(corrupted_features * corrupted_features, axis=1))),
                "mean_test_hamming": float(np.mean(test_corr_signs != ref_test.last_signs[ref_test_subset])),
            }
        )

    return {
        "meta": {
            "reference_config": config_key(*reference),
            "bad_config": config_key(*bad_config),
            "dataset": CURRENT_DATASET,
            "mode": "onthefly_multi_gpu",
            "model_source": "reference and bad configs are retrained independently in the exp3 worker; no checkpoints are saved in on-the-fly mode, so these models are not guaranteed identical to the exp1/exp2/exp4/exp5 models",
            "readout_epochs": int(args.readout_epochs),
            "readout_lr": float(args.readout_lr),
            "intervention_cap": int(args.intervention_cap),
            "code_space": "last-layer sign code / last hidden features",
            "intervention_a_design": "controlled label corruption with readout retraining",
        },
        "baseline": {
            "purity_knn_accuracy": float(baseline_purity["knn_accuracy"]),
            "purity_fraction": float(baseline_purity["purity_fraction"]),
            "hessian_trace": float(baseline_trace),
        },
        "intervention_a_label_corruption": intervention_a,
        "intervention_b_retrain_bad_readout": {
            "bad_config": config_key(*bad_config),
            "purity_knn_accuracy": float(bad_purity["knn_accuracy"]),
            "baseline_hessian_trace": float(bad_baseline_trace),
            "retrained_hessian_trace": float(intervention_b["hessian_trace"]),
            "baseline_test_acc": float(np.mean(bad_test.logits[bad_test_subset].argmax(axis=1) == bad_test_labels)),
            "retrained_test_acc": float(intervention_b["test_acc"]) if intervention_b["test_acc"] is not None else float("nan"),
        },
        "intervention_c_progressive_corruption": intervention_c,
    }


def merge_shards(args: argparse.Namespace, configs: Sequence[tuple[int, int]]) -> None:
    ensure_dirs()
    stages = parse_stage_list(args.stages)
    training = load_all_shards("training")
    training["meta"] = {
        "dataset": CURRENT_DATASET,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "mode": "onthefly_multi_gpu",
    }
    save_json(RESULTS_DIR / "training.json", training)

    if "exp1" in stages:
        exp1 = load_all_shards("exp1")
        exp1["meta"] = {
            "dataset": CURRENT_DATASET,
            "knn_k": args.knn_k,
            "knn_train_cap": args.knn_cap,
            "knn_test_cap": args.test_knn_cap,
            "mode": "onthefly_multi_gpu",
        }
        depth_ratio_summary: dict[int, list[float]] = {}
        for depth, width in configs:
            key = config_key(depth, width)
            record = exp1.get(key)
            if isinstance(record, dict) and "mean_ratio" in record:
                depth_ratio_summary.setdefault(depth, []).append(float(record["mean_ratio"]))
        if depth_ratio_summary:
            depth_values = np.asarray(sorted(depth_ratio_summary), dtype=np.float64)
            mean_ratios = np.asarray([np.mean(depth_ratio_summary[int(depth)]) for depth in depth_values], dtype=np.float64)
            corr = np.corrcoef(depth_values, mean_ratios)[0, 1] if depth_values.shape[0] >= 2 else float("nan")
            exp1["summary"] = {
                "per_depth_mean_ratio": {f"L{int(depth)}": float(np.mean(depth_ratio_summary[int(depth)])) for depth in depth_values},
                "depth_vs_ratio_corr": float(corr),
            }
        save_json(RESULTS_DIR / "exp1_local_vs_global.json", exp1)
        plot_heatmap_from_results(exp1, "mean_ratio", "Experiment 1: local/global residual ratio", PLOTS_DIR / "exp1_ratio_heatmap.png")

    if "exp2" in stages:
        exp2 = load_all_shards("exp2")
        exp2["meta"] = {
            "dataset": CURRENT_DATASET,
            "pair_samples": args.pair_samples,
            "bins": args.coherence_bins,
            "train_cap": args.coherence_cap,
            "small_r_neighbor_k": args.coherence_neighbor_k,
            "small_r_anchor_cap": args.coherence_neighbor_cap,
            "mode": "onthefly_multi_gpu",
        }
        save_json(RESULTS_DIR / "exp2_coherence.json", exp2)
        exp2_slope = {}
        for depth, width in configs:
            key = config_key(depth, width)
            record = exp2.get(key)
            if isinstance(record, dict) and "all" in record:
                exp2_slope[key] = {"depth": depth, "width": width, "slope_linear": float(record["all"]["slope_linear"])}
        plot_heatmap_from_results(exp2_slope, "slope_linear", "Experiment 2: coherence slope", PLOTS_DIR / "exp2_slope_heatmap.png")

    if "exp4" in stages:
        exp4 = load_all_shards("exp4")
        exp4["meta"] = {
            "dataset": CURRENT_DATASET,
            "delta": args.delta,
            "bound_cap": args.bound_cap,
            "mode": "onthefly_multi_gpu",
        }
        bound_values = []
        test_errors = []
        for depth, width in configs:
            key = config_key(depth, width)
            record = exp4.get(key)
            if isinstance(record, dict) and np.isfinite(float(record.get("heuristic_bound", float("nan")))) and np.isfinite(float(record.get("test_error", float("nan")))):
                bound_values.append(float(record["heuristic_bound"]))
                test_errors.append(float(record["test_error"]))
        if bound_values:
            b_arr = np.asarray(bound_values, dtype=np.float64)
            t_arr = np.asarray(test_errors, dtype=np.float64)
            coeffs = np.polyfit(b_arr, t_arr, deg=1) if b_arr.size >= 2 else np.array([0.0, 0.0])
            line = np.polyval(coeffs, b_arr)
            r2 = float(r2_score(t_arr, line)) if b_arr.size >= 2 else float("nan")
            exp4["summary"] = {
                "non_vacuous_fraction": float(
                    np.mean(
                        [
                            bool(exp4[config_key(d, w)].get("non_vacuous", False))
                            for d, w in configs
                            if isinstance(exp4.get(config_key(d, w)), dict)
                        ]
                    )
                ),
                "route_c_non_vacuous_fraction": float(
                    np.mean(
                        [
                            bool(exp4[config_key(d, w)].get("route_c_non_vacuous", False))
                            for d, w in configs
                            if isinstance(exp4.get(config_key(d, w)), dict)
                        ]
                    )
                ),
                "mean_heuristic_bound": float(np.mean(b_arr)),
                "mean_test_error": float(np.mean(t_arr)),
                "linear_fit_r2": r2,
            }
        save_json(RESULTS_DIR / "exp4_bound.json", exp4)
        plot_heatmap_from_results(exp4, "heuristic_bound", "Experiment 4: heuristic bound", PLOTS_DIR / "exp4_bound_heatmap.png")

    if "exp5" in stages:
        exp5 = load_all_shards("exp5")
        exp5["meta"] = {
            "dataset": CURRENT_DATASET,
            "purity_threshold": args.purity_threshold,
            "magnitude_drop_threshold": args.drop_threshold,
            "phase_cap": args.phase_cap,
            "mode": "onthefly_multi_gpu",
        }
        per_depth_summary = {}
        grouped: dict[int, list[dict[str, Any]]] = {}
        for depth, width in configs:
            key = config_key(depth, width)
            record = exp5.get(key)
            if isinstance(record, dict):
                grouped.setdefault(depth, []).append(record)
        for depth, rows in grouped.items():
            rows = sorted(rows, key=lambda row: row["width"])
            row_widths = [int(row["width"]) for row in rows]
            purities = [float(row["purity_knn_accuracy"]) for row in rows]
            drops = [float(row["magnitude_drop"]) for row in rows]
            per_depth_summary[f"L{depth}"] = {
                "purity_transition_width": find_transition_width(row_widths, purities, args.purity_threshold, direction="up"),
                "drop_transition_width": find_transition_width(row_widths, drops, args.drop_threshold, direction="down"),
            }
        exp5["phase_transition_summary"] = per_depth_summary
        save_json(RESULTS_DIR / "exp5_phase_transition.json", exp5)
        plot_heatmap_from_results(exp5, "purity_knn_accuracy", "Experiment 5: purity kNN accuracy", PLOTS_DIR / "exp5_purity_heatmap.png")

    save_compact_results_summary(args, configs)


def launch_workers(args: argparse.Namespace, configs: Sequence[tuple[int, int]]) -> None:
    ensure_dirs()
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    if not gpus:
        raise ValueError("No GPUs provided.")
    shards = shard_configs(configs, len(gpus), args.epochs)
    script_path = str(Path(__file__).resolve())
    print(f"[onthefly] dataset={args.dataset} gpus={gpus} configs={', '.join(config_key(d, w) for d, w in configs)}", flush=True)

    procs: list[tuple[subprocess.Popen[str], str, Path]] = []
    for gpu_id, shard in zip(gpus, shards, strict=True):
        if not shard:
            continue
        log_path = LOG_DIR / f"worker_gpu{gpu_id}.log"
        cmd = [
            args.python,
            "-u",
            script_path,
            "--worker",
            "--dataset",
            args.dataset,
            "--stages",
            args.stages,
            "--configs",
            format_config_csv(shard),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--lr",
            str(args.lr),
            "--weight-decay",
            str(args.weight_decay),
            "--seed",
            str(args.seed),
            "--knn-k",
            str(args.knn_k),
            "--knn-cap",
            str(args.knn_cap),
            "--test-knn-cap",
            str(args.test_knn_cap),
            "--knn-chunk-size",
            str(args.knn_chunk_size),
            "--matrix-chunk-size",
            str(args.matrix_chunk_size),
            "--pair-samples",
            str(args.pair_samples),
            "--coherence-bins",
            str(args.coherence_bins),
            "--coherence-cap",
            str(args.coherence_cap),
            "--coherence-neighbor-k",
            str(args.coherence_neighbor_k),
            "--coherence-neighbor-cap",
            str(args.coherence_neighbor_cap),
            "--bound-cap",
            str(args.bound_cap),
            "--delta",
            str(args.delta),
            "--phase-cap",
            str(args.phase_cap),
            "--purity-threshold",
            str(args.purity_threshold),
            "--drop-threshold",
            str(args.drop_threshold),
        ]
        if args.train_data_cap:
            cmd.extend(["--train-data-cap", str(args.train_data_cap)])
        if args.test_data_cap:
            cmd.extend(["--test-data-cap", str(args.test_data_cap)])
        if args.force:
            cmd.append("--force")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        print(f"[onthefly] gpu={gpu_id} configs={', '.join(config_key(d, w) for d, w in shard)} log={log_path}", flush=True)
        if args.dry_run:
            continue
        log_handle = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR, env=env, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
        procs.append((proc, gpu_id, log_path))

    if args.dry_run:
        return

    failures: list[tuple[str, int, Path]] = []
    for proc, gpu_id, log_path in procs:
        code = proc.wait()
        if code != 0:
            failures.append((gpu_id, code, log_path))
    if failures:
        detail = "; ".join(f"gpu={gpu_id} code={code} log={log_path}" for gpu_id, code, log_path in failures)
        raise RuntimeError(f"Worker failures: {detail}")


def launch_exp3_worker(args: argparse.Namespace) -> None:
    if args.skip_exp3:
        return
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    if not gpus:
        return
    gpu_id = gpus[0]
    log_path = LOG_DIR / f"worker_gpu{gpu_id}_exp3.log"
    script_path = str(Path(__file__).resolve())
    cmd = [
        args.python,
        "-u",
        script_path,
        "--worker-exp3",
        "--dataset",
        args.dataset,
        "--depths",
        args.depths,
        "--widths",
        args.widths,
        "--reference-config",
        args.reference_config,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
        "--knn-k",
        str(args.knn_k),
        "--test-knn-cap",
        str(args.test_knn_cap),
        "--knn-chunk-size",
        str(args.knn_chunk_size),
        "--intervention-cap",
        str(args.intervention_cap),
        "--readout-epochs",
        str(args.readout_epochs),
        "--readout-lr",
        str(args.readout_lr),
        "--readout-weight-decay",
        str(args.readout_weight_decay),
        "--readout-batch-size",
        str(args.readout_batch_size),
        "--corruption-levels",
        args.corruption_levels,
        "--label-corruption-levels",
        args.label_corruption_levels,
        "--bad-model-min-accuracy",
        str(args.bad_model_min_accuracy),
    ]
    if args.bad_config:
        cmd.extend(["--bad-config", args.bad_config])
    if args.train_data_cap:
        cmd.extend(["--train-data-cap", str(args.train_data_cap)])
    if args.test_data_cap:
        cmd.extend(["--test-data-cap", str(args.test_data_cap)])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print(f"[onthefly-exp3] gpu={gpu_id} log={log_path}", flush=True)
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR, env=env, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"exp3 worker failed on gpu={gpu_id}; log={log_path}")


def plot_heatmap_from_results(records: dict[str, Any], field: str, title: str, path: Path) -> None:
    rows: list[tuple[int, int, float]] = []
    depths = sorted(
        {
            int(record["depth"])
            for record in records.values()
            if isinstance(record, dict) and "depth" in record and field in record and np.isfinite(record[field])
        }
    )
    widths = sorted(
        {
            int(record["width"])
            for record in records.values()
            if isinstance(record, dict) and "width" in record and field in record and np.isfinite(record[field])
        }
    )
    if not depths or not widths:
        return
    depth_to_row = {depth: idx for idx, depth in enumerate(depths)}
    width_to_col = {width: idx for idx, width in enumerate(widths)}
    grid = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for record in records.values():
        if not isinstance(record, dict) or field not in record or "depth" not in record or "width" not in record:
            continue
        value = float(record[field])
        if not np.isfinite(value):
            continue
        grid[depth_to_row[int(record["depth"])], width_to_col[int(record["width"])]] = value
    plt.figure(figsize=(10, 6))
    im = plt.imshow(grid, aspect="auto", cmap="viridis")
    plt.xticks(np.arange(len(widths)), widths)
    plt.yticks(np.arange(len(depths)), depths)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i, j]):
                plt.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    plt.xlabel("Width")
    plt.ylabel("Depth")
    plt.title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_scatter_from_results(
    records: dict[str, Any],
    x_field: str,
    y_field: str,
    title: str,
    path: Path,
    xlabel: str,
    ylabel: str,
) -> None:
    xs = []
    ys = []
    for record in records.values():
        if not isinstance(record, dict):
            continue
        if x_field not in record or y_field not in record:
            continue
        x = float(record[x_field])
        y = float(record[y_field])
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    if not xs:
        return
    plt.figure(figsize=(8, 6))
    plt.scatter(xs, ys, s=80, edgecolors="black", linewidths=0.4)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build_compact_results_summary(args: argparse.Namespace, configs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    training = load_json(RESULTS_DIR / "training.json", default={})
    exp1 = load_json(RESULTS_DIR / "exp1_local_vs_global.json", default={})
    exp2 = load_json(RESULTS_DIR / "exp2_coherence.json", default={})
    exp4 = load_json(RESULTS_DIR / "exp4_bound.json", default={})
    exp5 = load_json(RESULTS_DIR / "exp5_phase_transition.json", default={})
    exp3 = load_json(RESULTS_DIR / "exp3_purity_flatness.json", default={})

    summary: dict[str, Any] = {
        "meta": {
            "dataset": CURRENT_DATASET,
            "mode": "compact_summary",
            "stages": parse_stage_list(args.stages),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
        },
        "configs": {},
    }

    for depth, width in configs:
        key = config_key(depth, width)
        training_record = training.get(key, {})
        exp1_record = exp1.get(key, {})
        exp2_record = exp2.get(key, {})
        exp4_record = exp4.get(key, {})
        exp5_record = exp5.get(key, {})

        config_summary: dict[str, Any] = {
            "depth": depth,
            "width": width,
        }

        if isinstance(training_record, dict):
            config_summary["train"] = {
                "best_epoch": training_record.get("best_epoch"),
                "best_test_acc": training_record.get("best_test_acc"),
                "final_train_acc": training_record.get("final_train_acc"),
                "final_test_acc": training_record.get("final_test_acc"),
                "parameter_count": training_record.get("parameter_count"),
            }
        if isinstance(exp1_record, dict):
            config_summary["exp1"] = {
                "mean_ratio": exp1_record.get("mean_ratio"),
                "mean_global_residual": exp1_record.get("mean_global_residual"),
                "mean_local_residual": exp1_record.get("mean_local_residual"),
                "mean_agreement_residual": exp1_record.get("mean_agreement_residual"),
                "mean_flip_residual": exp1_record.get("mean_flip_residual"),
                "gate_knn_accuracy": exp1_record.get("gate_knn_accuracy"),
                "coverage_rate": exp1_record.get("coverage_rate"),
                "nearest_neighbor_hamming": exp1_record.get("nearest_neighbor_hamming"),
            }
        if isinstance(exp2_record, dict) and isinstance(exp2_record.get("all"), dict):
            config_summary["exp2"] = {
                "coherence_slope_all": exp2_record["all"].get("slope_linear"),
                "coherence_r2_all": exp2_record["all"].get("linear_r2"),
                "coherence_slope_same": exp2_record.get("same", {}).get("slope_linear"),
                "coherence_slope_cross": exp2_record.get("cross", {}).get("slope_linear"),
                "same_cross_slope_gap": (
                    None
                    if exp2_record.get("same", {}).get("slope_linear") is None or exp2_record.get("cross", {}).get("slope_linear") is None
                    else float(exp2_record["cross"]["slope_linear"] - exp2_record["same"]["slope_linear"])
                ),
            }
        if isinstance(exp4_record, dict):
            config_summary["exp4"] = {
                "heuristic_bound": exp4_record.get("heuristic_bound"),
                "route_c_uniform_bound": exp4_record.get("route_c_uniform_bound"),
                "test_error": exp4_record.get("test_error"),
                "gate_knn_test_error": exp4_record.get("gate_knn_test_error"),
                "hessian_trace": exp4_record.get("hessian_trace"),
                "non_vacuous": exp4_record.get("non_vacuous"),
                "route_c_non_vacuous": exp4_record.get("route_c_non_vacuous"),
            }
        if isinstance(exp5_record, dict):
            config_summary["exp5"] = {
                "purity_knn_accuracy": exp5_record.get("purity_knn_accuracy"),
                "magnitude_drop": exp5_record.get("magnitude_drop"),
                "occupied_cells": exp5_record.get("occupied_cells"),
                "model_accuracy": exp5_record.get("model_accuracy"),
                "replaced_accuracy": exp5_record.get("replaced_accuracy"),
            }

        summary["configs"][key] = config_summary

    if isinstance(exp3, dict) and exp3:
        summary["exp3"] = {
            "meta": exp3.get("meta", {}),
            "baseline": exp3.get("baseline", {}),
            "intervention_b_retrain_bad_readout": exp3.get("intervention_b_retrain_bad_readout", {}),
            "intervention_a_label_corruption": [
                {
                    "label_corruption_rate": point.get("label_corruption_rate"),
                    "purity_knn_accuracy": point.get("purity_knn_accuracy"),
                    "retrained_hessian_trace": point.get("retrained_hessian_trace"),
                    "retrained_test_acc": point.get("retrained_test_acc"),
                }
                for point in exp3.get("intervention_a_label_corruption", [])
                if isinstance(point, dict)
            ],
            "intervention_c_progressive_corruption": [
                {
                    "corruption": point.get("corruption"),
                    "purity_knn_accuracy": point.get("purity_knn_accuracy"),
                    "hessian_trace": point.get("hessian_trace"),
                    "test_acc": point.get("test_acc"),
                }
                for point in exp3.get("intervention_c_progressive_corruption", [])
                if isinstance(point, dict)
            ],
        }

    return summary


def save_compact_results_summary(args: argparse.Namespace, configs: Sequence[tuple[int, int]]) -> None:
    save_json(RESULTS_DIR / "compact_results_summary.json", build_compact_results_summary(args, configs))


def summarize_phase_transition_datasets(datasets_run: Sequence[str]) -> None:
    summary: dict[str, Any] = {"datasets": {}, "comparison": {}}
    for dataset_name in datasets_run:
        results_path = BASE_ARTIFACT_DIR / dataset_name / "results" / "exp5_phase_transition.json"
        if not results_path.exists():
            continue
        payload = load_json(results_path, default={})
        transition = payload.get("phase_transition_summary", {})
        if not isinstance(transition, dict):
            continue
        spec = DATASET_SPECS[dataset_name]
        train_set = spec["train_ctor"](
            root=str(BASE_ARTIFACT_DIR / dataset_name / "data"),
            download=True,
            transform=spec["transform"],
            **spec["train_kwargs"],
        )
        n_train = int(len(train_set))
        summary["datasets"][dataset_name] = {
            "n_train": n_train,
            "log2_n_train": float(math.log2(max(n_train, 1))),
            "phase_transition_summary": transition,
        }

    for dataset_name, record in summary["datasets"].items():
        for depth_key, depth_summary in record["phase_transition_summary"].items():
            item = summary["comparison"].setdefault(depth_key, [])
            item.append(
                {
                    "dataset": dataset_name,
                    "log2_n_train": record["log2_n_train"],
                    "purity_transition_width": depth_summary.get("purity_transition_width"),
                    "drop_transition_width": depth_summary.get("drop_transition_width"),
                }
            )
    output_path = BASE_ARTIFACT_DIR / "phase_transition_cross_dataset.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(output_path, summary)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ReLU sign-code experiments for the local purity theory.")
    parser.add_argument("--stages", type=str, default="exp1,exp2,exp4,exp5")
    parser.add_argument("--dataset", type=str, default="svhn", choices=sorted(DATASET_SPECS))
    parser.add_argument("--phase-datasets", type=str, default="mnist,svhn,cifar100")
    parser.add_argument("--gpus", type=str, default="0,1,2")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-exp3", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-exp3", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--configs", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--depths", type=str, default=",".join(str(v) for v in DEFAULT_DEPTHS))
    parser.add_argument("--widths", type=str, default=",".join(str(v) for v in DEFAULT_WIDTHS))
    parser.add_argument("--phase-widths", type=str, default=",".join(str(v) for v in DEFAULT_FINE_WIDTHS))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--train-data-cap", type=int, default=0)
    parser.add_argument("--test-data-cap", type=int, default=0)

    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--knn-cap", type=int, default=12000)
    parser.add_argument("--test-knn-cap", type=int, default=8000)
    parser.add_argument("--knn-chunk-size", type=int, default=128)
    parser.add_argument("--matrix-chunk-size", type=int, default=1024)

    parser.add_argument("--pair-samples", type=int, default=10000)
    parser.add_argument("--coherence-bins", type=int, default=16)
    parser.add_argument("--coherence-cap", type=int, default=12000)
    parser.add_argument("--coherence-neighbor-k", type=int, default=32)
    parser.add_argument("--coherence-neighbor-cap", type=int, default=2048)

    parser.add_argument("--reference-config", type=str, default="L6_D1024")
    parser.add_argument("--bad-config", type=str, default="")
    parser.add_argument("--bad-model-min-accuracy", type=float, default=0.5)
    parser.add_argument("--intervention-cap", type=int, default=12000)
    parser.add_argument("--readout-epochs", type=int, default=15)
    parser.add_argument("--readout-lr", type=float, default=2.0e-3)
    parser.add_argument("--readout-weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--readout-batch-size", type=int, default=2048)
    parser.add_argument("--corruption-levels", type=str, default="0.0,0.02,0.05,0.1,0.2,0.35,0.5")
    parser.add_argument("--label-corruption-levels", type=str, default="0.0,0.05,0.1,0.2,0.4")

    parser.add_argument("--bound-cap", type=int, default=12000)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--phase-cap", type=int, default=12000)
    parser.add_argument("--purity-threshold", type=float, default=0.5)
    parser.add_argument("--drop-threshold", type=float, default=0.1)
    return parser


def run_for_dataset(dataset_name: str, args: argparse.Namespace, stages: Sequence[str], depths: Sequence[int], widths: Sequence[int], phase_widths: Sequence[int]) -> None:
    set_dataset_context(dataset_name)
    ensure_dirs()
    base_configs = [(depth, width) for depth in depths for width in widths]
    phase_configs = [(depth, width) for depth in depths for width in phase_widths]

    set_seed(args.seed)
    device = get_device()
    print(f"[setup] dataset={dataset_name} device={device} stages={','.join(stages)}", flush=True)

    train_dataset, test_dataset = get_datasets(dataset_name, args.train_data_cap, args.test_data_cap, args.seed)
    train_loader = make_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = make_loader(train_dataset, batch_size=args.eval_batch_size, shuffle=False)
    test_loader = make_loader(test_dataset, batch_size=args.eval_batch_size, shuffle=False)

    for stage in stages:
        if stage == "train":
            run_train_stage(base_configs, train_loader, train_eval_loader, test_loader, args, device)
        elif stage == "extract":
            target_configs = sorted(set(base_configs + (phase_configs if "exp5" in stages else [])), key=lambda item: (item[0], item[1]))
            run_extract_stage(target_configs, train_loader, train_eval_loader, test_loader, args, device)
        elif stage in {"exp1", "exp2", "exp3", "exp4", "exp5"}:
            stage_configs = phase_configs if stage == "exp5" else base_configs
            for depth, width in stage_configs:
                ensure_cached_config(depth, width, train_loader, train_eval_loader, test_loader, args, device)
            if stage == "exp1":
                run_experiment1(base_configs, args)
            elif stage == "exp2":
                run_experiment2(base_configs, args)
            elif stage == "exp3":
                run_experiment3(base_configs, args)
            elif stage == "exp4":
                run_experiment4(base_configs, args)
            elif stage == "exp5":
                run_experiment5(phase_configs, train_dataset, test_dataset, args, device)
        else:
            raise ValueError(f"Unknown stage '{stage}'")

    save_compact_results_summary(args, sorted(set(base_configs + phase_configs), key=lambda item: (item[0], item[1])))


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.worker:
        worker_main(args)
        return
    if args.worker_exp3:
        worker_exp3_main(args)
        return

    stages = parse_stage_list(args.stages)
    depths = parse_int_list(args.depths, DEFAULT_DEPTHS)
    widths = parse_int_list(args.widths, DEFAULT_WIDTHS)
    phase_widths = parse_int_list(args.phase_widths, DEFAULT_FINE_WIDTHS)
    valid_stages = {"exp1", "exp2", "exp3", "exp4", "exp5"}
    unknown_stages = [stage for stage in stages if stage not in valid_stages]
    if unknown_stages:
        raise ValueError(f"Unsupported stages for on-the-fly multi-GPU mode: {','.join(unknown_stages)}")

    primary_dataset = args.dataset
    datasets_to_run = [args.dataset]
    multi_dataset_phase = "exp5" in stages and stages == ["exp5"]
    if multi_dataset_phase:
        datasets_to_run = [token.strip() for token in args.phase_datasets.split(",") if token.strip()]

    for dataset_name in datasets_to_run:
        args.dataset = dataset_name
        set_dataset_context(dataset_name)
        ensure_dirs()
        configs = [(depth, width) for depth in depths for width in widths]
        if multi_dataset_phase:
            configs = [(depth, width) for depth in depths for width in phase_widths]
        worker_stages = [stage for stage in stages if stage != "exp3"]
        worker_args = argparse.Namespace(**vars(args))
        worker_args.stages = ",".join(worker_stages)
        if worker_stages:
            launch_workers(worker_args, configs)
            merge_shards(worker_args, configs)
        if dataset_name == primary_dataset and "exp3" in stages:
            launch_exp3_worker(args)

    if multi_dataset_phase and len(datasets_to_run) > 1:
        summarize_phase_transition_datasets(datasets_to_run)


if __name__ == "__main__":
    main()
