from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from metrics import (
    MetricConfig,
    MetricState,
    build_fixed_subset_loader,
    build_sharpness_loader,
    compute_all_metrics,
)
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CONFIG_PATH = Path(__file__).with_name("train_reg.yaml")


class FFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.activation = resolve_activation_name(activation)
        self.num_classes = num_classes

        layers: List[nn.Linear] = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            init_hidden_layer(layer, self.activation)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            dim = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)

        self.output_layer = nn.Linear(dim, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = apply_activation(layer(x), self.activation)
        return self.output_layer(x)

    def forward_with_hidden_states(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        x = x.view(x.size(0), -1)
        preactivations: List[torch.Tensor] = []
        hidden_states: List[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            preactivations.append(z)
            x = apply_activation(z, self.activation)
            hidden_states.append(x)
        return self.output_layer(x), preactivations, hidden_states

    def forward_with_preactivations(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        logits, preactivations, _ = self.forward_with_hidden_states(x)
        return logits, preactivations


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {path}")
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FFNN regression/classification models from YAML config.")
    parser.add_argument("config_path", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--activation", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def parse_hidden_dim_values(raw_hidden_dim: Any) -> list[int]:
    if isinstance(raw_hidden_dim, int):
        values = [raw_hidden_dim]
    elif isinstance(raw_hidden_dim, str):
        parts = [part.strip() for part in raw_hidden_dim.split(",") if part.strip()]
        if not parts:
            raise ValueError("hidden_dim must not be empty")
        values = [int(part) for part in parts]
    elif isinstance(raw_hidden_dim, list):
        if not raw_hidden_dim:
            raise ValueError("hidden_dim list must not be empty")
        values = [int(item) for item in raw_hidden_dim]
    else:
        raise ValueError("hidden_dim must be an int, a comma-separated string, or a list of ints")

    deduped: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value <= 0:
            raise ValueError("hidden_dim values must be positive")
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def resolve_activation_name(activation: str) -> str:
    name = activation.strip().lower()
    if name not in {"relu", "silu", "swish", "gelu", "tanh", "gaussian"}:
        raise ValueError(
            f"Unsupported activation '{activation}'. Expected one of: relu, silu, swish, gelu, tanh, gaussian"
        )
    return name


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
        return
    if activation == "gaussian":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
        return
    if activation == "gelu":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
        return
    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")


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


def build_transforms(dataset: str) -> tuple[transforms.Compose, transforms.Compose, int]:
    if dataset == "mnist":
        tensor = transforms.ToTensor()
        return tensor, tensor, 28 * 28
    tensor = transforms.ToTensor()
    return tensor, tensor, 3 * 32 * 32


def build_datasets(config: dict[str, Any]):
    dataset_name = str(config["dataset"]).lower()
    train_tf, test_tf, input_dim = build_transforms(dataset_name)
    root = str(config["data_root"])
    if dataset_name == "mnist":
        train_ds = datasets.MNIST(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=root, train=False, transform=test_tf, download=True)
    else:
        train_ds = datasets.SVHN(root=root, split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=root, split="test", transform=test_tf, download=True)
    return train_ds, test_ds, input_dim


def build_dataset_indices(dataset) -> list[int]:
    return list(range(len(dataset)))


def build_fixed_subset_indices(total_size: int, subset_size: int, seed: int) -> list[int]:
    if subset_size <= 0 or subset_size >= total_size:
        return list(range(total_size))
    rng = np.random.default_rng(seed)
    return sorted(int(index) for index in rng.choice(total_size, size=subset_size, replace=False))


def build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


def parse_reg10_layers(spec: str, depth: int) -> List[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(depth))
    if spec == "last":
        return [depth - 1]
    layers: List[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        idx = int(token) - 1
        if idx < 0 or idx >= depth:
            raise ValueError(f"Invalid reg10 layer id '{token}' for depth={depth}")
        layers.append(idx)
    if not layers:
        raise ValueError("reg10-layers resolved to empty set")
    return sorted(set(layers))


def compute_reg10_loss(
    preacts_by_layer: Sequence[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: Sequence[int],
    tau: float,
    eps: float,
) -> torch.Tensor:
    gate_parts = [torch.sigmoid(preacts_by_layer[idx] / max(tau, 1e-8)) for idx in layer_indices]
    gates = torch.cat(gate_parts, dim=1)
    gates = gates / (gates.norm(dim=1, keepdim=True) + eps)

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


def compute_reg10_cont_loss(
    hidden_states_by_layer: Sequence[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: Sequence[int],
    eps: float,
) -> torch.Tensor:
    reps = torch.cat([hidden_states_by_layer[idx] for idx in layer_indices], dim=1)
    reps = reps / (reps.norm(dim=1, keepdim=True) + eps)

    total = reps.new_tensor(0.0)
    pair_count = 0
    for cls in torch.unique(labels):
        indices = torch.where(labels == cls)[0]
        n = int(indices.numel())
        if n <= 1:
            continue
        cls_reps = reps[indices]
        sim_sq = (cls_reps @ cls_reps.T).square()
        total = total + (sim_sq.sum() - torch.diagonal(sim_sq).sum())
        pair_count += n * (n - 1)
    if pair_count == 0:
        return reps.new_tensor(0.0)
    return total / float(pair_count)


def compute_reg10_strength(epoch: int, config: dict[str, Any], use_reg10: bool) -> float:
    if not use_reg10:
        return 0.0
    start_epoch = int(config["reg10_ramp_start_epoch"])
    ramp_epochs = int(config["reg10_ramp_epochs"])
    if epoch <= start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return float(config["reg10_weight"])
    ramp_progress = float(epoch - start_epoch) / float(ramp_epochs)
    ramp = min(1.0, max(0.0, ramp_progress))
    return float(config["reg10_weight"]) * ramp


def resolve_reg10_mode(config: dict[str, Any]) -> str:
    use_gate_reg10 = bool(config.get("reg10", False))
    use_cont_reg10 = bool(config.get("reg10_cont", False))
    if use_gate_reg10 and use_cont_reg10:
        raise ValueError("Set at most one of 'reg10' and 'reg10_cont' to true")
    if use_cont_reg10:
        return "reg10_cont"
    if use_gate_reg10:
        return "reg10"
    return "none"


@torch.inference_mode()
def collect_last_hidden_features(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    feature_batches: list[torch.Tensor] = []
    sign_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, _, hidden_states = model.forward_with_hidden_states(x)
        del logits
        last_hidden = hidden_states[-1].detach().to(torch.float32)
        feature_batches.append(last_hidden.cpu())
        sign_batches.append(torch.where(last_hidden > 0, 1, -1).to(torch.int8).cpu())
        label_batches.append(y.detach().cpu().long())
    return (
        torch.cat(feature_batches, dim=0),
        torch.cat(sign_batches, dim=0),
        torch.cat(label_batches, dim=0),
    )


def majority_vote(topk_labels: torch.Tensor, *, num_classes: int) -> torch.Tensor:
    votes = F.one_hot(topk_labels, num_classes=num_classes).sum(dim=1)
    return votes.argmax(dim=1)


@torch.inference_mode()
def compute_last_hidden_continuous_knn_accuracy(
    model: FFNN,
    bank_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    *,
    k: int,
    train_block_size: int,
    query_chunk_size: int,
) -> float | None:
    bank_features, _, bank_labels = collect_last_hidden_features(model, bank_loader, device)
    query_features, _, query_labels = collect_last_hidden_features(model, query_loader, device)
    num_bank_examples = int(bank_features.size(0))
    num_query_examples = int(query_features.size(0))
    if num_bank_examples <= 0 or num_query_examples <= 0:
        return None

    k_eff = min(int(k), num_bank_examples)
    if k_eff <= 0:
        return None

    mean = bank_features.mean(dim=0, keepdim=True)
    std = bank_features.std(dim=0, keepdim=True).clamp_min(1.0e-8)
    bank_features = (bank_features - mean) / std
    query_features = (query_features - mean) / std

    device_bank_features = bank_features.to(device, non_blocking=True)
    device_bank_labels = bank_labels.to(device, non_blocking=True)
    device_query_features = query_features.to(device, non_blocking=True)
    device_query_labels = query_labels.to(device, non_blocking=True)
    total_correct = 0

    for query_start in range(0, num_query_examples, max(int(query_chunk_size), 1)):
        query_end = min(query_start + max(int(query_chunk_size), 1), num_query_examples)
        query = device_query_features[query_start:query_end]
        query_labels_chunk = device_query_labels[query_start:query_end]
        query_size = int(query.size(0))

        best_dists = torch.full((query_size, k_eff), float("inf"), device=device)
        best_labels = torch.zeros((query_size, k_eff), dtype=torch.long, device=device)

        for train_start in range(0, num_bank_examples, max(int(train_block_size), 1)):
            train_end = min(train_start + max(int(train_block_size), 1), num_bank_examples)
            train_block = device_bank_features[train_start:train_end]
            block_labels = device_bank_labels[train_start:train_end]

            dists = torch.cdist(query, train_block, p=2)
            block_k = min(k_eff, int(train_block.size(0)))
            block_dists, block_indices = dists.topk(block_k, largest=False, dim=1)
            candidate_labels = block_labels.index_select(0, block_indices.reshape(-1)).reshape(query_size, block_k)

            combined_dists = torch.cat([best_dists, block_dists], dim=1)
            combined_labels = torch.cat([best_labels, candidate_labels], dim=1)
            best_dists, best_indices = combined_dists.topk(k_eff, largest=False, dim=1)
            best_labels = combined_labels.gather(1, best_indices)

        predictions = majority_vote(best_labels, num_classes=model.num_classes)
        total_correct += int((predictions == query_labels_chunk).sum().item())

    return total_correct / float(num_query_examples)


@torch.inference_mode()
def compute_last_hidden_sign_knn_accuracy(
    model: FFNN,
    bank_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    *,
    k: int,
    train_block_size: int,
    query_chunk_size: int,
) -> float | None:
    _, bank_sign_features, bank_labels = collect_last_hidden_features(model, bank_loader, device)
    _, query_sign_features, query_labels = collect_last_hidden_features(model, query_loader, device)
    num_bank_examples = int(bank_sign_features.size(0))
    num_query_examples = int(query_sign_features.size(0))
    if num_bank_examples <= 0 or num_query_examples <= 0:
        return None

    k_eff = min(int(k), num_bank_examples)
    if k_eff <= 0:
        return None

    use_int8_matmul = (
        device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and bank_sign_features.ndim == 2
        and int(bank_sign_features.size(1)) % 16 == 0
    )
    feature_dtype = torch.int8 if use_int8_matmul else torch.float32

    device_bank_features = bank_sign_features.to(device=device, dtype=feature_dtype, non_blocking=True)
    device_bank_labels = bank_labels.to(device=device, dtype=torch.long, non_blocking=True)
    device_query_features = query_sign_features.to(device=device, dtype=feature_dtype, non_blocking=True)
    device_query_labels = query_labels.to(device=device, dtype=torch.long, non_blocking=True)
    total_correct = 0

    for query_start in range(0, num_query_examples, max(int(query_chunk_size), 1)):
        query_end = min(query_start + max(int(query_chunk_size), 1), num_query_examples)
        query = device_query_features[query_start:query_end]
        query_labels_chunk = device_query_labels[query_start:query_end]
        query_size = int(query.size(0))

        best_scores = torch.full((query_size, k_eff), -float("inf"), device=device)
        best_labels = torch.zeros((query_size, k_eff), dtype=torch.long, device=device)

        for train_start in range(0, num_bank_examples, max(int(train_block_size), 1)):
            train_end = min(train_start + max(int(train_block_size), 1), num_bank_examples)
            bank = device_bank_features[train_start:train_end]
            block_labels = device_bank_labels[train_start:train_end]

            if use_int8_matmul:
                scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)

            candidate_labels = block_labels.unsqueeze(0).expand(query_size, -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            best_scores, best_indices = merged_scores.topk(k_eff, largest=True, dim=1)
            best_labels = merged_labels.gather(1, best_indices)

        predictions = majority_vote(best_labels, num_classes=model.num_classes)
        total_correct += int((predictions == query_labels_chunk).sum().item())

    return total_correct / float(num_query_examples)


@torch.inference_mode()
def compute_last_hidden_subset_knn_accuracy(
    model: FFNN,
    bank_loader: DataLoader,
    query_loader: DataLoader,
    device: torch.device,
    *,
    k: int,
    train_block_size: int,
    query_chunk_size: int,
    mode: str,
) -> float | None:
    knn_mode = str(mode).strip().lower()
    if knn_mode == "continuous":
        return compute_last_hidden_continuous_knn_accuracy(
            model=model,
            bank_loader=bank_loader,
            query_loader=query_loader,
            device=device,
            k=k,
            train_block_size=train_block_size,
            query_chunk_size=query_chunk_size,
        )
    if knn_mode == "sign":
        return compute_last_hidden_sign_knn_accuracy(
            model=model,
            bank_loader=bank_loader,
            query_loader=query_loader,
            device=device,
            k=k,
            train_block_size=train_block_size,
            query_chunk_size=query_chunk_size,
        )
    raise ValueError(f"Unsupported last_hidden_knn_mode '{mode}'. Expected 'sign' or 'continuous'.")


@torch.inference_mode()
def compute_last_layer_epsilon1_z1_summary_ffnn(
    model: FFNN,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    *,
    rho_m_assumed: float = 0.0,
    nu_floor: float = 1.0e-6,
) -> dict[str, object]:
    model.eval()
    feature_dim = int(model.hidden_dim)
    num_classes = int(model.num_classes)
    weight = model.output_layer.weight.detach().cpu().numpy().astype(np.float32, copy=False)
    bias = model.output_layer.bias.detach().cpu().numpy().astype(np.float32, copy=False)

    pos_counts = np.zeros(feature_dim, dtype=np.float64)
    neg_counts = np.zeros(feature_dim, dtype=np.float64)
    pos_abs_sums = np.zeros(feature_dim, dtype=np.float64)
    neg_abs_sums = np.zeros(feature_dim, dtype=np.float64)
    pos_abs_sq_sums = np.zeros(feature_dim, dtype=np.float64)
    neg_abs_sq_sums = np.zeros(feature_dim, dtype=np.float64)

    for x, _y in train_loader:
        x = x.to(device, non_blocking=True)
        logits, _preactivations, hidden_states = model.forward_with_hidden_states(x)
        del logits
        features = hidden_states[-1].detach().to(torch.float32)
        signs_np = torch.where(features > 0, 1.0, -1.0).cpu().numpy().astype(np.float32, copy=False)
        magnitudes_np = features.abs().cpu().numpy().astype(np.float32, copy=False)

        pos_mask = (signs_np > 0).astype(np.float32, copy=False)
        neg_mask = 1.0 - pos_mask
        abs_sq = magnitudes_np * magnitudes_np

        pos_counts += pos_mask.sum(axis=0, dtype=np.float64)
        neg_counts += neg_mask.sum(axis=0, dtype=np.float64)
        pos_abs_sums += (pos_mask * magnitudes_np).sum(axis=0, dtype=np.float64)
        neg_abs_sums += (neg_mask * magnitudes_np).sum(axis=0, dtype=np.float64)
        pos_abs_sq_sums += (pos_mask * abs_sq).sum(axis=0, dtype=np.float64)
        neg_abs_sq_sums += (neg_mask * abs_sq).sum(axis=0, dtype=np.float64)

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
        logits, _preactivations, hidden_states = model.forward_with_hidden_states(x)
        features = hidden_states[-1].detach().to(torch.float32)
        signs_np = torch.where(features > 0, 1.0, -1.0).cpu().numpy().astype(np.float32, copy=False)
        logits_np = logits.detach().cpu().numpy().astype(np.float32, copy=False)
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
    return {
        "feature_source": "last_hidden_activation",
        "theory_variant": "default",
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


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


def maybe_evaluate(
    epoch: int,
    epochs: int,
    n_eval: int,
    dense_eval_until_epoch: int,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reg10_strength: float,
) -> tuple[float | None, float | None]:
    should_eval = epoch <= max(dense_eval_until_epoch, 0) or epoch % n_eval == 0 or epoch == epochs
    if not should_eval:
        return None, None
    train_acc = evaluate(model, train_loader, device)
    test_acc = evaluate(model, test_loader, device)
    print(
        f"epoch {epoch:03d} train_acc={train_acc:.4f} test_acc={test_acc:.4f} reg10_strength={reg10_strength:.4f}",
        flush=True,
    )
    return train_acc, test_acc


def write_result_json(output_path: Path, payload: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_result_payload(
    *,
    train_accuracy: float | None,
    test_accuracy: float | None,
    reg10_strength: float,
    split_indices_output_path: Path | None,
    eval_history: list[dict[str, object]],
    metrics_history: list[dict[str, object]],
    final_metrics: dict[str, object] | None,
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, object]:
    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "train_error": (1.0 - train_accuracy) if train_accuracy is not None else None,
        "test_error": (1.0 - test_accuracy) if test_accuracy is not None else None,
        "reg10_strength": reg10_strength,
        "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
        "eval_history": eval_history,
        "metrics_history": metrics_history,
        "final_metrics": final_metrics,
        "config_path": str(config_path.resolve()),
        "config": config,
    }


def build_model_checkpoint(
    model: FFNN,
    train_accuracy: float,
    test_accuracy: float,
    config: dict[str, Any],
    split_indices_path: str | None,
) -> dict[str, object]:
    return {
        "model_state": model.state_dict(),
        "model_config": {
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "depth": model.depth,
            "activation": model.activation,
            "num_classes": model.num_classes,
        },
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "config": config,
        "split_indices_path": split_indices_path,
    }


def resolve_model_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_suffix(".pt")


def resolve_split_indices_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_split_indices.json")


def write_split_indices(
    output_path: Path,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    config: dict[str, Any],
) -> None:
    payload = {
        "dataset": str(config["dataset"]).lower(),
        "seed": int(config["seed"]),
        "train_indices": list(train_indices),
        "test_indices": list(test_indices),
    }
    write_result_json(output_path, payload)


def parse_seed_values(raw_seed: Any) -> list[int]:
    if isinstance(raw_seed, int):
        return [raw_seed]
    if isinstance(raw_seed, str):
        parts = [part.strip() for part in raw_seed.split(",") if part.strip()]
        if not parts:
            raise ValueError("seed must not be empty")
        return [int(part) for part in parts]
    if isinstance(raw_seed, list):
        if not raw_seed:
            raise ValueError("seed list must not be empty")
        return [int(item) for item in raw_seed]
    raise ValueError("seed must be an int, a comma-separated string, or a list of ints")


def parse_activation_values(config: dict[str, Any]) -> list[str]:
    raw_activations = config.get("activations")
    if raw_activations is not None:
        if isinstance(raw_activations, str):
            parts = [part.strip() for part in raw_activations.split(",") if part.strip()]
            if not parts:
                raise ValueError("activations must not be empty")
            return [resolve_activation_name(part) for part in parts]
        if isinstance(raw_activations, list):
            if not raw_activations:
                raise ValueError("activations list must not be empty")
            return [resolve_activation_name(str(item)) for item in raw_activations]
        raise ValueError("activations must be a list of strings or a comma-separated string")

    raw_activation = config.get("activation", "relu")
    if isinstance(raw_activation, list):
        if not raw_activation:
            raise ValueError("activation list must not be empty")
        return [resolve_activation_name(str(item)) for item in raw_activation]
    if isinstance(raw_activation, str):
        parts = [part.strip() for part in raw_activation.split(",") if part.strip()]
        if not parts:
            raise ValueError("activation must not be empty")
        return [resolve_activation_name(part) for part in parts]
    return [resolve_activation_name(str(raw_activation))]


def append_seed_suffix(output_path: Path | None, seed: int, multi_seed: bool) -> Path | None:
    if output_path is None or not multi_seed:
        return output_path
    return output_path.with_name(f"{output_path.stem}_seed{seed}{output_path.suffix}")


def append_activation_suffix(output_path: Path | None, activation: str, multi_activation: bool) -> Path | None:
    if output_path is None or not multi_activation:
        return output_path
    return output_path.with_name(f"{output_path.stem}_{activation}{output_path.suffix}")


def append_hidden_dim_suffix(output_path: Path | None, hidden_dim: int, multi_hidden_dim: bool) -> Path | None:
    if output_path is None or not multi_hidden_dim:
        return output_path
    return output_path.with_name(f"{output_path.stem}_w{hidden_dim}{output_path.suffix}")


def normalize_gpu_slots(config: dict[str, Any]) -> list[str]:
    gpu_ids = config.get("gpu_ids", [])
    if gpu_ids is None:
        return []
    if isinstance(gpu_ids, str):
        return [token.strip() for token in gpu_ids.split(",") if token.strip()]
    if isinstance(gpu_ids, list):
        return [str(item) for item in gpu_ids]
    raise ValueError("gpu_ids must be a list, a comma-separated string, or null")


def build_sweep_worker_command(
    *,
    python_exec: str,
    script_path: Path,
    config_path: Path,
    hidden_dim: int,
    activation: str,
    slot: str,
) -> tuple[list[str], dict[str, str]]:
    command = [
        python_exec,
        str(script_path),
        str(config_path),
        "--hidden-dim",
        str(hidden_dim),
        "--activation",
        str(activation),
    ]
    env = os.environ.copy()
    if slot == "cpu":
        command.extend(["--device", "cpu"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        command.extend(["--device", "cuda"])
        env["CUDA_VISIBLE_DEVICES"] = slot
    return command, env


def run_sweep_multi_gpu(
    *,
    config: dict[str, Any],
    config_path: Path,
    hidden_dim_values: list[int],
    activation_values: list[str],
) -> None:
    slots = normalize_gpu_slots(config)
    jobs = [(int(hidden_dim), str(activation)) for hidden_dim in hidden_dim_values for activation in activation_values]
    if len(slots) <= 1 or len(jobs) <= 1:
        return

    script_path = Path(__file__).resolve()
    python_exec = str(config.get("python_executable", sys.executable))
    poll_interval = float(config.get("poll_interval_seconds", 5.0))
    queue = list(jobs)
    active: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    while queue or active:
        for slot in slots:
            if slot in active or not queue:
                continue
            hidden_dim, activation = queue.pop(0)
            command, env = build_sweep_worker_command(
                python_exec=python_exec,
                script_path=script_path,
                config_path=config_path,
                hidden_dim=hidden_dim,
                activation=activation,
                slot=slot,
            )
            process = subprocess.Popen(command, env=env)
            active[slot] = {
                "process": process,
                "hidden_dim": hidden_dim,
                "activation": activation,
                "command": command,
            }
            print(
                f"[train_reg] launched hidden_dim={hidden_dim} activation={activation} on slot={slot}",
                flush=True,
            )

        finished_slots: list[str] = []
        for slot, job in active.items():
            return_code = job["process"].poll()
            if return_code is None:
                continue
            finished_slots.append(slot)
            if return_code != 0:
                failures.append(
                    f"slot={slot} hidden_dim={job['hidden_dim']} activation={job['activation']} "
                    f"command={' '.join(job['command'])}"
                )
            else:
                print(
                    f"[train_reg] finished hidden_dim={job['hidden_dim']} activation={job['activation']} "
                    f"on slot={slot}",
                    flush=True,
                )
        for slot in finished_slots:
            active.pop(slot)

        if active:
            time.sleep(poll_interval)

    if failures:
        raise RuntimeError("Some sweep jobs failed:\n" + "\n".join(failures))


def run_training(config: dict[str, Any], config_path: Path) -> dict[str, object]:
    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))
    metric_config = MetricConfig.from_dict(config)

    train_ds, test_ds, input_dim = build_datasets(config)
    train_indices = build_dataset_indices(train_ds)
    test_indices = build_dataset_indices(test_ds)
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = build_loader(train_ds, batch_size, True, num_workers)
    train_eval_loader = build_loader(train_ds, batch_size, False, num_workers)
    test_loader = build_loader(test_ds, batch_size, False, num_workers)
    last_hidden_knn_bank_loader = None
    last_hidden_knn_query_loader = None
    metric_loader = None
    sharpness_loader = None
    metric_state = MetricState()
    eval_history: list[dict[str, object]] = []
    metrics_history: list[dict[str, object]] = []
    final_metrics: dict[str, object] = {}
    if metric_config.any_enabled():
        metric_loader, metric_indices = build_fixed_subset_loader(
            dataset=train_ds,
            subset_size=metric_config.metric_subset_size,
            batch_size=metric_config.metric_batch_size,
            num_workers=metric_config.metric_num_workers,
            seed=int(config["seed"]) + 1000,
            use_subset=metric_config.metric_use_train_subset,
            pin_memory=(device.type == "cuda"),
        )
        if metric_config.metric_sharpness:
            sharpness_loader = build_sharpness_loader(
                dataset=train_ds,
                metric_indices=metric_indices,
                subset_size=metric_config.metric_sharpness_subset_size,
                batch_size=metric_config.metric_sharpness_batch_size,
                num_workers=metric_config.metric_num_workers,
                seed=int(config["seed"]) + 2000,
                pin_memory=(device.type == "cuda"),
            )
        else:
            sharpness_loader = metric_loader

    if bool(config.get("last_hidden_knn", False)):
        knn_subset_indices = build_fixed_subset_indices(
            total_size=len(train_ds),
            subset_size=int(config["last_hidden_knn_subset_size"]),
            seed=int(config["seed"]) + 3000,
        )
        last_hidden_knn_bank_loader = build_loader(
            Subset(train_ds, knn_subset_indices),
            batch_size=int(config.get("last_hidden_knn_batch_size", batch_size)),
            shuffle=False,
            num_workers=num_workers,
        )
        knn_test_subset_size = int(config.get("last_hidden_knn_test_subset_size", 0))
        knn_test_subset_indices = build_fixed_subset_indices(
            total_size=len(test_ds),
            subset_size=knn_test_subset_size,
            seed=int(config["seed"]) + 3001,
        )
        last_hidden_knn_query_loader = build_loader(
            Subset(test_ds, knn_test_subset_indices),
            batch_size=int(config.get("last_hidden_knn_batch_size", batch_size)),
            shuffle=False,
            num_workers=num_workers,
        )

    model = FFNN(
        input_dim=input_dim,
        hidden_dim=int(config["hidden_dim"]),
        depth=int(config["depth"]),
        activation=str(config.get("activation", "relu")),
        num_classes=10,
    ).to(device)

    optimizer_name = str(config["optimizer"]).lower()
    if optimizer_name == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=float(config["lr"]),
            momentum=float(config["momentum"]),
            weight_decay=float(config["weight_decay"]),
        )
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
        )

    scheduler = None
    if str(config["scheduler"]).lower() == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(int(config["epochs"]), 1),
            eta_min=float(config["min_lr"]),
        )

    use_amp = (not bool(config["no_amp"])) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    reg10_mode = resolve_reg10_mode(config)
    use_reg10 = reg10_mode != "none"
    reg10_layers = parse_reg10_layers(str(config["reg10_layers"]), int(config["depth"])) if use_reg10 else []
    epochs = int(config["epochs"])
    n_eval = int(config["n_eval"])
    n_metric = int(metric_config.n_metric)
    dense_eval_until_epoch = int(config.get("dense_eval_until_epoch", 50))
    last_hidden_knn_every = int(config.get("last_hidden_knn_eval_every", max(n_eval, 1)))
    last_hidden_knn_mode = str(config.get("last_hidden_knn_mode", "continuous")).strip().lower()
    last_layer_theory_enabled = bool(config.get("last_layer_theory", False))
    last_layer_theory_every = int(config.get("last_layer_theory_eval_every", max(n_eval, 1)))
    train_acc = None
    test_acc = None
    output_json = str(config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None
    model_output_path = resolve_model_output_path(output_path)
    split_indices_output_path = resolve_split_indices_output_path(output_path)
    if split_indices_output_path is not None:
        write_split_indices(split_indices_output_path, train_indices, test_indices, config)

    for epoch in range(1, epochs + 1):
        model.train()
        reg10_strength = compute_reg10_strength(epoch, config, use_reg10)

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if use_reg10:
                    logits, preacts, hidden_states = model.forward_with_hidden_states(x)
                    if reg10_mode == "reg10_cont":
                        reg10_loss = compute_reg10_cont_loss(
                            hidden_states_by_layer=hidden_states,
                            labels=y,
                            layer_indices=reg10_layers,
                            eps=float(config["reg10_eps"]),
                        )
                    else:
                        reg10_loss = compute_reg10_loss(
                            preacts_by_layer=preacts,
                            labels=y,
                            layer_indices=reg10_layers,
                            tau=float(config["reg10_tau"]),
                            eps=float(config["reg10_eps"]),
                        )
                else:
                    logits = model(x)
                    reg10_loss = torch.zeros((), device=device)
                loss = F.cross_entropy(logits, y) + reg10_strength * reg10_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if scheduler is not None:
            scheduler.step()

        maybe_train_acc, maybe_test_acc = maybe_evaluate(
            epoch=epoch,
            epochs=epochs,
            n_eval=n_eval,
            dense_eval_until_epoch=dense_eval_until_epoch,
            model=model,
            train_loader=train_eval_loader,
            test_loader=test_loader,
            device=device,
            reg10_strength=reg10_strength,
        )
        if maybe_train_acc is not None:
            train_acc = maybe_train_acc
            test_acc = maybe_test_acc
            last_hidden_knn_accuracy = None
            last_layer_theory_summary = None
            if (
                last_hidden_knn_bank_loader is not None
                and last_hidden_knn_query_loader is not None
                and (
                    epoch <= max(dense_eval_until_epoch, 0)
                    or epoch % max(last_hidden_knn_every, 1) == 0
                    or epoch == epochs
                )
            ):
                last_hidden_knn_accuracy = compute_last_hidden_subset_knn_accuracy(
                    model=model,
                    bank_loader=last_hidden_knn_bank_loader,
                    query_loader=last_hidden_knn_query_loader,
                    device=device,
                    k=int(config["last_hidden_knn_k"]),
                    train_block_size=int(config["last_hidden_knn_train_block_size"]),
                    query_chunk_size=int(config["last_hidden_knn_query_chunk_size"]),
                    mode=last_hidden_knn_mode,
                )
            if (
                last_layer_theory_enabled
                and (
                    epoch <= max(dense_eval_until_epoch, 0)
                    or epoch % max(last_layer_theory_every, 1) == 0
                    or epoch == epochs
                )
            ):
                last_layer_theory_summary = compute_last_layer_epsilon1_z1_summary_ffnn(
                    model=model,
                    train_loader=train_eval_loader,
                    test_loader=test_loader,
                    device=device,
                    rho_m_assumed=float(config.get("last_layer_theory_rho_m_assumed", 0.0)),
                    nu_floor=float(config.get("last_layer_theory_nu_floor", 1.0e-6)),
                )
            eval_history.append(
                {
                    "epoch": epoch,
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "train_error": 1.0 - train_acc,
                    "test_error": 1.0 - test_acc,
                    "reg10_strength": reg10_strength,
                    "last_hidden_knn_mode": last_hidden_knn_mode,
                    "last_hidden_knn_bank_split": "train_subset",
                    "last_hidden_knn_query_split": "test_subset",
                    "last_hidden_knn_bank_subset_size": int(config["last_hidden_knn_subset_size"]),
                    "last_hidden_knn_query_subset_size": int(config.get("last_hidden_knn_test_subset_size", 0))
                    if int(config.get("last_hidden_knn_test_subset_size", 0)) > 0
                    else len(test_ds),
                    "last_hidden_knn_accuracy": last_hidden_knn_accuracy,
                    "last_hidden_knn_error": (1.0 - last_hidden_knn_accuracy)
                    if last_hidden_knn_accuracy is not None
                    else None,
                    "last_layer_theory": last_layer_theory_summary,
                    "epsilon_1_true": (
                        float(last_layer_theory_summary["epsilon_1_true"])
                        if last_layer_theory_summary is not None
                        else None
                    ),
                    "z1_median": (
                        float(last_layer_theory_summary["z1_median"])
                        if last_layer_theory_summary is not None
                        else None
                    ),
                }
            )
            if output_path is not None:
                interim_result = build_result_payload(
                    train_accuracy=train_acc,
                    test_accuracy=test_acc,
                    reg10_strength=reg10_strength,
                    split_indices_output_path=split_indices_output_path,
                    eval_history=eval_history,
                    metrics_history=metrics_history,
                    final_metrics=final_metrics,
                    config=config,
                    config_path=config_path,
                )
                write_result_json(output_path, interim_result)

        if metric_config.any_enabled() and metric_loader is not None and sharpness_loader is not None:
            if epoch % n_metric == 0 or epoch == epochs:
                epoch_metrics = compute_all_metrics(
                    model=model,
                    metric_loader=metric_loader,
                    sharpness_loader=sharpness_loader,
                    device=device,
                    train_size=len(train_ds),
                    config=metric_config,
                    state=metric_state,
                    use_autocast=use_amp,
                )
                history_entry: dict[str, object] = {
                    "epoch": epoch,
                    "train_accuracy": maybe_train_acc,
                    "test_accuracy": maybe_test_acc,
                }
                history_entry.update(epoch_metrics)
                metrics_history.append(history_entry)
                final_metrics = dict(epoch_metrics)
                summary_parts = [f"epoch {epoch:03d} metrics"]
                if "empirical_train_ce" in epoch_metrics:
                    summary_parts.append(f"ce={float(epoch_metrics['empirical_train_ce']):.4f}")
                if "spectral_complexity_q10margin" in epoch_metrics:
                    summary_parts.append(f"spec_q10={float(epoch_metrics['spectral_complexity_q10margin']):.4f}")
                if "normalized_sharpness" in epoch_metrics:
                    summary_parts.append(f"nsharp={float(epoch_metrics['normalized_sharpness']):.4f}")
                if "pacbayes_bound_proxy_ce" in epoch_metrics:
                    summary_parts.append(f"pb_ce={float(epoch_metrics['pacbayes_bound_proxy_ce']):.4f}")
                print(" ".join(summary_parts), flush=True)

                if output_path is not None:
                    current_train_acc = train_acc if train_acc is not None else maybe_train_acc
                    current_test_acc = test_acc if test_acc is not None else maybe_test_acc
                    interim_result = build_result_payload(
                        train_accuracy=current_train_acc,
                        test_accuracy=current_test_acc,
                        reg10_strength=reg10_strength,
                        split_indices_output_path=split_indices_output_path,
                        eval_history=eval_history,
                        metrics_history=metrics_history,
                        final_metrics=final_metrics,
                        config=config,
                        config_path=config_path,
                    )
                    write_result_json(output_path, interim_result)

    if train_acc is None or test_acc is None:
        train_acc = evaluate(model, train_eval_loader, device)
        test_acc = evaluate(model, test_loader, device)

    final_reg10_strength = (
        compute_reg10_strength(epochs, config, use_reg10)
        if use_reg10
        else 0.0
    )

    result = build_result_payload(
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        reg10_strength=final_reg10_strength,
        split_indices_output_path=split_indices_output_path,
        eval_history=eval_history,
        metrics_history=metrics_history,
        final_metrics=final_metrics,
        config=config,
        config_path=config_path,
    )

    if output_path is not None:
        write_result_json(output_path, result)
    if model_output_path is not None:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            build_model_checkpoint(
                model=model,
                train_accuracy=train_acc,
                test_accuracy=test_acc,
                config=config,
                split_indices_path=str(split_indices_output_path) if split_indices_output_path is not None else None,
            ),
            model_output_path,
        )

    return result


def main() -> None:
    args = parse_args()
    config_path = args.config_path if args.config_path is not None else args.config
    base_config_from_file = load_config(config_path)
    requested_activation_values = parse_activation_values(base_config_from_file)
    base_config = dict(base_config_from_file)
    if args.device is not None:
        base_config["device"] = str(args.device)
    requested_hidden_dim_values = parse_hidden_dim_values(
        base_config_from_file.get("hidden_dims", base_config_from_file["hidden_dim"])
    )
    if args.activation is not None:
        resolved_activation = resolve_activation_name(args.activation)
        base_config["activation"] = resolved_activation
        base_config.pop("activations", None)
        activation_values = [resolved_activation]
    else:
        activation_values = list(requested_activation_values)
    if args.hidden_dim is not None:
        base_config["hidden_dim"] = int(args.hidden_dim)
        hidden_dim_values = [int(args.hidden_dim)]
    else:
        hidden_dim_values = list(requested_hidden_dim_values)
    base_config.pop("hidden_dims", None)

    if (
        args.hidden_dim is None
        and args.activation is None
        and len(normalize_gpu_slots(base_config)) > 1
        and (len(hidden_dim_values) > 1 or len(activation_values) > 1)
    ):
        run_sweep_multi_gpu(
            config=base_config,
            config_path=config_path,
            hidden_dim_values=hidden_dim_values,
            activation_values=activation_values,
        )
        return

    seed_values = parse_seed_values(base_config["seed"])
    multi_seed = len(seed_values) > 1
    multi_activation = len(requested_activation_values) > 1
    multi_hidden_dim = len(requested_hidden_dim_values) > 1
    results: list[dict[str, object]] = []

    for hidden_dim in hidden_dim_values:
        for activation in activation_values:
            for seed in seed_values:
                config = dict(base_config)
                config["seed"] = int(seed)
                config["activation"] = activation
                config["hidden_dim"] = int(hidden_dim)
                config.pop("activations", None)

                output_json = str(config["output_json"]).strip()
                output_path = Path(output_json) if output_json else None
                resolved_output_path = append_hidden_dim_suffix(output_path, int(hidden_dim), multi_hidden_dim)
                resolved_output_path = append_activation_suffix(resolved_output_path, activation, multi_activation)
                resolved_output_path = append_seed_suffix(resolved_output_path, int(seed), multi_seed)
                if resolved_output_path is not None:
                    config["output_json"] = str(resolved_output_path)

                result = run_training(config, config_path)
                results.append(result)
                print(json.dumps({"hidden_dim": int(hidden_dim), "activation": activation, "seed": int(seed), **result}))

    if multi_seed or multi_activation or multi_hidden_dim:
        print(json.dumps({"runs": results}))


if __name__ == "__main__":
    main()
