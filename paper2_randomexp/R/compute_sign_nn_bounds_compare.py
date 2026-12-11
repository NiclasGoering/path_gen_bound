#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]

DEFAULT_REG10_CHECKPOINT = (
    REPO_ROOT
    / "correlation_fig"
    / "results_1204_heat_ffnn_all_reg10"
    / "correlation_results_gelu"
    / "runs"
    / "ffnn_svhn_50000_silu_w1024_d8_seed0.pt"
)
DEFAULT_NORMAL_CHECKPOINT = (
    REPO_ROOT
    / "paper2_randomexp"
    / "gate_stab"
    / "outputs_silusvhn2"
    / "model_checkpoints"
    / "d08_w1024.pt"
)
DEFAULT_OUTPUT = THIS_DIR / "outputs" / "sign_nn_bounds_svhn_silu_w1024_d8.json"
DEFAULT_DATA_ROOT = REPO_ROOT / "data"

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
SIGN_PRESERVING_ACTIVATIONS = {"silu", "gelu", "tanh"}

_POPCOUNT_LUTS: dict[str, torch.Tensor] = {}


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def normalize_svhn_labels(labels: torch.Tensor) -> torch.Tensor:
    labels = labels.to(torch.int64)
    return torch.where(labels == 10, torch.zeros_like(labels), labels)


def build_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class FFNN(nn.Module):
    def __init__(
        self,
        *,
        depth: int,
        width: int,
        activation: str,
        input_dim: int = 3 * 32 * 32,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.width = int(width)
        self.activation_name = str(activation).lower()
        self.activation = build_activation(self.activation_name)

        layers: list[nn.Linear] = []
        dim = int(input_dim)
        for _ in range(self.depth):
            layer = nn.Linear(dim, self.width)
            layers.append(layer)
            dim = self.width
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(self.width, int(num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs.view(inputs.size(0), -1)
        for layer in self.hidden_layers:
            hidden = self.activation(layer(hidden))
        return self.output_layer(hidden)


def make_svhn_dataset(split: str, data_root: Path) -> Dataset[Any]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return datasets.SVHN(
        root=str(data_root),
        split=split,
        transform=transform,
        download=True,
    )


def sample_subset(dataset: Dataset[Any], subset_size: int, seed: int) -> Subset[Any]:
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(dataset), generator=generator)[: int(subset_size)].tolist()
    return Subset(dataset, indices)


def build_loader(dataset: Dataset[Any], batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(int(num_workers) > 0),
    )


def load_reg10_model(checkpoint_path: Path, device: torch.device) -> tuple[FFNN, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint payload: {checkpoint_path}")
    spec = checkpoint.get("spec")
    state_dict = checkpoint.get("model_state")
    if not isinstance(spec, dict) or not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported reg10 checkpoint structure: {checkpoint_path}")

    model = FFNN(
        depth=int(spec["ffnn_depth"]),
        width=int(spec["ffnn_hidden_dim"]),
        activation=str(spec["activation"]),
        input_dim=3 * 32 * 32,
        num_classes=10,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    metadata = {
        "source": "correlation_fig_reg10",
        "checkpoint_path": str(checkpoint_path),
        "dataset": str(spec["dataset"]).lower(),
        "activation": str(spec["activation"]).lower(),
        "width": int(spec["ffnn_hidden_dim"]),
        "depth": int(spec["ffnn_depth"]),
        "train_subset_size": int(spec["subset_size"]),
        "train_subset_seed": int(spec["seed"]),
        "reg10_enabled": bool(spec.get("ffnn_reg10", False)),
        "reg10_weight": float(spec.get("ffnn_reg10_weight", 0.0)),
        "reg10_tau": float(spec.get("ffnn_reg10_tau", 0.0)),
    }
    return model, metadata


def load_gate_stab_model(
    checkpoint_path: Path,
    device: torch.device,
    normal_train_subset_size: int,
    normal_train_subset_seed: int,
) -> tuple[FFNN, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint payload: {checkpoint_path}")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported gate_stab checkpoint structure: {checkpoint_path}")

    model = FFNN(
        depth=int(checkpoint["depth"]),
        width=int(checkpoint["width"]),
        activation=str(checkpoint["activation"]),
        input_dim=int(checkpoint.get("input_dim", 3 * 32 * 32)),
        num_classes=int(checkpoint.get("num_classes", 10)),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    train_selection_mode = "full_train"
    train_selection_size: int | None = None
    if normal_train_subset_size > 0:
        train_selection_mode = "sample_subset"
        train_selection_size = int(normal_train_subset_size)

    metadata = {
        "source": "gate_stab_normal",
        "checkpoint_path": str(checkpoint_path),
        "dataset": str(checkpoint.get("dataset", "svhn")).lower(),
        "activation": str(checkpoint.get("activation", "silu")).lower(),
        "width": int(checkpoint["width"]),
        "depth": int(checkpoint["depth"]),
        "train_selection_mode": train_selection_mode,
        "train_subset_size": train_selection_size,
        "train_subset_seed": int(normal_train_subset_seed),
        "checkpoint_train_accuracy": float(checkpoint.get("train_acc", float("nan"))),
        "checkpoint_test_accuracy": float(checkpoint.get("test_acc", float("nan"))),
    }
    return model, metadata


def get_popcount_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    lut = _POPCOUNT_LUTS.get(key)
    if lut is None:
        lut = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.uint8, device=device)
        _POPCOUNT_LUTS[key] = lut
    return lut


def pack_sign_codes(sign_codes: torch.Tensor) -> torch.Tensor:
    bits = (sign_codes > 0).to(torch.uint8)
    pad = (-bits.size(1)) % 8
    if pad:
        bits = F.pad(bits, (0, pad), value=0)
    bits = bits.view(bits.size(0), -1, 8).to(torch.int16)
    shifts = (1 << torch.arange(8, dtype=torch.int16, device=bits.device)).view(1, 1, 8)
    packed = (bits * shifts).sum(dim=-1).to(torch.uint8)
    return packed.contiguous()


def resolve_bank_block_size(query_block_size: int, packed_dim: int, requested_bank_block_size: int) -> int:
    if requested_bank_block_size > 0:
        return int(requested_bank_block_size)
    target_temp_bytes = 256 << 20
    if packed_dim <= 0:
        return 1024
    return max(128, target_temp_bytes // max(int(query_block_size) * int(packed_dim), 1))


@torch.inference_mode()
def extract_codes_and_predictions(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
    code_mode: str,
) -> dict[str, torch.Tensor | float]:
    all_codes: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    correct = 0
    total = 0
    code_mode = str(code_mode).lower()
    use_pre_activation = model.activation_name in SIGN_PRESERVING_ACTIVATIONS

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = normalize_svhn_labels(targets).cpu()

        hidden = inputs.view(inputs.size(0), -1)
        layer_signs: list[torch.Tensor] = []
        for layer in model.hidden_layers:
            pre = layer(hidden)
            hidden = model.activation(pre)
            sign_source = pre if use_pre_activation else hidden
            signs = torch.sign(sign_source)
            signs[signs == 0] = 1
            layer_signs.append(signs.to(torch.int8))

        logits = model.output_layer(hidden)
        predictions = logits.argmax(dim=1).cpu()
        correct += int((predictions == labels).sum().item())
        total += int(labels.numel())

        if code_mode == "last_layer":
            code_batch = layer_signs[-1]
        elif code_mode == "all_hidden":
            code_batch = torch.cat(layer_signs, dim=1)
        else:
            raise ValueError(f"Unsupported code_mode: {code_mode}")

        all_codes.append(code_batch.cpu())
        all_labels.append(labels)

    return {
        "codes": torch.cat(all_codes, dim=0),
        "labels": torch.cat(all_labels, dim=0),
        "accuracy": (float(correct) / float(max(total, 1))),
    }


def min_distances_query_to_bank(
    query_packed: torch.Tensor,
    bank_packed: torch.Tensor,
    *,
    code_dim: int,
    query_block_size: int,
    bank_block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    lut = get_popcount_lut(device)
    max_dist = int(code_dim) + 1
    best = torch.full((query_packed.size(0),), max_dist, dtype=torch.int32)
    global_min = max_dist

    query_packed = query_packed.to(device=device, dtype=torch.uint8, non_blocking=True)
    bank_packed = bank_packed.to(device=device, dtype=torch.uint8, non_blocking=True)

    for q0 in range(0, query_packed.size(0), query_block_size):
        q1 = min(q0 + query_block_size, query_packed.size(0))
        query_block = query_packed[q0:q1]
        best_block = torch.full((q1 - q0,), max_dist, dtype=torch.int32, device=device)

        for b0 in range(0, bank_packed.size(0), bank_block_size):
            b1 = min(b0 + bank_block_size, bank_packed.size(0))
            bank_block = bank_packed[b0:b1]
            xor = torch.bitwise_xor(query_block[:, None, :], bank_block[None, :, :])
            distances = lut[xor.long()].sum(dim=-1, dtype=torch.int32)
            best_block = torch.minimum(best_block, distances.min(dim=1).values)
            block_min = int(distances.min().item())
            if block_min < global_min:
                global_min = block_min

        best[q0:q1] = best_block.cpu()

    return best, int(global_min)


def min_distances_cross_both(
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    *,
    code_dim: int,
    query_block_size: int,
    bank_block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    lut = get_popcount_lut(device)
    max_dist = int(code_dim) + 1
    best_a = torch.full((packed_a.size(0),), max_dist, dtype=torch.int32)
    best_b = torch.full((packed_b.size(0),), max_dist, dtype=torch.int32)
    global_min = max_dist

    packed_a = packed_a.to(device=device, dtype=torch.uint8, non_blocking=True)
    packed_b = packed_b.to(device=device, dtype=torch.uint8, non_blocking=True)

    for a0 in range(0, packed_a.size(0), query_block_size):
        a1 = min(a0 + query_block_size, packed_a.size(0))
        a_block = packed_a[a0:a1]
        best_a_block = torch.full((a1 - a0,), max_dist, dtype=torch.int32, device=device)

        for b0 in range(0, packed_b.size(0), bank_block_size):
            b1 = min(b0 + bank_block_size, packed_b.size(0))
            b_block = packed_b[b0:b1]
            xor = torch.bitwise_xor(a_block[:, None, :], b_block[None, :, :])
            distances = lut[xor.long()].sum(dim=-1, dtype=torch.int32)
            best_a_block = torch.minimum(best_a_block, distances.min(dim=1).values)
            best_b[b0:b1] = torch.minimum(best_b[b0:b1], distances.min(dim=0).values.cpu())
            block_min = int(distances.min().item())
            if block_min < global_min:
                global_min = block_min

        best_a[a0:a1] = best_a_block.cpu()

    return best_a, best_b, int(global_min)


def min_distances_self_excluding_self(
    packed_codes: torch.Tensor,
    *,
    code_dim: int,
    query_block_size: int,
    bank_block_size: int,
    device: torch.device,
) -> torch.Tensor:
    lut = get_popcount_lut(device)
    max_dist = int(code_dim) + 1
    best = torch.full((packed_codes.size(0),), max_dist, dtype=torch.int32)

    packed_codes = packed_codes.to(device=device, dtype=torch.uint8, non_blocking=True)

    for q0 in range(0, packed_codes.size(0), query_block_size):
        q1 = min(q0 + query_block_size, packed_codes.size(0))
        query_block = packed_codes[q0:q1]
        best_block = torch.full((q1 - q0,), max_dist, dtype=torch.int32, device=device)

        for b0 in range(0, packed_codes.size(0), bank_block_size):
            b1 = min(b0 + bank_block_size, packed_codes.size(0))
            bank_block = packed_codes[b0:b1]
            xor = torch.bitwise_xor(query_block[:, None, :], bank_block[None, :, :])
            distances = lut[xor.long()].sum(dim=-1, dtype=torch.int32)
            if q0 == b0:
                diag = torch.arange(q1 - q0, device=device)
                distances[diag, diag] = max_dist
            best_block = torch.minimum(best_block, distances.min(dim=1).values)

        best[q0:q1] = best_block.cpu()

    return best


def summary_stats(values: torch.Tensor, code_dim: int) -> dict[str, float]:
    if values.numel() == 0:
        return {}
    values_f = values.to(torch.float32)
    q01, q05, median, q95, q99 = torch.quantile(
        values_f,
        torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], dtype=torch.float32),
    ).tolist()
    bits = {
        "min": float(values_f.min().item()),
        "q01": float(q01),
        "q05": float(q05),
        "median": float(median),
        "mean": float(values_f.mean().item()),
        "q95": float(q95),
        "q99": float(q99),
        "max": float(values_f.max().item()),
    }
    frac = {key: float(val / float(code_dim)) for key, val in bits.items()}
    return {
        "bits": bits,
        "fraction": frac,
    }


def compute_bound_metrics(
    *,
    train_codes: torch.Tensor,
    train_labels: torch.Tensor,
    test_codes: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    query_block_size: int,
    bank_block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    code_dim = int(train_codes.size(1))
    train_packed = pack_sign_codes(train_codes)
    test_packed = pack_sign_codes(test_codes)
    effective_bank_block_size = resolve_bank_block_size(query_block_size, int(train_packed.size(1)), bank_block_size)

    class_train_indices = {
        class_id: (train_labels == class_id).nonzero(as_tuple=True)[0] for class_id in range(num_classes)
    }
    class_test_indices = {
        class_id: (test_labels == class_id).nonzero(as_tuple=True)[0] for class_id in range(num_classes)
    }

    max_dist = code_dim + 1
    same_train = torch.full((train_codes.size(0),), max_dist, dtype=torch.int32)
    negative_train = torch.full((train_codes.size(0),), max_dist, dtype=torch.int32)
    same_test = torch.full((test_codes.size(0),), max_dist, dtype=torch.int32)
    negative_test = torch.full((test_codes.size(0),), max_dist, dtype=torch.int32)

    pairwise_between_class_min_bits: dict[str, int] = {}
    per_class: dict[str, Any] = {}
    d_sep = max_dist

    log(
        f"computing exact Hamming geometry: n_train={train_codes.size(0)} "
        f"n_test={test_codes.size(0)} code_dim={code_dim} packed_dim={train_packed.size(1)} "
        f"query_block={query_block_size} bank_block={effective_bank_block_size}"
    )

    for class_id in range(num_classes):
        train_idx = class_train_indices[class_id]
        test_idx = class_test_indices[class_id]
        per_class[str(class_id)] = {
            "train_count": int(train_idx.numel()),
            "test_count": int(test_idx.numel()),
        }

        if train_idx.numel() >= 2:
            same_train_class = min_distances_self_excluding_self(
                train_packed.index_select(0, train_idx),
                code_dim=code_dim,
                query_block_size=query_block_size,
                bank_block_size=effective_bank_block_size,
                device=device,
            )
            same_train[train_idx] = same_train_class
        if test_idx.numel() > 0 and train_idx.numel() > 0:
            same_test_class, _ = min_distances_query_to_bank(
                test_packed.index_select(0, test_idx),
                train_packed.index_select(0, train_idx),
                code_dim=code_dim,
                query_block_size=query_block_size,
                bank_block_size=effective_bank_block_size,
                device=device,
            )
            same_test[test_idx] = same_test_class

    for left in range(num_classes):
        left_train_idx = class_train_indices[left]
        left_test_idx = class_test_indices[left]
        if left_train_idx.numel() == 0:
            continue
        left_train_packed = train_packed.index_select(0, left_train_idx)

        for right in range(left + 1, num_classes):
            right_train_idx = class_train_indices[right]
            right_test_idx = class_test_indices[right]
            if right_train_idx.numel() == 0:
                continue
            right_train_packed = train_packed.index_select(0, right_train_idx)

            neg_left, neg_right, pair_min = min_distances_cross_both(
                left_train_packed,
                right_train_packed,
                code_dim=code_dim,
                query_block_size=query_block_size,
                bank_block_size=effective_bank_block_size,
                device=device,
            )
            negative_train[left_train_idx] = torch.minimum(negative_train[left_train_idx], neg_left)
            negative_train[right_train_idx] = torch.minimum(negative_train[right_train_idx], neg_right)
            pairwise_between_class_min_bits[f"{left}_{right}"] = int(pair_min)
            d_sep = min(d_sep, int(pair_min))

            if left_test_idx.numel() > 0:
                neg_left_test, _ = min_distances_query_to_bank(
                    test_packed.index_select(0, left_test_idx),
                    right_train_packed,
                    code_dim=code_dim,
                    query_block_size=query_block_size,
                    bank_block_size=effective_bank_block_size,
                    device=device,
                )
                negative_test[left_test_idx] = torch.minimum(negative_test[left_test_idx], neg_left_test)

            if right_test_idx.numel() > 0:
                neg_right_test, _ = min_distances_query_to_bank(
                    test_packed.index_select(0, right_test_idx),
                    left_train_packed,
                    code_dim=code_dim,
                    query_block_size=query_block_size,
                    bank_block_size=effective_bank_block_size,
                    device=device,
                )
                negative_test[right_test_idx] = torch.minimum(negative_test[right_test_idx], neg_right_test)

    if int(d_sep) == max_dist:
        raise RuntimeError("Failed to compute between-class separation")

    for class_id in range(num_classes):
        train_idx = class_train_indices[class_id]
        test_idx = class_test_indices[class_id]
        if train_idx.numel() > 0:
            train_same_class = same_train[train_idx]
            train_neg_class = negative_train[train_idx]
            per_class[str(class_id)]["R_in_bits"] = float(train_same_class.max().item()) if train_same_class.numel() else float("nan")
            per_class[str(class_id)]["nearest_impostor_min_bits"] = float(train_neg_class.min().item()) if train_neg_class.numel() else float("nan")
        if test_idx.numel() > 0:
            test_same_class = same_test[test_idx]
            test_neg_class = negative_test[test_idx]
            per_class[str(class_id)]["R_test_bits"] = float(test_same_class.max().item()) if test_same_class.numel() else float("nan")
            per_class[str(class_id)]["test_nearest_impostor_min_bits"] = float(test_neg_class.min().item()) if test_neg_class.numel() else float("nan")

    r_test = same_test
    R_test = int(r_test.max().item())
    R_in = int(same_train.max().item())
    threshold = float(d_sep) / 2.0

    train_strict_correct = same_train < negative_train
    train_ties = same_train == negative_train
    train_strict_error = same_train > negative_train
    test_strict_correct = same_test < negative_test
    test_ties = same_test == negative_test
    test_strict_error = same_test > negative_test

    theorem_error_event = (2 * r_test) >= int(d_sep)

    return {
        "code_dim_bits": code_dim,
        "packed_dim_bytes": int(train_packed.size(1)),
        "query_block_size": int(query_block_size),
        "bank_block_size": int(effective_bank_block_size),
        "d_sep_global_min_bits": int(d_sep),
        "d_sep_global_min_fraction": float(d_sep / float(code_dim)),
        "d_sep_half_bits": float(threshold),
        "between_class_pair_min_bits": pairwise_between_class_min_bits,
        "R_in_bits": int(R_in),
        "R_in_fraction": float(R_in / float(code_dim)),
        "R_test_bits": int(R_test),
        "R_test_fraction": float(R_test / float(code_dim)),
        "proxy_zero_error_condition_2R_in_lt_d_sep": bool((2 * R_in) < int(d_sep)),
        "exact_zero_error_condition_2R_test_lt_d_sep": bool((2 * R_test) < int(d_sep)),
        "train_same_class_nn": summary_stats(same_train, code_dim),
        "train_negative_class_nn": summary_stats(negative_train, code_dim),
        "test_same_class_nn": summary_stats(same_test, code_dim),
        "test_negative_class_nn": summary_stats(negative_test, code_dim),
        "train_loo_strict_accuracy": float(train_strict_correct.to(torch.float32).mean().item()),
        "train_loo_tie_fraction": float(train_ties.to(torch.float32).mean().item()),
        "train_loo_strict_error_fraction": float(train_strict_error.to(torch.float32).mean().item()),
        "test_1nn_accuracy_lower": float(test_strict_correct.to(torch.float32).mean().item()),
        "test_1nn_accuracy_upper": float((test_strict_correct | test_ties).to(torch.float32).mean().item()),
        "test_1nn_tie_fraction": float(test_ties.to(torch.float32).mean().item()),
        "test_1nn_strict_error_fraction": float(test_strict_error.to(torch.float32).mean().item()),
        "empirical_theorem_error_bound": float(theorem_error_event.to(torch.float32).mean().item()),
        "empirical_theorem_accuracy_lower_bound": float(1.0 - theorem_error_event.to(torch.float32).mean().item()),
        "per_class": per_class,
    }


def compare_metrics(reg10: dict[str, Any], normal: dict[str, Any]) -> dict[str, Any]:
    def get_metric(payload: dict[str, Any], key: str) -> float:
        return float(payload["bound_metrics"][key])

    return {
        "reg10_minus_normal": {
            "model_test_accuracy": float(reg10["model_accuracy"]["test"] - normal["model_accuracy"]["test"]),
            "test_1nn_accuracy_lower": get_metric(reg10, "test_1nn_accuracy_lower") - get_metric(normal, "test_1nn_accuracy_lower"),
            "empirical_theorem_error_bound": get_metric(reg10, "empirical_theorem_error_bound") - get_metric(normal, "empirical_theorem_error_bound"),
            "d_sep_global_min_bits": get_metric(reg10, "d_sep_global_min_bits") - get_metric(normal, "d_sep_global_min_bits"),
            "R_in_bits": get_metric(reg10, "R_in_bits") - get_metric(normal, "R_in_bits"),
            "R_test_bits": get_metric(reg10, "R_test_bits") - get_metric(normal, "R_test_bits"),
        },
        "boolean_conditions": {
            "reg10_proxy_zero_error_condition": bool(reg10["bound_metrics"]["proxy_zero_error_condition_2R_in_lt_d_sep"]),
            "normal_proxy_zero_error_condition": bool(normal["bound_metrics"]["proxy_zero_error_condition_2R_in_lt_d_sep"]),
            "reg10_exact_zero_error_condition": bool(reg10["bound_metrics"]["exact_zero_error_condition_2R_test_lt_d_sep"]),
            "normal_exact_zero_error_condition": bool(normal["bound_metrics"]["exact_zero_error_condition_2R_test_lt_d_sep"]),
        },
    }


def analyse_single_model(
    *,
    model_name: str,
    model: FFNN,
    metadata: dict[str, Any],
    train_loader: DataLoader,
    test_loader: DataLoader,
    code_mode: str,
    query_block_size: int,
    bank_block_size: int,
    device: torch.device,
) -> dict[str, Any]:
    log(f"[{model_name}] extracting train codes ({code_mode})")
    train_bundle = extract_codes_and_predictions(model, train_loader, device, code_mode)
    log(f"[{model_name}] extracting test codes ({code_mode})")
    test_bundle = extract_codes_and_predictions(model, test_loader, device, code_mode)

    train_codes = train_bundle["codes"]
    train_labels = train_bundle["labels"]
    test_codes = test_bundle["codes"]
    test_labels = test_bundle["labels"]
    if not isinstance(train_codes, torch.Tensor) or not isinstance(train_labels, torch.Tensor):
        raise RuntimeError("Unexpected train bundle types")
    if not isinstance(test_codes, torch.Tensor) or not isinstance(test_labels, torch.Tensor):
        raise RuntimeError("Unexpected test bundle types")

    bound_metrics = compute_bound_metrics(
        train_codes=train_codes,
        train_labels=train_labels,
        test_codes=test_codes,
        test_labels=test_labels,
        num_classes=10,
        query_block_size=query_block_size,
        bank_block_size=bank_block_size,
        device=device,
    )

    return {
        "metadata": metadata,
        "code_mode": code_mode,
        "train_size": int(train_codes.size(0)),
        "test_size": int(test_codes.size(0)),
        "model_accuracy": {
            "train": float(train_bundle["accuracy"]),
            "test": float(test_bundle["accuracy"]),
        },
        "bound_metrics": bound_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute exact sign-code 1-NN Hamming bound quantities for reg10 vs normal SVHN SiLU FFNNs."
    )
    parser.add_argument("--reg10-checkpoint", default=str(DEFAULT_REG10_CHECKPOINT))
    parser.add_argument("--normal-checkpoint", default=str(DEFAULT_NORMAL_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--device", default="")
    parser.add_argument("--code-mode", choices=["last_layer", "all_hidden"], default="last_layer")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--query-block-size", type=int, default=512)
    parser.add_argument("--bank-block-size", type=int, default=0)
    parser.add_argument("--normal-train-subset-size", type=int, default=0)
    parser.add_argument("--normal-train-subset-seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    reg10_checkpoint = Path(args.reg10_checkpoint).resolve()
    normal_checkpoint = Path(args.normal_checkpoint).resolve()
    output_path = Path(args.output).resolve()
    data_root = Path(args.data_root).resolve()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    log(f"device={device}")
    log(f"data_root={data_root}")
    log(f"reg10_checkpoint={reg10_checkpoint}")
    log(f"normal_checkpoint={normal_checkpoint}")

    reg10_model, reg10_meta = load_reg10_model(reg10_checkpoint, device)
    normal_model, normal_meta = load_gate_stab_model(
        normal_checkpoint,
        device,
        normal_train_subset_size=int(args.normal_train_subset_size),
        normal_train_subset_seed=int(args.normal_train_subset_seed),
    )

    if reg10_meta["dataset"] != "svhn" or normal_meta["dataset"] != "svhn":
        raise ValueError("This script currently supports the SVHN comparison only.")

    train_full = make_svhn_dataset("train", data_root)
    test_full = make_svhn_dataset("test", data_root)

    reg10_train_ds = sample_subset(train_full, int(reg10_meta["train_subset_size"]), int(reg10_meta["train_subset_seed"]))
    if int(args.normal_train_subset_size) > 0:
        normal_train_ds = sample_subset(train_full, int(args.normal_train_subset_size), int(args.normal_train_subset_seed))
    else:
        normal_train_ds = train_full

    reg10_train_loader = build_loader(reg10_train_ds, args.batch_size, args.num_workers)
    normal_train_loader = build_loader(normal_train_ds, args.batch_size, args.num_workers)
    test_loader = build_loader(test_full, args.batch_size, args.num_workers)

    reg10_meta["train_selection_mode"] = "sample_subset"
    normal_meta["train_selection_mode"] = normal_meta.get("train_selection_mode", "full_train")

    reg10_result = analyse_single_model(
        model_name="reg10",
        model=reg10_model,
        metadata=reg10_meta,
        train_loader=reg10_train_loader,
        test_loader=test_loader,
        code_mode=args.code_mode,
        query_block_size=args.query_block_size,
        bank_block_size=args.bank_block_size,
        device=device,
    )

    normal_result = analyse_single_model(
        model_name="normal",
        model=normal_model,
        metadata=normal_meta,
        train_loader=normal_train_loader,
        test_loader=test_loader,
        code_mode=args.code_mode,
        query_block_size=args.query_block_size,
        bank_block_size=args.bank_block_size,
        device=device,
    )

    payload = {
        "created_at": timestamp(),
        "device": str(device),
        "data_root": str(data_root),
        "notes": [
            "Distances are unnormalized Hamming counts in sign-code bits; normalized fractions are also reported.",
            "1-NN test accuracy is reported as a lower/upper interval because exact Hamming ties are tracked explicitly.",
            "The reg10 bank uses the exact correlation_fig seeded 50k SVHN subset from seed=0.",
            "The normal bank uses the full SVHN train set unless --normal-train-subset-size is provided.",
        ],
        "models": {
            "reg10": reg10_result,
            "normal": normal_result,
        },
        "comparison": compare_metrics(reg10_result, normal_result),
    }
    atomic_write_json(output_path, payload)
    log(f"wrote {output_path}")


if __name__ == "__main__":
    main()
