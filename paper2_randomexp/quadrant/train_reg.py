from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FFNN_REG_DIR = PROJECT_ROOT / "FFNN_reg"
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from metrics import (  # noqa: E402
    MetricConfig,
    MetricState,
    build_fixed_subset_loader,
    build_sharpness_loader,
    compute_all_metrics,
)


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

    def forward_with_preactivations(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        x = x.view(x.size(0), -1)
        preactivations: List[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            preactivations.append(z)
            x = apply_activation(z, self.activation)
        return self.output_layer(x), preactivations


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {path}")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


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
    tensor = transforms.ToTensor()
    if dataset == "mnist":
        return tensor, tensor, 28 * 28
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
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reg10_strength: float,
) -> tuple[float | None, float | None]:
    if epoch % n_eval != 0 and epoch != epochs:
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


def parse_hidden_dim_values(config: dict[str, Any]) -> list[int]:
    raw = config.get("hidden_dims", config.get("hidden_dim"))
    if isinstance(raw, int):
        values = [raw]
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("hidden_dims must not be empty")
        if text.startswith("[") and text.endswith("]"):
            parsed = yaml.safe_load(text)
            if not isinstance(parsed, list):
                raise ValueError("hidden_dims bracket syntax must decode to a list")
            values = [int(item) for item in parsed]
        else:
            values = [int(part.strip()) for part in text.split(",") if part.strip()]
    elif isinstance(raw, list):
        values = [int(item) for item in raw]
    else:
        raise ValueError("hidden_dims/hidden_dim must be an int, list, or comma-separated string")

    if not values:
        raise ValueError("hidden_dims resolved to an empty list")
    if any(value <= 0 for value in values):
        raise ValueError(f"hidden_dims must be positive, got {values}")

    deduped: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def append_suffix(output_path: Path | None, suffix: str) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")


def resolve_model_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_suffix(".pt")


def resolve_split_indices_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_split_indices.json")


def resolve_quadrant_plot_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_quadrant_analysis.png")


def resolve_width_summary_plot_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_width_summary.png")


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


def majority_vote_from_labels(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    counts.scatter_add_(1, neighbor_labels, torch.ones_like(neighbor_labels, dtype=torch.int32))
    return counts.argmax(dim=1)


@torch.no_grad()
def collect_gate_codes(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model.eval()
    final_codes: list[torch.Tensor] = []
    full_codes: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    preds_all: list[torch.Tensor] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, preacts = model.forward_with_preactivations(x)
        final_sign = (preacts[-1] >= 0).to(torch.int8).cpu()
        full_sign = torch.cat([(layer_preact >= 0).to(torch.int8) for layer_preact in preacts], dim=1).cpu()
        final_codes.append(final_sign)
        full_codes.append(full_sign)
        labels_all.append(y.cpu().to(torch.long))
        preds_all.append(logits.argmax(dim=1).cpu().to(torch.long))

    return {
        "final_codes": torch.cat(final_codes, dim=0),
        "full_codes": torch.cat(full_codes, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "predictions": torch.cat(preds_all, dim=0),
    }


def compute_knn_accuracy(
    bank_features: torch.Tensor,
    bank_labels: torch.Tensor,
    query_features: torch.Tensor,
    query_labels: torch.Tensor,
    *,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    leave_one_out: bool,
) -> float:
    if bank_features.ndim != 2 or query_features.ndim != 2:
        raise ValueError("kNN features must be rank-2 tensors")

    effective_k = max(1, min(int(k), int(bank_features.size(0)) - (1 if leave_one_out else 0)))
    if effective_k <= 0:
        return 0.0

    compute_device = device if device.type == "cuda" else torch.device("cpu")
    compute_dtype = torch.float16 if compute_device.type == "cuda" else torch.float32
    num_classes = int(bank_labels.max().item()) + 1
    bank_labels_device = bank_labels.to(device=compute_device, dtype=torch.long, non_blocking=True)
    total_correct = 0
    total_count = 0
    query_count = int(query_features.size(0))
    bank_count = int(bank_features.size(0))

    for query_start in range(0, query_count, test_chunk_size):
        query_end = min(query_start + test_chunk_size, query_count)
        query_chunk = query_features[query_start:query_end].to(device=compute_device, dtype=compute_dtype, non_blocking=True)
        best_scores = torch.full((query_chunk.size(0), effective_k), -float("inf"), device=compute_device)
        best_labels = torch.zeros((query_chunk.size(0), effective_k), device=compute_device, dtype=torch.long)

        for bank_start in range(0, bank_count, train_block_size):
            bank_end = min(bank_start + train_block_size, bank_count)
            bank_chunk = bank_features[bank_start:bank_end].to(device=compute_device, dtype=compute_dtype, non_blocking=True)
            scores = (query_chunk @ bank_chunk.T).to(torch.float32)

            if leave_one_out and query_features.data_ptr() == bank_features.data_ptr():
                overlap_start = max(query_start, bank_start)
                overlap_end = min(query_end, bank_end)
                if overlap_start < overlap_end:
                    diag_rows = torch.arange(overlap_start, overlap_end, device=compute_device) - query_start
                    diag_cols = torch.arange(overlap_start, overlap_end, device=compute_device) - bank_start
                    scores[diag_rows, diag_cols] = -float("inf")

            candidate_labels = bank_labels_device[bank_start:bank_end].unsqueeze(0).expand(query_chunk.size(0), -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(
                merged_scores,
                k=effective_k,
                dim=1,
                largest=True,
                sorted=True,
            )
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)

        predictions = majority_vote_from_labels(best_labels, num_classes=num_classes)
        targets = query_labels[query_start:query_end].to(device=compute_device, dtype=torch.long, non_blocking=True)
        total_correct += int((predictions == targets).sum().item())
        total_count += int(targets.numel())

    return total_correct / max(total_count, 1)


def pack_binary_codes(codes: torch.Tensor) -> np.ndarray:
    codes_np = codes.numpy().astype(np.uint8, copy=False)
    return np.packbits(codes_np, axis=1)


def summarize_quadrants_by_class(codes: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, object]:
    packed_codes = pack_binary_codes(codes)
    labels_np = labels.numpy()
    counts_per_class: list[int] = []
    total_points_per_class: list[int] = []
    mean_points_per_quadrant_per_class: list[float] = []
    max_points_per_quadrant_per_class: list[int] = []

    for cls in range(num_classes):
        cls_mask = labels_np == cls
        cls_codes = packed_codes[cls_mask]
        total_points = int(cls_mask.sum())
        total_points_per_class.append(total_points)
        if cls_codes.shape[0] == 0:
            counts_per_class.append(0)
            mean_points_per_quadrant_per_class.append(0.0)
            max_points_per_quadrant_per_class.append(0)
            continue
        _, unique_counts = np.unique(cls_codes, axis=0, return_counts=True)
        counts_per_class.append(int(unique_counts.size))
        mean_points_per_quadrant_per_class.append(float(unique_counts.mean()))
        max_points_per_quadrant_per_class.append(int(unique_counts.max()))

    return {
        "distinct_quadrants_per_class": counts_per_class,
        "points_per_class": total_points_per_class,
        "mean_points_per_quadrant_per_class": mean_points_per_quadrant_per_class,
        "max_points_per_quadrant_per_class": max_points_per_quadrant_per_class,
        "total_distinct_quadrants": int(np.unique(packed_codes, axis=0).shape[0]),
    }


def pairwise_distance_sample(
    codes: torch.Tensor,
    labels: torch.Tensor,
    *,
    same_class: bool,
    max_pairs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    labels_np = labels.numpy()
    unique_classes = [int(cls) for cls in np.unique(labels_np).tolist()]
    pieces: list[np.ndarray] = []
    pair_budget = max_pairs

    if same_class:
        for cls in unique_classes:
            cls_idx = np.flatnonzero(labels_np == cls)
            if cls_idx.size < 2:
                continue
            sample_size = min(pair_budget, cls_idx.size * max(cls_idx.size - 1, 1))
            left = rng.choice(cls_idx, size=sample_size, replace=True)
            right = rng.choice(cls_idx, size=sample_size, replace=True)
            different = left != right
            if not np.any(different):
                continue
            left = left[different]
            right = right[different]
            dist = (codes[left] != codes[right]).to(torch.float32).mean(dim=1).numpy()
            pieces.append(dist)
    else:
        for idx, cls_a in enumerate(unique_classes):
            idx_a = np.flatnonzero(labels_np == cls_a)
            if idx_a.size == 0:
                continue
            for cls_b in unique_classes[idx + 1 :]:
                idx_b = np.flatnonzero(labels_np == cls_b)
                if idx_b.size == 0:
                    continue
                sample_size = min(pair_budget, idx_a.size * idx_b.size)
                left = rng.choice(idx_a, size=sample_size, replace=True)
                right = rng.choice(idx_b, size=sample_size, replace=True)
                dist = (codes[left] != codes[right]).to(torch.float32).mean(dim=1).numpy()
                pieces.append(dist)

    if not pieces:
        return np.zeros(0, dtype=np.float32)
    merged = np.concatenate(pieces, axis=0)
    if merged.size > max_pairs:
        select = rng.choice(merged.size, size=max_pairs, replace=False)
        merged = merged[select]
    return merged.astype(np.float32, copy=False)


def summarize_distance_distribution(samples: np.ndarray) -> dict[str, float | int | None]:
    if samples.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "p10": None,
            "p90": None,
        }
    return {
        "count": int(samples.size),
        "mean": float(samples.mean()),
        "std": float(samples.std()),
        "median": float(np.median(samples)),
        "p10": float(np.quantile(samples, 0.10)),
        "p90": float(np.quantile(samples, 0.90)),
    }


def analyze_quadrants(
    model: FFNN,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
) -> dict[str, object]:
    train_bundle = collect_gate_codes(model, train_loader, device)
    test_bundle = collect_gate_codes(model, test_loader, device)
    knn_k = int(config.get("quadrant_knn_k", 15))
    knn_test_chunk_size = int(config.get("quadrant_knn_test_chunk_size", 1024))
    knn_train_block_size = int(config.get("quadrant_knn_train_block_size", 8192))
    distance_pairs = int(config.get("quadrant_distance_max_pairs", 20000))
    num_classes = int(model.num_classes)
    rng = np.random.default_rng(int(config["seed"]) + 3000 + int(config["hidden_dim"]))
    train_summary = summarize_quadrants_by_class(train_bundle["full_codes"], train_bundle["labels"], num_classes=num_classes)
    test_summary = summarize_quadrants_by_class(test_bundle["full_codes"], test_bundle["labels"], num_classes=num_classes)

    def signed_features(codes: torch.Tensor) -> torch.Tensor:
        return codes.to(torch.float32).mul_(2.0).sub_(1.0)

    train_final_features = signed_features(train_bundle["final_codes"].clone())
    test_final_features = signed_features(test_bundle["final_codes"].clone())
    train_full_features = signed_features(train_bundle["full_codes"].clone())
    test_full_features = signed_features(test_bundle["full_codes"].clone())

    final_train_acc = compute_knn_accuracy(
        train_final_features,
        train_bundle["labels"],
        train_final_features,
        train_bundle["labels"],
        k=knn_k,
        device=device,
        test_chunk_size=knn_test_chunk_size,
        train_block_size=knn_train_block_size,
        leave_one_out=True,
    )
    final_test_acc = compute_knn_accuracy(
        train_final_features,
        train_bundle["labels"],
        test_final_features,
        test_bundle["labels"],
        k=knn_k,
        device=device,
        test_chunk_size=knn_test_chunk_size,
        train_block_size=knn_train_block_size,
        leave_one_out=False,
    )
    full_train_acc = compute_knn_accuracy(
        train_full_features,
        train_bundle["labels"],
        train_full_features,
        train_bundle["labels"],
        k=knn_k,
        device=device,
        test_chunk_size=knn_test_chunk_size,
        train_block_size=knn_train_block_size,
        leave_one_out=True,
    )
    full_test_acc = compute_knn_accuracy(
        train_full_features,
        train_bundle["labels"],
        test_full_features,
        test_bundle["labels"],
        k=knn_k,
        device=device,
        test_chunk_size=knn_test_chunk_size,
        train_block_size=knn_train_block_size,
        leave_one_out=False,
    )

    train_within = pairwise_distance_sample(
        train_bundle["full_codes"],
        train_bundle["labels"],
        same_class=True,
        max_pairs=distance_pairs,
        rng=rng,
    )
    train_between = pairwise_distance_sample(
        train_bundle["full_codes"],
        train_bundle["labels"],
        same_class=False,
        max_pairs=distance_pairs,
        rng=rng,
    )
    test_within = pairwise_distance_sample(
        test_bundle["full_codes"],
        test_bundle["labels"],
        same_class=True,
        max_pairs=distance_pairs,
        rng=rng,
    )
    test_between = pairwise_distance_sample(
        test_bundle["full_codes"],
        test_bundle["labels"],
        same_class=False,
        max_pairs=distance_pairs,
        rng=rng,
    )

    return {
        "knn_k": knn_k,
        "final_layer_gate_knn": {
            "train_accuracy": final_train_acc,
            "train_error": 1.0 - final_train_acc,
            "test_accuracy": final_test_acc,
            "test_error": 1.0 - final_test_acc,
            "feature_dim": int(train_bundle["final_codes"].size(1)),
        },
        "full_layer_gate_knn": {
            "train_accuracy": full_train_acc,
            "train_error": 1.0 - full_train_acc,
            "test_accuracy": full_test_acc,
            "test_error": 1.0 - full_test_acc,
            "feature_dim": int(train_bundle["full_codes"].size(1)),
        },
        "train": {
            "quadrant_counts": train_summary,
            "quadrant_distances": {
                "within_class": summarize_distance_distribution(train_within),
                "between_class": summarize_distance_distribution(train_between),
            },
        },
        "test": {
            "quadrant_counts": test_summary,
            "quadrant_distances": {
                "within_class": summarize_distance_distribution(test_within),
                "between_class": summarize_distance_distribution(test_between),
            },
        },
        "plot_data": {
            "train_distinct_quadrants_per_class": list(train_summary["distinct_quadrants_per_class"]),
            "test_distinct_quadrants_per_class": list(test_summary["distinct_quadrants_per_class"]),
            "train_within_distances": train_within.tolist(),
            "train_between_distances": train_between.tolist(),
            "test_within_distances": test_within.tolist(),
            "test_between_distances": test_between.tolist(),
        },
    }


def save_quadrant_analysis_plot(
    output_path: Path,
    quadrant_analysis: dict[str, object],
    *,
    width: int,
    seed: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_data = dict(quadrant_analysis["plot_data"])
    train_counts = np.asarray(plot_data["train_distinct_quadrants_per_class"], dtype=np.float32)
    test_counts = np.asarray(plot_data["test_distinct_quadrants_per_class"], dtype=np.float32)
    train_within = np.asarray(plot_data["train_within_distances"], dtype=np.float32)
    train_between = np.asarray(plot_data["train_between_distances"], dtype=np.float32)
    test_within = np.asarray(plot_data["test_within_distances"], dtype=np.float32)
    test_between = np.asarray(plot_data["test_between_distances"], dtype=np.float32)

    classes = np.arange(train_counts.size)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Quadrant Analysis | width={width} seed={seed}", fontsize=14)

    axes[0, 0].bar(classes, train_counts, color="#355070")
    axes[0, 0].set_title("Train: distinct quadrants per class")
    axes[0, 0].set_xlabel("Class")
    axes[0, 0].set_ylabel("Distinct quadrants")
    axes[0, 0].set_xticks(classes)

    axes[0, 1].bar(classes, test_counts, color="#6d597a")
    axes[0, 1].set_title("Test: distinct quadrants per class")
    axes[0, 1].set_xlabel("Class")
    axes[0, 1].set_ylabel("Distinct quadrants")
    axes[0, 1].set_xticks(classes)

    bins = np.linspace(0.0, 1.0, 31)
    axes[1, 0].hist(train_within, bins=bins, alpha=0.6, label="within class", color="#2a9d8f", density=True)
    axes[1, 0].hist(train_between, bins=bins, alpha=0.6, label="between class", color="#e76f51", density=True)
    axes[1, 0].set_title("Train: normalized Hamming distance")
    axes[1, 0].set_xlabel("Distance")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend()

    axes[1, 1].hist(test_within, bins=bins, alpha=0.6, label="within class", color="#2a9d8f", density=True)
    axes[1, 1].hist(test_between, bins=bins, alpha=0.6, label="between class", color="#e76f51", density=True)
    axes[1, 1].set_title("Test: normalized Hamming distance")
    axes[1, 1].set_xlabel("Distance")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_result_payload(
    *,
    train_accuracy: float | None,
    test_accuracy: float | None,
    reg10_strength: float,
    split_indices_output_path: Path | None,
    metrics_history: list[dict[str, object]],
    final_metrics: dict[str, object] | None,
    quadrant_analysis: dict[str, object] | None,
    quadrant_plot_path: Path | None,
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, object]:
    return {
        "hidden_dim": int(config["hidden_dim"]),
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "train_error": (1.0 - train_accuracy) if train_accuracy is not None else None,
        "test_error": (1.0 - test_accuracy) if test_accuracy is not None else None,
        "reg10_strength": reg10_strength,
        "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
        "quadrant_plot_path": str(quadrant_plot_path) if quadrant_plot_path is not None else None,
        "quadrant_analysis": quadrant_analysis,
        "metrics_history": metrics_history,
        "final_metrics": final_metrics,
        "config_path": str(config_path.resolve()),
        "config": config,
    }


def save_width_summary_plot(output_path: Path, runs: Sequence[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    widths = [int(run["hidden_dim"]) for run in runs]
    train_errors = [float(run["train_error"]) for run in runs]
    test_errors = [float(run["test_error"]) for run in runs]
    final_knn_errors = [float(run["quadrant_analysis"]["final_layer_gate_knn"]["test_error"]) for run in runs]
    full_knn_errors = [float(run["quadrant_analysis"]["full_layer_gate_knn"]["test_error"]) for run in runs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(widths, train_errors, marker="o", linewidth=2.0, color="#355070", label="train error")
    axes[0].plot(widths, test_errors, marker="o", linewidth=2.0, color="#e56b6f", label="test error")
    axes[0].set_title("Model Error vs Width")
    axes[0].set_xlabel("Width")
    axes[0].set_ylabel("Error")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(widths, final_knn_errors, marker="o", linewidth=2.0, color="#6d597a", label="final-layer gate-kNN")
    axes[1].plot(widths, full_knn_errors, marker="o", linewidth=2.0, color="#2a9d8f", label="full-layer gate-kNN")
    axes[1].set_title("Gate-kNN Test Error vs Width")
    axes[1].set_xlabel("Width")
    axes[1].set_ylabel("Test error")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    metric_loader = None
    sharpness_loader = None
    metric_state = MetricState()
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
    use_reg10 = bool(config["reg10"])
    reg10_layers = parse_reg10_layers(str(config["reg10_layers"]), int(config["depth"])) if use_reg10 else []
    epochs = int(config["epochs"])
    n_eval = int(config["n_eval"])
    n_metric = int(metric_config.n_metric)
    train_acc = None
    test_acc = None
    quadrant_analysis = None
    output_json = str(config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None
    model_output_path = resolve_model_output_path(output_path)
    split_indices_output_path = resolve_split_indices_output_path(output_path)
    quadrant_plot_output_path = resolve_quadrant_plot_output_path(output_path)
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
                    logits, preacts = model.forward_with_preactivations(x)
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
            model=model,
            train_loader=train_eval_loader,
            test_loader=test_loader,
            device=device,
            reg10_strength=reg10_strength,
        )
        if maybe_train_acc is not None:
            train_acc = maybe_train_acc
            test_acc = maybe_test_acc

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
                        metrics_history=metrics_history,
                        final_metrics=final_metrics,
                        quadrant_analysis=quadrant_analysis,
                        quadrant_plot_path=quadrant_plot_output_path,
                        config=config,
                        config_path=config_path,
                    )
                    write_result_json(output_path, interim_result)

    if train_acc is None or test_acc is None:
        train_acc = evaluate(model, train_eval_loader, device)
        test_acc = evaluate(model, test_loader, device)

    quadrant_analysis = analyze_quadrants(
        model=model,
        train_loader=train_eval_loader,
        test_loader=test_loader,
        device=device,
        config=config,
    )
    if quadrant_plot_output_path is not None:
        save_quadrant_analysis_plot(
            quadrant_plot_output_path,
            quadrant_analysis,
            width=int(config["hidden_dim"]),
            seed=int(config["seed"]),
        )

    final_reg10_strength = compute_reg10_strength(epochs, config, use_reg10) if use_reg10 else 0.0
    result = build_result_payload(
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        reg10_strength=final_reg10_strength,
        split_indices_output_path=split_indices_output_path,
        metrics_history=metrics_history,
        final_metrics=final_metrics,
        quadrant_analysis=quadrant_analysis,
        quadrant_plot_path=quadrant_plot_output_path,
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

    print(
        json.dumps(
            {
                "seed": int(config["seed"]),
                "hidden_dim": int(config["hidden_dim"]),
                "train_error": result["train_error"],
                "test_error": result["test_error"],
                "final_layer_gate_knn_test_error": quadrant_analysis["final_layer_gate_knn"]["test_error"],
                "full_layer_gate_knn_test_error": quadrant_analysis["full_layer_gate_knn"]["test_error"],
            }
        ),
        flush=True,
    )
    return result


def main() -> None:
    config_path = CONFIG_PATH
    base_config = load_config(config_path)
    seed_values = parse_seed_values(base_config["seed"])
    width_values = parse_hidden_dim_values(base_config)
    multi_seed = len(seed_values) > 1
    multi_width = len(width_values) > 1
    results: list[dict[str, object]] = []
    base_output_json = str(base_config["output_json"]).strip()
    base_output_path = Path(base_output_json) if base_output_json else None

    for seed in seed_values:
        for width in width_values:
            config = dict(base_config)
            config["seed"] = int(seed)
            config["hidden_dim"] = int(width)
            config["hidden_dims"] = width_values

            run_output_path = base_output_path
            if multi_seed:
                run_output_path = append_suffix(run_output_path, f"seed{int(seed)}")
            if multi_width:
                run_output_path = append_suffix(run_output_path, f"width{int(width)}")
            if run_output_path is not None:
                config["output_json"] = str(run_output_path)

            result = run_training(config, config_path)
            results.append(result)

    if base_output_path is not None and (multi_seed or multi_width):
        summary_payload = {
            "config_path": str(config_path.resolve()),
            "seeds": [int(seed) for seed in seed_values],
            "widths": [int(width) for width in width_values],
            "runs": results,
        }
        write_result_json(base_output_path, summary_payload)

        if multi_width and not multi_seed:
            summary_plot_path = resolve_width_summary_plot_output_path(base_output_path)
            if summary_plot_path is not None:
                save_width_summary_plot(summary_plot_path, results)

    if multi_seed or multi_width:
        print(json.dumps({"runs": results}))


if __name__ == "__main__":
    main()
