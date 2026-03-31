from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from models_analysis import AnalysisFFNN, apply_activation, build_model_from_checkpoint_dict


KNN_MAX_TEMP_DISTANCE_BYTES = 512 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Research-style adversarial analysis for FFNN checkpoints: gate-code extraction, "
            "gate-kNN probes, adversarial sweeps, conditional failure partitions, and repair interventions."
        )
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--knn-k", type=int, default=25)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--attack-target-count", type=int, default=512)
    parser.add_argument("--attack-eps-list", type=str, default="0.0,0.01568627450980392,0.03137254901960784")
    parser.add_argument("--alpha-scale", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=400)
    parser.add_argument("--intervention-max-examples", type=int, default=256)
    parser.add_argument("--knn-test-chunk-size", type=int, default=128)
    parser.add_argument("--knn-train-block-size", type=int, default=4096)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(raw: str) -> torch.device:
    if raw == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(raw)


def parse_float_list(raw: str) -> list[float]:
    values = [float(item.strip()) for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("Expected a non-empty comma-separated float list")
    return values


def resolve_output_dir(checkpoint_path: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    return (checkpoint_path.parent.parent / "adversarial_gate_knn" / checkpoint_path.stem).resolve()


def build_transforms(dataset_name: str) -> tuple[transforms.Compose, transforms.Compose]:
    tensor = transforms.ToTensor()
    return tensor, tensor


def load_base_datasets(dataset_name: str, data_root: Path) -> tuple[Dataset, Dataset]:
    train_tf, test_tf = build_transforms(dataset_name)
    if dataset_name == "mnist":
        train_ds = datasets.MNIST(root=str(data_root), train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=str(data_root), train=False, transform=test_tf, download=True)
    elif dataset_name == "svhn":
        train_ds = datasets.SVHN(root=str(data_root), split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=str(data_root), split="test", transform=test_tf, download=True)
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'")
    return train_ds, test_ds


def resolve_auxiliary_path(checkpoint_path: Path, configured_path: str | None) -> Path | None:
    if not configured_path:
        return None
    candidate = Path(configured_path)
    if candidate.is_absolute():
        return candidate
    relative_to_checkpoint = checkpoint_path.parent / candidate
    if relative_to_checkpoint.exists():
        return relative_to_checkpoint
    return (Path.cwd() / candidate).resolve()


def load_split_indices(checkpoint_path: Path, checkpoint: dict[str, Any]) -> tuple[list[int] | None, list[int] | None]:
    configured = checkpoint.get("split_indices_path")
    if configured is None:
        return None, None
    split_path = resolve_auxiliary_path(checkpoint_path, str(configured))
    if split_path is None or not split_path.exists():
        return None, None
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_indices = payload.get("train_indices")
    test_indices = payload.get("test_indices")
    return (
        list(map(int, train_indices)) if train_indices is not None else None,
        list(map(int, test_indices)) if test_indices is not None else None,
    )


def maybe_apply_indices(dataset: Dataset, indices: list[int] | None) -> Dataset:
    if indices is None:
        return dataset
    return Subset(dataset, indices)


def choose_random_subset(dataset: Dataset, subset_size: int | None, seed: int) -> Dataset:
    if subset_size is None or subset_size >= len(dataset):
        return dataset
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    return Subset(dataset, sorted(indices[:subset_size]))


def build_loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def infer_dataset_name(checkpoint: dict[str, Any]) -> str:
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing 'config'")
    dataset_name = str(config.get("dataset", "svhn")).strip().lower()
    if dataset_name not in {"mnist", "svhn"}:
        raise ValueError(f"Unsupported dataset '{dataset_name}' in checkpoint config")
    return dataset_name


def infer_data_root(checkpoint_path: Path, checkpoint: dict[str, Any]) -> Path:
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing 'config'")
    raw = config.get("data_root")
    if raw is None:
        raise ValueError("Checkpoint config is missing 'data_root'")
    candidate = Path(str(raw))
    if candidate.is_absolute():
        return candidate
    relative_to_checkpoint = (checkpoint_path.parent / candidate).resolve()
    if relative_to_checkpoint.exists():
        return relative_to_checkpoint
    return (Path.cwd() / candidate).resolve()


def softmax_margin(logits: torch.Tensor) -> torch.Tensor:
    top2 = torch.topk(logits, k=2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def true_class_margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    true_logits = logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, labels.unsqueeze(1), -torch.inf)
    best_other = masked.max(dim=1).values
    return true_logits - best_other


@torch.no_grad()
def extract_gate_dataset(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
    collect_inputs: bool,
    collect_logits: bool,
) -> dict[str, Any]:
    labels_parts: list[torch.Tensor] = []
    logits_parts: list[torch.Tensor] = []
    preds_parts: list[torch.Tensor] = []
    margins_parts: list[torch.Tensor] = []
    true_margin_parts: list[torch.Tensor] = []
    gate_last_parts: list[torch.Tensor] = []
    gate_full_parts: list[torch.Tensor] = []
    sign_last_parts: list[torch.Tensor] = []
    sign_full_parts: list[torch.Tensor] = []
    mag_last_parts: list[torch.Tensor] = []
    mag_full_parts: list[torch.Tensor] = []
    inputs_parts: list[torch.Tensor] = []
    gate_layers_parts: list[list[torch.Tensor]] | None = None

    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        artifacts = model.forward_with_analysis(x)
        logits = artifacts.logits
        gate_layers = [layer.gate_feature.to(torch.uint8).flatten(start_dim=1).detach().cpu() for layer in artifacts.layers]
        sign_layers = [((layer.signed_gate > 0).to(torch.uint8)).flatten(start_dim=1).detach().cpu() for layer in artifacts.layers]
        mag_layers = [layer.magnitude.detach().cpu() for layer in artifacts.layers]

        if gate_layers_parts is None:
            gate_layers_parts = [[] for _ in range(len(gate_layers))]
        for layer_idx, gate_layer in enumerate(gate_layers):
            gate_layers_parts[layer_idx].append(gate_layer)

        labels_parts.append(y.detach().cpu())
        preds_parts.append(logits.argmax(dim=1).detach().cpu())
        margins_parts.append(softmax_margin(logits).detach().cpu())
        true_margin_parts.append(true_class_margin(logits, y).detach().cpu())
        gate_last_parts.append(gate_layers[-1])
        gate_full_parts.append(torch.cat(gate_layers, dim=1))
        sign_last_parts.append(sign_layers[-1])
        sign_full_parts.append(torch.cat(sign_layers, dim=1))
        mag_last_parts.append(mag_layers[-1].flatten(start_dim=1))
        mag_full_parts.append(torch.cat([layer.flatten(start_dim=1) for layer in mag_layers], dim=1))
        if collect_inputs:
            inputs_parts.append(x.detach().cpu())
        if collect_logits:
            logits_parts.append(logits.detach().cpu())

    payload: dict[str, Any] = {
        "labels": torch.cat(labels_parts, dim=0).numpy().astype(np.int64, copy=False),
        "nn_predictions": torch.cat(preds_parts, dim=0).numpy().astype(np.int64, copy=False),
        "nn_top_margin": torch.cat(margins_parts, dim=0).numpy().astype(np.float32, copy=False),
        "nn_true_margin": torch.cat(true_margin_parts, dim=0).numpy().astype(np.float32, copy=False),
        "gate_last": torch.cat(gate_last_parts, dim=0).numpy().astype(np.uint8, copy=False),
        "gate_full": torch.cat(gate_full_parts, dim=0).numpy().astype(np.uint8, copy=False),
        "sign_last": torch.cat(sign_last_parts, dim=0).numpy().astype(np.uint8, copy=False),
        "sign_full": torch.cat(sign_full_parts, dim=0).numpy().astype(np.uint8, copy=False),
        "mag_last": torch.cat(mag_last_parts, dim=0).numpy().astype(np.float32, copy=False),
        "mag_full": torch.cat(mag_full_parts, dim=0).numpy().astype(np.float32, copy=False),
        "gate_layers": [
            torch.cat(parts, dim=0).numpy().astype(np.uint8, copy=False)
            for parts in (gate_layers_parts or [])
        ],
    }
    if collect_inputs:
        payload["inputs"] = torch.cat(inputs_parts, dim=0).numpy().astype(np.float32, copy=False)
    if collect_logits:
        payload["logits"] = torch.cat(logits_parts, dim=0).numpy().astype(np.float32, copy=False)
    return payload


def collect_attack_subset(
    model: AnalysisFFNN,
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    target_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = build_loader(dataset, batch_size=batch_size, num_workers=num_workers, device=device)
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            preds = model(x).argmax(dim=1)
            mask = preds.eq(y)
            if not mask.any():
                continue
            xs.append(x[mask].detach().cpu())
            ys.append(y[mask].detach().cpu())
            if sum(chunk.size(0) for chunk in ys) >= target_count:
                break
    if not ys:
        raise RuntimeError("No correctly classified clean examples were available to attack")
    return torch.cat(xs, dim=0)[:target_count], torch.cat(ys, dim=0)[:target_count]


def pgd_attack(
    model: AnalysisFFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    random_start: bool,
) -> torch.Tensor:
    if eps <= 0.0 or steps <= 0:
        return x.detach().clone()
    model.eval()
    x_orig = x.detach()
    if random_start:
        x_adv = (x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)).clamp(0.0, 1.0)
    else:
        x_adv = x_orig.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = (x_orig + delta).clamp(0.0, 1.0)
    return x_adv.detach()


def adjust_knn_block_sizes(
    test_examples: int,
    train_examples: int,
    requested_test_chunk_size: int,
    requested_train_block_size: int,
    dtype_bytes: int,
) -> tuple[int, int]:
    test_chunk_size = max(1, min(int(requested_test_chunk_size), int(test_examples)))
    train_block_size = max(1, min(int(requested_train_block_size), int(train_examples)))
    max_entries = max(1, KNN_MAX_TEMP_DISTANCE_BYTES // max(dtype_bytes, 1))
    if test_chunk_size * train_block_size <= max_entries:
        return test_chunk_size, train_block_size
    test_chunk_size = min(test_chunk_size, max_entries)
    train_block_size = max(1, min(train_block_size, max_entries // max(test_chunk_size, 1)))
    if test_chunk_size * train_block_size <= max_entries:
        return test_chunk_size, train_block_size
    test_chunk_size = max(1, min(test_chunk_size, int(max_entries**0.5)))
    train_block_size = max(1, min(train_block_size, max_entries // test_chunk_size))
    return test_chunk_size, train_block_size


def majority_vote_from_neighbor_labels(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros((neighbor_labels.size(0), num_classes), device=neighbor_labels.device, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, torch.ones_like(neighbor_labels, dtype=torch.int32))
    return counts.argmax(dim=1)


def knn_predict_with_details(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    k: int,
    device: torch.device,
    requested_test_chunk_size: int,
    requested_train_block_size: int,
) -> dict[str, np.ndarray]:
    effective_k = max(1, min(int(k), int(train_features.shape[0])))
    test_chunk_size, train_block_size = adjust_knn_block_sizes(
        test_examples=test_features.shape[0],
        train_examples=train_features.shape[0],
        requested_test_chunk_size=requested_test_chunk_size,
        requested_train_block_size=requested_train_block_size,
        dtype_bytes=4,
    )
    train_labels_tensor = torch.as_tensor(train_labels, device=device, dtype=torch.long)
    num_classes = int(np.max(train_labels)) + 1
    all_predictions: list[np.ndarray] = []
    all_vote_margins: list[np.ndarray] = []
    all_nn_same_class: list[np.ndarray] = []
    all_mean_hamming: list[np.ndarray] = []
    for test_start in range(0, test_features.shape[0], test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.shape[0])
        test_chunk = torch.as_tensor(test_features[test_start:test_end], device=device, dtype=torch.float32)
        train_best_distances = torch.full((test_chunk.size(0), effective_k), float("inf"), device=device, dtype=torch.float32)
        train_best_labels = torch.zeros((test_chunk.size(0), effective_k), device=device, dtype=torch.long)
        test_norm = test_chunk.sum(dim=1, dtype=torch.float32)
        for train_start in range(0, train_features.shape[0], train_block_size):
            train_end = min(train_start + train_block_size, train_features.shape[0])
            train_block = torch.as_tensor(train_features[train_start:train_end], device=device, dtype=torch.float32)
            train_norm = train_block.sum(dim=1, dtype=torch.float32)
            distances = test_norm[:, None] + train_norm[None, :] - 2.0 * (test_chunk @ train_block.T)
            distances = distances.clamp_min_(0.0)
            candidate_labels = train_labels_tensor[train_start:train_end].unsqueeze(0).expand(test_chunk.size(0), -1)
            merged_distances = torch.cat([train_best_distances, distances], dim=1)
            merged_labels = torch.cat([train_best_labels, candidate_labels], dim=1)
            topk_distances, topk_indices = torch.topk(
                merged_distances,
                k=effective_k,
                dim=1,
                largest=False,
                sorted=True,
            )
            train_best_distances = topk_distances
            train_best_labels = merged_labels.gather(1, topk_indices)
        predictions = majority_vote_from_neighbor_labels(train_best_labels, num_classes=num_classes)
        counts = torch.zeros((train_best_labels.size(0), num_classes), device=device, dtype=torch.int32)
        counts.scatter_add_(1, train_best_labels, torch.ones_like(train_best_labels, dtype=torch.int32))
        top2 = torch.topk(counts.to(torch.float32), k=min(2, num_classes), dim=1).values
        vote_margin = top2[:, 0] - (top2[:, 1] if top2.size(1) > 1 else 0.0)
        nearest_same = train_best_labels[:, 0]
        all_predictions.append(predictions.detach().cpu().numpy().astype(np.int64, copy=False))
        all_vote_margins.append(vote_margin.detach().cpu().numpy().astype(np.float32, copy=False))
        all_nn_same_class.append(nearest_same.detach().cpu().numpy().astype(np.int64, copy=False))
        all_mean_hamming.append(
            (train_best_distances / max(train_features.shape[1], 1)).detach().cpu().numpy().astype(np.float32, copy=False)
        )
    return {
        "predictions": np.concatenate(all_predictions, axis=0),
        "vote_margin": np.concatenate(all_vote_margins, axis=0),
        "nearest_neighbor_label": np.concatenate(all_nn_same_class, axis=0),
        "mean_neighbor_hamming": np.concatenate([x.mean(axis=1) for x in all_mean_hamming], axis=0),
    }


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    if labels.size == 0:
        return float("nan")
    return float((predictions == labels).mean())


def mean_or_nan(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def confidence_interval_mean(values: np.ndarray, rng: np.random.Generator, num_bootstrap: int) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        value = float(values[0])
        return value, value
    samples = np.empty(num_bootstrap, dtype=np.float64)
    for idx in range(num_bootstrap):
        resample = rng.choice(values, size=values.size, replace=True)
        samples[idx] = float(np.mean(resample))
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def format_pct(value: float) -> str:
    if np.isnan(value):
        return "nan"
    return f"{100.0 * value:.2f}%"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def get_layer_groups(depth: int) -> dict[str, list[int]]:
    split = max(1, depth // 2)
    return {
        "last_only": [depth - 1],
        "early_half": list(range(split)),
        "late_half": list(range(split, depth)),
        "all_layers": list(range(depth)),
    }


def forward_with_activation_overwrite(
    model: AnalysisFFNN,
    x_adv: torch.Tensor,
    clean_cache: Any,
    overwrite_layers: Sequence[int],
) -> torch.Tensor:
    hidden = x_adv.view(x_adv.size(0), -1)
    overwrite = set(int(idx) for idx in overwrite_layers)
    for layer_idx, layer in enumerate(model.hidden_layers):
        preactivation = layer(hidden)
        activation = apply_activation(preactivation, model.activation)
        hidden = clean_cache.layers[layer_idx].activation if layer_idx in overwrite else activation
    return model.output_layer(hidden)


def forward_with_clean_gate_overwrite(
    model: AnalysisFFNN,
    x_adv: torch.Tensor,
    clean_cache: Any,
    overwrite_layers: Sequence[int],
) -> torch.Tensor:
    hidden = x_adv.view(x_adv.size(0), -1)
    overwrite = set(int(idx) for idx in overwrite_layers)
    for layer_idx, layer in enumerate(model.hidden_layers):
        preactivation = layer(hidden)
        if layer_idx in overwrite:
            if model.activation == "relu":
                adv_magnitude = preactivation.abs()
            else:
                adv_magnitude = apply_activation(preactivation, model.activation).abs()
            hidden = model.compose_hidden_from_routing_and_magnitude(clean_cache.layers[layer_idx], adv_magnitude)
        else:
            hidden = apply_activation(preactivation, model.activation)
    return model.output_layer(hidden)


def select_example_subset(mask: np.ndarray, limit: int) -> np.ndarray:
    indices = np.flatnonzero(mask)
    return indices[: min(limit, indices.size)]


def select_tensor_rows(tensor: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    indices = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long)
    return tensor.index_select(0, indices)


@torch.no_grad()
def evaluate_interventions(
    model: AnalysisFFNN,
    clean_x: torch.Tensor,
    adv_x: torch.Tensor,
    labels: torch.Tensor,
    subset_indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    if subset_indices.size == 0:
        return []
    clean_x = clean_x.index_select(0, torch.as_tensor(subset_indices, dtype=torch.long))
    adv_x = adv_x.index_select(0, torch.as_tensor(subset_indices, dtype=torch.long))
    labels = labels.index_select(0, torch.as_tensor(subset_indices, dtype=torch.long))
    groups = get_layer_groups(model.depth)
    rows: list[dict[str, Any]] = []
    for name, layers in groups.items():
        recipient_correct_gate = 0
        recipient_correct_act = 0
        total = 0
        for start in range(0, clean_x.size(0), batch_size):
            end = min(start + batch_size, clean_x.size(0))
            clean_batch = clean_x[start:end].to(device, non_blocking=True)
            adv_batch = adv_x[start:end].to(device, non_blocking=True)
            y_batch = labels[start:end].to(device, non_blocking=True)
            clean_cache = model.forward_with_clean_cache(clean_batch)
            gate_logits = forward_with_clean_gate_overwrite(model, adv_batch, clean_cache, layers)
            act_logits = forward_with_activation_overwrite(model, adv_batch, clean_cache, layers)
            recipient_correct_gate += int((gate_logits.argmax(dim=1) == y_batch).sum().item())
            recipient_correct_act += int((act_logits.argmax(dim=1) == y_batch).sum().item())
            total += int(y_batch.numel())
        rows.append(
            {
                "intervention_group": name,
                "layers": ",".join(str(x + 1) for x in layers),
                "num_examples": total,
                "accuracy_clean_gate_overwrite": float(recipient_correct_gate / max(total, 1)),
                "accuracy_clean_activation_overwrite": float(recipient_correct_act / max(total, 1)),
            }
        )
    return rows


def layerwise_gate_shift_rows(
    clean_gate_layers: Sequence[np.ndarray],
    adv_gate_layers: Sequence[np.ndarray],
    mask_map: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_name, mask in mask_map.items():
        indices = np.flatnonzero(mask)
        for layer_idx, (clean_layer, adv_layer) in enumerate(zip(clean_gate_layers, adv_gate_layers, strict=True), start=1):
            if indices.size == 0:
                mean_shift = float("nan")
            else:
                mean_shift = float(np.mean(clean_layer[indices] != adv_layer[indices]))
            rows.append(
                {
                    "group": group_name,
                    "layer": layer_idx,
                    "mean_hamming_shift": mean_shift,
                }
            )
    return rows


def build_case_masks(labels: np.ndarray, nn_pred: np.ndarray, gate_last_pred: np.ndarray, gate_full_pred: np.ndarray) -> dict[str, np.ndarray]:
    nn_correct = nn_pred == labels
    last_correct = gate_last_pred == labels
    full_correct = gate_full_pred == labels
    return {
        "all_attacked": np.ones_like(nn_correct, dtype=bool),
        "nn_wrong": ~nn_correct,
        "A_nn_wrong_full_correct": (~nn_correct) & full_correct,
        "B_nn_wrong_full_wrong": (~nn_correct) & (~full_correct),
        "C_nn_wrong_full_correct_last_wrong": (~nn_correct) & full_correct & (~last_correct),
        "D_all_wrong": (~nn_correct) & (~full_correct) & (~last_correct),
    }


def build_partition_rows(
    labels: np.ndarray,
    nn_pred: np.ndarray,
    gate_last_pred: np.ndarray,
    gate_full_pred: np.ndarray,
    clean_true_margin: np.ndarray,
    adv_true_margin: np.ndarray,
    gate_last_vote_margin: np.ndarray,
    gate_full_vote_margin: np.ndarray,
    gate_last_shift: np.ndarray,
    gate_full_shift: np.ndarray,
    clean_last_neighbor_same: np.ndarray,
    adv_last_neighbor_same: np.ndarray,
    clean_full_neighbor_same: np.ndarray,
    adv_full_neighbor_same: np.ndarray,
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    masks = build_case_masks(labels, nn_pred, gate_last_pred, gate_full_pred)
    rows: list[dict[str, Any]] = []
    nn_wrong_mask = masks["nn_wrong"]
    for name, mask in masks.items():
        size = int(mask.sum())
        if size == 0:
            row = {
                "group": name,
                "count": 0,
                "fraction_of_adv": "0.00%",
                "nn_accuracy": "nan",
                "gate_last_accuracy": "nan",
                "gate_full_accuracy": "nan",
                "mean_clean_true_margin": "nan",
                "mean_adv_true_margin": "nan",
                "mean_gate_last_vote_margin": "nan",
                "mean_gate_full_vote_margin": "nan",
                "mean_gate_last_shift": "nan",
                "mean_gate_full_shift": "nan",
                "same_clean_last_nn_label_rate": "nan",
                "same_clean_full_nn_label_rate": "nan",
            }
            rows.append(row)
            continue
        row = {
            "group": name,
            "count": size,
            "fraction_of_adv": format_pct(size / max(labels.size, 1)),
            "nn_accuracy": format_pct(accuracy(nn_pred[mask], labels[mask])),
            "gate_last_accuracy": format_pct(accuracy(gate_last_pred[mask], labels[mask])),
            "gate_full_accuracy": format_pct(accuracy(gate_full_pred[mask], labels[mask])),
            "mean_clean_true_margin": f"{mean_or_nan(clean_true_margin[mask]):.4f}",
            "mean_adv_true_margin": f"{mean_or_nan(adv_true_margin[mask]):.4f}",
            "mean_gate_last_vote_margin": f"{mean_or_nan(gate_last_vote_margin[mask]):.4f}",
            "mean_gate_full_vote_margin": f"{mean_or_nan(gate_full_vote_margin[mask]):.4f}",
            "mean_gate_last_shift": f"{mean_or_nan(gate_last_shift[mask]):.4f}",
            "mean_gate_full_shift": f"{mean_or_nan(gate_full_shift[mask]):.4f}",
            "same_clean_last_nn_label_rate": format_pct(np.mean(clean_last_neighbor_same[mask] == adv_last_neighbor_same[mask])),
            "same_clean_full_nn_label_rate": format_pct(np.mean(clean_full_neighbor_same[mask] == adv_full_neighbor_same[mask])),
        }
        if name != "all_attacked" and nn_wrong_mask.any():
            cond = mask[nn_wrong_mask].astype(np.float64)
            lo, hi = confidence_interval_mean(cond, rng, bootstrap_samples)
            row["p_group_given_nn_wrong"] = format_pct(np.mean(cond))
            row["p_group_given_nn_wrong_ci95"] = f"[{format_pct(lo)}, {format_pct(hi)}]"
        else:
            row["p_group_given_nn_wrong"] = "nan"
            row["p_group_given_nn_wrong_ci95"] = "nan"
        rows.append(row)
    return rows, masks


def build_method_summary_rows(labels: np.ndarray, nn_pred: np.ndarray, gate_last_pred: np.ndarray, gate_full_pred: np.ndarray) -> list[dict[str, Any]]:
    methods = {
        "NN": nn_pred,
        "Gate kNN (last)": gate_last_pred,
        "Gate kNN (full)": gate_full_pred,
    }
    rows: list[dict[str, Any]] = []
    for name, preds in methods.items():
        rows.append(
            {
                "method": name,
                "accuracy_vs_true": format_pct(accuracy(preds, labels)),
                "error_vs_true": format_pct(1.0 - accuracy(preds, labels)),
                "disagree_with_nn": format_pct(np.mean(preds != nn_pred)),
            }
        )
    return rows


def attack_sweep_rows(
    sweep_stats: list[dict[str, Any]],
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in sweep_stats:
        nn_wrong = item["nn_wrong_mask"].astype(np.float64)
        full_rescues = item["full_rescue_mask"][item["nn_wrong_mask"]].astype(np.float64)
        last_rescues = item["last_rescue_mask"][item["nn_wrong_mask"]].astype(np.float64)
        full_lo, full_hi = confidence_interval_mean(full_rescues, rng, bootstrap_samples) if full_rescues.size else (float("nan"), float("nan"))
        last_lo, last_hi = confidence_interval_mean(last_rescues, rng, bootstrap_samples) if last_rescues.size else (float("nan"), float("nan"))
        rows.append(
            {
                "eps": f"{item['eps']:.6f}",
                "attack_success_rate": format_pct(item["attack_success_rate"]),
                "nn_accuracy_on_attacked_set": format_pct(item["nn_accuracy"]),
                "gate_last_accuracy_on_successes": format_pct(item["gate_last_accuracy_success"]),
                "gate_full_accuracy_on_successes": format_pct(item["gate_full_accuracy_success"]),
                "p_full_correct_given_nn_wrong": format_pct(np.mean(full_rescues) if full_rescues.size else float("nan")),
                "p_full_correct_given_nn_wrong_ci95": f"[{format_pct(full_lo)}, {format_pct(full_hi)}]",
                "p_last_correct_given_nn_wrong": format_pct(np.mean(last_rescues) if last_rescues.size else float("nan")),
                "p_last_correct_given_nn_wrong_ci95": f"[{format_pct(last_lo)}, {format_pct(last_hi)}]",
            }
        )
    return rows


def per_example_rows(
    labels: np.ndarray,
    clean_nn_pred: np.ndarray,
    adv_nn_pred: np.ndarray,
    gate_last_pred: np.ndarray,
    gate_full_pred: np.ndarray,
    clean_true_margin: np.ndarray,
    adv_true_margin: np.ndarray,
    gate_last_vote_margin: np.ndarray,
    gate_full_vote_margin: np.ndarray,
    gate_last_shift: np.ndarray,
    gate_full_shift: np.ndarray,
    linf: np.ndarray,
    masks: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(labels.size):
        tag = "other"
        for candidate in [
            "A_nn_wrong_full_correct",
            "C_nn_wrong_full_correct_last_wrong",
            "B_nn_wrong_full_wrong",
            "D_all_wrong",
        ]:
            if masks[candidate][idx]:
                tag = candidate
                break
        rows.append(
            {
                "example_id": idx,
                "group": tag,
                "true_label": int(labels[idx]),
                "clean_nn_prediction": int(clean_nn_pred[idx]),
                "adv_nn_prediction": int(adv_nn_pred[idx]),
                "adv_gate_knn_last_prediction": int(gate_last_pred[idx]),
                "adv_gate_knn_full_prediction": int(gate_full_pred[idx]),
                "clean_true_margin": float(clean_true_margin[idx]),
                "adv_true_margin": float(adv_true_margin[idx]),
                "gate_last_vote_margin": float(gate_last_vote_margin[idx]),
                "gate_full_vote_margin": float(gate_full_vote_margin[idx]),
                "gate_last_hamming_shift": float(gate_last_shift[idx]),
                "gate_full_hamming_shift": float(gate_full_shift[idx]),
                "linf_perturbation": float(linf[idx]),
            }
        )
    return rows


def run_single_attack_analysis(
    model: AnalysisFFNN,
    train_features: dict[str, Any],
    clean_x_cpu: torch.Tensor,
    labels_cpu: torch.Tensor,
    eps: float,
    alpha_scale: float,
    steps: int,
    random_start: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    alpha = max(eps * alpha_scale, 0.0)
    clean_loader = build_loader(TensorDataset(clean_x_cpu, labels_cpu), args.batch_size, 0, device)
    clean_bundle = extract_gate_dataset(model, clean_loader, device, collect_inputs=True, collect_logits=True)
    clean_x = clean_x_cpu.to(device)
    labels = labels_cpu.to(device)
    adv_x = pgd_attack(model, clean_x, labels, eps=eps, alpha=alpha, steps=steps, random_start=random_start)
    adv_loader = build_loader(TensorDataset(adv_x.detach().cpu(), labels_cpu), args.batch_size, 0, device)
    adv_bundle = extract_gate_dataset(model, adv_loader, device, collect_inputs=True, collect_logits=True)

    last_clean_knn = knn_predict_with_details(
        train_features["gate_last"],
        train_features["labels"],
        clean_bundle["gate_last"],
        k=args.knn_k,
        device=device,
        requested_test_chunk_size=args.knn_test_chunk_size,
        requested_train_block_size=args.knn_train_block_size,
    )
    full_clean_knn = knn_predict_with_details(
        train_features["gate_full"],
        train_features["labels"],
        clean_bundle["gate_full"],
        k=args.knn_k,
        device=device,
        requested_test_chunk_size=args.knn_test_chunk_size,
        requested_train_block_size=args.knn_train_block_size,
    )
    last_adv_knn = knn_predict_with_details(
        train_features["gate_last"],
        train_features["labels"],
        adv_bundle["gate_last"],
        k=args.knn_k,
        device=device,
        requested_test_chunk_size=args.knn_test_chunk_size,
        requested_train_block_size=args.knn_train_block_size,
    )
    full_adv_knn = knn_predict_with_details(
        train_features["gate_full"],
        train_features["labels"],
        adv_bundle["gate_full"],
        k=args.knn_k,
        device=device,
        requested_test_chunk_size=args.knn_test_chunk_size,
        requested_train_block_size=args.knn_train_block_size,
    )

    successful_mask = adv_bundle["nn_predictions"] != adv_bundle["labels"]
    clean_labels = clean_bundle["labels"]
    adv_labels = adv_bundle["labels"]
    clean_last_shift = np.mean(clean_bundle["gate_last"] != adv_bundle["gate_last"], axis=1)
    clean_full_shift = np.mean(clean_bundle["gate_full"] != adv_bundle["gate_full"], axis=1)
    linf = np.max(np.abs(adv_bundle["inputs"] - clean_bundle["inputs"]), axis=(1, 2, 3))

    result: dict[str, Any] = {
        "eps": eps,
        "alpha": alpha,
        "clean": clean_bundle,
        "adv": adv_bundle,
        "last_clean_knn": last_clean_knn,
        "full_clean_knn": full_clean_knn,
        "last_adv_knn": last_adv_knn,
        "full_adv_knn": full_adv_knn,
        "successful_mask": successful_mask,
        "attack_success_rate": float(np.mean(successful_mask)),
        "nn_accuracy": accuracy(adv_bundle["nn_predictions"], adv_labels),
        "nn_wrong_mask": adv_bundle["nn_predictions"] != adv_labels,
        "full_rescue_mask": (adv_bundle["nn_predictions"] != adv_labels) & (full_adv_knn["predictions"] == adv_labels),
        "last_rescue_mask": (adv_bundle["nn_predictions"] != adv_labels) & (last_adv_knn["predictions"] == adv_labels),
        "linf": linf,
        "gate_last_shift": clean_last_shift,
        "gate_full_shift": clean_full_shift,
        "gate_last_accuracy_success": accuracy(last_adv_knn["predictions"][successful_mask], adv_labels[successful_mask]) if successful_mask.any() else float("nan"),
        "gate_full_accuracy_success": accuracy(full_adv_knn["predictions"][successful_mask], adv_labels[successful_mask]) if successful_mask.any() else float("nan"),
        "clean_labels": clean_labels,
    }
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    checkpoint_path = args.checkpoint.resolve()
    output_dir = resolve_output_dir(checkpoint_path, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint payload must be a dict")

    model = build_model_from_checkpoint_dict(checkpoint).to(device)
    model.eval()

    dataset_name = infer_dataset_name(checkpoint)
    data_root = infer_data_root(checkpoint_path, checkpoint)
    train_base, test_base = load_base_datasets(dataset_name, data_root)
    train_indices, test_indices = load_split_indices(checkpoint_path, checkpoint)
    train_ds = choose_random_subset(maybe_apply_indices(train_base, train_indices), args.train_subset, args.seed + 1)
    test_ds = maybe_apply_indices(test_base, test_indices)

    print(f"[info] extracting clean train gate codes from {len(train_ds)} examples", flush=True)
    train_loader = build_loader(train_ds, args.batch_size, args.num_workers, device)
    train_features = extract_gate_dataset(model, train_loader, device, collect_inputs=False, collect_logits=False)

    print(f"[info] collecting {args.attack_target_count} clean-correct examples for attack analysis", flush=True)
    clean_x_cpu, labels_cpu = collect_attack_subset(
        model=model,
        dataset=test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        target_count=args.attack_target_count,
    )

    eps_values = parse_float_list(args.attack_eps_list)
    sweep_results: list[dict[str, Any]] = []
    for eps in eps_values:
        print(
            f"[info] attack sweep eps={eps:.6f} alpha={max(eps * args.alpha_scale, 0.0):.6f} steps={args.steps}",
            flush=True,
        )
        sweep_results.append(
            run_single_attack_analysis(
                model=model,
                train_features=train_features,
                clean_x_cpu=clean_x_cpu,
                labels_cpu=labels_cpu,
                eps=eps,
                alpha_scale=args.alpha_scale,
                steps=args.steps,
                random_start=args.random_start,
                args=args,
                device=device,
            )
        )

    primary = sweep_results[-1]
    success_mask = primary["successful_mask"]
    if not bool(success_mask.any()):
        raise RuntimeError("The strongest configured attack produced no successful adversarial examples")

    labels_adv = primary["adv"]["labels"][success_mask]
    clean_nn_pred = primary["clean"]["nn_predictions"][success_mask]
    adv_nn_pred = primary["adv"]["nn_predictions"][success_mask]
    gate_last_pred = primary["last_adv_knn"]["predictions"][success_mask]
    gate_full_pred = primary["full_adv_knn"]["predictions"][success_mask]
    clean_true_margin = primary["clean"]["nn_true_margin"][success_mask]
    adv_true_margin = primary["adv"]["nn_true_margin"][success_mask]
    gate_last_vote_margin = primary["last_adv_knn"]["vote_margin"][success_mask]
    gate_full_vote_margin = primary["full_adv_knn"]["vote_margin"][success_mask]
    gate_last_shift = primary["gate_last_shift"][success_mask]
    gate_full_shift = primary["gate_full_shift"][success_mask]
    linf = primary["linf"][success_mask]

    partition_rows, masks = build_partition_rows(
        labels=labels_adv,
        nn_pred=adv_nn_pred,
        gate_last_pred=gate_last_pred,
        gate_full_pred=gate_full_pred,
        clean_true_margin=clean_true_margin,
        adv_true_margin=adv_true_margin,
        gate_last_vote_margin=gate_last_vote_margin,
        gate_full_vote_margin=gate_full_vote_margin,
        gate_last_shift=gate_last_shift,
        gate_full_shift=gate_full_shift,
        clean_last_neighbor_same=primary["last_clean_knn"]["nearest_neighbor_label"][success_mask],
        adv_last_neighbor_same=primary["last_adv_knn"]["nearest_neighbor_label"][success_mask],
        clean_full_neighbor_same=primary["full_clean_knn"]["nearest_neighbor_label"][success_mask],
        adv_full_neighbor_same=primary["full_adv_knn"]["nearest_neighbor_label"][success_mask],
        rng=rng,
        bootstrap_samples=args.bootstrap_samples,
    )

    method_rows = build_method_summary_rows(
        labels=labels_adv,
        nn_pred=adv_nn_pred,
        gate_last_pred=gate_last_pred,
        gate_full_pred=gate_full_pred,
    )

    layer_shift_rows = layerwise_gate_shift_rows(
        clean_gate_layers=[layer[success_mask] for layer in primary["clean"]["gate_layers"]],
        adv_gate_layers=[layer[success_mask] for layer in primary["adv"]["gate_layers"]],
        mask_map=masks,
    )

    clean_x_success = select_tensor_rows(clean_x_cpu, success_mask)
    labels_success = select_tensor_rows(labels_cpu, success_mask)
    adv_x_success = torch.from_numpy(primary["adv"]["inputs"][success_mask]).to(dtype=clean_x_success.dtype)

    intervention_focus = select_example_subset(masks["A_nn_wrong_full_correct"], args.intervention_max_examples)
    intervention_rows = evaluate_interventions(
        model=model,
        clean_x=clean_x_success,
        adv_x=adv_x_success,
        labels=labels_success,
        subset_indices=intervention_focus,
        batch_size=args.batch_size,
        device=device,
    )

    if not intervention_rows:
        intervention_rows = evaluate_interventions(
            model=model,
            clean_x=clean_x_success,
            adv_x=adv_x_success,
            labels=labels_success,
            subset_indices=select_example_subset(masks["nn_wrong"], args.intervention_max_examples),
            batch_size=args.batch_size,
            device=device,
        )

    per_example = per_example_rows(
        labels=labels_adv,
        clean_nn_pred=clean_nn_pred,
        adv_nn_pred=adv_nn_pred,
        gate_last_pred=gate_last_pred,
        gate_full_pred=gate_full_pred,
        clean_true_margin=clean_true_margin,
        adv_true_margin=adv_true_margin,
        gate_last_vote_margin=gate_last_vote_margin,
        gate_full_vote_margin=gate_full_vote_margin,
        gate_last_shift=gate_last_shift,
        gate_full_shift=gate_full_shift,
        linf=linf,
        masks=masks,
    )

    sweep_rows = attack_sweep_rows(sweep_results, rng, args.bootstrap_samples)

    summary_payload = {
        "checkpoint": str(checkpoint_path),
        "dataset": dataset_name,
        "data_root": str(data_root),
        "device": str(device),
        "knn": {
            "k": args.knn_k,
            "train_examples": len(train_ds),
            "test_chunk_size": args.knn_test_chunk_size,
            "train_block_size": args.knn_train_block_size,
        },
        "attack": {
            "eps_values": eps_values,
            "alpha_scale": args.alpha_scale,
            "steps": args.steps,
            "random_start": bool(args.random_start),
        },
        "counts": {
            "attack_target_count": int(args.attack_target_count),
            "successful_adversarial_examples_primary": int(success_mask.sum()),
        },
        "method_rows": method_rows,
        "partition_rows": partition_rows,
        "sweep_rows": sweep_rows,
        "intervention_rows": intervention_rows,
    }

    write_csv(output_dir / "summary_table.csv", method_rows)
    write_markdown_table(output_dir / "summary_table.md", method_rows)
    write_csv(output_dir / "partition_table.csv", partition_rows)
    write_markdown_table(output_dir / "partition_table.md", partition_rows)
    write_csv(output_dir / "attack_sweep_table.csv", sweep_rows)
    write_markdown_table(output_dir / "attack_sweep_table.md", sweep_rows)
    write_csv(output_dir / "layer_shift_table.csv", layer_shift_rows)
    write_csv(output_dir / "intervention_table.csv", intervention_rows)
    write_csv(output_dir / "successful_adversarial_examples.csv", per_example)
    save_json(output_dir / "summary.json", summary_payload)

    np.savez_compressed(
        output_dir / "gate_codes_successful_adv.npz",
        clean_inputs=primary["clean"]["inputs"][success_mask].astype(np.float32, copy=False),
        adv_inputs=primary["adv"]["inputs"][success_mask].astype(np.float32, copy=False),
        labels=labels_adv.astype(np.int64, copy=False),
        clean_gate_last=primary["clean"]["gate_last"][success_mask].astype(np.uint8, copy=False),
        clean_gate_full=primary["clean"]["gate_full"][success_mask].astype(np.uint8, copy=False),
        adv_gate_last=primary["adv"]["gate_last"][success_mask].astype(np.uint8, copy=False),
        adv_gate_full=primary["adv"]["gate_full"][success_mask].astype(np.uint8, copy=False),
        adv_nn_predictions=adv_nn_pred.astype(np.int64, copy=False),
        adv_gate_knn_last_predictions=gate_last_pred.astype(np.int64, copy=False),
        adv_gate_knn_full_predictions=gate_full_pred.astype(np.int64, copy=False),
    )

    print("\nFinal table on successful adversarial examples:\n", flush=True)
    print((output_dir / "summary_table.md").read_text(encoding="utf-8"), flush=True)
    print("\nPartition table:\n", flush=True)
    print((output_dir / "partition_table.md").read_text(encoding="utf-8"), flush=True)
    print("\nAttack sweep table:\n", flush=True)
    print((output_dir / "attack_sweep_table.md").read_text(encoding="utf-8"), flush=True)
    print(f"[info] wrote outputs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
