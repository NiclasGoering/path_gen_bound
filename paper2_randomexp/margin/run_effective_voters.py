#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


REPO_ROOT = Path(__file__).resolve().parents[2]
FFNN_REG_DIR = REPO_ROOT / "FFNN_reg"
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from models_analysis import AnalysisFFNN, resolve_activation_name


DEFAULT_CHECKPOINT_DIR = (
    REPO_ROOT
    / "paper2_randomexp"
    / "gate_stab"
    / "outputs_silusvhn2"
    / "model_checkpoints"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "analysis" / "effective_voters"
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DISCOVERY_NOTE_PATH = Path(__file__).with_name("DISCOVERY_NOTE.md")

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
TAUS = (0.5, 1.0, 2.0, 5.0)
QS = (0.8, 0.9, 0.95, 0.99)
CODE_MODES = ("last_layer", "all_layers")
PRIMARY_IMPORTANCE = ("mean_abs", "rms")
KNN_MAX_TEMP_DISTANCE_BYTES = 512 * 1024 * 1024
PLOT_MODE_LABELS = {"last_layer": "Last Layer", "all_layers": "All Layers"}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    depth: int
    width: int
    path: Path


@dataclass
class CodeBundle:
    labels: np.ndarray
    logits: np.ndarray
    predictions: np.ndarray
    last_codes: np.ndarray
    all_codes: np.ndarray


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def normalize_svhn_labels_array(labels: np.ndarray) -> np.ndarray:
    normalized = labels.astype(np.int64, copy=True).reshape(-1)
    normalized[normalized == 10] = 0
    return normalized


def normalize_svhn_labels_tensor(labels: torch.Tensor) -> torch.Tensor:
    normalized = labels.to(torch.int64)
    return torch.where(normalized == 10, torch.zeros_like(normalized), normalized)


def atomic_json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 5.0),
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def configure_runtime(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    set_publication_style()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Effective-voter analysis for the SVHN SiLU FFNN checkpoint grid. "
            "Computes last-layer exact and all-layer surrogate voter concentration, "
            "truncation robustness, weighted/unweighted routing kNN, and "
            "normalized vs unnormalized routing gaps."
        )
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--full-eval-batch-size", type=int, default=1024)
    parser.add_argument("--analysis-batch-size", type=int, default=96)
    parser.add_argument("--truncation-batch-size", type=int, default=32)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depths", type=int, nargs="*", default=None)
    parser.add_argument("--widths", type=int, nargs="*", default=None)
    parser.add_argument(
        "--pair-mode",
        choices=("true_vs_strongest_wrong", "all_pairs"),
        default="true_vs_strongest_wrong",
    )
    parser.add_argument(
        "--primary-importance",
        choices=PRIMARY_IMPORTANCE,
        default="mean_abs",
        help="Primary importance metric used for ranking, truncation, weighting, and headline plots.",
    )
    parser.add_argument("--importance-subset-per-class", type=int, default=200)
    parser.add_argument("--knn-train-per-class", type=int, default=300)
    parser.add_argument("--knn-test-per-class", type=int, default=200)
    parser.add_argument("--truncation-test-per-class", type=int, default=200)
    parser.add_argument("--routing-subset-per-class", type=int, default=100)
    parser.add_argument("--routing-num-bins", type=int, default=30)
    parser.add_argument("--figure-dpi", type=int, default=220)
    parser.add_argument("--knn-test-chunk-size", type=int, default=256)
    parser.add_argument("--knn-train-block-size", type=int, default=4096)
    parser.add_argument("--smoke-max-models", type=int, default=0)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-all-layer-voters", action="store_true")
    parser.add_argument("--skip-redundancy", action="store_true")
    return parser.parse_args()


def discover_checkpoints(
    checkpoint_dir: Path,
    *,
    depths: Sequence[int] | None,
    widths: Sequence[int] | None,
) -> list[ModelSpec]:
    pattern = re.compile(r"^d(?P<depth>\d+)_w(?P<width>\d+)\.pt$")
    allowed_depths = set(map(int, depths)) if depths else None
    allowed_widths = set(map(int, widths)) if widths else None
    specs: list[ModelSpec] = []
    for path in sorted(checkpoint_dir.glob("*.pt")):
        match = pattern.match(path.name)
        if match is None:
            continue
        depth = int(match.group("depth"))
        width = int(match.group("width"))
        if allowed_depths is not None and depth not in allowed_depths:
            continue
        if allowed_widths is not None and width not in allowed_widths:
            continue
        specs.append(ModelSpec(key=path.stem, depth=depth, width=width, path=path))
    return specs


def build_svhn_datasets(data_root: Path) -> dict[str, Dataset[Any]]:
    raw_transform = transforms.ToTensor()
    model_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return {
        "train_raw": datasets.SVHN(root=str(data_root), split="train", transform=raw_transform, download=True),
        "train_model": datasets.SVHN(root=str(data_root), split="train", transform=model_transform, download=True),
        "test_model": datasets.SVHN(root=str(data_root), split="test", transform=model_transform, download=True),
    }


def extract_dataset_labels(dataset: Dataset[Any]) -> np.ndarray:
    labels = getattr(dataset, "labels", None)
    if labels is None:
        labels = getattr(dataset, "targets", None)
    if labels is None:
        raise AttributeError("Dataset does not expose labels or targets.")
    return normalize_svhn_labels_array(np.asarray(labels, dtype=np.int64))


def make_loader(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
) -> DataLoader[Any]:
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)


def stratified_subset_indices(
    labels: np.ndarray,
    *,
    subset_per_class: int | None,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    if subset_per_class is None:
        return np.arange(labels.shape[0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for cls in range(num_classes):
        cls_indices = np.flatnonzero(labels == cls)
        if cls_indices.size == 0:
            continue
        take = min(int(subset_per_class), int(cls_indices.size))
        chosen = rng.choice(cls_indices, size=take, replace=False)
        selected.append(np.sort(chosen))
    if not selected:
        raise ValueError("No subset indices could be drawn.")
    merged = np.concatenate(selected)
    rng.shuffle(merged)
    return merged.astype(np.int64, copy=False)


def subset_dataset(dataset: Dataset[Any], indices: np.ndarray) -> Dataset[Any]:
    return Subset(dataset, indices.tolist())


def collect_raw_subset(
    dataset: Dataset[Any],
    indices: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray]:
    loader = make_loader(
        subset_dataset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        device=device,
    )
    input_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    for inputs, targets in loader:
        input_batches.append(inputs.view(inputs.size(0), -1).cpu().to(torch.float32))
        label_batches.append(normalize_svhn_labels_tensor(targets).cpu())
    raw_inputs = torch.cat(input_batches, dim=0)
    labels = torch.cat(label_batches, dim=0).numpy().astype(np.int64, copy=False)
    return raw_inputs, labels


def load_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint payload in {path}")
    return checkpoint


def build_model_from_checkpoint(checkpoint: dict[str, Any], device: torch.device) -> AnalysisFFNN:
    state = checkpoint.get("model_state") or checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a recognized state dict.")
    model = AnalysisFFNN(
        input_dim=int(checkpoint.get("input_dim", 3 * 32 * 32)),
        hidden_dim=int(checkpoint.get("width")),
        depth=int(checkpoint.get("depth")),
        activation=resolve_activation_name(str(checkpoint.get("activation", "silu"))),
        num_classes=int(checkpoint.get("num_classes", 10)),
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def signed_code_from_layer(layer_activation: torch.Tensor, activation_name: str) -> torch.Tensor:
    if activation_name == "relu":
        positive = layer_activation > 0
        return torch.where(positive, torch.ones_like(layer_activation, dtype=torch.int8), -torch.ones_like(layer_activation, dtype=torch.int8))
    sign = torch.sign(layer_activation)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return sign.to(torch.int8)


@torch.no_grad()
def evaluate_accuracy(model: AnalysisFFNN, loader: DataLoader[Any], device: torch.device) -> float:
    correct = 0
    total = 0
    model.eval()
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = normalize_svhn_labels_tensor(targets).to(device, non_blocking=True)
        logits = model(inputs)
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += int(targets.numel())
    return float(correct) / max(total, 1)


@torch.no_grad()
def extract_code_bundle(model: AnalysisFFNN, loader: DataLoader[Any], device: torch.device) -> CodeBundle:
    labels_batches: list[np.ndarray] = []
    logits_batches: list[np.ndarray] = []
    pred_batches: list[np.ndarray] = []
    last_batches: list[np.ndarray] = []
    all_batches: list[np.ndarray] = []
    activation_name = str(model.activation)
    model.eval()
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        normalized_targets = normalize_svhn_labels_tensor(targets)
        artifacts = model.forward_with_analysis(inputs)
        signed_layers = [
            signed_code_from_layer(layer_artifact.activation, activation_name).cpu().numpy().astype(np.int8, copy=False)
            for layer_artifact in artifacts.layers
        ]
        logits = artifacts.logits.detach().cpu().numpy().astype(np.float32, copy=False)
        labels = normalized_targets.cpu().numpy().astype(np.int64, copy=False)
        labels_batches.append(labels)
        logits_batches.append(logits)
        pred_batches.append(logits.argmax(axis=1).astype(np.int64, copy=False))
        last_batches.append(signed_layers[-1])
        all_batches.append(np.concatenate(signed_layers, axis=1))
    labels_all = np.concatenate(labels_batches, axis=0)
    logits_all = np.concatenate(logits_batches, axis=0)
    preds_all = np.concatenate(pred_batches, axis=0)
    return CodeBundle(
        labels=labels_all,
        logits=logits_all,
        predictions=preds_all,
        last_codes=np.concatenate(last_batches, axis=0).astype(np.int8, copy=False),
        all_codes=np.concatenate(all_batches, axis=0).astype(np.int8, copy=False),
    )


def strongest_wrong_classes(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    masked = logits.clone()
    masked.scatter_(1, labels.unsqueeze(1), float("-inf"))
    return masked.argmax(dim=1)


def flatten_layer_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(tensor.size(0), -1) for tensor in tensors], dim=1)


def selected_class_contributions(
    logits: torch.Tensor,
    activations: Sequence[torch.Tensor],
    class_indices: torch.Tensor,
    *,
    retain_graph: bool,
) -> torch.Tensor:
    selected = logits.gather(1, class_indices.unsqueeze(1)).sum()
    grads = torch.autograd.grad(selected, activations, retain_graph=retain_graph, create_graph=False)
    return flatten_layer_tensors([(grad * activation).detach() for grad, activation in zip(grads, activations)])


def all_class_contributions(
    logits: torch.Tensor,
    activations: Sequence[torch.Tensor],
    *,
    num_classes: int,
) -> torch.Tensor:
    contributions: list[torch.Tensor] = []
    for class_id in range(num_classes):
        retain_graph = class_id + 1 < num_classes
        grads = torch.autograd.grad(logits[:, class_id].sum(), activations, retain_graph=retain_graph, create_graph=False)
        contributions.append(flatten_layer_tensors([(grad * activation).detach() for grad, activation in zip(grads, activations)]))
    return torch.stack(contributions, dim=1)


def compute_last_layer_importance(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    pair_mode: str,
) -> dict[str, np.ndarray]:
    model.eval()
    output_weight = model.output_layer.weight.detach().to(device)
    feature_dim = int(model.hidden_dim)
    sum_abs = torch.zeros(feature_dim, dtype=torch.float64)
    sum_sq = torch.zeros(feature_dim, dtype=torch.float64)
    count = 0
    num_classes = int(model.num_classes)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = normalize_svhn_labels_tensor(targets).to(device, non_blocking=True)
            artifacts = model.forward_with_analysis(inputs)
            logits = artifacts.logits
            hidden = artifacts.layers[-1].activation.detach()
            if pair_mode == "true_vs_strongest_wrong":
                competitor = strongest_wrong_classes(logits, labels)
                margin_contrib = hidden * (output_weight[labels] - output_weight[competitor])
                sum_abs += margin_contrib.abs().sum(dim=0).cpu().to(torch.float64)
                sum_sq += margin_contrib.square().sum(dim=0).cpu().to(torch.float64)
                count += int(margin_contrib.size(0))
            else:
                true_weight = output_weight[labels]
                for class_id in range(num_classes):
                    if class_id == 0:
                        class_tensor = torch.full_like(labels, 0)
                    else:
                        class_tensor = torch.full_like(labels, class_id)
                    valid = labels != class_tensor
                    if not torch.any(valid):
                        continue
                    margin_contrib = hidden[valid] * (true_weight[valid] - output_weight[class_id])
                    sum_abs += margin_contrib.abs().sum(dim=0).cpu().to(torch.float64)
                    sum_sq += margin_contrib.square().sum(dim=0).cpu().to(torch.float64)
                    count += int(margin_contrib.size(0))

    if count <= 0:
        raise ValueError("Importance accumulation produced zero valid comparisons.")
    return {
        "mean_abs": (sum_abs / float(count)).numpy().astype(np.float64, copy=False),
        "rms": torch.sqrt(sum_sq / float(count)).numpy().astype(np.float64, copy=False),
    }


def compute_all_layer_importance(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    pair_mode: str,
) -> dict[str, np.ndarray]:
    model.eval()
    feature_dim = int(model.depth * model.hidden_dim)
    sum_abs = torch.zeros(feature_dim, dtype=torch.float64)
    sum_sq = torch.zeros(feature_dim, dtype=torch.float64)
    count = 0
    num_classes = int(model.num_classes)

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = normalize_svhn_labels_tensor(targets).to(device, non_blocking=True)
        with torch.enable_grad():
            artifacts = model.forward_with_analysis(inputs)
            logits = artifacts.logits
            activations = [layer.activation for layer in artifacts.layers]
            if pair_mode == "true_vs_strongest_wrong":
                competitor = strongest_wrong_classes(logits.detach(), labels)
                true_contrib = selected_class_contributions(logits, activations, labels, retain_graph=True)
                comp_contrib = selected_class_contributions(logits, activations, competitor, retain_graph=False)
                margin_contrib = true_contrib - comp_contrib
                sum_abs += margin_contrib.abs().sum(dim=0).cpu().to(torch.float64)
                sum_sq += margin_contrib.square().sum(dim=0).cpu().to(torch.float64)
                count += int(margin_contrib.size(0))
            else:
                true_contrib = selected_class_contributions(logits, activations, labels, retain_graph=True)
                for class_id in range(num_classes):
                    competitor = torch.full_like(labels, class_id)
                    valid = labels != competitor
                    if not torch.any(valid):
                        continue
                    retain_graph = class_id + 1 < num_classes
                    comp_contrib = selected_class_contributions(logits, activations, competitor, retain_graph=retain_graph)
                    margin_contrib = true_contrib[valid] - comp_contrib[valid]
                    sum_abs += margin_contrib.abs().sum(dim=0).cpu().to(torch.float64)
                    sum_sq += margin_contrib.square().sum(dim=0).cpu().to(torch.float64)
                    count += int(margin_contrib.size(0))

    if count <= 0:
        raise ValueError("All-layer importance accumulation produced zero valid comparisons.")
    return {
        "mean_abs": (sum_abs / float(count)).numpy().astype(np.float64, copy=False),
        "rms": torch.sqrt(sum_sq / float(count)).numpy().astype(np.float64, copy=False),
    }


def compute_effective_metrics(u: np.ndarray) -> dict[str, Any]:
    values = np.asarray(u, dtype=np.float64).reshape(-1)
    values = np.maximum(values, 0.0)
    total = float(values.sum())
    median = float(np.median(values))
    squared_sum = float(np.square(values).sum())
    if squared_sum <= 0.0 or total <= 0.0:
        pr = 0.0
        sorted_values = np.sort(values)[::-1]
        cumulative = np.zeros_like(sorted_values)
    else:
        pr = (total * total) / squared_sum
        sorted_values = np.sort(values)[::-1]
        cumulative = np.cumsum(sorted_values) / total

    thresholds = {f"tau_{tau:g}": int(np.sum(values > (tau * median))) for tau in TAUS}
    coverage = {}
    for q in QS:
        if total <= 0.0:
            coverage[f"q_{q:g}"] = 0
        else:
            coverage[f"q_{q:g}"] = int(np.searchsorted(cumulative, q, side="left") + 1)

    return {
        "num_features": int(values.size),
        "sum_importance": total,
        "median_importance": median,
        "D_eff_PR": float(pr),
        "threshold_counts": thresholds,
        "coverage_counts": coverage,
        "sorted_importance": sorted_values.astype(np.float64, copy=False),
        "sort_order": np.argsort(-values).astype(np.int64, copy=False),
        "lorenz_curve": cumulative.astype(np.float64, copy=False),
    }


def upper_triangle_numpy(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def compute_pairwise_l2(raw_inputs: torch.Tensor, device: torch.device) -> np.ndarray:
    x = raw_inputs.to(device=device, dtype=torch.float32, non_blocking=True)
    sq_norm = (x * x).sum(dim=1, keepdim=True)
    dist2 = (sq_norm + sq_norm.T - 2.0 * (x @ x.T)).clamp_min_(0.0)
    distances = torch.sqrt(dist2)
    pairwise = upper_triangle_numpy(distances.cpu().numpy().astype(np.float32, copy=False))
    del x, sq_norm, dist2, distances
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pairwise


def compute_pairwise_hamming(codes: np.ndarray, device: torch.device) -> np.ndarray:
    if codes.ndim != 2:
        raise ValueError("Codes must be a 2D matrix.")
    code_dim = int(codes.shape[1])
    if code_dim <= 0:
        raise ValueError("Code dimension must be positive.")
    code_tensor = torch.as_tensor(
        codes,
        device=device,
        dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32),
    )
    gram = code_tensor @ code_tensor.T
    normalized = ((float(code_dim) - gram.float()) / (2.0 * float(code_dim))).clamp_(0.0, 1.0)
    pairwise = upper_triangle_numpy(normalized.cpu().numpy().astype(np.float32, copy=False))
    del code_tensor, gram, normalized
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pairwise


def make_quantile_bins(pairwise_l2: np.ndarray, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    requested = np.linspace(1.0, 99.0, int(num_bins) + 1, dtype=np.float64)
    edges = np.percentile(pairwise_l2, requested).astype(np.float64, copy=False)
    edges = np.maximum.accumulate(edges)
    edges = np.unique(edges)
    if edges.size < 2:
        lower = float(np.percentile(pairwise_l2, 1.0))
        upper = float(np.percentile(pairwise_l2, 99.0))
        if math.isclose(lower, upper):
            upper = lower + 1e-6
        edges = np.linspace(lower, upper, int(num_bins) + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def build_pair_metadata(
    pairwise_l2: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int,
) -> dict[str, Any]:
    num_points = int(labels.shape[0])
    pair_i, pair_j = np.triu_indices(num_points, k=1)
    same_class = labels[pair_i] == labels[pair_j]
    diff_class = ~same_class
    bin_edges, bin_centers = make_quantile_bins(pairwise_l2, num_bins=num_bins)
    bin_ids = np.digitize(pairwise_l2, bin_edges[1:-1], right=False)
    median_radius = float(np.median(pairwise_l2))
    median_bin_index = int(np.clip(np.searchsorted(bin_edges, median_radius, side="right") - 1, 0, len(bin_centers) - 1))
    return {
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "bin_ids": bin_ids,
        "same_class_mask": same_class,
        "diff_class_mask": diff_class,
        "median_radius": median_radius,
        "median_bin_index": median_bin_index,
        "median_bin_center": float(bin_centers[median_bin_index]),
        "same_pair_count": int(same_class.sum()),
        "diff_pair_count": int(diff_class.sum()),
    }


def safe_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(values.mean())


def routing_profile_from_pairs(
    pairwise_hamming: np.ndarray,
    pair_meta: dict[str, Any],
    *,
    code_dim: int,
) -> dict[str, Any]:
    omega_same: list[float | None] = []
    omega_diff: list[float | None] = []
    delta_omega: list[float | None] = []
    b_same: list[float | None] = []
    b_diff: list[float | None] = []
    delta_b: list[float | None] = []
    counts_same: list[int] = []
    counts_diff: list[int] = []

    same_mask = pair_meta["same_class_mask"]
    diff_mask = pair_meta["diff_class_mask"]
    bin_ids = pair_meta["bin_ids"]
    bin_centers = pair_meta["bin_centers"]
    for bin_index in range(len(bin_centers)):
        in_bin = bin_ids == bin_index
        same_values = pairwise_hamming[in_bin & same_mask]
        diff_values = pairwise_hamming[in_bin & diff_mask]
        same_mean = safe_mean(same_values)
        diff_mean = safe_mean(diff_values)
        delta_mean = None if same_mean is None or diff_mean is None else float(diff_mean - same_mean)
        omega_same.append(same_mean)
        omega_diff.append(diff_mean)
        delta_omega.append(delta_mean)
        b_same.append(None if same_mean is None else float(code_dim) * float(same_mean))
        b_diff.append(None if diff_mean is None else float(code_dim) * float(diff_mean))
        delta_b.append(None if delta_mean is None else float(code_dim) * float(delta_mean))
        counts_same.append(int(same_values.size))
        counts_diff.append(int(diff_values.size))

    median_bin_index = int(pair_meta["median_bin_index"])
    return {
        "code_dim": int(code_dim),
        "radius_bin_edges": [float(x) for x in pair_meta["bin_edges"]],
        "radius_bin_centers": [float(x) for x in pair_meta["bin_centers"]],
        "omega_same": omega_same,
        "omega_diff": omega_diff,
        "delta_omega": delta_omega,
        "B_same": b_same,
        "B_diff": b_diff,
        "Delta_B": delta_b,
        "pairs_same_per_bin": counts_same,
        "pairs_diff_per_bin": counts_diff,
        "median_radius": float(pair_meta["median_radius"]),
        "median_bin_index": median_bin_index,
        "median_bin_center": float(pair_meta["median_bin_center"]),
        "omega_same_median": omega_same[median_bin_index],
        "omega_diff_median": omega_diff[median_bin_index],
        "delta_omega_median": delta_omega[median_bin_index],
        "B_same_median": b_same[median_bin_index],
        "B_diff_median": b_diff[median_bin_index],
        "Delta_B_median": delta_b[median_bin_index],
    }


def estimate_distance_matrix_bytes(test_chunk_size: int, train_block_size: int, dtype_bytes: int) -> int:
    return int(test_chunk_size) * int(train_block_size) * int(dtype_bytes)


def adjust_knn_block_sizes(
    test_examples: int,
    train_examples: int,
    requested_test_chunk_size: int,
    requested_train_block_size: int,
    dtype_bytes: int,
) -> tuple[int, int]:
    test_chunk = max(1, min(int(requested_test_chunk_size), int(test_examples)))
    train_block = max(1, min(int(requested_train_block_size), int(train_examples)))
    max_entries = max(1, KNN_MAX_TEMP_DISTANCE_BYTES // max(dtype_bytes, 1))
    if test_chunk * train_block <= max_entries:
        return test_chunk, train_block
    test_chunk = min(test_chunk, max_entries)
    train_block = max(1, min(train_block, max_entries // max(test_chunk, 1)))
    if test_chunk * train_block <= max_entries:
        return test_chunk, train_block
    test_chunk = max(1, min(test_chunk, int(max_entries**0.5)))
    train_block = max(1, min(train_block, max_entries // test_chunk))
    return test_chunk, train_block


def majority_vote_from_neighbor_labels(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros((neighbor_labels.size(0), num_classes), device=neighbor_labels.device, dtype=torch.int32)
    ones = torch.ones_like(neighbor_labels, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, ones)
    return counts.argmax(dim=1)


def exact_knn_neighbor_stats(
    train_codes: np.ndarray,
    train_labels: np.ndarray,
    test_codes: np.ndarray,
    test_labels: np.ndarray,
    *,
    k: int,
    device: torch.device,
    weights: np.ndarray | None,
    requested_test_chunk_size: int,
    requested_train_block_size: int,
) -> dict[str, Any]:
    effective_k = max(1, min(int(k), int(train_codes.shape[0])))
    dtype_bytes = 4
    test_chunk_size, train_block_size = adjust_knn_block_sizes(
        test_examples=int(test_codes.shape[0]),
        train_examples=int(train_codes.shape[0]),
        requested_test_chunk_size=requested_test_chunk_size,
        requested_train_block_size=requested_train_block_size,
        dtype_bytes=dtype_bytes,
    )

    train_labels_tensor = torch.as_tensor(train_labels, device=device, dtype=torch.long)
    query_labels_tensor = torch.as_tensor(test_labels, device=device, dtype=torch.long)
    train_tensor = torch.as_tensor(train_codes, device=device, dtype=torch.float32)
    num_classes = int(max(train_labels.max(), test_labels.max()) + 1)
    if weights is None:
        weighted_train = train_tensor
        sum_weights = float(train_codes.shape[1])
    else:
        weight_tensor = torch.as_tensor(weights, device=device, dtype=torch.float32)
        weighted_train = train_tensor * weight_tensor.unsqueeze(0)
        sum_weights = float(weight_tensor.sum().item())

    predictions: list[np.ndarray] = []
    purities: list[np.ndarray] = []
    overlaps: list[np.ndarray] = []
    indices_out: list[np.ndarray] = []
    for test_start in range(0, test_codes.shape[0], test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_codes.shape[0])
        test_chunk = torch.as_tensor(test_codes[test_start:test_end], device=device, dtype=torch.float32)
        best_distances = torch.full((test_end - test_start, effective_k), float("inf"), device=device)
        best_labels = torch.zeros((test_end - test_start, effective_k), device=device, dtype=torch.long)
        best_indices = torch.zeros((test_end - test_start, effective_k), device=device, dtype=torch.long)
        for train_start in range(0, train_codes.shape[0], train_block_size):
            train_end = min(train_start + train_block_size, train_codes.shape[0])
            train_block = weighted_train[train_start:train_end]
            scores = test_chunk @ train_block.T
            distances = 0.5 * (sum_weights - scores)
            candidate_labels = train_labels_tensor[train_start:train_end].unsqueeze(0).expand(test_end - test_start, -1)
            candidate_indices = torch.arange(train_start, train_end, device=device).unsqueeze(0).expand(test_end - test_start, -1)
            merged_distances = torch.cat([best_distances, distances], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            merged_indices = torch.cat([best_indices, candidate_indices], dim=1)
            topk_distances, topk_positions = torch.topk(merged_distances, k=effective_k, dim=1, largest=False, sorted=True)
            best_distances = topk_distances
            best_labels = merged_labels.gather(1, topk_positions)
            best_indices = merged_indices.gather(1, topk_positions)

        preds = majority_vote_from_neighbor_labels(best_labels, num_classes=num_classes)
        query_labels = query_labels_tensor[test_start:test_end]
        purity = (best_labels == query_labels.unsqueeze(1)).to(torch.float32).mean(dim=1)
        predictions.append(preds.cpu().numpy().astype(np.int64, copy=False))
        purities.append(purity.cpu().numpy().astype(np.float32, copy=False))
        indices_out.append(best_indices.cpu().numpy().astype(np.int64, copy=False))

    predictions_all = np.concatenate(predictions, axis=0)
    purities_all = np.concatenate(purities, axis=0)
    neighbor_indices_all = np.concatenate(indices_out, axis=0)
    return {
        "accuracy": float(np.mean(predictions_all == test_labels)),
        "purity": float(np.mean(purities_all)),
        "disagreement": float(1.0 - np.mean(purities_all)),
        "predictions": predictions_all,
        "purity_per_example": purities_all,
        "neighbor_indices": neighbor_indices_all,
    }


def mean_neighbor_overlap(indices_a: np.ndarray, indices_b: np.ndarray) -> float:
    if indices_a.shape != indices_b.shape:
        raise ValueError("Neighbor index arrays must have matching shape.")
    overlaps: list[float] = []
    for row_a, row_b in zip(indices_a, indices_b):
        set_a = set(map(int, row_a.tolist()))
        set_b = set(map(int, row_b.tolist()))
        overlaps.append(len(set_a & set_b) / max(len(set_a), 1))
    return float(np.mean(overlaps)) if overlaps else float("nan")


def run_knn_and_purity(
    train_codes: np.ndarray,
    train_labels: np.ndarray,
    test_codes: np.ndarray,
    test_labels: np.ndarray,
    *,
    k: int,
    device: torch.device,
    weights: np.ndarray,
    requested_test_chunk_size: int,
    requested_train_block_size: int,
) -> dict[str, Any]:
    unweighted = exact_knn_neighbor_stats(
        train_codes,
        train_labels,
        test_codes,
        test_labels,
        k=k,
        device=device,
        weights=None,
        requested_test_chunk_size=requested_test_chunk_size,
        requested_train_block_size=requested_train_block_size,
    )
    weighted = exact_knn_neighbor_stats(
        train_codes,
        train_labels,
        test_codes,
        test_labels,
        k=k,
        device=device,
        weights=weights,
        requested_test_chunk_size=requested_test_chunk_size,
        requested_train_block_size=requested_train_block_size,
    )
    return {
        "k": int(k),
        "unweighted_accuracy": float(unweighted["accuracy"]),
        "weighted_accuracy": float(weighted["accuracy"]),
        "accuracy_gain": float(weighted["accuracy"] - unweighted["accuracy"]),
        "unweighted_purity": float(unweighted["purity"]),
        "weighted_purity": float(weighted["purity"]),
        "purity_gain": float(weighted["purity"] - unweighted["purity"]),
        "unweighted_disagreement": float(unweighted["disagreement"]),
        "weighted_disagreement": float(weighted["disagreement"]),
        "neighbor_overlap": float(mean_neighbor_overlap(unweighted["neighbor_indices"], weighted["neighbor_indices"])),
    }


def coverage_value(metrics: dict[str, Any], q: float) -> int:
    return int(metrics["coverage_counts"][f"q_{q:g}"])


def threshold_value(metrics: dict[str, Any], tau: float) -> int:
    return int(metrics["threshold_counts"][f"tau_{tau:g}"])


def build_truncation_grid(num_features: int, effective_count: float) -> np.ndarray:
    raw_values = {
        0,
        1,
        2,
        4,
        8,
        int(round(0.01 * num_features)),
        int(round(0.02 * num_features)),
        int(round(0.05 * num_features)),
        int(round(0.1 * num_features)),
        int(round(0.2 * num_features)),
        int(round(0.3 * num_features)),
        int(round(0.5 * num_features)),
        int(round(0.7 * num_features)),
        int(round(0.9 * num_features)),
        int(num_features),
    }
    if effective_count > 0.0:
        for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
            raw_values.add(int(round(scale * effective_count)))
    clipped = sorted({min(max(int(value), 0), int(num_features)) for value in raw_values})
    if clipped[-1] != int(num_features):
        clipped.append(int(num_features))
    return np.asarray(clipped, dtype=np.int64)


def reference_keep_fraction(curve_rows: Sequence[dict[str, Any]], tolerance: float) -> float | None:
    if not curve_rows:
        return None
    full_accuracy = float(curve_rows[-1]["accuracy"])
    target = max(full_accuracy - float(tolerance), 0.0)
    for row in curve_rows:
        if float(row["accuracy"]) >= target:
            return float(row["fraction_kept"])
    return None


def evaluate_last_layer_truncation(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    order: np.ndarray,
    effective_count: float,
) -> dict[str, Any]:
    output_weight = model.output_layer.weight.detach().to(device)
    output_bias = model.output_layer.bias.detach().to(device)
    order_tensor = torch.as_tensor(order, device=device, dtype=torch.long)
    ks = build_truncation_grid(int(order_tensor.numel()), effective_count)
    correct = np.zeros(ks.shape[0], dtype=np.int64)
    total = 0
    model.eval()
    with torch.no_grad():
        ordered_weight = output_weight.index_select(1, order_tensor)
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = normalize_svhn_labels_tensor(targets).to(device, non_blocking=True)
            artifacts = model.forward_with_analysis(inputs)
            activation = artifacts.layers[-1].activation
            ordered_activation = activation.index_select(1, order_tensor)
            contributions = ordered_activation.unsqueeze(1) * ordered_weight.unsqueeze(0)
            cumulative = contributions.cumsum(dim=2)
            for idx, k in enumerate(ks.tolist()):
                if k <= 0:
                    logits_k = output_bias.unsqueeze(0).expand(activation.size(0), -1)
                else:
                    logits_k = output_bias.unsqueeze(0) + cumulative[:, :, k - 1]
                correct[idx] += int((logits_k.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
    rows = []
    for k, hits in zip(ks.tolist(), correct.tolist()):
        rows.append(
            {
                "k": int(k),
                "fraction_kept": float(k) / max(int(order_tensor.numel()), 1),
                "k_over_D_eff": (float(k) / float(effective_count)) if effective_count > 0.0 else None,
                "accuracy": float(hits) / max(total, 1),
            }
        )
    return {
        "num_features": int(order_tensor.numel()),
        "effective_count": float(effective_count),
        "curve": rows,
        "keep_fraction_for_minus_1pct": reference_keep_fraction(rows, tolerance=0.01),
        "keep_fraction_for_minus_2pct": reference_keep_fraction(rows, tolerance=0.02),
        "keep_fraction_for_minus_5pct": reference_keep_fraction(rows, tolerance=0.05),
    }


def evaluate_all_layer_truncation(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    order: np.ndarray,
    effective_count: float,
) -> dict[str, Any]:
    order_tensor = torch.as_tensor(order, device=device, dtype=torch.long)
    ks = build_truncation_grid(int(order_tensor.numel()), effective_count)
    correct = np.zeros(ks.shape[0], dtype=np.int64)
    total = 0
    num_classes = int(model.num_classes)
    model.eval()
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = normalize_svhn_labels_tensor(targets).to(device, non_blocking=True)
        with torch.enable_grad():
            artifacts = model.forward_with_analysis(inputs)
            logits = artifacts.logits
            activations = [layer.activation for layer in artifacts.layers]
            class_contrib = all_class_contributions(logits, activations, num_classes=num_classes)
        ordered_contrib = class_contrib.index_select(2, order_tensor)
        cumulative = ordered_contrib.cumsum(dim=2)
        residual = logits.detach() - class_contrib.sum(dim=2)
        for idx, k in enumerate(ks.tolist()):
            if k <= 0:
                logits_k = residual
            else:
                logits_k = residual + cumulative[:, :, k - 1]
            correct[idx] += int((logits_k.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
    rows = []
    for k, hits in zip(ks.tolist(), correct.tolist()):
        rows.append(
            {
                "k": int(k),
                "fraction_kept": float(k) / max(int(order_tensor.numel()), 1),
                "k_over_D_eff": (float(k) / float(effective_count)) if effective_count > 0.0 else None,
                "accuracy": float(hits) / max(total, 1),
            }
        )
    return {
        "num_features": int(order_tensor.numel()),
        "effective_count": float(effective_count),
        "curve": rows,
        "keep_fraction_for_minus_1pct": reference_keep_fraction(rows, tolerance=0.01),
        "keep_fraction_for_minus_2pct": reference_keep_fraction(rows, tolerance=0.02),
        "keep_fraction_for_minus_5pct": reference_keep_fraction(rows, tolerance=0.05),
    }


def covariance_effective_rank(codes: np.ndarray) -> float | None:
    if codes.ndim != 2 or codes.shape[0] < 2:
        return None
    centered = codes.astype(np.float64, copy=False)
    centered = centered - centered.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False, full_matrices=False)
    energies = singular_values * singular_values
    total = float(energies.sum())
    if total <= 0.0:
        return None
    probs = energies / total
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(np.exp(entropy))


def top_bottom_agreement(codes: np.ndarray, order: np.ndarray, top_k: int = 64) -> dict[str, float | None]:
    if codes.ndim != 2 or codes.shape[1] == 0:
        return {"top_mean_abs_corr": None, "bottom_mean_abs_corr": None}
    take = min(int(top_k), int(codes.shape[1]))
    top_idx = order[:take]
    bottom_idx = order[-take:]
    result: dict[str, float | None] = {}
    for name, idx in (("top", top_idx), ("bottom", bottom_idx)):
        block = codes[:, idx].astype(np.float64, copy=False)
        if block.shape[1] < 2:
            result[f"{name}_mean_abs_corr"] = None
            continue
        std = block.std(axis=0)
        keep = std > 1e-12
        block = block[:, keep]
        if block.shape[1] < 2:
            result[f"{name}_mean_abs_corr"] = None
            continue
        corr = np.corrcoef(block, rowvar=False)
        triu = corr[np.triu_indices(corr.shape[0], k=1)]
        result[f"{name}_mean_abs_corr"] = float(np.nanmean(np.abs(triu))) if triu.size else None
    return result


def as_serializable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(key): as_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_serializable(value) for value in obj]
    return obj


def save_importance_npz(
    path: Path,
    *,
    values: np.ndarray,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        values=np.asarray(values, dtype=np.float64),
        sorted_importance=np.asarray(metrics["sorted_importance"], dtype=np.float64),
        sort_order=np.asarray(metrics["sort_order"], dtype=np.int64),
        lorenz_curve=np.asarray(metrics["lorenz_curve"], dtype=np.float64),
    )


def save_curve_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    write_csv(path, rows)


def color_map_for_widths(widths: Sequence[int]) -> dict[int, Any]:
    if not widths:
        return {}
    cmap = plt.get_cmap("viridis")
    width_list = list(widths)
    return {width: cmap(index / max(len(width_list) - 1, 1)) for index, width in enumerate(width_list)}


def figure_a_effective_voters(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    primary_importance: str,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), sharex="col")
    grouped_by_mode: dict[str, dict[int, list[dict[str, Any]]]] = {mode: {} for mode in CODE_MODES}
    for row in summary_rows:
        depth = int(row["depth"])
        for mode in CODE_MODES:
            grouped_by_mode[mode].setdefault(depth, []).append(row)
    for row_index, mode in enumerate(CODE_MODES):
        ax_pr = axes[row_index, 0]
        ax_cov = axes[row_index, 1]
        for depth, rows in sorted(grouped_by_mode[mode].items()):
            rows_sorted = sorted(rows, key=lambda item: int(item["width"]))
            widths = [int(item["width"]) for item in rows_sorted]
            d_eff = [float(item[f"{mode}_{primary_importance}_D_eff_PR"]) for item in rows_sorted]
            cov = [float(item[f"{mode}_{primary_importance}_D_eff_q_0.9"]) for item in rows_sorted]
            raw_dim = [float(item[f"D_{mode}"]) for item in rows_sorted]
            ax_pr.plot(widths, d_eff, marker="o", linewidth=1.8, markersize=4.0, label=f"d={depth}")
            ax_pr.plot(widths, raw_dim, linestyle="--", linewidth=0.9, alpha=0.45, color=ax_pr.lines[-1].get_color())
            ax_cov.plot(widths, cov, marker="o", linewidth=1.8, markersize=4.0, label=f"d={depth}")
        ax_pr.set_xscale("log", base=2)
        ax_cov.set_xscale("log", base=2)
        ax_pr.set_title(f"{PLOT_MODE_LABELS[mode]}: Participation Ratio")
        ax_cov.set_title(f"{PLOT_MODE_LABELS[mode]}: Top-k for 90% Importance")
        ax_pr.set_ylabel("Effective Count")
        ax_cov.set_ylabel("Top-k")
        ax_pr.legend(frameon=False, ncol=2)
        ax_cov.legend(frameon=False, ncol=2)
    axes[1, 0].set_xlabel("Width")
    axes[1, 1].set_xlabel("Width")
    fig.suptitle(f"Figure A: Effective Voter Count vs Width [{primary_importance} importance]", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_a_effective_voter_count.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def figure_b_lorenz(
    per_model_results: dict[str, dict[str, Any]],
    outdir: Path,
    *,
    preferred_depths: Sequence[int],
    preferred_widths: Sequence[int],
    primary_importance: str,
    figure_dpi: int,
) -> None:
    available_depths = sorted({int(result["depth"]) for result in per_model_results.values()})
    depths = [depth for depth in preferred_depths if depth in available_depths]
    if not depths and available_depths:
        depths = [available_depths[min(len(available_depths) - 1, len(available_depths) // 2)]]
    if not depths:
        return
    fig, axes = plt.subplots(len(depths), 2, figsize=(12.0, 4.0 * len(depths)), squeeze=False)
    width_colors = color_map_for_widths(preferred_widths)
    for row_idx, depth in enumerate(depths):
        for col_idx, mode in enumerate(CODE_MODES):
            ax = axes[row_idx, col_idx]
            plotted = False
            for width in preferred_widths:
                key = f"d{depth:02d}_w{width:04d}"
                result = per_model_results.get(key)
                if result is None:
                    continue
                curve = np.asarray(result["importance"][mode][primary_importance]["lorenz_curve"], dtype=np.float64)
                xs = np.arange(1, curve.size + 1, dtype=np.float64) / max(curve.size, 1)
                ax.plot(xs, curve, linewidth=1.8, label=f"w={width}", color=width_colors.get(width))
                plotted = True
            if not plotted:
                ax.set_visible(False)
                continue
            ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=0.8, color="#666666", alpha=0.6)
            ax.set_title(f"{PLOT_MODE_LABELS[mode]} | depth={depth}")
            ax.set_xlabel("Fraction of Features")
            ax.set_ylabel("Cumulative Importance")
            ax.legend(frameon=False, ncol=2)
    fig.suptitle("Figure B: Lorenz Curves Across Widths", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_b_lorenz_curves.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def select_plot_depth(summary_rows: Sequence[dict[str, Any]], preferred: int) -> int | None:
    depths = sorted({int(row["depth"]) for row in summary_rows})
    if preferred in depths:
        return preferred
    if depths:
        return depths[len(depths) // 2]
    return None


def figure_c_truncation(
    per_model_results: dict[str, dict[str, Any]],
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    plot_depth: int,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), squeeze=False)
    widths = sorted({int(row["width"]) for row in summary_rows if int(row["depth"]) == plot_depth})
    colors = color_map_for_widths(widths)
    for row_idx, mode in enumerate(CODE_MODES):
        ax_frac = axes[row_idx, 0]
        ax_norm = axes[row_idx, 1]
        plotted = False
        for width in widths:
            key = f"d{plot_depth:02d}_w{width:04d}"
            result = per_model_results.get(key)
            if result is None:
                continue
            curve = result["truncation"][mode]["curve"]
            x_frac = [float(item["fraction_kept"]) for item in curve]
            x_norm = [float(item["k_over_D_eff"]) if item["k_over_D_eff"] is not None else math.nan for item in curve]
            y = [float(item["accuracy"]) for item in curve]
            ax_frac.plot(x_frac, y, marker="o", linewidth=1.6, markersize=3.5, label=f"w={width}", color=colors.get(width))
            ax_norm.plot(x_norm, y, marker="o", linewidth=1.6, markersize=3.5, label=f"w={width}", color=colors.get(width))
            plotted = True
        if not plotted:
            ax_frac.set_visible(False)
            ax_norm.set_visible(False)
            continue
        ax_frac.set_title(f"{PLOT_MODE_LABELS[mode]} | depth={plot_depth} | fraction kept")
        ax_norm.set_title(f"{PLOT_MODE_LABELS[mode]} | depth={plot_depth} | k / D_eff")
        ax_frac.set_xlabel("Fraction of Top Voters Kept")
        ax_norm.set_xlabel("k / D_eff")
        ax_frac.set_ylabel("Test Accuracy")
        ax_norm.set_ylabel("Test Accuracy")
        ax_frac.legend(frameon=False, ncol=2)
        ax_norm.legend(frameon=False, ncol=2)
    fig.suptitle("Figure C: Accuracy Under Voter Truncation", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_c_truncation_accuracy.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def add_simple_trend(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray) -> None:
    if xs.size < 3:
        return
    order = np.argsort(xs)
    xs_sorted = xs[order]
    ys_sorted = ys[order]
    coeffs = np.polyfit(xs_sorted, ys_sorted, deg=1)
    trend = np.polyval(coeffs, xs_sorted)
    ax.plot(xs_sorted, trend, linestyle="--", linewidth=1.0, color="#333333", alpha=0.75)


def figure_d_error_vs_complexity(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    primary_importance: str,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), squeeze=False)
    error = np.asarray([1.0 - float(row["test_accuracy"]) for row in summary_rows], dtype=np.float64)
    x_last = np.asarray([float(row[f"last_layer_{primary_importance}_D_eff_PR"]) for row in summary_rows], dtype=np.float64)
    x_all = np.asarray([float(row[f"all_layers_{primary_importance}_D_eff_PR"]) for row in summary_rows], dtype=np.float64)
    x_width = np.asarray([float(row["width"]) for row in summary_rows], dtype=np.float64)
    x_params = np.asarray([float(row["parameter_count"]) for row in summary_rows], dtype=np.float64)
    for ax, xs, title, xlabel in (
        (axes[0, 0], x_last, "Test Error vs D_eff (Last Layer)", "D_eff_PR"),
        (axes[0, 1], x_all, "Test Error vs D_eff (All Layers)", "D_eff_PR"),
        (axes[1, 0], x_width, "Test Error vs Width", "Width"),
        (axes[1, 1], x_params, "Test Error vs Parameter Count", "Parameter Count"),
    ):
        ax.scatter(xs, error, s=28, alpha=0.82, color="#2a6f97")
        add_simple_trend(ax, xs, error)
        if np.all(xs > 0):
            ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Error")
    fig.suptitle("Figure D: Test Error vs Effective Voter Count and Raw Scale", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_d_error_vs_complexity.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def figure_e_weighted_vs_unweighted(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), squeeze=False)
    for ax, mode in zip(axes[0], CODE_MODES):
        x = np.asarray([float(row[f"{mode}_knn_unweighted_accuracy"]) for row in summary_rows], dtype=np.float64)
        y = np.asarray([float(row[f"{mode}_knn_weighted_accuracy"]) for row in summary_rows], dtype=np.float64)
        ax.scatter(x, y, s=30, alpha=0.82, color="#d98e04")
        lower = min(np.min(x), np.min(y))
        upper = max(np.max(x), np.max(y))
        ax.plot([lower, upper], [lower, upper], linestyle="--", linewidth=1.0, color="#444444", alpha=0.7)
        ax.set_title(f"{PLOT_MODE_LABELS[mode]}")
        ax.set_xlabel("Unweighted sign-kNN accuracy")
        ax.set_ylabel("Weighted sign-kNN accuracy")
    fig.suptitle("Figure E: Weighted vs Unweighted sign-kNN", y=1.02)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_e_weighted_vs_unweighted_knn.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def heatmap_grid(
    summary_rows: Sequence[dict[str, Any]],
    *,
    value_key: str,
) -> tuple[np.ndarray, list[int], list[int]]:
    depths = sorted({int(row["depth"]) for row in summary_rows})
    widths = sorted({int(row["width"]) for row in summary_rows})
    grid = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    depth_index = {depth: idx for idx, depth in enumerate(depths)}
    width_index = {width: idx for idx, width in enumerate(widths)}
    for row in summary_rows:
        grid[depth_index[int(row["depth"])], width_index[int(row["width"])]] = float(row[value_key])
    return grid, depths, widths


def draw_heatmap(ax: plt.Axes, grid: np.ndarray, depths: list[int], widths: list[int], title: str, color_label: str) -> None:
    masked = np.ma.masked_invalid(grid)
    image = ax.imshow(masked, aspect="auto", origin="upper", cmap="viridis")
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels([str(width) for width in widths], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title(title)
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(color_label)


def figure_f_routing_heatmaps(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), squeeze=False)
    entries = (
        ("last_layer_delta_omega_median", "Last Layer: Delta_Omega(r_med)", "Delta_Omega(r_med)"),
        ("all_layers_delta_omega_median", "All Layers: Delta_Omega(r_med)", "Delta_Omega(r_med)"),
        ("last_layer_delta_B_median", "Last Layer: Delta_B(r_med)", "Delta_B(r_med)"),
        ("all_layers_delta_B_median", "All Layers: Delta_B(r_med)", "Delta_B(r_med)"),
    )
    for ax, (key, title, label) in zip(axes.reshape(-1), entries):
        grid, depths, widths = heatmap_grid(summary_rows, value_key=key)
        draw_heatmap(ax, grid, depths, widths, title, label)
    fig.suptitle("Figure F: Normalized vs Unnormalized Routing Class Gap", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_f_routing_gap_heatmaps.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def figure_g_routing_curves(
    per_model_results: dict[str, dict[str, Any]],
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    plot_depth: int,
    figure_dpi: int,
) -> None:
    widths = sorted({int(row["width"]) for row in summary_rows if int(row["depth"]) == plot_depth})
    colors = color_map_for_widths(widths)
    for mode in CODE_MODES:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), squeeze=False)
        panels = (
            ("omega_same", "Omega_same(r)", axes[0, 0]),
            ("omega_diff", "Omega_diff(r)", axes[0, 1]),
            ("B_same", "B_same(r)", axes[1, 0]),
            ("B_diff", "B_diff(r)", axes[1, 1]),
        )
        any_plotted = False
        for width in widths:
            key = f"d{plot_depth:02d}_w{width:04d}"
            result = per_model_results.get(key)
            if result is None:
                continue
            routing = result["routing"][mode]
            xs = routing["radius_bin_centers"]
            for value_key, y_label, ax in panels:
                ys = [math.nan if value is None else float(value) for value in routing[value_key]]
                ax.plot(xs, ys, linewidth=1.7, label=f"w={width}", color=colors.get(width))
                ax.set_xlabel("Input-space L2 distance")
                ax.set_ylabel(y_label)
            any_plotted = True
        if not any_plotted:
            plt.close(fig)
            continue
        for ax in axes.reshape(-1):
            ax.legend(frameon=False, ncol=2)
        fig.suptitle(f"Figure G: Same/Different Routing Distance Curves | {PLOT_MODE_LABELS[mode]} | depth={plot_depth}", y=1.01)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(outdir / f"figure_g_routing_curves_{mode}.{suffix}", dpi=figure_dpi)
        plt.close(fig)


def figure_h_local_purity(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), squeeze=False)
    for row_idx, mode in enumerate(CODE_MODES):
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in summary_rows:
            grouped.setdefault(int(row["depth"]), []).append(row)
        for depth, rows in sorted(grouped.items()):
            rows_sorted = sorted(rows, key=lambda item: int(item["width"]))
            widths = [int(item["width"]) for item in rows_sorted]
            unweighted = [float(item[f"{mode}_knn_unweighted_purity"]) for item in rows_sorted]
            weighted = [float(item[f"{mode}_knn_weighted_purity"]) for item in rows_sorted]
            axes[row_idx, 0].plot(widths, unweighted, marker="o", linewidth=1.7, label=f"d={depth}")
            axes[row_idx, 1].plot(widths, weighted, marker="o", linewidth=1.7, label=f"d={depth}")
        for col_idx, title in enumerate(("Unweighted Hamming", "Weighted Hamming")):
            ax = axes[row_idx, col_idx]
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Width")
            ax.set_ylabel("Label Purity")
            ax.set_title(f"{PLOT_MODE_LABELS[mode]} | {title}")
            ax.legend(frameon=False, ncol=2)
    fig.suptitle("Figure H: Local Routing Purity vs Width", y=1.01)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_h_local_routing_purity.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def figure_i_redundancy(
    summary_rows: Sequence[dict[str, Any]],
    outdir: Path,
    *,
    primary_importance: str,
    figure_dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), squeeze=False)
    for ax, mode in zip(axes[0], CODE_MODES):
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in summary_rows:
            grouped.setdefault(int(row["depth"]), []).append(row)
        for depth, rows in sorted(grouped.items()):
            rows_sorted = sorted(rows, key=lambda item: int(item["width"]))
            widths = [int(item["width"]) for item in rows_sorted]
            ratio = [
                float(item[f"{mode}_{primary_importance}_D_eff_PR"]) / max(float(item[f"D_{mode}"]), 1.0)
                for item in rows_sorted
            ]
            ax.plot(widths, ratio, marker="o", linewidth=1.7, label=f"d={depth}")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Width")
        ax.set_ylabel("D_eff_PR / D")
        ax.set_title(f"{PLOT_MODE_LABELS[mode]}")
        ax.legend(frameon=False, ncol=2)
    fig.suptitle("Figure I: Redundancy Ratio D_eff / D", y=1.02)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(outdir / f"figure_i_redundancy_ratio.{suffix}", dpi=figure_dpi)
    plt.close(fig)


def build_width_summary(summary_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    widths = sorted({int(row["width"]) for row in summary_rows})
    rows_out: list[dict[str, Any]] = []
    for width in widths:
        rows = [row for row in summary_rows if int(row["width"]) == width]
        if not rows:
            continue
        def mean_std(key: str) -> tuple[float, float]:
            values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
            return float(values.mean()), float(values.std(ddof=0))

        row = {"width": int(width), "n_models": int(len(rows))}
        for key in (
            "test_accuracy",
            "last_layer_mean_abs_D_eff_PR",
            "all_layers_mean_abs_D_eff_PR",
            "last_layer_knn_accuracy_gain",
            "all_layers_knn_accuracy_gain",
            "last_layer_trunc_keep_frac_minus_1pct",
            "all_layers_trunc_keep_frac_minus_1pct",
        ):
            mean_value, std_value = mean_std(key)
            row[f"{key}_mean"] = mean_value
            row[f"{key}_std"] = std_value
        rows_out.append(row)
    return rows_out


def generate_top_findings(summary_rows: Sequence[dict[str, Any]], width_rows: Sequence[dict[str, Any]]) -> list[str]:
    findings: list[str] = []
    if not summary_rows:
        return findings

    widths = sorted({int(row["width"]) for row in summary_rows})
    if widths:
        smallest = min(widths)
        largest = max(widths)
        small_rows = [row for row in summary_rows if int(row["width"]) == smallest]
        large_rows = [row for row in summary_rows if int(row["width"]) == largest]
        if small_rows and large_rows:
            small_ratio = np.mean([
                float(row["last_layer_mean_abs_D_eff_PR"]) / max(float(row["D_last_layer"]), 1.0)
                for row in small_rows
            ])
            large_ratio = np.mean([
                float(row["last_layer_mean_abs_D_eff_PR"]) / max(float(row["D_last_layer"]), 1.0)
                for row in large_rows
            ])
            findings.append(
                f"Across the analyzed grid, the last-layer participation-ratio fraction D_eff/D moved from {small_ratio:.3f} at width {smallest} to {large_ratio:.3f} at width {largest}."
            )

    mean_knn_gain_last = float(np.mean([float(row["last_layer_knn_accuracy_gain"]) for row in summary_rows]))
    mean_knn_gain_all = float(np.mean([float(row["all_layers_knn_accuracy_gain"]) for row in summary_rows]))
    findings.append(
        f"Weighted sign-kNN changed accuracy by {mean_knn_gain_last:+.4f} on average for last-layer codes and {mean_knn_gain_all:+.4f} for all-layer codes."
    )

    keep_last = [float(row["last_layer_trunc_keep_frac_minus_1pct"]) for row in summary_rows if row["last_layer_trunc_keep_frac_minus_1pct"] is not None]
    keep_all = [float(row["all_layers_trunc_keep_frac_minus_1pct"]) for row in summary_rows if row["all_layers_trunc_keep_frac_minus_1pct"] is not None]
    if keep_last:
        findings.append(
            f"To stay within 1 percentage point of the full truncation-reference accuracy, the median kept fraction was {np.median(keep_last):.3f} for the last-layer voter ranking."
        )
    if keep_all:
        findings.append(
            f"For the all-layer surrogate ranking, the median kept fraction within the same 1-point tolerance was {np.median(keep_all):.3f}."
        )

    delta_omega = [float(row["last_layer_delta_omega_median"]) for row in summary_rows]
    delta_b = [float(row["last_layer_delta_B_median"]) for row in summary_rows]
    findings.append(
        f"The median last-layer routing gap at r_med was Delta_Omega={np.median(delta_omega):.4f} and Delta_B={np.median(delta_b):.2f}, so the normalized and unnormalized views can be checked side by side rather than conflated."
    )

    if width_rows:
        best_width_row = max(width_rows, key=lambda row: float(row["test_accuracy_mean"]))
        findings.append(
            f"Among widths with multiple depths analyzed, width {int(best_width_row['width'])} had the highest mean test accuracy ({float(best_width_row['test_accuracy_mean']):.4f})."
        )

    return findings[:5]


def write_summary_markdown(
    path: Path,
    *,
    specs: Sequence[ModelSpec],
    analyzed_keys: Sequence[str],
    summary_rows: Sequence[dict[str, Any]],
    width_rows: Sequence[dict[str, Any]],
    pair_mode: str,
    primary_importance: str,
    findings: Sequence[str],
    exclusions: Sequence[str],
    output_dir: Path,
) -> None:
    analyzed_specs = [spec for spec in specs if spec.key in set(analyzed_keys)]
    analyzed_depths = sorted({spec.depth for spec in analyzed_specs})
    analyzed_widths = sorted({spec.width for spec in analyzed_specs})
    lines = [
        "# Effective Voter Summary",
        "",
        "## 1. What Was Computed",
        "",
        "- Per-model sign-code extraction for last-hidden-layer codes and all-layer concatenated codes.",
        "- Last-layer exact gate-only voter strengths from output-layer weights and hidden activations.",
        "- All-layer residual-preserving first-order surrogate voter strengths from class-logit gradients times hidden activations.",
        "- Effective voter counts, Lorenz curves, truncation curves, weighted/unweighted sign-kNN, routing-gap profiles, and local routing purity.",
        "",
        "## 2. Definitions Used",
        "",
        f"- Relevant class pairs defaulted to `{pair_mode}`.",
        f"- The primary importance metric for ranking and weighting was `{primary_importance}`; both `mean_abs` and `rms` were saved.",
        "- Last-layer voter decomposition is exact for these FFNN checkpoints.",
        "- All-layer voter decomposition is a documented surrogate: class-specific hidden contributions are defined by gradient-times-activation, then a residual term is added so the full surrogate recovers the original logits before truncation.",
        "- Routing gaps report both normalized Hamming quantities (`Omega_same`, `Omega_diff`, `Delta_Omega`) and unnormalized bit-count quantities (`B_same`, `B_diff`, `Delta_B`).",
        "",
        "## 3. Which Models Were Analyzed",
        "",
        f"- Checkpoint source: `{DEFAULT_CHECKPOINT_DIR}`",
        f"- Models discovered: `{len(specs)}`",
        f"- Models successfully analyzed in this run: `{len(analyzed_specs)}`",
        f"- Depths analyzed: `{analyzed_depths}`",
        f"- Widths analyzed: `{analyzed_widths}`",
        "",
        "## 4. Main Empirical Findings",
        "",
    ]
    if findings:
        for finding in findings:
            lines.append(f"- {finding}")
    else:
        lines.append("- No findings were generated because no models completed successfully.")
    lines.extend(
        [
            "",
            "## 5. Caveats / Limitations",
            "",
            "- Last-layer voter metrics are exact for this architecture, but all-layer voter metrics are surrogate quantities and should not be overinterpreted as unique causal decompositions.",
            "- For feasibility, the geometry, importance, kNN, and truncation analyses use fixed stratified subsets rather than the entire train/test sets by default.",
            "- Weighted sign-kNN weights are derived from the training-side voter-importance estimate, so changes in that estimate can move the weighted and unweighted comparisons together.",
            "- Missing or failed checkpoints are excluded rather than imputed.",
            "",
            "## 6. Does Effective Voter Count Explain Why More Sign Bits Do Not Overfit?",
            "",
        ]
    )
    if findings:
        lines.append(
            "The analyses in this run can test whether raw code dimension grows faster than the importance-concentrated voter count, whether low-ranked voters can be removed with limited accuracy loss, and whether weighting sign distances only modestly changes local semantic structure. That combination would support the effective-voter hypothesis, but the conclusion should remain conditional on the surrogate choices and the analyzed checkpoint subset."
        )
    else:
        lines.append(
            "This run did not finish enough models to support a balanced answer. The pipeline is in place, but the question remains open until the checkpoint sweep is executed."
        )
    lines.extend(
        [
            "",
            "## Output Paths",
            "",
            f"- Tables: `{output_dir / 'tables'}`",
            f"- Figures: `{output_dir / 'figures'}`",
            f"- Per-model results: `{output_dir / 'per_model'}`",
            f"- Summary artifacts: `{output_dir / 'summaries'}`",
        ]
    )
    if exclusions:
        lines.extend(["", "## Exclusions", ""])
        for item in exclusions:
            lines.append(f"- {item}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_script_snapshot(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, output_dir / Path(__file__).name)
    if DISCOVERY_NOTE_PATH.exists():
        shutil.copy2(DISCOVERY_NOTE_PATH, output_dir / "discovery_note.md")


def model_parameter_count(model: AnalysisFFNN) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def build_subset_index_payload(args: argparse.Namespace, train_labels: np.ndarray, test_labels: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "importance_train": stratified_subset_indices(
            train_labels,
            subset_per_class=args.importance_subset_per_class,
            num_classes=10,
            seed=args.seed + 11,
        ),
        "knn_train": stratified_subset_indices(
            train_labels,
            subset_per_class=args.knn_train_per_class,
            num_classes=10,
            seed=args.seed + 17,
        ),
        "routing_train": stratified_subset_indices(
            train_labels,
            subset_per_class=args.routing_subset_per_class,
            num_classes=10,
            seed=args.seed + 23,
        ),
        "knn_test": stratified_subset_indices(
            test_labels,
            subset_per_class=args.knn_test_per_class,
            num_classes=10,
            seed=args.seed + 31,
        ),
        "trunc_test": stratified_subset_indices(
            test_labels,
            subset_per_class=args.truncation_test_per_class,
            num_classes=10,
            seed=args.seed + 37,
        ),
    }


def save_subset_indices(cache_dir: Path, subset_indices: dict[str, np.ndarray]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_dir / "subset_indices.npz", **subset_indices)


def write_discovery_json(path: Path, specs: Sequence[ModelSpec]) -> None:
    payload = {
        "checkpoint_dir": str(DEFAULT_CHECKPOINT_DIR),
        "num_models": int(len(specs)),
        "depths": sorted({spec.depth for spec in specs}),
        "widths": sorted({spec.width for spec in specs}),
        "models": [{"key": spec.key, "depth": spec.depth, "width": spec.width, "path": str(spec.path)} for spec in specs],
    }
    atomic_json_dump(path, payload)


def process_model(
    spec: ModelSpec,
    *,
    datasets_map: dict[str, Dataset[Any]],
    subset_indices: dict[str, np.ndarray],
    routing_pairwise_l2: np.ndarray,
    routing_pair_meta: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(spec.path)
    model = build_model_from_checkpoint(checkpoint, device)
    parameter_count = model_parameter_count(model)

    full_test_loader = make_loader(
        datasets_map["test_model"],
        batch_size=args.full_eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    importance_loader = make_loader(
        subset_dataset(datasets_map["train_model"], subset_indices["importance_train"]),
        batch_size=args.analysis_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    knn_train_loader = make_loader(
        subset_dataset(datasets_map["train_model"], subset_indices["knn_train"]),
        batch_size=args.analysis_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    knn_test_loader = make_loader(
        subset_dataset(datasets_map["test_model"], subset_indices["knn_test"]),
        batch_size=args.analysis_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    trunc_loader = make_loader(
        subset_dataset(datasets_map["test_model"], subset_indices["trunc_test"]),
        batch_size=args.truncation_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    routing_loader = make_loader(
        subset_dataset(datasets_map["train_model"], subset_indices["routing_train"]),
        batch_size=args.analysis_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )

    full_test_accuracy = evaluate_accuracy(model, full_test_loader, device)
    knn_train_bundle = extract_code_bundle(model, knn_train_loader, device)
    knn_test_bundle = extract_code_bundle(model, knn_test_loader, device)
    routing_bundle = extract_code_bundle(model, routing_loader, device)

    model_dir = output_dir / "per_model" / spec.key
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "caches"

    last_importance = compute_last_layer_importance(model, importance_loader, device, pair_mode=args.pair_mode)
    last_metrics = {name: compute_effective_metrics(values) for name, values in last_importance.items()}
    all_importance: dict[str, np.ndarray] | None = None
    all_metrics: dict[str, dict[str, Any]] | None = None
    if not args.skip_all_layer_voters:
        all_importance = compute_all_layer_importance(model, importance_loader, device, pair_mode=args.pair_mode)
        all_metrics = {name: compute_effective_metrics(values) for name, values in all_importance.items()}

    last_primary_values = last_importance[args.primary_importance]
    last_primary_metrics = last_metrics[args.primary_importance]
    last_knn = run_knn_and_purity(
        knn_train_bundle.last_codes,
        knn_train_bundle.labels,
        knn_test_bundle.last_codes,
        knn_test_bundle.labels,
        k=args.knn_k,
        device=device,
        weights=last_primary_values,
        requested_test_chunk_size=args.knn_test_chunk_size,
        requested_train_block_size=args.knn_train_block_size,
    )

    if all_importance is None or all_metrics is None:
        all_primary_values = np.ones(int(spec.depth * spec.width), dtype=np.float64)
        all_primary_metrics = compute_effective_metrics(all_primary_values)
        all_knn = {
            "k": int(args.knn_k),
            "unweighted_accuracy": math.nan,
            "weighted_accuracy": math.nan,
            "accuracy_gain": math.nan,
            "unweighted_purity": math.nan,
            "weighted_purity": math.nan,
            "purity_gain": math.nan,
            "unweighted_disagreement": math.nan,
            "weighted_disagreement": math.nan,
            "neighbor_overlap": math.nan,
        }
    else:
        all_primary_values = all_importance[args.primary_importance]
        all_primary_metrics = all_metrics[args.primary_importance]
        all_knn = run_knn_and_purity(
            knn_train_bundle.all_codes,
            knn_train_bundle.labels,
            knn_test_bundle.all_codes,
            knn_test_bundle.labels,
            k=args.knn_k,
            device=device,
            weights=all_primary_values,
            requested_test_chunk_size=args.knn_test_chunk_size,
            requested_train_block_size=args.knn_train_block_size,
        )

    last_routing = routing_profile_from_pairs(
        compute_pairwise_hamming(routing_bundle.last_codes, device=device),
        routing_pair_meta,
        code_dim=int(routing_bundle.last_codes.shape[1]),
    )
    all_routing = routing_profile_from_pairs(
        compute_pairwise_hamming(routing_bundle.all_codes, device=device),
        routing_pair_meta,
        code_dim=int(routing_bundle.all_codes.shape[1]),
    )

    last_truncation = evaluate_last_layer_truncation(
        model,
        trunc_loader,
        device,
        order=last_primary_metrics["sort_order"],
        effective_count=float(last_primary_metrics["D_eff_PR"]),
    )
    if args.skip_all_layer_voters:
        all_truncation = {
            "num_features": int(spec.depth * spec.width),
            "effective_count": math.nan,
            "curve": [],
            "keep_fraction_for_minus_1pct": None,
            "keep_fraction_for_minus_2pct": None,
            "keep_fraction_for_minus_5pct": None,
        }
    else:
        all_truncation = evaluate_all_layer_truncation(
            model,
            trunc_loader,
            device,
            order=all_primary_metrics["sort_order"],
            effective_count=float(all_primary_metrics["D_eff_PR"]),
        )

    redundancy = {}
    if not args.skip_redundancy:
        redundancy["last_layer"] = {
            "covariance_effective_rank": covariance_effective_rank(routing_bundle.last_codes),
            **top_bottom_agreement(routing_bundle.last_codes, last_primary_metrics["sort_order"]),
        }
        redundancy["all_layers"] = {
            "covariance_effective_rank": covariance_effective_rank(routing_bundle.all_codes),
            **top_bottom_agreement(routing_bundle.all_codes, all_primary_metrics["sort_order"] if not args.skip_all_layer_voters else np.arange(routing_bundle.all_codes.shape[1])),
        }

    save_importance_npz(model_dir / "importance_last_layer_mean_abs.npz", values=last_importance["mean_abs"], metrics=last_metrics["mean_abs"])
    save_importance_npz(model_dir / "importance_last_layer_rms.npz", values=last_importance["rms"], metrics=last_metrics["rms"])
    if all_importance is not None and all_metrics is not None:
        save_importance_npz(model_dir / "importance_all_layers_mean_abs.npz", values=all_importance["mean_abs"], metrics=all_metrics["mean_abs"])
        save_importance_npz(model_dir / "importance_all_layers_rms.npz", values=all_importance["rms"], metrics=all_metrics["rms"])

    save_curve_csv(model_dir / "truncation_last_layer.csv", last_truncation["curve"])
    save_curve_csv(model_dir / "truncation_all_layers.csv", all_truncation["curve"])
    np.savez_compressed(
        cache_dir / f"{spec.key}_routing_codes.npz",
        labels=routing_bundle.labels.astype(np.int64, copy=False),
        last_codes=routing_bundle.last_codes.astype(np.int8, copy=False),
        all_codes=routing_bundle.all_codes.astype(np.int8, copy=False),
        pairwise_l2=routing_pairwise_l2.astype(np.float32, copy=False),
    )

    model_payload = {
        "key": spec.key,
        "depth": int(spec.depth),
        "width": int(spec.width),
        "checkpoint_path": str(spec.path),
        "checkpoint_train_accuracy": float(checkpoint.get("train_acc")) if checkpoint.get("train_acc") is not None else None,
        "checkpoint_test_accuracy": float(checkpoint.get("test_acc")) if checkpoint.get("test_acc") is not None else None,
        "computed_test_accuracy": float(full_test_accuracy),
        "parameter_count": int(parameter_count),
        "pair_mode": args.pair_mode,
        "primary_importance": args.primary_importance,
        "subsets": {
            "importance_train": int(subset_indices["importance_train"].size),
            "knn_train": int(subset_indices["knn_train"].size),
            "knn_test": int(subset_indices["knn_test"].size),
            "truncation_test": int(subset_indices["trunc_test"].size),
            "routing_train": int(subset_indices["routing_train"].size),
        },
        "dimensions": {
            "D_last_layer": int(routing_bundle.last_codes.shape[1]),
            "D_all_layers": int(routing_bundle.all_codes.shape[1]),
        },
        "importance": {
            "last_layer": {name: as_serializable(metrics) for name, metrics in last_metrics.items()},
            "all_layers": ({name: as_serializable(metrics) for name, metrics in all_metrics.items()} if all_metrics is not None else None),
        },
        "knn": {
            "last_layer": as_serializable(last_knn),
            "all_layers": as_serializable(all_knn),
        },
        "routing": {
            "last_layer": as_serializable(last_routing),
            "all_layers": as_serializable(all_routing),
        },
        "truncation": {
            "last_layer": as_serializable(last_truncation),
            "all_layers": as_serializable(all_truncation),
        },
        "redundancy": as_serializable(redundancy),
    }
    atomic_json_dump(model_dir / "summary.json", model_payload)

    compact_payload = {
        "key": spec.key,
        "depth": int(spec.depth),
        "width": int(spec.width),
        "importance": {
            "last_layer": {
                args.primary_importance: {
                    "lorenz_curve": as_serializable(last_primary_metrics["lorenz_curve"]),
                }
            },
            "all_layers": (
                {
                    args.primary_importance: {
                        "lorenz_curve": as_serializable(all_primary_metrics["lorenz_curve"]),
                    }
                }
                if all_metrics is not None
                else None
            ),
        },
        "routing": {
            "last_layer": {
                key: last_routing[key]
                for key in (
                    "radius_bin_centers",
                    "omega_same",
                    "omega_diff",
                    "B_same",
                    "B_diff",
                    "delta_omega_median",
                    "Delta_B_median",
                )
            },
            "all_layers": {
                key: all_routing[key]
                for key in (
                    "radius_bin_centers",
                    "omega_same",
                    "omega_diff",
                    "B_same",
                    "B_diff",
                    "delta_omega_median",
                    "Delta_B_median",
                )
            },
        },
        "truncation": {
            "last_layer": {"curve": last_truncation["curve"]},
            "all_layers": {"curve": all_truncation["curve"]},
        },
    }

    summary_row = {
        "key": spec.key,
        "depth": int(spec.depth),
        "width": int(spec.width),
        "parameter_count": int(parameter_count),
        "test_accuracy": float(full_test_accuracy),
        "checkpoint_test_accuracy": float(checkpoint.get("test_acc")) if checkpoint.get("test_acc") is not None else None,
        "checkpoint_train_accuracy": float(checkpoint.get("train_acc")) if checkpoint.get("train_acc") is not None else None,
        "D_last_layer": int(routing_bundle.last_codes.shape[1]),
        "D_all_layers": int(routing_bundle.all_codes.shape[1]),
        "last_layer_knn_unweighted_accuracy": float(last_knn["unweighted_accuracy"]),
        "last_layer_knn_weighted_accuracy": float(last_knn["weighted_accuracy"]),
        "last_layer_knn_accuracy_gain": float(last_knn["accuracy_gain"]),
        "last_layer_knn_unweighted_purity": float(last_knn["unweighted_purity"]),
        "last_layer_knn_weighted_purity": float(last_knn["weighted_purity"]),
        "all_layers_knn_unweighted_accuracy": float(all_knn["unweighted_accuracy"]),
        "all_layers_knn_weighted_accuracy": float(all_knn["weighted_accuracy"]),
        "all_layers_knn_accuracy_gain": float(all_knn["accuracy_gain"]),
        "all_layers_knn_unweighted_purity": float(all_knn["unweighted_purity"]),
        "all_layers_knn_weighted_purity": float(all_knn["weighted_purity"]),
        "last_layer_delta_omega_median": float(last_routing["delta_omega_median"]) if last_routing["delta_omega_median"] is not None else math.nan,
        "last_layer_delta_B_median": float(last_routing["Delta_B_median"]) if last_routing["Delta_B_median"] is not None else math.nan,
        "all_layers_delta_omega_median": float(all_routing["delta_omega_median"]) if all_routing["delta_omega_median"] is not None else math.nan,
        "all_layers_delta_B_median": float(all_routing["Delta_B_median"]) if all_routing["Delta_B_median"] is not None else math.nan,
        "last_layer_trunc_keep_frac_minus_1pct": last_truncation["keep_fraction_for_minus_1pct"],
        "all_layers_trunc_keep_frac_minus_1pct": all_truncation["keep_fraction_for_minus_1pct"],
    }

    for importance_name in PRIMARY_IMPORTANCE:
        metrics = last_metrics[importance_name]
        summary_row[f"last_layer_{importance_name}_D_eff_PR"] = float(metrics["D_eff_PR"])
        summary_row[f"last_layer_{importance_name}_D_eff_q_0.8"] = coverage_value(metrics, 0.8)
        summary_row[f"last_layer_{importance_name}_D_eff_q_0.9"] = coverage_value(metrics, 0.9)
        summary_row[f"last_layer_{importance_name}_D_eff_q_0.95"] = coverage_value(metrics, 0.95)
        summary_row[f"last_layer_{importance_name}_D_eff_q_0.99"] = coverage_value(metrics, 0.99)
        summary_row[f"last_layer_{importance_name}_tau_0.5"] = threshold_value(metrics, 0.5)
        summary_row[f"last_layer_{importance_name}_tau_1.0"] = threshold_value(metrics, 1.0)
        summary_row[f"last_layer_{importance_name}_tau_2.0"] = threshold_value(metrics, 2.0)
        summary_row[f"last_layer_{importance_name}_tau_5.0"] = threshold_value(metrics, 5.0)

    if all_metrics is not None:
        for importance_name in PRIMARY_IMPORTANCE:
            metrics = all_metrics[importance_name]
            summary_row[f"all_layers_{importance_name}_D_eff_PR"] = float(metrics["D_eff_PR"])
            summary_row[f"all_layers_{importance_name}_D_eff_q_0.8"] = coverage_value(metrics, 0.8)
            summary_row[f"all_layers_{importance_name}_D_eff_q_0.9"] = coverage_value(metrics, 0.9)
            summary_row[f"all_layers_{importance_name}_D_eff_q_0.95"] = coverage_value(metrics, 0.95)
            summary_row[f"all_layers_{importance_name}_D_eff_q_0.99"] = coverage_value(metrics, 0.99)
            summary_row[f"all_layers_{importance_name}_tau_0.5"] = threshold_value(metrics, 0.5)
            summary_row[f"all_layers_{importance_name}_tau_1.0"] = threshold_value(metrics, 1.0)
            summary_row[f"all_layers_{importance_name}_tau_2.0"] = threshold_value(metrics, 2.0)
            summary_row[f"all_layers_{importance_name}_tau_5.0"] = threshold_value(metrics, 5.0)
    else:
        for importance_name in PRIMARY_IMPORTANCE:
            for suffix in (
                "D_eff_PR",
                "D_eff_q_0.8",
                "D_eff_q_0.9",
                "D_eff_q_0.95",
                "D_eff_q_0.99",
                "tau_0.5",
                "tau_1.0",
                "tau_2.0",
                "tau_5.0",
            ):
                summary_row[f"all_layers_{importance_name}_{suffix}"] = math.nan

    return {
        "summary_row": summary_row,
        "model_payload": compact_payload,
    }


def main() -> None:
    args = parse_args()
    configure_runtime(args.seed)

    output_dir = args.output_dir.resolve()
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    summaries_dir = output_dir / "summaries"
    caches_dir = output_dir / "caches"
    for path in (tables_dir, figures_dir, summaries_dir, caches_dir, output_dir / "per_model"):
        path.mkdir(parents=True, exist_ok=True)
    save_script_snapshot(summaries_dir)

    device = resolve_device(args.device)
    log(f"Using device: {device}")

    specs = discover_checkpoints(args.checkpoint_dir.resolve(), depths=args.depths, widths=args.widths)
    if not specs:
        raise SystemExit(f"No checkpoints found under {args.checkpoint_dir}")
    write_discovery_json(caches_dir / "discovery.json", specs)

    log(f"Discovered {len(specs)} checkpoints.")
    datasets_map = build_svhn_datasets(args.data_root.resolve())
    train_labels = extract_dataset_labels(datasets_map["train_raw"])
    test_labels = extract_dataset_labels(datasets_map["test_model"])
    subset_indices = build_subset_index_payload(args, train_labels, test_labels)
    save_subset_indices(caches_dir, subset_indices)
    log("Computing shared routing-subset input-space distances.")
    routing_raw_inputs, routing_raw_labels = collect_raw_subset(
        datasets_map["train_raw"],
        subset_indices["routing_train"],
        batch_size=args.analysis_batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    routing_pairwise_l2 = compute_pairwise_l2(routing_raw_inputs, device=device)
    routing_pair_meta = build_pair_metadata(routing_pairwise_l2, routing_raw_labels, num_bins=args.routing_num_bins)
    atomic_json_dump(
        caches_dir / "routing_pair_metadata.json",
        {
            "subset_size": int(routing_raw_labels.shape[0]),
            "radius_bin_edges": [float(x) for x in routing_pair_meta["bin_edges"]],
            "radius_bin_centers": [float(x) for x in routing_pair_meta["bin_centers"]],
            "median_radius": float(routing_pair_meta["median_radius"]),
            "median_bin_index": int(routing_pair_meta["median_bin_index"]),
            "median_bin_center": float(routing_pair_meta["median_bin_center"]),
            "same_pair_count": int(routing_pair_meta["same_pair_count"]),
            "diff_pair_count": int(routing_pair_meta["diff_pair_count"]),
        },
    )

    summary_rows: list[dict[str, Any]] = []
    per_model_results: dict[str, dict[str, Any]] = {}
    exclusions: list[str] = []
    processed = 0

    for spec in specs:
        if args.smoke_max_models and processed >= int(args.smoke_max_models):
            break
        log(f"Processing {spec.key}")
        started = time.time()
        try:
            result = process_model(
                spec,
                datasets_map=datasets_map,
                subset_indices=subset_indices,
                routing_pairwise_l2=routing_pairwise_l2,
                routing_pair_meta=routing_pair_meta,
                args=args,
                device=device,
                output_dir=output_dir,
            )
        except torch.cuda.OutOfMemoryError as exc:
            message = f"{spec.key}: skipped after CUDA OOM ({exc})"
            warnings.warn(message)
            exclusions.append(message)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        except Exception as exc:
            message = f"{spec.key}: skipped after failure ({type(exc).__name__}: {exc})"
            warnings.warn(message)
            exclusions.append(message)
            continue

        summary_rows.append(result["summary_row"])
        per_model_results[spec.key] = result["model_payload"]
        processed += 1
        log(f"Finished {spec.key} in {time.time() - started:.1f}s")

    summary_rows = sorted(summary_rows, key=lambda row: (int(row["depth"]), int(row["width"])))
    width_rows = build_width_summary(summary_rows)
    findings = generate_top_findings(summary_rows, width_rows)

    atomic_json_dump(tables_dir / "per_model_summary.json", summary_rows)
    write_csv(tables_dir / "per_model_summary.csv", summary_rows)
    atomic_json_dump(tables_dir / "width_scaling_summary.json", width_rows)
    write_csv(tables_dir / "width_scaling_summary.csv", width_rows)
    atomic_json_dump(caches_dir / "completed_model_payloads.json", per_model_results)
    atomic_json_dump(caches_dir / "exclusions.json", exclusions)

    write_summary_markdown(
        summaries_dir / "summary.md",
        specs=specs,
        analyzed_keys=list(per_model_results.keys()),
        summary_rows=summary_rows,
        width_rows=width_rows,
        pair_mode=args.pair_mode,
        primary_importance=args.primary_importance,
        findings=findings,
        exclusions=exclusions,
        output_dir=output_dir,
    )

    if summary_rows and not args.skip_figures:
        plot_depth = select_plot_depth(summary_rows, preferred=6)
        figure_a_effective_voters(summary_rows, figures_dir, primary_importance=args.primary_importance, figure_dpi=args.figure_dpi)
        figure_b_lorenz(
            per_model_results,
            figures_dir,
            preferred_depths=(6, 10),
            preferred_widths=(32, 64, 128, 256, 512, 1024),
            primary_importance=args.primary_importance,
            figure_dpi=args.figure_dpi,
        )
        if plot_depth is not None:
            figure_c_truncation(per_model_results, summary_rows, figures_dir, plot_depth=plot_depth, figure_dpi=args.figure_dpi)
            figure_g_routing_curves(per_model_results, summary_rows, figures_dir, plot_depth=plot_depth, figure_dpi=args.figure_dpi)
        figure_d_error_vs_complexity(summary_rows, figures_dir, primary_importance=args.primary_importance, figure_dpi=args.figure_dpi)
        figure_e_weighted_vs_unweighted(summary_rows, figures_dir, figure_dpi=args.figure_dpi)
        figure_f_routing_heatmaps(summary_rows, figures_dir, figure_dpi=args.figure_dpi)
        figure_h_local_purity(summary_rows, figures_dir, figure_dpi=args.figure_dpi)
        if not args.skip_redundancy:
            figure_i_redundancy(summary_rows, figures_dir, primary_importance=args.primary_importance, figure_dpi=args.figure_dpi)

    print()
    print(f"Tables saved to: {tables_dir}")
    print(f"Figures saved to: {figures_dir}")
    print(f"Markdown report saved to: {summaries_dir / 'summary.md'}")
    print("Top 5 findings:")
    if findings:
        for index, finding in enumerate(findings[:5], start=1):
            print(f"{index}. {finding}")
    else:
        print("1. No models completed, so no empirical findings were produced.")


if __name__ == "__main__":
    main()
