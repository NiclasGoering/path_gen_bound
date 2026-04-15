#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

try:
    from torchvision import datasets
except ImportError as exc:  # pragma: no cover
    raise SystemExit("torchvision is required to load SVHN/CIFAR datasets") from exc


THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parent
GATE_STAB_DIR = PAPER_DIR / "gate_stab"
REPO_ROOT = PAPER_DIR.parent
DEFAULT_CHECKPOINT_DIR = GATE_STAB_DIR / "outputs_silusvhn2" / "model_checkpoints"
DEFAULT_OUTDIR = GATE_STAB_DIR / "outputs_silusvhn2" / "ecc_analysis"
DEFAULT_DATA_ROOT = REPO_ROOT / "data"

if str(GATE_STAB_DIR) not in sys.path:
    sys.path.insert(0, str(GATE_STAB_DIR))

from run import FFNN, default_knn_train_chunk_size, get_dataset_config, get_popcount_lut, pack_sign_codes


DEFAULT_SUBSET = 10_000
DEFAULT_TEST_SUBSET = 10_000
DEFAULT_BATCH_SIZE = 512
DEFAULT_NUM_WORKERS = 4
DEFAULT_KNN_K = 5


@dataclass
class ECCResult:
    checkpoint_path: str = ""
    family: str = "ffnn"
    activation: str = ""
    width: int = 0
    depth: int = 0
    seed: int = 0
    dataset: str = ""

    D: int = 0
    D_last: int = 0
    num_classes: int = 0

    epsilon_bar: float = 0.0
    delta_min: float = 0.0
    gamma: float = 0.0
    ecc_bound: float = 1.0

    epsilon_bar_last: float = 0.0
    delta_min_last: float = 0.0
    gamma_last: float = 0.0
    ecc_bound_last: float = 1.0

    epsilon_per_class: list[float] = field(default_factory=list)
    centroid_distances: list[float] = field(default_factory=list)
    per_layer_within_hamming: list[float] = field(default_factory=list)
    per_layer_dims: list[int] = field(default_factory=list)
    per_layer_epsilon_bar: list[float] = field(default_factory=list)
    per_layer_delta_min: list[float] = field(default_factory=list)
    per_layer_gamma: list[float] = field(default_factory=list)
    per_layer_ecc_bound: list[float] = field(default_factory=list)

    test_accuracy: float = 0.0
    sign_knn_accuracy: float = 0.0
    sign_knn_last_accuracy: float = 0.0

    extraction_time_s: float = 0.0
    total_time_s: float = 0.0


def _normalize_activation(name: str | None) -> str:
    return str(name or "relu").strip().lower()


def _sign_source_is_pre_activation(model: FFNN) -> bool:
    return str(model.activation_name).lower() in {"silu", "gelu", "tanh"}


def build_ffnn_from_checkpoint(ckpt: dict[str, Any], device: torch.device) -> FFNN:
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model_state")
    if state_dict is None:
        raise KeyError("Checkpoint does not contain model_state_dict/state_dict/model_state")

    model = FFNN(
        depth=int(ckpt["depth"]),
        width=int(ckpt["width"]),
        activation=_normalize_activation(ckpt.get("activation", "relu")),
        input_dim=int(ckpt.get("input_dim", 3 * 32 * 32)),
        num_classes=int(ckpt.get("num_classes", 10)),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_dataset(name: str, split: str, data_root: Path) -> Dataset:
    cfg = get_dataset_config(name)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(cfg["mean"], cfg["std"]),
        ]
    )
    if name == "cifar10":
        return datasets.CIFAR10(
            root=str(data_root),
            train=(split == "train"),
            transform=transform,
            download=True,
        )
    if name == "svhn":
        return datasets.SVHN(
            root=str(data_root),
            split=("train" if split == "train" else "test"),
            transform=transform,
            download=True,
        )
    raise ValueError(f"Unsupported dataset: {name}")


def make_loader(
    dataset: Dataset,
    subset_size: int,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    if subset_size <= 0 or subset_size >= len(dataset):
        subset = dataset
    else:
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(dataset), size=subset_size, replace=False).tolist()
        subset = Subset(dataset, indices)

    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
    }
    return DataLoader(subset, **loader_kwargs)


def get_loader_pair(
    dataset_name: str,
    *,
    train_subset: int,
    test_subset: int,
    batch_size: int,
    num_workers: int,
    data_root: Path,
    cache: dict[tuple[str, int, int, int, str], tuple[DataLoader, DataLoader]],
) -> tuple[DataLoader, DataLoader]:
    cache_key = (
        str(dataset_name).lower(),
        int(train_subset),
        int(test_subset),
        int(batch_size),
        f"{data_root.resolve()}::{int(num_workers)}",
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    train_ds = load_dataset(dataset_name, "train", data_root)
    test_ds = load_dataset(dataset_name, "test", data_root)
    train_loader = make_loader(
        train_ds,
        train_subset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=42,
    )
    test_loader = make_loader(
        test_ds,
        test_subset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=99,
    )
    cache[cache_key] = (train_loader, test_loader)
    return train_loader, test_loader


@torch.inference_mode()
def compute_test_accuracy(model: FFNN, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    for inputs, targets in loader:
        logits = model(inputs.to(device, non_blocking=True))
        preds = logits.argmax(dim=1)
        correct += (preds == targets.to(device, non_blocking=True)).sum().item()
        total += targets.size(0)
    return correct / max(total, 1)


@torch.inference_mode()
def extract_sign_codes(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    layer_outputs: list[list[torch.Tensor]] = []
    label_batches: list[torch.Tensor] = []
    use_pre_activation = _sign_source_is_pre_activation(model)

    for inputs, targets in loader:
        hidden = inputs.to(device, non_blocking=True).view(inputs.size(0), -1)
        batch_signs = []
        for layer in model.hidden_layers:
            pre = layer(hidden)
            hidden = model.activation(pre)
            sign_source = pre if use_pre_activation else hidden
            signs = torch.sign(sign_source)
            signs[signs == 0] = 1
            batch_signs.append(signs.to(torch.int8).cpu())

        if not layer_outputs:
            layer_outputs = [[] for _ in batch_signs]
        for index, signs in enumerate(batch_signs):
            layer_outputs[index].append(signs)
        label_batches.append(targets.cpu())

    per_layer = [torch.cat(parts, dim=0) for parts in layer_outputs]
    labels = torch.cat(label_batches, dim=0)
    full_signs = torch.cat(per_layer, dim=1)
    return full_signs, labels, per_layer


def compute_class_centroids(signs: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    centroids = np.zeros((num_classes, signs.shape[1]), dtype=np.int8)
    for cls in range(num_classes):
        mask = labels == cls
        if not np.any(mask):
            continue
        class_sum = signs[mask].astype(np.int32, copy=False).sum(axis=0)
        centroids[cls] = np.where(class_sum >= 0, 1, -1).astype(np.int8)
    return centroids


def hamming_to_class_centroid(signs: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    targets = centroids[labels]
    return (signs != targets).mean(axis=1, dtype=np.float64)


def centroid_pairwise_hamming(centroids: np.ndarray) -> np.ndarray:
    num_classes = centroids.shape[0]
    pw = np.zeros((num_classes, num_classes), dtype=np.float64)
    for lhs in range(num_classes):
        for rhs in range(lhs + 1, num_classes):
            distance = np.mean(centroids[lhs] != centroids[rhs])
            pw[lhs, rhs] = distance
            pw[rhs, lhs] = distance
    return pw


def compute_ecc_quantities(signs: np.ndarray, labels: np.ndarray, num_classes: int) -> dict[str, Any]:
    centroids = compute_class_centroids(signs, labels, num_classes)
    dists = hamming_to_class_centroid(signs, centroids, labels)
    pw = centroid_pairwise_hamming(centroids)
    active_classes = [cls for cls in range(num_classes) if np.any(labels == cls)]

    centroid_distances = [
        float(pw[lhs, rhs])
        for lhs in active_classes
        for rhs in active_classes
        if rhs > lhs
    ]
    valid_distances = [value for value in centroid_distances if np.isfinite(value)]
    delta_min = float(min(valid_distances)) if valid_distances else 0.0
    epsilon_bar = float(np.mean(dists)) if dists.size else 0.0
    gamma = delta_min / 2.0 - epsilon_bar
    exponent = -2.0 * signs.shape[1] * gamma * gamma
    bound = 1.0 if gamma <= 0 else float(min(1.0, num_classes * math.exp(max(exponent, -500.0))))

    epsilon_per_class = []
    for cls in range(num_classes):
        mask = labels == cls
        epsilon_per_class.append(float(np.mean(dists[mask])) if np.any(mask) else 0.0)

    return {
        "centroids": centroids,
        "dists": dists,
        "epsilon_bar": epsilon_bar,
        "delta_min": delta_min,
        "gamma": float(gamma),
        "ecc_bound": bound,
        "epsilon_per_class": epsilon_per_class,
        "centroid_distances": centroid_distances,
    }


def per_layer_within_class_hamming(
    per_layer_signs: list[np.ndarray],
    labels: np.ndarray,
    num_classes: int,
    *,
    max_pairs: int = 50_000,
    seed: int = 0,
) -> list[float]:
    rng = np.random.RandomState(seed)
    values = []
    pairs_per_class = max(max_pairs // max(num_classes, 1), 1)
    for layer_signs in per_layer_signs:
        total = 0.0
        count = 0
        for cls in range(num_classes):
            idx = np.flatnonzero(labels == cls)
            if idx.size < 2:
                continue
            n_pairs = min(pairs_per_class, (idx.size * (idx.size - 1)) // 2)
            for _ in range(n_pairs):
                choice = rng.choice(idx.size, size=2, replace=False)
                total += np.mean(layer_signs[idx[choice[0]]] != layer_signs[idx[choice[1]]])
                count += 1
        values.append(float(total / max(count, 1)))
    return values


def packed_sign_knn_accuracy(
    train_signs: torch.Tensor,
    train_labels: torch.Tensor,
    test_signs: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    k: int,
    device: torch.device,
    batch_size: int,
    train_chunk_size: int | None = None,
) -> float:
    device = torch.device(device)
    k = max(1, min(int(k), int(train_labels.size(0))))
    train_packed = pack_sign_codes(train_signs.to(torch.int8))
    test_packed = pack_sign_codes(test_signs.to(torch.int8))

    train_packed = train_packed.to(device=device, dtype=torch.uint8, non_blocking=True)
    test_packed = test_packed.to(device=device, dtype=torch.uint8, non_blocking=True)
    train_labels = train_labels.to(device=device, non_blocking=True)
    test_labels = test_labels.to(device=device, non_blocking=True)

    packed_dim = int(train_packed.size(1))
    if train_chunk_size is None:
        train_chunk_size = default_knn_train_chunk_size(batch_size, packed_dim)
    train_chunk_size = max(int(train_chunk_size), int(k))

    popcount_lut = get_popcount_lut(device)
    correct = 0

    for start in range(0, test_packed.size(0), batch_size):
        batch = test_packed[start:start + batch_size]
        best_dists = None
        best_labels = None

        for offset in range(0, train_packed.size(0), train_chunk_size):
            train_chunk = train_packed[offset:offset + train_chunk_size]
            xor = torch.bitwise_xor(batch[:, None, :], train_chunk[None, :, :])
            dists = popcount_lut[xor.long()].sum(dim=-1, dtype=torch.int32)
            chunk_labels = train_labels[offset:offset + train_chunk.size(0)].unsqueeze(0).expand(batch.size(0), -1)

            if best_dists is None:
                merged_dists = dists
                merged_labels = chunk_labels
            else:
                merged_dists = torch.cat([best_dists, dists], dim=1)
                merged_labels = torch.cat([best_labels, chunk_labels], dim=1)

            best_dists, topk_idx = merged_dists.topk(k, dim=1, largest=False)
            best_labels = merged_labels.gather(1, topk_idx)

        preds = torch.mode(best_labels, dim=1).values
        correct += (preds == test_labels[start:start + batch_size]).sum().item()

    return correct / max(int(test_labels.size(0)), 1)


def analyse_checkpoint(
    ckpt_path: Path,
    *,
    dataset_override: str | None,
    train_subset: int,
    test_subset: int,
    batch_size: int,
    num_workers: int,
    knn_k: int,
    knn_batch_size: int,
    device: torch.device,
    data_root: Path,
    loader_cache: dict[tuple[str, int, int, int, str], tuple[DataLoader, DataLoader]],
) -> ECCResult:
    start_time = time.time()
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}")

    dataset_name = str(dataset_override or checkpoint.get("dataset") or "svhn").lower()
    result = ECCResult(
        checkpoint_path=str(ckpt_path),
        family="ffnn",
        activation=_normalize_activation(checkpoint.get("activation", "relu")),
        width=int(checkpoint["width"]),
        depth=int(checkpoint["depth"]),
        seed=int(checkpoint.get("seed", 0)),
        dataset=dataset_name,
        num_classes=int(checkpoint.get("num_classes", 10)),
    )

    model = build_ffnn_from_checkpoint(checkpoint, device)
    train_loader, test_loader = get_loader_pair(
        dataset_name,
        train_subset=train_subset,
        test_subset=test_subset,
        batch_size=batch_size,
        num_workers=num_workers,
        data_root=data_root,
        cache=loader_cache,
    )

    result.test_accuracy = compute_test_accuracy(model, test_loader, device)

    extract_start = time.time()
    train_signs_full_t, train_labels_t, train_per_layer_t = extract_sign_codes(model, train_loader, device)
    test_signs_full_t, test_labels_t, test_per_layer_t = extract_sign_codes(model, test_loader, device)
    result.extraction_time_s = time.time() - extract_start

    result.D = int(train_signs_full_t.size(1))
    result.D_last = int(train_per_layer_t[-1].size(1))
    result.per_layer_dims = [int(t.size(1)) for t in train_per_layer_t]

    train_signs_full = train_signs_full_t.numpy()
    train_labels = train_labels_t.numpy().astype(np.int64, copy=False)
    train_last = train_per_layer_t[-1].numpy()
    train_per_layer = [tensor.numpy() for tensor in train_per_layer_t]
    per_layer_metrics = [compute_ecc_quantities(layer_signs, train_labels, result.num_classes) for layer_signs in train_per_layer]

    full_metrics = compute_ecc_quantities(train_signs_full, train_labels, result.num_classes)
    last_metrics = compute_ecc_quantities(train_last, train_labels, result.num_classes)

    result.epsilon_bar = full_metrics["epsilon_bar"]
    result.delta_min = full_metrics["delta_min"]
    result.gamma = full_metrics["gamma"]
    result.ecc_bound = full_metrics["ecc_bound"]
    result.epsilon_per_class = full_metrics["epsilon_per_class"]
    result.centroid_distances = full_metrics["centroid_distances"]

    result.epsilon_bar_last = last_metrics["epsilon_bar"]
    result.delta_min_last = last_metrics["delta_min"]
    result.gamma_last = last_metrics["gamma"]
    result.ecc_bound_last = last_metrics["ecc_bound"]
    result.per_layer_epsilon_bar = [float(metrics["epsilon_bar"]) for metrics in per_layer_metrics]
    result.per_layer_delta_min = [float(metrics["delta_min"]) for metrics in per_layer_metrics]
    result.per_layer_gamma = [float(metrics["gamma"]) for metrics in per_layer_metrics]
    result.per_layer_ecc_bound = [float(metrics["ecc_bound"]) for metrics in per_layer_metrics]

    result.per_layer_within_hamming = per_layer_within_class_hamming(
        train_per_layer,
        train_labels,
        result.num_classes,
        seed=result.seed,
    )

    result.sign_knn_accuracy = packed_sign_knn_accuracy(
        train_signs_full_t,
        train_labels_t,
        test_signs_full_t,
        test_labels_t,
        k=knn_k,
        device=device,
        batch_size=knn_batch_size,
    )
    result.sign_knn_last_accuracy = packed_sign_knn_accuracy(
        train_per_layer_t[-1],
        train_labels_t,
        test_per_layer_t[-1],
        test_labels_t,
        k=knn_k,
        device=device,
        batch_size=knn_batch_size,
    )

    result.total_time_s = time.time() - start_time
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def plot_ecc_summary(results: list[dict[str, Any]], outdir: Path) -> None:
    if not results:
        return

    widths = np.array([r["width"] for r in results], dtype=float)
    depths = np.array([r["depth"] for r in results], dtype=float)
    epsilons = np.array([r["epsilon_bar"] for r in results], dtype=float)
    deltas = np.array([r["delta_min"] for r in results], dtype=float)
    gammas = np.array([r["gamma"] for r in results], dtype=float)
    test_errors = 1.0 - np.array([r["test_accuracy"] for r in results], dtype=float)
    bounds = np.array([r["ecc_bound"] for r in results], dtype=float)

    cmap = plt.cm.viridis
    norm = plt.Normalize(depths.min(), depths.max())
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    ax = axes[0, 0]
    ax.scatter(widths, epsilons, c=depths, cmap=cmap, norm=norm, s=42, edgecolors="k", linewidths=0.3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width")
    ax.set_ylabel(r"$\bar{\varepsilon}$")
    ax.set_title("(a) Noise Rate")

    ax = axes[0, 1]
    ax.scatter(widths, deltas, c=depths, cmap=cmap, norm=norm, s=42, edgecolors="k", linewidths=0.3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width")
    ax.set_ylabel(r"$\delta_{\min}$")
    ax.set_title("(b) Min Centroid Distance")

    ax = axes[1, 0]
    ax.scatter(widths, gammas, c=depths, cmap=cmap, norm=norm, s=42, edgecolors="k", linewidths=0.3)
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width")
    ax.set_ylabel(r"$\Gamma$")
    ax.set_title("(c) Coding Margin")

    ax = axes[1, 1]
    valid = gammas > 0
    if np.any(valid):
        ax.scatter(bounds[valid], test_errors[valid], c=depths[valid], cmap=cmap, norm=norm, s=42, edgecolors="k", linewidths=0.3)
        lo = max(min(bounds[valid].min(), test_errors[valid].min()) * 0.5, 1e-6)
        ax.plot([lo, 1.0], [lo, 1.0], "r--", linewidth=1.0, alpha=0.7)
    invalid = ~valid
    if np.any(invalid):
        ax.scatter(np.ones(np.count_nonzero(invalid)), test_errors[invalid], c=depths[invalid], cmap=cmap, norm=norm, s=20, marker="x", alpha=0.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$C \cdot e^{-2 D \Gamma^2}$")
    ax.set_ylabel("Test Error")
    ax.set_title("(d) Test Error vs ECC Bound")

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="Depth", shrink=0.65)
    fig.tight_layout()
    fig.savefig(outdir / "ecc_summary_4panel.png", dpi=180, bbox_inches="tight")
    fig.savefig(outdir / "ecc_summary_4panel.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_per_layer_hamming_cascade(results: list[dict[str, Any]], outdir: Path) -> None:
    cascade_rows = [
        row for row in results
        if row.get("per_layer_within_hamming") and row.get("depth") and row.get("width")
    ]
    if not cascade_rows:
        return

    depths = sorted({int(row["depth"]) for row in cascade_rows})
    widths = np.array([float(row["width"]) for row in cascade_rows], dtype=float)
    log_widths = np.log2(widths)
    width_lo = float(log_widths.min())
    width_hi = float(log_widths.max())
    cmap = plt.cm.inferno
    depth_norm = plt.Normalize(min(depths), max(depths))

    def width_alpha(width: float) -> float:
        if width_hi <= width_lo:
            return 0.55
        t = (math.log2(float(width)) - width_lo) / (width_hi - width_lo)
        return 0.12 + 0.58 * float(t)

    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)

    for row in sorted(cascade_rows, key=lambda item: (int(item["depth"]), int(item["width"]))):
        depth = int(row["depth"])
        width = int(row["width"])
        y = np.asarray(row["per_layer_within_hamming"], dtype=float)
        if y.size == 0:
            continue
        x = np.arange(1, y.size + 1, dtype=int)
        color = cmap(depth_norm(depth))
        alpha = width_alpha(width)

        ax_linear.plot(x, y, color=color, alpha=alpha, linewidth=1.2)
        ax_linear.scatter(x[-1], y[-1], color=color, alpha=min(alpha + 0.15, 0.95), s=10)

        y_log = np.clip(y, 1e-5, None)
        ax_log.plot(x, y_log, color=color, alpha=alpha, linewidth=1.2)
        ax_log.scatter(x[-1], y_log[-1], color=color, alpha=min(alpha + 0.15, 0.95), s=10)

    for ax in (ax_linear, ax_log):
        ax.set_xlabel("Layer index")
        ax.set_xlim(1, max(int(row["depth"]) for row in cascade_rows))
        ax.set_xticks(range(1, max(depths) + 1))
        ax.grid(True, alpha=0.2, linewidth=0.6)

    ax_linear.set_ylabel("Within-class Hamming")
    ax_linear.set_title("Linear scale")
    ax_linear.set_ylim(0.0, 0.52)
    ax_linear.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.45)

    ax_log.set_ylabel("Within-class Hamming")
    ax_log.set_title("Log scale")
    ax_log.set_yscale("log")
    ax_log.set_ylim(1e-5, 0.6)
    ax_log.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.45)

    handles = [
        plt.Line2D([0], [0], color=cmap(depth_norm(depth)), lw=2, label=f"depth={depth}")
        for depth in depths
    ]
    fig.legend(handles=handles, loc="center right", title="Depth", frameon=False)
    fig.suptitle("Per-layer within-class Hamming cascade", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01, "One line per model. Color = depth, opacity increases with width.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 0.9, 0.95])
    fig.savefig(outdir / "per_layer_hamming_cascade.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "per_layer_hamming_cascade.pdf", bbox_inches="tight")
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8.5, 5.5))
    representative_rows = []
    for depth in depths:
        rows_at_depth = [row for row in cascade_rows if int(row["depth"]) == depth]
        representative_rows.append(max(rows_at_depth, key=lambda item: int(item["width"])))

    for row in representative_rows:
        depth = int(row["depth"])
        width = int(row["width"])
        y = np.clip(np.asarray(row["per_layer_within_hamming"], dtype=float), 1e-5, None)
        x = np.arange(1, y.size + 1, dtype=int)
        color = cmap(depth_norm(depth))
        ax2.plot(x, y, color=color, linewidth=2.2, marker="o", markersize=3.5, label=f"d={depth}, w={width}")

    ax2.set_xlabel("Layer index")
    ax2.set_ylabel("Within-class Hamming")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 0.6)
    ax2.set_xlim(1, max(depths))
    ax2.set_xticks(range(1, max(depths) + 1))
    ax2.grid(True, alpha=0.2, linewidth=0.6)
    ax2.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.45)
    ax2.set_title("Per-layer Hamming cascade, widest model per depth")
    ax2.legend(loc="best", ncol=2, fontsize=8, frameon=False)
    fig2.tight_layout()
    fig2.savefig(outdir / "per_layer_hamming_cascade_representatives.png", dpi=200, bbox_inches="tight")
    fig2.savefig(outdir / "per_layer_hamming_cascade_representatives.pdf", bbox_inches="tight")
    plt.close(fig2)


def plot_per_layer_epsilon_cascade(results: list[dict[str, Any]], outdir: Path) -> None:
    cascade_rows = [
        row for row in results
        if row.get("per_layer_epsilon_bar") and row.get("depth") and row.get("width")
    ]
    if not cascade_rows:
        return

    depths = sorted({int(row["depth"]) for row in cascade_rows})
    widths = np.array([float(row["width"]) for row in cascade_rows], dtype=float)
    log_widths = np.log2(widths)
    width_lo = float(log_widths.min())
    width_hi = float(log_widths.max())
    cmap = plt.cm.cividis
    depth_norm = plt.Normalize(min(depths), max(depths))

    def width_alpha(width: float) -> float:
        if width_hi <= width_lo:
            return 0.55
        t = (math.log2(float(width)) - width_lo) / (width_hi - width_lo)
        return 0.12 + 0.58 * float(t)

    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)

    for row in sorted(cascade_rows, key=lambda item: (int(item["depth"]), int(item["width"]))):
        depth = int(row["depth"])
        width = int(row["width"])
        y = np.asarray(row["per_layer_epsilon_bar"], dtype=float)
        if y.size == 0:
            continue
        x = np.arange(1, y.size + 1, dtype=int)
        color = cmap(depth_norm(depth))
        alpha = width_alpha(width)

        ax_linear.plot(x, y, color=color, alpha=alpha, linewidth=1.2)
        ax_linear.scatter(x[-1], y[-1], color=color, alpha=min(alpha + 0.15, 0.95), s=10)

        y_log = np.clip(y, 1e-6, None)
        ax_log.plot(x, y_log, color=color, alpha=alpha, linewidth=1.2)
        ax_log.scatter(x[-1], y_log[-1], color=color, alpha=min(alpha + 0.15, 0.95), s=10)

    for ax in (ax_linear, ax_log):
        ax.set_xlabel("Layer index")
        ax.set_xlim(1, max(int(row["depth"]) for row in cascade_rows))
        ax.set_xticks(range(1, max(depths) + 1))
        ax.grid(True, alpha=0.2, linewidth=0.6)

    ax_linear.set_ylabel(r"Per-layer noise rate $\bar{\varepsilon}^{(\ell)}$")
    ax_linear.set_title("Linear scale")
    ax_linear.set_ylim(0.0, 0.52)
    ax_linear.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.45)

    ax_log.set_ylabel(r"Per-layer noise rate $\bar{\varepsilon}^{(\ell)}$")
    ax_log.set_title("Log scale")
    ax_log.set_yscale("log")
    ax_log.set_ylim(1e-6, 0.6)
    ax_log.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.45)

    handles = [
        plt.Line2D([0], [0], color=cmap(depth_norm(depth)), lw=2, label=f"depth={depth}")
        for depth in depths
    ]
    fig.legend(handles=handles, loc="center right", title="Depth", frameon=False)
    fig.suptitle(r"Per-layer sign-code noise cascade $\bar{\varepsilon}^{(\ell)}$", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01, "Noise rate is mean Hamming distance to the class centroid at each layer.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.04, 0.9, 0.95])
    fig.savefig(outdir / "per_layer_epsilon_cascade.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "per_layer_epsilon_cascade.pdf", bbox_inches="tight")
    plt.close(fig)


def find_checkpoints(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.rglob("*.pt"))
    if path.is_file() and path.suffix == ".pt":
        return [path]
    if path.is_file() and path.suffix in {".yaml", ".yml"}:
        import yaml

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        checkpoints = []
        for family in payload.get("families", []):
            for entry in family.get("checkpoints", []):
                entry_path = Path(entry["path"])
                if entry_path.is_dir():
                    checkpoints.extend(sorted(entry_path.glob("*.pt")))
                else:
                    checkpoints.append(entry_path)
        return checkpoints
    raise FileNotFoundError(f"Could not resolve checkpoints from {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sign-code ECC analysis for gate_stab FFNN checkpoints")
    parser.add_argument(
        "checkpoint_path",
        nargs="?",
        default=str(DEFAULT_CHECKPOINT_DIR),
        help="Checkpoint directory, single .pt file, or YAML manifest",
    )
    parser.add_argument("--dataset", default="", help="Override dataset name; defaults to checkpoint dataset (SVHN here)")
    parser.add_argument("--subset", type=int, default=DEFAULT_SUBSET, help="Train subset size for centroid/code extraction")
    parser.add_argument("--test-subset", type=int, default=DEFAULT_TEST_SUBSET, help="Test subset size for evaluation and sign-kNN")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--knn-batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--knn-k", type=int, default=DEFAULT_KNN_K)
    parser.add_argument("--device", default="", help='Device string, e.g. "cuda:0" or "cpu"')
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of checkpoints to analyse")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_root = Path(args.checkpoint_path).resolve()
    outdir = Path(args.outdir).resolve()
    data_root = Path(args.data_root).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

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

    checkpoints = find_checkpoints(checkpoint_root)
    if args.limit > 0:
        checkpoints = checkpoints[:args.limit]
    if not checkpoints:
        raise SystemExit(f"No checkpoints found under {checkpoint_root}")

    print(f"Using device: {device}", flush=True)
    print(f"Using data root: {data_root}", flush=True)
    print(f"Found {len(checkpoints)} checkpoints", flush=True)

    results: list[dict[str, Any]] = []
    loader_cache: dict[tuple[str, int, int, int, str], tuple[DataLoader, DataLoader]] = {}
    for index, ckpt_path in enumerate(checkpoints, start=1):
        print(f"[{index}/{len(checkpoints)}] {ckpt_path.name}", flush=True)
        try:
            result = analyse_checkpoint(
                ckpt_path,
                dataset_override=args.dataset or None,
                train_subset=args.subset,
                test_subset=args.test_subset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                knn_k=args.knn_k,
                knn_batch_size=args.knn_batch_size,
                device=device,
                data_root=data_root,
                loader_cache=loader_cache,
            )
            row = asdict(result)
            results.append(row)
            (outdir / f"{ckpt_path.stem}_ecc.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            print(
                f"  eps={result.epsilon_bar:.4f} delta={result.delta_min:.4f} gamma={result.gamma:.4f} "
                f"bound={result.ecc_bound:.3e} test={result.test_accuracy:.4f} knn={result.sign_knn_accuracy:.4f}",
                flush=True,
            )
        except Exception as exc:
            error_row = {"checkpoint_path": str(ckpt_path), "error": str(exc)}
            results.append(error_row)
            print(f"  FAILED: {exc}", flush=True)

        combined_path = outdir / "all_ecc_results.json"
        combined_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    valid_results = [row for row in results if "error" not in row]
    if valid_results:
        plot_ecc_summary(valid_results, outdir)
        plot_per_layer_hamming_cascade(valid_results, outdir)
        plot_per_layer_epsilon_cascade(valid_results, outdir)

    print(f"Saved combined results to {outdir / 'all_ecc_results.json'}", flush=True)


if __name__ == "__main__":
    main()
