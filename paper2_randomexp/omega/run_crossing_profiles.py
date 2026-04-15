#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


REPO_ROOT = Path("/home/goring/path_gen_bound")
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_CHECKPOINT_DIR = (
    REPO_ROOT
    / "paper2_randomexp"
    / "gate_stab"
    / "outputs_silusvhn2"
    / "model_checkpoints"
)
DEFAULT_OUTDIR = REPO_ROOT / "paper2_randomexp" / "omega" / "results"

DEFAULT_DEPTHS = [2, 3, 4, 6, 8, 10]
DEFAULT_WIDTHS = [32, 64, 128, 256, 512, 1024]
DEFAULT_MODES = ("last_layer", "all_layers")

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute class-conditional crossing profiles for the SVHN FFNN "
            "checkpoint grid, using both last-layer and all-layer sign codes."
        )
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--depths", type=int, nargs="+", default=DEFAULT_DEPTHS)
    parser.add_argument("--widths", type=int, nargs="+", default=DEFAULT_WIDTHS)
    parser.add_argument("--subset-per-class", type=int, default=200)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-bins", type=int, default=30)
    parser.add_argument("--pairwise-device", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--subset-batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--figure-dpi", type=int, default=220)
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Only write JSON results.",
    )
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Optionally torch.compile each model before inference.",
    )
    parser.add_argument(
        "--smoke-max-models",
        type=int,
        default=0,
        help="Debug option: stop after this many successfully processed models.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def configure_runtime() -> None:
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")


def atomic_json_dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def extract_dataset_labels(dataset: Dataset) -> np.ndarray:
    labels = getattr(dataset, "labels", None)
    if labels is None:
        labels = getattr(dataset, "targets", None)
    if labels is None:
        raise AttributeError("Dataset does not expose labels or targets.")
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    labels_array[labels_array == 10] = 0
    return labels_array


def build_svhn_datasets(data_root: Path) -> dict[str, Dataset]:
    raw_transform = transforms.ToTensor()
    model_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return {
        "train_raw": datasets.SVHN(
            root=str(data_root),
            split="train",
            transform=raw_transform,
            download=True,
        ),
        "train_model": datasets.SVHN(
            root=str(data_root),
            split="train",
            transform=model_transform,
            download=True,
        ),
        "test_model": datasets.SVHN(
            root=str(data_root),
            split="test",
            transform=model_transform,
            download=True,
        ),
    }


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)


def make_stratified_subset_indices(
    labels: np.ndarray,
    *,
    subset_per_class: int,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for cls in range(num_classes):
        cls_indices = np.flatnonzero(labels == cls)
        if cls_indices.size < subset_per_class:
            raise ValueError(
                f"Class {cls} only has {cls_indices.size} examples, "
                f"cannot draw {subset_per_class}."
            )
        chosen = rng.choice(cls_indices, size=subset_per_class, replace=False)
        selected.append(np.sort(chosen))
    merged = np.concatenate(selected)
    rng.shuffle(merged)
    return merged.astype(np.int64, copy=False)


def collect_raw_subset(
    dataset: Dataset,
    indices: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
) -> tuple[torch.Tensor, np.ndarray]:
    loader = make_loader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    input_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    for inputs, targets in loader:
        input_batches.append(inputs.view(inputs.size(0), -1).cpu())
        label_batches.append(targets.to(torch.int64).cpu())
    raw_inputs = torch.cat(input_batches, dim=0).to(torch.float32)
    labels = torch.cat(label_batches, dim=0).numpy().astype(np.int64, copy=False)
    labels[labels == 10] = 0
    return raw_inputs, labels


def upper_triangle_numpy(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def compute_pairwise_l2(
    raw_inputs: torch.Tensor,
    *,
    device: torch.device,
) -> np.ndarray:
    x = raw_inputs.to(device=device, dtype=torch.float32, non_blocking=True)
    sq_norm = (x * x).sum(dim=1, keepdim=True)
    dist2 = (sq_norm + sq_norm.T - 2.0 * (x @ x.T)).clamp_min_(0.0)
    distances = torch.sqrt(dist2)
    pairwise = upper_triangle_numpy(distances.cpu().numpy().astype(np.float32, copy=False))
    del x, sq_norm, dist2, distances
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pairwise


def make_quantile_bins(pairwise_l2: np.ndarray, num_bins: int) -> tuple[np.ndarray, np.ndarray]:
    requested = np.linspace(1.0, 99.0, num_bins + 1, dtype=np.float64)
    edges = np.percentile(pairwise_l2, requested).astype(np.float64, copy=False)
    edges = np.maximum.accumulate(edges)
    edges = np.unique(edges)
    if edges.size < 2:
        lower = float(np.percentile(pairwise_l2, 1.0))
        upper = float(np.percentile(pairwise_l2, 99.0))
        if math.isclose(lower, upper):
            upper = lower + 1e-6
        edges = np.linspace(lower, upper, num_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def build_pair_metadata(
    pairwise_l2: np.ndarray,
    subset_labels: np.ndarray,
    num_bins: int,
) -> dict[str, Any]:
    num_points = int(subset_labels.shape[0])
    pair_i, pair_j = np.triu_indices(num_points, k=1)
    same_class = subset_labels[pair_i] == subset_labels[pair_j]
    diff_class = ~same_class
    bin_edges, bin_centers = make_quantile_bins(pairwise_l2, num_bins=num_bins)
    bin_ids = np.digitize(pairwise_l2, bin_edges[1:-1], right=False)
    median_radius = float(np.median(pairwise_l2))
    median_bin_index = int(
        np.clip(np.searchsorted(bin_edges, median_radius, side="right") - 1, 0, len(bin_centers) - 1)
    )
    return {
        "pairwise_l2": pairwise_l2,
        "same_class_mask": same_class,
        "diff_class_mask": diff_class,
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "bin_ids": bin_ids,
        "median_radius": median_radius,
        "median_bin_index": median_bin_index,
        "median_bin_center": float(bin_centers[median_bin_index]),
        "same_pair_count": int(same_class.sum()),
        "diff_pair_count": int(diff_class.sum()),
    }


def build_activation(name: str) -> nn.Module:
    normalized = str(name).strip().lower()
    if normalized == "relu":
        return nn.ReLU()
    if normalized == "silu":
        return nn.SiLU()
    if normalized == "gelu":
        return nn.GELU()
    if normalized == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class FFNN(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.num_layers = int(num_layers)
        self.activation_name = str(activation).strip().lower()
        self.hidden_layers = nn.ModuleList()
        self.hidden_layers.append(nn.Linear(self.input_dim, self.hidden_dim))
        for _ in range(self.num_layers - 1):
            self.hidden_layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
        self.output_layer = nn.Linear(self.hidden_dim, self.output_dim)
        self.activation = build_activation(self.activation_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    def forward_with_preactivations(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x.view(x.size(0), -1)
        preactivations: list[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            preactivations.append(z)
            x = self.activation(z)
        logits = self.output_layer(x)
        return logits, preactivations


def load_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint payload in {path}")
    return checkpoint


def build_model_from_checkpoint(ckpt: dict[str, Any], device: torch.device) -> FFNN:
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model_state")
    if state_dict is None:
        raise KeyError("Checkpoint does not contain a model state dict.")
    model = FFNN(
        input_dim=int(ckpt.get("input_dim", 3 * 32 * 32)),
        hidden_dim=int(ckpt["width"]),
        output_dim=int(ckpt.get("num_classes", 10)),
        num_layers=int(ckpt["depth"]),
        activation=str(ckpt.get("activation", "relu")),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += int(targets.numel())
    return correct / max(total, 1)


@torch.inference_mode()
def extract_sign_codes_for_subset(
    model: FFNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_layer_batches: list[torch.Tensor] = []
    last_layer_batches: list[torch.Tensor] = []
    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        _logits, preactivations = model.forward_with_preactivations(inputs)
        signed_layers = []
        for z in preactivations:
            sign = torch.sign(z)
            sign[sign == 0] = 1.0
            signed_layers.append(sign.to(torch.int8).cpu())
        last_layer_batches.append(signed_layers[-1])
        all_layer_batches.append(torch.cat(signed_layers, dim=1))
    return torch.cat(last_layer_batches, dim=0), torch.cat(all_layer_batches, dim=0)


def compute_pairwise_hamming(
    sign_codes: torch.Tensor,
    *,
    device: torch.device,
) -> np.ndarray:
    num_bits = int(sign_codes.shape[1])
    if num_bits <= 0:
        raise ValueError("Sign code must have positive width.")
    code_device = sign_codes.to(
        device=device,
        dtype=(torch.bfloat16 if device.type == "cuda" else torch.float32),
        non_blocking=True,
    )
    gram = code_device @ code_device.T
    hamming = ((float(num_bits) - gram.float()) / (2.0 * float(num_bits))).clamp_(0.0, 1.0)
    pairwise = upper_triangle_numpy(hamming.cpu().numpy().astype(np.float32, copy=False))
    del code_device, gram, hamming
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pairwise


def safe_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(values.mean())


def crossing_profile_from_pairs(
    pairwise_hamming: np.ndarray,
    pair_meta: dict[str, Any],
    *,
    code_dim: int,
) -> dict[str, Any]:
    bin_centers = pair_meta["bin_centers"]
    bin_ids = pair_meta["bin_ids"]
    same_mask = pair_meta["same_class_mask"]
    diff_mask = pair_meta["diff_class_mask"]
    median_bin_index = int(pair_meta["median_bin_index"])

    omega_same: list[float | None] = []
    omega_diff: list[float | None] = []
    delta_omega: list[float | None] = []
    counts_same: list[int] = []
    counts_diff: list[int] = []

    for bin_index in range(len(bin_centers)):
        in_bin = bin_ids == bin_index
        same_values = pairwise_hamming[in_bin & same_mask]
        diff_values = pairwise_hamming[in_bin & diff_mask]
        same_mean = safe_mean(same_values)
        diff_mean = safe_mean(diff_values)
        delta = None if same_mean is None or diff_mean is None else float(diff_mean - same_mean)
        omega_same.append(same_mean)
        omega_diff.append(diff_mean)
        delta_omega.append(delta)
        counts_same.append(int(same_values.size))
        counts_diff.append(int(diff_values.size))

    return {
        "code_dim": int(code_dim),
        "radius_bin_centers": [float(x) for x in bin_centers],
        "radius_bin_edges": [float(x) for x in pair_meta["bin_edges"]],
        "omega_same": omega_same,
        "omega_diff": omega_diff,
        "delta_omega": delta_omega,
        "pairs_same_per_bin": counts_same,
        "pairs_diff_per_bin": counts_diff,
        "median_radius": float(pair_meta["median_radius"]),
        "median_bin_index": median_bin_index,
        "median_bin_center": float(pair_meta["median_bin_center"]),
        "omega_same_median": omega_same[median_bin_index],
        "omega_diff_median": omega_diff[median_bin_index],
        "delta_omega_median": delta_omega[median_bin_index],
    }


def config_key(depth: int, width: int) -> str:
    return f"d{int(depth):02d}_w{int(width):04d}"


def to_serializable_checkpoint_result(
    *,
    key: str,
    depth: int,
    width: int,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    last_profile: dict[str, Any],
    all_profile: dict[str, Any],
    subset_size: int,
) -> dict[str, Any]:
    return {
        "key": key,
        "depth": int(depth),
        "width": int(width),
        "checkpoint_path": str(checkpoint_path),
        "activation": str(checkpoint.get("activation", "relu")),
        "dataset": str(checkpoint.get("dataset", "svhn")),
        "subset_size": int(subset_size),
        "train_accuracy_checkpoint": (
            float(checkpoint["train_acc"]) if "train_acc" in checkpoint else None
        ),
        "test_accuracy": float(checkpoint["computed_test_accuracy"]),
        "last_layer": last_profile,
        "all_layers": all_profile,
    }


def try_compile_model(model: nn.Module) -> nn.Module:
    if not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model, mode="max-autotune")
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"torch.compile failed; continuing without compilation: {exc}")
        return model


def process_checkpoint(
    *,
    checkpoint_path: Path,
    subset_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    pairwise_device: torch.device,
    compile_model: bool,
    pair_meta: dict[str, Any],
) -> dict[str, Any]:
    ckpt = load_checkpoint(checkpoint_path)
    model = build_model_from_checkpoint(ckpt, device=device)
    if compile_model:
        model = try_compile_model(model)

    last_codes, all_codes = extract_sign_codes_for_subset(model, subset_loader, device=device)
    test_accuracy = evaluate_accuracy(model, test_loader, device=device)
    ckpt["computed_test_accuracy"] = test_accuracy

    last_hamming = compute_pairwise_hamming(last_codes, device=pairwise_device)
    all_hamming = compute_pairwise_hamming(all_codes, device=pairwise_device)

    result = {
        "checkpoint": ckpt,
        "last_profile": crossing_profile_from_pairs(
            last_hamming,
            pair_meta,
            code_dim=int(last_codes.shape[1]),
        ),
        "all_profile": crossing_profile_from_pairs(
            all_hamming,
            pair_meta,
            code_dim=int(all_codes.shape[1]),
        ),
    }

    del model, last_codes, all_codes, last_hamming, all_hamming
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if pairwise_device.type == "cuda" and pairwise_device != device:
        torch.cuda.empty_cache()
    return result


def save_mode_specific_json(
    combined_payload: dict[str, Any],
    outdir: Path,
    mode: str,
) -> None:
    per_mode = {
        "metadata": combined_payload["metadata"],
        "mode": mode,
        "results": {},
    }
    for key, entry in combined_payload["results"].items():
        per_mode["results"][key] = {
            "key": entry["key"],
            "depth": entry["depth"],
            "width": entry["width"],
            "checkpoint_path": entry["checkpoint_path"],
            "activation": entry["activation"],
            "dataset": entry["dataset"],
            "subset_size": entry["subset_size"],
            "train_accuracy_checkpoint": entry["train_accuracy_checkpoint"],
            "test_accuracy": entry["test_accuracy"],
            mode: entry[mode],
        }
    atomic_json_dump(outdir / f"crossing_profiles_{mode}.json", per_mode)


def line_plot_depth6(
    results: dict[str, Any],
    *,
    mode: str,
    quantity_key: str,
    y_label: str,
    title: str,
    outpath: Path,
    widths: list[int],
    figure_dpi: int,
) -> None:
    plt.figure(figsize=(8.4, 5.2))
    plotted = False
    for width in widths:
        key = config_key(6, width)
        entry = results.get(key)
        if entry is None:
            continue
        profile = entry[mode]
        x = np.asarray(profile["radius_bin_centers"], dtype=np.float64)
        y = np.asarray(
            [np.nan if value is None else float(value) for value in profile[quantity_key]],
            dtype=np.float64,
        )
        plt.plot(x, y, marker="o", linewidth=1.8, markersize=3.2, label=f"w={width}")
        plotted = True
    if not plotted:
        plt.close()
        return
    plt.xlabel("Input-space L2 distance")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(ncol=2, frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=figure_dpi)
    plt.close()


def delta_vs_width_plot(
    results: dict[str, Any],
    *,
    mode: str,
    depths: list[int],
    widths: list[int],
    outpath: Path,
    figure_dpi: int,
) -> None:
    plt.figure(figsize=(8.2, 5.1))
    plotted = False
    for depth in depths:
        xs: list[int] = []
        ys: list[float] = []
        for width in widths:
            entry = results.get(config_key(depth, width))
            if entry is None:
                continue
            value = entry[mode]["delta_omega_median"]
            if value is None:
                continue
            xs.append(width)
            ys.append(float(value))
        if xs:
            plt.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.0, label=f"d={depth}")
            plotted = True
    if not plotted:
        plt.close()
        return
    plt.xscale("log", base=2)
    plt.xticks(widths, [str(w) for w in widths])
    plt.xlabel("Width")
    plt.ylabel("Delta_Omega(r_med)")
    plt.title(f"Class-discriminability gap vs width [{mode}]")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(outpath, dpi=figure_dpi)
    plt.close()


def delta_heatmap(
    results: dict[str, Any],
    *,
    mode: str,
    depths: list[int],
    widths: list[int],
    outpath: Path,
    figure_dpi: int,
) -> None:
    grid = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for depth_index, depth in enumerate(depths):
        for width_index, width in enumerate(widths):
            entry = results.get(config_key(depth, width))
            if entry is None:
                continue
            value = entry[mode]["delta_omega_median"]
            if value is not None:
                grid[depth_index, width_index] = float(value)

    if np.isnan(grid).all():
        return

    plt.figure(figsize=(8.2, 5.4))
    masked = np.ma.masked_invalid(grid)
    image = plt.imshow(masked, aspect="auto", origin="upper", cmap="viridis")
    plt.xticks(np.arange(len(widths)), [str(w) for w in widths])
    plt.yticks(np.arange(len(depths)), [str(d) for d in depths])
    plt.xlabel("Width")
    plt.ylabel("Depth")
    plt.title(f"Routing discriminability across depth-width grid [{mode}]")
    cbar = plt.colorbar(image)
    cbar.set_label("Delta_Omega(r_med)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=figure_dpi)
    plt.close()


def make_figures(
    payload: dict[str, Any],
    *,
    outdir: Path,
    depths: list[int],
    widths: list[int],
    figure_dpi: int,
) -> None:
    results = payload["results"]
    for mode in DEFAULT_MODES:
        line_plot_depth6(
            results,
            mode=mode,
            quantity_key="omega_same",
            y_label="Omega_same(r)",
            title=f"Same-class routing distance vs input distance (depth 6) [{mode}]",
            outpath=outdir / f"figure1_depth6_omega_same_{mode}.png",
            widths=widths,
            figure_dpi=figure_dpi,
        )
        line_plot_depth6(
            results,
            mode=mode,
            quantity_key="omega_diff",
            y_label="Omega_diff(r)",
            title=f"Different-class routing distance vs input distance (depth 6) [{mode}]",
            outpath=outdir / f"figure2_depth6_omega_diff_{mode}.png",
            widths=widths,
            figure_dpi=figure_dpi,
        )
        delta_vs_width_plot(
            results,
            mode=mode,
            depths=depths,
            widths=widths,
            outpath=outdir / f"figure3_delta_median_vs_width_{mode}.png",
            figure_dpi=figure_dpi,
        )
        delta_heatmap(
            results,
            mode=mode,
            depths=depths,
            widths=widths,
            outpath=outdir / f"figure4_delta_heatmap_{mode}.png",
            figure_dpi=figure_dpi,
        )


def main() -> None:
    args = parse_args()
    configure_runtime()

    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    model_device = resolve_device(args.device)
    pairwise_device = (
        resolve_device(args.pairwise_device) if args.pairwise_device else model_device
    )

    log(f"Using model device: {model_device}")
    log(f"Using pairwise device: {pairwise_device}")
    log("Loading SVHN datasets.")
    datasets_map = build_svhn_datasets(args.data_root)

    train_labels = extract_dataset_labels(datasets_map["train_raw"])
    subset_indices = make_stratified_subset_indices(
        train_labels,
        subset_per_class=args.subset_per_class,
        num_classes=args.num_classes,
        seed=args.seed,
    )

    raw_inputs, subset_labels = collect_raw_subset(
        datasets_map["train_raw"],
        subset_indices,
        batch_size=args.subset_batch_size,
        num_workers=args.num_workers,
    )
    subset_loader = make_loader(
        Subset(datasets_map["train_model"], subset_indices.tolist()),
        batch_size=args.subset_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = make_loader(
        datasets_map["test_model"],
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    log("Computing input-space pairwise L2 distances once for the shared subset.")
    pairwise_l2 = compute_pairwise_l2(raw_inputs, device=pairwise_device)
    pair_meta = build_pair_metadata(pairwise_l2, subset_labels, num_bins=args.num_bins)

    payload: dict[str, Any] = {
        "metadata": {
            "checkpoint_dir": str(args.checkpoint_dir.resolve()),
            "data_root": str(args.data_root.resolve()),
            "output_dir": str(outdir),
            "seed": int(args.seed),
            "subset_per_class": int(args.subset_per_class),
            "subset_size": int(raw_inputs.shape[0]),
            "num_bins_requested": int(args.num_bins),
            "num_bins_actual": int(len(pair_meta["bin_centers"])),
            "depths": [int(x) for x in args.depths],
            "widths": [int(x) for x in args.widths],
            "modes": list(DEFAULT_MODES),
            "input_space": "raw_svhn_pixels_in_[0,1]",
            "model_input_normalization": {
                "mean": list(SVHN_MEAN),
                "std": list(SVHN_STD),
            },
            "radius_bin_edges": [float(x) for x in pair_meta["bin_edges"]],
            "radius_bin_centers": [float(x) for x in pair_meta["bin_centers"]],
            "median_radius": float(pair_meta["median_radius"]),
            "median_bin_index": int(pair_meta["median_bin_index"]),
            "median_bin_center": float(pair_meta["median_bin_center"]),
            "same_class_pair_count": int(pair_meta["same_pair_count"]),
            "different_class_pair_count": int(pair_meta["diff_pair_count"]),
        },
        "results": {},
        "missing_checkpoints": [],
    }

    processed = 0
    for depth in args.depths:
        for width in args.widths:
            key = config_key(depth, width)
            checkpoint_path = args.checkpoint_dir / f"{key}.pt"
            if not checkpoint_path.exists():
                warning = f"Missing checkpoint: {checkpoint_path}"
                warnings.warn(warning)
                payload["missing_checkpoints"].append(str(checkpoint_path))
                continue

            log(f"Processing {key}.")
            started = time.time()
            try:
                model_result = process_checkpoint(
                    checkpoint_path=checkpoint_path,
                    subset_loader=subset_loader,
                    test_loader=test_loader,
                    device=model_device,
                    pairwise_device=pairwise_device,
                    compile_model=args.compile_model,
                    pair_meta=pair_meta,
                )
            except torch.cuda.OutOfMemoryError as exc:
                warnings.warn(f"OOM while processing {key}; skipping. Details: {exc}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            except Exception as exc:
                warnings.warn(f"Failed to process {key}; skipping. Details: {exc}")
                continue

            payload["results"][key] = to_serializable_checkpoint_result(
                key=key,
                depth=depth,
                width=width,
                checkpoint_path=checkpoint_path,
                checkpoint=model_result["checkpoint"],
                last_profile=model_result["last_profile"],
                all_profile=model_result["all_profile"],
                subset_size=int(raw_inputs.shape[0]),
            )
            processed += 1
            elapsed = time.time() - started
            log(f"Finished {key} in {elapsed:.1f}s.")

            atomic_json_dump(outdir / "crossing_profiles.json", payload)

            if args.smoke_max_models and processed >= args.smoke_max_models:
                log("Reached smoke-test model limit; stopping early.")
                break
        if args.smoke_max_models and processed >= args.smoke_max_models:
            break

    atomic_json_dump(outdir / "crossing_profiles.json", payload)
    for mode in DEFAULT_MODES:
        save_mode_specific_json(payload, outdir, mode)

    if not args.skip_figures:
        log("Generating figures.")
        make_figures(
            payload,
            outdir=outdir,
            depths=[int(x) for x in args.depths],
            widths=[int(x) for x in args.widths],
            figure_dpi=args.figure_dpi,
        )

    log(f"Done. Processed {processed} checkpoint(s). Results saved under {outdir}.")


if __name__ == "__main__":
    main()
