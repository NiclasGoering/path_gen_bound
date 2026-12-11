from __future__ import annotations

import csv
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset, Subset

from models_analysis import AnalysisFFNN, build_model_from_checkpoint_dict, resolve_activation_name


CONFIG_PATH = Path(__file__).with_name("analysis.yaml")
KNN_MAX_TEMP_DISTANCE_BYTES = 512 * 1024 * 1024


@dataclass
class FeatureBundle:
    labels: np.ndarray
    gate_layers: list[np.ndarray]
    mag_layers: list[np.ndarray]


@dataclass
class CheckpointRunResult:
    checkpoint: str
    checkpoint_stem: str
    checkpoint_name: str
    checkpoint_output_id: str
    activation: str
    dataset: str
    train_examples: int
    test_examples: int
    eval_train_accuracy: float
    eval_test_accuracy: float
    knn_metrics: dict[str, float]


@dataclass
class CheckpointSpec:
    path: Path
    name: str


@dataclass
class ProjectedMagStats:
    global_scalar: float
    layer_scalars: dict[int, float]
    neuron_means: dict[int, np.ndarray]


@dataclass
class AnalysisConfig:
    checkpoints: list[CheckpointSpec]
    outdir: Path
    dataset: str | None
    data_root: Path | None
    batch_size: int
    num_workers: int
    device: str
    seed: int
    train_subset: int | None
    test_subset: int | None
    stratified_subsets: bool
    run_knn: bool
    knn_k: int
    knn_n_jobs: int
    knn_backend: str
    knn_test_chunk_size: int
    knn_train_block_size: int
    knn_use_fp16_for_distance: bool
    knn_backend_fallback_order: list[str]
    knn_metric_gate: str
    knn_metric_mag: str
    standardize_mag: bool
    run_gate_flip: bool
    flip_probs: list[float]
    flip_layers: str
    flip_trials: int
    run_mean_mag: bool
    mean_mag_split: str
    mean_mag_subset: int | None
    run_mag_flip: bool
    mag_flip_probs: list[float]
    mag_flip_trials: int
    run_projected_mag_replace: bool
    projected_mag_modes: list[str]
    projected_mag_scope: str
    projected_mag_layers: str
    projected_mag_calibration_split: str
    projected_mag_calibration_subset: int | None
    projected_mag_trials: int
    projected_mag_eval_split: str
    projected_mag_eval_subset: int | None
    run_transplant: bool
    transplant_scope: str
    transplant_layers: str
    transplant_pairing: list[str]
    transplant_direction: list[str]
    transplant_eval_split: str
    transplant_eval_subset: int | None
    transplant_trials: int
    transplant_max_pairs: int | None
    transplant_seed: int | None


def load_config(path: Path) -> AnalysisConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping in {path}")
    config_dir = path.resolve().parent
    checkpoints_raw = payload.get("checkpoints")
    if not isinstance(checkpoints_raw, list) or not checkpoints_raw:
        raise ValueError("analysis config must contain a non-empty 'checkpoints' list")
    checkpoints = [parse_checkpoint_spec(config_dir, item) for item in checkpoints_raw]
    outdir_raw = payload.get("outdir")
    if not outdir_raw:
        raise ValueError("analysis config must contain 'outdir'")
    dataset = payload.get("dataset")
    if dataset is not None:
        dataset = str(dataset).lower()
        if dataset not in {"mnist", "svhn"}:
            raise ValueError("dataset must be one of: mnist, svhn")
    mean_mag_split = str(payload.get("mean_mag_split", "train")).lower()
    if mean_mag_split not in {"train", "test"}:
        raise ValueError("mean_mag_split must be 'train' or 'test'")
    projected_mag_scope = str(payload.get("projected_mag_scope", "single_layer")).lower()
    if projected_mag_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("projected_mag_scope must be one of: single_layer, all_layers, both")
    projected_mag_calibration_split = str(payload.get("projected_mag_calibration_split", "train")).lower()
    projected_mag_eval_split = str(payload.get("projected_mag_eval_split", "test")).lower()
    if projected_mag_calibration_split not in {"train", "test"} or projected_mag_eval_split not in {"train", "test"}:
        raise ValueError("projected magnitude splits must be 'train' or 'test'")
    transplant_scope = str(payload.get("transplant_scope", "single_layer")).lower()
    if transplant_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("transplant_scope must be one of: single_layer, all_layers, both")
    transplant_eval_split = str(payload.get("transplant_eval_split", "test")).lower()
    if transplant_eval_split not in {"train", "test"}:
        raise ValueError("transplant_eval_split must be 'train' or 'test'")
    config = AnalysisConfig(
        checkpoints=checkpoints,
        outdir=resolve_path(config_dir, outdir_raw),
        dataset=dataset,
        data_root=resolve_path(config_dir, payload["data_root"]) if payload.get("data_root") is not None else None,
        batch_size=int(payload.get("batch_size", 256)),
        num_workers=int(payload.get("num_workers", 4)),
        device=str(payload.get("device", "cuda")),
        seed=int(payload.get("seed", 42)),
        train_subset=int(payload["train_subset"]) if payload.get("train_subset") is not None else None,
        test_subset=int(payload["test_subset"]) if payload.get("test_subset") is not None else None,
        stratified_subsets=bool(payload.get("stratified_subsets", True)),
        run_knn=bool(payload.get("run_knn", True)),
        knn_k=int(payload.get("knn_k", 25)),
        knn_n_jobs=int(payload.get("knn_n_jobs", -1)),
        knn_backend=str(payload.get("knn_backend", "torch_exact")),
        knn_test_chunk_size=int(payload.get("knn_test_chunk_size", 1024)),
        knn_train_block_size=int(payload.get("knn_train_block_size", 8192)),
        knn_use_fp16_for_distance=bool(payload.get("knn_use_fp16_for_distance", False)),
        knn_backend_fallback_order=[
            str(item) for item in payload.get("knn_backend_fallback_order", ["torch_exact", "faiss", "sklearn"])
        ],
        knn_metric_gate=str(payload.get("knn_metric_gate", "hamming")),
        knn_metric_mag=str(payload.get("knn_metric_mag", "euclidean")),
        standardize_mag=bool(payload.get("standardize_mag", False)),
        run_gate_flip=bool(payload.get("run_gate_flip", False)),
        flip_probs=[float(value) for value in payload.get("flip_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])],
        flip_layers=str(payload.get("flip_layers", "all")),
        flip_trials=int(payload.get("flip_trials", 5)),
        run_mean_mag=bool(payload.get("run_mean_mag", False)),
        mean_mag_split=mean_mag_split,
        mean_mag_subset=int(payload["mean_mag_subset"]) if payload.get("mean_mag_subset") is not None else None,
        run_mag_flip=bool(payload.get("run_mag_flip", False)),
        mag_flip_probs=[float(value) for value in payload.get("mag_flip_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])],
        mag_flip_trials=int(payload.get("mag_flip_trials", 5)),
        run_projected_mag_replace=bool(payload.get("run_projected_mag_replace", False)),
        projected_mag_modes=[
            str(value)
            for value in payload.get(
                "projected_mag_modes",
                ["global_scalar", "layer_scalar", "neuron_mean", "permuted_sample", "permuted_sample_shared_donor"],
            )
        ],
        projected_mag_scope=projected_mag_scope,
        projected_mag_layers=str(payload.get("projected_mag_layers", "all")),
        projected_mag_calibration_split=projected_mag_calibration_split,
        projected_mag_calibration_subset=int(payload["projected_mag_calibration_subset"]) if payload.get("projected_mag_calibration_subset") is not None else None,
        projected_mag_trials=int(payload.get("projected_mag_trials", 3)),
        projected_mag_eval_split=projected_mag_eval_split,
        projected_mag_eval_subset=int(payload["projected_mag_eval_subset"]) if payload.get("projected_mag_eval_subset") is not None else None,
        run_transplant=bool(payload.get("run_transplant", False)),
        transplant_scope=transplant_scope,
        transplant_layers=str(payload.get("transplant_layers", "all")),
        transplant_pairing=[str(value) for value in payload.get("transplant_pairing", ["same_class", "different_class"])],
        transplant_direction=[str(value) for value in payload.get("transplant_direction", ["sign_from_recipient_mag_from_donor", "sign_from_donor_mag_from_recipient"])],
        transplant_eval_split=transplant_eval_split,
        transplant_eval_subset=int(payload["transplant_eval_subset"]) if payload.get("transplant_eval_subset") is not None else None,
        transplant_trials=int(payload.get("transplant_trials", 3)),
        transplant_max_pairs=int(payload["transplant_max_pairs"]) if payload.get("transplant_max_pairs") is not None else None,
        transplant_seed=int(payload["transplant_seed"]) if payload.get("transplant_seed") is not None else None,
    )
    if not (
        config.run_knn
        or config.run_gate_flip
        or config.run_mean_mag
        or config.run_mag_flip
        or config.run_projected_mag_replace
        or config.run_transplant
    ):
        config.run_knn = True
    return config


def resolve_config_path(argv: Sequence[str]) -> Path:
    if len(argv) > 2:
        raise ValueError("Usage: python analyze_sign_geometry.py [path/to/analysis.yaml]")
    if len(argv) == 2:
        return Path(argv[1])
    return CONFIG_PATH


def parse_checkpoint_spec(base_dir: Path, item: Any) -> CheckpointSpec:
    if isinstance(item, Mapping):
        raw_path = item.get("path")
        if raw_path is None:
            raise ValueError("checkpoint mapping entries must include 'path'")
        path = resolve_path(base_dir, raw_path)
        name = str(item.get("name", path.stem)).strip() or path.stem
        return CheckpointSpec(path=path, name=name)
    path = resolve_path(base_dir, item)
    return CheckpointSpec(path=path, name=path.stem)


def resolve_path(base_dir: Path, raw_path: Any) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def sanitize_output_name(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "checkpoint"


def build_checkpoint_output_ids(checkpoints: Sequence[CheckpointSpec]) -> list[str]:
    counts: dict[str, int] = {}
    output_ids: list[str] = []
    for checkpoint in checkpoints:
        base = sanitize_output_name(checkpoint.name or checkpoint.path.stem)
        counts[base] = counts.get(base, 0) + 1
        suffix = f"_{counts[base]}" if counts[base] > 1 else ""
        output_ids.append(f"{base}{suffix}")
    return output_ids


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict at {checkpoint_path}")
    return checkpoint


def resolve_dataset_name(checkpoint: dict[str, Any], override: str | None) -> str:
    if override is not None:
        return override
    config = checkpoint.get("config")
    if isinstance(config, dict) and "dataset" in config:
        dataset = str(config["dataset"]).lower()
        if dataset in {"mnist", "svhn"}:
            return dataset
    raise ValueError("Dataset could not be inferred from checkpoint. Pass --dataset explicitly.")


def resolve_data_root(checkpoint_path: Path, checkpoint: dict[str, Any], override: Path | None) -> Path:
    if override is not None:
        return override
    config = checkpoint.get("config")
    if isinstance(config, dict) and "data_root" in config:
        raw = Path(str(config["data_root"]))
        if raw.is_absolute():
            return raw
        checkpoint_relative = (checkpoint_path.parent / raw).resolve()
        if checkpoint_relative.exists():
            return checkpoint_relative
        return raw.resolve()
    return Path("./data")


def build_transforms(dataset: str):
    try:
        from torchvision import transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for dataset loading. Install torchvision to run this tool."
        ) from exc
    tensor = transforms.ToTensor()
    return tensor, tensor


def load_base_datasets(dataset: str, data_root: Path) -> tuple[Dataset, Dataset]:
    try:
        from torchvision import datasets
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for dataset loading. Install torchvision to run this tool."
        ) from exc
    train_tf, test_tf = build_transforms(dataset)
    if dataset == "mnist":
        train_ds = datasets.MNIST(root=str(data_root), train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=str(data_root), train=False, transform=test_tf, download=True)
    else:
        train_ds = datasets.SVHN(root=str(data_root), split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=str(data_root), split="test", transform=test_tf, download=True)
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
    return Path.cwd() / candidate


def load_split_indices(checkpoint_path: Path, checkpoint: dict[str, Any]) -> tuple[list[int] | None, list[int] | None]:
    configured = checkpoint.get("split_indices_path")
    if configured is None:
        return None, None
    split_path = resolve_auxiliary_path(checkpoint_path, str(configured))
    if split_path is None or not split_path.exists():
        return None, None
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected split indices JSON object at {split_path}")
    train_indices = payload.get("train_indices")
    test_indices = payload.get("test_indices")
    return (
        list(map(int, train_indices)) if train_indices is not None else None,
        list(map(int, test_indices)) if test_indices is not None else None,
    )


def choose_random_indices(size: int, subset_size: int | None, seed: int) -> list[int]:
    indices = list(range(size))
    if subset_size is None or subset_size >= size:
        return indices
    rng = random.Random(seed)
    rng.shuffle(indices)
    return sorted(indices[:subset_size])


def extract_dataset_targets(dataset: Dataset) -> np.ndarray | None:
    if isinstance(dataset, Subset):
        base_targets = extract_dataset_targets(dataset.dataset)
        if base_targets is None:
            return None
        subset_indices = np.asarray(dataset.indices, dtype=np.int64)
        return base_targets[subset_indices]
    for attr in ("targets", "labels"):
        values = getattr(dataset, attr, None)
        if values is not None:
            return np.asarray(values, dtype=np.int64)
    return None


def choose_subset_indices(
    dataset: Dataset,
    subset_size: int | None,
    seed: int,
    stratified: bool,
) -> list[int]:
    size = len(dataset)
    if subset_size is None or subset_size >= size:
        return list(range(size))
    if not stratified:
        return choose_random_indices(size, subset_size, seed)
    targets = extract_dataset_targets(dataset)
    if targets is None or len(targets) != size:
        return choose_random_indices(size, subset_size, seed)
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset_size, random_state=seed)
        selected_indices, _ = next(splitter.split(np.zeros((size, 1), dtype=np.uint8), targets))
        return sorted(int(idx) for idx in selected_indices.tolist())
    except ValueError as exc:
        log(
            f"[analysis] warning: stratified subset failed for size={subset_size}; "
            f"falling back to random subset ({exc})"
        )
        return choose_random_indices(size, subset_size, seed)


def maybe_apply_indices(dataset: Dataset, indices: Sequence[int] | None) -> Dataset:
    if indices is None:
        return dataset
    return Subset(dataset, list(indices))


def build_analysis_datasets(
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    dataset_name: str,
    data_root: Path,
    train_subset: int | None,
    test_subset: int | None,
    seed: int,
    stratified_subsets: bool,
) -> tuple[Dataset, Dataset]:
    train_base, test_base = load_base_datasets(dataset_name, data_root)
    train_indices, test_indices = load_split_indices(checkpoint_path, checkpoint)
    train_ds = maybe_apply_indices(train_base, train_indices)
    test_ds = maybe_apply_indices(test_base, test_indices)
    train_subset_indices = choose_subset_indices(train_ds, train_subset, seed + 11, stratified=stratified_subsets)
    test_subset_indices = choose_subset_indices(test_ds, test_subset, seed + 17, stratified=stratified_subsets)
    return Subset(train_ds, train_subset_indices), Subset(test_ds, test_subset_indices)


def select_split_dataset(train_ds: Dataset, test_ds: Dataset, split: str) -> Dataset:
    if split == "train":
        return train_ds
    if split == "test":
        return test_ds
    raise ValueError(f"Unsupported split '{split}'")


def build_split_subset(
    train_ds: Dataset,
    test_ds: Dataset,
    split: str,
    subset_size: int | None,
    seed: int,
    stratified: bool,
) -> Dataset:
    base = select_split_dataset(train_ds, test_ds, split)
    indices = choose_subset_indices(base, subset_size, seed, stratified=stratified)
    return Subset(base, indices)


def build_loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def tensor_labels_to_numpy(labels: torch.Tensor) -> np.ndarray:
    return labels.detach().cpu().numpy().astype(np.int64, copy=False)


@torch.no_grad()
def evaluate_model_accuracy(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
    mode: str = "clean",
    flip_prob: float = 0.0,
    flip_layers: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    mu: float | None = None,
    mag_replace_prob: float = 0.0,
) -> float:
    model.eval()
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if mode == "clean":
            logits = model(x)
        elif mode == "gate_flip":
            logits = model.forward_with_gate_flip(
                x,
                flip_prob=flip_prob,
                flip_layers=flip_layers,
                generator=generator,
            )
        elif mode == "mean_mag":
            if mu is None:
                raise ValueError("mu is required for mean_mag evaluation")
            logits = model.forward_with_mean_magnitude(x, mu=mu)
        elif mode == "mag_flip":
            if mu is None:
                raise ValueError("mu is required for mag_flip evaluation")
            clean_artifacts = model.forward_with_analysis(x)
            logits = model.logits_from_clean_partial_mean_magnitude(
                x=x,
                clean_artifacts=clean_artifacts,
                mu=mu,
                replace_prob=mag_replace_prob,
                generator=generator,
            )
        else:
            raise ValueError(f"Unsupported evaluation mode '{mode}'")
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.numel())
    return float(correct) / max(total, 1)


@torch.no_grad()
def extract_feature_bundle(model: AnalysisFFNN, loader: DataLoader, device: torch.device) -> FeatureBundle:
    model.eval()
    gate_batches: list[list[np.ndarray]] = [[] for _ in range(model.depth)]
    mag_batches: list[list[np.ndarray]] = [[] for _ in range(model.depth)]
    label_batches: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        artifacts = model.forward_with_analysis(x)
        for layer_idx, layer_artifact in enumerate(artifacts.layers):
            gate_batches[layer_idx].append(
                layer_artifact.gate_feature.detach().cpu().numpy().astype(np.uint8, copy=False)
            )
            mag_batches[layer_idx].append(
                layer_artifact.magnitude.detach().cpu().numpy().astype(np.float32, copy=False)
            )
        label_batches.append(tensor_labels_to_numpy(y))
    gate_layers = [np.concatenate(parts, axis=0) for parts in gate_batches]
    mag_layers = [np.concatenate(parts, axis=0) for parts in mag_batches]
    labels = np.concatenate(label_batches, axis=0)
    return FeatureBundle(labels=labels, gate_layers=gate_layers, mag_layers=mag_layers)


def concatenate_layers(layers: Sequence[np.ndarray], dtype: np.dtype | None = None) -> np.ndarray:
    if not layers:
        raise ValueError("Expected at least one hidden layer feature matrix")
    merged = np.concatenate(layers, axis=1)
    if dtype is not None:
        return merged.astype(dtype, copy=False)
    return merged


def standardize_pair(train_features: np.ndarray, test_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    train_std = ((train_features - mean) / std).astype(np.float32, copy=False)
    test_std = ((test_features - mean) / std).astype(np.float32, copy=False)
    return train_std, test_std


def estimate_distance_matrix_bytes(test_chunk_size: int, train_block_size: int, dtype_bytes: int) -> int:
    return int(test_chunk_size) * int(train_block_size) * int(dtype_bytes)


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
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    ones = torch.ones_like(neighbor_labels, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, ones)
    return counts.argmax(dim=1)


def torch_exact_knn_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    k: int,
    feature_kind: str,
    config: AnalysisConfig,
    device: torch.device,
) -> np.ndarray:
    effective_k = max(1, min(int(k), int(train_features.shape[0])))
    use_fp16 = bool(config.knn_use_fp16_for_distance and device.type == "cuda")
    compute_dtype = torch.float16 if use_fp16 else torch.float32
    dtype_bytes = 2 if use_fp16 else 4
    test_chunk_size, train_block_size = adjust_knn_block_sizes(
        test_examples=test_features.shape[0],
        train_examples=train_features.shape[0],
        requested_test_chunk_size=config.knn_test_chunk_size,
        requested_train_block_size=config.knn_train_block_size,
        dtype_bytes=dtype_bytes,
    )
    adjusted_bytes = estimate_distance_matrix_bytes(test_chunk_size, train_block_size, dtype_bytes)
    if (
        test_chunk_size != config.knn_test_chunk_size
        or train_block_size != config.knn_train_block_size
    ):
        log(
            f"[analysis] adjusted kNN chunking: test_chunk={test_chunk_size} "
            f"train_block={train_block_size} temp_dist_mem={adjusted_bytes / (1024 ** 2):.1f} MiB"
        )
    train_labels_tensor = torch.as_tensor(train_labels, device=device, dtype=torch.long)
    num_classes = int(np.max(train_labels)) + 1
    predictions: list[np.ndarray] = []
    for test_start in range(0, test_features.shape[0], test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.shape[0])
        test_chunk = torch.as_tensor(test_features[test_start:test_end], device=device)
        if feature_kind == "gate":
            test_float = test_chunk.to(dtype=compute_dtype)
            test_norm = test_float.sum(dim=1, dtype=torch.float32)
        else:
            test_float = test_chunk.to(dtype=compute_dtype)
            test_norm = (test_float.to(torch.float32).square()).sum(dim=1)
        best_distances = torch.full(
            (test_end - test_start, effective_k),
            float("inf"),
            device=device,
            dtype=torch.float32,
        )
        best_labels = torch.zeros(
            (test_end - test_start, effective_k),
            device=device,
            dtype=torch.long,
        )
        for train_start in range(0, train_features.shape[0], train_block_size):
            train_end = min(train_start + train_block_size, train_features.shape[0])
            train_block = torch.as_tensor(train_features[train_start:train_end], device=device)
            train_float = train_block.to(dtype=compute_dtype)
            if feature_kind == "gate":
                train_norm = train_float.sum(dim=1, dtype=torch.float32)
                distances = (
                    test_norm[:, None]
                    + train_norm[None, :]
                    - 2.0 * (test_float @ train_float.T).to(torch.float32)
                )
                distances = distances.clamp_min_(0.0)
            else:
                train_norm = (train_float.to(torch.float32).square()).sum(dim=1)
                distances = (
                    test_norm[:, None]
                    + train_norm[None, :]
                    - 2.0 * (test_float @ train_float.T).to(torch.float32)
                )
                distances = distances.clamp_min_(0.0)
            candidate_labels = train_labels_tensor[train_start:train_end].unsqueeze(0).expand(test_end - test_start, -1)
            merged_distances = torch.cat([best_distances, distances], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_distances, topk_indices = torch.topk(
                merged_distances,
                k=effective_k,
                dim=1,
                largest=False,
                sorted=True,
            )
            best_distances = topk_distances
            best_labels = merged_labels.gather(1, topk_indices)
        chunk_predictions = majority_vote_from_neighbor_labels(best_labels, num_classes=num_classes)
        predictions.append(chunk_predictions.detach().cpu().numpy().astype(np.int64, copy=False))
    return np.concatenate(predictions, axis=0)


def faiss_knn_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    k: int,
    feature_kind: str,
) -> np.ndarray:
    if feature_kind != "magnitude":
        raise ValueError("FAISS backend currently supports only magnitude features")
    try:
        import faiss  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("faiss is not installed") from exc
    effective_k = max(1, min(int(k), int(train_features.shape[0])))
    index = faiss.IndexFlatL2(train_features.shape[1])
    index.add(train_features.astype(np.float32, copy=False))
    _, neighbor_indices = index.search(test_features.astype(np.float32, copy=False), effective_k)
    neighbor_labels = train_labels[neighbor_indices]
    num_classes = int(np.max(train_labels)) + 1
    counts = np.zeros((neighbor_labels.shape[0], num_classes), dtype=np.int32)
    for cls in range(num_classes):
        counts[:, cls] = np.sum(neighbor_labels == cls, axis=1)
    return counts.argmax(axis=1).astype(np.int64, copy=False)


def sklearn_knn_predict(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    k: int,
    metric: str,
    n_jobs: int,
) -> np.ndarray:
    effective_k = max(1, min(int(k), int(train_features.shape[0])))
    classifier = KNeighborsClassifier(n_neighbors=effective_k, metric=metric, n_jobs=n_jobs)
    classifier.fit(train_features, train_labels)
    return classifier.predict(test_features)


def backend_supports_request(backend: str, feature_kind: str, metric: str, device: torch.device) -> bool:
    if backend == "torch_exact":
        return (feature_kind == "gate" and metric == "hamming") or (feature_kind == "magnitude" and metric == "euclidean")
    if backend == "faiss":
        return feature_kind == "magnitude" and metric == "euclidean"
    if backend == "sklearn":
        return True
    return False


def resolve_knn_backends(config: AnalysisConfig) -> list[str]:
    ordered: list[str] = []
    for backend in [config.knn_backend, *config.knn_backend_fallback_order]:
        normalized = str(backend).strip().lower()
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    return ordered


def predict_knn_labels(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    k: int,
    metric: str,
    feature_kind: str,
    config: AnalysisConfig,
    device: torch.device,
) -> tuple[np.ndarray, str]:
    backends = resolve_knn_backends(config)
    errors: list[str] = []
    for backend in backends:
        if not backend_supports_request(backend, feature_kind, metric, device):
            errors.append(f"{backend}: unsupported for feature_kind={feature_kind} metric={metric}")
            continue
        try:
            if backend == "torch_exact":
                predictions = torch_exact_knn_predict(
                    train_features=train_features,
                    train_labels=train_labels,
                    test_features=test_features,
                    k=k,
                    feature_kind=feature_kind,
                    config=config,
                    device=device,
                )
            elif backend == "faiss":
                predictions = faiss_knn_predict(
                    train_features=train_features,
                    train_labels=train_labels,
                    test_features=test_features,
                    k=k,
                    feature_kind=feature_kind,
                )
            else:
                sklearn_train = train_features.astype(np.float32, copy=False)
                sklearn_test = test_features.astype(np.float32, copy=False)
                predictions = sklearn_knn_predict(
                    train_features=sklearn_train,
                    train_labels=train_labels,
                    test_features=sklearn_test,
                    k=k,
                    metric=metric,
                    n_jobs=config.knn_n_jobs,
                )
            return predictions, backend
        except Exception as exc:
            errors.append(f"{backend}: {exc}")
    raise RuntimeError("No usable kNN backend succeeded. " + " | ".join(errors))


def fit_knn_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    k: int,
    metric: str,
    feature_kind: str,
    config: AnalysisConfig,
    device: torch.device,
) -> tuple[float, str]:
    predictions, backend = predict_knn_labels(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        k=k,
        metric=metric,
        feature_kind=feature_kind,
        config=config,
        device=device,
    )
    return float(np.mean(predictions == test_labels)), backend


def run_knn_suite(
    train_bundle: FeatureBundle,
    test_bundle: FeatureBundle,
    config: AnalysisConfig,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, str]]:
    results: dict[str, float] = {}
    backends: dict[str, str] = {}
    for layer_idx, (train_layer, test_layer) in enumerate(zip(train_bundle.gate_layers, test_bundle.gate_layers), start=1):
        metric_name = f"gate_layer_{layer_idx}"
        accuracy, backend = fit_knn_accuracy(
            train_layer,
            train_bundle.labels,
            test_layer,
            test_bundle.labels,
            k=config.knn_k,
            metric=config.knn_metric_gate,
            feature_kind="gate",
            config=config,
            device=device,
        )
        results[metric_name] = accuracy
        backends[metric_name] = backend
    gate_total_train = concatenate_layers(train_bundle.gate_layers, dtype=np.uint8)
    gate_total_test = concatenate_layers(test_bundle.gate_layers, dtype=np.uint8)
    accuracy, backend = fit_knn_accuracy(
        gate_total_train,
        train_bundle.labels,
        gate_total_test,
        test_bundle.labels,
        k=config.knn_k,
        metric=config.knn_metric_gate,
        feature_kind="gate",
        config=config,
        device=device,
    )
    results["gate_total"] = accuracy
    backends["gate_total"] = backend
    for layer_idx, (train_layer, test_layer) in enumerate(zip(train_bundle.mag_layers, test_bundle.mag_layers), start=1):
        train_features = train_layer.astype(np.float32, copy=False)
        test_features = test_layer.astype(np.float32, copy=False)
        if config.standardize_mag:
            train_features, test_features = standardize_pair(train_features, test_features)
        metric_name = f"mag_layer_{layer_idx}"
        accuracy, backend = fit_knn_accuracy(
            train_features,
            train_bundle.labels,
            test_features,
            test_bundle.labels,
            k=config.knn_k,
            metric=config.knn_metric_mag,
            feature_kind="magnitude",
            config=config,
            device=device,
        )
        results[metric_name] = accuracy
        backends[metric_name] = backend
    mag_total_train = concatenate_layers(train_bundle.mag_layers, dtype=np.float32)
    mag_total_test = concatenate_layers(test_bundle.mag_layers, dtype=np.float32)
    if config.standardize_mag:
        mag_total_train, mag_total_test = standardize_pair(mag_total_train, mag_total_test)
    accuracy, backend = fit_knn_accuracy(
        mag_total_train,
        train_bundle.labels,
        mag_total_test,
        test_bundle.labels,
        k=config.knn_k,
        metric=config.knn_metric_mag,
        feature_kind="magnitude",
        config=config,
        device=device,
    )
    results["mag_total"] = accuracy
    backends["mag_total"] = backend
    return results, backends


def parse_flip_layers(spec: str, depth: int) -> list[int] | None:
    value = spec.strip().lower()
    if value == "all":
        return None
    layers: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        layer_idx = int(token) - 1
        if layer_idx < 0 or layer_idx >= depth:
            raise ValueError(f"Invalid layer id '{token}' for depth={depth}")
        layers.append(layer_idx)
    if not layers:
        raise ValueError("flip-layers resolved to an empty set")
    return sorted(set(layers))


def parse_layer_spec(spec: str, depth: int) -> list[int]:
    value = spec.strip().lower()
    if value == "all":
        return list(range(depth))
    layers = parse_flip_layers(spec, depth)
    if layers is None:
        return list(range(depth))
    return layers


def parse_scope(spec: str) -> list[str]:
    if spec == "both":
        return ["single_layer", "all_layers"]
    return [spec]


def parse_string_list(values: Sequence[str], valid_values: set[str], label: str) -> list[str]:
    parsed = [str(value).strip().lower() for value in values]
    invalid = [value for value in parsed if value not in valid_values]
    if invalid:
        raise ValueError(f"Invalid {label}: {invalid}. Expected subset of {sorted(valid_values)}")
    return parsed


def format_layer_label(target_layers: Sequence[int], depth: int) -> str:
    canonical_all = list(range(depth))
    if list(target_layers) == canonical_all:
        return "all"
    return ",".join(str(layer_idx + 1) for layer_idx in target_layers)


def make_layer_metadata(target_layers: Sequence[int], depth: int) -> tuple[int | None, str]:
    if len(target_layers) == 1:
        return int(target_layers[0] + 1), str(target_layers[0] + 1)
    return None, format_layer_label(target_layers, depth)


def compute_global_mean_magnitude(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_sum = 0.0
    total_count = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            artifacts = model.forward_with_analysis(x)
            for layer_artifact in artifacts.layers:
                magnitude = layer_artifact.magnitude
                total_sum += float(magnitude.sum().item())
                total_count += int(magnitude.numel())
    if total_count == 0:
        raise ValueError("Cannot compute mean magnitude on an empty loader")
    return total_sum / float(total_count)


def compute_projected_mag_stats(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
) -> ProjectedMagStats:
    global_sum = 0.0
    global_count = 0
    layer_sums = {layer_idx: 0.0 for layer_idx in range(model.depth)}
    layer_counts = {layer_idx: 0 for layer_idx in range(model.depth)}
    neuron_sums = {
        layer_idx: torch.zeros(model.hidden_dim, device=device, dtype=torch.float64)
        for layer_idx in range(model.depth)
    }
    neuron_counts = {
        layer_idx: 0
        for layer_idx in range(model.depth)
    }
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            cache = model.forward_with_clean_cache(x)
            for layer_idx, layer_artifact in enumerate(cache.layers):
                magnitude = layer_artifact.intervention_magnitude.to(torch.float64)
                global_sum += float(magnitude.sum().item())
                global_count += int(magnitude.numel())
                layer_sums[layer_idx] += float(magnitude.sum().item())
                layer_counts[layer_idx] += int(magnitude.numel())
                neuron_sums[layer_idx] += magnitude.sum(dim=0)
                neuron_counts[layer_idx] += int(magnitude.size(0))
    if global_count == 0:
        raise ValueError("Cannot compute projected magnitude stats on an empty loader")
    return ProjectedMagStats(
        global_scalar=global_sum / float(global_count),
        layer_scalars={
            layer_idx: layer_sums[layer_idx] / float(max(layer_counts[layer_idx], 1))
            for layer_idx in range(model.depth)
        },
        neuron_means={
            layer_idx: (neuron_sums[layer_idx] / float(max(neuron_counts[layer_idx], 1))).detach().cpu().numpy().astype(np.float32, copy=False)
            for layer_idx in range(model.depth)
        },
    )


def subset_for_mean_mag(
    dataset: Dataset,
    subset_size: int | None,
    seed: int,
    stratified: bool,
) -> Dataset:
    indices = choose_subset_indices(dataset, subset_size, seed, stratified=stratified)
    return Subset(dataset, indices)


def build_class_index_map(labels: np.ndarray) -> dict[int, np.ndarray]:
    classes = np.unique(labels)
    return {int(cls): np.where(labels == cls)[0].astype(np.int64, copy=False) for cls in classes.tolist()}


def build_different_class_index_map(labels: np.ndarray, class_map: Mapping[int, np.ndarray]) -> dict[int, np.ndarray]:
    all_indices = np.arange(labels.shape[0], dtype=np.int64)
    return {cls: all_indices[labels != cls] for cls in class_map}


def sample_donor_indices(
    recipient_indices: np.ndarray,
    pairing: str,
    labels: np.ndarray,
    class_map: Mapping[int, np.ndarray],
    different_class_map: Mapping[int, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    donor_indices = np.full(recipient_indices.shape[0], -1, dtype=np.int64)
    skipped = 0
    for out_idx, recipient_idx in enumerate(recipient_indices.tolist()):
        label = int(labels[recipient_idx])
        if pairing == "same_class":
            pool = class_map[label]
            if pool.size > 1:
                pool = pool[pool != recipient_idx]
        else:
            pool = different_class_map[label]
        if pool.size == 0:
            skipped += 1
            continue
        donor_indices[out_idx] = int(rng.choice(pool))
    return donor_indices, skipped


def materialize_dataset_tensors(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[int] = []
    for index in range(len(dataset)):
        x, y = dataset[index]
        xs.append(x)
        ys.append(int(y))
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def estimate_feature_memory_bytes(num_examples: int, depth: int, hidden_dim: int) -> int:
    per_example = depth * hidden_dim * (1 + 4)
    return int(num_examples * per_example * 2)


def estimate_dataset_tensor_bytes(dataset: Dataset) -> int | None:
    if len(dataset) == 0:
        return 0
    sample = dataset[0]
    if not isinstance(sample, tuple) or len(sample) < 2:
        return None
    x = sample[0]
    if not isinstance(x, torch.Tensor):
        return None
    feature_bytes = x.numel() * x.element_size()
    label_bytes = 8
    return len(dataset) * (feature_bytes + label_bytes)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_metric_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_gate_flip_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    write_metric_csv(
        path,
        rows,
        fieldnames=[
            "checkpoint",
            "checkpoint_stem",
            "checkpoint_name",
            "checkpoint_output_id",
            "activation",
            "dataset",
            "flip_prob",
            "mean_accuracy",
            "std_accuracy",
        ],
    )


def write_mag_flip_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    write_metric_csv(
        path,
        rows,
        fieldnames=[
            "checkpoint",
            "checkpoint_stem",
            "checkpoint_name",
            "checkpoint_output_id",
            "activation",
            "dataset",
            "replace_prob",
            "mean_accuracy",
            "std_accuracy",
        ],
    )


def annotate_bar_values(ax: plt.Axes, values: Sequence[float]) -> None:
    for idx, value in enumerate(values):
        ax.text(idx, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8, rotation=0)


def save_knn_barplot(
    out_png: Path,
    checkpoint_label: str,
    activation: str,
    full_model_acc: float,
    knn_metrics: dict[str, float],
) -> None:
    labels = ["full_model", *knn_metrics.keys()]
    values = [full_model_acc, *knn_metrics.values()]
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.9), 6))
    bars = ax.bar(range(len(labels)), values, color=["#2f4858"] + ["#5b8e7d"] * len(knn_metrics))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, min(1.05, max(values) + 0.15))
    ax.set_title(f"{checkpoint_label} | activation={activation}")
    annotate_bar_values(ax, values)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_gate_flip_plot_single(
    out_png: Path,
    checkpoint_label: str,
    activation: str,
    probs: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(probs, means, yerr=stds, marker="o", linewidth=2, capsize=3)
    ax.set_xlabel("Flip probability")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{checkpoint_label} | propagating gate flip | activation={activation}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_gate_flip_plot_combined(
    out_png: Path,
    series: Sequence[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for item in series:
        ax.plot(item["flip_probs"], item["mean_accuracy"], marker="o", linewidth=2, label=item.get("checkpoint_label", item["checkpoint_name"]))
    ax.set_xlabel("Flip probability")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Propagating gate flip intervention")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_intervention_panel_plot(
    out_png: Path,
    series: Sequence[dict[str, Any]],
    title: str,
    x_key: str,
) -> None:
    if not series:
        return
    n = len(series)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 6), 4.8), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, item in zip(axes, series):
        x_vals = item[x_key]
        ax.errorbar(x_vals, item["mean_accuracy"], yerr=item["std_accuracy"], marker="o", linewidth=2, capsize=3)
        ax.set_xlabel("Probability")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.25)
        ax.set_title(f"{item['activation']} | {item['checkpoint_name']}")
    axes[0].set_ylabel("Accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mag_flip_plot_single(
    out_png: Path,
    checkpoint_label: str,
    activation: str,
    probs: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(probs, means, yerr=stds, marker="o", linewidth=2, capsize=3)
    ax.set_xlabel("Magnitude replacement probability")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{checkpoint_label} | final clean code + partial amplitude replacement | activation={activation}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mag_flip_plot_combined(
    out_png: Path,
    series: Sequence[dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for item in series:
        ax.plot(item["replace_probs"], item["mean_accuracy"], marker="o", linewidth=2, label=item.get("checkpoint_label", item["checkpoint_name"]))
    ax.set_xlabel("Magnitude replacement probability")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Partial mean-magnitude replacement")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_mean_mag_barplot(
    out_png: Path,
    checkpoint_label: str,
    activation: str,
    full_model_acc: float,
    intervention_acc: float,
) -> None:
    labels = ["full_model", "mean_magnitude"]
    values = [full_model_acc, intervention_acc]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(range(len(labels)), values, color=["#2f4858", "#bc6c25"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"{checkpoint_label} | final clean code + constant amplitude | activation={activation}")
    annotate_bar_values(ax, values)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_projected_magnitude_replacement(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    target_layers: Sequence[int],
    stats: ProjectedMagStats,
    trials: int,
    seed: int,
) -> tuple[list[float], dict[str, Any]]:
    trial_accuracies: list[float] = []
    means_summary: dict[str, Any] = {}
    deterministic_modes = {"global_scalar", "layer_scalar", "neuron_mean"}
    if mode == "global_scalar":
        means_summary["mu_global"] = stats.global_scalar
    elif mode == "layer_scalar":
        means_summary["mu_layer"] = {str(idx + 1): float(stats.layer_scalars[idx]) for idx in target_layers}
    elif mode == "neuron_mean":
        means_summary["mu_neuron_shape"] = {str(idx + 1): list(stats.neuron_means[idx].shape) for idx in target_layers}
    elif mode == "permuted_sample":
        means_summary["donor_permutation"] = "independent_per_layer"
    elif mode == "permuted_sample_shared_donor":
        means_summary["donor_permutation"] = "shared_across_target_layers"
    trial_count = 1 if mode in deterministic_modes else max(trials, 1)
    for trial_idx in range(trial_count):
        total = 0
        correct = 0
        generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
        generator.manual_seed(seed + trial_idx)
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            clean_cache = model.forward_with_clean_cache(x)
            replacement: dict[int, torch.Tensor] = {}
            shared_perm: torch.Tensor | None = None
            if mode == "permuted_sample_shared_donor":
                shared_perm = torch.randperm(
                    clean_cache.layers[target_layers[0]].intervention_magnitude.size(0),
                    generator=generator,
                    device=device,
                )
            for layer_idx in target_layers:
                if mode == "global_scalar":
                    value = torch.full_like(clean_cache.layers[layer_idx].intervention_magnitude, float(stats.global_scalar))
                elif mode == "layer_scalar":
                    value = torch.full_like(clean_cache.layers[layer_idx].intervention_magnitude, float(stats.layer_scalars[layer_idx]))
                elif mode == "neuron_mean":
                    neuron_mean = torch.as_tensor(stats.neuron_means[layer_idx], device=device, dtype=clean_cache.layers[layer_idx].intervention_magnitude.dtype)
                    value = neuron_mean.unsqueeze(0).expand_as(clean_cache.layers[layer_idx].intervention_magnitude)
                elif mode == "permuted_sample":
                    perm = torch.randperm(clean_cache.layers[layer_idx].intervention_magnitude.size(0), generator=generator, device=device)
                    value = clean_cache.layers[layer_idx].intervention_magnitude[perm]
                elif mode == "permuted_sample_shared_donor":
                    value = clean_cache.layers[layer_idx].intervention_magnitude[shared_perm]
                else:
                    raise ValueError(f"Unsupported projected magnitude mode '{mode}'")
                replacement[layer_idx] = value
            logits = model.forward_with_projected_magnitude_replacement(
                x=x,
                clean_cache=clean_cache,
                routing_cache=clean_cache,
                replacement_magnitudes=replacement,
                target_layers=target_layers,
            )
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.numel())
        trial_accuracies.append(float(correct) / max(total, 1))
    return trial_accuracies, means_summary


@torch.no_grad()
def evaluate_transplant(
    model: AnalysisFFNN,
    features: torch.Tensor,
    labels: torch.Tensor,
    recipient_indices: np.ndarray,
    donor_indices: np.ndarray,
    batch_size: int,
    device: torch.device,
    direction: str,
    target_layers: Sequence[int],
) -> dict[str, float | int]:
    valid_mask = donor_indices >= 0
    recipient_indices = recipient_indices[valid_mask]
    donor_indices = donor_indices[valid_mask]
    if recipient_indices.size == 0:
        return {
            "recipient_accuracy": 0.0,
            "sign_donor_agreement": 0.0,
            "magnitude_donor_agreement": 0.0,
            "num_pairs_evaluated": 0,
        }
    recipient_correct = 0
    sign_donor_correct = 0
    magnitude_donor_correct = 0
    total = 0
    for start in range(0, recipient_indices.size, batch_size):
        end = min(start + batch_size, recipient_indices.size)
        batch_recipient = recipient_indices[start:end]
        batch_donor = donor_indices[start:end]
        recipient_index_tensor = torch.as_tensor(batch_recipient, dtype=torch.long)
        donor_index_tensor = torch.as_tensor(batch_donor, dtype=torch.long)
        recipient_x = features.index_select(0, recipient_index_tensor)
        recipient_y = labels.index_select(0, recipient_index_tensor)
        donor_x = features.index_select(0, donor_index_tensor)
        donor_y = labels.index_select(0, donor_index_tensor)
        recipient_x = recipient_x.to(device, non_blocking=True)
        recipient_y = recipient_y.to(device, non_blocking=True)
        donor_x = donor_x.to(device, non_blocking=True)
        donor_y = donor_y.to(device, non_blocking=True)
        recipient_cache = model.forward_with_clean_cache(recipient_x)
        donor_cache = model.forward_with_clean_cache(donor_x)
        if direction == "sign_from_recipient_mag_from_donor":
            sign_cache = recipient_cache
            magnitude_cache = donor_cache
            sign_reference = recipient_y
            magnitude_reference = donor_y
        elif direction == "sign_from_donor_mag_from_recipient":
            sign_cache = donor_cache
            magnitude_cache = recipient_cache
            sign_reference = donor_y
            magnitude_reference = recipient_y
        else:
            raise ValueError(f"Unsupported transplant direction '{direction}'")
        logits = model.forward_with_projected_transplant(
            x=recipient_x,
            recipient_cache=recipient_cache,
            sign_cache=sign_cache,
            magnitude_cache=magnitude_cache,
            target_layers=target_layers,
        )
        predictions = logits.argmax(dim=1)
        recipient_correct += int((predictions == recipient_y).sum().item())
        sign_donor_correct += int((predictions == sign_reference).sum().item())
        magnitude_donor_correct += int((predictions == magnitude_reference).sum().item())
        total += int(recipient_y.numel())
    total_safe = max(total, 1)
    return {
        "recipient_accuracy": float(recipient_correct) / total_safe,
        "sign_donor_agreement": float(sign_donor_correct) / total_safe,
        "magnitude_donor_agreement": float(magnitude_donor_correct) / total_safe,
        "num_pairs_evaluated": int(total),
    }


def save_accuracy_heatmap(
    out_png: Path,
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(x_labels) * 1.1), max(4, len(y_labels) * 0.8)))
    image = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(col_idx, row_idx, f"{matrix[row_idx, col_idx]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.9, label="Accuracy")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_multi_line_plot(
    out_png: Path,
    x_values: Sequence[int | float] | None,
    series: Sequence[dict[str, Any]],
    title: str,
    xlabel: str,
    ylabel: str = "Accuracy",
    reference: float | None = None,
    xtick_labels: Sequence[str] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for item in series:
        item_x_values = item.get("x_values", x_values)
        if item_x_values is None:
            raise ValueError("x_values must be provided either globally or per series")
        if len(item_x_values) != len(item["values"]):
            raise ValueError(
                f"Mismatched x/value lengths for series '{item['label']}': "
                f"{len(item_x_values)} vs {len(item['values'])}"
            )
        ax.plot(item_x_values, item["values"], marker="o", linewidth=2, label=item["label"])
    if reference is not None:
        ax.axhline(reference, linestyle="--", linewidth=1.5, color="black", label="full_model")
    if x_values is not None and xtick_labels is not None and len(x_values) == len(xtick_labels):
        ax.set_xticks(list(x_values))
        ax.set_xticklabels(list(xtick_labels), rotation=35, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def to_metric_rows(
    checkpoint_path: Path,
    checkpoint_name: str,
    checkpoint_output_id: str,
    activation: str,
    dataset: str,
    metrics: dict[str, float],
    train_examples: int,
    test_examples: int,
) -> list[dict[str, Any]]:
    return [
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_stem": checkpoint_path.stem,
            "checkpoint_name": checkpoint_name,
            "checkpoint_output_id": checkpoint_output_id,
            "activation": activation,
            "dataset": dataset,
            "train_examples": train_examples,
            "test_examples": test_examples,
            "metric_name": metric_name,
            "value": float(metric_value),
        }
        for metric_name, metric_value in metrics.items()
    ]


def print_checkpoint_summary(result: CheckpointRunResult, summary_metrics: Mapping[str, float]) -> None:
    summary = {
        "checkpoint": result.checkpoint_stem,
        "checkpoint_name": result.checkpoint_name,
        "checkpoint_output_id": result.checkpoint_output_id,
        "activation": result.activation,
        "dataset": result.dataset,
        "eval_test_accuracy": round(result.eval_test_accuracy, 4),
    }
    for key, value in sorted(summary_metrics.items()):
        summary[key] = round(value, 4)
    print(json.dumps(summary), flush=True)


def log(message: str) -> None:
    print(message, flush=True)


def main() -> None:
    config_path = resolve_config_path(sys.argv)
    config = load_config(config_path)
    seed_everything(config.seed)
    device = resolve_device(config.device)
    outdir = config.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    log(
        f"[analysis] config={config_path} checkpoints={len(config.checkpoints)} "
        f"device={device} outdir={outdir}"
    )

    combined_rows: list[dict[str, Any]] = []
    combined_json: list[dict[str, Any]] = []
    combined_gate_flip: list[dict[str, Any]] = []
    combined_gate_flip_rows: list[dict[str, Any]] = []
    combined_gate_flip_datasets: set[str] = set()
    combined_mag_flip: list[dict[str, Any]] = []
    combined_mag_flip_rows: list[dict[str, Any]] = []
    combined_mag_flip_datasets: set[str] = set()
    combined_projected_mag_rows: list[dict[str, Any]] = []
    combined_projected_mag_json: list[dict[str, Any]] = []
    combined_projected_mag_datasets: set[str] = set()
    combined_transplant_rows: list[dict[str, Any]] = []
    combined_transplant_json: list[dict[str, Any]] = []
    combined_transplant_datasets: set[str] = set()

    projected_mag_modes = parse_string_list(
        config.projected_mag_modes,
        {"global_scalar", "layer_scalar", "neuron_mean", "permuted_sample", "permuted_sample_shared_donor"},
        "projected_mag_modes",
    )
    transplant_pairings = parse_string_list(
        config.transplant_pairing,
        {"same_class", "different_class"},
        "transplant_pairing",
    )
    transplant_directions = parse_string_list(
        config.transplant_direction,
        {
            "sign_from_recipient_mag_from_donor",
            "sign_from_donor_mag_from_recipient",
        },
        "transplant_direction",
    )
    checkpoint_output_ids = build_checkpoint_output_ids(config.checkpoints)

    for checkpoint_idx, checkpoint_spec in enumerate(config.checkpoints):
        checkpoint_path = checkpoint_spec.path
        checkpoint_name = checkpoint_spec.name
        checkpoint_output_id = checkpoint_output_ids[checkpoint_idx]
        checkpoint_label = f"{checkpoint_name} [{checkpoint_output_id}]"
        log(f"[analysis] loading checkpoint {checkpoint_idx + 1}/{len(config.checkpoints)}: {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, device=torch.device("cpu"))
        model = build_model_from_checkpoint_dict(checkpoint).to(device)
        model.eval()

        activation = resolve_activation_name(
            checkpoint.get("model_config", {}).get("activation", "relu")
            if isinstance(checkpoint.get("model_config"), dict)
            else "relu"
        )
        log(f"[analysis] loaded activation: path={checkpoint_path} name={checkpoint_name} activation={activation}")
        dataset_name = resolve_dataset_name(checkpoint, config.dataset)
        data_root = resolve_data_root(checkpoint_path, checkpoint, config.data_root)
        train_ds, test_ds = build_analysis_datasets(
            checkpoint_path=checkpoint_path,
            checkpoint=checkpoint,
            dataset_name=dataset_name,
            data_root=data_root,
            train_subset=config.train_subset,
            test_subset=config.test_subset,
            seed=config.seed + checkpoint_idx * 1000,
            stratified_subsets=config.stratified_subsets,
        )
        train_loader = build_loader(train_ds, config.batch_size, config.num_workers, device=device)
        test_loader = build_loader(test_ds, config.batch_size, config.num_workers, device=device)
        log(
            f"[analysis] dataset={dataset_name} train_examples={len(train_ds)} "
            f"test_examples={len(test_ds)}"
        )

        eval_train_acc = evaluate_model_accuracy(model, train_loader, device=device, mode="clean")
        eval_test_acc = evaluate_model_accuracy(model, test_loader, device=device, mode="clean")
        log(
            f"[analysis] full model done: eval_train_acc={eval_train_acc:.4f} "
            f"eval_test_acc={eval_test_acc:.4f}"
        )
        checkpoint_outdir = outdir / checkpoint_output_id
        checkpoint_outdir.mkdir(parents=True, exist_ok=True)
        summary_metrics: dict[str, float] = {"full_model": eval_test_acc}

        knn_metrics: dict[str, float] = {}
        knn_backends: dict[str, str] = {}
        if config.run_knn:
            log(f"[analysis] running kNN probes for {checkpoint_path.stem}")
            estimated_bytes = estimate_feature_memory_bytes(
                num_examples=max(len(train_ds), len(test_ds)),
                depth=model.depth,
                hidden_dim=model.hidden_dim,
            )
            if estimated_bytes >= 1_000_000_000:
                log(
                    f"[analysis] warning: dense features may use about {estimated_bytes / (1024 ** 3):.2f} GiB "
                    f"for {checkpoint_path.stem}; consider subsets if memory is tight"
                )
            train_bundle = extract_feature_bundle(model, train_loader, device=device)
            test_bundle = extract_feature_bundle(model, test_loader, device=device)
            knn_metrics, knn_backends = run_knn_suite(train_bundle, test_bundle, config, device=device)
            per_checkpoint_metrics = {
                **summary_metrics,
                **knn_metrics,
            }
            save_json(
                checkpoint_outdir / "knn_results.json",
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_stem": checkpoint_path.stem,
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_output_id": checkpoint_output_id,
                    "activation": activation,
                    "dataset": dataset_name,
                    "train_examples": len(train_ds),
                    "test_examples": len(test_ds),
                    "eval_train_accuracy": eval_train_acc,
                    "eval_test_accuracy": eval_test_acc,
                    "knn_k": config.knn_k,
                    "knn_n_jobs": config.knn_n_jobs,
                    "knn_backend_requested": config.knn_backend,
                    "knn_backends_used": knn_backends,
                    "knn_test_chunk_size": config.knn_test_chunk_size,
                    "knn_train_block_size": config.knn_train_block_size,
                    "knn_use_fp16_for_distance": bool(config.knn_use_fp16_for_distance),
                    "knn_metric_gate": config.knn_metric_gate,
                    "knn_metric_mag": config.knn_metric_mag,
                    "standardize_mag": bool(config.standardize_mag),
                    "metrics": per_checkpoint_metrics,
                },
            )
            write_metric_csv(
                checkpoint_outdir / "knn_results.csv",
                to_metric_rows(
                    checkpoint_path,
                    checkpoint_name,
                    checkpoint_output_id,
                    activation,
                    dataset_name,
                    per_checkpoint_metrics,
                    train_examples=len(train_ds),
                    test_examples=len(test_ds),
                ),
                fieldnames=[
                    "checkpoint",
                    "checkpoint_stem",
                    "checkpoint_name",
                    "checkpoint_output_id",
                    "activation",
                    "dataset",
                    "train_examples",
                    "test_examples",
                    "metric_name",
                    "value",
                ],
            )
            save_knn_barplot(
                checkpoint_outdir / "knn_barplot.png",
                checkpoint_label=checkpoint_label,
                activation=activation,
                full_model_acc=eval_test_acc,
                knn_metrics=knn_metrics,
            )
            summary_metrics.update(knn_metrics)
            log(f"[analysis] kNN backends: {json.dumps(knn_backends, sort_keys=True)}")
            log(f"[analysis] saved kNN outputs to {checkpoint_outdir}")

        if config.run_gate_flip:
            log(f"[analysis] running gate-flip intervention for {checkpoint_path.stem}")
            flip_layers = parse_flip_layers(config.flip_layers, model.depth)
            gate_flip_trials: list[dict[str, Any]] = []
            mean_accuracies: list[float] = []
            std_accuracies: list[float] = []
            for prob_idx, flip_prob in enumerate(config.flip_probs):
                trial_accuracies: list[float] = []
                for trial_idx in range(config.flip_trials):
                    trial_seed = config.seed + checkpoint_idx * 10000 + prob_idx * 100 + trial_idx
                    generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
                    generator.manual_seed(trial_seed)
                    accuracy = evaluate_model_accuracy(
                        model,
                        test_loader,
                        device=device,
                        mode="gate_flip",
                        flip_prob=float(flip_prob),
                        flip_layers=flip_layers,
                        generator=generator,
                    )
                    trial_accuracies.append(accuracy)
                mean_acc = float(np.mean(trial_accuracies))
                std_acc = float(np.std(trial_accuracies))
                mean_accuracies.append(mean_acc)
                std_accuracies.append(std_acc)
                gate_flip_trials.append(
                    {
                        "flip_prob": float(flip_prob),
                        "mean_accuracy": mean_acc,
                        "std_accuracy": std_acc,
                        "trial_accuracies": trial_accuracies,
                    }
                )
            gate_flip_payload = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_stem": checkpoint_path.stem,
                "checkpoint_name": checkpoint_name,
                "checkpoint_output_id": checkpoint_output_id,
                "activation": activation,
                "dataset": dataset_name,
                "intervention_semantics": "propagating",
                "relu_flip_magnitude": "abs_preactivation" if activation == "relu" else None,
                "flip_layers": "all" if flip_layers is None else [layer + 1 for layer in flip_layers],
                "flip_trials": config.flip_trials,
                "results": gate_flip_trials,
            }
            save_json(checkpoint_outdir / "gate_flip_results.json", gate_flip_payload)
            save_gate_flip_plot_single(
                checkpoint_outdir / "gate_flip_plot.png",
                checkpoint_label=checkpoint_label,
                activation=activation,
                probs=config.flip_probs,
                means=mean_accuracies,
                stds=std_accuracies,
            )
            write_gate_flip_csv(
                checkpoint_outdir / "gate_flip_results.csv",
                [
                    {
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_stem": checkpoint_path.stem,
                        "checkpoint_name": checkpoint_name,
                        "checkpoint_output_id": checkpoint_output_id,
                        "activation": activation,
                        "dataset": dataset_name,
                        "flip_prob": row["flip_prob"],
                        "mean_accuracy": row["mean_accuracy"],
                        "std_accuracy": row["std_accuracy"],
                    }
                    for row in gate_flip_trials
                ],
            )
            combined_gate_flip.append(
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_stem": checkpoint_path.stem,
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_output_id": checkpoint_output_id,
                    "checkpoint_label": checkpoint_label,
                    "activation": activation,
                    "dataset": dataset_name,
                    "flip_probs": [float(value) for value in config.flip_probs],
                    "mean_accuracy": mean_accuracies,
                    "std_accuracy": std_accuracies,
                }
            )
            combined_gate_flip_datasets.add(dataset_name)
            combined_gate_flip_rows.extend(
                [
                    {
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_stem": checkpoint_path.stem,
                        "checkpoint_name": checkpoint_name,
                        "checkpoint_output_id": checkpoint_output_id,
                        "activation": activation,
                        "dataset": dataset_name,
                        "flip_prob": row["flip_prob"],
                        "mean_accuracy": row["mean_accuracy"],
                        "std_accuracy": row["std_accuracy"],
                    }
                    for row in gate_flip_trials
                ]
            )
            log(f"[analysis] saved gate-flip outputs to {checkpoint_outdir}")

        if config.run_mean_mag:
            log(f"[analysis] running mean-magnitude intervention for {checkpoint_path.stem}")
            reference_split = train_ds if config.mean_mag_split == "train" else test_ds
            reference_subset = subset_for_mean_mag(
                reference_split,
                subset_size=config.mean_mag_subset,
                seed=config.seed + checkpoint_idx * 5000 + 77,
                stratified=config.stratified_subsets,
            )
            reference_loader = build_loader(reference_subset, config.batch_size, config.num_workers, device=device)
            mu = compute_global_mean_magnitude(model, reference_loader, device=device)
            mean_mag_acc = evaluate_model_accuracy(
                model,
                test_loader,
                device=device,
                mode="mean_mag",
                mu=mu,
            )
            mean_mag_payload = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_stem": checkpoint_path.stem,
                "checkpoint_name": checkpoint_name,
                "checkpoint_output_id": checkpoint_output_id,
                "activation": activation,
                "dataset": dataset_name,
                "reference_split": config.mean_mag_split,
                "reference_examples": len(reference_subset),
                "mu": mu,
                "intervention_semantics": "final_clean_code_constant_amplitude",
                "eval_test_accuracy": eval_test_acc,
                "mean_magnitude_test_accuracy": mean_mag_acc,
            }
            save_json(checkpoint_outdir / "mean_mag_results.json", mean_mag_payload)
            save_mean_mag_barplot(
                checkpoint_outdir / "mean_mag_barplot.png",
                checkpoint_label=checkpoint_label,
                activation=activation,
                full_model_acc=eval_test_acc,
                intervention_acc=mean_mag_acc,
            )
            summary_metrics["mean_magnitude"] = mean_mag_acc
            log(
                f"[analysis] mean magnitude done: mu={mu:.6f} "
                f"test_acc={mean_mag_acc:.4f}"
            )

        if config.run_mag_flip:
            log(f"[analysis] running partial magnitude replacement for {checkpoint_path.stem}")
            reference_split = train_ds if config.mean_mag_split == "train" else test_ds
            reference_subset = subset_for_mean_mag(
                reference_split,
                subset_size=config.mean_mag_subset,
                seed=config.seed + checkpoint_idx * 6000 + 91,
                stratified=config.stratified_subsets,
            )
            reference_loader = build_loader(reference_subset, config.batch_size, config.num_workers, device=device)
            mu = compute_global_mean_magnitude(model, reference_loader, device=device)
            mag_flip_trials: list[dict[str, Any]] = []
            mean_accuracies: list[float] = []
            std_accuracies: list[float] = []
            for prob_idx, replace_prob in enumerate(config.mag_flip_probs):
                trial_accuracies: list[float] = []
                for trial_idx in range(config.mag_flip_trials):
                    trial_seed = config.seed + checkpoint_idx * 12000 + prob_idx * 100 + trial_idx
                    generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
                    generator.manual_seed(trial_seed)
                    accuracy = evaluate_model_accuracy(
                        model,
                        test_loader,
                        device=device,
                        mode="mag_flip",
                        mu=mu,
                        mag_replace_prob=float(replace_prob),
                        generator=generator,
                    )
                    trial_accuracies.append(accuracy)
                mean_acc = float(np.mean(trial_accuracies))
                std_acc = float(np.std(trial_accuracies))
                mean_accuracies.append(mean_acc)
                std_accuracies.append(std_acc)
                mag_flip_trials.append(
                    {
                        "replace_prob": float(replace_prob),
                        "mean_accuracy": mean_acc,
                        "std_accuracy": std_acc,
                        "trial_accuracies": trial_accuracies,
                    }
                )
            mag_flip_payload = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_stem": checkpoint_path.stem,
                "checkpoint_name": checkpoint_name,
                "checkpoint_output_id": checkpoint_output_id,
                "activation": activation,
                "dataset": dataset_name,
                "mu": mu,
                "reference_split": config.mean_mag_split,
                "reference_examples": len(reference_subset),
                "intervention_semantics": "final_clean_code_partial_amplitude_replacement",
                "results": mag_flip_trials,
            }
            save_json(checkpoint_outdir / "mag_flip_results.json", mag_flip_payload)
            write_mag_flip_csv(
                checkpoint_outdir / "mag_flip_results.csv",
                [
                    {
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_stem": checkpoint_path.stem,
                        "checkpoint_name": checkpoint_name,
                        "checkpoint_output_id": checkpoint_output_id,
                        "activation": activation,
                        "dataset": dataset_name,
                        "replace_prob": row["replace_prob"],
                        "mean_accuracy": row["mean_accuracy"],
                        "std_accuracy": row["std_accuracy"],
                    }
                    for row in mag_flip_trials
                ],
            )
            save_mag_flip_plot_single(
                checkpoint_outdir / "mag_flip_plot.png",
                checkpoint_label=checkpoint_label,
                activation=activation,
                probs=config.mag_flip_probs,
                means=mean_accuracies,
                stds=std_accuracies,
            )
            combined_mag_flip.append(
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_stem": checkpoint_path.stem,
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_output_id": checkpoint_output_id,
                    "checkpoint_label": checkpoint_label,
                    "activation": activation,
                    "dataset": dataset_name,
                    "replace_probs": [float(value) for value in config.mag_flip_probs],
                    "mean_accuracy": mean_accuracies,
                    "std_accuracy": std_accuracies,
                }
            )
            combined_mag_flip_rows.extend(
                [
                    {
                        "checkpoint": str(checkpoint_path),
                        "checkpoint_stem": checkpoint_path.stem,
                        "checkpoint_name": checkpoint_name,
                        "checkpoint_output_id": checkpoint_output_id,
                        "activation": activation,
                        "dataset": dataset_name,
                        "replace_prob": row["replace_prob"],
                        "mean_accuracy": row["mean_accuracy"],
                        "std_accuracy": row["std_accuracy"],
                    }
                    for row in mag_flip_trials
                ]
            )
            combined_mag_flip_datasets.add(dataset_name)
            log(f"[analysis] saved magnitude replacement outputs to {checkpoint_outdir}")

        if config.run_projected_mag_replace:
            log(f"[analysis] running projected magnitude replacement for {checkpoint_name}")
            projected_layers = parse_layer_spec(config.projected_mag_layers, model.depth)
            projected_scopes = parse_scope(config.projected_mag_scope)
            calibration_ds = build_split_subset(
                train_ds,
                test_ds,
                config.projected_mag_calibration_split,
                config.projected_mag_calibration_subset,
                seed=config.seed + checkpoint_idx * 7000 + 13,
                stratified=config.stratified_subsets,
            )
            eval_ds = build_split_subset(
                train_ds,
                test_ds,
                config.projected_mag_eval_split,
                config.projected_mag_eval_subset,
                seed=config.seed + checkpoint_idx * 7000 + 29,
                stratified=config.stratified_subsets,
            )
            calibration_loader = build_loader(calibration_ds, config.batch_size, config.num_workers, device=device)
            eval_loader = build_loader(eval_ds, config.batch_size, config.num_workers, device=device)
            projected_stats = compute_projected_mag_stats(model, calibration_loader, device=device)
            projected_rows: list[dict[str, Any]] = []
            projected_json_results: list[dict[str, Any]] = []
            projected_best_acc: float | None = None
            for scope in projected_scopes:
                scope_line_series: list[dict[str, Any]] = []
                scope_heatmap_rows: list[np.ndarray] = []
                scope_heatmap_labels: list[str] = []
                scope_x_labels: list[str] = []
                scope_x_values: list[int | float] = []
                if scope == "single_layer":
                    scope_x_labels = [str(layer_idx + 1) for layer_idx in projected_layers]
                    scope_x_values = [layer_idx + 1 for layer_idx in projected_layers]
                    for mode in projected_mag_modes:
                        mode_values: list[float] = []
                        for layer_idx in projected_layers:
                            layer_index, layer_set_label = make_layer_metadata([layer_idx], model.depth)
                            trial_accuracies, means_summary = evaluate_projected_magnitude_replacement(
                                model=model,
                                loader=eval_loader,
                                device=device,
                                mode=mode,
                                target_layers=[layer_idx],
                                stats=projected_stats,
                                trials=config.projected_mag_trials,
                                seed=config.seed + checkpoint_idx * 8000 + layer_idx * 31,
                            )
                            mean_acc = float(np.mean(trial_accuracies))
                            std_acc = float(np.std(trial_accuracies))
                            projected_best_acc = mean_acc if projected_best_acc is None else max(projected_best_acc, mean_acc)
                            mode_values.append(mean_acc)
                            row = {
                                "checkpoint": str(checkpoint_path),
                                "checkpoint_stem": checkpoint_path.stem,
                                "checkpoint_name": checkpoint_name,
                                "checkpoint_output_id": checkpoint_output_id,
                                "activation": activation,
                                "dataset": dataset_name,
                                "mode": mode,
                                "scope": scope,
                                "layer": layer_set_label,
                                "layer_index": layer_index,
                                "layer_set_label": layer_set_label,
                                "eval_split": config.projected_mag_eval_split,
                                "calibration_split": config.projected_mag_calibration_split,
                                "trials": len(trial_accuracies),
                                "mean_accuracy": mean_acc,
                                "std_accuracy": std_acc,
                                "full_model_accuracy": eval_test_acc if config.projected_mag_eval_split == "test" else eval_train_acc,
                                "calibration_examples": len(calibration_ds),
                                "eval_examples": len(eval_ds),
                            }
                            projected_rows.append(row)
                            projected_json_results.append(
                                {
                                    **row,
                                    "trial_accuracies": trial_accuracies,
                                    "means_summary": means_summary,
                                    "intervention_semantics": "single-layer magnitude replacement with downstream clean-routing projection",
                                    "scope_semantics": "clean_single_layer_projected_continuation",
                                }
                            )
                        scope_line_series.append({"label": mode, "values": mode_values, "x_values": scope_x_values})
                        scope_heatmap_rows.append(np.asarray(mode_values, dtype=np.float32))
                        scope_heatmap_labels.append(mode)
                else:
                    target_layers = projected_layers
                    layer_index, layer_set_label = make_layer_metadata(target_layers, model.depth)
                    scope_x_labels = [layer_set_label]
                    scope_x_values = [0]
                    for mode in projected_mag_modes:
                        trial_accuracies, means_summary = evaluate_projected_magnitude_replacement(
                            model=model,
                            loader=eval_loader,
                            device=device,
                            mode=mode,
                            target_layers=target_layers,
                            stats=projected_stats,
                            trials=config.projected_mag_trials,
                            seed=config.seed + checkpoint_idx * 9000,
                        )
                        mean_acc = float(np.mean(trial_accuracies))
                        std_acc = float(np.std(trial_accuracies))
                        projected_best_acc = mean_acc if projected_best_acc is None else max(projected_best_acc, mean_acc)
                        row = {
                            "checkpoint": str(checkpoint_path),
                            "checkpoint_stem": checkpoint_path.stem,
                            "checkpoint_name": checkpoint_name,
                            "checkpoint_output_id": checkpoint_output_id,
                            "activation": activation,
                            "dataset": dataset_name,
                            "mode": mode,
                            "scope": scope,
                            "layer": layer_set_label,
                            "layer_index": layer_index,
                            "layer_set_label": layer_set_label,
                            "eval_split": config.projected_mag_eval_split,
                            "calibration_split": config.projected_mag_calibration_split,
                            "trials": len(trial_accuracies),
                            "mean_accuracy": mean_acc,
                            "std_accuracy": std_acc,
                            "full_model_accuracy": eval_test_acc if config.projected_mag_eval_split == "test" else eval_train_acc,
                            "calibration_examples": len(calibration_ds),
                            "eval_examples": len(eval_ds),
                        }
                        projected_rows.append(row)
                        projected_json_results.append(
                            {
                                **row,
                                "trial_accuracies": trial_accuracies,
                                "means_summary": means_summary,
                                "intervention_semantics": "all-layers overwrite with fixed routing and exogenous magnitudes",
                                "scope_semantics": "overwrite_style_last_target_dominated_for_exogenous_replacement",
                            }
                        )
                        scope_line_series.append({"label": mode, "values": [mean_acc], "x_values": scope_x_values})
                        scope_heatmap_rows.append(np.asarray([mean_acc], dtype=np.float32))
                        scope_heatmap_labels.append(mode)
                if scope_heatmap_rows:
                    heatmap = np.stack(scope_heatmap_rows, axis=0)
                    save_accuracy_heatmap(
                        checkpoint_outdir / f"projected_mag_replace_heatmap_{scope}.png",
                        matrix=heatmap,
                        x_labels=scope_x_labels,
                        y_labels=scope_heatmap_labels,
                        title=(
                            f"{checkpoint_label} | projected magnitude replacement | {scope} | activation={activation}"
                            if scope == "single_layer"
                            else f"{checkpoint_label} | all-layers overwrite with fixed routing and exogenous magnitudes | activation={activation}"
                        ),
                        xlabel="Layer",
                        ylabel="Mode",
                    )
                    save_multi_line_plot(
                        checkpoint_outdir / f"projected_mag_replace_lines_{scope}.png",
                        x_values=scope_x_values,
                        series=scope_line_series,
                        title=(
                            f"{checkpoint_label} | projected magnitude replacement | {scope}"
                            if scope == "single_layer"
                            else f"{checkpoint_label} | all-layers overwrite with fixed routing and exogenous magnitudes"
                        ),
                        xlabel="Layer index" if scope == "single_layer" else "Layer set",
                        reference=eval_test_acc if config.projected_mag_eval_split == "test" else eval_train_acc,
                        xtick_labels=scope_x_labels,
                    )
            save_json(
                checkpoint_outdir / "projected_mag_replace_results.json",
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_stem": checkpoint_path.stem,
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_output_id": checkpoint_output_id,
                    "activation": activation,
                    "dataset": dataset_name,
                    "config": {
                        "modes": projected_mag_modes,
                        "scope": config.projected_mag_scope,
                        "layers": config.projected_mag_layers,
                        "calibration_split": config.projected_mag_calibration_split,
                        "eval_split": config.projected_mag_eval_split,
                        "trials": config.projected_mag_trials,
                    },
                    "scope_warnings": {
                        "single_layer": "primary clean projected intervention",
                        "all_layers": "overwrite-style exogenous magnitude replacement; later targeted layers overwrite earlier ones and can be last-target dominated",
                    },
                    "results": projected_json_results,
                    "means": {
                        "mu_global": projected_stats.global_scalar,
                        "mu_layer": {str(idx + 1): float(value) for idx, value in projected_stats.layer_scalars.items()},
                    },
                },
            )
            write_metric_csv(
                checkpoint_outdir / "projected_mag_replace_results.csv",
                projected_rows,
                fieldnames=[
                    "checkpoint",
                    "checkpoint_stem",
                    "checkpoint_name",
                    "checkpoint_output_id",
                    "activation",
                    "dataset",
                    "mode",
                    "scope",
                    "layer",
                    "layer_index",
                    "layer_set_label",
                    "eval_split",
                    "calibration_split",
                    "trials",
                    "mean_accuracy",
                    "std_accuracy",
                    "full_model_accuracy",
                    "calibration_examples",
                    "eval_examples",
                ],
            )
            combined_projected_mag_rows.extend(projected_rows)
            combined_projected_mag_json.extend(projected_json_results)
            combined_projected_mag_datasets.add(dataset_name)
            single_layer_rows = [row for row in projected_rows if row["scope"] == "single_layer"]
            all_layers_rows = [row for row in projected_rows if row["scope"] == "all_layers"]
            if single_layer_rows:
                summary_metrics["projected_mag_single_layer_best"] = max(float(row["mean_accuracy"]) for row in single_layer_rows)
            if all_layers_rows:
                summary_metrics["projected_mag_all_layers_best"] = max(float(row["mean_accuracy"]) for row in all_layers_rows)
            if single_layer_rows:
                best_row = max(single_layer_rows, key=lambda row: float(row["mean_accuracy"]))
                log(
                    f"[analysis] projected summary: best_single_layer mode={best_row['mode']} "
                    f"layer={best_row['layer']} acc={float(best_row['mean_accuracy']):.4f}"
                )
            log(f"[analysis] saved projected magnitude replacement outputs to {checkpoint_outdir}")

        if config.run_transplant:
            log(f"[analysis] running transplant experiments for {checkpoint_name}")
            transplant_layers = parse_layer_spec(config.transplant_layers, model.depth)
            transplant_scopes = parse_scope(config.transplant_scope)
            transplant_ds = build_split_subset(
                train_ds,
                test_ds,
                config.transplant_eval_split,
                config.transplant_eval_subset,
                seed=config.seed + checkpoint_idx * 10000 + 41,
                stratified=config.stratified_subsets,
            )
            transplant_labels = extract_dataset_targets(transplant_ds)
            if transplant_labels is None:
                raise ValueError("Unable to extract labels for transplant evaluation dataset")
            estimated_transplant_bytes = estimate_dataset_tensor_bytes(transplant_ds)
            if estimated_transplant_bytes is not None and estimated_transplant_bytes >= 256 * 1024 * 1024:
                log(
                    f"[analysis] warning: transplant materialization may use about "
                    f"{estimated_transplant_bytes / (1024 ** 2):.1f} MiB RAM for {checkpoint_output_id}"
                )
            transplant_features, transplant_label_tensor = materialize_dataset_tensors(transplant_ds)
            class_map = build_class_index_map(transplant_labels)
            different_class_map = build_different_class_index_map(transplant_labels, class_map)
            recipient_indices = np.arange(len(transplant_ds), dtype=np.int64)
            if config.transplant_max_pairs is not None and config.transplant_max_pairs < recipient_indices.size:
                rng_subset = np.random.default_rng((config.transplant_seed or config.seed) + checkpoint_idx)
                recipient_indices = np.sort(rng_subset.choice(recipient_indices, size=config.transplant_max_pairs, replace=False))
            transplant_rows: list[dict[str, Any]] = []
            transplant_json_results: list[dict[str, Any]] = []
            transplant_best_acc: float | None = None
            for scope in transplant_scopes:
                x_labels = [str(layer_idx + 1) for layer_idx in transplant_layers] if scope == "single_layer" else [format_layer_label(transplant_layers, model.depth)]
                x_values = [layer_idx + 1 for layer_idx in transplant_layers] if scope == "single_layer" else [0]
                condition_labels: list[str] = []
                heatmap_rows: list[np.ndarray] = []
                line_series: list[dict[str, Any]] = []
                for pairing in transplant_pairings:
                    for direction in transplant_directions:
                        condition_label = f"{pairing} | {direction}"
                        values: list[float] = []
                        sign_agreement_values: list[float] = []
                        magnitude_agreement_values: list[float] = []
                        for layer_idx in (transplant_layers if scope == "single_layer" else [None]):
                            trial_metrics: list[dict[str, float | int]] = []
                            valid_counts: list[int] = []
                            skipped_counts: list[int] = []
                            donor_same_label_fractions: list[float] = []
                            for trial_idx in range(max(config.transplant_trials, 1)):
                                rng = np.random.default_rng((config.transplant_seed or config.seed) + checkpoint_idx * 11000 + trial_idx * 101 + len(values))
                                donor_indices, skipped = sample_donor_indices(
                                    recipient_indices=recipient_indices,
                                    pairing=pairing,
                                    labels=transplant_labels,
                                    class_map=class_map,
                                    different_class_map=different_class_map,
                                    rng=rng,
                                )
                                targets = [layer_idx] if layer_idx is not None else transplant_layers
                                metrics = evaluate_transplant(
                                    model=model,
                                    features=transplant_features,
                                    labels=transplant_label_tensor,
                                    recipient_indices=recipient_indices,
                                    donor_indices=donor_indices,
                                    batch_size=config.batch_size,
                                    device=device,
                                    direction=direction,
                                    target_layers=targets,
                                )
                                trial_metrics.append(metrics)
                                valid_counts.append(int(metrics["num_pairs_evaluated"]))
                                skipped_counts.append(skipped)
                                valid_donor_mask = donor_indices >= 0
                                donor_same_label_fractions.append(
                                    float(
                                        np.mean(
                                            transplant_labels[recipient_indices[valid_donor_mask]]
                                            == transplant_labels[donor_indices[valid_donor_mask]]
                                        )
                                    )
                                    if np.any(valid_donor_mask)
                                    else 0.0
                                )
                            donor_same_label_fraction = float(np.mean(donor_same_label_fractions)) if donor_same_label_fractions else 0.0
                            mean_acc = float(np.mean([float(item["recipient_accuracy"]) for item in trial_metrics]))
                            std_acc = float(np.std([float(item["recipient_accuracy"]) for item in trial_metrics]))
                            sign_agreement = float(np.mean([float(item["sign_donor_agreement"]) for item in trial_metrics]))
                            magnitude_agreement = float(np.mean([float(item["magnitude_donor_agreement"]) for item in trial_metrics]))
                            transplant_best_acc = mean_acc if transplant_best_acc is None else max(transplant_best_acc, mean_acc)
                            values.append(mean_acc)
                            sign_agreement_values.append(sign_agreement)
                            magnitude_agreement_values.append(magnitude_agreement)
                            row_layer_index, row_layer_label = make_layer_metadata(targets, model.depth)
                            row = {
                                "checkpoint": str(checkpoint_path),
                                "checkpoint_stem": checkpoint_path.stem,
                                "checkpoint_name": checkpoint_name,
                                "checkpoint_output_id": checkpoint_output_id,
                                "activation": activation,
                                "dataset": dataset_name,
                                "scope": scope,
                                "layer": row_layer_label,
                                "layer_index": row_layer_index,
                                "layer_set_label": row_layer_label,
                                "pairing": pairing,
                                "direction": direction,
                                "trials": config.transplant_trials,
                                "mean_accuracy": mean_acc,
                                "std_accuracy": std_acc,
                                "sign_label_source": "recipient" if direction == "sign_from_recipient_mag_from_donor" else "donor",
                                "magnitude_label_source": "donor" if direction == "sign_from_recipient_mag_from_donor" else "recipient",
                                "donor_same_label_fraction": donor_same_label_fraction,
                                "sign_donor_agreement": sign_agreement,
                                "magnitude_donor_agreement": magnitude_agreement,
                                "full_model_accuracy": eval_test_acc if config.transplant_eval_split == "test" else eval_train_acc,
                                "num_pairs_evaluated": int(np.mean(valid_counts)) if valid_counts else 0,
                                "skipped_pairs": int(np.mean(skipped_counts)) if skipped_counts else 0,
                            }
                            transplant_rows.append(row)
                            transplant_json_results.append(
                                {
                                    **row,
                                    "trial_metrics": trial_metrics,
                                    "valid_counts": valid_counts,
                                    "skipped_counts": skipped_counts,
                                    "donor_same_label_fractions": donor_same_label_fractions,
                                    "intervention_semantics": (
                                        "sign-magnitude transplant with downstream clean-routing projection"
                                        if scope == "single_layer"
                                        else "all-layers overwrite transplant with fixed donor routing"
                                    ),
                                    "downstream_routing_source": "sign_donor_clean_routing",
                                }
                            )
                            log(
                                f"[analysis] transplant scope={scope} layer={row['layer']} pairing={pairing} "
                                f"direction={direction} acc={mean_acc:.4f} sign_agree={sign_agreement:.4f} "
                                f"mag_agree={magnitude_agreement:.4f} valid={row['num_pairs_evaluated']} skipped={row['skipped_pairs']}"
                            )
                        condition_labels.append(condition_label)
                        heatmap_rows.append(np.asarray(values, dtype=np.float32))
                        line_series.append({"label": condition_label, "values": values, "x_values": x_values})
                if heatmap_rows:
                    heatmap = np.stack(heatmap_rows, axis=0)
                    save_accuracy_heatmap(
                        checkpoint_outdir / f"transplant_heatmap_{scope}.png",
                        matrix=heatmap,
                        x_labels=x_labels,
                        y_labels=condition_labels,
                        title=(
                            f"{checkpoint_label} | transplant | {scope} | activation={activation}"
                            if scope == "single_layer"
                            else f"{checkpoint_label} | all-layers overwrite transplant with fixed donor routing | activation={activation}"
                        ),
                        xlabel="Layer",
                        ylabel="Condition",
                    )
                    save_multi_line_plot(
                        checkpoint_outdir / f"transplant_lines_{scope}.png",
                        x_values=x_values,
                        series=line_series,
                        title=(
                            f"{checkpoint_label} | transplant | {scope}"
                            if scope == "single_layer"
                            else f"{checkpoint_label} | all-layers overwrite transplant with fixed donor routing"
                        ),
                        xlabel="Layer index" if scope == "single_layer" else "Layer set",
                        reference=eval_test_acc if config.transplant_eval_split == "test" else eval_train_acc,
                        xtick_labels=x_labels,
                    )
            save_json(
                checkpoint_outdir / "transplant_results.json",
                {
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_stem": checkpoint_path.stem,
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_output_id": checkpoint_output_id,
                    "activation": activation,
                    "dataset": dataset_name,
                    "config": {
                        "scope": config.transplant_scope,
                        "layers": config.transplant_layers,
                        "pairing": transplant_pairings,
                        "direction": transplant_directions,
                        "eval_split": config.transplant_eval_split,
                        "trials": config.transplant_trials,
                    },
                    "scope_warnings": {
                        "single_layer": "primary clean projected transplant",
                        "all_layers": "overwrite-style transplant; later targeted layers overwrite earlier transplanted content and can be last-target dominated",
                    },
                    "results": transplant_json_results,
                },
            )
            write_metric_csv(
                checkpoint_outdir / "transplant_results.csv",
                transplant_rows,
                fieldnames=[
                    "checkpoint",
                    "checkpoint_stem",
                    "checkpoint_name",
                    "checkpoint_output_id",
                    "activation",
                    "dataset",
                    "scope",
                    "layer",
                    "layer_index",
                    "layer_set_label",
                    "pairing",
                    "direction",
                    "trials",
                    "mean_accuracy",
                    "std_accuracy",
                    "sign_label_source",
                    "magnitude_label_source",
                    "donor_same_label_fraction",
                    "sign_donor_agreement",
                    "magnitude_donor_agreement",
                    "full_model_accuracy",
                    "num_pairs_evaluated",
                    "skipped_pairs",
                ],
            )
            combined_transplant_rows.extend(transplant_rows)
            combined_transplant_json.extend(transplant_json_results)
            combined_transplant_datasets.add(dataset_name)
            single_layer_rows = [row for row in transplant_rows if row["scope"] == "single_layer"]
            all_layers_rows = [row for row in transplant_rows if row["scope"] == "all_layers"]
            if single_layer_rows:
                summary_metrics["transplant_single_layer_best"] = max(float(row["mean_accuracy"]) for row in single_layer_rows)
                summary_metrics["transplant_single_layer_sign_best"] = max(float(row["sign_donor_agreement"]) for row in single_layer_rows)
                summary_metrics["transplant_single_layer_magnitude_best"] = max(float(row["magnitude_donor_agreement"]) for row in single_layer_rows)
            if all_layers_rows:
                summary_metrics["transplant_all_layers_best"] = max(float(row["mean_accuracy"]) for row in all_layers_rows)
            if single_layer_rows:
                best_recipient_row = max(single_layer_rows, key=lambda row: float(row["mean_accuracy"]))
                best_sign_row = max(single_layer_rows, key=lambda row: float(row["sign_donor_agreement"]))
                best_mag_row = max(single_layer_rows, key=lambda row: float(row["magnitude_donor_agreement"]))
                log(
                    f"[analysis] transplant summary: best_single_layer acc={float(best_recipient_row['mean_accuracy']):.4f} "
                    f"cond={best_recipient_row['pairing']}|{best_recipient_row['direction']} layer={best_recipient_row['layer']}"
                )
                log(
                    f"[analysis] transplant summary: best_sign_agreement={float(best_sign_row['sign_donor_agreement']):.4f} "
                    f"cond={best_sign_row['pairing']}|{best_sign_row['direction']} layer={best_sign_row['layer']}"
                )
                log(
                    f"[analysis] transplant summary: best_magnitude_agreement={float(best_mag_row['magnitude_donor_agreement']):.4f} "
                    f"cond={best_mag_row['pairing']}|{best_mag_row['direction']} layer={best_mag_row['layer']}"
                )
            log(f"[analysis] saved transplant outputs to {checkpoint_outdir}")

        combined_rows.extend(
            to_metric_rows(
                checkpoint_path,
                checkpoint_name,
                checkpoint_output_id,
                activation,
                dataset_name,
                summary_metrics,
                train_examples=len(train_ds),
                test_examples=len(test_ds),
            )
        )

        result = CheckpointRunResult(
            checkpoint=str(checkpoint_path),
            checkpoint_stem=checkpoint_path.stem,
            checkpoint_name=checkpoint_name,
            checkpoint_output_id=checkpoint_output_id,
            activation=activation,
            dataset=dataset_name,
            train_examples=len(train_ds),
            test_examples=len(test_ds),
            eval_train_accuracy=eval_train_acc,
            eval_test_accuracy=eval_test_acc,
            knn_metrics=knn_metrics,
        )
        combined_entry = asdict(result)
        combined_entry["summary_metrics"] = summary_metrics
        combined_entry["knn_backends"] = knn_backends
        combined_entry["stratified_subsets"] = config.stratified_subsets
        combined_json.append(combined_entry)
        print_checkpoint_summary(result, summary_metrics=summary_metrics)
        log(f"[analysis] finished checkpoint: {checkpoint_name}")

    write_metric_csv(
        outdir / "summary_all_checkpoints.csv",
        combined_rows,
        fieldnames=[
            "checkpoint",
            "checkpoint_stem",
            "checkpoint_name",
            "checkpoint_output_id",
            "activation",
            "dataset",
            "train_examples",
            "test_examples",
            "metric_name",
            "value",
        ],
    )
    save_json(outdir / "summary_all_checkpoints.json", combined_json)

    if config.run_gate_flip and combined_gate_flip:
        if len(combined_gate_flip_datasets) > 1:
            log(
                "[analysis] warning: combined gate-flip plot mixes datasets: "
                + ", ".join(sorted(combined_gate_flip_datasets))
            )
        save_json(outdir / "gate_flip_all_checkpoints.json", combined_gate_flip)
        write_gate_flip_csv(outdir / "gate_flip_all_checkpoints.csv", combined_gate_flip_rows)
        save_gate_flip_plot_combined(
            outdir / "gate_flip_all_checkpoints.png",
            combined_gate_flip,
        )
        save_intervention_panel_plot(
            outdir / "gate_flip_all_checkpoints_panel.png",
            combined_gate_flip,
            title="Propagating gate flip by checkpoint",
            x_key="flip_probs",
        )
    if config.run_mag_flip and combined_mag_flip:
        if len(combined_mag_flip_datasets) > 1:
            log(
                "[analysis] warning: combined magnitude-replacement plot mixes datasets: "
                + ", ".join(sorted(combined_mag_flip_datasets))
            )
        save_json(outdir / "mag_flip_all_checkpoints.json", combined_mag_flip)
        write_mag_flip_csv(outdir / "mag_flip_all_checkpoints.csv", combined_mag_flip_rows)
        save_mag_flip_plot_combined(
            outdir / "mag_flip_all_checkpoints.png",
            combined_mag_flip,
        )
        save_intervention_panel_plot(
            outdir / "mag_flip_all_checkpoints_panel.png",
            combined_mag_flip,
            title="Partial mean-magnitude replacement by checkpoint",
            x_key="replace_probs",
        )
    if config.run_projected_mag_replace and combined_projected_mag_rows:
        if len(combined_projected_mag_datasets) > 1:
            log(
                "[analysis] warning: combined projected-magnitude plots mix datasets: "
                + ", ".join(sorted(combined_projected_mag_datasets))
            )
        save_json(outdir / "projected_mag_replace_all_checkpoints.json", combined_projected_mag_json)
        write_metric_csv(
            outdir / "projected_mag_replace_all_checkpoints.csv",
            combined_projected_mag_rows,
            fieldnames=[
                "checkpoint",
                "checkpoint_stem",
                "checkpoint_name",
                "checkpoint_output_id",
                "activation",
                "dataset",
                "mode",
                "scope",
                "layer",
                "layer_index",
                "layer_set_label",
                "eval_split",
                "calibration_split",
                "trials",
                "mean_accuracy",
                "std_accuracy",
                "full_model_accuracy",
                "calibration_examples",
                "eval_examples",
            ],
        )
        for scope in parse_scope(config.projected_mag_scope):
            for mode in [value for value in projected_mag_modes if value in {"global_scalar", "neuron_mean"}]:
                rows = [row for row in combined_projected_mag_rows if row["scope"] == scope and row["mode"] == mode]
                if not rows:
                    continue
                grouped: dict[str, list[dict[str, Any]]] = {}
                for row in rows:
                    grouped.setdefault(str(row["checkpoint_output_id"]), []).append(row)
                series = []
                xtick_labels: list[str] | None = None
                common_x_values: list[int | float] | None = None
                for checkpoint_output_id, checkpoint_rows in grouped.items():
                    if scope == "single_layer":
                        ordered = sorted(
                            checkpoint_rows,
                            key=lambda item: int(item["layer_index"]) if item["layer_index"] is not None else 0,
                        )
                        item_x_values = [int(item["layer_index"]) for item in ordered if item["layer_index"] is not None]
                        if common_x_values is None:
                            common_x_values = item_x_values
                            xtick_labels = [str(value) for value in item_x_values]
                    else:
                        ordered = checkpoint_rows
                        item_x_values = [0]
                        if common_x_values is None:
                            common_x_values = [0]
                            xtick_labels = [str(ordered[0]["layer_set_label"])]
                    series.append(
                        {
                            "label": f"{checkpoint_rows[0]['checkpoint_name']} [{checkpoint_output_id}]",
                            "values": [float(item["mean_accuracy"]) for item in ordered],
                            "x_values": item_x_values,
                        }
                    )
                save_multi_line_plot(
                    outdir / f"projected_mag_replace_{mode}_{scope}_all_checkpoints.png",
                    x_values=common_x_values,
                    series=series,
                    title=(
                        f"Projected magnitude replacement | {mode} | {scope}"
                        if scope == "single_layer"
                        else f"Projected magnitude replacement | {mode} | all-layers overwrite"
                    ),
                    xlabel="Layer index" if scope == "single_layer" else "Layer set",
                    xtick_labels=xtick_labels,
                )
    if config.run_transplant and combined_transplant_rows:
        if len(combined_transplant_datasets) > 1:
            log(
                "[analysis] warning: combined transplant plots mix datasets: "
                + ", ".join(sorted(combined_transplant_datasets))
            )
        save_json(outdir / "transplant_all_checkpoints.json", combined_transplant_json)
        write_metric_csv(
            outdir / "transplant_all_checkpoints.csv",
            combined_transplant_rows,
            fieldnames=[
                "checkpoint",
                "checkpoint_stem",
                "checkpoint_name",
                "checkpoint_output_id",
                "activation",
                "dataset",
                "scope",
                "layer",
                "layer_index",
                "layer_set_label",
                "pairing",
                "direction",
                "trials",
                "mean_accuracy",
                "std_accuracy",
                "sign_label_source",
                "magnitude_label_source",
                "donor_same_label_fraction",
                "sign_donor_agreement",
                "magnitude_donor_agreement",
                "full_model_accuracy",
                "num_pairs_evaluated",
                "skipped_pairs",
            ],
        )
        for scope in parse_scope(config.transplant_scope):
            for pairing in transplant_pairings:
                for direction in transplant_directions:
                    rows = [
                        row
                        for row in combined_transplant_rows
                        if row["scope"] == scope and row["pairing"] == pairing and row["direction"] == direction
                    ]
                    if not rows:
                        continue
                    grouped: dict[str, list[dict[str, Any]]] = {}
                    for row in rows:
                        grouped.setdefault(str(row["checkpoint_output_id"]), []).append(row)
                    series = []
                    xtick_labels: list[str] | None = None
                    common_x_values: list[int | float] | None = None
                    for checkpoint_output_id, checkpoint_rows in grouped.items():
                        if scope == "single_layer":
                            ordered = sorted(
                                checkpoint_rows,
                                key=lambda item: int(item["layer_index"]) if item["layer_index"] is not None else 0,
                            )
                            item_x_values = [int(item["layer_index"]) for item in ordered if item["layer_index"] is not None]
                            if common_x_values is None:
                                common_x_values = item_x_values
                                xtick_labels = [str(value) for value in item_x_values]
                        else:
                            ordered = checkpoint_rows
                            item_x_values = [0]
                            if common_x_values is None:
                                common_x_values = [0]
                                xtick_labels = [str(ordered[0]["layer_set_label"])]
                        values = [float(item["mean_accuracy"]) for item in ordered]
                        series.append(
                            {
                                "label": f"{checkpoint_rows[0]['checkpoint_name']} [{checkpoint_output_id}]",
                                "values": values,
                                "x_values": item_x_values,
                            }
                        )
                    save_multi_line_plot(
                        outdir / f"transplant_{pairing}_{direction}_{scope}_all_checkpoints.png",
                        x_values=common_x_values,
                        series=series,
                        title=(
                            f"Transplant | {pairing} | {direction} | {scope}"
                            if scope == "single_layer"
                            else f"Transplant | {pairing} | {direction} | all-layers overwrite"
                        ),
                        xlabel="Layer index" if scope == "single_layer" else "Layer set",
                        xtick_labels=xtick_labels,
                    )
    log(f"[analysis] finished all checkpoints. outputs saved under {outdir}")


if __name__ == "__main__":
    main()
