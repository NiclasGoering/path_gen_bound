from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
FFNN_REG_DIR = SCRIPT_DIR.parent
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from gate_extraction import apply_activation, extract_ffnn_gates, resolve_activation_spec, sign_minus


CONFIG_PATH = SCRIPT_DIR / "gate_flip_analysis.yaml"
PROJECTED_MAGNITUDE_MODES = {"global_mean", "gaussian"}


@dataclass
class CheckpointSpec:
    path: Path
    name: str
    alpha: float | None = None
    source_dir: Path | None = None
    seed_index: int | None = None


@dataclass
class GateFlipSweepConfig:
    enabled: bool
    flip_probs: list[float]
    flip_layers: str
    trials: int


@dataclass
class TransplantConfig:
    enabled: bool
    scope: str
    layers: str
    pairing: list[str]
    direction: list[str]
    eval_split: str
    eval_subset: int | None
    trials: int
    max_pairs: int | None
    seed: int | None


@dataclass
class ProjectedMagnitudeConfig:
    enabled: bool
    mode: str
    replace_probs: list[float]
    layers: str
    scope: str
    trials: int
    calibration_split: str
    calibration_subset: int | None
    eval_split: str
    eval_subset: int | None


@dataclass
class AnalysisConfig:
    model_family: str
    checkpoints: list[CheckpointSpec]
    outdir: Path
    dataset: str | None
    data_root: Path | None
    batch_size: int
    num_workers: int
    device: str
    seed: int
    eval_split: str
    train_subset: int | None
    test_subset: int | None
    stratified_subsets: bool
    gate_flip: GateFlipSweepConfig
    projected_magnitude: ProjectedMagnitudeConfig
    transplant: TransplantConfig


@dataclass
class LayerAnalysisArtifacts:
    preactivation: torch.Tensor
    activation: torch.Tensor
    gate_feature: torch.Tensor
    signed_gate: torch.Tensor
    magnitude: torch.Tensor
    intervention_magnitude: torch.Tensor


@dataclass
class ForwardAnalysisArtifacts:
    logits: torch.Tensor
    layers: list[LayerAnalysisArtifacts]


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
    elif activation in {"gelu", "gaussian"}:
        nn.init.xavier_normal_(layer.weight, gain=1.0)
    else:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    nn.init.zeros_(layer.bias)


def signed_sign(x: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(x)
    return torch.where(sign == 0, torch.ones_like(sign), sign)


def relu_gate(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).to(torch.float32)


class AnalysisFFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str = "relu",
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.activation = resolve_activation_spec(activation)
        self.num_classes = int(num_classes)

        hidden_layers: list[nn.Linear] = []
        dim = self.input_dim
        for _ in range(self.depth):
            layer = nn.Linear(dim, self.hidden_dim)
            init_hidden_layer(layer, self.activation)
            hidden_layers.append(layer)
            dim = self.hidden_dim

        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(dim, self.num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = apply_activation(layer(x), self.activation)
        return self.output_layer(x)

    def forward_with_clean_cache(self, x: torch.Tensor) -> ForwardAnalysisArtifacts:
        return self.forward_with_analysis(x)

    def forward_with_analysis(self, x: torch.Tensor) -> ForwardAnalysisArtifacts:
        hidden = x.view(x.size(0), -1)
        layers: list[LayerAnalysisArtifacts] = []
        for layer in self.hidden_layers:
            preactivation = layer(hidden)
            activation = apply_activation(preactivation, self.activation)
            if self.activation == "relu":
                gate_feature = relu_gate(preactivation)
                signed_gate = gate_feature
                magnitude = preactivation.abs()
                intervention_magnitude = magnitude
            else:
                gate_feature = (activation > 0).to(torch.float32)
                signed_gate = signed_sign(activation)
                magnitude = activation.abs()
                intervention_magnitude = magnitude
            layers.append(
                LayerAnalysisArtifacts(
                    preactivation=preactivation,
                    activation=activation,
                    gate_feature=gate_feature,
                    signed_gate=signed_gate,
                    magnitude=magnitude,
                    intervention_magnitude=intervention_magnitude,
                )
            )
            hidden = activation
        logits = self.output_layer(hidden)
        return ForwardAnalysisArtifacts(logits=logits, layers=layers)

    def compose_hidden_from_routing_and_magnitude(
        self,
        layer_artifact: LayerAnalysisArtifacts,
        magnitude: torch.Tensor,
    ) -> torch.Tensor:
        if self.activation == "relu":
            return layer_artifact.gate_feature.to(magnitude.dtype) * magnitude
        return layer_artifact.signed_gate.to(magnitude.dtype) * magnitude

    def compose_hidden_from_preactivation_and_routing(
        self,
        preactivation: torch.Tensor,
        routing_layer: LayerAnalysisArtifacts,
        override_magnitude: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if override_magnitude is None:
            if self.activation == "relu":
                magnitude = preactivation.abs()
            else:
                magnitude = apply_activation(preactivation, self.activation).abs()
        else:
            magnitude = override_magnitude.to(device=preactivation.device, dtype=preactivation.dtype)
        return self.compose_hidden_from_routing_and_magnitude(routing_layer, magnitude)

    def project_preactivation_to_clean_routing(
        self,
        preactivation: torch.Tensor,
        clean_layer: LayerAnalysisArtifacts,
    ) -> torch.Tensor:
        return self.compose_hidden_from_preactivation_and_routing(
            preactivation=preactivation,
            routing_layer=clean_layer,
        )

    def forward_with_projected_magnitude_replacement(
        self,
        x: torch.Tensor,
        clean_cache: ForwardAnalysisArtifacts,
        routing_cache: ForwardAnalysisArtifacts,
        replacement_masks: Mapping[int, torch.Tensor],
        replacement_values: Mapping[int, torch.Tensor],
        target_layers: Sequence[int],
    ) -> torch.Tensor:
        if not clean_cache.layers:
            return clean_cache.logits
        target_layer_set = set(target_layers)
        first_target = min(target_layer_set) if target_layer_set else self.depth
        current = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(self.hidden_layers):
            if layer_idx < first_target:
                current = clean_cache.layers[layer_idx].activation
                continue
            preactivation = layer(current)
            routing_layer = routing_cache.layers[layer_idx]
            if layer_idx in target_layer_set:
                if self.activation == "relu":
                    fresh_magnitude = preactivation.abs()
                else:
                    fresh_magnitude = apply_activation(preactivation, self.activation).abs()
                current = self.compose_hidden_from_routing_and_magnitude(
                    routing_layer,
                    torch.where(
                        replacement_masks[layer_idx],
                        replacement_values[layer_idx].to(
                            device=fresh_magnitude.device,
                            dtype=fresh_magnitude.dtype,
                        ),
                        fresh_magnitude,
                    ),
                )
            else:
                current = self.project_preactivation_to_clean_routing(
                    preactivation=preactivation,
                    clean_layer=routing_layer,
                )
        return self.output_layer(current)


def build_model_from_checkpoint_dict(checkpoint: dict[str, Any]) -> AnalysisFFNN:
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint is missing a valid 'model_config' mapping")
    model = AnalysisFFNN(
        input_dim=int(model_config["input_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        depth=int(model_config["depth"]),
        activation=resolve_activation_spec(model_config.get("activation", "relu")),
        num_classes=int(model_config.get("num_classes", 10)),
    )
    state = checkpoint.get("model_state")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing a valid 'model_state'")
    model.load_state_dict(state)
    return model


def log(message: str) -> None:
    print(message, flush=True)


def resolve_config_path(argv: Sequence[str]) -> Path:
    if len(argv) > 2:
        raise ValueError("Usage: python gate_flip_analysis.py [path/to/gate_flip_analysis.yaml]")
    if len(argv) == 2:
        return Path(argv[1]).resolve()
    return CONFIG_PATH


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


def parse_checkpoint_spec(base_dir: Path, item: Any) -> CheckpointSpec:
    if isinstance(item, Mapping):
        raw_path = item.get("path")
        if raw_path is None:
            raise ValueError("checkpoint mapping entries must include 'path'")
        path = resolve_path(base_dir, raw_path)
        name = str(item.get("name", path.stem)).strip() or path.stem
        alpha = item.get("alpha")
        return CheckpointSpec(path=path, name=name, alpha=float(alpha) if alpha is not None else None)
    path = resolve_path(base_dir, item)
    return CheckpointSpec(path=path, name=path.stem)


def parse_seed_index(path: Path, checkpoint: Mapping[str, Any] | None = None) -> int | None:
    match = re.search(r"_seed(\d+)$", path.stem)
    if match is not None:
        return int(match.group(1))
    if checkpoint is not None:
        config = checkpoint.get("config")
        if isinstance(config, Mapping) and config.get("seed") is not None:
            return int(config["seed"])
    return None


def expand_checkpoint_specs(checkpoints: Sequence[CheckpointSpec]) -> list[CheckpointSpec]:
    expanded: list[CheckpointSpec] = []
    for spec in checkpoints:
        if spec.path.is_dir():
            pt_paths = sorted(path for path in spec.path.iterdir() if path.is_file() and path.suffix == ".pt")
            if not pt_paths:
                raise ValueError(f"No .pt checkpoints found in directory {spec.path}")
            for pt_path in pt_paths:
                seed_index = parse_seed_index(pt_path)
                expanded.append(
                    CheckpointSpec(
                        path=pt_path,
                        name=f"{spec.name}_{pt_path.stem}",
                        alpha=spec.alpha,
                        source_dir=spec.path,
                        seed_index=seed_index,
                    )
                )
            continue
        expanded.append(spec)
    return expanded


def load_config(path: Path) -> AnalysisConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping in {path}")

    config_dir = path.resolve().parent
    checkpoints_raw = payload.get("checkpoints")
    if not isinstance(checkpoints_raw, list) or not checkpoints_raw:
        raise ValueError("analysis config must contain a non-empty 'checkpoints' list")
    checkpoints = [parse_checkpoint_spec(config_dir, item) for item in checkpoints_raw]

    gate_flip_raw = payload.get("gate_flip")
    if not isinstance(gate_flip_raw, Mapping):
        raise ValueError("analysis config must contain a 'gate_flip' mapping")
    transplant_raw = payload.get("transplant")
    if transplant_raw is None:
        transplant_raw = {"enabled": False}
    if not isinstance(transplant_raw, Mapping):
        raise ValueError("analysis config 'transplant' must be a mapping when provided")
    projected_raw = payload.get("projected_magnitude")
    if projected_raw is None:
        projected_raw = {"enabled": False}
    if not isinstance(projected_raw, Mapping):
        raise ValueError("analysis config 'projected_magnitude' must be a mapping when provided")

    model_family = str(payload.get("model_family", "ffnn")).strip().lower()
    if model_family != "ffnn":
        raise ValueError("Only model_family='ffnn' is supported in this runner")

    eval_split = str(payload.get("eval_split", "test")).strip().lower()
    if eval_split not in {"train", "test"}:
        raise ValueError("eval_split must be 'train' or 'test'")

    dataset = payload.get("dataset")
    if dataset is not None:
        dataset = str(dataset).strip().lower()
        if dataset not in {"mnist", "svhn"}:
            raise ValueError("dataset must be one of: mnist, svhn")

    gate_flip = GateFlipSweepConfig(
        enabled=bool(gate_flip_raw.get("enabled", True)),
        flip_probs=[float(value) for value in gate_flip_raw.get("flip_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2])],
        flip_layers=str(gate_flip_raw.get("flip_layers", "all")),
        trials=int(gate_flip_raw.get("trials", 5)),
    )
    transplant_scope = str(transplant_raw.get("scope", "single_layer")).strip().lower()
    if transplant_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("transplant.scope must be one of: single_layer, all_layers, both")
    transplant_eval_split = str(transplant_raw.get("eval_split", "test")).strip().lower()
    if transplant_eval_split not in {"train", "test"}:
        raise ValueError("transplant.eval_split must be 'train' or 'test'")
    projected_scope = str(projected_raw.get("scope", "both")).strip().lower()
    if projected_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("projected_magnitude.scope must be one of: single_layer, all_layers, both")
    projected_mode = str(projected_raw.get("mode", "global_mean")).strip().lower()
    if projected_mode not in PROJECTED_MAGNITUDE_MODES:
        raise ValueError(
            "projected_magnitude.mode must be one of: " + ", ".join(sorted(PROJECTED_MAGNITUDE_MODES))
        )
    projected_calibration_split = str(projected_raw.get("calibration_split", "train")).strip().lower()
    if projected_calibration_split not in {"train", "test"}:
        raise ValueError("projected_magnitude.calibration_split must be 'train' or 'test'")
    projected_eval_split = str(projected_raw.get("eval_split", "test")).strip().lower()
    if projected_eval_split not in {"train", "test"}:
        raise ValueError("projected_magnitude.eval_split must be 'train' or 'test'")
    projected_magnitude = ProjectedMagnitudeConfig(
        enabled=bool(projected_raw.get("enabled", False)),
        mode=projected_mode,
        replace_probs=[float(value) for value in projected_raw.get("replace_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2])],
        layers=str(projected_raw.get("layers", "all")),
        scope=projected_scope,
        trials=int(projected_raw.get("trials", 5)),
        calibration_split=projected_calibration_split,
        calibration_subset=int(projected_raw["calibration_subset"]) if projected_raw.get("calibration_subset") is not None else None,
        eval_split=projected_eval_split,
        eval_subset=int(projected_raw["eval_subset"]) if projected_raw.get("eval_subset") is not None else None,
    )
    transplant = TransplantConfig(
        enabled=bool(transplant_raw.get("enabled", False)),
        scope=transplant_scope,
        layers=str(transplant_raw.get("layers", "all")),
        pairing=[str(value).strip().lower() for value in transplant_raw.get("pairing", ["same_class", "different_class"])],
        direction=[
            str(value).strip().lower()
            for value in transplant_raw.get(
                "direction",
                ["sign_from_recipient_mag_from_donor", "sign_from_donor_mag_from_recipient"],
            )
        ],
        eval_split=transplant_eval_split,
        eval_subset=int(transplant_raw["eval_subset"]) if transplant_raw.get("eval_subset") is not None else None,
        trials=int(transplant_raw.get("trials", 3)),
        max_pairs=int(transplant_raw["max_pairs"]) if transplant_raw.get("max_pairs") is not None else None,
        seed=int(transplant_raw["seed"]) if transplant_raw.get("seed") is not None else None,
    )
    if not gate_flip.enabled and not projected_magnitude.enabled and not transplant.enabled:
        raise ValueError("Enable at least one analysis block: gate_flip, projected_magnitude, or transplant")

    checkpoints = expand_checkpoint_specs(checkpoints)

    return AnalysisConfig(
        model_family=model_family,
        checkpoints=checkpoints,
        outdir=resolve_path(config_dir, payload["outdir"]),
        dataset=dataset,
        data_root=resolve_path(config_dir, payload["data_root"]) if payload.get("data_root") is not None else None,
        batch_size=int(payload.get("batch_size", 512)),
        num_workers=int(payload.get("num_workers", 4)),
        device=str(payload.get("device", "cuda")),
        seed=int(payload.get("seed", 42)),
        eval_split=eval_split,
        train_subset=int(payload["train_subset"]) if payload.get("train_subset") is not None else None,
        test_subset=int(payload["test_subset"]) if payload.get("test_subset") is not None else None,
        stratified_subsets=bool(payload.get("stratified_subsets", True)),
        gate_flip=gate_flip,
        projected_magnitude=projected_magnitude,
        transplant=transplant,
    )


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
        dataset = str(config["dataset"]).strip().lower()
        if dataset in {"mnist", "svhn"}:
            return dataset
    raise ValueError("Dataset could not be inferred from checkpoint. Set 'dataset' in the analysis yaml.")


def resolve_alpha(spec: CheckpointSpec, checkpoint: Mapping[str, Any]) -> float | None:
    if spec.alpha is not None:
        return spec.alpha
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        return None
    if config.get("alpha") is not None:
        return float(config["alpha"])
    if config.get("reg10_weight") is not None:
        return float(config["reg10_weight"])
    return None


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
            "torchvision is required for dataset loading. Install torchvision to run this analysis."
        ) from exc
    tensor = transforms.ToTensor()
    return tensor, tensor


def load_base_datasets(dataset: str, data_root: Path) -> tuple[Dataset, Dataset]:
    try:
        from torchvision import datasets
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for dataset loading. Install torchvision to run this analysis."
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
    return (Path.cwd() / candidate).resolve()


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


def maybe_apply_indices(dataset: Dataset, indices: Sequence[int] | None) -> Dataset:
    if indices is None:
        return dataset
    return Subset(dataset, list(indices))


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


def choose_random_indices(size: int, subset_size: int | None, seed: int) -> list[int]:
    indices = list(range(size))
    if subset_size is None or subset_size >= size:
        return indices
    rng = random.Random(seed)
    rng.shuffle(indices)
    return sorted(indices[:subset_size])


def choose_subset_indices(dataset: Dataset, subset_size: int | None, seed: int, stratified: bool) -> list[int]:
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
    except ValueError:
        return choose_random_indices(size, subset_size, seed)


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
    train_subset_indices = choose_subset_indices(train_ds, train_subset, seed + 11, stratified_subsets)
    test_subset_indices = choose_subset_indices(test_ds, test_subset, seed + 17, stratified_subsets)
    return Subset(train_ds, train_subset_indices), Subset(test_ds, test_subset_indices)


def select_split_dataset(train_ds: Dataset, test_ds: Dataset, split: str) -> Dataset:
    if split == "train":
        return train_ds
    if split == "test":
        return test_ds
    raise ValueError(f"Unsupported split '{split}'")


def build_loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def build_split_subset(
    train_ds: Dataset,
    test_ds: Dataset,
    split: str,
    subset_size: int | None,
    seed: int,
    stratified: bool,
) -> Dataset:
    dataset = select_split_dataset(train_ds, test_ds, split)
    indices = choose_subset_indices(dataset, subset_size, seed, stratified)
    return Subset(dataset, indices)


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
        raise ValueError("flip_layers resolved to an empty set")
    return sorted(set(layers))


def format_layer_spec(target_layers: list[int] | None, depth: int) -> str | list[int]:
    if target_layers is None:
        return "all"
    canonical_all = list(range(depth))
    if target_layers == canonical_all:
        return "all"
    return [layer_idx + 1 for layer_idx in target_layers]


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


def make_layer_metadata(target_layers: Sequence[int], depth: int) -> tuple[int | None, str]:
    values = list(target_layers)
    if values == list(range(depth)):
        return None, "all"
    if len(values) == 1:
        return int(values[0] + 1), str(values[0] + 1)
    return None, ",".join(str(layer_idx + 1) for layer_idx in values)


def build_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
    generator.manual_seed(seed)
    return generator


@torch.no_grad()
def evaluate_clean_accuracy(model: AnalysisFFNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.numel())
    return float(correct) / max(total, 1)


@torch.no_grad()
def collect_clean_gate_statistics(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    activation_name = resolve_activation_spec(model.activation)
    layer_positive_counts = [0 for _ in range(model.depth)]
    layer_gate_counts = [0 for _ in range(model.depth)]
    total_examples = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        artifacts = extract_ffnn_gates(model=model, x=x, activation=activation_name)
        batch_size = int(x.size(0))
        total_examples += batch_size
        for layer_idx, layer_artifact in enumerate(artifacts.layers):
            positive = int((layer_artifact.sign > 0).sum().item())
            count = int(layer_artifact.sign.numel())
            layer_positive_counts[layer_idx] += positive
            layer_gate_counts[layer_idx] += count
    per_layer = []
    for layer_idx, (positive_count, gate_count) in enumerate(zip(layer_positive_counts, layer_gate_counts, strict=True)):
        per_layer.append(
            {
                "layer": layer_idx + 1,
                "positive_fraction": float(positive_count / max(gate_count, 1)),
                "num_gates": gate_count,
            }
        )
    return {
        "num_examples": total_examples,
        "per_layer": per_layer,
    }


@torch.no_grad()
def forward_with_flipped_ffnn_gates(
    model: AnalysisFFNN,
    x: torch.Tensor,
    flip_prob: float,
    flip_layers: Sequence[int] | None,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, int, int]:
    model.eval()
    activation_name = resolve_activation_spec(model.activation)
    hidden = x.view(x.size(0), -1)
    target_layers = set(range(model.depth) if flip_layers is None else flip_layers)
    total_flipped = 0
    total_targeted = 0

    for layer_idx, layer in enumerate(model.hidden_layers):
        preactivation = layer(hidden)
        activation = apply_activation(preactivation, activation_name)
        if activation_name == "relu":
            gate = (preactivation > 0).to(dtype=activation.dtype)
            magnitude = preactivation.abs()
        else:
            sign = sign_minus(activation)
            magnitude = activation.abs()

        if layer_idx in target_layers:
            total_targeted += int(activation.numel())
            if flip_prob > 0.0:
                mask = torch.rand(
                    activation.shape,
                    generator=generator,
                    device=activation.device,
                    dtype=torch.float32,
                ) < flip_prob
                total_flipped += int(mask.sum().item())
                if activation_name == "relu":
                    gate = torch.where(mask, 1.0 - gate, gate)
                else:
                    sign = torch.where(mask, -sign, sign)
        if activation_name == "relu":
            hidden = gate * magnitude
        else:
            hidden = sign.to(dtype=activation.dtype) * magnitude

    return model.output_layer(hidden), total_flipped, total_targeted


@torch.no_grad()
def evaluate_gate_flip_accuracy(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
    flip_prob: float,
    flip_layers: Sequence[int] | None,
    generator: torch.Generator | None,
) -> tuple[float, float]:
    model.eval()
    total_examples = 0
    total_correct = 0
    total_flipped = 0
    total_targeted = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, flipped_count, targeted_count = forward_with_flipped_ffnn_gates(
            model=model,
            x=x,
            flip_prob=flip_prob,
            flip_layers=flip_layers,
            generator=generator,
        )
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_examples += int(y.numel())
        total_flipped += flipped_count
        total_targeted += targeted_count
    accuracy = float(total_correct) / max(total_examples, 1)
    observed_fraction = float(total_flipped) / max(total_targeted, 1)
    return accuracy, observed_fraction


@torch.no_grad()
def compute_global_mean_magnitude(model: AnalysisFFNN, loader: DataLoader, device: torch.device) -> dict[int, float]:
    model.eval()
    layer_sums = [0.0 for _ in range(model.depth)]
    layer_counts = [0 for _ in range(model.depth)]
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        clean_cache = model.forward_with_clean_cache(x)
        for layer_idx, layer_artifact in enumerate(clean_cache.layers):
            magnitude = layer_artifact.intervention_magnitude
            layer_sums[layer_idx] += float(magnitude.sum().item())
            layer_counts[layer_idx] += int(magnitude.numel())
    if not any(layer_counts):
        raise ValueError("Cannot compute global mean magnitude on an empty loader")
    return {
        layer_idx: layer_sums[layer_idx] / float(layer_counts[layer_idx])
        for layer_idx in range(model.depth)
        if layer_counts[layer_idx] > 0
    }


def sample_partial_replacements(
    clean_cache: ForwardAnalysisArtifacts,
    target_layers: Sequence[int],
    replace_prob: float,
    replacement_mode: str,
    global_mean: Mapping[int, float] | None,
    generator: torch.Generator | None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], int, int]:
    replacement_masks: dict[int, torch.Tensor] = {}
    replacement_values: dict[int, torch.Tensor] = {}
    total_replaced = 0
    total_targeted = 0
    for layer_idx in target_layers:
        base = clean_cache.layers[layer_idx].intervention_magnitude
        total_targeted += int(base.numel())
        if replace_prob <= 0.0:
            replacement_masks[layer_idx] = torch.zeros(
                base.shape,
                dtype=torch.bool,
                device=base.device,
            )
            replacement_values[layer_idx] = base
            continue
        mask = torch.rand(
            base.shape,
            generator=generator,
            device=base.device,
            dtype=torch.float32,
        ) < replace_prob
        if replacement_mode == "global_mean":
            if global_mean is None:
                raise ValueError("global_mean replacement mode requires a calibration mean")
            replacement_tensor = torch.full_like(base, float(global_mean[layer_idx]))
        elif replacement_mode == "gaussian":
            replacement_tensor = torch.randn(
                base.shape,
                generator=generator,
                device=base.device,
                dtype=base.dtype,
            ).abs()
        else:
            raise ValueError(f"Unsupported projected magnitude mode: {replacement_mode}")
        replacement_masks[layer_idx] = mask
        replacement_values[layer_idx] = replacement_tensor
        total_replaced += int(mask.sum().item())
    return replacement_masks, replacement_values, total_replaced, total_targeted


@torch.no_grad()
def evaluate_projected_partial_global_mean_replacement(
    model: AnalysisFFNN,
    loader: DataLoader,
    device: torch.device,
    target_layers: Sequence[int],
    replace_prob: float,
    replacement_mode: str,
    global_mean: Mapping[int, float] | None,
    generator: torch.Generator | None,
) -> tuple[float, float]:
    model.eval()
    total_examples = 0
    total_correct = 0
    total_replaced = 0
    total_targeted = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        clean_cache = model.forward_with_clean_cache(x)
        replacement_masks, replacement_values, replaced_count, targeted_count = sample_partial_replacements(
            clean_cache=clean_cache,
            target_layers=target_layers,
            replace_prob=replace_prob,
            replacement_mode=replacement_mode,
            global_mean=global_mean,
            generator=generator,
        )
        logits = model.forward_with_projected_magnitude_replacement(
            x=x,
            clean_cache=clean_cache,
            routing_cache=clean_cache,
            replacement_masks=replacement_masks,
            replacement_values=replacement_values,
            target_layers=target_layers,
        )
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_examples += int(y.numel())
        total_replaced += replaced_count
        total_targeted += targeted_count
    return (
        float(total_correct) / max(total_examples, 1),
        float(total_replaced) / max(total_targeted, 1),
    )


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


def estimate_dataset_tensor_bytes(dataset: Dataset) -> int | None:
    if len(dataset) == 0:
        return 0
    sample = dataset[0]
    if not isinstance(sample, tuple) or len(sample) < 2:
        return None
    x = sample[0]
    if not isinstance(x, torch.Tensor):
        return None
    return len(dataset) * (x.numel() * x.element_size() + 8)


@torch.no_grad()
def forward_with_transplanted_ffnn_gates(
    model: AnalysisFFNN,
    x_recipient: torch.Tensor,
    x_donor: torch.Tensor,
    direction: str,
    target_layers: Sequence[int],
) -> torch.Tensor:
    model.eval()
    activation_name = resolve_activation_spec(model.activation)
    target_set = set(target_layers)

    hidden_r = x_recipient.view(x_recipient.size(0), -1)
    hidden_d = x_donor.view(x_donor.size(0), -1)

    for layer_idx, layer in enumerate(model.hidden_layers):
        pre_r = layer(hidden_r)
        act_r = apply_activation(pre_r, activation_name)
        pre_d = layer(hidden_d)
        act_d = apply_activation(pre_d, activation_name)

        if activation_name == "relu":
            routing_r = (pre_r > 0).to(dtype=act_r.dtype)
            routing_d = (pre_d > 0).to(dtype=act_d.dtype)
            mag_r = pre_r.abs()
            mag_d = pre_d.abs()
        else:
            routing_r = sign_minus(act_r).to(dtype=act_r.dtype)
            routing_d = sign_minus(act_d).to(dtype=act_d.dtype)
            mag_r = act_r.abs()
            mag_d = act_d.abs()

        if layer_idx in target_set:
            if direction == "sign_from_recipient_mag_from_donor":
                hidden_r = routing_r * mag_d
            elif direction == "sign_from_donor_mag_from_recipient":
                hidden_r = routing_d * mag_r
            else:
                raise ValueError(f"Unsupported direction: {direction}")
        else:
            hidden_r = routing_r * mag_r

        hidden_d = routing_d * mag_d

    return model.output_layer(hidden_r)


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
        recipient_index_tensor = torch.as_tensor(recipient_indices[start:end], dtype=torch.long)
        donor_index_tensor = torch.as_tensor(donor_indices[start:end], dtype=torch.long)
        recipient_x = features.index_select(0, recipient_index_tensor).to(device, non_blocking=True)
        recipient_y = labels.index_select(0, recipient_index_tensor).to(device, non_blocking=True)
        donor_x = features.index_select(0, donor_index_tensor).to(device, non_blocking=True)
        donor_y = labels.index_select(0, donor_index_tensor).to(device, non_blocking=True)
        if direction == "sign_from_recipient_mag_from_donor":
            sign_reference = recipient_y
            magnitude_reference = donor_y
        elif direction == "sign_from_donor_mag_from_recipient":
            sign_reference = donor_y
            magnitude_reference = recipient_y
        else:
            raise ValueError(f"Unsupported transplant direction '{direction}'")
        logits = forward_with_transplanted_ffnn_gates(
            model=model,
            x_recipient=recipient_x,
            x_donor=donor_x,
            direction=direction,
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


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_checkpoint_result(
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    checkpoint: Mapping[str, Any],
    model: AnalysisFFNN,
    dataset_name: str,
    eval_examples: int,
    clean_accuracy: float,
    clean_gate_stats: Mapping[str, Any],
    gate_flip_results: Sequence[Mapping[str, Any]],
    flip_layers: list[int] | None,
) -> dict[str, Any]:
    return {
        "model_family": config.model_family,
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_source_dir": str(checkpoint_spec.source_dir) if checkpoint_spec.source_dir is not None else None,
        "checkpoint_stem": checkpoint_spec.path.stem,
        "checkpoint_name": checkpoint_spec.name,
        "checkpoint_output_id": checkpoint_output_id,
        "seed_index": checkpoint_spec.seed_index if checkpoint_spec.seed_index is not None else parse_seed_index(checkpoint_spec.path, checkpoint),
        "alpha": resolve_alpha(checkpoint_spec, checkpoint),
        "activation": str(model.activation),
        "dataset": dataset_name,
        "eval_split": config.eval_split,
        "eval_examples": eval_examples,
        "seed": config.seed,
        "clean_accuracy": clean_accuracy,
        "gate_extractor": "FFNN_reg/gate_extraction.py::extract_ffnn_gates",
        "gate_flip": {
            "intervention_semantics": "propagating",
            "flip_layers": format_layer_spec(flip_layers, model.depth),
            "trials": config.gate_flip.trials,
            "relu_flip_magnitude": "abs_preactivation_with_binary_gate" if str(model.activation) == "relu" else None,
            "clean_gate_statistics": clean_gate_stats,
            "results": list(gate_flip_results),
        },
    }


def build_transplant_payload(
    *,
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    checkpoint: Mapping[str, Any],
    model: AnalysisFFNN,
    dataset_name: str,
    eval_examples: int,
    clean_accuracy: float,
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "model_family": config.model_family,
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_source_dir": str(checkpoint_spec.source_dir) if checkpoint_spec.source_dir is not None else None,
        "checkpoint_stem": checkpoint_spec.path.stem,
        "checkpoint_name": checkpoint_spec.name,
        "checkpoint_output_id": checkpoint_output_id,
        "seed_index": checkpoint_spec.seed_index if checkpoint_spec.seed_index is not None else parse_seed_index(checkpoint_spec.path, checkpoint),
        "alpha": resolve_alpha(checkpoint_spec, checkpoint),
        "activation": str(model.activation),
        "dataset": dataset_name,
        "seed": config.seed,
        "clean_accuracy": clean_accuracy,
        "eval_split": config.transplant.eval_split,
        "eval_examples": eval_examples,
        "transplant": {
            "intervention_semantics": "sign-magnitude transplant with downstream clean-routing projection",
            "scope": config.transplant.scope,
            "layers": config.transplant.layers,
            "pairing": list(config.transplant.pairing),
            "direction": list(config.transplant.direction),
            "trials": config.transplant.trials,
            "max_pairs": config.transplant.max_pairs,
            "results": list(results),
        },
    }


def build_projected_magnitude_payload(
    *,
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    checkpoint: Mapping[str, Any],
    model: AnalysisFFNN,
    dataset_name: str,
    calibration_examples: int,
    eval_examples: int,
    clean_accuracy: float,
    global_mean: Mapping[int, float] | None,
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "model_family": config.model_family,
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_source_dir": str(checkpoint_spec.source_dir) if checkpoint_spec.source_dir is not None else None,
        "checkpoint_stem": checkpoint_spec.path.stem,
        "checkpoint_name": checkpoint_spec.name,
        "checkpoint_output_id": checkpoint_output_id,
        "seed_index": checkpoint_spec.seed_index if checkpoint_spec.seed_index is not None else parse_seed_index(checkpoint_spec.path, checkpoint),
        "alpha": resolve_alpha(checkpoint_spec, checkpoint),
        "activation": str(model.activation),
        "dataset": dataset_name,
        "seed": config.seed,
        "clean_accuracy": clean_accuracy,
        "eval_split": config.projected_magnitude.eval_split,
        "eval_examples": eval_examples,
        "projected_magnitude": {
            "mode": config.projected_magnitude.mode,
            "intervention_semantics": (
                "partial layer-mean magnitude replacement with clean-routing projection downstream"
                if config.projected_magnitude.mode == "global_mean"
                else "partial abs(unit-gaussian) magnitude replacement with clean-routing projection downstream"
            ),
            "calibration_split": config.projected_magnitude.calibration_split,
            "calibration_examples": calibration_examples,
            "layer_mean_magnitudes": (
                {str(layer_idx + 1): float(value) for layer_idx, value in global_mean.items()}
                if global_mean is not None
                else None
            ),
            "replace_probs": list(config.projected_magnitude.replace_probs),
            "layers": config.projected_magnitude.layers,
            "scope": config.projected_magnitude.scope,
            "trials": config.projected_magnitude.trials,
            "results": list(results),
        },
    }


def run_checkpoint(
    *,
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_spec.path, device)
    dataset_name = resolve_dataset_name(checkpoint, config.dataset)
    data_root = resolve_data_root(checkpoint_spec.path, checkpoint, config.data_root)
    train_ds, test_ds = build_analysis_datasets(
        checkpoint_path=checkpoint_spec.path,
        checkpoint=checkpoint,
        dataset_name=dataset_name,
        data_root=data_root,
        train_subset=config.train_subset,
        test_subset=config.test_subset,
        seed=config.seed,
        stratified_subsets=config.stratified_subsets,
    )
    eval_ds = select_split_dataset(train_ds, test_ds, config.eval_split)
    eval_loader = build_loader(eval_ds, batch_size=config.batch_size, num_workers=config.num_workers, device=device)

    model = build_model_from_checkpoint_dict(checkpoint).to(device)
    flip_layers = parse_flip_layers(config.gate_flip.flip_layers, model.depth)
    clean_accuracy = evaluate_clean_accuracy(model, eval_loader, device)
    clean_gate_stats = collect_clean_gate_statistics(model, eval_loader, device)

    sweep_results: list[dict[str, Any]] = []
    for prob_idx, flip_prob in enumerate(config.gate_flip.flip_probs):
        trial_accuracies: list[float] = []
        trial_observed_fractions: list[float] = []
        for trial_idx in range(config.gate_flip.trials):
            trial_seed = config.seed + prob_idx * 1000 + trial_idx
            generator = build_generator(device, trial_seed)
            accuracy, observed_fraction = evaluate_gate_flip_accuracy(
                model=model,
                loader=eval_loader,
                device=device,
                flip_prob=float(flip_prob),
                flip_layers=flip_layers,
                generator=generator,
            )
            trial_accuracies.append(accuracy)
            trial_observed_fractions.append(observed_fraction)
        sweep_results.append(
            {
                "flip_prob": float(flip_prob),
                "mean_accuracy": float(np.mean(trial_accuracies)),
                "std_accuracy": float(np.std(trial_accuracies)),
                "trial_accuracies": trial_accuracies,
                "mean_observed_flip_fraction": float(np.mean(trial_observed_fractions)),
                "trial_observed_flip_fractions": trial_observed_fractions,
            }
        )

    return build_checkpoint_result(
        config=config,
        checkpoint_spec=checkpoint_spec,
        checkpoint_output_id=checkpoint_output_id,
        checkpoint=checkpoint,
        model=model,
        dataset_name=dataset_name,
        eval_examples=len(eval_ds),
        clean_accuracy=clean_accuracy,
        clean_gate_stats=clean_gate_stats,
        gate_flip_results=sweep_results,
        flip_layers=flip_layers,
    )


def run_transplant_checkpoint(
    *,
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    checkpoint_index: int,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_spec.path, device)
    dataset_name = resolve_dataset_name(checkpoint, config.dataset)
    data_root = resolve_data_root(checkpoint_spec.path, checkpoint, config.data_root)
    train_ds, test_ds = build_analysis_datasets(
        checkpoint_path=checkpoint_spec.path,
        checkpoint=checkpoint,
        dataset_name=dataset_name,
        data_root=data_root,
        train_subset=config.train_subset,
        test_subset=config.test_subset,
        seed=config.seed,
        stratified_subsets=config.stratified_subsets,
    )
    transplant_ds = Subset(
        select_split_dataset(train_ds, test_ds, config.transplant.eval_split),
        choose_subset_indices(
            select_split_dataset(train_ds, test_ds, config.transplant.eval_split),
            config.transplant.eval_subset,
            config.seed + checkpoint_index * 10000 + 41,
            config.stratified_subsets,
        ),
    )
    transplant_labels = extract_dataset_targets(transplant_ds)
    if transplant_labels is None:
        raise ValueError("Unable to extract labels for transplant evaluation dataset")
    estimated_bytes = estimate_dataset_tensor_bytes(transplant_ds)
    if estimated_bytes is not None and estimated_bytes >= 256 * 1024 * 1024:
        log(
            f"[transplant] warning: dataset materialization may use about "
            f"{estimated_bytes / (1024 ** 2):.1f} MiB RAM for {checkpoint_output_id}"
        )
    transplant_features, transplant_label_tensor = materialize_dataset_tensors(transplant_ds)
    model = build_model_from_checkpoint_dict(checkpoint).to(device)
    clean_loader = build_loader(transplant_ds, batch_size=config.batch_size, num_workers=config.num_workers, device=device)
    clean_accuracy = evaluate_clean_accuracy(model, clean_loader, device)
    class_map = build_class_index_map(transplant_labels)
    different_class_map = build_different_class_index_map(transplant_labels, class_map)
    recipient_indices = np.arange(len(transplant_ds), dtype=np.int64)
    if config.transplant.max_pairs is not None and config.transplant.max_pairs < recipient_indices.size:
        rng_subset = np.random.default_rng((config.transplant.seed or config.seed) + checkpoint_index)
        recipient_indices = np.sort(rng_subset.choice(recipient_indices, size=config.transplant.max_pairs, replace=False))
    transplant_layers = parse_layer_spec(config.transplant.layers, model.depth)
    scopes = parse_scope(config.transplant.scope)
    results: list[dict[str, Any]] = []
    for scope in scopes:
        for pairing in config.transplant.pairing:
            for direction in config.transplant.direction:
                layer_iter = transplant_layers if scope == "single_layer" else [None]
                for layer_idx in layer_iter:
                    trial_metrics: list[dict[str, float | int]] = []
                    valid_counts: list[int] = []
                    skipped_counts: list[int] = []
                    donor_same_label_fractions: list[float] = []
                    targets = [layer_idx] if layer_idx is not None else transplant_layers
                    for trial_idx in range(max(config.transplant.trials, 1)):
                        rng = np.random.default_rng(
                            (config.transplant.seed or config.seed)
                            + checkpoint_index * 11000
                            + trial_idx * 101
                            + len(results)
                        )
                        donor_indices, skipped = sample_donor_indices(
                            recipient_indices=recipient_indices,
                            pairing=pairing,
                            labels=transplant_labels,
                            class_map=class_map,
                            different_class_map=different_class_map,
                            rng=rng,
                        )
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
                        valid_mask = donor_indices >= 0
                        donor_same_label_fractions.append(
                            float(np.mean(transplant_labels[recipient_indices[valid_mask]] == transplant_labels[donor_indices[valid_mask]]))
                            if np.any(valid_mask)
                            else 0.0
                        )
                    layer_index, layer_label = make_layer_metadata(targets, model.depth)
                    results.append(
                        {
                            "scope": scope,
                            "layer_index": layer_index,
                            "layer_label": layer_label,
                            "target_layers": format_layer_spec(targets, model.depth),
                            "pairing": pairing,
                            "direction": direction,
                            "mean_accuracy": float(np.mean([float(item["recipient_accuracy"]) for item in trial_metrics])),
                            "std_accuracy": float(np.std([float(item["recipient_accuracy"]) for item in trial_metrics])),
                            "sign_label_source": "recipient" if direction == "sign_from_recipient_mag_from_donor" else "donor",
                            "magnitude_label_source": "donor" if direction == "sign_from_recipient_mag_from_donor" else "recipient",
                            "donor_same_label_fraction": float(np.mean(donor_same_label_fractions)) if donor_same_label_fractions else 0.0,
                            "sign_donor_agreement": float(np.mean([float(item["sign_donor_agreement"]) for item in trial_metrics])),
                            "magnitude_donor_agreement": float(np.mean([float(item["magnitude_donor_agreement"]) for item in trial_metrics])),
                            "num_pairs_evaluated": int(np.mean(valid_counts)) if valid_counts else 0,
                            "skipped_pairs": int(np.mean(skipped_counts)) if skipped_counts else 0,
                            "trial_metrics": trial_metrics,
                            "valid_counts": valid_counts,
                            "skipped_counts": skipped_counts,
                            "donor_same_label_fractions": donor_same_label_fractions,
                        }
                    )
    return build_transplant_payload(
        config=config,
        checkpoint_spec=checkpoint_spec,
        checkpoint_output_id=checkpoint_output_id,
        checkpoint=checkpoint,
        model=model,
        dataset_name=dataset_name,
        eval_examples=len(transplant_ds),
        clean_accuracy=clean_accuracy,
        results=results,
    )


def run_projected_magnitude_checkpoint(
    *,
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    checkpoint_output_id: str,
    checkpoint_index: int,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_spec.path, device)
    dataset_name = resolve_dataset_name(checkpoint, config.dataset)
    data_root = resolve_data_root(checkpoint_spec.path, checkpoint, config.data_root)
    train_ds, test_ds = build_analysis_datasets(
        checkpoint_path=checkpoint_spec.path,
        checkpoint=checkpoint,
        dataset_name=dataset_name,
        data_root=data_root,
        train_subset=config.train_subset,
        test_subset=config.test_subset,
        seed=config.seed,
        stratified_subsets=config.stratified_subsets,
    )
    calibration_ds = build_split_subset(
        train_ds=train_ds,
        test_ds=test_ds,
        split=config.projected_magnitude.calibration_split,
        subset_size=config.projected_magnitude.calibration_subset,
        seed=config.seed + checkpoint_index * 1000 + 13,
        stratified=config.stratified_subsets,
    )
    eval_ds = build_split_subset(
        train_ds=train_ds,
        test_ds=test_ds,
        split=config.projected_magnitude.eval_split,
        subset_size=config.projected_magnitude.eval_subset,
        seed=config.seed + checkpoint_index * 1000 + 29,
        stratified=config.stratified_subsets,
    )
    calibration_loader = build_loader(calibration_ds, batch_size=config.batch_size, num_workers=config.num_workers, device=device)
    eval_loader = build_loader(eval_ds, batch_size=config.batch_size, num_workers=config.num_workers, device=device)
    model = build_model_from_checkpoint_dict(checkpoint).to(device)
    clean_accuracy = evaluate_clean_accuracy(model, eval_loader, device)
    global_mean: dict[int, float] | None = None
    if config.projected_magnitude.mode == "global_mean":
        global_mean = compute_global_mean_magnitude(model, calibration_loader, device)
    projected_layers = parse_layer_spec(config.projected_magnitude.layers, model.depth)
    scopes = parse_scope(config.projected_magnitude.scope)
    results: list[dict[str, Any]] = []
    for scope in scopes:
        target_sets = [[layer_idx] for layer_idx in projected_layers] if scope == "single_layer" else [projected_layers]
        for target_layers in target_sets:
            layer_index, layer_label = make_layer_metadata(target_layers, model.depth)
            for prob_idx, replace_prob in enumerate(config.projected_magnitude.replace_probs):
                trial_accuracies: list[float] = []
                trial_observed_fractions: list[float] = []
                for trial_idx in range(config.projected_magnitude.trials):
                    trial_seed = config.seed + checkpoint_index * 10000 + prob_idx * 100 + trial_idx + sum(target_layers) * 17
                    generator = build_generator(device, trial_seed)
                    accuracy, observed_fraction = evaluate_projected_partial_global_mean_replacement(
                        model=model,
                        loader=eval_loader,
                        device=device,
                        target_layers=target_layers,
                        replace_prob=float(replace_prob),
                        replacement_mode=config.projected_magnitude.mode,
                        global_mean=global_mean,
                        generator=generator,
                    )
                    trial_accuracies.append(accuracy)
                    trial_observed_fractions.append(observed_fraction)
                results.append(
                    {
                        "scope": scope,
                        "layer_index": layer_index,
                        "layer_label": layer_label,
                        "target_layers": format_layer_spec(target_layers, model.depth),
                        "replace_prob": float(replace_prob),
                        "mean_accuracy": float(np.mean(trial_accuracies)),
                        "std_accuracy": float(np.std(trial_accuracies)),
                        "trial_accuracies": trial_accuracies,
                        "mean_observed_replace_fraction": float(np.mean(trial_observed_fractions)),
                        "trial_observed_replace_fractions": trial_observed_fractions,
                    }
                )
    return build_projected_magnitude_payload(
        config=config,
        checkpoint_spec=checkpoint_spec,
        checkpoint_output_id=checkpoint_output_id,
        checkpoint=checkpoint,
        model=model,
        dataset_name=dataset_name,
        calibration_examples=len(calibration_ds),
        eval_examples=len(eval_ds),
        clean_accuracy=clean_accuracy,
        global_mean=global_mean,
        results=results,
    )


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv if argv is None else list(argv)
    config_path = resolve_config_path(argv)
    config = load_config(config_path)
    config.outdir.mkdir(parents=True, exist_ok=True)

    seed_everything(config.seed)
    device = resolve_device(config.device)
    checkpoint_output_ids = build_checkpoint_output_ids(config.checkpoints)

    all_results: list[dict[str, Any]] = []
    all_projected_results: list[dict[str, Any]] = []
    all_transplant_results: list[dict[str, Any]] = []
    for checkpoint_spec, checkpoint_output_id in zip(config.checkpoints, checkpoint_output_ids, strict=True):
        checkpoint_outdir = config.outdir / checkpoint_output_id
        if config.gate_flip.enabled:
            log(f"[gate-flip] running {checkpoint_spec.name} ({checkpoint_spec.path})")
            result = run_checkpoint(
                config=config,
                checkpoint_spec=checkpoint_spec,
                checkpoint_output_id=checkpoint_output_id,
                device=device,
            )
            all_results.append(result)
            save_json(checkpoint_outdir / "gate_flip_results.json", result)
        if config.projected_magnitude.enabled:
            log(f"[projected-magnitude] running {checkpoint_spec.name} ({checkpoint_spec.path})")
            projected_result = run_projected_magnitude_checkpoint(
                config=config,
                checkpoint_spec=checkpoint_spec,
                checkpoint_output_id=checkpoint_output_id,
                checkpoint_index=len(all_projected_results),
                device=device,
            )
            all_projected_results.append(projected_result)
            save_json(checkpoint_outdir / "projected_magnitude_results.json", projected_result)
        if config.transplant.enabled:
            log(f"[transplant] running {checkpoint_spec.name} ({checkpoint_spec.path})")
            transplant_result = run_transplant_checkpoint(
                config=config,
                checkpoint_spec=checkpoint_spec,
                checkpoint_output_id=checkpoint_output_id,
                checkpoint_index=len(all_transplant_results),
                device=device,
            )
            all_transplant_results.append(transplant_result)
            save_json(checkpoint_outdir / "transplant_results.json", transplant_result)

    combined_payload = {
        "config_path": str(config_path),
        "config": {
            **asdict(config),
            "outdir": str(config.outdir),
            "data_root": str(config.data_root) if config.data_root is not None else None,
            "checkpoints": [
                {
                    "path": str(spec.path),
                    "name": spec.name,
                    "alpha": spec.alpha,
                    "source_dir": str(spec.source_dir) if spec.source_dir is not None else None,
                    "seed_index": spec.seed_index,
                }
                for spec in config.checkpoints
            ],
        },
        "results": all_results,
    }
    if config.gate_flip.enabled:
        save_json(config.outdir / "gate_flip_all_checkpoints.json", combined_payload)
    if config.projected_magnitude.enabled:
        save_json(
            config.outdir / "projected_magnitude_all_checkpoints.json",
            {
                "config_path": str(config_path),
                "config": combined_payload["config"],
                "results": all_projected_results,
            },
        )
    if config.transplant.enabled:
        save_json(
            config.outdir / "transplant_all_checkpoints.json",
            {
                "config_path": str(config_path),
                "config": combined_payload["config"],
                "results": all_transplant_results,
            },
        )
    log(
        json.dumps(
            {
                "outdir": str(config.outdir),
                "num_gate_flip_checkpoints": len(all_results),
                "num_projected_magnitude_checkpoints": len(all_projected_results),
                "num_transplant_checkpoints": len(all_transplant_results),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
