from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet


SCRIPT_DIR = Path(__file__).resolve().parent
RESNET_DIR = SCRIPT_DIR.parent
ROOT_DIR = RESNET_DIR.parent
if str(RESNET_DIR) not in sys.path:
    sys.path.insert(0, str(RESNET_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gate_extraction import ResNetGateArtifacts, extract_resnet_gates


CONFIG_PATH = SCRIPT_DIR / "gate_flip_analysis.yaml"
PROJECTED_MAGNITUDE_MODES = {"global_mean", "gaussian"}


@dataclass
class CheckpointSpec:
    path: Path
    name: str
    source_dir: Path | None = None
    seed_index: int | None = None


@dataclass
class GateFlipConfig:
    enabled: bool
    flip_probs: list[float]
    flip_layers: str | list[str]
    trials: int


@dataclass
class ProjectedMagnitudeConfig:
    enabled: bool
    mode: str
    replace_probs: list[float]
    layers: str | list[str]
    scope: str
    trials: int
    calibration_split: str
    calibration_subset: int | None
    eval_split: str
    eval_subset: int | None


@dataclass
class TransplantConfig:
    enabled: bool
    scope: str
    layers: str | list[str]
    pairing: list[str]
    direction: list[str]
    eval_split: str
    eval_subset: int | None
    trials: int
    max_pairs: int | None
    seed: int | None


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
    gate_flip: GateFlipConfig
    projected_magnitude: ProjectedMagnitudeConfig
    transplant: TransplantConfig


@dataclass
class SiteState:
    activation: torch.Tensor
    routing: torch.Tensor
    magnitude: torch.Tensor
    reconstruction_magnitude: torch.Tensor


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def build_transforms(dataset: str) -> tuple[transforms.Compose, transforms.Compose, int]:
    dataset_name = dataset.lower()
    mean_std = {
        "mnist": ((0.1307,), (0.3081,)),
        "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    }
    if dataset_name not in mean_std:
        raise ValueError("Unsupported dataset. Expected one of: mnist, svhn, cifar10")

    mean, std = mean_std[dataset_name]
    train_ops: list[transforms.Transform] = []
    test_ops: list[transforms.Transform] = []
    if dataset_name == "mnist":
        train_ops.extend([transforms.Resize(32), transforms.RandomCrop(32, padding=4)])
        test_ops.append(transforms.Resize(32))
    else:
        train_ops.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    input_channels = 1 if dataset_name == "mnist" else 3
    return transforms.Compose(train_ops), transforms.Compose(test_ops), input_channels


def build_datasets(config: dict[str, Any]) -> tuple[Dataset, Dataset, int]:
    dataset_name = str(config["dataset"]).lower()
    train_tf, test_tf, input_channels = build_transforms(dataset_name)
    root = str(config["data_root"])
    if dataset_name == "mnist":
        train_ds = datasets.MNIST(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=root, train=False, transform=test_tf, download=True)
    elif dataset_name == "svhn":
        train_ds = datasets.SVHN(root=root, split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=root, split="test", transform=test_tf, download=True)
    else:
        train_ds = datasets.CIFAR10(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.CIFAR10(root=root, train=False, transform=test_tf, download=True)
    return train_ds, test_ds, input_channels


def build_activation(name: str) -> nn.Module:
    activation_name = name.lower()
    if activation_name == "relu":
        return nn.ReLU(inplace=True)
    if activation_name == "gelu":
        return nn.GELU()
    if activation_name == "silu":
        return nn.SiLU(inplace=True)
    if activation_name == "tanh":
        return nn.Tanh()
    raise ValueError("Unsupported activation. Expected one of: relu, gelu, silu, tanh")


def build_resnet(config: dict[str, Any], input_channels: int, num_classes: int) -> nn.Module:
    arch = str(config.get("architecture", "resnet18")).lower()
    pretrained = bool(config.get("pretrained", False))
    activation_name = str(config.get("activation", "relu")).lower()

    if arch == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights, num_classes=num_classes)
    elif arch == "resnet34":
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        model = resnet34(weights=weights, num_classes=num_classes)
    elif arch == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights, num_classes=num_classes)
    else:
        raise ValueError("Unsupported architecture. Expected one of: resnet18, resnet34, resnet50")

    model.conv1 = nn.Conv2d(
        input_channels,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.relu = build_activation(activation_name)

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block in layer:
            block.relu = build_activation(activation_name)

    if pretrained:
        nn.init.normal_(model.conv1.weight, mean=0.0, std=0.02)
        nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(model.fc.bias)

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
        return CheckpointSpec(path=path, name=name)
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
                expanded.append(
                    CheckpointSpec(
                        path=pt_path,
                        name=f"{spec.name}_{pt_path.stem}",
                        source_dir=spec.path,
                        seed_index=parse_seed_index(pt_path),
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

    model_family = str(payload.get("model_family", "resnet")).strip().lower()
    if model_family != "resnet":
        raise ValueError("Only model_family='resnet' is supported in this runner")

    gate_flip_raw = payload.get("gate_flip", {})
    projected_raw = payload.get("projected_magnitude", {"enabled": False})
    transplant_raw = payload.get("transplant", {"enabled": False})
    if not isinstance(gate_flip_raw, Mapping):
        raise ValueError("analysis config 'gate_flip' must be a mapping")
    if not isinstance(projected_raw, Mapping):
        raise ValueError("analysis config 'projected_magnitude' must be a mapping")
    if not isinstance(transplant_raw, Mapping):
        raise ValueError("analysis config 'transplant' must be a mapping")

    eval_split = str(payload.get("eval_split", "test")).strip().lower()
    if eval_split not in {"train", "test"}:
        raise ValueError("eval_split must be 'train' or 'test'")

    projected_scope = str(projected_raw.get("scope", "both")).strip().lower()
    transplant_scope = str(transplant_raw.get("scope", "both")).strip().lower()
    if projected_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("projected_magnitude.scope must be one of: single_layer, all_layers, both")
    if transplant_scope not in {"single_layer", "all_layers", "both"}:
        raise ValueError("transplant.scope must be one of: single_layer, all_layers, both")
    projected_mode = str(projected_raw.get("mode", "global_mean")).strip().lower()
    if projected_mode not in PROJECTED_MAGNITUDE_MODES:
        raise ValueError(
            "projected_magnitude.mode must be one of: " + ", ".join(sorted(PROJECTED_MAGNITUDE_MODES))
        )

    return AnalysisConfig(
        model_family=model_family,
        checkpoints=expand_checkpoint_specs(checkpoints),
        outdir=resolve_path(config_dir, payload["outdir"]),
        dataset=str(payload["dataset"]).strip().lower() if payload.get("dataset") is not None else None,
        data_root=resolve_path(config_dir, payload["data_root"]) if payload.get("data_root") is not None else None,
        batch_size=int(payload.get("batch_size", 256)),
        num_workers=int(payload.get("num_workers", 4)),
        device=str(payload.get("device", "cuda")),
        seed=int(payload.get("seed", 42)),
        eval_split=eval_split,
        train_subset=int(payload["train_subset"]) if payload.get("train_subset") is not None else None,
        test_subset=int(payload["test_subset"]) if payload.get("test_subset") is not None else None,
        stratified_subsets=bool(payload.get("stratified_subsets", True)),
        gate_flip=GateFlipConfig(
            enabled=bool(gate_flip_raw.get("enabled", True)),
            flip_probs=[float(value) for value in gate_flip_raw.get("flip_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2])],
            flip_layers=gate_flip_raw.get("flip_layers", "all"),
            trials=int(gate_flip_raw.get("trials", 5)),
        ),
        projected_magnitude=ProjectedMagnitudeConfig(
            enabled=bool(projected_raw.get("enabled", False)),
            mode=projected_mode,
            replace_probs=[float(value) for value in projected_raw.get("replace_probs", [0.0, 0.01, 0.02, 0.05, 0.1, 0.2])],
            layers=projected_raw.get("layers", "all"),
            scope=projected_scope,
            trials=int(projected_raw.get("trials", 5)),
            calibration_split=str(projected_raw.get("calibration_split", "train")).strip().lower(),
            calibration_subset=int(projected_raw["calibration_subset"]) if projected_raw.get("calibration_subset") is not None else None,
            eval_split=str(projected_raw.get("eval_split", "test")).strip().lower(),
            eval_subset=int(projected_raw["eval_subset"]) if projected_raw.get("eval_subset") is not None else None,
        ),
        transplant=TransplantConfig(
            enabled=bool(transplant_raw.get("enabled", False)),
            scope=transplant_scope,
            layers=transplant_raw.get("layers", "all"),
            pairing=[str(value).strip().lower() for value in transplant_raw.get("pairing", ["same_class", "different_class"])],
            direction=[str(value).strip().lower() for value in transplant_raw.get("direction", ["sign_from_recipient_mag_from_donor", "sign_from_donor_mag_from_recipient"])],
            eval_split=str(transplant_raw.get("eval_split", "test")).strip().lower(),
            eval_subset=int(transplant_raw["eval_subset"]) if transplant_raw.get("eval_subset") is not None else None,
            trials=int(transplant_raw.get("trials", 3)),
            max_pairs=int(transplant_raw["max_pairs"]) if transplant_raw.get("max_pairs") is not None else None,
            seed=int(transplant_raw["seed"]) if transplant_raw.get("seed") is not None else None,
        ),
    )


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_targets(dataset: Dataset) -> list[int] | None:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = getattr(dataset, "labels", None)
    if targets is None:
        return None
    if isinstance(targets, torch.Tensor):
        return [int(value) for value in targets.tolist()]
    return [int(value) for value in targets]


def choose_random_indices(size: int, subset_size: int | None, seed: int) -> list[int]:
    indices = list(range(size))
    if subset_size is None or subset_size >= size:
        return indices
    rng = random.Random(seed)
    return sorted(rng.sample(indices, subset_size))


def choose_subset_indices(dataset: Dataset, subset_size: int | None, seed: int, stratified: bool) -> list[int]:
    size = len(dataset)
    if subset_size is None or subset_size >= size:
        return list(range(size))
    targets = get_targets(dataset)
    if not stratified or targets is None:
        return choose_random_indices(size, subset_size, seed)
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset_size, random_state=seed)
        indices = np.arange(size)
        subset_indices, _ = next(splitter.split(indices, np.array(targets)))
        return sorted(int(indices[idx]) for idx in subset_indices)
    except ValueError:
        return choose_random_indices(size, subset_size, seed)


def build_dataset_from_checkpoint(
    checkpoint: Mapping[str, Any],
    analysis_config: AnalysisConfig,
) -> tuple[Dataset, Dataset]:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("Checkpoint is missing a config mapping")

    dataset_name = analysis_config.dataset or str(checkpoint_config["dataset"]).strip().lower()
    data_root = str(analysis_config.data_root) if analysis_config.data_root is not None else str(checkpoint_config["data_root"])
    config = {
        "dataset": dataset_name,
        "data_root": data_root,
    }
    train_ds, test_ds, _ = build_datasets(config)
    return train_ds, test_ds


def make_loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


def build_analysis_datasets(
    checkpoint: Mapping[str, Any],
    config: AnalysisConfig,
) -> tuple[Dataset, Dataset]:
    train_ds, test_ds = build_dataset_from_checkpoint(checkpoint, config)
    train_indices = choose_subset_indices(train_ds, config.train_subset, config.seed + 11, config.stratified_subsets)
    test_indices = choose_subset_indices(test_ds, config.test_subset, config.seed + 17, config.stratified_subsets)
    return Subset(train_ds, train_indices), Subset(test_ds, test_indices)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict in {path}")
    return checkpoint


def build_model_from_checkpoint(checkpoint: Mapping[str, Any], device: torch.device) -> torch.nn.Module:
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint config is missing or invalid")
    input_channels = int(checkpoint.get("input_channels", config.get("input_channels", 3)))
    num_classes = int(checkpoint.get("num_classes", config.get("num_classes", 10)))
    model = build_resnet(dict(config), input_channels=input_channels, num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def resolve_model_activation_name(model: torch.nn.Module) -> str:
    activation_module = getattr(model, "relu", None)
    if isinstance(activation_module, torch.nn.ReLU):
        return "relu"
    if isinstance(activation_module, torch.nn.GELU):
        return "gelu"
    if isinstance(activation_module, torch.nn.SiLU):
        return "silu"
    if isinstance(activation_module, torch.nn.Tanh):
        return "tanh"
    raise ValueError(f"Unsupported ResNet activation module: {type(activation_module).__name__}")


def extract_site_states(artifacts: ResNetGateArtifacts, activation_name: str) -> dict[str, SiteState]:
    if activation_name == "relu":
        stem_routing = (artifacts.stem_preactivation > 0).to(dtype=artifacts.stem_activation.dtype)
        stem_reconstruction_magnitude = artifacts.stem_magnitude
    else:
        stem_routing = artifacts.stem_sign.to(dtype=artifacts.stem_activation.dtype)
        stem_reconstruction_magnitude = artifacts.stem_magnitude

    states: dict[str, SiteState] = {
        "stem": SiteState(
            activation=artifacts.stem_activation,
            routing=stem_routing,
            magnitude=artifacts.stem_magnitude,
            reconstruction_magnitude=stem_reconstruction_magnitude,
        )
    }
    for block in artifacts.blocks:
        states[f"{block.block_name}.branch"] = SiteState(
            activation=block.branch_activation,
            routing=(
                (block.branch_preactivation > 0).to(dtype=block.branch_activation.dtype)
                if activation_name == "relu"
                else block.branch_sign.to(dtype=block.branch_activation.dtype)
            ),
            magnitude=block.branch_magnitude,
            reconstruction_magnitude=block.branch_magnitude,
        )
        if activation_name == "relu":
            output_routing = (block.residual_sum > 0).to(dtype=block.output_activation.dtype)
            output_reconstruction_magnitude = block.output_magnitude
        else:
            output_routing = block.output_sign.to(dtype=block.output_activation.dtype)
            output_reconstruction_magnitude = block.output_magnitude
        states[f"{block.block_name}.output"] = SiteState(
            activation=block.output_activation,
            routing=output_routing,
            magnitude=block.output_magnitude,
            reconstruction_magnitude=output_reconstruction_magnitude,
        )
    return states


def normalize_layer_tokens(raw: str | list[str]) -> list[str]:
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [token.strip() for token in str(raw).split(",") if token.strip()]


def resolve_target_sites(all_sites: Sequence[str], raw_layers: str | list[str]) -> list[str]:
    eligible_sites = [site for site in all_sites if site == "stem" or site.endswith(".branch") or site.endswith(".output")]
    if isinstance(raw_layers, str) and raw_layers.strip().lower() == "all":
        return eligible_sites

    requested = normalize_layer_tokens(raw_layers)
    available = set(eligible_sites)
    resolved: list[str] = []
    for token in requested:
        token_lower = token.lower()
        if token_lower == "all":
            return eligible_sites
        if token in available:
            resolved.append(token)
            continue
        branch_name = f"{token}.branch"
        if branch_name in available:
            resolved.append(branch_name)
        output_name = f"{token}.output"
        if output_name in available:
            resolved.append(output_name)
    deduped: list[str] = []
    seen: set[str] = set()
    for site in resolved:
        if site not in seen:
            deduped.append(site)
            seen.add(site)
    if not deduped:
        raise ValueError(f"None of the requested layers matched available sites: {requested}")
    return deduped


def resolve_scope_groups(target_sites: Sequence[str], scope: str) -> list[tuple[str, list[str]]]:
    if scope == "single_layer":
        return [(site, [site]) for site in target_sites]
    if scope == "all_layers":
        return [("all_layers", list(target_sites))]
    if scope == "both":
        return [(site, [site]) for site in target_sites] + [("all_layers", list(target_sites))]
    raise ValueError(f"Unsupported scope: {scope}")


def build_generator(device: torch.device, seed: int) -> torch.Generator:
    if device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def bernoulli_mask_like(reference: torch.Tensor, prob: float, generator: torch.Generator) -> torch.Tensor:
    if prob <= 0.0:
        return torch.zeros(reference.shape, dtype=torch.bool, device=reference.device)
    if prob >= 1.0:
        return torch.ones(reference.shape, dtype=torch.bool, device=reference.device)
    return torch.rand(reference.shape, device=reference.device, generator=generator) < prob


def compute_global_mean_magnitudes(
    model: torch.nn.Module,
    loader: DataLoader,
    target_sites: Sequence[str],
    device: torch.device,
) -> float:
    activation_name = resolve_model_activation_name(model)
    total_sum = 0.0
    total_count = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            artifacts = extract_resnet_gates(model, x)
            states = extract_site_states(artifacts, activation_name)

            for site in target_sites:
                batch_sum = states[site].magnitude.sum()
                total_sum += float(batch_sum.item())
                total_count += int(states[site].magnitude.numel())

    if total_count == 0:
        raise ValueError("Calibration loader is empty")

    return total_sum / float(total_count)


def collect_dataset_examples(dataset: Dataset, indices: Sequence[int]) -> list[tuple[torch.Tensor, int]]:
    examples: list[tuple[torch.Tensor, int]] = []
    for idx in indices:
        x, y = dataset[idx]
        examples.append((x, int(y)))
    return examples


def choose_pair_indices(
    labels: Sequence[int],
    pairing: str,
    max_pairs: int | None,
    seed: int,
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    indices_by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        indices_by_class.setdefault(label, []).append(idx)

    all_indices = list(range(len(labels)))
    pairs: list[tuple[int, int]] = []
    for recipient_idx, recipient_label in enumerate(labels):
        if pairing == "same_class":
            donors = [idx for idx in indices_by_class.get(recipient_label, []) if idx != recipient_idx]
        elif pairing == "different_class":
            donors = [idx for idx in all_indices if labels[idx] != recipient_label]
        else:
            raise ValueError(f"Unsupported pairing: {pairing}")
        if not donors:
            continue
        pairs.append((recipient_idx, rng.choice(donors)))

    rng.shuffle(pairs)
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    return pairs


def build_site_state(
    *,
    activation: torch.Tensor,
    activation_name: str,
    preactivation: torch.Tensor | None = None,
) -> SiteState:
    if activation_name == "relu":
        if preactivation is None:
            raise ValueError("ReLU site state reconstruction requires the preactivation tensor")
        routing = (preactivation > 0).to(dtype=activation.dtype)
        magnitude = preactivation.abs()
        reconstruction_magnitude = magnitude
    else:
        routing = torch.where(activation > 0, torch.ones_like(activation), -torch.ones_like(activation))
        magnitude = activation.abs()
        reconstruction_magnitude = magnitude
    return SiteState(
        activation=activation,
        routing=routing,
        magnitude=magnitude,
        reconstruction_magnitude=reconstruction_magnitude,
    )


def compose_with_routing(routing: torch.Tensor, magnitude: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    return routing.to(dtype=dtype) * magnitude.to(dtype=dtype)


def build_gate_flip_masks(
    clean_states: Mapping[str, SiteState],
    sites: Sequence[str],
    prob: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    return {site: bernoulli_mask_like(clean_states[site].routing, prob, generator) for site in sites}


def build_projected_magnitude_specs(
    clean_states: Mapping[str, SiteState],
    sites: Sequence[str],
    prob: float,
    generator: torch.Generator,
    replacement_mode: str,
    global_mean: float | None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    masks: dict[str, torch.Tensor] = {}
    replacement_values: dict[str, torch.Tensor] = {}
    for site in sites:
        reference = clean_states[site].magnitude
        masks[site] = bernoulli_mask_like(reference, prob, generator)
        if replacement_mode == "global_mean":
            if global_mean is None:
                raise ValueError("global_mean replacement mode requires a calibration scalar")
            replacement_values[site] = torch.full_like(reference, float(global_mean))
        elif replacement_mode == "gaussian":
            replacement_values[site] = torch.randn(
                reference.shape,
                generator=generator,
                device=reference.device,
                dtype=reference.dtype,
            ).abs()
        else:
            raise ValueError(f"Unsupported projected magnitude mode: {replacement_mode}")
    return masks, replacement_values


def apply_gate_flip_site(
    fresh_state: SiteState,
    site_key: str,
    target_sites: set[str],
    flip_masks: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    if site_key not in target_sites:
        return fresh_state.activation
    mask = flip_masks[site_key]
    if torch.all((fresh_state.routing == 0) | (fresh_state.routing == 1)):
        routing = torch.where(mask, 1.0 - fresh_state.routing, fresh_state.routing)
    else:
        routing = torch.where(mask, -fresh_state.routing, fresh_state.routing)
    return compose_with_routing(routing, fresh_state.reconstruction_magnitude, dtype=fresh_state.activation.dtype)


def apply_projected_magnitude_site(
    fresh_state: SiteState,
    clean_state: SiteState,
    site_key: str,
    target_sites: set[str],
    projection_active: bool,
    replacement_masks: Mapping[str, torch.Tensor],
    replacement_values: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, bool]:
    base_magnitude = fresh_state.reconstruction_magnitude
    if site_key in target_sites:
        projection_active = True
        intervened = torch.where(
            replacement_masks[site_key],
            replacement_values[site_key].to(device=base_magnitude.device, dtype=base_magnitude.dtype),
            base_magnitude,
        )
        return compose_with_routing(clean_state.routing, intervened, dtype=fresh_state.activation.dtype), projection_active
    if projection_active:
        return compose_with_routing(clean_state.routing, base_magnitude, dtype=fresh_state.activation.dtype), projection_active
    return fresh_state.activation, projection_active


def apply_transplant_site(
    recipient_state: SiteState,
    donor_state: SiteState,
    site_key: str,
    target_sites: set[str],
    direction: str,
) -> torch.Tensor:
    if site_key not in target_sites:
        return recipient_state.activation
    if direction == "sign_from_recipient_mag_from_donor":
        return compose_with_routing(
            recipient_state.routing,
            donor_state.magnitude,
            dtype=recipient_state.activation.dtype,
        )
    if direction == "sign_from_donor_mag_from_recipient":
        return compose_with_routing(
            donor_state.routing,
            recipient_state.magnitude,
            dtype=recipient_state.activation.dtype,
        )
    raise ValueError(f"Unsupported transplant direction: {direction}")


def forward_basic_block_gate_flip(
    block: BasicBlock,
    current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    target_sites: set[str],
    flip_masks: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    out = block.conv1(current)
    out = block.bn1(out)
    branch_preact = out
    out = block.relu(out)
    branch_state = build_site_state(activation=out, activation_name=activation_name, preactivation=branch_preact)
    out = apply_gate_flip_site(branch_state, f"{block_name}.branch", target_sites, flip_masks)

    out = block.conv2(out)
    out = block.bn2(out)
    identity = current if block.downsample is None else block.downsample(current)
    residual_sum = out + identity
    out = block.relu(residual_sum)
    output_state = build_site_state(activation=out, activation_name=activation_name, preactivation=residual_sum)
    return apply_gate_flip_site(output_state, f"{block_name}.output", target_sites, flip_masks)


def forward_bottleneck_gate_flip(
    block: Bottleneck,
    current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    target_sites: set[str],
    flip_masks: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    out = block.conv1(current)
    out = block.bn1(out)
    out = block.relu(out)
    out = block.conv2(out)
    out = block.bn2(out)
    branch_preact = out
    out = block.relu(out)
    branch_state = build_site_state(activation=out, activation_name=activation_name, preactivation=branch_preact)
    out = apply_gate_flip_site(branch_state, f"{block_name}.branch", target_sites, flip_masks)

    out = block.conv3(out)
    out = block.bn3(out)
    identity = current if block.downsample is None else block.downsample(current)
    residual_sum = out + identity
    out = block.relu(residual_sum)
    output_state = build_site_state(activation=out, activation_name=activation_name, preactivation=residual_sum)
    return apply_gate_flip_site(output_state, f"{block_name}.output", target_sites, flip_masks)


def forward_resnet_with_gate_flip(
    model: ResNet,
    x: torch.Tensor,
    *,
    activation_name: str,
    target_sites: set[str],
    flip_masks: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    current = model.conv1(x)
    current = model.bn1(current)
    stem_preact = current
    current = model.relu(current)
    stem_state = build_site_state(activation=current, activation_name=activation_name, preactivation=stem_preact)
    current = apply_gate_flip_site(stem_state, "stem", target_sites, flip_masks)
    current = model.maxpool(current)

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            block_name = f"{layer_name}.{block_index}"
            if isinstance(block, BasicBlock):
                current = forward_basic_block_gate_flip(
                    block,
                    current,
                    activation_name=activation_name,
                    block_name=block_name,
                    target_sites=target_sites,
                    flip_masks=flip_masks,
                )
            elif isinstance(block, Bottleneck):
                current = forward_bottleneck_gate_flip(
                    block,
                    current,
                    activation_name=activation_name,
                    block_name=block_name,
                    target_sites=target_sites,
                    flip_masks=flip_masks,
                )
            else:
                raise TypeError(f"Unsupported block type: {type(block).__name__}")

    current = model.avgpool(current)
    current = torch.flatten(current, 1)
    return model.fc(current)


def forward_basic_block_projected(
    block: BasicBlock,
    current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    clean_states: Mapping[str, SiteState],
    target_sites: set[str],
    projection_active: bool,
    replacement_masks: Mapping[str, torch.Tensor],
    replacement_values: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, bool]:
    out = block.conv1(current)
    out = block.bn1(out)
    branch_preact = out
    out = block.relu(out)
    branch_state = build_site_state(activation=out, activation_name=activation_name, preactivation=branch_preact)
    out, projection_active = apply_projected_magnitude_site(
        branch_state,
        clean_states[f"{block_name}.branch"],
        f"{block_name}.branch",
        target_sites,
        projection_active,
        replacement_masks,
        replacement_values,
    )

    out = block.conv2(out)
    out = block.bn2(out)
    identity = current if block.downsample is None else block.downsample(current)
    residual_sum = out + identity
    out = block.relu(residual_sum)
    output_state = build_site_state(activation=out, activation_name=activation_name, preactivation=residual_sum)
    return (
        *apply_projected_magnitude_site(
            output_state,
            clean_states[f"{block_name}.output"],
            f"{block_name}.output",
            target_sites,
            projection_active,
            replacement_masks,
            replacement_values,
        ),
    )


def forward_bottleneck_projected(
    block: Bottleneck,
    current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    clean_states: Mapping[str, SiteState],
    target_sites: set[str],
    projection_active: bool,
    replacement_masks: Mapping[str, torch.Tensor],
    replacement_values: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, bool]:
    out = block.conv1(current)
    out = block.bn1(out)
    out = block.relu(out)
    out = block.conv2(out)
    out = block.bn2(out)
    branch_preact = out
    out = block.relu(out)
    branch_state = build_site_state(activation=out, activation_name=activation_name, preactivation=branch_preact)
    out, projection_active = apply_projected_magnitude_site(
        branch_state,
        clean_states[f"{block_name}.branch"],
        f"{block_name}.branch",
        target_sites,
        projection_active,
        replacement_masks,
        replacement_values,
    )

    out = block.conv3(out)
    out = block.bn3(out)
    identity = current if block.downsample is None else block.downsample(current)
    residual_sum = out + identity
    out = block.relu(residual_sum)
    output_state = build_site_state(activation=out, activation_name=activation_name, preactivation=residual_sum)
    return (
        *apply_projected_magnitude_site(
            output_state,
            clean_states[f"{block_name}.output"],
            f"{block_name}.output",
            target_sites,
            projection_active,
            replacement_masks,
            replacement_values,
        ),
    )


def forward_resnet_with_projected_magnitude(
    model: ResNet,
    x: torch.Tensor,
    *,
    activation_name: str,
    clean_states: Mapping[str, SiteState],
    target_sites: set[str],
    replacement_masks: Mapping[str, torch.Tensor],
    replacement_values: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    current = model.conv1(x)
    current = model.bn1(current)
    stem_preact = current
    current = model.relu(current)
    stem_state = build_site_state(activation=current, activation_name=activation_name, preactivation=stem_preact)
    projection_active = False
    current, projection_active = apply_projected_magnitude_site(
        stem_state,
        clean_states["stem"],
        "stem",
        target_sites,
        projection_active,
        replacement_masks,
        replacement_values,
    )
    current = model.maxpool(current)

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            block_name = f"{layer_name}.{block_index}"
            if isinstance(block, BasicBlock):
                current, projection_active = forward_basic_block_projected(
                    block,
                    current,
                    activation_name=activation_name,
                    block_name=block_name,
                    clean_states=clean_states,
                    target_sites=target_sites,
                    projection_active=projection_active,
                    replacement_masks=replacement_masks,
                    replacement_values=replacement_values,
                )
            elif isinstance(block, Bottleneck):
                current, projection_active = forward_bottleneck_projected(
                    block,
                    current,
                    activation_name=activation_name,
                    block_name=block_name,
                    clean_states=clean_states,
                    target_sites=target_sites,
                    projection_active=projection_active,
                    replacement_masks=replacement_masks,
                    replacement_values=replacement_values,
                )
            else:
                raise TypeError(f"Unsupported block type: {type(block).__name__}")

    current = model.avgpool(current)
    current = torch.flatten(current, 1)
    return model.fc(current)


def forward_basic_block_transplant(
    recipient_block: BasicBlock,
    donor_block: BasicBlock,
    recipient_current: torch.Tensor,
    donor_current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    target_sites: set[str],
    direction: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_r = recipient_block.conv1(recipient_current)
    out_r = recipient_block.bn1(out_r)
    branch_preact_r = out_r
    out_r = recipient_block.relu(out_r)
    branch_state_r = build_site_state(activation=out_r, activation_name=activation_name, preactivation=branch_preact_r)

    out_d = donor_block.conv1(donor_current)
    out_d = donor_block.bn1(out_d)
    branch_preact_d = out_d
    out_d = donor_block.relu(out_d)
    branch_state_d = build_site_state(activation=out_d, activation_name=activation_name, preactivation=branch_preact_d)
    out_r = apply_transplant_site(branch_state_r, branch_state_d, f"{block_name}.branch", target_sites, direction)

    out_r = recipient_block.conv2(out_r)
    out_r = recipient_block.bn2(out_r)
    identity_r = recipient_current if recipient_block.downsample is None else recipient_block.downsample(recipient_current)
    residual_sum_r = out_r + identity_r
    out_r = recipient_block.relu(residual_sum_r)
    output_state_r = build_site_state(activation=out_r, activation_name=activation_name, preactivation=residual_sum_r)

    out_d = donor_block.conv2(out_d)
    out_d = donor_block.bn2(out_d)
    identity_d = donor_current if donor_block.downsample is None else donor_block.downsample(donor_current)
    residual_sum_d = out_d + identity_d
    out_d = donor_block.relu(residual_sum_d)
    output_state_d = build_site_state(activation=out_d, activation_name=activation_name, preactivation=residual_sum_d)
    out_r = apply_transplant_site(output_state_r, output_state_d, f"{block_name}.output", target_sites, direction)
    return out_r, out_d


def forward_bottleneck_transplant(
    recipient_block: Bottleneck,
    donor_block: Bottleneck,
    recipient_current: torch.Tensor,
    donor_current: torch.Tensor,
    *,
    activation_name: str,
    block_name: str,
    target_sites: set[str],
    direction: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_r = recipient_block.conv1(recipient_current)
    out_r = recipient_block.bn1(out_r)
    out_r = recipient_block.relu(out_r)
    out_r = recipient_block.conv2(out_r)
    out_r = recipient_block.bn2(out_r)
    branch_preact_r = out_r
    out_r = recipient_block.relu(out_r)
    branch_state_r = build_site_state(activation=out_r, activation_name=activation_name, preactivation=branch_preact_r)

    out_d = donor_block.conv1(donor_current)
    out_d = donor_block.bn1(out_d)
    out_d = donor_block.relu(out_d)
    out_d = donor_block.conv2(out_d)
    out_d = donor_block.bn2(out_d)
    branch_preact_d = out_d
    out_d = donor_block.relu(out_d)
    branch_state_d = build_site_state(activation=out_d, activation_name=activation_name, preactivation=branch_preact_d)
    out_r = apply_transplant_site(branch_state_r, branch_state_d, f"{block_name}.branch", target_sites, direction)

    out_r = recipient_block.conv3(out_r)
    out_r = recipient_block.bn3(out_r)
    identity_r = recipient_current if recipient_block.downsample is None else recipient_block.downsample(recipient_current)
    residual_sum_r = out_r + identity_r
    out_r = recipient_block.relu(residual_sum_r)
    output_state_r = build_site_state(activation=out_r, activation_name=activation_name, preactivation=residual_sum_r)

    out_d = donor_block.conv3(out_d)
    out_d = donor_block.bn3(out_d)
    identity_d = donor_current if donor_block.downsample is None else donor_block.downsample(donor_current)
    residual_sum_d = out_d + identity_d
    out_d = donor_block.relu(residual_sum_d)
    output_state_d = build_site_state(activation=out_d, activation_name=activation_name, preactivation=residual_sum_d)
    out_r = apply_transplant_site(output_state_r, output_state_d, f"{block_name}.output", target_sites, direction)
    return out_r, out_d


def forward_resnet_with_transplant(
    model: ResNet,
    recipient_x: torch.Tensor,
    donor_x: torch.Tensor,
    *,
    activation_name: str,
    target_sites: set[str],
    direction: str,
) -> torch.Tensor:
    current_r = model.conv1(recipient_x)
    current_r = model.bn1(current_r)
    stem_preact_r = current_r
    current_r = model.relu(current_r)
    stem_state_r = build_site_state(activation=current_r, activation_name=activation_name, preactivation=stem_preact_r)

    current_d = model.conv1(donor_x)
    current_d = model.bn1(current_d)
    stem_preact_d = current_d
    current_d = model.relu(current_d)
    stem_state_d = build_site_state(activation=current_d, activation_name=activation_name, preactivation=stem_preact_d)
    current_r = apply_transplant_site(stem_state_r, stem_state_d, "stem", target_sites, direction)
    current_r = model.maxpool(current_r)
    current_d = model.maxpool(current_d)

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            block_name = f"{layer_name}.{block_index}"
            if isinstance(block, BasicBlock):
                current_r, current_d = forward_basic_block_transplant(
                    block,
                    block,
                    current_r,
                    current_d,
                    activation_name=activation_name,
                    block_name=block_name,
                    target_sites=target_sites,
                    direction=direction,
                )
            elif isinstance(block, Bottleneck):
                current_r, current_d = forward_bottleneck_transplant(
                    block,
                    block,
                    current_r,
                    current_d,
                    activation_name=activation_name,
                    block_name=block_name,
                    target_sites=target_sites,
                    direction=direction,
                )
            else:
                raise TypeError(f"Unsupported block type: {type(block).__name__}")

    current_r = model.avgpool(current_r)
    current_r = torch.flatten(current_r, 1)
    return model.fc(current_r)


def evaluate_gate_flip(
    model: torch.nn.Module,
    loader: DataLoader,
    target_sites: Sequence[str],
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    device: torch.device,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    activation_name = resolve_model_activation_name(model)
    target_site_set = set(target_sites)
    with torch.no_grad():
        for prob_index, flip_prob in enumerate(config.gate_flip.flip_probs):
            for trial_idx in range(config.gate_flip.trials):
                generator = build_generator(device, config.seed + prob_index * 1000 + trial_idx)
                correct = 0
                total = 0
                for x, y in loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    artifacts = extract_resnet_gates(model, x)
                    clean_states = extract_site_states(artifacts, activation_name)
                    flip_masks = build_gate_flip_masks(clean_states, target_sites, flip_prob, generator)
                    logits = forward_resnet_with_gate_flip(
                        model,
                        x,
                        activation_name=activation_name,
                        target_sites=target_site_set,
                        flip_masks=flip_masks,
                    )
                    correct += int((logits.argmax(dim=1) == y).sum().item())
                    total += y.size(0)

                results.append(
                    {
                        "flip_prob": flip_prob,
                        "trial": trial_idx,
                        "accuracy": correct / max(total, 1),
                        "num_correct": correct,
                        "num_examples": total,
                        "sites": list(target_sites),
                    }
                )
    return {
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_name": checkpoint_spec.name,
        "seed_index": checkpoint_spec.seed_index,
        "gate_extractor": str((RESNET_DIR / "gate_extraction.py").resolve()),
        "site_semantics": "stem plus internal branch and block output interventions with propagating forward dynamics",
        "results": results,
    }


def evaluate_projected_magnitude(
    model: torch.nn.Module,
    calibration_loader: DataLoader,
    eval_loader: DataLoader,
    target_sites: Sequence[str],
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    device: torch.device,
) -> dict[str, Any]:
    activation_name = resolve_model_activation_name(model)
    global_mean: float | None = None
    if config.projected_magnitude.mode == "global_mean":
        global_mean = compute_global_mean_magnitudes(model, calibration_loader, target_sites, device)
    grouped_sites = resolve_scope_groups(target_sites, config.projected_magnitude.scope)
    results: list[dict[str, Any]] = []

    with torch.no_grad():
        for scope_label, scope_sites in grouped_sites:
            for prob_index, replace_prob in enumerate(config.projected_magnitude.replace_probs):
                for trial_idx in range(config.projected_magnitude.trials):
                    generator = build_generator(device, config.seed + 5000 + prob_index * 1000 + trial_idx + len(scope_sites) * 13)
                    correct = 0
                    total = 0
                    for x, y in eval_loader:
                        x = x.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)

                        artifacts = extract_resnet_gates(model, x)
                        clean_states = extract_site_states(artifacts, activation_name)
                        replacement_masks, replacement_values = build_projected_magnitude_specs(
                            clean_states=clean_states,
                            sites=scope_sites,
                            prob=replace_prob,
                            generator=generator,
                            replacement_mode=config.projected_magnitude.mode,
                            global_mean=global_mean,
                        )
                        logits = forward_resnet_with_projected_magnitude(
                            model,
                            x,
                            activation_name=activation_name,
                            clean_states=clean_states,
                            target_sites=set(scope_sites),
                            replacement_masks=replacement_masks,
                            replacement_values=replacement_values,
                        )
                        correct += int((logits.argmax(dim=1) == y).sum().item())
                        total += y.size(0)

                    results.append(
                        {
                            "scope": scope_label,
                            "replace_prob": replace_prob,
                            "trial": trial_idx,
                            "accuracy": correct / max(total, 1),
                            "num_correct": correct,
                            "num_examples": total,
                            "sites": list(scope_sites),
                        }
                    )
    return {
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_name": checkpoint_spec.name,
        "seed_index": checkpoint_spec.seed_index,
        "gate_extractor": str((RESNET_DIR / "gate_extraction.py").resolve()),
        "site_semantics": "stem plus internal branch and block output interventions with downstream clean-routing projection",
        "projected_magnitude_mode": config.projected_magnitude.mode,
        "magnitude_reference": (
            "global_scalar_activation_magnitude"
            if config.projected_magnitude.mode == "global_mean"
            else "abs_unit_gaussian"
        ),
        "global_mean_magnitude": global_mean,
        "results": results,
    }


def evaluate_transplant(
    model: torch.nn.Module,
    dataset: Dataset,
    target_sites: Sequence[str],
    config: AnalysisConfig,
    checkpoint_spec: CheckpointSpec,
    device: torch.device,
) -> dict[str, Any]:
    eval_indices = choose_subset_indices(
        dataset,
        config.transplant.eval_subset,
        (config.transplant.seed or config.seed) + 37,
        config.stratified_subsets,
    )
    examples = collect_dataset_examples(dataset, eval_indices)
    labels = [label for _, label in examples]
    grouped_sites = resolve_scope_groups(target_sites, config.transplant.scope)
    results: list[dict[str, Any]] = []
    activation_name = resolve_model_activation_name(model)

    with torch.no_grad():
        for pairing in config.transplant.pairing:
            for trial_idx in range(config.transplant.trials):
                pairs = choose_pair_indices(
                    labels=labels,
                    pairing=pairing,
                    max_pairs=config.transplant.max_pairs,
                    seed=(config.transplant.seed or config.seed) + trial_idx * 1000 + len(pairing),
                )
                for direction in config.transplant.direction:
                    for scope_label, scope_sites in grouped_sites:
                        correct = 0
                        total = 0
                        for recipient_idx, donor_idx in pairs:
                            recipient_x, recipient_y = examples[recipient_idx]
                            donor_x, _ = examples[donor_idx]
                            recipient_x = recipient_x.unsqueeze(0).to(device)
                            donor_x = donor_x.unsqueeze(0).to(device)

                            logits = forward_resnet_with_transplant(
                                model,
                                recipient_x,
                                donor_x,
                                activation_name=activation_name,
                                target_sites=set(scope_sites),
                                direction=direction,
                            )
                            correct += int(logits.argmax(dim=1).item() == recipient_y)
                            total += 1

                        results.append(
                            {
                                "pairing": pairing,
                                "trial": trial_idx,
                                "direction": direction,
                                "scope": scope_label,
                                "accuracy": correct / max(total, 1),
                                "num_correct": correct,
                                "num_examples": total,
                                "sites": list(scope_sites),
                            }
                        )
    return {
        "checkpoint": str(checkpoint_spec.path),
        "checkpoint_name": checkpoint_spec.name,
        "seed_index": checkpoint_spec.seed_index,
        "gate_extractor": str((RESNET_DIR / "gate_extraction.py").resolve()),
        "site_semantics": "stem plus internal branch and block output interventions with propagating recipient/donor forward dynamics",
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> None:
    argv = argv or sys.argv
    config = load_config(resolve_config_path(argv))
    seed_everything(config.seed)
    device = resolve_device(config.device)

    checkpoint_output_ids = build_checkpoint_output_ids(config.checkpoints)
    combined_gate_flip: list[dict[str, Any]] = []
    combined_projected: list[dict[str, Any]] = []
    combined_transplant: list[dict[str, Any]] = []

    for checkpoint_index, checkpoint_spec in enumerate(config.checkpoints):
        log(f"loading checkpoint {checkpoint_index + 1}/{len(config.checkpoints)}: {checkpoint_spec.path}")
        checkpoint = load_checkpoint(checkpoint_spec.path, device)
        checkpoint_spec.seed_index = parse_seed_index(checkpoint_spec.path, checkpoint)
        model = build_model_from_checkpoint(checkpoint, device)
        train_ds, test_ds = build_analysis_datasets(checkpoint, config)

        eval_dataset = train_ds if config.eval_split == "train" else test_ds
        eval_loader = make_loader(eval_dataset, config.batch_size, config.num_workers)
        output_id = checkpoint_output_ids[checkpoint_index]
        checkpoint_outdir = config.outdir / output_id
        checkpoint_outdir.mkdir(parents=True, exist_ok=True)

        # This snapshot makes it explicit which implementation extracted the gate states.
        save_json(
            checkpoint_outdir / "analysis_metadata.json",
            {
                "checkpoint": str(checkpoint_spec.path),
                "checkpoint_name": checkpoint_spec.name,
                "seed_index": checkpoint_spec.seed_index,
                "gate_extractor": str((RESNET_DIR / "gate_extraction.py").resolve()),
                "site_semantics": "stem plus internal branch and block output interventions",
                "target_eval_split": config.eval_split,
            },
        )

        example_x, _ = next(iter(eval_loader))
        example_x = example_x.to(device, non_blocking=True)
        activation_name = resolve_model_activation_name(model)
        with torch.no_grad():
            example_sites = list(extract_site_states(extract_resnet_gates(model, example_x[:1]), activation_name).keys())

        if config.gate_flip.enabled:
            gate_flip_sites = resolve_target_sites(example_sites, config.gate_flip.flip_layers)
            gate_flip_payload = evaluate_gate_flip(
                model=model,
                loader=eval_loader,
                target_sites=gate_flip_sites,
                config=config,
                checkpoint_spec=checkpoint_spec,
                device=device,
            )
            save_json(checkpoint_outdir / "gate_flip_results.json", gate_flip_payload)
            combined_gate_flip.append(gate_flip_payload)

        if config.projected_magnitude.enabled:
            calibration_dataset = train_ds if config.projected_magnitude.calibration_split == "train" else test_ds
            calibration_indices = choose_subset_indices(
                calibration_dataset,
                config.projected_magnitude.calibration_subset,
                config.seed + 101,
                config.stratified_subsets,
            )
            calibration_loader = make_loader(
                Subset(calibration_dataset, calibration_indices),
                config.batch_size,
                config.num_workers,
            )
            projected_eval_dataset = train_ds if config.projected_magnitude.eval_split == "train" else test_ds
            projected_eval_indices = choose_subset_indices(
                projected_eval_dataset,
                config.projected_magnitude.eval_subset,
                config.seed + 131,
                config.stratified_subsets,
            )
            projected_eval_loader = make_loader(
                Subset(projected_eval_dataset, projected_eval_indices),
                config.batch_size,
                config.num_workers,
            )
            projected_sites = resolve_target_sites(example_sites, config.projected_magnitude.layers)
            projected_payload = evaluate_projected_magnitude(
                model=model,
                calibration_loader=calibration_loader,
                eval_loader=projected_eval_loader,
                target_sites=projected_sites,
                config=config,
                checkpoint_spec=checkpoint_spec,
                device=device,
            )
            save_json(checkpoint_outdir / "projected_magnitude_results.json", projected_payload)
            combined_projected.append(projected_payload)

        if config.transplant.enabled:
            transplant_dataset = train_ds if config.transplant.eval_split == "train" else test_ds
            transplant_sites = resolve_target_sites(example_sites, config.transplant.layers)
            transplant_payload = evaluate_transplant(
                model=model,
                dataset=transplant_dataset,
                target_sites=transplant_sites,
                config=config,
                checkpoint_spec=checkpoint_spec,
                device=device,
            )
            save_json(checkpoint_outdir / "transplant_results.json", transplant_payload)
            combined_transplant.append(transplant_payload)

    if combined_gate_flip:
        save_json(config.outdir / "gate_flip_results.json", {"results": combined_gate_flip})
    if combined_projected:
        save_json(config.outdir / "projected_magnitude_results.json", {"results": combined_projected})
    if combined_transplant:
        save_json(config.outdir / "transplant_results.json", {"results": combined_transplant})


if __name__ == "__main__":
    main()
