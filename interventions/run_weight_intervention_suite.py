from __future__ import annotations

import json
import math
import random
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50
from torchvision.models.resnet import BasicBlock


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from FFNN_reg.gate_extraction import apply_activation, resolve_activation_spec


CONFIG_PATH = Path(__file__).with_name("weight_intervention_suite.yaml")
NUM_CLASSES_DEFAULT = 10


@dataclass
class CheckpointSpec:
    family: str
    path: Path
    name: str
    activation: str | None = None
    seed_index: int | None = None


@dataclass
class FamilyRuntimeConfig:
    batch_size: int
    num_workers: int
    train_subset: int | None
    test_subset: int | None
    candidate_subset: int | None


@dataclass
class SuiteConfig:
    outdir: Path
    seed: int
    devices: list[int]
    autocast_dtype: str
    use_tf32: bool
    resnet_channels_last: bool
    epsilon_values: list[float]
    epsilon_relative_values: list[float]
    flip_counts: list[int]
    flip_fraction_values: list[float]
    random_trials: int
    magnitude_trials: int
    candidate_pool_size: int
    projection_constraint_count: int
    projection_passes: int
    flip_margin_eps: float
    stratified_subsets: bool
    family_cfg: dict[str, FamilyRuntimeConfig]
    checkpoints: list[CheckpointSpec]


@dataclass
class Candidate:
    site_name: str
    unit_index: int
    margin_norm: float
    scalar_value: float
    sign: float
    feature: list[float]
    label: int
    site_index: int


@dataclass
class NeuronBest:
    margin_norm: float
    scalar_value: float
    sign: float
    feature: list[float]
    label: int


@dataclass
class SiteSpec:
    name: str
    family: str
    weight: nn.Parameter
    bias: nn.Parameter | None
    unit_shape: tuple[int, ...]
    feature_dim: int
    site_index: int


@dataclass
class RankedNeuron:
    site_name: str
    unit_index: int
    score: float
    site_index: int


@dataclass
class SiteBatchStats:
    scalars: torch.Tensor
    base_features: torch.Tensor
    feature_scale: torch.Tensor


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
    elif activation in {"gelu", "gaussian"}:
        nn.init.xavier_normal_(layer.weight, gain=1.0)
    else:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    nn.init.zeros_(layer.bias)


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
        hidden = x.reshape(x.size(0), -1)
        for layer in self.hidden_layers:
            hidden = apply_activation(layer(hidden), self.activation)
        return self.output_layer(hidden)


def build_ffnn_model_from_checkpoint(checkpoint: Mapping[str, Any]) -> AnalysisFFNN:
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("Checkpoint is missing a valid 'model_config' mapping")
    model = AnalysisFFNN(
        input_dim=int(model_config["input_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        depth=int(model_config["depth"]),
        activation=resolve_activation_spec(model_config.get("activation", "relu")),
        num_classes=int(model_config.get("num_classes", 10)),
    )
    state = checkpoint.get("model_state")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint is missing a valid 'model_state'")
    model.load_state_dict(state)
    return model


def build_resnet_activation(name: str) -> nn.Module:
    activation_name = str(name).lower()
    if activation_name == "relu":
        return nn.ReLU(inplace=True)
    if activation_name == "gelu":
        return nn.GELU()
    if activation_name == "silu":
        return nn.SiLU(inplace=True)
    if activation_name == "tanh":
        return nn.Tanh()
    raise ValueError("Unsupported activation. Expected one of: relu, gelu, silu, tanh")


def build_resnet_model(config: Mapping[str, Any], input_channels: int, num_classes: int) -> nn.Module:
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
    model.relu = build_resnet_activation(activation_name)
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block in layer:
            block.relu = build_resnet_activation(activation_name)
    if pretrained:
        nn.init.normal_(model.conv1.weight, mean=0.0, std=0.02)
        nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(model.fc.bias)
    return model


def build_resnet_model_from_checkpoint_local(checkpoint: Mapping[str, Any], device: torch.device) -> nn.Module:
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Checkpoint config is missing or invalid")
    input_channels = int(checkpoint.get("input_channels", config.get("input_channels", 3)))
    num_classes = int(checkpoint.get("num_classes", config.get("num_classes", 10)))
    model = build_resnet_model(config, input_channels=input_channels, num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def resolve_resnet_activation_name(model: nn.Module) -> str:
    activation_module = getattr(model, "relu", None)
    if isinstance(activation_module, nn.ReLU):
        return "relu"
    if isinstance(activation_module, nn.GELU):
        return "gelu"
    if isinstance(activation_module, nn.SiLU):
        return "silu"
    if isinstance(activation_module, nn.Tanh):
        return "tanh"
    raise ValueError(f"Unsupported ResNet activation module: {type(activation_module).__name__}")


class FFNNForwardAnalyzer:
    def __init__(self, model: nn.Module) -> None:
        if not hasattr(model, "hidden_layers") or not hasattr(model, "output_layer"):
            raise TypeError("Expected an FFNN-like model with hidden_layers/output_layer")
        self.model = model
        self.activation_name = resolve_activation_spec(getattr(model, "activation", "relu"))

    def site_specs(self) -> list[SiteSpec]:
        specs: list[SiteSpec] = []
        for layer_index, layer in enumerate(self.model.hidden_layers):
            specs.append(
                SiteSpec(
                    name=f"layer{layer_index + 1}",
                    family="ffnn",
                    weight=layer.weight,
                    bias=layer.bias,
                    unit_shape=tuple(layer.weight.shape[1:]),
                    feature_dim=int(layer.weight.shape[1]),
                    site_index=layer_index,
                )
            )
        return specs

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, SiteBatchStats]]:
        hidden = x.reshape(x.size(0), -1)
        stats: dict[str, SiteBatchStats] = {}
        for layer_index, layer in enumerate(self.model.hidden_layers):
            layer_input = hidden
            preactivation = layer(layer_input)
            stats[f"layer{layer_index + 1}"] = SiteBatchStats(
                scalars=preactivation,
                base_features=layer_input,
                feature_scale=torch.ones(
                    preactivation.shape[1],
                    device=preactivation.device,
                    dtype=preactivation.dtype,
                ),
            )
            hidden = apply_activation(preactivation, self.activation_name)
        logits = self.model.output_layer(hidden)
        return logits, stats


def _bn_channel_scale(bn: nn.BatchNorm2d) -> torch.Tensor:
    weight = bn.weight.detach() if bn.weight is not None else torch.ones_like(bn.running_var)
    denom = torch.sqrt(bn.running_var.detach() + bn.eps)
    return weight / denom


def _mean_patch_features(x: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
    patches = F.unfold(
        x,
        kernel_size=conv.kernel_size,
        dilation=conv.dilation,
        padding=conv.padding,
        stride=conv.stride,
    )
    return patches.mean(dim=-1)


class ResNetForwardAnalyzer:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.activation_name = resolve_resnet_activation_name(model)
        for layer_name in ("layer1", "layer2", "layer3", "layer4"):
            layer = getattr(model, layer_name)
            for block in layer:
                if not isinstance(block, BasicBlock):
                    raise TypeError("This runner currently supports BasicBlock ResNets only")

    def site_specs(self) -> list[SiteSpec]:
        specs: list[SiteSpec] = []
        site_index = 0
        specs.append(
            SiteSpec(
                name="stem",
                family="resnet",
                weight=self.model.conv1.weight,
                bias=self.model.conv1.bias,
                unit_shape=tuple(self.model.conv1.weight.shape[1:]),
                feature_dim=int(np.prod(self.model.conv1.weight.shape[1:])),
                site_index=site_index,
            )
        )
        site_index += 1
        for layer_name in ("layer1", "layer2", "layer3", "layer4"):
            layer = getattr(self.model, layer_name)
            for block_index, block in enumerate(layer):
                branch_name = f"{layer_name}.{block_index}.branch"
                output_name = f"{layer_name}.{block_index}.output"
                specs.append(
                    SiteSpec(
                        name=branch_name,
                        family="resnet",
                        weight=block.conv1.weight,
                        bias=block.conv1.bias,
                        unit_shape=tuple(block.conv1.weight.shape[1:]),
                        feature_dim=int(np.prod(block.conv1.weight.shape[1:])),
                        site_index=site_index,
                    )
                )
                site_index += 1
                specs.append(
                    SiteSpec(
                        name=output_name,
                        family="resnet",
                        weight=block.conv2.weight,
                        bias=block.conv2.bias,
                        unit_shape=tuple(block.conv2.weight.shape[1:]),
                        feature_dim=int(np.prod(block.conv2.weight.shape[1:])),
                        site_index=site_index,
                    )
                )
                site_index += 1
        return specs

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, SiteBatchStats]]:
        stats: dict[str, SiteBatchStats] = {}

        stem_conv = self.model.conv1(x)
        stem_preact = self.model.bn1(stem_conv)
        stats["stem"] = SiteBatchStats(
            scalars=stem_preact.mean(dim=(2, 3)),
            base_features=_mean_patch_features(x, self.model.conv1),
            feature_scale=_bn_channel_scale(self.model.bn1).to(device=x.device, dtype=stem_preact.dtype),
        )
        hidden = self.model.relu(stem_preact)
        hidden = self.model.maxpool(hidden)

        for layer_name in ("layer1", "layer2", "layer3", "layer4"):
            layer = getattr(self.model, layer_name)
            for block_index, block in enumerate(layer):
                block_name = f"{layer_name}.{block_index}"
                identity = hidden
                if block.downsample is not None:
                    identity = block.downsample(hidden)

                branch_conv1 = block.conv1(hidden)
                branch_preact = block.bn1(branch_conv1)
                branch_name = f"{block_name}.branch"
                stats[branch_name] = SiteBatchStats(
                    scalars=branch_preact.mean(dim=(2, 3)),
                    base_features=_mean_patch_features(hidden, block.conv1),
                    feature_scale=_bn_channel_scale(block.bn1).to(device=x.device, dtype=branch_preact.dtype),
                )

                branch_act = block.relu(branch_preact)
                branch_conv2 = block.conv2(branch_act)
                branch_bn2 = block.bn2(branch_conv2)
                residual_sum = branch_bn2 + identity
                output_name = f"{block_name}.output"
                stats[output_name] = SiteBatchStats(
                    scalars=residual_sum.mean(dim=(2, 3)),
                    base_features=_mean_patch_features(branch_act, block.conv2),
                    feature_scale=_bn_channel_scale(block.bn2).to(device=x.device, dtype=residual_sum.dtype),
                )

                hidden = block.relu(residual_sum)

        pooled = self.model.avgpool(hidden)
        logits = self.model.fc(torch.flatten(pooled, 1))
        return logits, stats


def log(message: str) -> None:
    print(message, flush=True)


def resolve_dtype(name: str) -> torch.dtype:
    value = name.strip().lower()
    if value == "bf16":
        return torch.bfloat16
    if value == "fp16":
        return torch.float16
    raise ValueError("autocast_dtype must be 'bf16' or 'fp16'")


def resolve_config_path(argv: Sequence[str]) -> Path:
    if len(argv) > 2:
        raise ValueError("Usage: python run_weight_intervention_suite.py [path/to/config.yaml]")
    if len(argv) == 2:
        return Path(argv[1]).resolve()
    return CONFIG_PATH


def resolve_path(base_dir: Path, raw: Any) -> Path:
    path = Path(str(raw))
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name).strip("._") or "checkpoint"


def parse_seed_index(path: Path) -> int | None:
    stem = path.stem
    marker = "_seed"
    if marker not in stem:
        return None
    suffix = stem.split(marker, 1)[1]
    return int(suffix) if suffix.isdigit() else None


def infer_activation_from_name(name: str) -> str | None:
    lowered = name.lower()
    for activation in ("relu", "silu", "gelu", "tanh"):
        if activation in lowered:
            return activation
    return None


def expand_checkpoint_entry(family: str, base_dir: Path, entry: Mapping[str, Any]) -> list[CheckpointSpec]:
    path = resolve_path(base_dir, entry["path"])
    base_name = str(entry.get("name", path.stem)).strip() or path.stem
    activation = str(entry["activation"]).strip().lower() if entry.get("activation") else None
    if path.is_dir():
        specs: list[CheckpointSpec] = []
        for pt_path in sorted(path.glob("*.pt")):
            full_name = f"{base_name}_{pt_path.stem}"
            specs.append(
                CheckpointSpec(
                    family=family,
                    path=pt_path,
                    name=full_name,
                    activation=activation or infer_activation_from_name(full_name),
                    seed_index=parse_seed_index(pt_path),
                )
            )
        if not specs:
            raise ValueError(f"No .pt checkpoints found in directory {path}")
        return specs
    return [
        CheckpointSpec(
            family=family,
            path=path,
            name=base_name,
            activation=activation or infer_activation_from_name(base_name),
            seed_index=parse_seed_index(path),
        )
    ]


def _parse_optional_int(mapping: Mapping[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    return int(value) if value is not None else None


def load_config(path: Path) -> SuiteConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping in {path}")
    base_dir = path.parent

    families_raw = payload.get("families")
    if not isinstance(families_raw, list) or not families_raw:
        raise ValueError("Config must contain a non-empty 'families' list")

    family_cfg: dict[str, FamilyRuntimeConfig] = {}
    checkpoints: list[CheckpointSpec] = []
    for family_entry in families_raw:
        if not isinstance(family_entry, Mapping):
            raise ValueError("Each families entry must be a mapping")
        family = str(family_entry.get("family", "")).strip().lower()
        if family not in {"ffnn", "resnet"}:
            raise ValueError("family must be 'ffnn' or 'resnet'")
        runtime = FamilyRuntimeConfig(
            batch_size=int(family_entry.get("batch_size", 1024)),
            num_workers=int(family_entry.get("num_workers", 4)),
            train_subset=_parse_optional_int(family_entry, "train_subset"),
            test_subset=_parse_optional_int(family_entry, "test_subset"),
            candidate_subset=_parse_optional_int(family_entry, "candidate_subset"),
        )
        family_cfg[family] = runtime
        checkpoints_raw = family_entry.get("checkpoints")
        if not isinstance(checkpoints_raw, list) or not checkpoints_raw:
            raise ValueError(f"family='{family}' must contain a non-empty checkpoints list")
        for entry in checkpoints_raw:
            if not isinstance(entry, Mapping):
                raise ValueError("checkpoint entries must be mappings")
            checkpoints.extend(expand_checkpoint_entry(family, base_dir, entry))

    if not checkpoints:
        raise ValueError("No checkpoints resolved from config")

    epsilon_values_raw = payload.get("epsilon_values")
    epsilon_relative_raw = payload.get("epsilon_relative_values")
    if epsilon_values_raw is None and epsilon_relative_raw is None:
        epsilon_relative_raw = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    epsilon_values = [float(v) for v in (epsilon_values_raw or [])]
    epsilon_relative_values = [float(v) for v in (epsilon_relative_raw or [])]

    flip_counts_raw = payload.get("flip_counts")
    flip_fraction_raw = payload.get("flip_fraction_values")
    if flip_counts_raw is None and flip_fraction_raw is None:
        flip_fraction_raw = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    flip_counts = sorted({int(v) for v in (flip_counts_raw or []) if int(v) > 0})
    flip_fraction_values = sorted({float(v) for v in (flip_fraction_raw or []) if float(v) > 0.0})
    devices = [int(v) for v in payload.get("devices", [0])]

    return SuiteConfig(
        outdir=resolve_path(base_dir, payload.get("outdir", ROOT_DIR / "interventions" / "results" / "weight_intervention_suite")),
        seed=int(payload.get("seed", 42)),
        devices=devices,
        autocast_dtype=str(payload.get("autocast_dtype", "bf16")),
        use_tf32=bool(payload.get("use_tf32", True)),
        resnet_channels_last=bool(payload.get("resnet_channels_last", True)),
        epsilon_values=epsilon_values,
        epsilon_relative_values=epsilon_relative_values,
        flip_counts=flip_counts,
        flip_fraction_values=flip_fraction_values,
        random_trials=int(payload.get("random_trials", 8)),
        magnitude_trials=int(payload.get("magnitude_trials", 8)),
        candidate_pool_size=int(payload.get("candidate_pool_size", 8192)),
        projection_constraint_count=int(payload.get("projection_constraint_count", 2048)),
        projection_passes=int(payload.get("projection_passes", 3)),
        flip_margin_eps=float(payload.get("flip_margin_eps", 1.0e-4)),
        stratified_subsets=bool(payload.get("stratified_subsets", True)),
        family_cfg=family_cfg,
        checkpoints=checkpoints,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_dataset_targets(dataset: Dataset) -> np.ndarray | None:
    if isinstance(dataset, Subset):
        targets = extract_dataset_targets(dataset.dataset)
        if targets is None:
            return None
        return targets[np.asarray(dataset.indices, dtype=np.int64)]
    for attr in ("targets", "labels"):
        values = getattr(dataset, attr, None)
        if values is not None:
            return np.asarray(values, dtype=np.int64)
    return None


def choose_subset_indices(dataset: Dataset, subset_size: int | None, seed: int, stratified: bool) -> list[int]:
    size = len(dataset)
    if subset_size is None or subset_size >= size:
        return list(range(size))
    if not stratified:
        rng = random.Random(seed)
        indices = list(range(size))
        rng.shuffle(indices)
        return sorted(indices[:subset_size])
    targets = extract_dataset_targets(dataset)
    if targets is None or len(targets) != size:
        rng = random.Random(seed)
        indices = list(range(size))
        rng.shuffle(indices)
        return sorted(indices[:subset_size])
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset_size, random_state=seed)
    selected, _ = next(splitter.split(np.zeros((size, 1), dtype=np.uint8), targets))
    return sorted(int(index) for index in selected.tolist())


def maybe_apply_indices(dataset: Dataset, indices: Sequence[int] | None) -> Dataset:
    return dataset if indices is None else Subset(dataset, list(indices))


def resolve_auxiliary_path(checkpoint_path: Path, configured_path: str | None) -> Path | None:
    if not configured_path:
        return None
    candidate = Path(configured_path)
    if candidate.is_absolute():
        return candidate
    relative_to_checkpoint = checkpoint_path.parent / candidate
    if relative_to_checkpoint.exists():
        return relative_to_checkpoint
    return (ROOT_DIR / candidate).resolve()


def load_split_indices(checkpoint_path: Path, checkpoint: Mapping[str, Any]) -> tuple[list[int] | None, list[int] | None]:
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
        [int(v) for v in train_indices] if train_indices is not None else None,
        [int(v) for v in test_indices] if test_indices is not None else None,
    )


def build_ffnn_datasets(
    checkpoint_path: Path,
    checkpoint: Mapping[str, Any],
    runtime: FamilyRuntimeConfig,
    seed: int,
    stratified_subsets: bool,
) -> tuple[Dataset, Dataset, Dataset]:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("FFNN checkpoint is missing a config mapping")
    dataset_name = str(checkpoint_config.get("dataset", "svhn")).strip().lower()
    data_root_raw = checkpoint_config.get("data_root", ROOT_DIR / "data")
    data_root = resolve_path(checkpoint_path.parent, data_root_raw)

    tensor = transforms.ToTensor()
    if dataset_name == "mnist":
        train_base = datasets.MNIST(root=str(data_root), train=True, transform=tensor, download=True)
        test_base = datasets.MNIST(root=str(data_root), train=False, transform=tensor, download=True)
    elif dataset_name == "svhn":
        train_base = datasets.SVHN(root=str(data_root), split="train", transform=tensor, download=True)
        test_base = datasets.SVHN(root=str(data_root), split="test", transform=tensor, download=True)
    else:
        raise ValueError("FFNN checkpoints currently support dataset='mnist' or 'svhn'")

    train_indices, test_indices = load_split_indices(checkpoint_path, checkpoint)
    train_ds = maybe_apply_indices(train_base, train_indices)
    test_ds = maybe_apply_indices(test_base, test_indices)
    train_subset = Subset(
        train_ds,
        choose_subset_indices(train_ds, runtime.train_subset, seed + 11, stratified_subsets),
    )
    test_subset = Subset(
        test_ds,
        choose_subset_indices(test_ds, runtime.test_subset, seed + 17, stratified_subsets),
    )
    candidate_subset = Subset(
        train_ds,
        choose_subset_indices(train_ds, runtime.candidate_subset, seed + 23, stratified_subsets),
    )
    return train_subset, test_subset, candidate_subset


def _build_resnet_transforms(dataset_name: str) -> tuple[transforms.Compose, transforms.Compose]:
    mean_std = {
        "mnist": ((0.1307,), (0.3081,)),
        "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    }
    if dataset_name not in mean_std:
        raise ValueError("Unsupported ResNet dataset. Expected one of: mnist, svhn, cifar10")
    mean, std = mean_std[dataset_name]
    train_ops: list[Any] = []
    test_ops: list[Any] = []
    if dataset_name == "mnist":
        train_ops.extend([transforms.Resize(32), transforms.RandomCrop(32, padding=4)])
        test_ops.append(transforms.Resize(32))
    else:
        train_ops.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def build_resnet_datasets(
    checkpoint: Mapping[str, Any],
    runtime: FamilyRuntimeConfig,
    seed: int,
    stratified_subsets: bool,
) -> tuple[Dataset, Dataset, Dataset]:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("ResNet checkpoint is missing a config mapping")
    dataset_name = str(checkpoint_config.get("dataset", "cifar10")).strip().lower()
    data_root = resolve_path(ROOT_DIR, checkpoint_config.get("data_root", ROOT_DIR / "data"))
    train_tf, test_tf = _build_resnet_transforms(dataset_name)
    if dataset_name == "mnist":
        train_base = datasets.MNIST(root=str(data_root), train=True, transform=train_tf, download=True)
        test_base = datasets.MNIST(root=str(data_root), train=False, transform=test_tf, download=True)
        candidate_base = datasets.MNIST(root=str(data_root), train=True, transform=test_tf, download=True)
    elif dataset_name == "svhn":
        train_base = datasets.SVHN(root=str(data_root), split="train", transform=train_tf, download=True)
        test_base = datasets.SVHN(root=str(data_root), split="test", transform=test_tf, download=True)
        candidate_base = datasets.SVHN(root=str(data_root), split="train", transform=test_tf, download=True)
    else:
        train_base = datasets.CIFAR10(root=str(data_root), train=True, transform=train_tf, download=True)
        test_base = datasets.CIFAR10(root=str(data_root), train=False, transform=test_tf, download=True)
        candidate_base = datasets.CIFAR10(root=str(data_root), train=True, transform=test_tf, download=True)

    train_subset = Subset(
        train_base,
        choose_subset_indices(train_base, runtime.train_subset, seed + 31, stratified_subsets),
    )
    test_subset = Subset(
        test_base,
        choose_subset_indices(test_base, runtime.test_subset, seed + 37, stratified_subsets),
    )
    candidate_subset = Subset(
        candidate_base,
        choose_subset_indices(candidate_base, runtime.candidate_subset, seed + 41, stratified_subsets),
    )
    return train_subset, test_subset, candidate_subset


def build_loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict at {path}")
    return checkpoint


def build_model_and_analyzer(
    spec: CheckpointSpec,
    checkpoint: Mapping[str, Any],
    device: torch.device,
    use_channels_last: bool,
) -> tuple[nn.Module, FFNNForwardAnalyzer | ResNetForwardAnalyzer, str]:
    if spec.family == "ffnn":
        model = build_ffnn_model_from_checkpoint(checkpoint).to(device)
        model.eval()
        analyzer = FFNNForwardAnalyzer(model)
        activation = analyzer.activation_name
        return model, analyzer, activation

    model = build_resnet_model_from_checkpoint_local(checkpoint, device=device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    analyzer = ResNetForwardAnalyzer(model)
    activation = analyzer.activation_name
    return model, analyzer, activation


def module_weight_norm(site_specs: Sequence[SiteSpec]) -> float:
    total = 0.0
    for site in site_specs:
        total += float(site.weight.detach().float().square().sum().item())
        if site.bias is not None:
            total += float(site.bias.detach().float().square().sum().item())
    return math.sqrt(total)


def total_num_units(site_specs: Sequence[SiteSpec]) -> int:
    return int(sum(int(site.weight.shape[0]) for site in site_specs))


def resolve_epsilon_schedule(config: SuiteConfig, analyzed_weight_norm: float) -> list[float]:
    absolute = [float(value) for value in config.epsilon_values if float(value) >= 0.0]
    relative = [float(value) * float(analyzed_weight_norm) for value in config.epsilon_relative_values if float(value) >= 0.0]
    schedule = sorted({float(value) for value in absolute + relative})
    if not schedule or schedule[0] != 0.0:
        schedule = [0.0] + schedule
    return schedule


def resolve_flip_schedule(config: SuiteConfig, total_units: int) -> list[int]:
    absolute = [int(value) for value in config.flip_counts if int(value) > 0]
    fractional = [max(1, int(round(float(value) * float(total_units)))) for value in config.flip_fraction_values if float(value) > 0.0]
    schedule = sorted({value for value in absolute + fractional if value > 0})
    return [min(value, total_units) for value in schedule]


def zero_like_delta(site_specs: Sequence[SiteSpec]) -> dict[str, torch.Tensor]:
    delta: dict[str, torch.Tensor] = {}
    for site in site_specs:
        delta[site.name] = torch.zeros_like(site.weight.detach(), device=site.weight.device, dtype=site.weight.dtype)
        if site.bias is not None:
            delta[f"{site.name}__bias"] = torch.zeros_like(site.bias.detach(), device=site.bias.device, dtype=site.bias.dtype)
    return delta


def delta_global_norm(delta: Mapping[str, torch.Tensor]) -> float:
    total = 0.0
    for tensor in delta.values():
        total += float(tensor.detach().float().square().sum().item())
    return math.sqrt(total)


def normalize_direction(direction: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    norm = delta_global_norm(direction)
    if norm <= 0.0:
        raise ValueError("Cannot normalize a zero perturbation direction")
    scale = 1.0 / norm
    for name in direction:
        direction[name] = direction[name] * scale
    return direction


def sample_random_direction(site_specs: Sequence[SiteSpec], generator: torch.Generator) -> dict[str, torch.Tensor]:
    direction: dict[str, torch.Tensor] = {}
    for site in site_specs:
        direction[site.name] = torch.randn(
            site.weight.shape,
            device=site.weight.device,
            dtype=site.weight.dtype,
            generator=generator,
        )
        if site.bias is not None:
            direction[f"{site.name}__bias"] = torch.randn(
                site.bias.shape,
                device=site.bias.device,
                dtype=site.bias.dtype,
                generator=generator,
            )
    return normalize_direction(direction)


def scaled_delta(direction: Mapping[str, torch.Tensor], epsilon: float) -> dict[str, torch.Tensor]:
    return {name: tensor * float(epsilon) for name, tensor in direction.items()}


def apply_delta(site_specs: Sequence[SiteSpec], delta: Mapping[str, torch.Tensor], sign: float) -> None:
    with torch.no_grad():
        for site in site_specs:
            site.weight.add_(delta[site.name], alpha=sign)
            if site.bias is not None:
                site.bias.add_(delta[f"{site.name}__bias"], alpha=sign)


def feature_for_candidate(candidate: Candidate, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(candidate.feature, device=device, dtype=dtype)


def neuron_row_sq_norm(site: SiteSpec, unit_index: int) -> float:
    total = float(site.weight[unit_index].detach().float().square().sum().item())
    if site.bias is not None:
        total += float(site.bias[unit_index].detach().float().square().item())
    return total


def build_targeted_row_rankings(site_specs: Sequence[SiteSpec]) -> list[RankedNeuron]:
    ranked: list[RankedNeuron] = []
    for site in site_specs:
        for unit_index in range(int(site.weight.shape[0])):
            ranked.append(
                RankedNeuron(
                    site_name=site.name,
                    unit_index=unit_index,
                    score=math.sqrt(neuron_row_sq_norm(site, unit_index)),
                    site_index=site.site_index,
                )
            )
    ranked.sort(key=lambda item: (item.score, item.site_index, item.unit_index))
    return ranked


def build_efficiency_ranked_neurons(
    site_specs: Sequence[SiteSpec],
    mi_counts: Mapping[str, np.ndarray],
) -> list[RankedNeuron]:
    ranked: list[RankedNeuron] = []
    site_by_name = {site.name: site for site in site_specs}
    for site in site_specs:
        mi_values = _counts_to_mi(mi_counts[site.name])
        for unit_index, mi_value in enumerate(mi_values.tolist()):
            row_cost = math.sqrt(neuron_row_sq_norm(site, unit_index))
            efficiency = float(mi_value) / max(row_cost, 1.0e-12)
            ranked.append(
                RankedNeuron(
                    site_name=site.name,
                    unit_index=unit_index,
                    score=efficiency,
                    site_index=site.site_index,
                )
            )
    ranked.sort(
        key=lambda item: (
            -item.score,
            math.sqrt(neuron_row_sq_norm(site_by_name[item.site_name], item.unit_index)),
            item.site_index,
            item.unit_index,
        )
    )
    return ranked


def evaluate_accuracy(
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    loader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
) -> float:
    num_correct = 0
    num_examples = 0
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            if use_channels_last and batch_x.dim() == 4:
                batch_x = batch_x.contiguous(memory_format=torch.channels_last)
            batch_y = batch_y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
                logits, _ = analyzer.forward(batch_x)
            preds = logits.argmax(dim=1)
            num_correct += int((preds == batch_y).sum().item())
            num_examples += int(batch_y.numel())
    return float(num_correct) / float(max(num_examples, 1))


def evaluate_with_delta(
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    loader: DataLoader,
    site_specs: Sequence[SiteSpec],
    delta: Mapping[str, torch.Tensor],
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
) -> float:
    apply_delta(site_specs, delta, sign=1.0)
    try:
        return evaluate_accuracy(
            analyzer=analyzer,
            loader=loader,
            device=device,
            autocast_dtype=autocast_dtype,
            use_channels_last=use_channels_last,
        )
    finally:
        apply_delta(site_specs, delta, sign=-1.0)


def _prune_candidates(candidates: list[Candidate], keep: int) -> list[Candidate]:
    if len(candidates) <= keep:
        return candidates
    candidates.sort(key=lambda item: item.margin_norm)
    return candidates[:keep]


def _counts_to_mi(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=(1, 2), keepdims=True).astype(np.float64)
    joint = counts.astype(np.float64) / np.maximum(total, 1.0)
    py = joint.sum(axis=2, keepdims=True)
    ps = joint.sum(axis=1, keepdims=True)
    denom = py * ps
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((joint > 0.0) & (denom > 0.0), joint / denom, 1.0)
        contribution = np.where(joint > 0.0, joint * np.log(ratio), 0.0)
    return contribution.sum(axis=(1, 2))


def collect_candidates_and_mi(
    model: nn.Module,
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    site_specs: Sequence[SiteSpec],
    loader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
    candidate_pool_size: int,
) -> tuple[list[Candidate], dict[str, np.ndarray], dict[str, list[NeuronBest | None]]]:
    site_by_name = {site.name: site for site in site_specs}
    global_candidates: list[Candidate] = []
    mi_counts: dict[str, np.ndarray] = {
        site.name: np.zeros((site.weight.shape[0], NUM_CLASSES_DEFAULT, 2), dtype=np.int64)
        for site in site_specs
    }
    neuron_best: dict[str, list[NeuronBest | None]] = {
        site.name: [None for _ in range(site.weight.shape[0])]
        for site in site_specs
    }

    with torch.inference_mode():
        for batch_index, (batch_x, batch_y) in enumerate(loader):
            batch_x = batch_x.to(device, non_blocking=True)
            if use_channels_last and batch_x.dim() == 4:
                batch_x = batch_x.contiguous(memory_format=torch.channels_last)
            batch_y = batch_y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
                _, site_stats = analyzer.forward(batch_x)

            labels_np = batch_y.detach().cpu().numpy().astype(np.int64)
            unique_labels = np.unique(labels_np)

            for site_name, stats in site_stats.items():
                site = site_by_name[site_name]
                scalars = stats.scalars.float()
                base_features = stats.base_features.float()
                feature_scale = stats.feature_scale.float()
                base_norm = base_features.norm(dim=1).clamp_min(1.0e-12)
                denom = base_norm[:, None] * feature_scale.abs()[None, :].clamp_min(1.0e-12)
                candidate_norms = scalars.abs() / denom

                flat = candidate_norms.reshape(-1)
                take = min(candidate_pool_size, flat.numel())
                values, flat_indices = torch.topk(flat, k=take, largest=False)
                num_units = scalars.shape[1]
                batch_ids = torch.div(flat_indices, num_units, rounding_mode="floor")
                unit_ids = flat_indices.remainder(num_units)
                for score_tensor, batch_id_tensor, unit_id_tensor in zip(values, batch_ids, unit_ids):
                    batch_id = int(batch_id_tensor.item())
                    unit_id = int(unit_id_tensor.item())
                    scale = feature_scale[unit_id]
                    feature = (base_features[batch_id] * scale).detach().cpu().tolist()
                    scalar_value = float(scalars[batch_id, unit_id].item())
                    global_candidates.append(
                        Candidate(
                            site_name=site_name,
                            unit_index=unit_id,
                            margin_norm=float(score_tensor.item()),
                            scalar_value=scalar_value,
                            sign=1.0 if scalar_value >= 0.0 else -1.0,
                            feature=feature,
                            label=int(labels_np[batch_id]),
                            site_index=site.site_index,
                        )
                    )

                sign_bits = (scalars > 0).to(torch.int64).detach().cpu().numpy()
                for class_index in unique_labels:
                    class_mask = labels_np == class_index
                    class_total = int(class_mask.sum())
                    positives = sign_bits[class_mask].sum(axis=0)
                    mi_counts[site_name][:, int(class_index), 1] += positives.astype(np.int64)
                    mi_counts[site_name][:, int(class_index), 0] += (class_total - positives).astype(np.int64)

                best_values, best_batch_ids = candidate_norms.min(dim=0)
                for unit_id in range(num_units):
                    batch_id = int(best_batch_ids[unit_id].item())
                    best_value = float(best_values[unit_id].item())
                    scale = feature_scale[unit_id]
                    feature = (base_features[batch_id] * scale).detach().cpu().tolist()
                    scalar_value = float(scalars[batch_id, unit_id].item())
                    existing = neuron_best[site_name][unit_id]
                    if existing is None or best_value < existing.margin_norm:
                        neuron_best[site_name][unit_id] = NeuronBest(
                            margin_norm=best_value,
                            scalar_value=scalar_value,
                            sign=1.0 if scalar_value >= 0.0 else -1.0,
                            feature=feature,
                            label=int(labels_np[batch_id]),
                        )

            if len(global_candidates) > candidate_pool_size * 4:
                global_candidates = _prune_candidates(global_candidates, candidate_pool_size)
            if (batch_index + 1) % 10 == 0:
                log(f"[collect] processed {batch_index + 1} candidate batches")

    global_candidates = _prune_candidates(global_candidates, candidate_pool_size)
    return global_candidates, mi_counts, neuron_best


def build_mi_ranked_neurons(
    site_specs: Sequence[SiteSpec],
    mi_counts: Mapping[str, np.ndarray],
    neuron_best: Mapping[str, list[NeuronBest | None]],
) -> tuple[list[RankedNeuron], dict[str, list[dict[str, Any]]]]:
    per_site_stats: dict[str, list[dict[str, Any]]] = {}
    ranked: list[RankedNeuron] = []
    site_by_name = {site.name: site for site in site_specs}

    for site in site_specs:
        counts = mi_counts[site.name]
        mi_values = _counts_to_mi(counts)
        rows: list[dict[str, Any]] = []
        for unit_index, mi_value in enumerate(mi_values.tolist()):
            best = neuron_best[site.name][unit_index]
            row_norm = math.sqrt(neuron_row_sq_norm(site, unit_index))
            row = {
                "unit_index": unit_index,
                "mutual_information_nats": float(mi_value),
                "best_margin_norm": float(best.margin_norm) if best is not None else None,
                "row_norm": row_norm,
                "efficiency_score": float(mi_value) / max(row_norm, 1.0e-12),
            }
            rows.append(row)
            ranked.append(
                RankedNeuron(
                    site_name=site.name,
                    unit_index=unit_index,
                    score=float(mi_value),
                    site_index=site.site_index,
                )
            )
        rows.sort(
            key=lambda item: (
                -item["mutual_information_nats"],
                item["row_norm"],
                float("inf") if item["best_margin_norm"] is None else item["best_margin_norm"],
            )
        )
        per_site_stats[site.name] = rows

    ranked.sort(
        key=lambda item: (
            -item.score,
            math.sqrt(neuron_row_sq_norm(site_by_name[item.site_name], item.unit_index)),
            item.site_index,
            item.unit_index,
        )
    )
    return ranked, per_site_stats


def full_row_negation_curve(
    rankings: Sequence[RankedNeuron],
    site_specs: Sequence[SiteSpec],
    eval_loader: DataLoader,
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
    flip_counts: Sequence[int],
    total_units: int,
    analyzed_weight_norm: float,
) -> list[dict[str, Any]]:
    site_by_name = {site.name: site for site in site_specs}
    delta = zero_like_delta(site_specs)
    requested = sorted({int(v) for v in flip_counts if int(v) > 0})
    baseline_accuracy = evaluate_accuracy(analyzer, eval_loader, device, autocast_dtype, use_channels_last)
    results: list[dict[str, Any]] = [
        {
            "num_flips_target": 0,
            "num_flips_applied": 0,
            "flip_fraction_target": 0.0,
            "flip_fraction_applied": 0.0,
            "epsilon_observed": 0.0,
            "epsilon_fraction_observed": 0.0,
            "test_accuracy": baseline_accuracy,
            "test_error": 1.0 - baseline_accuracy,
        }
    ]
    next_request_index = 0
    applied_flips = 0

    for ranked_neuron in rankings:
        site = site_by_name[ranked_neuron.site_name]
        delta[site.name][ranked_neuron.unit_index].copy_(-2.0 * site.weight[ranked_neuron.unit_index].detach())
        if site.bias is not None:
            delta[f"{site.name}__bias"][ranked_neuron.unit_index].copy_(-2.0 * site.bias[ranked_neuron.unit_index].detach())
        applied_flips += 1

        while next_request_index < len(requested) and applied_flips >= requested[next_request_index]:
            accuracy = evaluate_with_delta(
                analyzer=analyzer,
                loader=eval_loader,
                site_specs=site_specs,
                delta=delta,
                device=device,
                autocast_dtype=autocast_dtype,
                use_channels_last=use_channels_last,
            )
            epsilon = delta_global_norm(delta)
            results.append(
                {
                    "num_flips_target": requested[next_request_index],
                    "num_flips_applied": applied_flips,
                    "flip_fraction_target": float(requested[next_request_index]) / float(max(total_units, 1)),
                    "flip_fraction_applied": float(applied_flips) / float(max(total_units, 1)),
                    "epsilon_observed": epsilon,
                    "epsilon_fraction_observed": epsilon / float(max(analyzed_weight_norm, 1.0e-12)),
                    "test_accuracy": accuracy,
                    "test_error": 1.0 - accuracy,
                    "accuracy_degradation": baseline_accuracy - accuracy,
                }
            )
            next_request_index += 1
        if next_request_index >= len(requested):
            break
    return results


def greedy_flip_curve(
    candidates: Sequence[Candidate],
    site_specs: Sequence[SiteSpec],
    eval_loader: DataLoader,
    model: nn.Module,
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
    flip_counts: Sequence[int],
    flip_margin_eps: float,
    total_units: int,
    analyzed_weight_norm: float,
) -> list[dict[str, Any]]:
    site_by_name = {site.name: site for site in site_specs}
    delta = zero_like_delta(site_specs)
    requested = sorted({int(v) for v in flip_counts if int(v) > 0})
    baseline_accuracy = evaluate_accuracy(analyzer, eval_loader, device, autocast_dtype, use_channels_last)
    results: list[dict[str, Any]] = [
        {
            "num_flips_target": 0,
            "num_flips_applied": 0,
            "flip_fraction_target": 0.0,
            "flip_fraction_applied": 0.0,
            "epsilon_observed": 0.0,
            "epsilon_fraction_observed": 0.0,
            "test_accuracy": baseline_accuracy,
            "test_error": 1.0 - baseline_accuracy,
        }
    ]
    next_request_index = 0
    applied_flips = 0

    for candidate in candidates:
        site = site_by_name[candidate.site_name]
        feature = feature_for_candidate(candidate, device=site.weight.device, dtype=site.weight.dtype)
        feature_norm_sq = float(feature.float().square().sum().item())
        if feature_norm_sq <= 0.0:
            continue
        row = delta[candidate.site_name][candidate.unit_index].reshape(-1)
        current_scalar = float(candidate.scalar_value + torch.dot(feature, row).item())
        current_margin = candidate.sign * current_scalar
        if current_margin <= 0.0:
            continue
        alpha = -((current_margin + float(flip_margin_eps)) / feature_norm_sq) * candidate.sign
        row.add_(feature, alpha=float(alpha))
        applied_flips += 1

        while next_request_index < len(requested) and applied_flips >= requested[next_request_index]:
            accuracy = evaluate_with_delta(
                analyzer=analyzer,
                loader=eval_loader,
                site_specs=site_specs,
                delta=delta,
                device=device,
                autocast_dtype=autocast_dtype,
                use_channels_last=use_channels_last,
            )
            epsilon = delta_global_norm(delta)
            results.append(
                {
                    "num_flips_target": requested[next_request_index],
                    "num_flips_applied": applied_flips,
                    "flip_fraction_target": float(requested[next_request_index]) / float(max(total_units, 1)),
                    "flip_fraction_applied": float(applied_flips) / float(max(total_units, 1)),
                    "epsilon_observed": epsilon,
                    "epsilon_fraction_observed": epsilon / float(max(analyzed_weight_norm, 1.0e-12)),
                    "test_accuracy": accuracy,
                    "test_error": 1.0 - accuracy,
                    "accuracy_degradation": baseline_accuracy - accuracy,
                }
            )
            next_request_index += 1
        if next_request_index >= len(requested):
            break
    return results


def build_projection_safe_direction(
    base_direction: dict[str, torch.Tensor],
    protected_candidates: Sequence[Candidate],
    site_specs: Sequence[SiteSpec],
    passes: int,
) -> dict[str, torch.Tensor]:
    site_by_name = {site.name: site for site in site_specs}
    direction = {name: tensor.clone() for name, tensor in base_direction.items()}
    for _ in range(max(passes, 1)):
        violations = 0
        for candidate in protected_candidates:
            site = site_by_name[candidate.site_name]
            feature = feature_for_candidate(candidate, device=site.weight.device, dtype=site.weight.dtype)
            feature_norm_sq = float(feature.float().square().sum().item())
            if feature_norm_sq <= 0.0:
                continue
            row = direction[candidate.site_name][candidate.unit_index].reshape(-1)
            signed_dot = float(candidate.sign * torch.dot(feature, row).item())
            if signed_dot >= 0.0:
                continue
            correction = -(signed_dot / feature_norm_sq) * candidate.sign
            row.add_(feature, alpha=float(correction))
            violations += 1
        if violations == 0:
            break
    return normalize_direction(direction)


def build_row_projected_direction(
    base_direction: dict[str, torch.Tensor],
    protected_neurons: Sequence[RankedNeuron],
    site_specs: Sequence[SiteSpec],
) -> dict[str, torch.Tensor]:
    site_by_name = {site.name: site for site in site_specs}
    direction = {name: tensor.clone() for name, tensor in base_direction.items()}

    for neuron in protected_neurons:
        site = site_by_name[neuron.site_name]
        w_row = site.weight[neuron.unit_index].detach().float().reshape(-1)
        if site.bias is not None:
            b_val = site.bias[neuron.unit_index].detach().float().reshape(-1)
            full_row = torch.cat([w_row, b_val])
        else:
            full_row = w_row

        row_norm_sq = float(full_row.square().sum().item())
        if row_norm_sq < 1.0e-24:
            continue

        d_w = direction[site.name][neuron.unit_index].float().reshape(-1)
        if site.bias is not None:
            d_b = direction[f"{site.name}__bias"][neuron.unit_index].float().reshape(-1)
            d_full = torch.cat([d_w, d_b])
        else:
            d_b = None
            d_full = d_w

        coeff = float(torch.dot(d_full, full_row).item()) / row_norm_sq
        w_len = w_row.shape[0]
        direction[site.name][neuron.unit_index] = (
            d_w - coeff * full_row[:w_len]
        ).reshape_as(direction[site.name][neuron.unit_index]).to(direction[site.name].dtype)
        if site.bias is not None and d_b is not None:
            direction[f"{site.name}__bias"][neuron.unit_index] = (
                d_b - coeff * full_row[w_len:]
            ).reshape_as(direction[f"{site.name}__bias"][neuron.unit_index]).to(direction[f"{site.name}__bias"].dtype)

    return normalize_direction(direction)


def direction_curve(
    direction: Mapping[str, torch.Tensor],
    epsilon_values: Sequence[float],
    model: nn.Module,
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    eval_loader: DataLoader,
    site_specs: Sequence[SiteSpec],
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
    analyzed_weight_norm: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for epsilon in epsilon_values:
        delta = scaled_delta(direction, float(epsilon))
        accuracy = evaluate_with_delta(
            analyzer=analyzer,
            loader=eval_loader,
            site_specs=site_specs,
            delta=delta,
            device=device,
            autocast_dtype=autocast_dtype,
            use_channels_last=use_channels_last,
        )
        rows.append(
            {
                "epsilon_target": float(epsilon),
                "epsilon_fraction_target": float(epsilon) / float(max(analyzed_weight_norm, 1.0e-12)),
                "epsilon_observed": delta_global_norm(delta),
                "epsilon_fraction_observed": delta_global_norm(delta) / float(max(analyzed_weight_norm, 1.0e-12)),
                "test_accuracy": accuracy,
                "test_error": 1.0 - accuracy,
            }
        )
    return rows


def summarize_trials(trial_curves: Sequence[Sequence[Mapping[str, Any]]], x_key: str) -> list[dict[str, Any]]:
    if not trial_curves:
        return []
    num_points = len(trial_curves[0])
    rows: list[dict[str, Any]] = []
    for point_index in range(num_points):
        x_values = [float(curve[point_index][x_key]) for curve in trial_curves]
        accuracies = [float(curve[point_index]["test_accuracy"]) for curve in trial_curves]
        errors = [float(curve[point_index]["test_error"]) for curve in trial_curves]
        row: dict[str, Any] = {
            x_key: float(np.mean(x_values)),
            f"{x_key}_std": float(np.std(x_values)),
            "test_accuracy_mean": float(np.mean(accuracies)),
            "test_accuracy_std": float(np.std(accuracies)),
            "test_error_mean": float(np.mean(errors)),
            "test_error_std": float(np.std(errors)),
        }
        if "epsilon_observed" in trial_curves[0][point_index]:
            row["epsilon_observed"] = float(
                np.mean([float(curve[point_index]["epsilon_observed"]) for curve in trial_curves])
            )
        if "epsilon_fraction_observed" in trial_curves[0][point_index]:
            row["epsilon_fraction_observed"] = float(
                np.mean([float(curve[point_index]["epsilon_fraction_observed"]) for curve in trial_curves])
            )
        if "epsilon_target" in trial_curves[0][point_index]:
            row["epsilon_target"] = float(trial_curves[0][point_index]["epsilon_target"])
        if "epsilon_fraction_target" in trial_curves[0][point_index]:
            row["epsilon_fraction_target"] = float(trial_curves[0][point_index]["epsilon_fraction_target"])
        rows.append(row)
    return rows


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run_checkpoint(
    spec: CheckpointSpec,
    config: SuiteConfig,
    device_index: int,
) -> dict[str, Any]:
    seed_everything(config.seed + (spec.seed_index or 0) + device_index * 10000)
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = bool(config.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(config.use_tf32)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    autocast_dtype = resolve_dtype(config.autocast_dtype)

    log(f"[run] loading checkpoint family={spec.family} name={spec.name} device={device}")
    checkpoint = load_checkpoint(spec.path, device=device)
    runtime = config.family_cfg[spec.family]

    model, analyzer, activation = build_model_and_analyzer(
        spec=spec,
        checkpoint=checkpoint,
        device=device,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
    )
    site_specs = analyzer.site_specs()

    if spec.family == "ffnn":
        train_ds, test_ds, candidate_ds = build_ffnn_datasets(
            checkpoint_path=spec.path,
            checkpoint=checkpoint,
            runtime=runtime,
            seed=config.seed + (spec.seed_index or 0),
            stratified_subsets=config.stratified_subsets,
        )
    else:
        train_ds, test_ds, candidate_ds = build_resnet_datasets(
            checkpoint=checkpoint,
            runtime=runtime,
            seed=config.seed + (spec.seed_index or 0),
            stratified_subsets=config.stratified_subsets,
        )

    eval_loader = build_loader(test_ds, runtime.batch_size, runtime.num_workers, device)
    candidate_loader = build_loader(candidate_ds, runtime.batch_size, runtime.num_workers, device)

    clean_accuracy = evaluate_accuracy(
        analyzer=analyzer,
        loader=eval_loader,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
    )
    clean_error = 1.0 - clean_accuracy
    analyzed_weight_norm = module_weight_norm(site_specs)
    num_units = total_num_units(site_specs)
    epsilon_values = resolve_epsilon_schedule(config, analyzed_weight_norm)
    flip_counts = resolve_flip_schedule(config, num_units)

    log(f"[run] collecting margins/MI for {spec.name}")
    top_candidates, mi_counts, neuron_best = collect_candidates_and_mi(
        model=model,
        analyzer=analyzer,
        site_specs=site_specs,
        loader=candidate_loader,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
        candidate_pool_size=config.candidate_pool_size,
    )
    mi_ranked_neurons, mi_stats = build_mi_ranked_neurons(site_specs, mi_counts, neuron_best)
    efficiency_ranked_neurons = build_efficiency_ranked_neurons(site_specs, mi_counts)

    log(f"[run] random-weight curves for {spec.name}")
    random_trial_curves: list[list[dict[str, Any]]] = []
    for trial_index in range(config.random_trials):
        generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
        generator.manual_seed(config.seed + 1000 * (spec.seed_index or 0) + trial_index)
        direction = sample_random_direction(site_specs, generator=generator)
        random_trial_curves.append(
            direction_curve(
                direction=direction,
                epsilon_values=epsilon_values,
                model=model,
                analyzer=analyzer,
                eval_loader=eval_loader,
                site_specs=site_specs,
                device=device,
                autocast_dtype=autocast_dtype,
                use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
                analyzed_weight_norm=analyzed_weight_norm,
            )
        )
    random_weight_rows = summarize_trials(random_trial_curves, x_key="epsilon_fraction_observed")

    log(f"[run] targeted sign-flip curve for {spec.name}")
    targeted_rows = full_row_negation_curve(
        rankings=build_targeted_row_rankings(site_specs),
        site_specs=site_specs,
        eval_loader=eval_loader,
        analyzer=analyzer,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
        flip_counts=flip_counts,
        total_units=num_units,
        analyzed_weight_norm=analyzed_weight_norm,
    )

    log(f"[run] magnitude-only curves for {spec.name}")
    protected_neurons = mi_ranked_neurons[: min(len(mi_ranked_neurons), config.projection_constraint_count)]
    magnitude_trial_curves: list[list[dict[str, Any]]] = []
    for trial_index in range(config.magnitude_trials):
        generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
        generator.manual_seed(config.seed + 50000 + 1000 * (spec.seed_index or 0) + trial_index)
        direction = sample_random_direction(site_specs, generator=generator)
        safe_direction = build_row_projected_direction(
            base_direction=direction,
            protected_neurons=protected_neurons,
            site_specs=site_specs,
        )
        magnitude_trial_curves.append(
            direction_curve(
                direction=safe_direction,
                epsilon_values=epsilon_values,
                model=model,
                analyzer=analyzer,
                eval_loader=eval_loader,
                site_specs=site_specs,
                device=device,
                autocast_dtype=autocast_dtype,
                use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
                analyzed_weight_norm=analyzed_weight_norm,
            )
        )
    magnitude_only_rows = summarize_trials(magnitude_trial_curves, x_key="epsilon_fraction_observed")

    log(f"[run] MI-guided sign-flip curve for {spec.name}")
    mi_rows = full_row_negation_curve(
        rankings=mi_ranked_neurons,
        site_specs=site_specs,
        eval_loader=eval_loader,
        analyzer=analyzer,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
        flip_counts=flip_counts,
        total_units=num_units,
        analyzed_weight_norm=analyzed_weight_norm,
    )

    log(f"[run] efficiency-guided sign-flip curve for {spec.name}")
    efficiency_rows = full_row_negation_curve(
        rankings=efficiency_ranked_neurons,
        site_specs=site_specs,
        eval_loader=eval_loader,
        analyzer=analyzer,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=(config.resnet_channels_last and spec.family == "resnet"),
        flip_counts=flip_counts,
        total_units=num_units,
        analyzed_weight_norm=analyzed_weight_norm,
    )

    result = {
        "family": spec.family,
        "checkpoint": str(spec.path),
        "checkpoint_name": spec.name,
        "activation": activation,
        "seed_index": spec.seed_index,
        "device": str(device),
        "clean_accuracy": clean_accuracy,
        "clean_error": clean_error,
        "analyzed_weight_norm": analyzed_weight_norm,
        "num_units": num_units,
        "epsilon_values_absolute": epsilon_values,
        "epsilon_values_relative": [
            float(value) / float(max(analyzed_weight_norm, 1.0e-12))
            for value in epsilon_values
        ],
        "flip_counts_effective": flip_counts,
        "flip_fractions_effective": [
            float(value) / float(max(num_units, 1))
            for value in flip_counts
        ],
        "weight_scope": "hidden/site affine parameters are analyzed; hidden biases are included where present, classifier and non-site parameters are excluded",
        "resnet_unit_semantics": (
            "For ResNet checkpoints, each analyzed unit is an output channel row of a site affine map; "
            "row negation flips that channel's affine row globally."
        )
        if spec.family == "resnet"
        else "For FFNN checkpoints, analyzed units are hidden-neuron affine rows including bias.",
        "candidate_pool_size": len(top_candidates),
        "num_sites": len(site_specs),
        "site_names": [site.name for site in site_specs],
        "interventions": {
            "random_weight": {
                "description": "Random Gaussian direction normalized to global L2 norm over analyzed hidden/site affine parameters.",
                "results": random_weight_rows,
            },
            "targeted_sign_flip": {
                "description": "Full row negation ordered by smallest row norm (cheapest neurons first in epsilon budget).",
                "results": targeted_rows,
            },
            "magnitude_only": {
                "description": "Random direction with top-MI neuron row directions projected out, so protected neurons have zero component along their own affine row.",
                "results": magnitude_only_rows,
            },
            "mutual_information_sign_flip": {
                "description": "Full row negation ordered by highest neuron mutual information to labels.",
                "results": mi_rows,
            },
            "efficiency_sign_flip": {
                "description": "Full row negation ordered by mutual_information / row_norm (maximum information destroyed per unit epsilon budget).",
                "results": efficiency_rows,
            },
        },
        "mutual_information": mi_stats,
    }
    return result


def _worker_entry(
    worker_id: int,
    device_index: int,
    task_dicts: list[dict[str, Any]],
    config_path: str,
) -> None:
    config = load_config(Path(config_path))
    worker_outdir = config.outdir / "per_checkpoint"
    worker_outdir.mkdir(parents=True, exist_ok=True)
    for task_dict in task_dicts:
        spec = CheckpointSpec(
            family=str(task_dict["family"]),
            path=Path(task_dict["path"]),
            name=str(task_dict["name"]),
            activation=task_dict.get("activation"),
            seed_index=int(task_dict["seed_index"]) if task_dict.get("seed_index") is not None else None,
        )
        output_name = sanitize_name(f"{spec.family}_{spec.name}")
        try:
            result = run_checkpoint(spec=spec, config=config, device_index=device_index)
            save_json(worker_outdir / f"{output_name}.json", result)
            log(f"[worker {worker_id}] finished {spec.name}")
        except Exception as exc:  # pragma: no cover
            error_payload = {
                "family": spec.family,
                "checkpoint": str(spec.path),
                "checkpoint_name": spec.name,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            save_json(worker_outdir / f"{output_name}.error.json", error_payload)
            log(f"[worker {worker_id}] failed {spec.name}: {exc}")


def aggregate_outputs(outdir: Path) -> dict[str, Any]:
    per_checkpoint = outdir / "per_checkpoint"
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if not per_checkpoint.exists():
        return {"results": [], "errors": []}
    for path in sorted(per_checkpoint.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if path.name.endswith(".error.json"):
            errors.append(payload)
        else:
            results.append(payload)
    return {"results": results, "errors": errors}


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    config_path = resolve_config_path(argv)
    config = load_config(config_path)
    config.outdir.mkdir(parents=True, exist_ok=True)
    save_json(
        config.outdir / "resolved_config.json",
        {
            "config_path": str(config_path),
            "outdir": str(config.outdir),
            "seed": config.seed,
            "devices": config.devices,
            "epsilon_values": config.epsilon_values,
            "epsilon_relative_values": config.epsilon_relative_values,
            "flip_counts": config.flip_counts,
            "flip_fraction_values": config.flip_fraction_values,
            "checkpoints": [
                {
                    "family": spec.family,
                    "path": str(spec.path),
                    "name": spec.name,
                    "activation": spec.activation,
                    "seed_index": spec.seed_index,
                }
                for spec in config.checkpoints
            ],
        },
    )

    task_dicts = [
        {
            "family": spec.family,
            "path": str(spec.path),
            "name": spec.name,
            "activation": spec.activation,
            "seed_index": spec.seed_index,
        }
        for spec in config.checkpoints
    ]
    assignments: list[list[dict[str, Any]]] = [[] for _ in config.devices]
    for task_index, task in enumerate(task_dicts):
        assignments[task_index % len(config.devices)].append(task)

    if len(config.devices) == 1:
        _worker_entry(worker_id=0, device_index=config.devices[0], task_dicts=assignments[0], config_path=str(config_path))
    else:
        import torch.multiprocessing as mp

        processes: list[mp.Process] = []
        for worker_id, device_index in enumerate(config.devices):
            proc = mp.Process(
                target=_worker_entry,
                args=(worker_id, device_index, assignments[worker_id], str(config_path)),
            )
            proc.start()
            processes.append(proc)
        for proc in processes:
            proc.join()
        failures = [proc.exitcode for proc in processes if proc.exitcode not in (0, None)]
        if failures:
            log(f"[run] worker failures detected: {failures}")

    aggregated = aggregate_outputs(config.outdir)
    save_json(
        config.outdir / "combined_results.json",
        {
            "config_path": str(config_path),
            "outdir": str(config.outdir),
            "results": aggregated["results"],
            "errors": aggregated["errors"],
        },
    )
    log(
        f"[run] finished checkpoints={len(aggregated['results'])} errors={len(aggregated['errors'])} "
        f"outdir={config.outdir}"
    )
    return 0 if not aggregated["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
