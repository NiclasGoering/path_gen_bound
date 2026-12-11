from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from interventions.run_weight_intervention_suite import (
    FFNNForwardAnalyzer,
    ResNetForwardAnalyzer,
    SiteSpec,
    SiteBatchStats,
    _build_resnet_transforms,
    _bn_channel_scale,
    _mean_patch_features,
    build_ffnn_model_from_checkpoint,
    build_resnet_model_from_checkpoint_local,
    choose_subset_indices,
    expand_checkpoint_entry,
    infer_activation_from_name,
    load_checkpoint,
    load_split_indices,
    maybe_apply_indices,
    module_weight_norm,
    resolve_dtype,
    resolve_path,
    sanitize_name,
    total_num_units,
)
from interventions.run_weight_intervention_suite import AnalysisFFNN as InterventionFFNN
from FFNN_reg.gate_extraction import apply_activation


CONFIG_PATH = Path(__file__).with_name("sign_stability_bayes_suite.yaml")
DEFAULT_QUANTILE_SAMPLE_SIZE = 2_000_000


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
    eval_split: str
    eval_subset: int | None
    train_subset: int | None
    test_subset: int | None
    knn_train_subset: int | None


@dataclass
class SuiteConfig:
    outdir: Path
    seed: int
    devices: list[int]
    autocast_dtype: str
    use_tf32: bool
    resnet_channels_last: bool
    stratified_subsets: bool
    sigma_values: list[float]
    tau_values: list[float]
    num_mc_samples: int
    perturbation_chunk_size: int
    perturb_all_trainable: bool
    compute_last_layer_only_metrics: bool
    compute_layerwise_metrics: bool
    compute_class_reduced_active_constraints: bool
    compute_epsilon_bar: bool
    compute_sign_knn_if_available: bool
    compute_gate_bridge_metrics: bool
    knn_k: int
    knn_batch_size: int
    margin_weight_eps: float
    margin_quantile_sample_size: int
    z1_threshold_values: list[float]
    gate_margin_top_competitors: int
    store_clean_gate_metadata: bool
    family_cfg: dict[str, FamilyRuntimeConfig]
    checkpoints: list[CheckpointSpec]


@dataclass
class PerturbTarget:
    name: str
    tensor: nn.Parameter


@dataclass
class BatchCache:
    inputs_cpu: torch.Tensor
    labels_cpu: torch.Tensor
    clean_preds_cpu: torch.Tensor
    site_signs_cpu: dict[str, torch.Tensor]
    site_values_cpu: dict[str, torch.Tensor]
    gate_signs_cpu: torch.Tensor | None = None
    gate_abs_cpu: torch.Tensor | None = None
    clean_gate_label_cpu: torch.Tensor | None = None
    clean_gate_top_competitors_cpu: torch.Tensor | None = None
    clean_gate_margin_sign_cpu: torch.Tensor | None = None
    clean_gate_all_margin_signs_cpu: torch.Tensor | None = None
    clean_gate_min_margin_cpu: torch.Tensor | None = None
    clean_z1_cpu: torch.Tensor | None = None


@dataclass
class GateBridgeParams:
    scope: str
    notes: str
    num_classes: int
    nu_pos: torch.Tensor
    nu_neg: torch.Tensor
    var_pos: torch.Tensor
    var_neg: torch.Tensor


def _fraction_to_log10(value: float | None) -> float | None:
    if value is None or value <= 0.0:
        return None
    return _safe_float(math.log10(value))


def _head_weight_and_bias(model: nn.Module, family: str) -> tuple[torch.Tensor, torch.Tensor]:
    if family == "ffnn":
        if not hasattr(model, "output_layer"):
            raise ValueError("FFNN gate surrogate extraction failed: missing output_layer")
        head = model.output_layer
    elif family == "resnet":
        if not hasattr(model, "fc"):
            raise ValueError("ResNet gate surrogate extraction failed: missing fc classifier head")
        head = model.fc
    else:  # pragma: no cover
        raise ValueError(f"Unsupported family for gate surrogate extraction: {family}")
    if not isinstance(head, nn.Linear):
        raise TypeError(f"Expected linear classifier head, got {type(head).__name__}")
    bias = head.bias
    if bias is None:
        bias = torch.zeros(head.out_features, device=head.weight.device, dtype=head.weight.dtype)
    return head.weight, bias


def _gate_surrogate_scope_and_notes(spec: CheckpointSpec) -> tuple[str, str]:
    if spec.family == "ffnn":
        return (
            "final_hidden_layer",
            "Gate-only surrogate uses last hidden activations fed into output_layer with sign-conditioned clean eval magnitudes.",
        )
    return (
        "pre_classifier_representation",
        "Gate-only surrogate uses pooled pre-classifier representation fed into fc with sign-conditioned clean eval magnitudes.",
    )


def forward_with_gate_representation(
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    x: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, SiteBatchStats], torch.Tensor]:
    if isinstance(analyzer, FFNNForwardAnalyzer):
        hidden = x.reshape(x.size(0), -1)
        stats: dict[str, SiteBatchStats] = {}
        for layer_index, layer in enumerate(analyzer.model.hidden_layers):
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
            hidden = apply_activation(preactivation, analyzer.activation_name)
        logits = analyzer.model.output_layer(hidden)
        return logits, stats, hidden

    stats = {}
    stem_conv = analyzer.model.conv1(x)
    stem_preact = analyzer.model.bn1(stem_conv)
    stats["stem"] = SiteBatchStats(
        scalars=stem_preact.mean(dim=(2, 3)),
        base_features=_mean_patch_features(x, analyzer.model.conv1),
        feature_scale=_bn_channel_scale(analyzer.model.bn1).to(device=x.device, dtype=stem_preact.dtype),
    )
    hidden = analyzer.model.relu(stem_preact)
    hidden = analyzer.model.maxpool(hidden)

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(analyzer.model, layer_name)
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

    pooled = analyzer.model.avgpool(hidden)
    gate_repr = torch.flatten(pooled, 1)
    logits = analyzer.model.fc(gate_repr)
    return logits, stats, gate_repr


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"{timestamp} {message}", flush=True)


def resolve_config_path(argv: Sequence[str]) -> Path:
    if len(argv) > 2:
        raise ValueError("Usage: python run_sign_stability_bayes_suite.py [path/to/config.yaml]")
    if len(argv) == 2:
        return Path(argv[1]).resolve()
    return CONFIG_PATH


def _parse_optional_int(mapping: Mapping[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    return int(value) if value is not None else None


def _safe_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if math.isfinite(numeric):
        return numeric
    return None


def _json_dumpable(value: Any) -> Any:
    if isinstance(value, float):
        return _safe_float(value)
    if isinstance(value, dict):
        return {str(k): _json_dumpable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_dumpable(v) for v in value]
    return value


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_dumpable(dict(payload)), indent=2, sort_keys=True), encoding="utf-8")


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
        eval_split = str(family_entry.get("eval_split", "test")).strip().lower()
        if eval_split not in {"train", "test"}:
            raise ValueError("eval_split must be 'train' or 'test'")
        runtime = FamilyRuntimeConfig(
            batch_size=int(family_entry.get("batch_size", 1024)),
            num_workers=int(family_entry.get("num_workers", 4)),
            eval_split=eval_split,
            eval_subset=_parse_optional_int(family_entry, "eval_subset"),
            train_subset=_parse_optional_int(family_entry, "train_subset"),
            test_subset=_parse_optional_int(family_entry, "test_subset"),
            knn_train_subset=_parse_optional_int(family_entry, "knn_train_subset"),
        )
        family_cfg[family] = runtime
        checkpoints_raw = family_entry.get("checkpoints")
        if not isinstance(checkpoints_raw, list) or not checkpoints_raw:
            raise ValueError(f"family='{family}' must contain a non-empty checkpoints list")
        for entry in checkpoints_raw:
            if not isinstance(entry, Mapping):
                raise ValueError("checkpoint entries must be mappings")
            expanded = expand_checkpoint_entry(family, base_dir, entry)
            checkpoints.extend(
                CheckpointSpec(
                    family=item.family,
                    path=item.path,
                    name=item.name,
                    activation=item.activation,
                    seed_index=item.seed_index,
                )
                for item in expanded
            )

    sigma_values = sorted({float(value) for value in payload.get("sigma_values", [])})
    tau_values = sorted({float(value) for value in payload.get("tau_values", [])})
    if not sigma_values:
        sigma_values = [0.0, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2]
    if not tau_values:
        tau_values = [0.0, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2]
    if any(value < 0.0 for value in sigma_values):
        raise ValueError("sigma_values must be non-negative")
    if any(value < 0.0 for value in tau_values):
        raise ValueError("tau_values must be non-negative")
    z1_threshold_values = sorted({float(value) for value in payload.get("z1_threshold_values", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])})
    if any(value < 0.0 for value in z1_threshold_values):
        raise ValueError("z1_threshold_values must be non-negative")

    num_mc_samples = int(payload.get("num_mc_samples", 64))
    if num_mc_samples <= 0:
        raise ValueError("num_mc_samples must be positive")

    return SuiteConfig(
        outdir=resolve_path(base_dir, payload.get("outdir", ROOT_DIR / "interventions" / "results" / "sign_stability_bayes_suite")),
        seed=int(payload.get("seed", 42)),
        devices=[int(value) for value in payload.get("devices", [0])],
        autocast_dtype=str(payload.get("autocast_dtype", "bf16")),
        use_tf32=bool(payload.get("use_tf32", True)),
        resnet_channels_last=bool(payload.get("resnet_channels_last", True)),
        stratified_subsets=bool(payload.get("stratified_subsets", True)),
        sigma_values=sigma_values,
        tau_values=tau_values,
        num_mc_samples=num_mc_samples,
        perturbation_chunk_size=max(1, int(payload.get("perturbation_chunk_size", 1))),
        perturb_all_trainable=bool(payload.get("perturb_all_trainable", False)),
        compute_last_layer_only_metrics=bool(payload.get("compute_last_layer_only_metrics", True)),
        compute_layerwise_metrics=bool(payload.get("compute_layerwise_metrics", True)),
        compute_class_reduced_active_constraints=bool(payload.get("compute_class_reduced_active_constraints", True)),
        compute_epsilon_bar=bool(payload.get("compute_epsilon_bar", True)),
        compute_sign_knn_if_available=bool(payload.get("compute_sign_knn_if_available", False)),
        compute_gate_bridge_metrics=bool(payload.get("compute_gate_bridge_metrics", True)),
        knn_k=int(payload.get("knn_k", 5)),
        knn_batch_size=int(payload.get("knn_batch_size", 1024)),
        margin_weight_eps=float(payload.get("margin_weight_eps", 1.0e-4)),
        margin_quantile_sample_size=int(payload.get("margin_quantile_sample_size", DEFAULT_QUANTILE_SAMPLE_SIZE)),
        z1_threshold_values=z1_threshold_values,
        gate_margin_top_competitors=max(1, int(payload.get("gate_margin_top_competitors", 1))),
        store_clean_gate_metadata=bool(payload.get("store_clean_gate_metadata", True)),
        family_cfg=family_cfg,
        checkpoints=checkpoints,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def analyzed_parameter_count(site_specs: Sequence[SiteSpec]) -> int:
    total = 0
    for site in site_specs:
        total += int(site.weight.numel())
        if site.bias is not None:
            total += int(site.bias.numel())
    return total


def per_site_parameter_counts(site_specs: Sequence[SiteSpec]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for site in site_specs:
        count = int(site.weight.numel())
        if site.bias is not None:
            count += int(site.bias.numel())
        counts[site.name] = count
    return counts


def infer_seed_index(spec: CheckpointSpec, checkpoint: Mapping[str, Any]) -> int | None:
    if spec.seed_index is not None:
        return int(spec.seed_index)
    top_level = checkpoint.get("seed")
    if top_level is not None:
        return int(top_level)
    config = checkpoint.get("config")
    if isinstance(config, Mapping) and config.get("seed") is not None:
        return int(config["seed"])
    return None


def build_ffnn_model_from_any_checkpoint(checkpoint: Mapping[str, Any]) -> nn.Module:
    model_config = checkpoint.get("model_config")
    if isinstance(model_config, Mapping):
        return build_ffnn_model_from_checkpoint(checkpoint)

    state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint.get("model_state")
    if not isinstance(state, Mapping):
        raise ValueError("FFNN checkpoint is missing model_state_dict/state_dict/model_state")

    width = checkpoint.get("width") or checkpoint.get("hidden_dim")
    depth = checkpoint.get("depth")
    if width is None or depth is None:
        raise ValueError("FFNN checkpoint is missing width/depth information")
    model = InterventionFFNN(
        input_dim=int(checkpoint.get("input_dim", 3 * 32 * 32)),
        hidden_dim=int(width),
        depth=int(depth),
        activation=str(checkpoint.get("activation", "relu")),
        num_classes=int(checkpoint.get("num_classes", 10)),
    )
    model.load_state_dict(state)
    return model


def build_model_and_analyzer(
    spec: CheckpointSpec,
    checkpoint: Mapping[str, Any],
    device: torch.device,
    use_channels_last: bool,
) -> tuple[nn.Module, FFNNForwardAnalyzer | ResNetForwardAnalyzer, str]:
    if spec.family == "ffnn":
        model = build_ffnn_model_from_any_checkpoint(checkpoint).to(device)
        model.eval()
        analyzer = FFNNForwardAnalyzer(model)
        return model, analyzer, analyzer.activation_name

    model = build_resnet_model_from_checkpoint_local(checkpoint, device=device)
    if use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    analyzer = ResNetForwardAnalyzer(model)
    return model, analyzer, analyzer.activation_name


def _build_gate_stab_ffnn_bases(dataset_name: str, data_root: Path) -> tuple[Dataset, Dataset]:
    from paper2_randomexp.gate_stab.run import get_dataset_config

    ds_cfg = get_dataset_config(dataset_name)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(ds_cfg["mean"], ds_cfg["std"]),
        ]
    )
    train_ds = ds_cfg["train_ctor"](
        root=str(data_root),
        download=True,
        transform=transform,
        **ds_cfg["train_kwargs"],
    )
    test_ds = ds_cfg["test_ctor"](
        root=str(data_root),
        download=True,
        transform=transform,
        **ds_cfg["test_kwargs"],
    )
    return train_ds, test_ds


def _build_ffnn_bases(checkpoint_path: Path, checkpoint: Mapping[str, Any]) -> tuple[Dataset, Dataset]:
    checkpoint_config = checkpoint.get("config")
    if isinstance(checkpoint_config, Mapping):
        dataset_name = str(checkpoint_config.get("dataset", "svhn")).strip().lower()
        data_root = resolve_path(checkpoint_path.parent, checkpoint_config.get("data_root", ROOT_DIR / "data"))
        tensor = transforms.ToTensor()
        if dataset_name == "mnist":
            train_base = datasets.MNIST(root=str(data_root), train=True, transform=tensor, download=True)
            test_base = datasets.MNIST(root=str(data_root), train=False, transform=tensor, download=True)
        elif dataset_name == "svhn":
            train_base = datasets.SVHN(root=str(data_root), split="train", transform=tensor, download=True)
            test_base = datasets.SVHN(root=str(data_root), split="test", transform=tensor, download=True)
        else:
            raise ValueError("FFNN_reg-style checkpoints currently support dataset='mnist' or 'svhn'")
        train_indices, test_indices = load_split_indices(checkpoint_path, checkpoint)
        return maybe_apply_indices(train_base, train_indices), maybe_apply_indices(test_base, test_indices)

    dataset_name = str(checkpoint.get("dataset", "svhn")).strip().lower()
    data_root = resolve_path(checkpoint_path.parent, checkpoint.get("data_root", ROOT_DIR / "data"))
    if dataset_name not in {"svhn", "cifar10"}:
        raise ValueError(f"Unsupported gate_stab FFNN dataset: {dataset_name}")
    return _build_gate_stab_ffnn_bases(dataset_name, data_root)


def _build_resnet_bases(checkpoint: Mapping[str, Any]) -> tuple[Dataset, Dataset]:
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("ResNet checkpoint is missing a config mapping")
    dataset_name = str(checkpoint_config.get("dataset", "cifar10")).strip().lower()
    data_root = resolve_path(ROOT_DIR, checkpoint_config.get("data_root", ROOT_DIR / "data"))
    train_tf, test_tf = _build_resnet_transforms(dataset_name)
    if dataset_name == "mnist":
        train_base = datasets.MNIST(root=str(data_root), train=True, transform=test_tf, download=True)
        test_base = datasets.MNIST(root=str(data_root), train=False, transform=test_tf, download=True)
    elif dataset_name == "svhn":
        train_base = datasets.SVHN(root=str(data_root), split="train", transform=test_tf, download=True)
        test_base = datasets.SVHN(root=str(data_root), split="test", transform=test_tf, download=True)
    elif dataset_name == "cifar10":
        train_base = datasets.CIFAR10(root=str(data_root), train=True, transform=test_tf, download=True)
        test_base = datasets.CIFAR10(root=str(data_root), train=False, transform=test_tf, download=True)
    else:
        raise ValueError("Unsupported ResNet dataset. Expected one of: mnist, svhn, cifar10")
    return train_base, test_base


def _subset_dataset(dataset: Dataset, subset_size: int | None, seed: int, stratified: bool) -> Dataset:
    indices = choose_subset_indices(dataset, subset_size, seed, stratified)
    return Subset(dataset, indices)


def build_analysis_datasets(
    spec: CheckpointSpec,
    checkpoint: Mapping[str, Any],
    runtime: FamilyRuntimeConfig,
    seed: int,
    stratified_subsets: bool,
) -> tuple[Dataset, Dataset]:
    if spec.family == "ffnn":
        train_base, test_base = _build_ffnn_bases(spec.path, checkpoint)
    else:
        train_base, test_base = _build_resnet_bases(checkpoint)

    train_ds = _subset_dataset(train_base, runtime.train_subset, seed + 11, stratified_subsets)
    test_ds = _subset_dataset(test_base, runtime.test_subset, seed + 17, stratified_subsets)

    if runtime.eval_split == "train":
        eval_source = train_ds
        eval_seed = seed + 23
    else:
        eval_source = test_ds
        eval_seed = seed + 29
    eval_ds = _subset_dataset(eval_source, runtime.eval_subset, eval_seed, stratified_subsets)
    return train_ds, eval_ds


def build_loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def materialize_eval_batches(loader: DataLoader, *, use_channels_last: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.contiguous(memory_format=torch.channels_last) if use_channels_last and batch_x.dim() == 4 else batch_x.contiguous()
        batches.append((batch_x, batch_y.contiguous()))
    return batches


def _sample_tensor_for_quantiles(flat: torch.Tensor, sample_size: int) -> torch.Tensor:
    flat = flat.reshape(-1)
    if flat.numel() == 0:
        return flat.to(dtype=torch.float32)
    if sample_size <= 0 or flat.numel() <= sample_size:
        return flat.to(dtype=torch.float32)
    step = max(1, math.ceil(flat.numel() / sample_size))
    return flat[::step].to(dtype=torch.float32)


def summarize_margin_values(flat: torch.Tensor, sample_size: int) -> dict[str, float | None]:
    flat = flat.reshape(-1)
    if flat.numel() == 0:
        return {
            "mean_signed_margin": None,
            "median_signed_margin": None,
            "p01_signed_margin": None,
            "p05_signed_margin": None,
            "p10_signed_margin": None,
        }
    sampled = _sample_tensor_for_quantiles(flat, sample_size)
    quantiles = torch.quantile(
        sampled,
        torch.tensor([0.01, 0.05, 0.10, 0.50], dtype=torch.float32),
    )
    return {
        "mean_signed_margin": _safe_float(flat.to(dtype=torch.float32).mean().item()),
        "median_signed_margin": _safe_float(quantiles[3].item()),
        "p01_signed_margin": _safe_float(quantiles[0].item()),
        "p05_signed_margin": _safe_float(quantiles[1].item()),
        "p10_signed_margin": _safe_float(quantiles[2].item()),
    }


def _site_value_tensor(batch_caches: Sequence[BatchCache], site_name: str) -> torch.Tensor:
    return torch.cat([batch.site_values_cpu[site_name] for batch in batch_caches], dim=0)


def _site_sign_tensor(batch_caches: Sequence[BatchCache], site_name: str) -> torch.Tensor:
    return torch.cat([batch.site_signs_cpu[site_name] for batch in batch_caches], dim=0)


def _all_labels(batch_caches: Sequence[BatchCache]) -> torch.Tensor:
    return torch.cat([batch.labels_cpu for batch in batch_caches], dim=0)


def _all_clean_preds(batch_caches: Sequence[BatchCache]) -> torch.Tensor:
    return torch.cat([batch.clean_preds_cpu for batch in batch_caches], dim=0)


def _all_gate_signs(batch_caches: Sequence[BatchCache]) -> torch.Tensor:
    tensors = [batch.gate_signs_cpu for batch in batch_caches if batch.gate_signs_cpu is not None]
    if not tensors:
        raise RuntimeError("Gate bridge cache is missing clean gate sign tensors")
    return torch.cat(tensors, dim=0)


def _all_gate_abs(batch_caches: Sequence[BatchCache]) -> torch.Tensor:
    tensors = [batch.gate_abs_cpu for batch in batch_caches if batch.gate_abs_cpu is not None]
    if not tensors:
        raise RuntimeError("Gate bridge cache is missing clean gate magnitude tensors")
    return torch.cat(tensors, dim=0)


def prepare_gate_bridge_params(
    batch_caches: Sequence[BatchCache],
    spec: CheckpointSpec,
) -> GateBridgeParams:
    gate_signs = _all_gate_signs(batch_caches).to(dtype=torch.bool)
    gate_abs = _all_gate_abs(batch_caches).to(dtype=torch.float32)
    pos_mask = gate_signs.to(dtype=torch.float32)
    neg_mask = (~gate_signs).to(dtype=torch.float32)
    abs_sq = gate_abs.square()

    pos_counts = pos_mask.sum(dim=0)
    neg_counts = neg_mask.sum(dim=0)
    pos_sums = (gate_abs * pos_mask).sum(dim=0)
    neg_sums = (gate_abs * neg_mask).sum(dim=0)
    pos_sq_sums = (abs_sq * pos_mask).sum(dim=0)
    neg_sq_sums = (abs_sq * neg_mask).sum(dim=0)

    nu_pos = torch.where(pos_counts > 0, pos_sums / pos_counts.clamp_min(1.0), torch.zeros_like(pos_sums))
    nu_neg = torch.where(neg_counts > 0, neg_sums / neg_counts.clamp_min(1.0), torch.zeros_like(neg_sums))
    var_pos = torch.where(
        pos_counts > 0,
        pos_sq_sums / pos_counts.clamp_min(1.0) - nu_pos.square(),
        torch.zeros_like(pos_sq_sums),
    ).clamp_min_(0.0)
    var_neg = torch.where(
        neg_counts > 0,
        neg_sq_sums / neg_counts.clamp_min(1.0) - nu_neg.square(),
        torch.zeros_like(neg_sq_sums),
    ).clamp_min_(0.0)
    scope, notes = _gate_surrogate_scope_and_notes(spec)
    return GateBridgeParams(
        scope=scope,
        notes=notes,
        num_classes=0,
        nu_pos=nu_pos,
        nu_neg=nu_neg,
        var_pos=var_pos,
        var_neg=var_neg,
    )


def gate_params_to_device(params: GateBridgeParams, device: torch.device) -> GateBridgeParams:
    return GateBridgeParams(
        scope=params.scope,
        notes=params.notes,
        num_classes=params.num_classes,
        nu_pos=params.nu_pos.to(device=device, dtype=torch.float32),
        nu_neg=params.nu_neg.to(device=device, dtype=torch.float32),
        var_pos=params.var_pos.to(device=device, dtype=torch.float32),
        var_neg=params.var_neg.to(device=device, dtype=torch.float32),
    )


def compute_gate_surrogate_batch(
    gate_signs: torch.Tensor,
    params: GateBridgeParams,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor,
    *,
    top_competitors: int,
    z1_eps: float,
) -> dict[str, torch.Tensor]:
    signs_bool = gate_signs.to(dtype=torch.bool)
    signed_expected = torch.where(
        signs_bool,
        params.nu_pos.unsqueeze(0),
        -params.nu_neg.unsqueeze(0),
    )
    cond_var = torch.where(signs_bool, params.var_pos.unsqueeze(0), params.var_neg.unsqueeze(0))
    gate_logits = signed_expected @ head_weight.transpose(0, 1) + head_bias.unsqueeze(0)
    gate_label = gate_logits.argmax(dim=1)
    batch_size, num_classes = gate_logits.shape
    selected_k = min(max(1, int(top_competitors)), max(num_classes - 1, 1))
    logit_at_gate = gate_logits.gather(1, gate_label.unsqueeze(1))
    masked_logits = gate_logits.clone()
    masked_logits.scatter_(1, gate_label.unsqueeze(1), float("-inf"))
    top_comp = torch.topk(masked_logits, k=selected_k, dim=1).indices
    selected_margins = logit_at_gate - gate_logits.gather(1, top_comp)
    selected_margin_signs = selected_margins >= 0.0
    min_margin = (logit_at_gate.squeeze(1) - masked_logits.max(dim=1).values).to(dtype=torch.float32)
    all_margin_preserved = min_margin >= 0.0

    z1_min = torch.full((batch_size,), float("inf"), device=gate_logits.device, dtype=torch.float32)
    for competitor in range(num_classes):
        valid = gate_label != competitor
        if not bool(valid.any()):
            continue
        weight_diff = head_weight[gate_label] - head_weight[competitor].unsqueeze(0)
        sigma_pair = torch.sqrt((weight_diff.square() * cond_var).sum(dim=1).clamp_min(float(z1_eps)))
        margin = logit_at_gate.squeeze(1) - gate_logits[:, competitor]
        z1_pair = margin.abs().to(dtype=torch.float32) / sigma_pair.to(dtype=torch.float32)
        z1_min = torch.where(valid, torch.minimum(z1_min, z1_pair), z1_min)
    z1_min = torch.where(torch.isfinite(z1_min), z1_min, torch.zeros_like(z1_min))

    return {
        "gate_logits": gate_logits,
        "gate_label": gate_label,
        "top_competitors": top_comp,
        "selected_margin_signs": selected_margin_signs,
        "min_margin": min_margin,
        "z1": z1_min,
        "all_margin_preserved": all_margin_preserved,
    }


def populate_clean_gate_metadata(
    batch_caches: Sequence[BatchCache],
    gate_params: GateBridgeParams,
    head_weight_cpu: torch.Tensor,
    head_bias_cpu: torch.Tensor,
    *,
    top_competitors: int,
) -> None:
    for batch in batch_caches:
        if batch.gate_signs_cpu is None:
            raise RuntimeError("Gate bridge cache is missing clean gate signs")
        gate_stats = compute_gate_surrogate_batch(
            batch.gate_signs_cpu.to(dtype=torch.bool),
            gate_params,
            head_weight_cpu,
            head_bias_cpu,
            top_competitors=top_competitors,
            z1_eps=1.0e-8,
        )
        batch.clean_gate_label_cpu = gate_stats["gate_label"].to(device="cpu", dtype=torch.long)
        batch.clean_gate_top_competitors_cpu = gate_stats["top_competitors"].to(device="cpu", dtype=torch.long)
        batch.clean_gate_margin_sign_cpu = gate_stats["selected_margin_signs"].to(device="cpu", dtype=torch.bool)
        batch.clean_gate_all_margin_signs_cpu = gate_stats["all_margin_preserved"].to(device="cpu", dtype=torch.bool).unsqueeze(1)
        batch.clean_gate_min_margin_cpu = gate_stats["min_margin"].to(device="cpu", dtype=torch.float32)
        batch.clean_z1_cpu = gate_stats["z1"].to(device="cpu", dtype=torch.float32)


def build_clean_gate_summary(
    batch_caches: Sequence[BatchCache],
    z1_threshold_values: Sequence[float],
    *,
    gate_scope: str,
    gate_notes: str,
    sample_size: int,
) -> dict[str, Any]:
    labels = _all_labels(batch_caches)
    clean_preds = _all_clean_preds(batch_caches)
    clean_gate_labels = torch.cat(
        [batch.clean_gate_label_cpu for batch in batch_caches if batch.clean_gate_label_cpu is not None],
        dim=0,
    )
    clean_gate_margins = torch.cat(
        [batch.clean_gate_min_margin_cpu for batch in batch_caches if batch.clean_gate_min_margin_cpu is not None],
        dim=0,
    )
    clean_z1 = torch.cat(
        [batch.clean_z1_cpu for batch in batch_caches if batch.clean_z1_cpu is not None],
        dim=0,
    )
    clean_gate_accuracy = float((clean_gate_labels == labels).to(dtype=torch.float32).mean().item())
    if not (0.0 <= clean_gate_accuracy <= 1.0):
        raise AssertionError(f"clean_gate_accuracy out of bounds: {clean_gate_accuracy}")
    clean_gate_vs_full_agreement = float((clean_gate_labels == clean_preds).to(dtype=torch.float32).mean().item())
    return {
        "clean_gate_accuracy": _safe_float(clean_gate_accuracy),
        "clean_gate_vs_full_agreement": _safe_float(clean_gate_vs_full_agreement),
        "clean_z1_summary": summarize_margin_values(clean_z1, sample_size),
        "clean_gate_margin_summary": summarize_margin_values(clean_gate_margins, sample_size),
        "z1_fraction_above_thresholds": [
            {
                "threshold": float(threshold),
                "fraction": _safe_float((clean_z1 >= float(threshold)).to(dtype=torch.float32).mean().item()),
            }
            for threshold in z1_threshold_values
        ],
        "gate_surrogate_scope": gate_scope,
        "gate_surrogate_notes": gate_notes,
    }


def compute_margin_summaries(
    batch_caches: Sequence[BatchCache],
    site_specs: Sequence[SiteSpec],
    tau_values: Sequence[float],
    *,
    compute_class_reduced: bool,
    compute_epsilon_bar: bool,
    sample_size: int,
) -> dict[str, Any]:
    labels = _all_labels(batch_caches)
    unique_labels = sorted(int(value) for value in labels.unique(sorted=True).tolist())
    site_unit_counts = {site.name: int(site.weight.shape[0]) for site in site_specs}

    by_site_summary: dict[str, Any] = {}
    d_active_global_counts = {float(tau): 0 for tau in tau_values}
    d_active_by_site: dict[str, list[dict[str, Any]]] = {}
    class_reduced: dict[str, Any] = {}

    global_total_pairs = 0
    global_sum = 0.0
    global_quantile_samples: list[torch.Tensor] = []

    epsilon_bar_total_mismatches = 0
    epsilon_bar_total_pairs = 0
    epsilon_bar_by_site: dict[str, float | None] = {}

    for site in site_specs:
        site_values = _site_value_tensor(batch_caches, site.name)
        site_flat = site_values.reshape(-1)
        site_pairs = int(site_flat.numel())
        global_total_pairs += site_pairs
        global_sum += float(site_flat.to(dtype=torch.float32).sum().item())
        global_quantile_samples.append(_sample_tensor_for_quantiles(site_flat, max(1, sample_size // max(len(site_specs), 1))))

        site_summary = summarize_margin_values(site_flat, sample_size)
        by_site_summary[site.name] = site_summary

        site_d_active_rows: list[dict[str, Any]] = []
        for tau in tau_values:
            count = int((site_flat <= float(tau)).sum().item())
            d_active_global_counts[float(tau)] += count
            site_d_active_rows.append(
                {
                    "tau": float(tau),
                    "count": count,
                    "fraction": _safe_float(count / float(max(site_pairs, 1))),
                    "log10_fraction": _fraction_to_log10(count / float(max(site_pairs, 1))),
                    "num_pairs": site_pairs,
                }
            )
        d_active_by_site[site.name] = site_d_active_rows

        if compute_class_reduced:
            site_classes: dict[str, Any] = {}
            for class_index in unique_labels:
                class_mask = labels == class_index
                class_values = site_values[class_mask].reshape(-1)
                site_classes[str(class_index)] = summarize_margin_values(class_values, sample_size)
            class_reduced[site.name] = site_classes

        if compute_epsilon_bar:
            site_signs = _site_sign_tensor(batch_caches, site.name)
            unit_count = int(site_signs.shape[1]) if site_signs.ndim == 2 else 0
            mismatch_count = 0
            for class_index in unique_labels:
                class_mask = labels == class_index
                class_signs = site_signs[class_mask]
                if class_signs.numel() == 0:
                    continue
                centroid = (class_signs.to(dtype=torch.int32).sum(dim=0) * 2) >= int(class_signs.shape[0])
                mismatches = torch.logical_xor(class_signs, centroid.unsqueeze(0)).sum()
                mismatch_count += int(mismatches.item())
            total_pairs = int(site_signs.shape[0]) * unit_count
            epsilon_bar_total_mismatches += mismatch_count
            epsilon_bar_total_pairs += total_pairs
            epsilon_bar_by_site[site.name] = _safe_float(mismatch_count / float(max(total_pairs, 1)))

    global_quantile_source = torch.cat(global_quantile_samples, dim=0) if global_quantile_samples else torch.empty(0, dtype=torch.float32)
    global_quantiles = summarize_margin_values(global_quantile_source, sample_size)
    global_quantiles["mean_signed_margin"] = _safe_float(global_sum / float(max(global_total_pairs, 1)))

    d_active_global = [
        {
            "tau": float(tau),
            "count": int(d_active_global_counts[float(tau)]),
            "fraction": _safe_float(d_active_global_counts[float(tau)] / float(max(global_total_pairs, 1))),
            "log10_fraction": _fraction_to_log10(d_active_global_counts[float(tau)] / float(max(global_total_pairs, 1))),
            "num_pairs": global_total_pairs,
        }
        for tau in tau_values
    ]

    epsilon_bar_payload: dict[str, Any] = {}
    if compute_epsilon_bar:
        last_site_name = site_specs[-1].name
        epsilon_bar_payload = {
            "global": _safe_float(epsilon_bar_total_mismatches / float(max(epsilon_bar_total_pairs, 1))),
            "last_layer": epsilon_bar_by_site.get(last_site_name),
            "by_site": epsilon_bar_by_site,
        }

    result: dict[str, Any] = {
        "global": global_quantiles,
        "by_site": by_site_summary,
        "d_active": d_active_global,
        "d_active_by_site": d_active_by_site,
    }
    if compute_class_reduced:
        result["class_reduced"] = class_reduced
    if compute_epsilon_bar:
        result["epsilon_bar"] = epsilon_bar_payload
    return result


def convert_margins_to_weights(batch_caches: Sequence[BatchCache], margin_weight_eps: float) -> float:
    total_weight = 0.0
    eps = float(margin_weight_eps)
    for batch in batch_caches:
        for site_name, margins in list(batch.site_values_cpu.items()):
            weights = torch.reciprocal(margins.to(dtype=torch.float32).clamp_min(eps)).to(dtype=torch.float16)
            total_weight += float(weights.to(dtype=torch.float32).sum().item())
            batch.site_values_cpu[site_name] = weights
    return total_weight


def run_clean_cache(
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    eval_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    site_specs: Sequence[SiteSpec],
    device: torch.device,
    autocast_dtype: torch.dtype,
    *,
    use_channels_last: bool,
) -> tuple[list[BatchCache], float, float]:
    clean_correct = 0
    clean_total = 0
    batch_caches: list[BatchCache] = []

    with torch.inference_mode():
        for batch_x_cpu, batch_y_cpu in eval_batches:
            batch_x = batch_x_cpu.to(device, non_blocking=True)
            if use_channels_last and batch_x.dim() == 4:
                batch_x = batch_x.contiguous(memory_format=torch.channels_last)
            batch_y = batch_y_cpu.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
                logits, site_stats, gate_repr = forward_with_gate_representation(analyzer, batch_x)

            preds = logits.argmax(dim=1)
            clean_correct += int((preds == batch_y).sum().item())
            clean_total += int(batch_y.numel())

            site_signs_cpu: dict[str, torch.Tensor] = {}
            site_values_cpu: dict[str, torch.Tensor] = {}
            for site in site_specs:
                scalars = site_stats[site.name].scalars.detach()
                site_signs_cpu[site.name] = (scalars > 0).to(device="cpu", dtype=torch.bool)
                site_values_cpu[site.name] = scalars.abs().to(device="cpu", dtype=torch.float16)

            batch_caches.append(
                BatchCache(
                    inputs_cpu=batch_x_cpu,
                    labels_cpu=batch_y_cpu.to(dtype=torch.long, device="cpu"),
                    clean_preds_cpu=preds.to(device="cpu", dtype=torch.long),
                    site_signs_cpu=site_signs_cpu,
                    site_values_cpu=site_values_cpu,
                    gate_signs_cpu=(gate_repr > 0).to(device="cpu", dtype=torch.bool),
                    gate_abs_cpu=gate_repr.abs().to(device="cpu", dtype=torch.float16),
                )
            )

    clean_accuracy = float(clean_correct) / float(max(clean_total, 1))
    return batch_caches, clean_accuracy, 1.0 - clean_accuracy


def perturb_targets_from_sites(site_specs: Sequence[SiteSpec]) -> list[PerturbTarget]:
    targets: list[PerturbTarget] = []
    for site in site_specs:
        targets.append(PerturbTarget(name=site.name, tensor=site.weight))
        if site.bias is not None:
            targets.append(PerturbTarget(name=f"{site.name}__bias", tensor=site.bias))
    return targets


def perturb_targets_from_model(model: nn.Module) -> list[PerturbTarget]:
    return [PerturbTarget(name=name, tensor=param) for name, param in model.named_parameters() if param.requires_grad]


def perturb_parameter_count(targets: Sequence[PerturbTarget]) -> int:
    return int(sum(int(target.tensor.numel()) for target in targets))


def sample_gaussian_noise(
    targets: Sequence[PerturbTarget],
    sigma: float,
    generator: torch.Generator,
) -> list[torch.Tensor]:
    sigma_value = float(sigma)
    return [
        torch.randn(target.tensor.shape, device=target.tensor.device, dtype=target.tensor.dtype, generator=generator) * sigma_value
        for target in targets
    ]


def apply_noise(targets: Sequence[PerturbTarget], deltas: Sequence[torch.Tensor], sign: float) -> None:
    with torch.no_grad():
        for target, delta in zip(targets, deltas, strict=True):
            target.tensor.add_(delta, alpha=sign)


def _standard_error(values: Sequence[float | None]) -> float | None:
    clean = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))], dtype=np.float64)
    if clean.size <= 1:
        return 0.0 if clean.size == 1 else None
    return float(clean.std(ddof=1) / math.sqrt(clean.size))


def _stddev(values: Sequence[float | None]) -> float | None:
    clean = np.asarray([float(value) for value in values if value is not None and math.isfinite(float(value))], dtype=np.float64)
    if clean.size <= 1:
        return 0.0 if clean.size == 1 else None
    return float(clean.std(ddof=1))


def make_sigma_zero_result(
    *,
    sigma: float,
    clean_accuracy: float,
    site_specs: Sequence[SiteSpec],
    num_examples: int,
    total_units: int,
    compute_last_layer_only_metrics: bool,
    compute_layerwise_metrics: bool,
    compute_gate_bridge_metrics: bool,
    z1_threshold_values: Sequence[float],
    clean_gate_summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    last_site_name = site_specs[-1].name
    v_sign_by_site = {site.name: 1.0 for site in site_specs} if compute_layerwise_metrics else {}
    flip_fraction_by_site = {site.name: 0.0 for site in site_specs} if compute_layerwise_metrics else {}
    clean_z1_thresholds = []
    clean_gate_agreement = None
    if compute_gate_bridge_metrics and clean_gate_summary is not None:
        threshold_lookup = {
            float(item["threshold"]): _safe_float(item.get("fraction"))
            for item in clean_gate_summary.get("z1_fraction_above_thresholds", [])
        }
        clean_z1_thresholds = [
            {"threshold": float(threshold), "fraction": threshold_lookup.get(float(threshold))}
            for threshold in z1_threshold_values
        ]
        clean_gate_agreement = _safe_float(clean_gate_summary.get("clean_gate_vs_full_agreement"))
    result = {
        "sigma": float(sigma),
        "num_mc_samples": 1,
        "v_sign_full": 1.0,
        "v_sign_last": 1.0 if compute_last_layer_only_metrics else None,
        "last_site_name": last_site_name if compute_last_layer_only_metrics else None,
        "v_sign_by_site": v_sign_by_site,
        "v_gibbs": float(clean_accuracy),
        "v_pred_stability": 1.0,
        "v_mag_pred_given_sign": 1.0,
        "v_acc_given_sign": float(clean_accuracy),
        "product_lower_bound_pred": 1.0,
        "product_lower_bound_acc": float(clean_accuracy),
        "gap_gibbs_vs_product_pred": float(clean_accuracy) - 1.0,
        "gap_gibbs_vs_product_acc": 0.0,
        "gap_pred_stability_vs_product_pred": 0.0,
        "conditioning_examples_count": int(num_examples),
        "conditioning_fraction": 1.0,
        "conditioning_counts": {
            "gate_label": int(num_examples) if compute_gate_bridge_metrics else None,
            "margin_sign": int(num_examples) if compute_gate_bridge_metrics else None,
            "full_sign": int(num_examples),
        },
        "flip_fraction_full": 0.0,
        "flip_fraction_by_site": flip_fraction_by_site,
        "weighted_flip_fraction_margin": 0.0,
        "noisy_sign_knn_accuracy": None,
        "stddev": {
            "v_sign_full": 0.0,
            "v_gibbs": 0.0,
            "v_pred_stability": 0.0,
            "v_mag_pred_given_sign": 0.0,
            "v_gate_label": 0.0 if compute_gate_bridge_metrics else None,
            "v_gate_margin_sign": 0.0 if compute_gate_bridge_metrics else None,
            "v_full_given_gate_label": 0.0 if compute_gate_bridge_metrics else None,
            "v_acc_given_gate_label": 0.0 if compute_gate_bridge_metrics else None,
        },
        "stderr": {
            "v_sign_full": 0.0,
            "v_gibbs": 0.0,
            "v_pred_stability": 0.0,
            "v_mag_pred_given_sign": 0.0,
            "v_gate_label": 0.0 if compute_gate_bridge_metrics else None,
            "v_gate_margin_sign": 0.0 if compute_gate_bridge_metrics else None,
            "v_full_given_gate_label": 0.0 if compute_gate_bridge_metrics else None,
            "v_acc_given_gate_label": 0.0 if compute_gate_bridge_metrics else None,
        },
        "num_defined_v_mag_samples": 1,
        "expected_flipped_bits": 0,
        "total_bits_per_sample": int(num_examples * total_units),
    }
    if compute_gate_bridge_metrics:
        result.update(
            {
                "v_gate_label": 1.0,
                "v_gate_margin_sign": 1.0,
                "v_gate_margin_sign_all_competitors": 1.0,
                "v_full_given_gate_label": 1.0,
                "v_acc_given_gate_label": float(clean_accuracy),
                "v_full_given_margin_sign": 1.0,
                "v_acc_given_margin_sign": float(clean_accuracy),
                "product_gate_label_pred": 1.0,
                "product_gate_label_acc": float(clean_accuracy),
                "product_margin_sign_pred": 1.0,
                "product_margin_sign_acc": float(clean_accuracy),
                "gap_gibbs_vs_gate_label_acc": 0.0,
                "gap_gibbs_vs_margin_sign_acc": 0.0,
                "v_gate_full_agreement_noisy": clean_gate_agreement,
                "v_z1_ge_thresholds": clean_z1_thresholds,
            }
        )
        for item in clean_z1_thresholds:
            threshold = float(item["threshold"])
            key = f"v_z1_ge_{threshold:g}"
            result["stddev"][key] = 0.0
            result["stderr"][key] = 0.0
        if result["v_gate_label"] != 1.0:
            raise AssertionError("sigma=0 must preserve clean gate labels exactly")
    else:
        result.update(
            {
                "v_gate_label": None,
                "v_gate_margin_sign": None,
                "v_gate_margin_sign_all_competitors": None,
                "v_full_given_gate_label": None,
                "v_acc_given_gate_label": None,
                "v_full_given_margin_sign": None,
                "v_acc_given_margin_sign": None,
                "product_gate_label_pred": None,
                "product_gate_label_acc": None,
                "product_margin_sign_pred": None,
                "product_margin_sign_acc": None,
                "gap_gibbs_vs_gate_label_acc": None,
                "gap_gibbs_vs_margin_sign_acc": None,
                "v_gate_full_agreement_noisy": None,
                "v_z1_ge_thresholds": [],
            }
        )
    return result


def evaluate_sigma(
    sigma: float,
    *,
    analyzer: FFNNForwardAnalyzer | ResNetForwardAnalyzer,
    eval_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    batch_caches: Sequence[BatchCache],
    site_specs: Sequence[SiteSpec],
    perturb_targets: Sequence[PerturbTarget],
    device: torch.device,
    autocast_dtype: torch.dtype,
    use_channels_last: bool,
    num_mc_samples: int,
    perturbation_chunk_size: int,
    clean_accuracy: float,
    compute_last_layer_only_metrics: bool,
    compute_layerwise_metrics: bool,
    compute_gate_bridge_metrics: bool,
    total_weight_sum: float,
    gate_params: GateBridgeParams | None,
    head_weight: torch.Tensor | None,
    head_bias: torch.Tensor | None,
    z1_threshold_values: Sequence[float],
    gate_margin_top_competitors: int,
    clean_gate_summary: Mapping[str, Any] | None,
    worker_seed: int,
    sigma_index: int,
) -> dict[str, Any]:
    num_examples = sum(int(batch.labels_cpu.numel()) for batch in batch_caches)
    total_units = total_num_units(site_specs)
    if float(sigma) == 0.0:
        result = make_sigma_zero_result(
            sigma=float(sigma),
            clean_accuracy=clean_accuracy,
            site_specs=site_specs,
            num_examples=num_examples,
            total_units=total_units,
            compute_last_layer_only_metrics=compute_last_layer_only_metrics,
            compute_layerwise_metrics=compute_layerwise_metrics,
            compute_gate_bridge_metrics=compute_gate_bridge_metrics,
            z1_threshold_values=z1_threshold_values,
            clean_gate_summary=clean_gate_summary,
        )
        if result["v_sign_full"] != 1.0 or result["v_pred_stability"] != 1.0:
            raise AssertionError("sigma=0 degenerate case must preserve sign code and predictions exactly")
        if compute_gate_bridge_metrics and result["v_gate_label"] != 1.0:
            raise AssertionError("sigma=0 must preserve clean gate labels exactly")
        return result

    if compute_gate_bridge_metrics and (gate_params is None or head_weight is None or head_bias is None):
        raise RuntimeError("Gate bridge metrics requested but gate surrogate parameters were not prepared")

    generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
    generator.manual_seed(int(worker_seed + 100_000 * (sigma_index + 1)))

    last_site_name = site_specs[-1].name
    site_unit_counts = {site.name: int(site.weight.shape[0]) for site in site_specs}
    threshold_values = [float(value) for value in z1_threshold_values]

    full_preserved_total = 0
    last_preserved_total = 0
    per_site_preserved_total = {site.name: 0 for site in site_specs}
    noisy_accuracy_total = 0
    pred_stability_total = 0
    sign_condition_total = 0
    pred_given_sign_total = 0
    acc_given_sign_total = 0
    flipped_bits_total = 0
    per_site_flipped_bits_total = {site.name: 0 for site in site_specs}
    weighted_flipped_total = 0.0
    gate_label_total = 0
    gate_margin_total = 0
    gate_margin_all_total = 0
    gate_label_condition_total = 0
    gate_full_given_label_total = 0
    gate_acc_given_label_total = 0
    margin_sign_condition_total = 0
    gate_full_given_margin_total = 0
    gate_acc_given_margin_total = 0
    gate_full_agreement_noisy_total = 0
    z1_threshold_totals = {threshold: 0 for threshold in threshold_values}

    sample_v_sign: list[float] = []
    sample_v_gibbs: list[float] = []
    sample_v_pred_stability: list[float] = []
    sample_v_mag: list[float | None] = []
    sample_v_gate_label: list[float | None] = []
    sample_v_gate_margin_sign: list[float | None] = []
    sample_v_gate_margin_all: list[float | None] = []
    sample_v_full_given_gate_label: list[float | None] = []
    sample_v_acc_given_gate_label: list[float | None] = []
    sample_v_full_given_margin_sign: list[float | None] = []
    sample_v_acc_given_margin_sign: list[float | None] = []
    sample_v_gate_full_agreement_noisy: list[float | None] = []
    sample_v_z1_ge = {threshold: [] for threshold in threshold_values}

    for chunk_start in range(0, num_mc_samples, perturbation_chunk_size):
        chunk_end = min(chunk_start + perturbation_chunk_size, num_mc_samples)
        for sample_index in range(chunk_start, chunk_end):
            deltas = sample_gaussian_noise(perturb_targets, sigma=float(sigma), generator=generator)
            sample_full_preserved = 0
            sample_last_preserved = 0
            sample_noisy_accuracy = 0
            sample_pred_stability = 0
            sample_sign_condition = 0
            sample_pred_given_sign = 0
            sample_gate_label = 0
            sample_gate_margin = 0
            sample_gate_margin_all = 0
            sample_gate_label_condition = 0
            sample_gate_full_given_label = 0
            sample_gate_acc_given_label = 0
            sample_margin_sign_condition = 0
            sample_gate_full_given_margin = 0
            sample_gate_acc_given_margin = 0
            sample_gate_full_agreement_noisy = 0
            sample_z1_threshold_counts = {threshold: 0 for threshold in threshold_values}

            apply_noise(perturb_targets, deltas, sign=1.0)
            try:
                with torch.inference_mode():
                    for (batch_x_cpu, _), batch_cache in zip(eval_batches, batch_caches, strict=True):
                        batch_x = batch_x_cpu.to(device, non_blocking=True)
                        if use_channels_last and batch_x.dim() == 4:
                            batch_x = batch_x.contiguous(memory_format=torch.channels_last)
                        labels = batch_cache.labels_cpu.to(device, non_blocking=True)
                        clean_preds = batch_cache.clean_preds_cpu.to(device, non_blocking=True)

                        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=(device.type == "cuda")):
                            logits, site_stats, gate_repr = forward_with_gate_representation(analyzer, batch_x)

                        noisy_preds = logits.argmax(dim=1)
                        noisy_accuracy_mask = noisy_preds == labels
                        pred_stability_mask = noisy_preds == clean_preds
                        sample_noisy_accuracy += int(noisy_accuracy_mask.sum().item())
                        sample_pred_stability += int(pred_stability_mask.sum().item())

                        full_equal = torch.ones(labels.shape[0], dtype=torch.bool, device=device)
                        last_equal = None

                        for site in site_specs:
                            noisy_signs = site_stats[site.name].scalars > 0
                            clean_signs = batch_cache.site_signs_cpu[site.name].to(device, non_blocking=True)
                            sign_equal = noisy_signs.eq(clean_signs)
                            example_equal = sign_equal.all(dim=1)
                            full_equal &= example_equal
                            per_site_preserved_total[site.name] += int(example_equal.sum().item())
                            if site.name == last_site_name:
                                last_equal = example_equal

                            flipped_bits = int((~sign_equal).sum().item())
                            flipped_bits_total += flipped_bits
                            per_site_flipped_bits_total[site.name] += flipped_bits

                            weights = batch_cache.site_values_cpu[site.name].to(device, non_blocking=True, dtype=torch.float32)
                            weighted_flipped_total += float((weights * (~sign_equal).to(dtype=torch.float32)).sum().item())

                        sample_full_preserved += int(full_equal.sum().item())
                        full_preserved_total += int(full_equal.sum().item())
                        condition_count = int(full_equal.sum().item())
                        sign_condition_total += condition_count
                        sample_sign_condition += condition_count
                        pred_given = pred_stability_mask & full_equal
                        pred_given_count = int(pred_given.sum().item())
                        sample_pred_given_sign += pred_given_count
                        pred_given_sign_total += pred_given_count
                        acc_given_sign_total += int((noisy_accuracy_mask & full_equal).sum().item())

                        if last_equal is not None:
                            sample_last_preserved += int(last_equal.sum().item())
                            last_preserved_total += int(last_equal.sum().item())

                        if compute_gate_bridge_metrics:
                            gate_signs = gate_repr > 0
                            noisy_gate = compute_gate_surrogate_batch(
                                gate_signs,
                                gate_params,
                                head_weight,
                                head_bias,
                                top_competitors=gate_margin_top_competitors,
                                z1_eps=1.0e-8,
                            )
                            clean_gate_label = batch_cache.clean_gate_label_cpu.to(device, non_blocking=True)
                            clean_top_competitors = batch_cache.clean_gate_top_competitors_cpu.to(device, non_blocking=True)
                            label_logits = noisy_gate["gate_logits"].gather(1, clean_gate_label.unsqueeze(1))
                            selected_margin_mask = (
                                label_logits - noisy_gate["gate_logits"].gather(1, clean_top_competitors)
                            ).ge(0.0).all(dim=1)
                            masked_clean_gate_logits = noisy_gate["gate_logits"].clone()
                            masked_clean_gate_logits.scatter_(1, clean_gate_label.unsqueeze(1), float("-inf"))
                            all_margin_mask = label_logits.squeeze(1) >= masked_clean_gate_logits.max(dim=1).values
                            gate_label_mask = noisy_gate["gate_label"] == clean_gate_label
                            gate_full_agreement_mask = noisy_preds == noisy_gate["gate_label"]

                            sample_gate_label += int(gate_label_mask.sum().item())
                            gate_label_total += int(gate_label_mask.sum().item())
                            sample_gate_margin += int(selected_margin_mask.sum().item())
                            gate_margin_total += int(selected_margin_mask.sum().item())
                            sample_gate_margin_all += int(all_margin_mask.sum().item())
                            gate_margin_all_total += int(all_margin_mask.sum().item())
                            sample_gate_full_agreement_noisy += int(gate_full_agreement_mask.sum().item())
                            gate_full_agreement_noisy_total += int(gate_full_agreement_mask.sum().item())

                            gate_label_condition_total += int(gate_label_mask.sum().item())
                            sample_gate_label_condition += int(gate_label_mask.sum().item())
                            gate_full_given_label_total += int((pred_stability_mask & gate_label_mask).sum().item())
                            sample_gate_full_given_label += int((pred_stability_mask & gate_label_mask).sum().item())
                            gate_acc_given_label_total += int((noisy_accuracy_mask & gate_label_mask).sum().item())
                            sample_gate_acc_given_label += int((noisy_accuracy_mask & gate_label_mask).sum().item())

                            margin_sign_condition_total += int(selected_margin_mask.sum().item())
                            sample_margin_sign_condition += int(selected_margin_mask.sum().item())
                            gate_full_given_margin_total += int((pred_stability_mask & selected_margin_mask).sum().item())
                            sample_gate_full_given_margin += int((pred_stability_mask & selected_margin_mask).sum().item())
                            gate_acc_given_margin_total += int((noisy_accuracy_mask & selected_margin_mask).sum().item())
                            sample_gate_acc_given_margin += int((noisy_accuracy_mask & selected_margin_mask).sum().item())

                            noisy_z1 = noisy_gate["z1"]
                            for threshold in threshold_values:
                                above = int((noisy_z1 >= threshold).sum().item())
                                sample_z1_threshold_counts[threshold] += above
                                z1_threshold_totals[threshold] += above
            finally:
                apply_noise(perturb_targets, deltas, sign=-1.0)

            sample_v_sign.append(sample_full_preserved / float(max(num_examples, 1)))
            sample_v_gibbs.append(sample_noisy_accuracy / float(max(num_examples, 1)))
            sample_v_pred_stability.append(sample_pred_stability / float(max(num_examples, 1)))
            if sample_sign_condition > 0:
                sample_v_mag.append(sample_pred_given_sign / float(sample_sign_condition))
            else:
                sample_v_mag.append(None)
            if compute_gate_bridge_metrics:
                sample_v_gate_label.append(sample_gate_label / float(max(num_examples, 1)))
                sample_v_gate_margin_sign.append(sample_gate_margin / float(max(num_examples, 1)))
                sample_v_gate_margin_all.append(sample_gate_margin_all / float(max(num_examples, 1)))
                sample_v_gate_full_agreement_noisy.append(sample_gate_full_agreement_noisy / float(max(num_examples, 1)))
                sample_v_full_given_gate_label.append(
                    None if sample_gate_label_condition == 0 else sample_gate_full_given_label / float(sample_gate_label_condition)
                )
                sample_v_acc_given_gate_label.append(
                    None if sample_gate_label_condition == 0 else sample_gate_acc_given_label / float(sample_gate_label_condition)
                )
                sample_v_full_given_margin_sign.append(
                    None if sample_margin_sign_condition == 0 else sample_gate_full_given_margin / float(sample_margin_sign_condition)
                )
                sample_v_acc_given_margin_sign.append(
                    None if sample_margin_sign_condition == 0 else sample_gate_acc_given_margin / float(sample_margin_sign_condition)
                )
                for threshold in threshold_values:
                    sample_v_z1_ge[threshold].append(sample_z1_threshold_counts[threshold] / float(max(num_examples, 1)))
            noisy_accuracy_total += sample_noisy_accuracy
            pred_stability_total += sample_pred_stability

    v_sign_full = full_preserved_total / float(max(num_mc_samples * num_examples, 1))
    v_sign_last = None
    if compute_last_layer_only_metrics:
        v_sign_last = last_preserved_total / float(max(num_mc_samples * num_examples, 1))
    v_sign_by_site = {}
    if compute_layerwise_metrics:
        v_sign_by_site = {
            site.name: per_site_preserved_total[site.name] / float(max(num_mc_samples * num_examples, 1))
            for site in site_specs
        }
    v_gibbs = noisy_accuracy_total / float(max(num_mc_samples * num_examples, 1))
    v_pred_stability = pred_stability_total / float(max(num_mc_samples * num_examples, 1))
    v_mag = None if sign_condition_total == 0 else pred_given_sign_total / float(sign_condition_total)
    v_acc_given_sign = None if sign_condition_total == 0 else acc_given_sign_total / float(sign_condition_total)
    product_lower_bound_pred = None if v_mag is None else v_sign_full * v_mag
    product_lower_bound_acc = None if v_acc_given_sign is None else v_sign_full * v_acc_given_sign
    gap_gibbs_vs_product_pred = None if product_lower_bound_pred is None else v_gibbs - product_lower_bound_pred
    gap_gibbs_vs_product_acc = None if product_lower_bound_acc is None else v_gibbs - product_lower_bound_acc
    gap_pred_stability_vs_product_pred = None if product_lower_bound_pred is None else v_pred_stability - product_lower_bound_pred
    flip_fraction_full = flipped_bits_total / float(max(num_mc_samples * num_examples * total_units, 1))
    flip_fraction_by_site = {}
    if compute_layerwise_metrics:
        flip_fraction_by_site = {
            site.name: per_site_flipped_bits_total[site.name]
            / float(max(num_mc_samples * num_examples * site_unit_counts[site.name], 1))
            for site in site_specs
        }
    weighted_flip_fraction_margin = None
    if total_weight_sum > 0.0:
        weighted_flip_fraction_margin = weighted_flipped_total / float(num_mc_samples * total_weight_sum)

    v_gate_label = None
    v_gate_margin_sign = None
    v_gate_margin_sign_all_competitors = None
    v_full_given_gate_label = None
    v_acc_given_gate_label = None
    v_full_given_margin_sign = None
    v_acc_given_margin_sign = None
    product_gate_label_pred = None
    product_gate_label_acc = None
    product_margin_sign_pred = None
    product_margin_sign_acc = None
    gap_gibbs_vs_gate_label_acc = None
    gap_gibbs_vs_margin_sign_acc = None
    v_gate_full_agreement_noisy = None
    v_z1_ge_thresholds: list[dict[str, Any]] = []

    if compute_gate_bridge_metrics:
        total_pairs = float(max(num_mc_samples * num_examples, 1))
        v_gate_label = gate_label_total / total_pairs
        v_gate_margin_sign = gate_margin_total / total_pairs
        v_gate_margin_sign_all_competitors = gate_margin_all_total / total_pairs
        v_full_given_gate_label = None if gate_label_condition_total == 0 else gate_full_given_label_total / float(gate_label_condition_total)
        v_acc_given_gate_label = None if gate_label_condition_total == 0 else gate_acc_given_label_total / float(gate_label_condition_total)
        v_full_given_margin_sign = None if margin_sign_condition_total == 0 else gate_full_given_margin_total / float(margin_sign_condition_total)
        v_acc_given_margin_sign = None if margin_sign_condition_total == 0 else gate_acc_given_margin_total / float(margin_sign_condition_total)
        product_gate_label_pred = None if v_full_given_gate_label is None else v_gate_label * v_full_given_gate_label
        product_gate_label_acc = None if v_acc_given_gate_label is None else v_gate_label * v_acc_given_gate_label
        product_margin_sign_pred = None if v_full_given_margin_sign is None else v_gate_margin_sign * v_full_given_margin_sign
        product_margin_sign_acc = None if v_acc_given_margin_sign is None else v_gate_margin_sign * v_acc_given_margin_sign
        gap_gibbs_vs_gate_label_acc = None if product_gate_label_acc is None else v_gibbs - product_gate_label_acc
        gap_gibbs_vs_margin_sign_acc = None if product_margin_sign_acc is None else v_gibbs - product_margin_sign_acc
        v_gate_full_agreement_noisy = gate_full_agreement_noisy_total / total_pairs
        v_z1_ge_thresholds = [
            {"threshold": float(threshold), "fraction": _safe_float(z1_threshold_totals[threshold] / total_pairs)}
            for threshold in threshold_values
        ]

    result = {
        "sigma": float(sigma),
        "num_mc_samples": int(num_mc_samples),
        "v_sign_full": _safe_float(v_sign_full),
        "v_sign_last": _safe_float(v_sign_last),
        "last_site_name": last_site_name if compute_last_layer_only_metrics else None,
        "v_sign_by_site": {name: _safe_float(value) for name, value in v_sign_by_site.items()},
        "v_gibbs": _safe_float(v_gibbs),
        "v_pred_stability": _safe_float(v_pred_stability),
        "v_mag_pred_given_sign": _safe_float(v_mag),
        "v_acc_given_sign": _safe_float(v_acc_given_sign),
        "product_lower_bound_pred": _safe_float(product_lower_bound_pred),
        "product_lower_bound_acc": _safe_float(product_lower_bound_acc),
        "gap_gibbs_vs_product_pred": _safe_float(gap_gibbs_vs_product_pred),
        "gap_gibbs_vs_product_acc": _safe_float(gap_gibbs_vs_product_acc),
        "gap_pred_stability_vs_product_pred": _safe_float(gap_pred_stability_vs_product_pred),
        "conditioning_examples_count": int(sign_condition_total),
        "conditioning_fraction": _safe_float(sign_condition_total / float(max(num_mc_samples * num_examples, 1))),
        "conditioning_counts": {
            "gate_label": int(gate_label_condition_total) if compute_gate_bridge_metrics else None,
            "margin_sign": int(margin_sign_condition_total) if compute_gate_bridge_metrics else None,
            "full_sign": int(sign_condition_total),
        },
        "flip_fraction_full": _safe_float(flip_fraction_full),
        "flip_fraction_by_site": {name: _safe_float(value) for name, value in flip_fraction_by_site.items()},
        "weighted_flip_fraction_margin": _safe_float(weighted_flip_fraction_margin),
        "v_gate_label": _safe_float(v_gate_label),
        "v_gate_margin_sign": _safe_float(v_gate_margin_sign),
        "v_gate_margin_sign_all_competitors": _safe_float(v_gate_margin_sign_all_competitors),
        "v_full_given_gate_label": _safe_float(v_full_given_gate_label),
        "v_acc_given_gate_label": _safe_float(v_acc_given_gate_label),
        "v_full_given_margin_sign": _safe_float(v_full_given_margin_sign),
        "v_acc_given_margin_sign": _safe_float(v_acc_given_margin_sign),
        "product_gate_label_pred": _safe_float(product_gate_label_pred),
        "product_gate_label_acc": _safe_float(product_gate_label_acc),
        "product_margin_sign_pred": _safe_float(product_margin_sign_pred),
        "product_margin_sign_acc": _safe_float(product_margin_sign_acc),
        "gap_gibbs_vs_gate_label_acc": _safe_float(gap_gibbs_vs_gate_label_acc),
        "gap_gibbs_vs_margin_sign_acc": _safe_float(gap_gibbs_vs_margin_sign_acc),
        "v_gate_full_agreement_noisy": _safe_float(v_gate_full_agreement_noisy),
        "v_z1_ge_thresholds": v_z1_ge_thresholds,
        "noisy_sign_knn_accuracy": None,
        "stddev": {
            "v_sign_full": _stddev(sample_v_sign),
            "v_gibbs": _stddev(sample_v_gibbs),
            "v_pred_stability": _stddev(sample_v_pred_stability),
            "v_mag_pred_given_sign": _stddev(sample_v_mag),
            "v_gate_label": _stddev(sample_v_gate_label),
            "v_gate_margin_sign": _stddev(sample_v_gate_margin_sign),
            "v_full_given_gate_label": _stddev(sample_v_full_given_gate_label),
            "v_acc_given_gate_label": _stddev(sample_v_acc_given_gate_label),
        },
        "stderr": {
            "v_sign_full": _standard_error(sample_v_sign),
            "v_gibbs": _standard_error(sample_v_gibbs),
            "v_pred_stability": _standard_error(sample_v_pred_stability),
            "v_mag_pred_given_sign": _standard_error(sample_v_mag),
            "v_gate_label": _standard_error(sample_v_gate_label),
            "v_gate_margin_sign": _standard_error(sample_v_gate_margin_sign),
            "v_full_given_gate_label": _standard_error(sample_v_full_given_gate_label),
            "v_acc_given_gate_label": _standard_error(sample_v_acc_given_gate_label),
        },
        "num_defined_v_mag_samples": int(sum(value is not None for value in sample_v_mag)),
        "expected_flipped_bits": int(flipped_bits_total),
        "total_bits_per_sample": int(num_examples * total_units),
    }
    if compute_gate_bridge_metrics:
        for threshold in threshold_values:
            key = f"v_z1_ge_{threshold:g}"
            result["stddev"][key] = _stddev(sample_v_z1_ge[threshold])
            result["stderr"][key] = _standard_error(sample_v_z1_ge[threshold])
    return result


def checkpoint_metadata(
    spec: CheckpointSpec,
    checkpoint: Mapping[str, Any],
    activation: str,
) -> dict[str, Any]:
    config = checkpoint.get("config")
    architecture = None
    dataset = None
    parameterization = checkpoint.get("parameterization")
    width = checkpoint.get("width")
    depth = checkpoint.get("depth")
    if isinstance(config, Mapping):
        architecture = config.get("architecture")
        dataset = config.get("dataset", dataset)
        if parameterization is None:
            parameterization = config.get("parameterization")
        if width is None:
            model_config = checkpoint.get("model_config")
            if isinstance(model_config, Mapping):
                width = model_config.get("hidden_dim")
                depth = model_config.get("depth", depth)
    else:
        dataset = checkpoint.get("dataset")
    return {
        "family": spec.family,
        "checkpoint": str(spec.path),
        "checkpoint_name": spec.name,
        "activation": activation,
        "seed_index": infer_seed_index(spec, checkpoint),
        "architecture": None if architecture is None else str(architecture),
        "dataset": None if dataset is None else str(dataset),
        "parameterization": None if parameterization is None else str(parameterization),
        "width": int(width) if width is not None else None,
        "depth": int(depth) if depth is not None else None,
    }


def run_checkpoint(
    spec: CheckpointSpec,
    config: SuiteConfig,
    device_index: int,
    worker_id: int,
) -> dict[str, Any]:
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = bool(config.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(config.use_tf32)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    autocast_dtype = resolve_dtype(config.autocast_dtype)
    runtime = config.family_cfg[spec.family]
    use_channels_last = bool(config.resnet_channels_last and spec.family == "resnet")

    start_time = time.time()
    log(f"[run] loading checkpoint family={spec.family} name={spec.name} device={device}")
    checkpoint = load_checkpoint(spec.path, device=device)
    seed_index = infer_seed_index(spec, checkpoint) or 0
    checkpoint_seed = config.seed + 1000 * worker_id + 17 * max(device_index, 0) + 97 * int(seed_index)
    seed_everything(checkpoint_seed)
    model, analyzer, activation = build_model_and_analyzer(
        spec=spec,
        checkpoint=checkpoint,
        device=device,
        use_channels_last=use_channels_last,
    )
    site_specs = analyzer.site_specs()
    analyzed_weight_norm = module_weight_norm(site_specs)
    analyzed_param_count = analyzed_parameter_count(site_specs)
    total_units = total_num_units(site_specs)

    _, eval_ds = build_analysis_datasets(
        spec=spec,
        checkpoint=checkpoint,
        runtime=runtime,
        seed=config.seed + (infer_seed_index(spec, checkpoint) or 0),
        stratified_subsets=config.stratified_subsets,
    )
    eval_loader = build_loader(eval_ds, runtime.batch_size, runtime.num_workers, device)
    eval_batches = materialize_eval_batches(eval_loader, use_channels_last=use_channels_last)
    num_eval_examples = int(sum(batch_y.numel() for _, batch_y in eval_batches))
    if num_eval_examples == 0:
        raise ValueError("Resolved eval dataset is empty")

    log(f"[clean] {spec.name} materialized {num_eval_examples} eval examples")
    batch_caches, clean_accuracy, clean_error = run_clean_cache(
        analyzer=analyzer,
        eval_batches=eval_batches,
        site_specs=site_specs,
        device=device,
        autocast_dtype=autocast_dtype,
        use_channels_last=use_channels_last,
    )

    sign_margin_summary = compute_margin_summaries(
        batch_caches=batch_caches,
        site_specs=site_specs,
        tau_values=config.tau_values,
        compute_class_reduced=config.compute_class_reduced_active_constraints,
        compute_epsilon_bar=config.compute_epsilon_bar,
        sample_size=config.margin_quantile_sample_size,
    )
    total_weight_sum = convert_margins_to_weights(batch_caches, config.margin_weight_eps)
    head_weight, head_bias = _head_weight_and_bias(model, spec.family)
    head_weight_cpu = head_weight.detach().to(device="cpu", dtype=torch.float32)
    head_bias_cpu = head_bias.detach().to(device="cpu", dtype=torch.float32)
    gate_params: GateBridgeParams | None = None
    clean_gate_summary: dict[str, Any] | None = None
    if config.compute_gate_bridge_metrics:
        gate_params_cpu = prepare_gate_bridge_params(batch_caches, spec)
        gate_params_cpu.num_classes = int(head_weight_cpu.shape[0])
        populate_clean_gate_metadata(
            batch_caches,
            gate_params_cpu,
            head_weight_cpu,
            head_bias_cpu,
            top_competitors=config.gate_margin_top_competitors,
        )
        gate_params = gate_params_to_device(gate_params_cpu, device)
        clean_gate_summary = build_clean_gate_summary(
            batch_caches,
            config.z1_threshold_values,
            gate_scope=gate_params_cpu.scope,
            gate_notes=gate_params_cpu.notes,
            sample_size=config.margin_quantile_sample_size,
        )
    else:
        gate_params = None

    perturb_targets = (
        perturb_targets_from_model(model)
        if config.perturb_all_trainable
        else perturb_targets_from_sites(site_specs)
    )
    perturbed_param_count = perturb_parameter_count(perturb_targets)

    noise_results: list[dict[str, Any]] = []
    for sigma_index, sigma in enumerate(config.sigma_values):
        log(f"[noise] {spec.name} sigma={sigma:.3e}")
        noise_results.append(
            evaluate_sigma(
                sigma=float(sigma),
                analyzer=analyzer,
                eval_batches=eval_batches,
                batch_caches=batch_caches,
                site_specs=site_specs,
                perturb_targets=perturb_targets,
                device=device,
                autocast_dtype=autocast_dtype,
                use_channels_last=use_channels_last,
                num_mc_samples=config.num_mc_samples,
                perturbation_chunk_size=config.perturbation_chunk_size,
                clean_accuracy=clean_accuracy,
                compute_last_layer_only_metrics=config.compute_last_layer_only_metrics,
                compute_layerwise_metrics=config.compute_layerwise_metrics,
                compute_gate_bridge_metrics=config.compute_gate_bridge_metrics,
                total_weight_sum=total_weight_sum,
                gate_params=gate_params,
                head_weight=head_weight.detach().to(device=device, dtype=torch.float32),
                head_bias=head_bias.detach().to(device=device, dtype=torch.float32),
                z1_threshold_values=config.z1_threshold_values,
                gate_margin_top_competitors=config.gate_margin_top_competitors,
                clean_gate_summary=clean_gate_summary,
                worker_seed=checkpoint_seed,
                sigma_index=sigma_index,
            )
        )

    result = {
        **checkpoint_metadata(spec, checkpoint, activation),
        "device": str(device),
        "elapsed_sec": _safe_float(time.time() - start_time),
        "analysis_scope": {
            "perturbed_params": (
                "all_trainable_parameters"
                if config.perturb_all_trainable
                else "analyzed_hidden_site_affine_only"
            ),
            "sign_definition": (
                "FFNN hidden-layer affine preactivation sign per analyzed hidden layer"
                if spec.family == "ffnn"
                else "Current intervention-suite ResNet site scalar sign: spatially averaged stem/branch/output site scalars"
            ),
            "num_mc_samples": int(config.num_mc_samples),
            "sigma_values": [float(value) for value in config.sigma_values],
            "tau_values": [float(value) for value in config.tau_values],
            "eval_split": runtime.eval_split,
            "eval_examples": int(num_eval_examples),
            "batch_size": int(runtime.batch_size),
            "autocast_dtype": config.autocast_dtype,
            "use_tf32": bool(config.use_tf32),
            "resnet_channels_last": bool(use_channels_last),
            "compute_last_layer_only_metrics": bool(config.compute_last_layer_only_metrics),
            "compute_layerwise_metrics": bool(config.compute_layerwise_metrics),
            "compute_class_reduced_active_constraints": bool(config.compute_class_reduced_active_constraints),
            "compute_epsilon_bar": bool(config.compute_epsilon_bar),
            "compute_sign_knn_if_available": bool(config.compute_sign_knn_if_available),
            "compute_gate_bridge_metrics": bool(config.compute_gate_bridge_metrics),
            "knn_k": int(config.knn_k),
            "knn_batch_size": int(config.knn_batch_size),
            "margin_weight_eps": float(config.margin_weight_eps),
            "margin_quantile_sample_size": int(config.margin_quantile_sample_size),
            "z1_threshold_values": [float(value) for value in config.z1_threshold_values],
            "gate_margin_top_competitors": int(config.gate_margin_top_competitors),
            "store_clean_gate_metadata": bool(config.store_clean_gate_metadata),
            "perturbation_chunk_size": int(config.perturbation_chunk_size),
            "perturbed_parameter_count": int(perturbed_param_count),
        },
        "clean": {
            "accuracy": _safe_float(clean_accuracy),
            "error": _safe_float(clean_error),
            "analyzed_parameter_count": int(analyzed_param_count),
            "perturbed_parameter_count": int(perturbed_param_count),
            "analyzed_weight_norm": _safe_float(analyzed_weight_norm),
            "num_sites": int(len(site_specs)),
            "site_names": [site.name for site in site_specs],
            "total_num_units": int(total_units),
            "per_site_parameter_counts": per_site_parameter_counts(site_specs),
        },
        "sign_margin_summary": sign_margin_summary,
        "clean_gate_summary": clean_gate_summary
        if clean_gate_summary is not None
        else {
            "clean_gate_accuracy": None,
            "clean_gate_vs_full_agreement": None,
            "clean_z1_summary": {},
            "clean_gate_margin_summary": {},
            "z1_fraction_above_thresholds": [],
            "gate_surrogate_scope": None,
            "gate_surrogate_notes": "disabled by config",
        },
        "noise_results": noise_results,
    }

    del batch_caches
    del eval_batches
    del eval_loader
    del eval_ds
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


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
            result = run_checkpoint(spec=spec, config=config, device_index=device_index, worker_id=worker_id)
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


def resolved_config_payload(config: SuiteConfig, config_path: Path) -> dict[str, Any]:
    return {
        "config_path": str(config_path),
        "outdir": str(config.outdir),
        "seed": int(config.seed),
        "devices": [int(value) for value in config.devices],
        "autocast_dtype": config.autocast_dtype,
        "use_tf32": bool(config.use_tf32),
        "resnet_channels_last": bool(config.resnet_channels_last),
        "stratified_subsets": bool(config.stratified_subsets),
        "sigma_values": [float(value) for value in config.sigma_values],
        "tau_values": [float(value) for value in config.tau_values],
        "num_mc_samples": int(config.num_mc_samples),
        "perturbation_chunk_size": int(config.perturbation_chunk_size),
        "perturb_all_trainable": bool(config.perturb_all_trainable),
        "compute_last_layer_only_metrics": bool(config.compute_last_layer_only_metrics),
        "compute_layerwise_metrics": bool(config.compute_layerwise_metrics),
        "compute_class_reduced_active_constraints": bool(config.compute_class_reduced_active_constraints),
        "compute_epsilon_bar": bool(config.compute_epsilon_bar),
        "compute_sign_knn_if_available": bool(config.compute_sign_knn_if_available),
        "compute_gate_bridge_metrics": bool(config.compute_gate_bridge_metrics),
        "knn_k": int(config.knn_k),
        "knn_batch_size": int(config.knn_batch_size),
        "margin_weight_eps": float(config.margin_weight_eps),
        "margin_quantile_sample_size": int(config.margin_quantile_sample_size),
        "z1_threshold_values": [float(value) for value in config.z1_threshold_values],
        "gate_margin_top_competitors": int(config.gate_margin_top_competitors),
        "store_clean_gate_metadata": bool(config.store_clean_gate_metadata),
        "families": {
            family: {
                "batch_size": runtime.batch_size,
                "num_workers": runtime.num_workers,
                "eval_split": runtime.eval_split,
                "eval_subset": runtime.eval_subset,
                "train_subset": runtime.train_subset,
                "test_subset": runtime.test_subset,
                "knn_train_subset": runtime.knn_train_subset,
            }
            for family, runtime in config.family_cfg.items()
        },
        "checkpoints": [
            {
                "family": spec.family,
                "path": str(spec.path),
                "name": spec.name,
                "activation": spec.activation or infer_activation_from_name(spec.name),
                "seed_index": spec.seed_index,
            }
            for spec in config.checkpoints
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    config_path = resolve_config_path(argv)
    config = load_config(config_path)
    config.outdir.mkdir(parents=True, exist_ok=True)
    save_json(config.outdir / "resolved_config.json", resolved_config_payload(config, config_path))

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
        _worker_entry(0, config.devices[0], assignments[0], str(config_path))
    else:
        ctx = mp.get_context("spawn")
        processes: list[mp.Process] = []
        for worker_id, device_index in enumerate(config.devices):
            proc = ctx.Process(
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
    combined_payload = {
        "resolved_config": resolved_config_payload(config, config_path),
        "results": aggregated["results"],
        "errors": aggregated["errors"],
    }
    save_json(config.outdir / "combined_results.json", combined_payload)
    log(
        f"[run] finished checkpoints={len(aggregated['results'])} "
        f"errors={len(aggregated['errors'])} outdir={config.outdir}"
    )
    return 0 if not aggregated["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
