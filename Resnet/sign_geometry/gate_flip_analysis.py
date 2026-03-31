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
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset


SCRIPT_DIR = Path(__file__).resolve().parent
RESNET_DIR = SCRIPT_DIR.parent
ROOT_DIR = RESNET_DIR.parent
if str(RESNET_DIR) not in sys.path:
    sys.path.insert(0, str(RESNET_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gate_extraction import ResNetGateArtifacts, extract_resnet_gates
from train_resnet import build_datasets, build_resnet, resolve_device


CONFIG_PATH = SCRIPT_DIR / "gate_flip_analysis.yaml"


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
        stem_reconstruction_magnitude = artifacts.stem_preactivation.abs()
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
        if activation_name == "relu":
            output_routing = (block.residual_sum > 0).to(dtype=block.output_activation.dtype)
            output_reconstruction_magnitude = block.residual_sum.abs()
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
    eligible_sites = [site for site in all_sites if site == "stem" or site.endswith(".output")]
    if isinstance(raw_layers, str) and raw_layers.strip().lower() == "all":
        return eligible_sites

    requested = normalize_layer_tokens(raw_layers)
    available = set(eligible_sites)
    resolved: list[str] = []
    for token in requested:
        token_lower = token.lower()
        if token_lower == "all":
            return eligible_sites
        if token.endswith(".branch"):
            raise ValueError(
                "Branch-site interventions are disabled in the ResNet runner. "
                "Use 'stem', explicit '.output' sites, or bare block names such as 'layer2.0'."
            )
        if token in available:
            resolved.append(token)
            continue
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


def register_replacement_hooks(model: torch.nn.Module, replacements: Mapping[str, torch.Tensor]):
    handles: list[torch.utils.hooks.RemovableHandle] = []

    if "stem" in replacements:
        stem_tensor = replacements["stem"]

        def stem_hook(_module, _inputs, _output):
            return stem_tensor

        handles.append(model.relu.register_forward_hook(stem_hook))

    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for block_index, block in enumerate(layer):
            output_key = f"{layer_name}.{block_index}.output"

            def block_hook(_module, _inputs, output, *, output_key=output_key):
                if output_key in replacements:
                    replacement = replacements[output_key]
                    if replacement.shape != output.shape:
                        raise RuntimeError(
                            f"Replacement shape mismatch for {output_key}: expected {tuple(output.shape)}, "
                            f"got {tuple(replacement.shape)}"
                        )
                    return replacement
                return output

            handles.append(block.register_forward_hook(block_hook))
    return handles


def forward_with_replacements(
    model: torch.nn.Module,
    x: torch.Tensor,
    replacements: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    handles = register_replacement_hooks(model, replacements)
    try:
        return model(x)
    finally:
        for handle in handles:
            handle.remove()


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


def build_gate_flip_replacements(
    states: Mapping[str, SiteState],
    sites: Sequence[str],
    prob: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    replacements: dict[str, torch.Tensor] = {}
    for site in sites:
        state = states[site]
        if prob <= 0.0:
            replacements[site] = state.activation
            continue
        mask = bernoulli_mask_like(state.routing, prob, generator)
        if torch.all((state.routing == 0) | (state.routing == 1)):
            flipped_routing = torch.where(mask, 1.0 - state.routing, state.routing)
        else:
            flipped_routing = torch.where(mask, -state.routing, state.routing)
        replacements[site] = flipped_routing.to(dtype=state.activation.dtype) * state.reconstruction_magnitude
    return replacements


def compute_global_mean_magnitudes(
    model: torch.nn.Module,
    loader: DataLoader,
    target_sites: Sequence[str],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    activation_name = resolve_model_activation_name(model)
    global_sums: dict[str, torch.Tensor] = {}
    total_count = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            artifacts = extract_resnet_gates(model, x)
            states = extract_site_states(artifacts, activation_name)
            total_count += y.size(0)

            for site in target_sites:
                batch_sum = states[site].magnitude.sum(dim=0)
                if site not in global_sums:
                    global_sums[site] = batch_sum.clone()
                else:
                    global_sums[site] += batch_sum

    if total_count == 0:
        raise ValueError("Calibration loader is empty")

    return {site: total / total_count for site, total in global_sums.items()}


def build_projected_magnitude_replacements(
    states: Mapping[str, SiteState],
    sites: Sequence[str],
    prob: float,
    generator: torch.Generator,
    global_means: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    replacements: dict[str, torch.Tensor] = {}
    for site in sites:
        state = states[site]
        if prob <= 0.0:
            replacements[site] = state.activation
            continue
        mean_mag = global_means[site].to(device=state.activation.device, dtype=state.activation.dtype)
        while mean_mag.dim() < state.magnitude.dim():
            mean_mag = mean_mag.unsqueeze(0)
        mean_mag = mean_mag.expand_as(state.magnitude)
        mask = bernoulli_mask_like(state.magnitude, prob, generator)
        replaced_mag = torch.where(mask, mean_mag, state.magnitude)
        replacements[site] = state.routing.to(dtype=state.activation.dtype) * replaced_mag
    return replacements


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


def build_transplant_replacements(
    recipient_states: Mapping[str, SiteState],
    donor_states: Mapping[str, SiteState],
    sites: Sequence[str],
    direction: str,
) -> dict[str, torch.Tensor]:
    replacements: dict[str, torch.Tensor] = {}
    for site in sites:
        recipient = recipient_states[site]
        donor = donor_states[site]
        if direction == "sign_from_recipient_mag_from_donor":
            replacements[site] = recipient.routing.to(dtype=recipient.activation.dtype) * donor.reconstruction_magnitude
        elif direction == "sign_from_donor_mag_from_recipient":
            replacements[site] = donor.routing.to(dtype=recipient.activation.dtype) * recipient.reconstruction_magnitude
        else:
            raise ValueError(f"Unsupported transplant direction: {direction}")
    return replacements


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
    with torch.no_grad():
        for prob_index, flip_prob in enumerate(config.gate_flip.flip_probs):
            for trial_idx in range(config.gate_flip.trials):
                generator = build_generator(device, config.seed + prob_index * 1000 + trial_idx)
                correct = 0
                total = 0
                for x, y in loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)

                    # Gate extraction comes only from Resnet/gate_extraction.py.
                    artifacts = extract_resnet_gates(model, x)
                    states = extract_site_states(artifacts, activation_name)
                    replacements = build_gate_flip_replacements(states, target_sites, flip_prob, generator)

                    # Flips are applied by feeding those extracted activations back through the same sites.
                    logits = forward_with_replacements(model, x, replacements)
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
        "site_semantics": "clean stem and post-block output interventions only",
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
    global_means = compute_global_mean_magnitudes(model, calibration_loader, target_sites, device)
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
                        states = extract_site_states(artifacts, activation_name)
                        replacements = build_projected_magnitude_replacements(
                            states=states,
                            sites=scope_sites,
                            prob=replace_prob,
                            generator=generator,
                            global_means=global_means,
                        )
                        logits = forward_with_replacements(model, x, replacements)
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
        "site_semantics": "clean stem and post-block output interventions only",
        "magnitude_reference": "global_mean_activation_magnitude",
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

                            recipient_artifacts = extract_resnet_gates(model, recipient_x)
                            donor_artifacts = extract_resnet_gates(model, donor_x)
                            recipient_states = extract_site_states(recipient_artifacts, activation_name)
                            donor_states = extract_site_states(donor_artifacts, activation_name)
                            replacements = build_transplant_replacements(
                                recipient_states=recipient_states,
                                donor_states=donor_states,
                                sites=scope_sites,
                                direction=direction,
                            )
                            logits = forward_with_replacements(model, recipient_x, replacements)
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
        "site_semantics": "clean stem and post-block output interventions only",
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
                "site_semantics": "clean stem and post-block output interventions only",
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
