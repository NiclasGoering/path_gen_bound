from __future__ import annotations

import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim import SGD
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


SCRIPT_DIR = Path(__file__).resolve().parent
FFNN_REG_DIR = SCRIPT_DIR.parent
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from gate_extraction import apply_activation, resolve_activation_spec  # noqa: E402


CONFIG_PATH = SCRIPT_DIR / "train_loss_decomposition.json"
SUPPORTED_DATASETS = {"mnist", "svhn"}
SUPPORTED_ACTIVATIONS = {"relu", "silu", "swish", "gelu", "tanh"}
SUPPORTED_AMP_DTYPES = {"fp32", "float32", "fp16", "float16", "bf16", "bfloat16"}
SUPPORTED_OPTIMIZERS = {"sgd", "adamw"}


@dataclass
class SignCache:
    logits: torch.Tensor
    sign_codes: list[torch.Tensor]
    preacts: list[torch.Tensor]
    activations: list[torch.Tensor]


@dataclass
class ExperimentConfig:
    dataset: str
    data_root: Path
    out_dir: Path
    seed: int
    device: str
    activations: list[str]
    depth: int
    width: int
    epochs: int
    batch_size: int
    eval_batch_size: int
    optimizer: str
    lr: float
    min_lr: float
    momentum: float
    weight_decay: float
    num_workers: int
    prefetch_factor: int | None
    amp: bool
    amp_dtype: str
    cudnn_benchmark: bool
    train_subset: int | None
    test_subset: int | None
    record_every_step_until_epoch: int
    record_every_n_steps_after: int
    probe_samples_per_class: int
    probe_update_every_epochs: int
    checkpoint_epochs: list[int]
    num_classes: int
    save_optimizer_state: bool
    gate_knn_eval: bool
    shapley_decomposition: bool
    knn_info_decomposition: bool
    knn_k: int
    knn_info_every_epochs: int
    knn_per_layer: bool


class RoutingDecompositionFFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str,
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
        hidden = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            hidden = apply_activation(layer(hidden), self.activation)
        return self.output_layer(hidden)

    def forward_with_sign_cache(self, x: torch.Tensor) -> SignCache:
        hidden = x.view(x.size(0), -1)
        sign_codes: list[torch.Tensor] = []
        preacts: list[torch.Tensor] = []
        activations: list[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(hidden)
            h = apply_activation(z, self.activation)
            preacts.append(z)
            activations.append(h)
            sign_codes.append(self.compute_sign_code(preactivation=z, activation=h))
            hidden = h
        logits = self.output_layer(hidden)
        return SignCache(logits=logits, sign_codes=sign_codes, preacts=preacts, activations=activations)

    def forward_projected(self, x: torch.Tensor, cached_sign_codes: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(cached_sign_codes) != self.depth:
            raise ValueError(
                f"Expected {self.depth} cached sign-code tensors, received {len(cached_sign_codes)}"
            )
        hidden = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(self.hidden_layers):
            z = layer(hidden)
            h_natural = apply_activation(z, self.activation)
            old_sign = cached_sign_codes[layer_idx].to(device=z.device, dtype=h_natural.dtype)
            if self.activation == "relu":
                hidden = old_sign * z.abs()
            else:
                hidden = old_sign * h_natural.abs()
        return self.output_layer(hidden)

    def compute_sign_code(self, preactivation: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.activation == "relu":
                return (preactivation.detach().float() > 0).to(
                    device=activation.device,
                    dtype=activation.dtype,
                )
            sign = torch.sign(activation.detach().float())
            sign = torch.where(sign == 0, torch.ones_like(sign), sign)
            return sign.to(device=activation.device, dtype=activation.dtype)


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
    elif activation in {"gelu"}:
        nn.init.xavier_normal_(layer.weight, gain=1.0)
    else:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    nn.init.zeros_(layer.bias)


def log(message: str) -> None:
    print(message, flush=True)


def resolve_config_path(argv: Sequence[str]) -> Path:
    if len(argv) > 2:
        raise ValueError("Usage: python train_loss_decomposition.py [path/to/config.{json,yaml}]")
    if len(argv) == 2:
        return Path(argv[1]).resolve()
    return CONFIG_PATH


def resolve_path(base_dir: Path, raw_path: Any) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def resolve_activation_name(name: str) -> str:
    activation = resolve_activation_spec(name)
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation '{name}'. Expected one of: {sorted(SUPPORTED_ACTIVATIONS)}"
        )
    return activation


def parse_activation_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        values = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        values = [str(item).strip() for item in raw if str(item).strip()]
    else:
        raise ValueError("activations must be a string or a list of strings")
    if not values:
        raise ValueError("activations must be non-empty")
    return [resolve_activation_name(value) for value in values]


def parse_checkpoint_epochs(raw: Any, epochs: int) -> list[int]:
    if raw is None:
        return sorted({1, 5, 10, 25, 50, 100, epochs})
    if isinstance(raw, str):
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        values = [int(value) for value in raw]
    else:
        raise ValueError("checkpoint_epochs must be a comma-separated string or a list of ints")
    return sorted(({value for value in values if 1 <= value <= epochs}) | {epochs})


def load_config(path: Path) -> ExperimentConfig:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        if yaml is None:
            raise ModuleNotFoundError(
                "PyYAML is not installed. Use a JSON config or install pyyaml to load YAML configs."
            )
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping in {path}")

    config_dir = path.parent.resolve()
    dataset = str(payload.get("dataset", "svhn")).strip().lower()
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset must be one of: {sorted(SUPPORTED_DATASETS)}")

    optimizer = str(payload.get("optimizer", "sgd")).strip().lower()
    if optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"optimizer must be one of: {sorted(SUPPORTED_OPTIMIZERS)}")

    amp_dtype = str(payload.get("amp_dtype", "bf16")).strip().lower()
    if amp_dtype not in SUPPORTED_AMP_DTYPES:
        raise ValueError(f"amp_dtype must be one of: {sorted(SUPPORTED_AMP_DTYPES)}")

    epochs = int(payload.get("epochs", 200))
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    record_every_n_steps_after = int(payload.get("record_every_n_steps_after", 10))
    if record_every_n_steps_after <= 0:
        raise ValueError("record_every_n_steps_after must be positive")

    config = ExperimentConfig(
        dataset=dataset,
        data_root=resolve_path(config_dir, payload.get("data_root", "data")),
        out_dir=resolve_path(config_dir, payload.get("out_dir", "FFNN_reg/sgd/results/svhn_loss_decomposition")),
        seed=int(payload.get("seed", 0)),
        device=str(payload.get("device", "cuda")),
        activations=parse_activation_list(payload.get("activations", ["relu", "silu", "gelu", "tanh"])),
        depth=int(payload.get("depth", 6)),
        width=int(payload.get("width", 1024)),
        epochs=epochs,
        batch_size=int(payload.get("batch_size", 512)),
        eval_batch_size=int(payload.get("eval_batch_size", payload.get("batch_size", 512))),
        optimizer=optimizer,
        lr=float(payload.get("lr", 0.01)),
        min_lr=float(payload.get("min_lr", 0.0)),
        momentum=float(payload.get("momentum", 0.9)),
        weight_decay=float(payload.get("weight_decay", 1.0e-4)),
        num_workers=int(payload.get("num_workers", 8)),
        prefetch_factor=(
            int(payload["prefetch_factor"]) if payload.get("prefetch_factor") is not None else 4
        ),
        amp=bool(payload.get("amp", True)),
        amp_dtype=amp_dtype,
        cudnn_benchmark=bool(payload.get("cudnn_benchmark", True)),
        train_subset=int(payload["train_subset"]) if payload.get("train_subset") is not None else None,
        test_subset=int(payload["test_subset"]) if payload.get("test_subset") is not None else None,
        record_every_step_until_epoch=int(payload.get("record_every_step_until_epoch", 50)),
        record_every_n_steps_after=record_every_n_steps_after,
        probe_samples_per_class=int(payload.get("probe_samples_per_class", 200)),
        probe_update_every_epochs=int(payload.get("probe_update_every_epochs", 5)),
        checkpoint_epochs=parse_checkpoint_epochs(payload.get("checkpoint_epochs"), epochs),
        num_classes=int(payload.get("num_classes", 10)),
        save_optimizer_state=bool(payload.get("save_optimizer_state", True)),
        gate_knn_eval=bool(payload.get("gate_knn_eval", False)),
        shapley_decomposition=bool(payload.get("shapley_decomposition", True)),
        knn_info_decomposition=bool(payload.get("knn_info_decomposition", True)),
        knn_k=int(payload.get("knn_k", 15)),
        knn_info_every_epochs=int(payload.get("knn_info_every_epochs", 1)),
        knn_per_layer=bool(payload.get("knn_per_layer", True)),
    )

    if config.depth <= 0:
        raise ValueError("depth must be positive")
    if config.width <= 0:
        raise ValueError("width must be positive")
    if config.batch_size <= 0 or config.eval_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    if config.probe_samples_per_class <= 0:
        raise ValueError("probe_samples_per_class must be positive")
    if config.probe_update_every_epochs <= 0:
        raise ValueError("probe_update_every_epochs must be positive")
    if config.num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if config.knn_k <= 0:
        raise ValueError("knn_k must be positive")
    if config.knn_info_every_epochs <= 0:
        raise ValueError("knn_info_every_epochs must be positive")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(device: torch.device, cudnn_benchmark: bool) -> None:
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = cudnn_benchmark


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def resolve_amp_dtype(name: str) -> torch.dtype | None:
    value = str(name).strip().lower()
    if value in {"fp32", "float32"}:
        return None
    if value in {"fp16", "float16"}:
        return torch.float16
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported amp dtype '{name}'")


def build_transforms(dataset: str):
    try:
        from torchvision import transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for dataset loading. Install torchvision to run this experiment."
        ) from exc
    tensor = transforms.ToTensor()
    if dataset == "mnist":
        return tensor, tensor, 28 * 28
    return tensor, tensor, 3 * 32 * 32


def load_base_datasets(dataset: str, data_root: Path) -> tuple[Dataset, Dataset, int]:
    try:
        from torchvision import datasets
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for dataset loading. Install torchvision to run this experiment."
        ) from exc
    train_tf, test_tf, input_dim = build_transforms(dataset)
    if dataset == "mnist":
        train_ds = datasets.MNIST(root=str(data_root), train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=str(data_root), train=False, transform=test_tf, download=True)
    else:
        train_ds = datasets.SVHN(root=str(data_root), split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=str(data_root), split="test", transform=test_tf, download=True)
    return train_ds, test_ds, input_dim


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


def choose_random_subset_indices(size: int, subset_size: int | None, seed: int) -> list[int]:
    indices = list(range(size))
    if subset_size is None or subset_size >= size:
        return indices
    rng = random.Random(seed)
    rng.shuffle(indices)
    return sorted(indices[:subset_size])


def maybe_subset_dataset(dataset: Dataset, subset_size: int | None, seed: int) -> Dataset:
    if subset_size is None or subset_size >= len(dataset):
        return dataset
    return Subset(dataset, choose_random_subset_indices(len(dataset), subset_size, seed))


def build_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    seed: int,
    prefetch_factor: int | None,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
        "generator": generator,
    }
    if num_workers > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def select_probe_indices(
    dataset: Dataset,
    num_classes: int,
    per_class: int,
    seed: int,
) -> list[int]:
    targets = extract_dataset_targets(dataset)
    if targets is None:
        raise ValueError("Unable to extract labels from the training dataset for probe-set construction")
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for cls in range(num_classes):
        pool = np.where(targets == cls)[0]
        if pool.size == 0:
            raise ValueError(f"Probe-set construction failed: class {cls} has no examples")
        if pool.size <= per_class:
            chosen = pool
        else:
            chosen = rng.choice(pool, size=per_class, replace=False)
        selected.extend(int(idx) for idx in chosen.tolist())
    return sorted(selected)


@torch.inference_mode()
def evaluate_dataset(
    model: RoutingDecompositionFFNN,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float]:
    model.eval()
    total_examples = 0
    total_correct = 0
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        batch_size = int(y.numel())
        total_examples += batch_size
        total_loss += float(loss.item()) * batch_size
    denominator = max(total_examples, 1)
    return total_loss / denominator, float(total_correct) / denominator


@torch.inference_mode()
def compute_majority_signs(
    model: RoutingDecompositionFFNN,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> list[torch.Tensor]:
    model.eval()
    counts = [
        torch.zeros((num_classes, model.hidden_dim), device=device, dtype=torch.int64)
        for _ in range(model.depth)
    ]
    totals = torch.zeros(num_classes, device=device, dtype=torch.int64)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            cache = model.forward_with_sign_cache(x)
        class_ids, class_counts = y.unique(sorted=False, return_counts=True)
        totals.index_add_(0, class_ids, class_counts.to(torch.int64))
        for layer_idx, sign_codes in enumerate(cache.sign_codes):
            positives = (sign_codes > 0).to(torch.int64)
            counts[layer_idx].index_add_(0, y, positives)

    totals = totals.clamp_min(1).unsqueeze(1)
    majority_signs: list[torch.Tensor] = []
    for layer_counts in counts:
        positive_majority = (layer_counts * 2) >= totals
        if model.activation == "relu":
            majority = positive_majority.to(torch.float32)
        else:
            majority = torch.where(
                positive_majority,
                torch.ones_like(layer_counts, dtype=torch.float32),
                -torch.ones_like(layer_counts, dtype=torch.float32),
            )
        majority_signs.append(majority)
    return majority_signs


def clone_sign_codes(sign_codes: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [tensor.detach().clone() for tensor in sign_codes]


def clone_parameters(model: nn.Module) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters()]


def assign_parameters(model: nn.Module, parameters: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for param, source in zip(model.parameters(), parameters, strict=True):
            param.copy_(source)


def compute_param_delta_l2(model: nn.Module, old_parameters: Sequence[torch.Tensor]) -> float:
    delta_sq = 0.0
    for old_param, new_param in zip(old_parameters, model.parameters(), strict=True):
        diff = new_param.detach().float() - old_param.float()
        delta_sq += float(diff.square().sum().item())
    return math.sqrt(delta_sq)


def classify_flips(
    new_sign_codes: Sequence[torch.Tensor],
    old_sign_codes: Sequence[torch.Tensor],
    labels: torch.Tensor,
    majority_signs: Sequence[torch.Tensor],
) -> tuple[int, int]:
    purifying = 0
    diversifying = 0
    for layer_idx, (old_sign, new_sign) in enumerate(zip(old_sign_codes, new_sign_codes, strict=True)):
        flipped = old_sign != new_sign
        if not torch.any(flipped):
            continue
        class_majority = majority_signs[layer_idx].index_select(0, labels)
        purifying += int(((new_sign == class_majority) & flipped).sum().item())
        diversifying += int(((new_sign != class_majority) & flipped).sum().item())
    return purifying, diversifying


def should_record_step(config: ExperimentConfig, epoch: int, step_in_epoch: int, total_steps_in_epoch: int) -> bool:
    if epoch <= config.record_every_step_until_epoch:
        return True
    if step_in_epoch == total_steps_in_epoch:
        return True
    return step_in_epoch % config.record_every_n_steps_after == 0


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    value = numerator / denominator
    if not math.isfinite(value):
        return None
    return value


def mean_ignore_none(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return None
    return float(np.mean(finite))


def median_ignore_none(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return None
    return float(np.median(finite))


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    if features.numel() == 0:
        return features
    features = features.float()
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True).clamp(min=1.0e-8)
    return (features - mean) / std


def knn_leave_one_out(
    features: torch.Tensor,
    labels: torch.Tensor,
    k: int,
    metric: str,
    num_classes: int,
) -> dict[str, float | None]:
    num_examples = int(features.size(0))
    if num_examples <= 1:
        return {"acc": None, "cond_entropy_bits": None, "mi_bits": None}
    k_eff = min(int(k), num_examples - 1)
    if k_eff <= 0:
        return {"acc": None, "cond_entropy_bits": None, "mi_bits": None}

    features = features.float()
    labels = labels.long()
    if metric == "hamming":
        binary = (features > 0).to(torch.float32)
        dists = torch.cdist(binary, binary, p=1)
    elif metric == "euclidean":
        dists = torch.cdist(features, features, p=2)
    else:
        raise ValueError(f"Unknown metric '{metric}'")

    dists.fill_diagonal_(float("inf"))
    _, nn_indices = dists.topk(k_eff, largest=False, dim=1)
    nn_labels = labels.index_select(0, nn_indices.reshape(-1)).reshape(num_examples, k_eff)
    votes = F.one_hot(nn_labels, num_classes=num_classes).sum(dim=1)
    preds = votes.argmax(dim=1)
    probs = votes.float() / float(k_eff)
    cond_ent = -(probs * (probs + 1.0e-10).log2()).sum(dim=1).mean()
    cond_entropy_bits = float(cond_ent.item())
    mi_bits = float(math.log2(num_classes) - cond_entropy_bits)
    return {
        "acc": float((preds == labels).float().mean().item()),
        "cond_entropy_bits": cond_entropy_bits,
        "mi_bits": mi_bits,
    }


def add_knn_metric(
    payload: dict[str, Any],
    prefix: str,
    stats: Mapping[str, float | None],
) -> None:
    payload[f"{prefix}_acc"] = stats.get("acc")
    payload[f"{prefix}_cond_entropy_bits"] = stats.get("cond_entropy_bits")
    payload[f"{prefix}_mi_bits"] = stats.get("mi_bits")


@torch.inference_mode()
def collect_representation_tensors(
    model: RoutingDecompositionFFNN,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    model.eval()
    labels_batches: list[torch.Tensor] = []
    full_batches: list[torch.Tensor] = []
    sign_batches: list[torch.Tensor] = []
    magnitude_batches: list[torch.Tensor] = []
    full_last_layer_batches: list[torch.Tensor] = []
    sign_last_layer_batches: list[torch.Tensor] = []
    magnitude_last_layer_batches: list[torch.Tensor] = []
    per_layer_sign_batches: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
    per_layer_magnitude_batches: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            cache = model.forward_with_sign_cache(x)

        preacts = [preactivation.detach().float() for preactivation in cache.preacts]
        activations = [activation.detach().float() for activation in cache.activations]
        sign_codes = [sign_code.detach().float() for sign_code in cache.sign_codes]
        # Use |z| uniformly so the magnitude representation measures distance
        # from the routing boundary without leaking ReLU gate state via zeros.
        magnitudes = [preactivation.abs() for preactivation in preacts]

        labels_batches.append(y.detach())
        full_batches.append(torch.cat(activations, dim=1))
        sign_batches.append(torch.cat(sign_codes, dim=1))
        magnitude_batches.append(torch.cat(magnitudes, dim=1))
        full_last_layer_batches.append(activations[-1])
        sign_last_layer_batches.append(sign_codes[-1])
        magnitude_last_layer_batches.append(magnitudes[-1])

        for layer_idx in range(model.depth):
            per_layer_sign_batches[layer_idx].append(sign_codes[layer_idx])
            per_layer_magnitude_batches[layer_idx].append(magnitudes[layer_idx])

    labels = torch.cat(labels_batches, dim=0)
    return {
        "labels": labels,
        "full": torch.cat(full_batches, dim=0),
        "sign": torch.cat(sign_batches, dim=0),
        "magnitude": torch.cat(magnitude_batches, dim=0),
        "full_last_layer": torch.cat(full_last_layer_batches, dim=0),
        "sign_last_layer": torch.cat(sign_last_layer_batches, dim=0),
        "magnitude_last_layer": torch.cat(magnitude_last_layer_batches, dim=0),
        "sign_per_layer": [torch.cat(layer_batches, dim=0) for layer_batches in per_layer_sign_batches],
        "magnitude_per_layer": [torch.cat(layer_batches, dim=0) for layer_batches in per_layer_magnitude_batches],
    }


@torch.inference_mode()
def compute_knn_information_decomposition(
    model: RoutingDecompositionFFNN,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    k: int = 15,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
    per_layer: bool = True,
) -> dict[str, Any]:
    representations = collect_representation_tensors(
        model=model,
        loader=loader,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    labels = representations["labels"]

    full = normalize_features(representations["full"])
    magnitude = normalize_features(representations["magnitude"])
    sign = representations["sign"]
    full_last_layer = normalize_features(representations["full_last_layer"])
    magnitude_last_layer = normalize_features(representations["magnitude_last_layer"])
    sign_last_layer = representations["sign_last_layer"]

    results: dict[str, Any] = {}
    add_knn_metric(
        results,
        "knn_full",
        knn_leave_one_out(full, labels, k=k, metric="euclidean", num_classes=num_classes),
    )
    add_knn_metric(
        results,
        "knn_sign",
        knn_leave_one_out(sign, labels, k=k, metric="hamming", num_classes=num_classes),
    )
    add_knn_metric(
        results,
        "knn_magnitude",
        knn_leave_one_out(magnitude, labels, k=k, metric="euclidean", num_classes=num_classes),
    )
    add_knn_metric(
        results,
        "knn_full_last_layer",
        knn_leave_one_out(full_last_layer, labels, k=k, metric="euclidean", num_classes=num_classes),
    )
    add_knn_metric(
        results,
        "knn_sign_last_layer",
        knn_leave_one_out(sign_last_layer, labels, k=k, metric="hamming", num_classes=num_classes),
    )
    add_knn_metric(
        results,
        "knn_magnitude_last_layer",
        knn_leave_one_out(magnitude_last_layer, labels, k=k, metric="euclidean", num_classes=num_classes),
    )

    if per_layer:
        sign_stats = [
            knn_leave_one_out(features, labels, k=k, metric="hamming", num_classes=num_classes)
            for features in representations["sign_per_layer"]
        ]
        magnitude_stats = [
            knn_leave_one_out(
                normalize_features(features),
                labels,
                k=k,
                metric="euclidean",
                num_classes=num_classes,
            )
            for features in representations["magnitude_per_layer"]
        ]
        results["knn_sign_per_layer_acc"] = [stats["acc"] for stats in sign_stats]
        results["knn_sign_per_layer_cond_entropy_bits"] = [stats["cond_entropy_bits"] for stats in sign_stats]
        results["knn_sign_per_layer_mi_bits"] = [stats["mi_bits"] for stats in sign_stats]
        results["knn_magnitude_per_layer_acc"] = [stats["acc"] for stats in magnitude_stats]
        results["knn_magnitude_per_layer_cond_entropy_bits"] = [
            stats["cond_entropy_bits"] for stats in magnitude_stats
        ]
        results["knn_magnitude_per_layer_mi_bits"] = [stats["mi_bits"] for stats in magnitude_stats]
    return results


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        raise TypeError("Tensor payloads must be converted before JSON serialization")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if dataclass_is_instance(value):
        return to_jsonable(asdict(value))
    return value


def dataclass_is_instance(value: Any) -> bool:
    return hasattr(value, "__dataclass_fields__")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def write_records_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({str(key) for record in records for key in record.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {
                field: json.dumps(to_jsonable(record[field])) if isinstance(record.get(field), (list, dict)) else to_jsonable(record.get(field))
                for field in fieldnames
            }
            writer.writerow(row)


def append_jsonl(file_obj, payload: Mapping[str, Any]) -> None:
    file_obj.write(json.dumps(to_jsonable(dict(payload))) + "\n")


def save_checkpoint(
    path: Path,
    model: RoutingDecompositionFFNN,
    optimizer: Optimizer,
    scheduler: CosineAnnealingLR,
    config: ExperimentConfig,
    epoch: int,
    global_step: int,
    epoch_record: Mapping[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state": model.state_dict(),
        "model_config": {
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "depth": model.depth,
            "activation": model.activation,
            "num_classes": model.num_classes,
        },
        "optimizer_state": optimizer.state_dict() if config.save_optimizer_state else None,
        "scheduler_state": scheduler.state_dict(),
        "epoch_record": dict(epoch_record),
        "config": to_jsonable(config),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def build_model_from_checkpoint_dict(checkpoint: Mapping[str, Any]) -> RoutingDecompositionFFNN:
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, Mapping):
        raise ValueError("Checkpoint is missing a valid 'model_config'")
    model = RoutingDecompositionFFNN(
        input_dim=int(model_config["input_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        depth=int(model_config["depth"]),
        activation=str(model_config.get("activation", "relu")),
        num_classes=int(model_config.get("num_classes", 10)),
    )
    state = checkpoint.get("model_state")
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint is missing a valid 'model_state'")
    model.load_state_dict(state)
    return model


def run_activation(
    *,
    config: ExperimentConfig,
    activation: str,
    train_ds: Dataset,
    test_ds: Dataset,
    input_dim: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    activation_out_dir = config.out_dir / activation
    checkpoints_dir = activation_out_dir / "checkpoints"
    step_records_path = activation_out_dir / "step_records.jsonl"
    epoch_records_path = activation_out_dir / "epoch_records.json"
    epoch_records_csv_path = activation_out_dir / "epoch_records.csv"
    config_path = activation_out_dir / "config.json"
    probe_indices_path = activation_out_dir / "probe_indices.json"
    log(
        f"[run] activation={activation} output_dir={activation_out_dir} "
        f"step_records={step_records_path} epoch_records={epoch_records_path}"
    )

    train_loader = build_loader(
        dataset=train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        device=device,
        seed=config.seed + 100,
        prefetch_factor=config.prefetch_factor,
    )
    train_eval_loader = build_loader(
        dataset=train_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        device=device,
        seed=config.seed + 101,
        prefetch_factor=config.prefetch_factor,
    )
    test_eval_loader = build_loader(
        dataset=test_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        device=device,
        seed=config.seed + 102,
        prefetch_factor=config.prefetch_factor,
    )

    probe_indices = select_probe_indices(
        dataset=train_ds,
        num_classes=config.num_classes,
        per_class=config.probe_samples_per_class,
        seed=config.seed + 103,
    )
    probe_ds = Subset(train_ds, probe_indices)
    write_json(
        probe_indices_path,
        {
            "probe_indices": probe_indices,
            "probe_samples_per_class": config.probe_samples_per_class,
            "num_classes": config.num_classes,
        },
    )
    probe_loader = build_loader(
        dataset=probe_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        device=device,
        seed=config.seed + 104,
        prefetch_factor=config.prefetch_factor,
    )

    model = RoutingDecompositionFFNN(
        input_dim=input_dim,
        hidden_dim=config.width,
        depth=config.depth,
        activation=activation,
        num_classes=config.num_classes,
    ).to(device)
    if config.optimizer == "sgd":
        optimizer: Optimizer = SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1), eta_min=config.min_lr)
    use_grad_scaler = bool(
        amp_enabled and device.type == "cuda" and amp_dtype == torch.float16
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_grad_scaler)
    checkpoint_epochs = set(config.checkpoint_epochs)

    activation_config_payload = {
        **to_jsonable(config),
        "activation": activation,
        "input_dim": input_dim,
        "train_examples": len(train_ds),
        "test_examples": len(test_ds),
        "probe_examples": len(probe_ds),
        "probe_indices_path": str(probe_indices_path),
    }
    write_json(config_path, activation_config_payload)

    epoch_records: list[dict[str, Any]] = []
    global_step = 0
    majority_signs: list[torch.Tensor] | None = None

    with step_records_path.open("w", encoding="utf-8", buffering=1) as step_file:
        for epoch in range(1, config.epochs + 1):
            if majority_signs is None or (epoch - 1) % config.probe_update_every_epochs == 0:
                log(f"[{activation}] epoch {epoch:03d}: updating majority-sign probe reference")
                majority_signs = compute_majority_signs(
                    model=model,
                    loader=probe_loader,
                    device=device,
                    num_classes=config.num_classes,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )

            model.train()
            epoch_phi_values: list[float | None] = []
            epoch_phi_values_improving: list[float | None] = []
            epoch_purifying_fractions: list[float | None] = []
            epoch_phi_shapley_values: list[float | None] = []
            epoch_routing_order1_values: list[float | None] = []
            epoch_routing_order2_values: list[float | None] = []
            epoch_routing_sum = 0.0
            epoch_magnitude_sum = 0.0
            epoch_sign_flips_total = 0
            epoch_nonpositive_total_steps = 0
            epoch_recorded_steps = 0
            epoch_shapley_steps = 0
            total_steps_in_epoch = len(train_loader)

            for step_in_epoch, (x, y) in enumerate(train_loader, start=1):
                global_step += 1
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                record_step = should_record_step(config, epoch, step_in_epoch, total_steps_in_epoch)
                needs_old_parameters = bool(record_step or config.shapley_decomposition)
                old_parameters = clone_parameters(model) if needs_old_parameters else None
                lr = float(optimizer.param_groups[0]["lr"])

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    cache_old = model.forward_with_sign_cache(x)
                    loss_t = F.cross_entropy(cache_old.logits, y)

                old_sign_codes = clone_sign_codes(cache_old.sign_codes)
                batch_acc_before = float((cache_old.logits.argmax(dim=1) == y).float().mean().item())
                if use_grad_scaler:
                    scaler.scale(loss_t).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss_t.backward()
                    optimizer.step()

                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        cache_new = model.forward_with_sign_cache(x)
                        loss_t1 = F.cross_entropy(cache_new.logits, y)
                        logits_fix = model.forward_projected(x, old_sign_codes)
                        loss_t1_fix = F.cross_entropy(logits_fix, y)

                batch_acc_after = float((cache_new.logits.argmax(dim=1) == y).float().mean().item())
                batch_acc_fix = float((logits_fix.argmax(dim=1) == y).float().mean().item())

                l_t = float(loss_t.detach().item())
                l_t1 = float(loss_t1.item())
                l_t1_fix = float(loss_t1_fix.item())
                total = l_t - l_t1
                magnitude = l_t - l_t1_fix
                routing = l_t1_fix - l_t1

                phi_t = safe_ratio(routing, total)
                if total <= 0.0:
                    epoch_nonpositive_total_steps += 1

                n_sign_flips_per_layer = [
                    int((old_sign != new_sign).sum().item())
                    for old_sign, new_sign in zip(old_sign_codes, cache_new.sign_codes, strict=True)
                ]
                n_sign_flips_total = int(sum(n_sign_flips_per_layer))
                n_active_neurons_per_layer = [
                    int((sign_code > 0).sum().item()) for sign_code in old_sign_codes
                ]
                n_sign_elements_per_layer = [int(sign_code.numel()) for sign_code in old_sign_codes]
                purifying, diversifying = classify_flips(
                    new_sign_codes=cache_new.sign_codes,
                    old_sign_codes=old_sign_codes,
                    labels=y,
                    majority_signs=majority_signs,
                )
                purifying_fraction = safe_ratio(float(purifying), float(purifying + diversifying))
                routing_per_flip = safe_ratio(routing, float(n_sign_flips_total))
                param_delta_l2 = compute_param_delta_l2(model, old_parameters) if old_parameters is not None else None
                magnitude_per_param_delta = (
                    safe_ratio(magnitude, float(param_delta_l2))
                    if param_delta_l2 is not None
                    else None
                )

                epoch_phi_values.append(phi_t)
                if total > 0.0:
                    epoch_phi_values_improving.append(phi_t)
                epoch_purifying_fractions.append(purifying_fraction)
                epoch_routing_sum += routing
                epoch_magnitude_sum += magnitude
                epoch_sign_flips_total += n_sign_flips_total

                shapley_metrics: dict[str, float | None] = {}
                if config.shapley_decomposition and old_parameters is not None:
                    current_parameters = clone_parameters(model)
                    was_training = model.training
                    model.eval()
                    assign_parameters(model, old_parameters)
                    with torch.inference_mode():
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            logits_route_first = model.forward_projected(x, cache_new.sign_codes)
                            loss_route_first = F.cross_entropy(logits_route_first, y)
                    assign_parameters(model, current_parameters)
                    if was_training:
                        model.train()
                    l_t_route_first = float(loss_route_first.item())
                    routing_order1 = l_t - l_t_route_first
                    routing_order2 = routing
                    routing_shapley = 0.5 * (routing_order1 + routing_order2)
                    magnitude_shapley = total - routing_shapley
                    phi_shapley = safe_ratio(routing_shapley, total)
                    epoch_shapley_steps += 1
                    epoch_phi_shapley_values.append(phi_shapley)
                    epoch_routing_order1_values.append(routing_order1)
                    epoch_routing_order2_values.append(routing_order2)
                    shapley_metrics = {
                        "l_t_route_first": l_t_route_first,
                        "routing_order1": routing_order1,
                        "routing_order2": routing_order2,
                        "routing_shapley": routing_shapley,
                        "magnitude_shapley": magnitude_shapley,
                        "phi_shapley": phi_shapley,
                    }

                if record_step:
                    epoch_recorded_steps += 1
                    step_record = {
                        "epoch": epoch,
                        "step": global_step,
                        "step_in_epoch": step_in_epoch,
                        "batch_size": int(y.numel()),
                        "L_t": l_t,
                        "L_t1_fix": l_t1_fix,
                        "L_t1": l_t1,
                        "total": total,
                        "magnitude": magnitude,
                        "routing": routing,
                        "phi_t": phi_t,
                        "n_sign_flips_total": n_sign_flips_total,
                        "n_sign_flips_per_layer": n_sign_flips_per_layer,
                        "n_active_neurons_per_layer": n_active_neurons_per_layer,
                        "n_sign_elements_per_layer": n_sign_elements_per_layer,
                        "n_purifying": purifying,
                        "n_diversifying": diversifying,
                        "purifying_fraction": purifying_fraction,
                        "batch_acc_before": batch_acc_before,
                        "batch_acc_after": batch_acc_after,
                        "batch_acc_fix": batch_acc_fix,
                        "routing_per_flip": routing_per_flip,
                        "magnitude_per_param_delta": magnitude_per_param_delta,
                        "param_delta_norm_l2": param_delta_l2,
                        "lr": lr,
                    }
                    if shapley_metrics:
                        step_record.update(shapley_metrics)
                    append_jsonl(step_file, step_record)

            scheduler.step()

            train_loss, train_acc = evaluate_dataset(
                model=model,
                loader=train_eval_loader,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            test_loss, test_acc = evaluate_dataset(
                model=model,
                loader=test_eval_loader,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )

            knn_info: dict[str, Any] = {}
            if config.knn_info_decomposition and epoch % config.knn_info_every_epochs == 0:
                log(f"[{activation}] epoch {epoch:03d}: computing kNN information decomposition")
                knn_info = compute_knn_information_decomposition(
                    model=model,
                    loader=probe_loader,
                    device=device,
                    num_classes=config.num_classes,
                    k=config.knn_k,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    per_layer=config.knn_per_layer,
                )

            epoch_record = {
                "epoch": epoch,
                "train_acc": train_acc,
                "test_acc": test_acc,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "gate_knn_acc": None,
                "mean_phi": mean_ignore_none(epoch_phi_values),
                "median_phi": median_ignore_none(epoch_phi_values),
                "mean_phi_improving_steps": mean_ignore_none(epoch_phi_values_improving),
                "median_phi_improving_steps": median_ignore_none(epoch_phi_values_improving),
                "mean_phi_shapley": mean_ignore_none(epoch_phi_shapley_values),
                "median_phi_shapley": median_ignore_none(epoch_phi_shapley_values),
                "mean_routing_order1": mean_ignore_none(epoch_routing_order1_values),
                "mean_routing_order2": mean_ignore_none(epoch_routing_order2_values),
                "total_routing_improvement": epoch_routing_sum,
                "total_magnitude_improvement": epoch_magnitude_sum,
                "total_sign_flips": epoch_sign_flips_total,
                "mean_purifying_fraction": mean_ignore_none(epoch_purifying_fractions),
                "n_nonpositive_total_steps": epoch_nonpositive_total_steps,
                "n_improving_steps": total_steps_in_epoch - epoch_nonpositive_total_steps,
                "n_recorded_steps": epoch_recorded_steps,
                "n_shapley_steps": epoch_shapley_steps,
                "num_steps": total_steps_in_epoch,
                "probe_reference_size": len(probe_ds),
                **knn_info,
            }
            epoch_records.append(epoch_record)
            write_json(epoch_records_path, epoch_records)
            write_records_csv(epoch_records_csv_path, epoch_records)

            if epoch in checkpoint_epochs:
                checkpoint_path = checkpoints_dir / f"epoch_{epoch}.pt"
                save_checkpoint(
                    path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    epoch=epoch,
                    global_step=global_step,
                    epoch_record=epoch_record,
                )

            log(
                f"[{activation}] epoch {epoch:03d}/{config.epochs:03d} "
                f"train_acc={train_acc:.4f} test_acc={test_acc:.4f} "
                f"mean_phi={epoch_record['mean_phi'] if epoch_record['mean_phi'] is not None else 'null'}"
            )

    best_record = max(epoch_records, key=lambda item: float(item["test_acc"]))
    peak_phi_record = max(
        epoch_records,
        key=lambda item: float("-inf") if item["mean_phi"] is None else float(item["mean_phi"]),
    )
    peak_phi_improving_record = max(
        epoch_records,
        key=lambda item: float("-inf") if item["mean_phi_improving_steps"] is None else float(item["mean_phi_improving_steps"]),
    )
    return {
        "activation": activation,
        "best_test_acc": float(best_record["test_acc"]),
        "best_test_acc_epoch": int(best_record["epoch"]),
        "final_test_acc": float(epoch_records[-1]["test_acc"]),
        "final_train_acc": float(epoch_records[-1]["train_acc"]),
        "peak_mean_phi": peak_phi_record["mean_phi"],
        "peak_mean_phi_epoch": int(peak_phi_record["epoch"]) if peak_phi_record["mean_phi"] is not None else None,
        "peak_mean_phi_improving_steps": peak_phi_improving_record["mean_phi_improving_steps"],
        "peak_mean_phi_improving_steps_epoch": (
            int(peak_phi_improving_record["epoch"])
            if peak_phi_improving_record["mean_phi_improving_steps"] is not None
            else None
        ),
        "total_routing_improvement": float(sum(float(record["total_routing_improvement"]) for record in epoch_records)),
        "total_magnitude_improvement": float(sum(float(record["total_magnitude_improvement"]) for record in epoch_records)),
        "total_sign_flips": int(sum(int(record["total_sign_flips"]) for record in epoch_records)),
        "step_records_path": str(step_records_path),
        "epoch_records_path": str(epoch_records_path),
    }


def main(argv: Sequence[str] | None = None) -> None:
    argv = sys.argv if argv is None else list(argv)
    config_path = resolve_config_path(argv)
    config = load_config(config_path)
    seed_everything(config.seed)
    device = resolve_device(config.device)
    configure_runtime(device, config.cudnn_benchmark)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"[config] path={config_path} out_dir={config.out_dir} "
        f"activations={','.join(config.activations)} device={device}"
    )

    train_base, test_base, input_dim = load_base_datasets(config.dataset, config.data_root)
    train_ds = maybe_subset_dataset(train_base, config.train_subset, config.seed + 1)
    test_ds = maybe_subset_dataset(test_base, config.test_subset, config.seed + 2)

    amp_dtype = resolve_amp_dtype(config.amp_dtype)
    amp_enabled = bool(config.amp and device.type == "cuda" and amp_dtype is not None)

    summaries: list[dict[str, Any]] = []
    for activation in config.activations:
        log(f"[run] activation={activation} device={device} train_examples={len(train_ds)} test_examples={len(test_ds)}")
        summary = run_activation(
            config=config,
            activation=activation,
            train_ds=train_ds,
            test_ds=test_ds,
            input_dim=input_dim,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        summaries.append(summary)

    summary_payload = {
        "config_path": str(config_path),
        "config": to_jsonable(config),
        "activations": summaries,
    }
    write_json(config.out_dir / "summary.json", summary_payload)
    write_records_csv(config.out_dir / "summary.csv", summaries)
    log(json.dumps(to_jsonable(summary_payload), indent=2))


if __name__ == "__main__":
    main()
