from __future__ import annotations

import json
import math
import os
import random
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
try:
    import seaborn as sns
except ImportError:  # pragma: no cover - optional plotting dependency
    sns = None
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, r2_score
from sklearn.model_selection import StratifiedKFold
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CODES_DIR = PROJECT_ROOT / "codes"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "plots"

DEPTHS = [2, 4, 6, 8, 12]
WIDTHS = [128, 256, 512, 1024, 2048]
NUM_CLASSES = 10
INPUT_DIM = 3 * 32 * 32
TRAIN_SAMPLES = 73257
TEST_SAMPLES = 26032
DEFAULT_BATCH_SIZE = 512
DEFAULT_EVAL_BATCH_SIZE = 2048
DEFAULT_EXTRACT_BATCH_SIZE = 2048
DEFAULT_EPOCHS = 100
DEFAULT_LR = 1.0e-3
DEFAULT_WEIGHT_DECAY = 1.0e-4
DEFAULT_SEED = 42
DEFAULT_ANALYSIS_SUBSET = 20_000
DEFAULT_KNN_SUBSET = 10_000
DEFAULT_HESSIAN_SUBSET = 5_000
DEFAULT_JACOBIAN_SAMPLES = 200
DEFAULT_MAX_FULL_TRAIN_BYTES = 8 * (1024**3)
DEFAULT_KNN_CHUNK_SIZE = 256
JSON_INDENT = 2


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def ensure_dirs() -> None:
    for path in [DATA_DIR, CHECKPOINT_DIR, CODES_DIR, RESULTS_DIR, PLOTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (12, 8),
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 150,
        }
    )
    if sns is not None:
        sns.set_style("whitegrid")


def configure_torch_runtime(deterministic: bool = False) -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    configure_torch_runtime(deterministic=deterministic)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class FFNN(nn.Module):
    """Feedforward ReLU network with fixed hidden width."""

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        num_classes: int = NUM_CLASSES,
        depth: int = 6,
        width: int = 1024,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.depth = depth
        self.width = width

        hidden_layers: list[nn.Linear] = []
        prev_dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(prev_dim, width)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            hidden_layers.append(layer)
            prev_dim = width
        self.hidden_layers = nn.ModuleList(hidden_layers)
        self.output_layer = nn.Linear(prev_dim, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = torch.relu(layer(x))
        return self.output_layer(x)

    def forward_with_cache(self, x: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        x = x.view(x.size(0), -1)
        preacts: list[torch.Tensor] = []
        activations: list[torch.Tensor] = []
        gates: list[torch.Tensor] = []
        h = x
        for layer in self.hidden_layers:
            z = layer(h)
            g = (z > 0).to(z.dtype)
            h = torch.relu(z)
            preacts.append(z)
            activations.append(h)
            gates.append(g)
        logits = self.output_layer(h)
        return {"preacts": preacts, "activations": activations, "gates": gates, "logits": logits}

    def forward_with_fixed_gates(
        self,
        x: torch.Tensor,
        fixed_gates: Sequence[torch.Tensor],
        replace_layers: set[int] | None = None,
        replacement_values: dict[int, float] | None = None,
    ) -> torch.Tensor:
        """Replay a cached gate pattern while propagating any replacements downstream.

        Non-replaced layers still recompute their current preactivation magnitudes from
        the intervened upstream state, then reapply the cached binary gate route. This
        is intentional for the Experiment 3 "propagated fixed-gates" intervention.
        """
        replace_layers = replace_layers or set()
        replacement_values = replacement_values or {}
        h = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(self.hidden_layers):
            z = layer(h)
            gate = fixed_gates[layer_idx].to(z.device, dtype=z.dtype)
            if layer_idx in replace_layers:
                value = float(replacement_values.get(layer_idx, 0.0))
                h = gate * value
            else:
                # Preserve the cached route while allowing the current magnitude field
                # to respond to upstream interventions.
                h = gate * z.abs()
        return self.output_layer(h)


def get_svhn_datasets() -> tuple[datasets.SVHN, datasets.SVHN]:
    transform = transforms.Compose([transforms.ToTensor()])
    train_set = datasets.SVHN(root=str(DATA_DIR), split="train", download=True, transform=transform)
    test_set = datasets.SVHN(root=str(DATA_DIR), split="test", download=True, transform=transform)
    return train_set, test_set


def get_svhn_loaders(
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_dataset: torch.utils.data.Dataset | None = None,
    test_dataset: torch.utils.data.Dataset | None = None,
    eval_batch_size: int | None = None,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    if train_dataset is None or test_dataset is None:
        train_dataset, test_dataset = get_svhn_datasets()
    eval_batch_size = batch_size if eval_batch_size is None else eval_batch_size
    num_workers = min(8, os.cpu_count() or 1)
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False, **kwargs)
    return train_loader, test_loader


def get_dataset_labels(dataset: torch.utils.data.Dataset) -> np.ndarray:
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64)
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    if isinstance(dataset, torch.utils.data.Subset):
        parent_labels = get_dataset_labels(dataset.dataset)
        return parent_labels[np.asarray(dataset.indices, dtype=np.int64)]
    raise TypeError("Dataset does not expose labels/targets")


def checkpoint_path(depth: int, width: int) -> Path:
    return CHECKPOINT_DIR / f"ffnn_L{depth}_D{width}.pt"


def code_path(depth: int, width: int, split: str) -> Path:
    return CODES_DIR / f"L{depth}_D{width}_{split}.npz"


def config_key(depth: int, width: int) -> str:
    return f"L{depth}_D{width}"


def parse_config_token(token: str) -> tuple[int, int]:
    text = token.strip().upper().replace("-", "_")
    if not text:
        raise ValueError("Empty config token")
    if text.startswith("L") and "_D" in text:
        depth_str, width_str = text[1:].split("_D", maxsplit=1)
        return int(depth_str), int(width_str)
    if "X" in text:
        depth_str, width_str = text.split("X", maxsplit=1)
        return int(depth_str), int(width_str)
    if "," in text:
        depth_str, width_str = text.split(",", maxsplit=1)
        return int(depth_str), int(width_str)
    raise ValueError(f"Unsupported config token '{token}'")


def get_selected_configs() -> list[tuple[int, int]]:
    config_filter = os.environ.get("SIGN_CODE_CONFIGS", "").strip()
    depth_filter = os.environ.get("SIGN_CODE_DEPTHS", "").strip()
    width_filter = os.environ.get("SIGN_CODE_WIDTHS", "").strip()

    all_configs = [(depth, width) for depth in DEPTHS for width in WIDTHS]
    if config_filter:
        normalized = config_filter.replace(";", " ").replace(":", " ")
        requested = {parse_config_token(token) for token in normalized.split() if token.strip()}
        return [(depth, width) for depth, width in all_configs if (depth, width) in requested]

    selected_depths = DEPTHS
    selected_widths = WIDTHS
    if depth_filter:
        selected_depths = [int(token.strip()) for token in depth_filter.split(",") if token.strip()]
    if width_filter:
        selected_widths = [int(token.strip()) for token in width_filter.split(",") if token.strip()]
    return [(depth, width) for depth, width in all_configs if depth in selected_depths and width in selected_widths]


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=JSON_INDENT, sort_keys=True, cls=NumpyEncoder), encoding="utf-8")


def load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return {} if default is None else default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def estimate_code_storage_bytes(num_samples: int, total_dim: int) -> int:
    sign_bytes = num_samples * total_dim
    mag_bytes = num_samples * total_dim * 2
    last_layer_bytes = num_samples * total_dim * 0
    logits_bytes = num_samples * NUM_CLASSES * 4
    return int(sign_bytes + mag_bytes + logits_bytes + last_layer_bytes)


def should_subsample_train_codes(depth: int, width: int, threshold_bytes: int = DEFAULT_MAX_FULL_TRAIN_BYTES) -> bool:
    total_dim = depth * width
    approx = estimate_code_storage_bytes(TRAIN_SAMPLES, total_dim)
    return approx > threshold_bytes


def analysis_subset_index_path() -> Path:
    return RESULTS_DIR / "analysis_subset_indices.npy"


def knn_subset_index_path() -> Path:
    return RESULTS_DIR / "knn_subset_indices.npy"


def get_or_create_stratified_subset_indices(
    labels: np.ndarray,
    subset_size: int,
    path: Path,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    if path.exists():
        saved = np.load(path)
        if saved.shape[0] == subset_size and saved.size > 0 and int(saved.max()) < labels.shape[0]:
            return saved.astype(np.int64)
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    classes = np.unique(labels)
    per_class = subset_size // len(classes)
    remainder = subset_size % len(classes)
    for idx, cls in enumerate(classes):
        cls_indices = np.flatnonzero(labels == cls)
        take = per_class + (1 if idx < remainder else 0)
        if cls_indices.size < take:
            raise ValueError(f"class {cls} has only {cls_indices.size} samples, need {take}")
        chosen = rng.choice(cls_indices, size=take, replace=False)
        indices.extend(int(v) for v in chosen.tolist())
    subset = np.asarray(indices, dtype=np.int64)
    rng.shuffle(subset)
    np.save(path, subset)
    return subset


@dataclass
class ExtractionBundle:
    sign_codes: np.ndarray
    magnitudes: np.ndarray
    last_layer_signs: np.ndarray
    last_layer_magnitudes: np.ndarray
    last_hidden: np.ndarray
    labels: np.ndarray
    logits: np.ndarray
    layer_dims: list[int]


@torch.no_grad()
def extract_sign_codes_and_magnitudes(
    model: FFNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_samples: int | None = None,
) -> ExtractionBundle:
    model.eval()

    all_signs: list[np.ndarray] = []
    all_mags: list[np.ndarray] = []
    all_last_signs: list[np.ndarray] = []
    all_last_mags: list[np.ndarray] = []
    all_last_hidden: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    layer_dims: list[int] = []
    collected = 0

    with torch.inference_mode():
        for x, y in loader:
            if max_samples is not None and collected >= max_samples:
                break
            x = x.to(device, non_blocking=True)
            cache = model.forward_with_cache(x)
            preacts = cache["preacts"]
            activations = cache["activations"]
            logits = cache["logits"]
            if not layer_dims:
                layer_dims = [int(z.shape[1]) for z in preacts]

            batch_signs = []
            batch_mags = []
            for z in preacts:
                sign = torch.where(z > 0, torch.ones_like(z), -torch.ones_like(z))
                batch_signs.append(sign.to(torch.int8).cpu().numpy())
                batch_mags.append(z.abs().to(torch.float16).cpu().numpy())

            full_signs = np.concatenate(batch_signs, axis=1)
            full_mags = np.concatenate(batch_mags, axis=1)
            last_signs = batch_signs[-1]
            last_mags = batch_mags[-1]
            last_hidden = activations[-1].to(torch.float32).cpu().numpy()
            logits_np = logits.to(torch.float32).cpu().numpy()
            labels_np = y.numpy()

            if max_samples is not None:
                remaining = max_samples - collected
                if remaining < full_signs.shape[0]:
                    full_signs = full_signs[:remaining]
                    full_mags = full_mags[:remaining]
                    last_signs = last_signs[:remaining]
                    last_mags = last_mags[:remaining]
                    last_hidden = last_hidden[:remaining]
                    logits_np = logits_np[:remaining]
                    labels_np = labels_np[:remaining]

            all_signs.append(full_signs)
            all_mags.append(full_mags)
            all_last_signs.append(last_signs)
            all_last_mags.append(last_mags)
            all_last_hidden.append(last_hidden)
            all_labels.append(labels_np)
            all_logits.append(logits_np)
            collected += labels_np.shape[0]

    return ExtractionBundle(
        sign_codes=np.concatenate(all_signs, axis=0),
        magnitudes=np.concatenate(all_mags, axis=0),
        last_layer_signs=np.concatenate(all_last_signs, axis=0),
        last_layer_magnitudes=np.concatenate(all_last_mags, axis=0),
        last_hidden=np.concatenate(all_last_hidden, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        logits=np.concatenate(all_logits, axis=0),
        layer_dims=layer_dims,
    )


def save_extraction_bundle(path: Path, bundle: ExtractionBundle, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sign_codes=bundle.sign_codes.astype(np.int8),
        magnitudes=bundle.magnitudes.astype(np.float16),
        last_layer_signs=bundle.last_layer_signs.astype(np.int8),
        last_layer_magnitudes=bundle.last_layer_magnitudes.astype(np.float16),
        last_hidden=bundle.last_hidden.astype(np.float32),
        labels=bundle.labels.astype(np.int64),
        logits=bundle.logits.astype(np.float32),
        layer_dims=np.asarray(bundle.layer_dims, dtype=np.int64),
        metadata_json=np.asarray(json.dumps(metadata), dtype=np.str_),
    )


def load_codes(depth: int, width: int, split: str) -> dict[str, Any]:
    path = code_path(depth, width, split)
    data = np.load(path, allow_pickle=True)
    metadata = json.loads(str(data["metadata_json"])) if "metadata_json" in data else {}
    return {
        "sign_codes": data["sign_codes"],
        "magnitudes": data["magnitudes"],
        "last_layer_signs": data["last_layer_signs"],
        "last_layer_magnitudes": data["last_layer_magnitudes"],
        "last_hidden": data["last_hidden"],
        "labels": data["labels"],
        "logits": data["logits"],
        "layer_dims": data["layer_dims"].tolist(),
        "metadata": metadata,
    }


def validate_codes(codes: dict[str, Any], depth: int, width: int, split: str) -> None:
    expected_dim = depth * width
    actual_dim = int(codes["sign_codes"].shape[1])
    layer_dim_sum = int(sum(codes["layer_dims"]))
    if actual_dim != expected_dim:
        raise ValueError(f"{split} codes for L={depth}, D={width} have sign dim {actual_dim}, expected {expected_dim}")
    if layer_dim_sum != expected_dim:
        raise ValueError(f"{split} codes for L={depth}, D={width} have layer_dims sum {layer_dim_sum}, expected {expected_dim}")
    if int(codes["last_layer_signs"].shape[1]) != width:
        raise ValueError(f"{split} codes for L={depth}, D={width} have last-layer dim {codes['last_layer_signs'].shape[1]}, expected {width}")
    if int(codes["last_hidden"].shape[1]) != width:
        raise ValueError(f"{split} codes for L={depth}, D={width} have last hidden dim {codes['last_hidden'].shape[1]}, expected {width}")


def evaluate_model(model: FFNN, loader: torch.utils.data.DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    autocast_enabled = device.type == "cuda"
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                logits = model(x)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += y.size(0)
    return correct / max(total, 1)


def train_epoch(
    model: FFNN,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    autocast_enabled = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        batch = y.size(0)
        running_loss += float(loss.item()) * batch
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += batch
    return running_loss / max(total, 1), correct / max(total, 1)


def create_adam_optimizer(model: nn.Module, lr: float = DEFAULT_LR, weight_decay: float = DEFAULT_WEIGHT_DECAY) -> torch.optim.Optimizer:
    kwargs: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if torch.cuda.is_available():
        try:
            return torch.optim.Adam(model.parameters(), fused=True, **kwargs)
        except TypeError:
            pass
    return torch.optim.Adam(model.parameters(), **kwargs)


def maybe_compile_model(model: nn.Module) -> nn.Module:
    if not torch.cuda.is_available() or not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model, mode="max-autotune")
    except Exception:  # noqa: BLE001
        return model


def load_model_from_checkpoint(depth: int, width: int, device: torch.device) -> tuple[FFNN, dict[str, Any]]:
    path = checkpoint_path(depth, width)
    payload = torch.load(path, map_location=device)
    model = FFNN(depth=depth, width=width).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload


def get_layer_slices(layer_dims: Sequence[int]) -> list[slice]:
    slices: list[slice] = []
    start = 0
    for dim in layer_dims:
        slices.append(slice(start, start + int(dim)))
        start += int(dim)
    return slices


def stratified_split_indices(labels: np.ndarray, val_fraction: float = 0.2, seed: int = DEFAULT_SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in np.unique(labels):
        cls_idx = np.flatnonzero(labels == cls)
        cls_idx = rng.permutation(cls_idx)
        n_val = max(1, int(round(val_fraction * cls_idx.shape[0])))
        val_idx.extend(int(v) for v in cls_idx[:n_val].tolist())
        train_idx.extend(int(v) for v in cls_idx[n_val:].tolist())
    train_arr = np.asarray(train_idx, dtype=np.int64)
    val_arr = np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_arr)
    rng.shuffle(val_arr)
    return train_arr, val_arr


def signs_to_binary(sign_codes: np.ndarray) -> np.ndarray:
    return (sign_codes > 0).astype(np.float32)


def compute_mutual_information(sign_codes: np.ndarray, labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    x = signs_to_binary(sign_codes)
    n = x.shape[0]
    p_x1 = x.mean(axis=0)
    p_x0 = 1.0 - p_x1
    mi = np.zeros(x.shape[1], dtype=np.float64)
    label_probs = np.bincount(labels, minlength=num_classes).astype(np.float64) / max(n, 1)
    eps = 1.0e-12

    for cls in range(num_classes):
        cls_mask = labels == cls
        if not np.any(cls_mask):
            continue
        p_y = label_probs[cls]
        x_cls = x[cls_mask]
        p_xy1 = x_cls.mean(axis=0) * p_y
        p_xy0 = (1.0 - x_cls.mean(axis=0)) * p_y

        denom1 = np.clip(p_x1 * p_y, eps, None)
        denom0 = np.clip(p_x0 * p_y, eps, None)
        term1 = np.where(p_xy1 > 0, p_xy1 * np.log(np.clip(p_xy1, eps, None) / denom1), 0.0)
        term0 = np.where(p_xy0 > 0, p_xy0 * np.log(np.clip(p_xy0, eps, None) / denom0), 0.0)
        mi += term1 + term0
    return mi.astype(np.float64)


def compute_naive_bayes_statistics(
    sign_codes: np.ndarray,
    labels: np.ndarray,
    num_classes: int = NUM_CLASSES,
    empirical_prior: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    x = signs_to_binary(sign_codes)
    probs = np.zeros((num_classes, x.shape[1]), dtype=np.float64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    for cls in range(num_classes):
        mask = labels == cls
        cls_count = max(int(mask.sum()), 0)
        if cls_count == 0:
            probs[cls] = 0.5
            continue
        positives = x[mask].sum(axis=0)
        probs[cls] = (positives + 1.0) / (cls_count + 2.0)
    priors = counts / max(counts.sum(), 1.0) if empirical_prior else np.full(num_classes, 1.0 / num_classes)
    return probs, np.log(np.clip(priors, 1.0e-12, None))


def naive_bayes_log_posteriors(sign_codes: np.ndarray, probs: np.ndarray, log_priors: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    x = signs_to_binary(sign_codes)
    log_p = np.log(np.clip(probs, 1.0e-12, 1.0 - 1.0e-12))
    log_1mp = np.log(np.clip(1.0 - probs, 1.0e-12, 1.0 - 1.0e-12))
    outputs: list[np.ndarray] = []
    for start in range(0, x.shape[0], chunk_size):
        chunk = x[start : start + chunk_size]
        ll = chunk @ log_p.T + (1.0 - chunk) @ log_1mp.T
        outputs.append(ll + log_priors[None, :])
    return np.concatenate(outputs, axis=0)


def naive_bayes_predict(sign_codes: np.ndarray, probs: np.ndarray, log_priors: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    return naive_bayes_log_posteriors(sign_codes, probs, log_priors, chunk_size=chunk_size).argmax(axis=1)


def naive_bayes_nll(sign_codes: np.ndarray, labels: np.ndarray, probs: np.ndarray, log_priors: np.ndarray) -> float:
    logits = naive_bayes_log_posteriors(sign_codes, probs, log_priors)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs_post = np.exp(shifted)
    probs_post = probs_post / probs_post.sum(axis=1, keepdims=True)
    return float(log_loss(labels, probs_post, labels=np.arange(NUM_CLASSES)))


def weighted_hamming_knn_predict(
    train_sign_codes: np.ndarray,
    train_labels: np.ndarray,
    test_sign_codes: np.ndarray,
    k: int = 15,
    weights: np.ndarray | None = None,
    chunk_size: int = DEFAULT_KNN_CHUNK_SIZE,
) -> np.ndarray:
    if torch.cuda.is_available():
        return weighted_hamming_knn_predict_torch(
            train_sign_codes=train_sign_codes,
            train_labels=train_labels,
            test_sign_codes=test_sign_codes,
            k=k,
            weights=weights,
            chunk_size=chunk_size,
            device=torch.device("cuda"),
        )

    x_train = signs_to_binary(train_sign_codes)
    x_test = signs_to_binary(test_sign_codes)
    if weights is None:
        weights = np.ones(x_train.shape[1], dtype=np.float32)
    weights = weights.astype(np.float32)
    total_weight = float(np.clip(weights.sum(), 1.0e-12, None))
    weighted_train = x_train * weights[None, :]
    weighted_inv_train = (1.0 - x_train) * weights[None, :]

    preds = np.empty(x_test.shape[0], dtype=np.int64)
    total_chunks = max(1, math.ceil(x_test.shape[0] / chunk_size))
    for start in range(0, x_test.shape[0], chunk_size):
        chunk = x_test[start : start + chunk_size]
        dists = chunk @ weighted_inv_train.T + (1.0 - chunk) @ weighted_train.T
        dists = dists / total_weight
        nn_idx = np.argpartition(dists, kth=min(k - 1, dists.shape[1] - 1), axis=1)[:, :k]
        for row, neighbors in enumerate(nn_idx):
            labels = train_labels[neighbors]
            preds[start + row] = int(np.bincount(labels, minlength=NUM_CLASSES).argmax())
        chunk_id = start // chunk_size + 1
        if total_chunks > 4 and (chunk_id == 1 or chunk_id % 10 == 0 or chunk_id == total_chunks):
            print(f"[knn-cpu] processed {chunk_id}/{total_chunks} chunks", flush=True)
    return preds


def weighted_hamming_knn_predict_torch(
    train_sign_codes: np.ndarray,
    train_labels: np.ndarray,
    test_sign_codes: np.ndarray,
    k: int = 15,
    weights: np.ndarray | None = None,
    chunk_size: int = DEFAULT_KNN_CHUNK_SIZE,
    device: torch.device | None = None,
) -> np.ndarray:
    device = torch.device("cuda") if device is None else device
    x_train = torch.from_numpy(signs_to_binary(train_sign_codes)).to(device=device, dtype=torch.float32)
    x_test = torch.from_numpy(signs_to_binary(test_sign_codes)).to(device=device, dtype=torch.float32)
    label_tensor = torch.from_numpy(train_labels.astype(np.int64)).to(device=device)
    if weights is None:
        weight_tensor = torch.ones(x_train.shape[1], device=device, dtype=torch.float32)
    else:
        weight_tensor = torch.from_numpy(weights.astype(np.float32)).to(device=device, dtype=torch.float32)
    total_weight = float(weight_tensor.sum().clamp_min(1.0e-6).item())
    weighted_train = x_train * weight_tensor.unsqueeze(0)
    weighted_inv_train = (1.0 - x_train) * weight_tensor.unsqueeze(0)

    preds = np.empty(x_test.shape[0], dtype=np.int64)
    bincount_basis = torch.arange(NUM_CLASSES, device=device)
    total_chunks = max(1, math.ceil(x_test.shape[0] / chunk_size))
    with torch.inference_mode():
        for start in range(0, x_test.shape[0], chunk_size):
            chunk = x_test[start : start + chunk_size]
            dists = chunk @ weighted_inv_train.T + (1.0 - chunk) @ weighted_train.T
            dists = dists / total_weight
            _, nn_idx = torch.topk(dists, k=min(k, dists.shape[1]), dim=1, largest=False)
            nn_labels = label_tensor[nn_idx]
            votes = (nn_labels.unsqueeze(-1) == bincount_basis.view(1, 1, -1)).sum(dim=1)
            preds[start : start + chunk.shape[0]] = votes.argmax(dim=1).cpu().numpy()
            chunk_id = start // chunk_size + 1
            if total_chunks > 4 and (chunk_id == 1 or chunk_id % 10 == 0 or chunk_id == total_chunks):
                print(f"[knn-gpu] processed {chunk_id}/{total_chunks} chunks", flush=True)
    return preds


def logistic_regression_cv_accuracy(
    train_sign_codes: np.ndarray,
    train_labels: np.ndarray,
    test_sign_codes: np.ndarray,
    test_labels: np.ndarray,
    c_values: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    seed: int = DEFAULT_SEED,
    n_splits: int = 5,
    max_iter: int = 1000,
) -> tuple[float, float]:
    x_train = signs_to_binary(train_sign_codes)
    x_test = signs_to_binary(test_sign_codes)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_jobs = 1

    best_c = float(c_values[0])
    best_score = -float("inf")
    for c_value in c_values:
        scores: list[float] = []
        for tr_idx, val_idx in skf.split(x_train, train_labels):
            clf = LogisticRegression(
                C=float(c_value),
                max_iter=max_iter,
                solver="saga",
                n_jobs=n_jobs,
                random_state=seed,
            )
            clf.fit(x_train[tr_idx], train_labels[tr_idx])
            scores.append(float(clf.score(x_train[val_idx], train_labels[val_idx])))
        score = float(np.mean(scores))
        if score > best_score:
            best_score = score
            best_c = float(c_value)

    final = LogisticRegression(
        C=best_c,
        max_iter=max_iter,
        solver="saga",
        n_jobs=n_jobs,
        random_state=seed,
    )
    final.fit(x_train, train_labels)
    acc = float(final.score(x_test, test_labels))
    return acc, best_c


def compute_participation_ratio(values: np.ndarray) -> float:
    total = float(np.sum(values))
    denom = float(np.sum(np.square(values)))
    if denom <= 0.0:
        return 0.0
    return (total * total) / denom


def chernoff_information_vectorized(p_a: np.ndarray, p_b: np.ndarray, n_grid: int = 33) -> np.ndarray:
    lambdas = np.linspace(0.01, 0.99, n_grid, dtype=np.float64)
    terms = []
    for lam in lambdas:
        term = np.power(p_a, lam) * np.power(p_b, 1.0 - lam) + np.power(1.0 - p_a, lam) * np.power(1.0 - p_b, 1.0 - lam)
        terms.append(term)
    stacked = np.stack(terms, axis=0)
    return -np.log(np.clip(np.min(stacked, axis=0), 1.0e-12, None))


def fit_origin_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denom = float(np.dot(x, x))
    slope = float(np.dot(x, y) / denom) if denom > 0 else 0.0
    preds = slope * x
    return slope, float(r2_score(y, preds)) if y.size > 1 else 0.0


def compute_r2(x: np.ndarray, y: np.ndarray, degree: int = 1) -> float:
    if x.size < degree + 2:
        return 0.0
    coeffs = np.polyfit(x, y, deg=degree)
    preds = np.polyval(coeffs, x)
    return float(r2_score(y, preds))


def to_grid(records: dict[str, dict[str, Any]], field: str) -> np.ndarray:
    grid = np.full((len(DEPTHS), len(WIDTHS)), np.nan, dtype=np.float64)
    for i, depth in enumerate(DEPTHS):
        for j, width in enumerate(WIDTHS):
            key = config_key(depth, width)
            if key in records and field in records[key]:
                grid[i, j] = float(records[key][field])
    return grid


def draw_heatmap(grid: np.ndarray, title: str, path: Path, fmt: str = ".3f", cmap: str = "viridis", vmin: float | None = None, vmax: float | None = None) -> None:
    configure_plotting()
    plt.figure()
    if sns is not None:
        sns.heatmap(
            grid,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=WIDTHS,
            yticklabels=DEPTHS,
            vmin=vmin,
            vmax=vmax,
        )
    else:
        ax = plt.gca()
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(WIDTHS)), labels=WIDTHS)
        ax.set_yticks(np.arange(len(DEPTHS)), labels=DEPTHS)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                value = grid[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:{fmt}}", ha="center", va="center", color="white", fontsize=9)
        plt.colorbar(im, ax=ax)
    plt.xlabel("Width D")
    plt.ylabel("Depth L")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def safe_run_per_config(
    label: str,
    fn,
    result_store: dict[str, Any],
    depth: int,
    width: int,
) -> None:
    key = config_key(depth, width)
    try:
        result_store[key] = fn(depth, width)
    except Exception as exc:  # noqa: BLE001
        result_store[key] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(f"[{label}] failed for {key}: {exc}", file=sys.stderr, flush=True)


def correlation_pair(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 2:
        return {"pearson": float("nan"), "spearman": float("nan")}
    return {
        "pearson": float(pearsonr(x_arr, y_arr).statistic),
        "spearman": float(spearmanr(x_arr, y_arr).statistic),
    }


def compute_margins(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    correct = logits[np.arange(labels.shape[0]), labels]
    masked = logits.copy()
    masked[np.arange(labels.shape[0]), labels] = -np.inf
    runner_up = masked.max(axis=1)
    return correct - runner_up


def compute_layerwise_cvm(sign_codes: np.ndarray, magnitudes: np.ndarray, layer_dims: Sequence[int]) -> list[float]:
    slices = get_layer_slices(layer_dims)
    out: list[float] = []
    for layer_slice in slices:
        signs = sign_codes[:, layer_slice]
        mags = magnitudes[:, layer_slice].astype(np.float32)
        active = signs > 0
        active_counts = active.sum(axis=0)
        means = np.divide(
            (mags * active).sum(axis=0),
            np.clip(active_counts, 1, None),
            where=np.ones_like(active_counts, dtype=bool),
        )
        devs = (mags - means[None, :])[active]
        sigma = float(devs.std()) if devs.size else 0.0
        valid = active_counts > 0
        mu = float(means[valid].mean()) if np.any(valid) else 0.0
        out.append(sigma / max(mu, 1.0e-12))
    return out


@torch.no_grad()
def compute_positive_activation_means(model: FFNN, loader: torch.utils.data.DataLoader, device: torch.device) -> tuple[float, dict[int, float], dict[int, np.ndarray]]:
    total_sum = 0.0
    total_count = 0
    layer_sums = {idx: None for idx in range(model.depth)}
    layer_counts = {idx: None for idx in range(model.depth)}

    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        for idx, z in enumerate(cache["preacts"]):
            z_cpu = z.detach().cpu()
            active = z_cpu > 0
            if layer_sums[idx] is None:
                layer_sums[idx] = torch.zeros(z_cpu.shape[1], dtype=torch.float64)
                layer_counts[idx] = torch.zeros(z_cpu.shape[1], dtype=torch.float64)
            layer_sums[idx] += (z_cpu.clamp_min(0)).sum(dim=0).to(torch.float64)
            layer_counts[idx] += active.sum(dim=0).to(torch.float64)
            total_sum += float(z_cpu.clamp_min(0).sum().item())
            total_count += int(active.sum().item())

    global_mean = total_sum / max(total_count, 1)
    layer_scalar_means: dict[int, float] = {}
    layer_vector_means: dict[int, np.ndarray] = {}
    for idx in range(model.depth):
        sums = layer_sums[idx]
        counts = layer_counts[idx]
        vec = (sums / counts.clamp_min(1.0)).numpy().astype(np.float32)
        layer_vector_means[idx] = vec
        layer_scalar_means[idx] = float(vec.mean())
    return global_mean, layer_scalar_means, layer_vector_means


@torch.no_grad()
def magnitude_replacement_accuracy(
    model: FFNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    replace_layers: set[int],
    replacement_values: dict[int, float],
) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        logits = model.forward_with_fixed_gates(
            x,
            fixed_gates=[gate.detach() for gate in cache["gates"]],
            replace_layers=replace_layers,
            replacement_values=replacement_values,
        )
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


def compute_gate_domination_stats(
    train_codes: dict[str, Any],
    model: FFNN,
) -> tuple[float, float, float]:
    logits = train_codes["logits"].astype(np.float64)
    labels = train_codes["labels"].astype(np.int64)
    margins = compute_margins(logits, labels)
    gamma_min = float(np.min(margins))

    last_signs = train_codes["last_layer_signs"]
    last_magnitudes = train_codes["last_layer_magnitudes"].astype(np.float32)
    gates = (last_signs > 0).astype(np.float32)
    active_counts = np.clip(gates.sum(axis=0), 1.0, None)
    mu_bar = (last_magnitudes * gates).sum(axis=0) / active_counts

    weight = model.output_layer.weight.detach().cpu().numpy().astype(np.float32)
    bias = model.output_layer.bias.detach().cpu().numpy().astype(np.float32)
    gate_logits = gates @ (weight * mu_bar[None, :]).T
    residual = logits - gate_logits - bias[None, :]
    epsilon_max = float(np.max(np.abs(residual)))
    ratio = gamma_min / max(2.0 * epsilon_max, 1.0e-12)
    return gamma_min, epsilon_max, ratio


def nearest_neighbor_statistics(
    train_sign_codes: np.ndarray,
    train_labels: np.ndarray,
    test_sign_codes: np.ndarray,
    test_labels: np.ndarray,
    train_logits: np.ndarray,
    test_logits: np.ndarray,
    output_weights: np.ndarray,
    chunk_size: int = DEFAULT_KNN_CHUNK_SIZE,
) -> dict[str, float]:
    if torch.cuda.is_available():
        return nearest_neighbor_statistics_torch(
            train_sign_codes=train_sign_codes,
            train_labels=train_labels,
            test_sign_codes=test_sign_codes,
            test_labels=test_labels,
            train_logits=train_logits,
            test_logits=test_logits,
            output_weights=output_weights,
            chunk_size=chunk_size,
            device=torch.device("cuda"),
        )

    x_train = signs_to_binary(train_sign_codes)
    x_test = signs_to_binary(test_sign_codes)
    b_inf = float(np.max(np.abs(output_weights)))

    etas: list[float] = []
    same_distances: list[float] = []
    diff_distances: list[float] = []
    total_chunks = max(1, math.ceil(x_test.shape[0] / chunk_size))
    for start in range(0, x_test.shape[0], chunk_size):
        chunk = x_test[start : start + chunk_size]
        dists = chunk @ (1.0 - x_train).T + (1.0 - chunk) @ x_train.T
        nn_idx = np.argmin(dists, axis=1)
        for row, idx in enumerate(nn_idx):
            global_row = start + row
            r = float(dists[row, idx])
            if r > 0:
                delta_f = float(np.max(np.abs(test_logits[global_row] - train_logits[idx])))
                denom = b_inf * r
                if denom > 0:
                    etas.append(delta_f / denom)

            same_mask = train_labels == test_labels[global_row]
            diff_mask = ~same_mask
            if np.any(same_mask):
                same_distances.append(float(np.min(dists[row, same_mask])))
            if np.any(diff_mask):
                diff_distances.append(float(np.min(dists[row, diff_mask])))
        chunk_id = start // chunk_size + 1
        if total_chunks > 4 and (chunk_id == 1 or chunk_id % 10 == 0 or chunk_id == total_chunks):
            print(f"[tightness-cpu] processed {chunk_id}/{total_chunks} chunks", flush=True)

    return {
        "median_eta": float(np.median(etas)) if etas else float("nan"),
        "mean_eta": float(np.mean(etas)) if etas else float("nan"),
        "mean_same_class_hamming": float(np.mean(same_distances)) if same_distances else float("nan"),
        "mean_diff_class_hamming": float(np.mean(diff_distances)) if diff_distances else float("nan"),
    }


def nearest_neighbor_statistics_torch(
    train_sign_codes: np.ndarray,
    train_labels: np.ndarray,
    test_sign_codes: np.ndarray,
    test_labels: np.ndarray,
    train_logits: np.ndarray,
    test_logits: np.ndarray,
    output_weights: np.ndarray,
    chunk_size: int = DEFAULT_KNN_CHUNK_SIZE,
    device: torch.device | None = None,
) -> dict[str, float]:
    device = torch.device("cuda") if device is None else device
    x_train = torch.from_numpy(signs_to_binary(train_sign_codes)).to(device=device, dtype=torch.float32)
    x_test = torch.from_numpy(signs_to_binary(test_sign_codes)).to(device=device, dtype=torch.float32)
    train_label_t = torch.from_numpy(train_labels.astype(np.int64)).to(device=device)
    test_label_t = torch.from_numpy(test_labels.astype(np.int64)).to(device=device)
    train_logits_t = torch.from_numpy(train_logits.astype(np.float32)).to(device=device)
    test_logits_t = torch.from_numpy(test_logits.astype(np.float32)).to(device=device)
    b_inf = float(np.max(np.abs(output_weights)))

    etas: list[float] = []
    same_distances: list[float] = []
    diff_distances: list[float] = []

    with torch.inference_mode():
        total_chunks = max(1, math.ceil(x_test.shape[0] / chunk_size))
        for start in range(0, x_test.shape[0], chunk_size):
            chunk = x_test[start : start + chunk_size]
            dists = chunk @ (1.0 - x_train).T + (1.0 - chunk) @ x_train.T
            min_vals, nn_idx = torch.min(dists, dim=1)
            row_logits = test_logits_t[start : start + chunk.shape[0]]
            delta_f = torch.max(torch.abs(row_logits - train_logits_t[nn_idx]), dim=1).values
            valid = min_vals > 0
            if torch.any(valid):
                eta_vals = delta_f[valid] / (b_inf * min_vals[valid].float())
                etas.extend(eta_vals.cpu().tolist())

            row_labels = test_label_t[start : start + chunk.shape[0]]
            same_mask = train_label_t.unsqueeze(0) == row_labels.unsqueeze(1)
            inf = torch.full_like(dists, float("inf"))
            same_min = torch.where(same_mask, dists, inf).min(dim=1).values
            diff_min = torch.where(~same_mask, dists, inf).min(dim=1).values
            same_distances.extend(same_min[torch.isfinite(same_min)].cpu().tolist())
            diff_distances.extend(diff_min[torch.isfinite(diff_min)].cpu().tolist())
            chunk_id = start // chunk_size + 1
            if total_chunks > 4 and (chunk_id == 1 or chunk_id % 10 == 0 or chunk_id == total_chunks):
                print(f"[tightness-gpu] processed {chunk_id}/{total_chunks} chunks", flush=True)

    return {
        "median_eta": float(np.median(etas)) if etas else float("nan"),
        "mean_eta": float(np.mean(etas)) if etas else float("nan"),
        "mean_same_class_hamming": float(np.mean(same_distances)) if same_distances else float("nan"),
        "mean_diff_class_hamming": float(np.mean(diff_distances)) if diff_distances else float("nan"),
    }


def route_jacobian_operator_norm(
    model: FFNN,
    sample_gates: Sequence[np.ndarray],
    start_layer: int,
    iters: int = 5,
) -> float:
    width = model.width
    if start_layer >= model.depth - 1:
        return 1.0

    weights = [layer.weight.detach().cpu().numpy().astype(np.float32) for layer in model.hidden_layers]
    gates = [gate.astype(np.float32) for gate in sample_gates]

    def apply_a(vec: np.ndarray) -> np.ndarray:
        out = vec
        for idx in range(start_layer + 1, model.depth):
            out = weights[idx] @ out
            out = gates[idx] * out
        return out

    def apply_at(vec: np.ndarray) -> np.ndarray:
        out = vec
        for idx in range(model.depth - 1, start_layer, -1):
            out = gates[idx] * out
            out = weights[idx].T @ out
        return out

    v = np.random.randn(width).astype(np.float32)
    v /= max(np.linalg.norm(v), 1.0e-12)
    for _ in range(iters):
        v = apply_at(apply_a(v))
        norm = float(np.linalg.norm(v))
        if norm <= 1.0e-12:
            return 0.0
        v /= norm
    av = apply_a(v)
    return float(np.linalg.norm(av))


def route_jacobian_operator_norm_torch(
    model: FFNN,
    sample_gates: Sequence[np.ndarray],
    start_layer: int,
    device: torch.device,
    weights: Sequence[torch.Tensor] | None = None,
    iters: int = 5,
) -> float:
    width = model.width
    if start_layer >= model.depth - 1:
        return 1.0

    weights = list(weights) if weights is not None else [layer.weight.detach().to(device=device, dtype=torch.float32) for layer in model.hidden_layers]
    gates = [torch.as_tensor(gate, device=device, dtype=torch.float32) for gate in sample_gates]

    def apply_a(vec: torch.Tensor) -> torch.Tensor:
        out = vec
        for idx in range(start_layer + 1, model.depth):
            out = weights[idx] @ out
            out = gates[idx] * out
        return out

    def apply_at(vec: torch.Tensor) -> torch.Tensor:
        out = vec
        for idx in range(model.depth - 1, start_layer, -1):
            out = gates[idx] * out
            out = weights[idx].T @ out
        return out

    with torch.inference_mode():
        v = torch.randn(width, device=device, dtype=torch.float32)
        v = v / v.norm().clamp_min(1.0e-12)
        for _ in range(iters):
            v = apply_at(apply_a(v))
            norm = v.norm()
            if float(norm.item()) <= 1.0e-12:
                return 0.0
            v = v / norm
        av = apply_a(v)
        return float(av.norm().item())


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def last_layer_hessian_trace(features: np.ndarray, logits: np.ndarray) -> float:
    phi = np.concatenate([features.astype(np.float64), np.ones((features.shape[0], 1), dtype=np.float64)], axis=1)
    probs = softmax_np(logits.astype(np.float64))
    factors = np.sum(probs * (1.0 - probs), axis=1)
    norms = np.sum(phi * phi, axis=1)
    return float(np.mean(factors * norms))


def last_layer_hessian_top_eigenvalue(features: np.ndarray, logits: np.ndarray, iters: int = 15) -> float:
    phi = np.concatenate([features.astype(np.float64), np.ones((features.shape[0], 1), dtype=np.float64)], axis=1)
    probs = softmax_np(logits.astype(np.float64))
    c = probs.shape[1]
    p = phi.shape[1]

    def hessian_mv(v: np.ndarray) -> np.ndarray:
        v_mat = v.reshape(c, p)
        scores = phi @ v_mat.T
        centered = probs * scores - probs * np.sum(probs * scores, axis=1, keepdims=True)
        hv = centered.T @ phi / phi.shape[0]
        return hv.reshape(-1)

    vec = np.random.randn(c * p).astype(np.float64)
    vec /= max(np.linalg.norm(vec), 1.0e-12)
    for _ in range(iters):
        hv = hessian_mv(vec)
        norm = float(np.linalg.norm(hv))
        if norm <= 1.0e-12:
            return 0.0
        vec = hv / norm
    hv = hessian_mv(vec)
    return float(np.dot(vec, hv))


def apply_last_layer_ablation(features: np.ndarray, bit_indices: np.ndarray) -> np.ndarray:
    ablated = features.copy()
    if bit_indices.size:
        bit_indices = bit_indices[bit_indices < ablated.shape[1]]
        ablated[:, bit_indices] = 0.0
    return ablated


def evaluate_linear_readout_accuracy(features: np.ndarray, weight: np.ndarray, bias: np.ndarray, labels: np.ndarray) -> float:
    logits = features @ weight.T + bias[None, :]
    preds = logits.argmax(axis=1)
    return float(accuracy_score(labels, preds))


def perturb_last_layer_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    sigmas: Sequence[float],
    trials: int = 5,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    curves: list[dict[str, float]] = []
    for sigma in sigmas:
        accs: list[float] = []
        for _ in range(trials):
            w_tilde = weight + float(sigma) * rng.standard_normal(weight.shape)
            b_tilde = bias + float(sigma) * rng.standard_normal(bias.shape)
            accs.append(evaluate_linear_readout_accuracy(features, w_tilde, b_tilde, labels))
        curves.append({"sigma": float(sigma), "accuracy": float(np.mean(accs))})
    return curves


def format_summary_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)
