from __future__ import annotations

import json
import random
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
FFNN_REG_DIR = SCRIPT_DIR.parent / "FFNN_reg"
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from metrics import (
    MetricConfig,
    MetricState,
    build_fixed_subset_loader,
    build_sharpness_loader,
    compute_all_metrics,
)
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CONFIG_PATH = Path(__file__).with_name("train_reg.yaml")
DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": "svhn",
    "data_root": "data",
    "output_json": "",
    "seed": 0,
    "epochs": 200,
    "n_eval": 5,
    "batch_size": 128,
    "lr": 0.01,
    "min_lr": 0.0,
    "weight_decay": 1.0e-4,
    "optimizer": "sgd",
    "momentum": 0.9,
    "scheduler": "none",
    "hidden_dim": 1024,
    "depth": 6,
    "activation": "relu",
    "reg10": False,
    "reg10_weight": 1.0,
    "reg10_tau": 1.0,
    "reg10_eps": 1.0e-8,
    "reg10_layers": "all",
    "reg10_ramp_start_epoch": 5,
    "reg10_ramp_epochs": 10,
    "num_workers": 8,
    "device": "cuda",
    "no_amp": False,
    "amp_dtype": "bfloat16",
    "metrics": False,
    "n_metric": 5,
    "metric_subset_size": 2000,
    "metric_batch_size": 256,
    "metric_num_workers": 4,
    "metric_use_train_subset": True,
    "metric_autocast_dtype": "bfloat16",
    "metric_empirical_loss": False,
    "metric_parameter_norm": False,
    "metric_spectral_complexity": False,
    "metric_spectral_power_iters": 20,
    "metric_margin_eps": 1.0e-6,
    "metric_pacbayes": False,
    "metric_pacbayes_sigma_post": 0.01,
    "metric_pacbayes_sigma_prior": 0.1,
    "metric_pacbayes_mc_samples": 8,
    "metric_pacbayes_delta": 0.05,
    "metric_compression": False,
    "metric_compression_prune_fraction": 0.2,
    "metric_compression_quant_bits": 8,
    "metric_compression_overhead_bits_per_tensor": 128,
    "metric_compression_delta": 0.05,
    "metric_compression_loss_delta": False,
    "metric_path_norm": False,
    "metric_sharpness": False,
    "metric_sharpness_subset_size": 512,
    "metric_sharpness_batch_size": 128,
    "metric_sharpness_rho": 0.05,
    "metric_sharpness_eta": 0.01,
    "metric_sharpness_hessian_top_eig": False,
    "metric_sharpness_power_iters": 20,
    "metric_sharpness_compare_sam": False,
}


class FFNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        depth: int,
        activation: str,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.activation = resolve_activation_name(activation)
        self.num_classes = num_classes

        layers: List[nn.Linear] = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            init_hidden_layer(layer, self.activation)
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            dim = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)

        self.output_layer = nn.Linear(dim, num_classes)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = apply_activation(layer(x), self.activation)
        return self.output_layer(x)

    def forward_with_preactivations(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        x = x.view(x.size(0), -1)
        preactivations: List[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            preactivations.append(z)
            x = apply_activation(z, self.activation)
        return self.output_layer(x), preactivations


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {path}")
    return merge_config_with_defaults(config)


def merge_config_with_defaults(config: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(DEFAULT_CONFIG)
    for key, value in config.items():
        merged[key] = value
    return merged


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def configure_torch_runtime(device: torch.device) -> None:
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def resolve_activation_name(activation: str) -> str:
    name = activation.strip().lower()
    if name not in {"relu", "silu", "swish", "gelu", "tanh", "gaussian"}:
        raise ValueError(
            f"Unsupported activation '{activation}'. Expected one of: relu, silu, swish, gelu, tanh, gaussian"
        )
    return name


def init_hidden_layer(layer: nn.Linear, activation: str) -> None:
    if activation == "tanh":
        nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
        return
    if activation == "gaussian":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
        return
    if activation == "gelu":
        nn.init.xavier_normal_(layer.weight, gain=1.0)
        return
    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")


def apply_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "relu":
        return F.relu(x)
    if activation in {"silu", "swish"}:
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "gaussian":
        return torch.exp(-(x.square()))
    return torch.tanh(x)


def build_transforms(dataset: str) -> tuple[transforms.Compose, transforms.Compose, int]:
    if dataset == "mnist":
        tensor = transforms.ToTensor()
        return tensor, tensor, 28 * 28
    tensor = transforms.ToTensor()
    return tensor, tensor, 3 * 32 * 32


def build_datasets(config: dict[str, Any]):
    dataset_name = str(config["dataset"]).lower()
    train_tf, test_tf, input_dim = build_transforms(dataset_name)
    root = str(config["data_root"])
    if dataset_name == "mnist":
        train_ds = datasets.MNIST(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=root, train=False, transform=test_tf, download=True)
    else:
        train_ds = datasets.SVHN(root=root, split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=root, split="test", transform=test_tf, download=True)
    return train_ds, test_ds, input_dim


def build_dataset_indices(dataset) -> list[int]:
    return list(range(len(dataset)))


def build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


def parse_reg10_layers(spec: str, depth: int) -> List[int]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(depth))
    if spec == "last":
        return [depth - 1]
    layers: List[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        idx = int(token) - 1
        if idx < 0 or idx >= depth:
            raise ValueError(f"Invalid reg10 layer id '{token}' for depth={depth}")
        layers.append(idx)
    if not layers:
        raise ValueError("reg10-layers resolved to empty set")
    return sorted(set(layers))


def compute_reg10_loss(
    preacts_by_layer: Sequence[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: Sequence[int],
    tau: float,
    eps: float,
) -> torch.Tensor:
    gate_parts = [torch.sigmoid(preacts_by_layer[idx] / max(tau, 1e-8)) for idx in layer_indices]
    gates = torch.cat(gate_parts, dim=1)
    gates = gates / (gates.norm(dim=1, keepdim=True) + eps)

    total = gates.new_tensor(0.0)
    pair_count = 0
    for cls in torch.unique(labels):
        indices = torch.where(labels == cls)[0]
        n = int(indices.numel())
        if n <= 1:
            continue
        cls_gates = gates[indices]
        sim_sq = (cls_gates @ cls_gates.T).square()
        total = total + (sim_sq.sum() - torch.diagonal(sim_sq).sum())
        pair_count += n * (n - 1)
    if pair_count == 0:
        return gates.new_tensor(0.0)
    return total / float(pair_count)


def compute_reg10_strength(epoch: int, config: dict[str, Any], use_reg10: bool) -> float:
    if not use_reg10:
        return 0.0
    start_epoch = int(config["reg10_ramp_start_epoch"])
    ramp_epochs = int(config["reg10_ramp_epochs"])
    if epoch <= start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return float(config["reg10_weight"])
    ramp_progress = float(epoch - start_epoch) / float(ramp_epochs)
    ramp = min(1.0, max(0.0, ramp_progress))
    return float(config["reg10_weight"]) * ramp


def resolve_amp_dtype(config: dict[str, Any], device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    dtype_name = str(config.get("amp_dtype", "bfloat16")).strip().lower()
    if dtype_name in {"bf16", "bfloat16"}:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16
    return torch.float32


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0
    correct = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


def maybe_evaluate(
    epoch: int,
    epochs: int,
    n_eval: int,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    reg10_strength: float,
) -> tuple[float | None, float | None]:
    if epoch % n_eval != 0 and epoch != epochs:
        return None, None
    train_acc = evaluate(model, train_loader, device)
    test_acc = evaluate(model, test_loader, device)
    print(
        f"epoch {epoch:03d} train_acc={train_acc:.4f} test_acc={test_acc:.4f} reg10_strength={reg10_strength:.4f}",
        flush=True,
    )
    return train_acc, test_acc


def write_result_json(output_path: Path, payload: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_result_payload(
    *,
    train_accuracy: float | None,
    test_accuracy: float | None,
    reg10_strength: float,
    metrics_history: list[dict[str, object]],
    final_metrics: dict[str, object] | None,
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, object]:
    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "train_error": (1.0 - train_accuracy) if train_accuracy is not None else None,
        "test_error": (1.0 - test_accuracy) if test_accuracy is not None else None,
        "reg10_strength": reg10_strength,
        "metrics_history": metrics_history,
        "final_metrics": final_metrics,
        "config_path": str(config_path.resolve()),
        "config": config,
    }

def parse_seed_values(raw_seed: Any) -> list[int]:
    if isinstance(raw_seed, int):
        return [raw_seed]
    if isinstance(raw_seed, str):
        parts = [part.strip() for part in raw_seed.split(",") if part.strip()]
        if not parts:
            raise ValueError("seed must not be empty")
        return [int(part) for part in parts]
    if isinstance(raw_seed, list):
        if not raw_seed:
            raise ValueError("seed list must not be empty")
        return [int(item) for item in raw_seed]
    raise ValueError("seed must be an int, a comma-separated string, or a list of ints")


def append_seed_suffix(output_path: Path | None, seed: int, multi_seed: bool) -> Path | None:
    if output_path is None or not multi_seed:
        return output_path
    return output_path.with_name(f"{output_path.stem}_seed{seed}{output_path.suffix}")


def run_training(config: dict[str, Any], config_path: Path) -> dict[str, object]:
    config = merge_config_with_defaults(config)
    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))
    configure_torch_runtime(device)
    metric_config = MetricConfig.from_dict(config)

    train_ds, test_ds, input_dim = build_datasets(config)
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = build_loader(train_ds, batch_size, True, num_workers)
    train_eval_loader = build_loader(train_ds, batch_size, False, num_workers)
    test_loader = build_loader(test_ds, batch_size, False, num_workers)
    metric_loader = None
    sharpness_loader = None
    metric_state = MetricState()
    metrics_history: list[dict[str, object]] = []
    final_metrics: dict[str, object] = {}
    if metric_config.any_enabled():
        metric_loader, metric_indices = build_fixed_subset_loader(
            dataset=train_ds,
            subset_size=metric_config.metric_subset_size,
            batch_size=metric_config.metric_batch_size,
            num_workers=metric_config.metric_num_workers,
            seed=int(config["seed"]) + 1000,
            use_subset=metric_config.metric_use_train_subset,
            pin_memory=(device.type == "cuda"),
        )
        if metric_config.metric_sharpness:
            sharpness_loader = build_sharpness_loader(
                dataset=train_ds,
                metric_indices=metric_indices,
                subset_size=metric_config.metric_sharpness_subset_size,
                batch_size=metric_config.metric_sharpness_batch_size,
                num_workers=metric_config.metric_num_workers,
                seed=int(config["seed"]) + 2000,
                pin_memory=(device.type == "cuda"),
            )
        else:
            sharpness_loader = metric_loader

    model = FFNN(
        input_dim=input_dim,
        hidden_dim=int(config["hidden_dim"]),
        depth=int(config["depth"]),
        activation=str(config.get("activation", "relu")),
        num_classes=10,
    ).to(device)

    optimizer_name = str(config["optimizer"]).lower()
    if optimizer_name == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=float(config["lr"]),
            momentum=float(config["momentum"]),
            weight_decay=float(config["weight_decay"]),
        )
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
        )

    scheduler = None
    if str(config["scheduler"]).lower() == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(int(config["epochs"]), 1),
            eta_min=float(config["min_lr"]),
        )

    use_amp = (not bool(config["no_amp"])) and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(config, device)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    use_reg10 = bool(config["reg10"])
    reg10_layers = parse_reg10_layers(str(config["reg10_layers"]), int(config["depth"])) if use_reg10 else []
    epochs = int(config["epochs"])
    n_eval = int(config["n_eval"])
    n_metric = int(metric_config.n_metric)
    train_acc = None
    test_acc = None
    output_json = str(config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None

    for epoch in range(1, epochs + 1):
        model.train()
        reg10_strength = compute_reg10_strength(epoch, config, use_reg10)

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_reg10:
                    logits, preacts = model.forward_with_preactivations(x)
                    reg10_loss = compute_reg10_loss(
                        preacts_by_layer=preacts,
                        labels=y,
                        layer_indices=reg10_layers,
                        tau=float(config["reg10_tau"]),
                        eps=float(config["reg10_eps"]),
                    )
                else:
                    logits = model(x)
                    reg10_loss = torch.zeros((), device=device)
                loss = F.cross_entropy(logits, y) + reg10_strength * reg10_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        if scheduler is not None:
            scheduler.step()

        maybe_train_acc, maybe_test_acc = maybe_evaluate(
            epoch=epoch,
            epochs=epochs,
            n_eval=n_eval,
            model=model,
            train_loader=train_eval_loader,
            test_loader=test_loader,
            device=device,
            reg10_strength=reg10_strength,
        )
        if maybe_train_acc is not None:
            train_acc = maybe_train_acc
            test_acc = maybe_test_acc

        if metric_config.any_enabled() and metric_loader is not None and sharpness_loader is not None:
            if epoch % n_metric == 0 or epoch == epochs:
                epoch_metrics = compute_all_metrics(
                    model=model,
                    metric_loader=metric_loader,
                    sharpness_loader=sharpness_loader,
                    device=device,
                    train_size=len(train_ds),
                    config=metric_config,
                    state=metric_state,
                    use_autocast=use_amp,
                )
                history_entry: dict[str, object] = {
                    "epoch": epoch,
                    "train_accuracy": maybe_train_acc,
                    "test_accuracy": maybe_test_acc,
                }
                history_entry.update(epoch_metrics)
                metrics_history.append(history_entry)
                final_metrics = dict(epoch_metrics)
                summary_parts = [f"epoch {epoch:03d} metrics"]
                if "empirical_train_ce" in epoch_metrics:
                    summary_parts.append(f"ce={float(epoch_metrics['empirical_train_ce']):.4f}")
                if "spectral_complexity_q10margin" in epoch_metrics:
                    summary_parts.append(f"spec_q10={float(epoch_metrics['spectral_complexity_q10margin']):.4f}")
                if "normalized_sharpness" in epoch_metrics:
                    summary_parts.append(f"nsharp={float(epoch_metrics['normalized_sharpness']):.4f}")
                if "pacbayes_bound_proxy_ce" in epoch_metrics:
                    summary_parts.append(f"pb_ce={float(epoch_metrics['pacbayes_bound_proxy_ce']):.4f}")
                print(" ".join(summary_parts), flush=True)

                if output_path is not None:
                    current_train_acc = train_acc if train_acc is not None else maybe_train_acc
                    current_test_acc = test_acc if test_acc is not None else maybe_test_acc
                    interim_result = build_result_payload(
                        train_accuracy=current_train_acc,
                        test_accuracy=current_test_acc,
                        reg10_strength=reg10_strength,
                        metrics_history=metrics_history,
                        final_metrics=final_metrics,
                        config=config,
                        config_path=config_path,
                    )
                    write_result_json(output_path, interim_result)

    if train_acc is None or test_acc is None:
        train_acc = evaluate(model, train_eval_loader, device)
        test_acc = evaluate(model, test_loader, device)

    final_reg10_strength = (
        compute_reg10_strength(epochs, config, use_reg10)
        if use_reg10
        else 0.0
    )

    result = build_result_payload(
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        reg10_strength=final_reg10_strength,
        metrics_history=metrics_history,
        final_metrics=final_metrics,
        config=config,
        config_path=config_path,
    )

    if output_path is not None:
        write_result_json(output_path, result)

    return result


def main() -> None:
    config_path = CONFIG_PATH
    base_config = load_config(config_path)
    seed_values = parse_seed_values(base_config["seed"])
    multi_seed = len(seed_values) > 1
    results: list[dict[str, object]] = []

    for seed in seed_values:
        config = dict(base_config)
        config["seed"] = int(seed)
        output_json = str(config["output_json"]).strip()
        output_path = Path(output_json) if output_json else None
        resolved_output_path = append_seed_suffix(output_path, int(seed), multi_seed)
        if resolved_output_path is not None:
            config["output_json"] = str(resolved_output_path)

        result = run_training(config, config_path)
        results.append(result)
        print(json.dumps({"seed": int(seed), **result}))

    if multi_seed:
        print(json.dumps({"runs": results}))


if __name__ == "__main__":
    main()
