from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, resnet18, resnet34, resnet50
from torchvision.models.resnet import ResNet


CONFIG_PATH = Path(__file__).with_name("train_resnet.yaml")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected mapping in {path}")
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def write_result_json(output_path: Path, payload: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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
        train_ops.extend(
            [
                transforms.Resize(32),
                transforms.RandomCrop(32, padding=4),
            ]
        )
        test_ops.append(transforms.Resize(32))
    else:
        train_ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )

    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    test_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    input_channels = 1 if dataset_name == "mnist" else 3
    return transforms.Compose(train_ops), transforms.Compose(test_ops), input_channels


def build_datasets(config: dict[str, Any]):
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

    # CIFAR/SVHN-style stem works better for 32x32 inputs than the ImageNet default.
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


def count_resnet_hidden_layers(model: ResNet) -> int:
    return sum(len(getattr(model, layer_name)) for layer_name in ("layer1", "layer2", "layer3", "layer4"))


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


def compute_reg10_cont_loss(
    hidden_states_by_layer: Sequence[torch.Tensor],
    labels: torch.Tensor,
    layer_indices: Sequence[int],
    eps: float,
) -> torch.Tensor:
    reps = torch.cat([hidden_states_by_layer[idx] for idx in layer_indices], dim=1)
    reps = reps / (reps.norm(dim=1, keepdim=True) + eps)

    total = reps.new_tensor(0.0)
    pair_count = 0
    for cls in torch.unique(labels):
        indices = torch.where(labels == cls)[0]
        n = int(indices.numel())
        if n <= 1:
            continue
        cls_reps = reps[indices]
        sim_sq = (cls_reps @ cls_reps.T).square()
        total = total + (sim_sq.sum() - torch.diagonal(sim_sq).sum())
        pair_count += n * (n - 1)
    if pair_count == 0:
        return reps.new_tensor(0.0)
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


def forward_resnet_with_hidden_states(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
    if not isinstance(model, ResNet):
        raise TypeError("Expected a torchvision.models.resnet.ResNet instance")

    hidden_state_count = count_resnet_hidden_layers(model)
    hidden_states: List[torch.Tensor | None] = [None] * hidden_state_count
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def make_block_hook(idx: int):
        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            hidden_states[idx] = F.adaptive_avg_pool2d(output, output_size=1).flatten(1)

        return hook

    block_idx = 0
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        for block in getattr(model, layer_name):
            handles.append(block.register_forward_hook(make_block_hook(block_idx)))
            block_idx += 1

    try:
        logits = model(x)
    finally:
        for handle in handles:
            handle.remove()

    if any(hidden_state is None for hidden_state in hidden_states):
        raise RuntimeError("Failed to capture all ResNet hidden states")

    return logits, [hidden_state for hidden_state in hidden_states if hidden_state is not None]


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


def resolve_model_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_suffix(".pt")


def resolve_split_indices_output_path(output_path: Path | None) -> Path | None:
    if output_path is None:
        return None
    return output_path.with_name(f"{output_path.stem}_split_indices.json")


def write_split_indices(
    output_path: Path,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    config: dict[str, Any],
) -> None:
    payload = {
        "dataset": str(config["dataset"]).lower(),
        "seed": int(config["seed"]),
        "train_indices": list(train_indices),
        "test_indices": list(test_indices),
    }
    write_result_json(output_path, payload)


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


def parse_activation_values(config: dict[str, Any]) -> list[str]:
    raw_activations = config.get("activations")
    if raw_activations is not None:
        if isinstance(raw_activations, str):
            parts = [part.strip().lower() for part in raw_activations.split(",") if part.strip()]
            if not parts:
                raise ValueError("activations must not be empty")
            return parts
        if isinstance(raw_activations, list):
            if not raw_activations:
                raise ValueError("activations list must not be empty")
            return [str(item).strip().lower() for item in raw_activations]
        raise ValueError("activations must be a list of strings or a comma-separated string")

    raw_activation = config.get("activation", "relu")
    if isinstance(raw_activation, list):
        if not raw_activation:
            raise ValueError("activation list must not be empty")
        return [str(item).strip().lower() for item in raw_activation]
    if isinstance(raw_activation, str):
        parts = [part.strip().lower() for part in raw_activation.split(",") if part.strip()]
        if not parts:
            raise ValueError("activation must not be empty")
        return parts
    return [str(raw_activation).strip().lower()]


def append_seed_suffix(output_path: Path | None, seed: int, multi_seed: bool) -> Path | None:
    if output_path is None or not multi_seed:
        return output_path
    return output_path.with_name(f"{output_path.stem}_seed{seed}{output_path.suffix}")


def append_activation_suffix(output_path: Path | None, activation: str, multi_activation: bool) -> Path | None:
    if output_path is None or not multi_activation:
        return output_path
    return output_path.with_name(f"{output_path.stem}_{activation}{output_path.suffix}")


def build_model_checkpoint(
    model: nn.Module,
    train_accuracy: float,
    test_accuracy: float,
    config: dict[str, Any],
    split_indices_path: str | None,
) -> dict[str, object]:
    return {
        "model_state": model.state_dict(),
        "architecture": str(config.get("architecture", "resnet18")).lower(),
        "num_classes": int(config.get("num_classes", 10)),
        "input_channels": int(config.get("input_channels", 3)),
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "config": config,
        "split_indices_path": split_indices_path,
    }


def run_training(config: dict[str, Any]) -> dict[str, object]:
    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))

    train_ds, test_ds, input_channels = build_datasets(config)
    train_indices = build_dataset_indices(train_ds)
    test_indices = build_dataset_indices(test_ds)

    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = build_loader(train_ds, batch_size, True, num_workers)
    train_eval_loader = build_loader(train_ds, batch_size, False, num_workers)
    test_loader = build_loader(test_ds, batch_size, False, num_workers)

    num_classes = int(config.get("num_classes", 10))
    config["input_channels"] = input_channels
    model = build_resnet(config, input_channels=input_channels, num_classes=num_classes).to(device)

    optimizer_name = str(config["optimizer"]).lower()
    if optimizer_name == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=float(config["lr"]),
            momentum=float(config["momentum"]),
            weight_decay=float(config["weight_decay"]),
        )
    elif optimizer_name == "adamw":
        optimizer = AdamW(
            model.parameters(),
            lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]),
        )
    else:
        raise ValueError("Unsupported optimizer. Expected one of: sgd, adamw")

    scheduler = None
    if str(config["scheduler"]).lower() == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(int(config["epochs"]), 1),
            eta_min=float(config["min_lr"]),
        )

    use_amp = (not bool(config["no_amp"])) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    use_reg10_cont = bool(config.get("reg10_cont", False))
    reg10_layers = (
        parse_reg10_layers(str(config["reg10_layers"]), count_resnet_hidden_layers(model))
        if use_reg10_cont
        else []
    )

    epochs = int(config["epochs"])
    n_eval = int(config["n_eval"])
    train_acc = None
    test_acc = None
    eval_history: list[dict[str, object]] = []

    output_json = str(config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None
    model_output_path = resolve_model_output_path(output_path)
    split_indices_output_path = resolve_split_indices_output_path(output_path)

    if split_indices_output_path is not None:
        write_split_indices(split_indices_output_path, train_indices, test_indices, config)

    for epoch in range(1, epochs + 1):
        model.train()
        reg10_strength = compute_reg10_strength(epoch, config, use_reg10_cont)
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if use_reg10_cont:
                    logits, hidden_states = forward_resnet_with_hidden_states(model, x)
                    reg10_cont_loss = compute_reg10_cont_loss(
                        hidden_states_by_layer=hidden_states,
                        labels=y,
                        layer_indices=reg10_layers,
                        eps=float(config["reg10_eps"]),
                    )
                else:
                    logits = model(x)
                    reg10_cont_loss = torch.zeros((), device=device)
                loss = F.cross_entropy(logits, y) + reg10_strength * reg10_cont_loss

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
            eval_history.append(
                {
                    "epoch": epoch,
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "train_error": 1.0 - train_acc,
                    "test_error": 1.0 - test_acc,
                    "reg10_strength": reg10_strength,
                }
            )

            if output_path is not None:
                interim_result = {
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "train_error": 1.0 - train_acc,
                    "test_error": 1.0 - test_acc,
                    "reg10_strength": reg10_strength,
                    "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
                    "eval_history": eval_history,
                }
                write_result_json(output_path, interim_result)

    if train_acc is None or test_acc is None:
        train_acc = evaluate(model, train_eval_loader, device)
        test_acc = evaluate(model, test_loader, device)

    final_reg10_strength = compute_reg10_strength(epochs, config, use_reg10_cont) if use_reg10_cont else 0.0

    result = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_error": 1.0 - train_acc,
        "test_error": 1.0 - test_acc,
        "reg10_strength": final_reg10_strength,
        "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
        "eval_history": eval_history,
    }

    if output_path is not None:
        write_result_json(output_path, result)
    if model_output_path is not None:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            build_model_checkpoint(
                model=model,
                train_accuracy=train_acc,
                test_accuracy=test_acc,
                config=config,
                split_indices_path=str(split_indices_output_path) if split_indices_output_path is not None else None,
            ),
            model_output_path,
        )

    return result


def main() -> None:
    base_config = load_config(CONFIG_PATH)
    seed_values = parse_seed_values(base_config["seed"])
    activation_values = parse_activation_values(base_config)
    multi_seed = len(seed_values) > 1
    multi_activation = len(activation_values) > 1
    results: list[dict[str, object]] = []

    output_json = str(base_config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None

    for activation in activation_values:
        for seed in seed_values:
            config = dict(base_config)
            config["seed"] = int(seed)
            config["activation"] = activation
            config.pop("activations", None)

            resolved_output_path = append_activation_suffix(output_path, activation, multi_activation)
            resolved_output_path = append_seed_suffix(resolved_output_path, int(seed), multi_seed)
            config["output_json"] = str(resolved_output_path) if resolved_output_path is not None else ""

            result = run_training(config)
            results.append(result)
            print(json.dumps({"activation": activation, "seed": int(seed), **result}))

    if multi_seed or multi_activation:
        print(json.dumps({"runs": results}))


if __name__ == "__main__":
    main()
