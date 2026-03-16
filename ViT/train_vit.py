from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CONFIG_PATH = Path(__file__).with_name("train_vit.yaml")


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


def build_transforms(dataset: str) -> tuple[transforms.Compose, transforms.Compose]:
    dataset_name = dataset.lower()
    stats = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    }
    if dataset_name not in stats:
        raise ValueError("Unsupported dataset. Expected one of: cifar10, cifar100")

    mean, std = stats[dataset_name]
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tf, test_tf


def build_datasets(config: dict[str, Any]):
    dataset_name = str(config["dataset"]).lower()
    train_tf, test_tf = build_transforms(dataset_name)
    root = str(config["data_root"])

    if dataset_name == "cifar10":
        train_ds = datasets.CIFAR10(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.CIFAR10(root=root, train=False, transform=test_tf, download=True)
        num_classes = 10
    else:
        train_ds = datasets.CIFAR100(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.CIFAR100(root=root, train=False, transform=test_tf, download=True)
        num_classes = 100

    return train_ds, test_ds, num_classes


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


class PatchEmbedding(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_input = self.norm1(x)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        image_size: int,
        patch_size: int,
        in_channels: int,
        num_classes: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(mean=0.0, std=math.sqrt(2.0 / fan_out))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        batch_size = x.size(0)
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x[:, 0])


def build_vit(config: dict[str, Any], num_classes: int) -> VisionTransformer:
    return VisionTransformer(
        image_size=int(config["image_size"]),
        patch_size=int(config["patch_size"]),
        in_channels=3,
        num_classes=num_classes,
        embed_dim=int(config["embed_dim"]),
        depth=int(config["depth"]),
        num_heads=int(config["num_heads"]),
        mlp_ratio=float(config["mlp_ratio"]),
        dropout=float(config["dropout"]),
    )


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
) -> tuple[float | None, float | None]:
    if epoch % n_eval != 0 and epoch != epochs:
        return None, None
    train_acc = evaluate(model, train_loader, device)
    test_acc = evaluate(model, test_loader, device)
    print(f"epoch {epoch:03d} train_acc={train_acc:.4f} test_acc={test_acc:.4f}", flush=True)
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


def build_model_checkpoint(
    model: VisionTransformer,
    train_accuracy: float,
    test_accuracy: float,
    config: dict[str, Any],
    split_indices_path: str | None,
) -> dict[str, object]:
    return {
        "model_state": model.state_dict(),
        "model_config": {
            "image_size": model.image_size,
            "patch_size": model.patch_size,
            "in_channels": model.in_channels,
            "num_classes": model.num_classes,
            "embed_dim": model.embed_dim,
            "depth": model.depth,
            "num_heads": model.num_heads,
            "mlp_ratio": model.mlp_ratio,
            "dropout": model.dropout,
        },
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "config": config,
        "split_indices_path": split_indices_path,
    }


def main() -> None:
    config = load_config(CONFIG_PATH)
    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))

    train_ds, test_ds, num_classes = build_datasets(config)
    train_indices = build_dataset_indices(train_ds)
    test_indices = build_dataset_indices(test_ds)

    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = build_loader(train_ds, batch_size, True, num_workers)
    train_eval_loader = build_loader(train_ds, batch_size, False, num_workers)
    test_loader = build_loader(test_ds, batch_size, False, num_workers)

    model = build_vit(config, num_classes=num_classes).to(device)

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

    epochs = int(config["epochs"])
    n_eval = int(config["n_eval"])
    train_acc = None
    test_acc = None

    output_json = str(config["output_json"]).strip()
    output_path = Path(output_json) if output_json else None
    model_output_path = resolve_model_output_path(output_path)
    split_indices_output_path = resolve_split_indices_output_path(output_path)

    if split_indices_output_path is not None:
        write_split_indices(split_indices_output_path, train_indices, test_indices, config)

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)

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
        )
        if maybe_train_acc is not None:
            train_acc = maybe_train_acc
            test_acc = maybe_test_acc

            if output_path is not None:
                interim_result = {
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "train_error": 1.0 - train_acc,
                    "test_error": 1.0 - test_acc,
                    "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
                }
                write_result_json(output_path, interim_result)

    if train_acc is None or test_acc is None:
        train_acc = evaluate(model, train_eval_loader, device)
        test_acc = evaluate(model, test_loader, device)

    result = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_error": 1.0 - train_acc,
        "test_error": 1.0 - test_acc,
        "split_indices_path": str(split_indices_output_path) if split_indices_output_path is not None else None,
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

    print(json.dumps(result))


if __name__ == "__main__":
    main()
