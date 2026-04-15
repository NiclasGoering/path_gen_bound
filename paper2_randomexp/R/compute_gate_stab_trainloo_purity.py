#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from compute_sign_label_purity_compare import (
    normalize_metric_k_values,
    scan_train_neighbors_loo_sign,
    summarize_neighbor_label_purity_split,
)
from compute_sign_nn_bounds_compare import (
    DEFAULT_DATA_ROOT,
    load_gate_stab_model,
    normalize_svhn_labels,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = (
    Path("/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn2/model_checkpoints")
)
DEFAULT_OUTPUT = THIS_DIR / "outputs" / "gate_stab_trainloo_purity_k5.json"
CHECKPOINT_RE = re.compile(r"^d(?P<depth>\d+)_w(?P<width>\d+)\.pt$")

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{timestamp()}] {message}", flush=True)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp_path, path)


def parse_checkpoint_name(path: Path) -> tuple[int, int]:
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported checkpoint name: {path}")
    return int(match.group("depth")), int(match.group("width"))


def load_svhn_train(data_root: Path) -> Dataset[Any]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return datasets.SVHN(root=str(data_root), split="train", transform=transform, download=True)


def build_loader(dataset: Dataset[Any], *, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(int(num_workers) > 0),
    )


@torch.inference_mode()
def extract_last_layer_signs(
    model,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    signs_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    use_pre_activation = str(getattr(model, "activation_name", "")).lower() in {"silu", "gelu", "tanh"}

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = normalize_svhn_labels(targets).cpu()

        hidden = inputs.view(inputs.size(0), -1)
        last_signs = None
        for layer in model.hidden_layers:
            pre = layer(hidden)
            hidden = model.activation(pre)
            sign_source = pre if use_pre_activation else hidden
            last_signs = torch.sign(sign_source)
            last_signs[last_signs == 0] = 1

        if last_signs is None:
            raise ValueError("Model has no hidden layers")

        signs_list.append(last_signs.to(torch.int8).cpu())
        labels_list.append(labels)

    return torch.cat(signs_list, dim=0), torch.cat(labels_list, dim=0)


def compute_trainloo_purity_k(
    *,
    train_signs: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> dict[str, float]:
    max_metric_k = max(1, min(int(k), int(train_signs.size(0) - 1)))
    train_features = train_signs.to(torch.float32)
    loo_neighbor_labels, _, _ = scan_train_neighbors_loo_sign(
        train_features=train_features,
        train_labels=train_labels,
        k=max_metric_k,
        device=device,
        test_chunk_size=test_chunk_size,
        train_block_size=train_block_size,
        use_fp16_distance=use_fp16_distance,
    )
    summary = summarize_neighbor_label_purity_split(
        neighbor_labels=loo_neighbor_labels,
        reference_labels=train_labels.to(torch.long),
        requested_k_values=[max_metric_k],
    )
    return {
        "k": int(k),
        "effective_k": int(summary["effective_k_values"][0]),
        "mean": float(summary["mean_by_k"][f"k_{max_metric_k}"]),
        "p10": float(summary["p10_by_k"][f"k_{max_metric_k}"]),
        "curve_auc_mean": float(summary["curve_auc_mean"]),
        "curve_auc_p10": float(summary["curve_auc_p10"]),
        "curve_auc_normalized_mean": float(summary["curve_auc_normalized_mean"]),
        "curve_auc_normalized_p10": float(summary["curve_auc_normalized_p10"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute train LOO purity (k=5) for gate_stab SiLU SVHN checkpoints."
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--knn-test-chunk-size", type=int, default=1024)
    parser.add_argument("--knn-train-block-size", type=int, default=8192)
    parser.add_argument("--use-fp16-distance", action="store_true", default=False)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-width", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    k_values = normalize_metric_k_values([args.k], default=[5])
    requested_k = int(k_values[0])
    checkpoint_dir = args.checkpoint_dir.resolve()
    data_root = args.data_root.resolve()

    train_ds = load_svhn_train(data_root)
    train_loader = build_loader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    checkpoints = sorted(checkpoint_dir.glob("d*_w*.pt"))
    if args.limit > 0:
        checkpoints = checkpoints[: int(args.limit)]

    rows: list[dict[str, Any]] = []
    for checkpoint_path in checkpoints:
        depth, width = parse_checkpoint_name(checkpoint_path)
        if int(width) > int(args.max_width):
            continue
        log(f"[d={depth} w={width}] extracting last-layer signs")
        model, metadata = load_gate_stab_model(
            checkpoint_path,
            device,
            normal_train_subset_size=0,
            normal_train_subset_seed=0,
        )
        train_signs, train_labels = extract_last_layer_signs(model, train_loader, device)
        log(f"[d={depth} w={width}] computing LOO purity k={requested_k}")
        purity = compute_trainloo_purity_k(
            train_signs=train_signs,
            train_labels=train_labels,
            k=requested_k,
            device=device,
            test_chunk_size=args.knn_test_chunk_size,
            train_block_size=args.knn_train_block_size,
            use_fp16_distance=bool(args.use_fp16_distance),
        )
        rows.append(
            {
                "depth": int(depth),
                "width": int(width),
                "train_count": int(train_labels.numel()),
                "purity": purity,
                "metadata": metadata,
            }
        )

    payload = {
        "created_at": timestamp(),
        "checkpoint_dir": str(checkpoint_dir),
        "data_root": str(data_root),
        "k": int(requested_k),
        "rows": rows,
    }
    atomic_write_json(args.output.resolve(), payload)
    log(f"wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
