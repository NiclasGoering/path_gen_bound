from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass(frozen=True)
class SweepRunResult:
    depth: int
    width: int
    epochs_trained: int
    stopped_on_train_accuracy: bool
    train_accuracy: float
    test_accuracy: float
    test_error: float
    gate_knn_k: int
    gate_knn_accuracy: float
    gate_knn_error: float


class StandardFFNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, depth: int, num_classes: int = 10) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_classes = num_classes

        layers: list[nn.Linear] = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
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
            x = F.relu(layer(x))
        return self.output_layer(x)

    def forward_with_gate_code(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.view(x.size(0), -1)
        gate_parts: list[torch.Tensor] = []
        for layer in self.hidden_layers:
            z = layer(x)
            gate_parts.append((z > 0).to(torch.uint8))
            x = F.relu(z)
        logits = self.output_layer(x)
        gate_code = torch.cat(gate_parts, dim=1)
        return logits, gate_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train standard ReLU FFNNs across a depth/width sweep, then record "
            "test error and full gate-code kNN error."
        )
    )
    parser.add_argument("--dataset", type=str, default="svhn", choices=("svhn", "mnist"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 6])
    parser.add_argument("--num-widths", type=int, default=10)
    parser.add_argument("--min-width", type=int, default=1)
    parser.add_argument("--max-width", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--knn-k", type=int, default=25)
    parser.add_argument("--knn-test-chunk-size", type=int, default=256)
    parser.add_argument("--knn-train-block-size", type=int, default=4096)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("FFNN_standard_sweep/results"),
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def build_transforms(dataset_name: str) -> tuple[transforms.Compose, transforms.Compose, int]:
    tensor = transforms.ToTensor()
    if dataset_name == "mnist":
        return tensor, tensor, 28 * 28
    return tensor, tensor, 3 * 32 * 32


def build_datasets(dataset_name: str, data_root: Path):
    train_tf, test_tf, input_dim = build_transforms(dataset_name)
    root = str(data_root)
    if dataset_name == "mnist":
        train_ds = datasets.MNIST(root=root, train=True, transform=train_tf, download=True)
        test_ds = datasets.MNIST(root=root, train=False, transform=test_tf, download=True)
    else:
        train_ds = datasets.SVHN(root=root, split="train", transform=train_tf, download=True)
        test_ds = datasets.SVHN(root=root, split="test", transform=test_tf, download=True)
    return train_ds, test_ds, input_dim


def build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


@torch.no_grad()
def extract_gate_codes(
    model: StandardFFNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    gate_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        _, gate_code = model.forward_with_gate_code(x)
        gate_batches.append(gate_code.cpu().numpy().astype(np.uint8, copy=False))
        label_batches.append(y.numpy().astype(np.int64, copy=False))
    features = np.concatenate(gate_batches, axis=0)
    labels = np.concatenate(label_batches, axis=0)
    return features, labels


def majority_vote_from_labels(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    counts.scatter_add_(1, neighbor_labels, torch.ones_like(neighbor_labels, dtype=torch.int32))
    return counts.argmax(dim=1)


def compute_binary_knn_accuracy(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
) -> float:
    effective_k = max(1, min(int(k), int(train_features.shape[0])))
    test_chunk_size = max(1, min(int(test_chunk_size), int(test_features.shape[0])))
    train_block_size = max(1, min(int(train_block_size), int(train_features.shape[0])))
    compute_device = device if device.type == "cuda" else torch.device("cpu")
    compute_dtype = torch.float16 if compute_device.type == "cuda" else torch.float32

    train_labels_tensor = torch.as_tensor(train_labels, device=compute_device, dtype=torch.long)
    num_classes = int(np.max(train_labels)) + 1
    correct = 0
    total = 0

    for test_start in range(0, test_features.shape[0], test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.shape[0])
        test_chunk = torch.as_tensor(test_features[test_start:test_end], device=compute_device, dtype=compute_dtype)
        test_norm = test_chunk.sum(dim=1, dtype=torch.float32)

        best_distances = torch.full(
            (test_end - test_start, effective_k),
            float("inf"),
            device=compute_device,
            dtype=torch.float32,
        )
        best_labels = torch.zeros(
            (test_end - test_start, effective_k),
            device=compute_device,
            dtype=torch.long,
        )

        for train_start in range(0, train_features.shape[0], train_block_size):
            train_end = min(train_start + train_block_size, train_features.shape[0])
            train_block = torch.as_tensor(
                train_features[train_start:train_end],
                device=compute_device,
                dtype=compute_dtype,
            )
            train_norm = train_block.sum(dim=1, dtype=torch.float32)
            distances = test_norm[:, None] + train_norm[None, :] - 2.0 * (test_chunk @ train_block.T).to(torch.float32)
            distances = distances.clamp_min_(0.0)

            candidate_labels = train_labels_tensor[train_start:train_end].unsqueeze(0).expand(test_end - test_start, -1)
            merged_distances = torch.cat([best_distances, distances], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_distances, topk_indices = torch.topk(
                merged_distances,
                k=effective_k,
                dim=1,
                largest=False,
                sorted=True,
            )
            best_distances = topk_distances
            best_labels = merged_labels.gather(1, topk_indices)

        predictions = majority_vote_from_labels(best_labels, num_classes=num_classes)
        test_target = torch.as_tensor(test_labels[test_start:test_end], device=compute_device, dtype=torch.long)
        correct += int((predictions == test_target).sum().item())
        total += int(test_target.numel())

    return correct / max(total, 1)


def build_log_widths(min_width: int, max_width: int, num_widths: int) -> list[int]:
    if min_width <= 0:
        raise ValueError("Log-spaced widths require min_width > 0")
    raw = np.geomspace(min_width, max_width, num=num_widths)
    widths = [int(round(value)) for value in raw.tolist()]
    deduped: list[int] = []
    for width in widths:
        if not deduped or width != deduped[-1]:
            deduped.append(width)
    if len(deduped) != num_widths:
        raise ValueError(
            f"Log-spaced width construction produced duplicates: {deduped}. "
            "Adjust min/max/num-widths."
        )
    return deduped


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def plot_results(results: Sequence[SweepRunResult], plot_path: Path) -> None:
    if not results:
        return

    depths = sorted({result.depth for result in results})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    colors = plt.get_cmap("tab10")

    for idx, depth in enumerate(depths):
        depth_runs = sorted((result for result in results if result.depth == depth), key=lambda result: result.width)
        widths = [result.width for result in depth_runs]
        test_errors = [result.test_error for result in depth_runs]
        gate_knn_errors = [result.gate_knn_error for result in depth_runs]
        label = f"depth={depth}"
        color = colors(idx % 10)
        axes[0].plot(widths, test_errors, marker="o", linewidth=2.0, color=color, label=label)
        axes[1].plot(widths, gate_knn_errors, marker="o", linewidth=2.0, color=color, label=label)

    for ax, ylabel, title in (
        (axes[0], "Test Error", "Test Error vs Width"),
        (axes[1], "Gate kNN Error", "Full Gate-Code kNN Error vs Width"),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Width")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_one_run(
    model: StandardFFNN,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    use_amp: bool,
) -> tuple[int, float, float]:
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    epochs_trained = 0
    train_accuracy = 0.0
    test_accuracy = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        epochs_trained = epoch
        train_accuracy = evaluate_accuracy(model, train_eval_loader, device)
        test_accuracy = evaluate_accuracy(model, test_loader, device)
        print(
            f"depth={model.depth} width={model.hidden_dim} epoch={epoch:03d} "
            f"train_acc={train_accuracy:.4f} test_acc={test_accuracy:.4f}",
            flush=True,
        )
        if math.isclose(train_accuracy, 1.0, rel_tol=0.0, abs_tol=0.0):
            break

    return epochs_trained, train_accuracy, test_accuracy


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    device = resolve_device(args.device)
    use_amp = (not args.no_amp) and device.type == "cuda"
    train_ds, test_ds, input_dim = build_datasets(args.dataset, args.data_root)

    train_loader = build_loader(train_ds, args.batch_size, True, args.num_workers)
    train_eval_loader = build_loader(train_ds, args.eval_batch_size, False, args.num_workers)
    test_loader = build_loader(test_ds, args.eval_batch_size, False, args.num_workers)

    widths = build_log_widths(
        min_width=args.min_width,
        max_width=args.max_width,
        num_widths=args.num_widths,
    )

    json_path = args.outdir / "depth_width_sweep_results.json"
    plot_path = args.outdir / "depth_width_sweep_plot.png"
    results: list[SweepRunResult] = []

    for depth in args.depths:
        for width in widths:
            run_seed = args.seed + depth * 10_000 + width
            seed_everything(run_seed)
            model = StandardFFNN(input_dim=input_dim, hidden_dim=width, depth=depth).to(device)

            epochs_trained, train_accuracy, test_accuracy = train_one_run(
                model=model,
                train_loader=train_loader,
                train_eval_loader=train_eval_loader,
                test_loader=test_loader,
                device=device,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                use_amp=use_amp,
            )

            print(
                f"extracting gate codes for depth={depth} width={width}",
                flush=True,
            )
            train_features, train_labels = extract_gate_codes(model, train_eval_loader, device)
            test_features, test_labels = extract_gate_codes(model, test_loader, device)
            gate_knn_accuracy = compute_binary_knn_accuracy(
                train_features=train_features,
                train_labels=train_labels,
                test_features=test_features,
                test_labels=test_labels,
                k=args.knn_k,
                device=device,
                test_chunk_size=args.knn_test_chunk_size,
                train_block_size=args.knn_train_block_size,
            )

            run_result = SweepRunResult(
                depth=depth,
                width=width,
                epochs_trained=epochs_trained,
                stopped_on_train_accuracy=(train_accuracy == 1.0),
                train_accuracy=train_accuracy,
                test_accuracy=test_accuracy,
                test_error=1.0 - test_accuracy,
                gate_knn_k=args.knn_k,
                gate_knn_accuracy=gate_knn_accuracy,
                gate_knn_error=1.0 - gate_knn_accuracy,
            )
            results.append(run_result)

            payload = {
                "config": {
                    "dataset": args.dataset,
                    "data_root": str(args.data_root),
                    "depths": list(args.depths),
                    "widths": widths,
                    "num_widths": args.num_widths,
                    "min_width": args.min_width,
                    "max_width": args.max_width,
                    "batch_size": args.batch_size,
                    "eval_batch_size": args.eval_batch_size,
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "seed": args.seed,
                    "device_requested": args.device,
                    "device_used": str(device),
                    "use_amp": use_amp,
                    "num_workers": args.num_workers,
                    "knn_k": args.knn_k,
                    "knn_test_chunk_size": args.knn_test_chunk_size,
                    "knn_train_block_size": args.knn_train_block_size,
                },
                "results": [asdict(result) for result in results],
            }
            write_json(json_path, payload)
            plot_results(results, plot_path)
            print(
                f"finished depth={depth} width={width} "
                f"test_error={run_result.test_error:.4f} gate_knn_error={run_result.gate_knn_error:.4f}",
                flush=True,
            )

    print(json.dumps({"json_path": str(json_path), "plot_path": str(plot_path)}))


if __name__ == "__main__":
    main()
