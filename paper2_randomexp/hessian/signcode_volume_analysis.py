#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


ROOT = Path(__file__).resolve().parents[1]
FFNN_REG_DIR = ROOT / "FFNN_reg"
if str(FFNN_REG_DIR) not in sys.path:
    sys.path.insert(0, str(FFNN_REG_DIR))

from models_analysis import (
    AnalysisFFNN,
    ForwardAnalysisArtifacts,
    LayerAnalysisArtifacts,
    apply_activation,
    build_model_from_checkpoint_dict,
    signed_sign,
)
from train_reg import build_datasets as build_train_reg_datasets


@dataclass
class ModelBundle:
    name: str
    checkpoint_path: Path
    model: AnalysisFFNN
    checkpoint: dict[str, Any]


def configure_torch_for_gpu() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sign-code Bayesian volume analysis for FFNN_reg checkpoints.")
    parser.add_argument("--normal-ckpt", type=Path, required=True)
    parser.add_argument("--reg10-ckpt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "hessian" / "outputs")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--train-subset-size", type=int, default=5000)
    parser.add_argument("--hessian-max-samples", type=int, default=3000)
    parser.add_argument("--perturbation-samples", type=int, default=20)
    parser.add_argument("--perturbation-max-scale", type=float, default=2.0)
    parser.add_argument("--sharpness-power-iters", type=int, default=20)
    parser.add_argument("--autocast-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--compile", action="store_true", help="Compile models for faster repeated forward passes.")
    return parser.parse_args()


def infer_dataset_config(checkpoint: dict[str, Any], override_root: Path | None) -> dict[str, Any]:
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing the original training config")
    dataset = str(config.get("dataset", "svhn")).lower()
    if dataset not in {"svhn", "mnist"}:
        raise ValueError(f"Unsupported dataset '{dataset}' in checkpoint config")
    resolved = dict(config)
    resolved["dataset"] = dataset
    resolved["data_root"] = str(override_root if override_root is not None else config.get("data_root", "data"))
    return resolved


def load_checkpoint(path: Path, device: torch.device) -> tuple[AnalysisFFNN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint_dict(checkpoint)
    model.to(device)
    model.eval()
    return model, checkpoint


def build_dataset_from_checkpoint(checkpoint: dict[str, Any], data_root: Path | None) -> tuple[Dataset[Any], Dataset[Any], dict[str, Any]]:
    config = infer_dataset_config(checkpoint, data_root)
    train_ds, test_ds, _ = build_train_reg_datasets(config)
    return train_ds, test_ds, config


def build_loader(dataset: Dataset[Any], batch_size: int, shuffle: bool, num_workers: int) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


def stratified_subset(dataset: Dataset[Any], size: int, seed: int) -> Subset[Any]:
    if size >= len(dataset):
        return Subset(dataset, list(range(len(dataset))))
    rng = np.random.default_rng(seed)
    if hasattr(dataset, "targets"):
        labels = np.asarray(getattr(dataset, "targets"))
    elif hasattr(dataset, "labels"):
        labels = np.asarray(getattr(dataset, "labels"))
    else:
        labels = np.asarray([dataset[idx][1] for idx in range(len(dataset))])
    classes = np.unique(labels)
    per_class = max(1, math.ceil(size / len(classes)))
    chunks: list[np.ndarray] = []
    for class_id in classes:
        class_idx = np.flatnonzero(labels == class_id)
        rng.shuffle(class_idx)
        chunks.append(class_idx[:per_class])
    selected = np.concatenate(chunks)
    rng.shuffle(selected)
    return Subset(dataset, selected[:size].tolist())


def autocast_context(device: torch.device, autocast_dtype: str):
    enabled = device.type == "cuda" and autocast_dtype != "none"
    dtype = torch.bfloat16 if autocast_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


@torch.no_grad()
def extract_preactivations_and_labels(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    autocast_dtype: str,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    preacts_by_layer: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
    labels: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast_context(device, autocast_dtype):
            artifacts = model.forward_with_analysis(x)
        for layer_idx, layer_artifact in enumerate(artifacts.layers):
            preacts_by_layer[layer_idx].append(layer_artifact.preactivation.detach().cpu())
        labels.append(y.cpu())
    return [torch.cat(parts, dim=0) for parts in preacts_by_layer], torch.cat(labels, dim=0)


def compute_gate_bits(preacts_by_layer: Sequence[torch.Tensor]) -> np.ndarray:
    bits = [torch.gt(layer, 0).to(torch.uint8) for layer in preacts_by_layer]
    return torch.cat(bits, dim=1).numpy()


def compute_per_bit_mi(gate_bits: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    num_examples, num_bits = gate_bits.shape
    label_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    p_y = label_counts / num_examples
    h_y = -np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0]))
    mi = np.zeros(num_bits, dtype=np.float64)
    for bit_idx in range(num_bits):
        gate = gate_bits[:, bit_idx]
        p1 = gate.mean()
        p0 = 1.0 - p1
        h_gate = 0.0
        if p0 > 0.0:
            h_gate -= p0 * np.log(p0)
        if p1 > 0.0:
            h_gate -= p1 * np.log(p1)
        h_joint = 0.0
        for gate_value in (0, 1):
            mask = gate == gate_value
            if not np.any(mask):
                continue
            joint_counts = np.bincount(labels[mask], minlength=num_classes).astype(np.float64)
            p_joint = joint_counts / num_examples
            h_joint -= np.sum(p_joint[p_joint > 0] * np.log(p_joint[p_joint > 0]))
        mi[bit_idx] = h_y + h_gate - h_joint
    return mi


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    autocast_dtype: str,
) -> float:
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device, autocast_dtype):
            logits = model(x)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


@torch.no_grad()
def perturbation_volume_analysis(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    scales: np.ndarray,
    n_samples: int,
    seed: int,
    autocast_dtype: str,
) -> dict[str, np.ndarray]:
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
    generator.manual_seed(seed)
    weight_orig = model.output_layer.weight.detach().clone()
    bias_orig = model.output_layer.bias.detach().clone()

    result: dict[str, list[float] | np.ndarray] = {
        "scale": scales,
        "mean_loss": [],
        "median_loss": [],
        "mean_acc": [],
    }
    for scale in scales:
        losses: list[float] = []
        accuracies: list[float] = []
        for _ in range(n_samples):
            noise_weight = torch.randn(
                weight_orig.shape,
                generator=generator,
                device=weight_orig.device,
                dtype=weight_orig.dtype,
            )
            noise_bias = torch.randn(
                bias_orig.shape,
                generator=generator,
                device=bias_orig.device,
                dtype=bias_orig.dtype,
            )
            model.output_layer.weight.data.copy_(weight_orig + noise_weight * float(scale))
            model.output_layer.bias.data.copy_(bias_orig + noise_bias * float(scale))
            total_loss = 0.0
            total_correct = 0
            total_examples = 0
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast_context(device, autocast_dtype):
                    logits = model(x)
                total_loss += float(F.cross_entropy(logits.float(), y, reduction="sum").item())
                total_correct += int((logits.argmax(dim=1) == y).sum().item())
                total_examples += int(y.numel())
            losses.append(total_loss / max(total_examples, 1))
            accuracies.append(total_correct / max(total_examples, 1))
        model.output_layer.weight.data.copy_(weight_orig)
        model.output_layer.bias.data.copy_(bias_orig)
        result["mean_loss"].append(float(np.mean(losses)))
        result["median_loss"].append(float(np.median(losses)))
        result["mean_acc"].append(float(np.mean(accuracies)))
    return {
        "scale": scales,
        "mean_loss": np.asarray(result["mean_loss"], dtype=np.float64),
        "median_loss": np.asarray(result["median_loss"], dtype=np.float64),
        "mean_acc": np.asarray(result["mean_acc"], dtype=np.float64),
    }


@torch.no_grad()
def collect_last_hidden_and_labels(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    max_samples: int,
    autocast_dtype: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    collected = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast_context(device, autocast_dtype):
            artifacts = model.forward_with_analysis(x)
        hidden = artifacts.layers[-1].activation.detach().to(torch.float32)
        keep = min(hidden.size(0), max_samples - collected)
        hidden_chunks.append(hidden[:keep])
        label_chunks.append(y[:keep].to(device, non_blocking=True))
        collected += keep
        if collected >= max_samples:
            break
    if not hidden_chunks:
        raise ValueError("No samples collected for Hessian computation")
    return torch.cat(hidden_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def compute_last_layer_hessian(
    model: AnalysisFFNN,
    loader: DataLoader[Any],
    device: torch.device,
    max_samples: int,
    autocast_dtype: str,
    store_matrix: bool,
) -> tuple[torch.Tensor | None, torch.Tensor, float, float, float]:
    hidden, labels = collect_last_hidden_and_labels(model, loader, device, max_samples, autocast_dtype)
    num_examples = hidden.size(0)
    bias = torch.ones(num_examples, 1, device=device, dtype=torch.float32)
    features = torch.cat([hidden, bias], dim=1)
    weight = model.output_layer.weight.detach().to(torch.float32)
    bias_param = model.output_layer.bias.detach().to(torch.float32)
    logits = features @ torch.cat([weight, bias_param[:, None]], dim=1).transpose(0, 1)
    probs = F.softmax(logits, dim=1)
    ce_loss = float(F.cross_entropy(logits, labels).item())

    features64 = features.to(torch.float64)
    probs64 = probs.to(torch.float64)
    num_classes = probs.size(1)
    param_dim_per_class = features.size(1)
    total_dim = num_classes * param_dim_per_class
    hessian = None
    if store_matrix:
        hessian = torch.zeros(total_dim, total_dim, dtype=torch.float64, device=device)
    trace = 0.0

    for class_i in range(num_classes):
        p_i = probs64[:, class_i]
        diag_weight = p_i * (1.0 - p_i)
        block_ii = features64.transpose(0, 1) @ (features64 * diag_weight[:, None])
        trace += float(torch.trace(block_ii).item())
        if hessian is not None:
            row = slice(class_i * param_dim_per_class, (class_i + 1) * param_dim_per_class)
            hessian[row, row] = block_ii
        for class_j in range(class_i + 1, num_classes):
            block_weight = -(p_i * probs64[:, class_j])
            block = features64.transpose(0, 1) @ (features64 * block_weight[:, None])
            if hessian is not None:
                col = slice(class_j * param_dim_per_class, (class_j + 1) * param_dim_per_class)
                hessian[row, col] = block
                hessian[col, row] = block.transpose(0, 1)

    trace /= float(num_examples)
    eigvals = None
    log_det = float("-inf")
    if hessian is not None:
        hessian /= float(num_examples)
        eigvals = torch.linalg.eigvalsh(hessian).clamp_min_(0.0).cpu()
        positive = eigvals[eigvals > 1e-15]
        log_det = float(torch.log(positive).sum().item()) if positive.numel() > 0 else float("-inf")
    return hessian.cpu() if hessian is not None else None, eigvals, trace, log_det, ce_loss


def flatten_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def mean_loss_with_graph(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    max_batches: int | None,
) -> torch.Tensor:
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_examples = 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        batch_loss = F.cross_entropy(logits.float(), y, reduction="sum")
        total_loss = total_loss + batch_loss
        total_examples += int(y.numel())
    return total_loss / max(total_examples, 1)


def top_hessian_eigenvalue(
    model: nn.Module,
    loader: DataLoader[Any],
    params: Sequence[nn.Parameter],
    device: torch.device,
    power_iters: int,
    max_batches: int | None = None,
) -> float:
    if not params:
        return 0.0
    vector = torch.randn(sum(param.numel() for param in params), device=device, dtype=torch.float32)
    vector = vector / vector.norm().clamp_min(1e-12)
    for _ in range(power_iters):
        loss = mean_loss_with_graph(model, loader, device, max_batches)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = flatten_tensors([grad.float() for grad in grads])
        grad_dot_vec = torch.dot(grad_vec, vector)
        hvp = torch.autograd.grad(grad_dot_vec, params, retain_graph=False)
        hvp_vec = flatten_tensors([part.detach().float() for part in hvp])
        norm = hvp_vec.norm().clamp_min(1e-12)
        vector = hvp_vec / norm
        model.zero_grad(set_to_none=True)
    loss = mean_loss_with_graph(model, loader, device, max_batches)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    grad_vec = flatten_tensors([grad.float() for grad in grads])
    hvp = torch.autograd.grad(torch.dot(grad_vec, vector), params, retain_graph=False)
    hvp_vec = flatten_tensors([part.detach().float() for part in hvp])
    model.zero_grad(set_to_none=True)
    return float(torch.dot(vector, hvp_vec).item())


class MaskedAnalysisFFNN(AnalysisFFNN):
    def __init__(self, source: AnalysisFFNN) -> None:
        super().__init__(
            input_dim=source.input_dim,
            hidden_dim=source.hidden_dim,
            depth=source.depth,
            activation=source.activation,
            num_classes=source.num_classes,
        )
        self.load_state_dict(source.state_dict())
        self.flip_masks: list[torch.Tensor | None] = [None for _ in range(self.depth)]

    def set_flipped_bits(self, bit_indices: Iterable[int]) -> None:
        self.flip_masks = [None for _ in range(self.depth)]
        for bit_idx in bit_indices:
            layer_idx = int(bit_idx) // self.hidden_dim
            neuron_idx = int(bit_idx) % self.hidden_dim
            if self.flip_masks[layer_idx] is None:
                self.flip_masks[layer_idx] = torch.zeros(self.hidden_dim, dtype=torch.bool)
            self.flip_masks[layer_idx][neuron_idx] = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.view(x.size(0), -1)
        for layer_idx, layer in enumerate(self.hidden_layers):
            preactivation = layer(hidden)
            hidden = apply_activation(preactivation, self.activation)
            mask = self.flip_masks[layer_idx]
            if mask is not None:
                hidden = hidden.clone()
                hidden[:, mask.to(hidden.device)] = 0.0
        return self.output_layer(hidden)

    def forward_with_analysis(self, x: torch.Tensor) -> ForwardAnalysisArtifacts:
        hidden = x.view(x.size(0), -1)
        layers: list[LayerAnalysisArtifacts] = []
        for layer_idx, layer in enumerate(self.hidden_layers):
            preactivation = layer(hidden)
            activation = apply_activation(preactivation, self.activation)
            mask = self.flip_masks[layer_idx]
            if mask is not None:
                activation = activation.clone()
                activation[:, mask.to(activation.device)] = 0.0
            gate_feature = (preactivation > 0).to(torch.float32) if self.activation == "relu" else (activation > 0).to(torch.float32)
            signed_gate = gate_feature if self.activation == "relu" else signed_sign(activation)
            magnitude = activation.abs()
            intervention_magnitude = preactivation.abs() if self.activation == "relu" else magnitude

            layers.append(
                LayerAnalysisArtifacts(
                    preactivation=preactivation,
                    activation=activation,
                    gate_feature=gate_feature,
                    signed_gate=signed_gate,
                    magnitude=magnitude,
                    intervention_magnitude=intervention_magnitude,
                )
            )
            hidden = activation
        return ForwardAnalysisArtifacts(logits=self.output_layer(hidden), layers=layers)


@torch.no_grad()
def bit_flip_analysis(
    model: AnalysisFFNN,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    device: torch.device,
    mi_ranking: np.ndarray,
    flip_counts: Sequence[int],
    hessian_max_samples: int,
    autocast_dtype: str,
) -> dict[str, list[float]]:
    working_model = MaskedAnalysisFFNN(model).to(device)
    working_model.eval()
    results = {
        "flip_count": [],
        "test_accuracy": [],
        "hessian_trace": [],
        "hessian_log_det": [],
        "optimal_loss_e_star": [],
    }
    for count in flip_counts:
        working_model.set_flipped_bits(mi_ranking[:count])
        test_accuracy = evaluate_accuracy(working_model, test_loader, device, autocast_dtype)
        _, _, trace, log_det, e_star = compute_last_layer_hessian(
            working_model,
            train_loader,
            device,
            max_samples=hessian_max_samples,
            autocast_dtype=autocast_dtype,
            store_matrix=True,
        )
        results["flip_count"].append(int(count))
        results["test_accuracy"].append(float(test_accuracy))
        results["hessian_trace"].append(float(trace))
        results["hessian_log_det"].append(float(log_det))
        results["optimal_loss_e_star"].append(float(e_star))
    return results


def plot_mi_histogram(mi_normal: np.ndarray, mi_reg10: np.ndarray, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, mi, title in ((axes[0], mi_normal, "Normal"), (axes[1], mi_reg10, "Reg10")):
        ax.hist(mi, bins=80, alpha=0.85, edgecolor="black", linewidth=0.3)
        ax.axvline(np.median(mi), color="red", linestyle="--", label=f"median={np.median(mi):.4f}")
        ax.axvline(np.mean(mi), color="orange", linestyle="--", label=f"mean={np.mean(mi):.4f}")
        ax.set_title(f"{title}: per-bit MI distribution")
        ax.set_xlabel("MI(gate bit; class)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "mi_histogram.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / "mi_histogram.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_perturbation_volume(vol_normal: dict[str, np.ndarray], vol_reg10: dict[str, np.ndarray], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(vol_normal["scale"], vol_normal["mean_loss"], "o-", label="Normal")
    axes[0].plot(vol_reg10["scale"], vol_reg10["mean_loss"], "s-", label="Reg10")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Perturbation scale")
    axes[0].set_ylabel("Mean train loss")
    axes[0].set_title("Last-layer perturbation loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(vol_normal["scale"], vol_normal["mean_acc"], "o-", label="Normal")
    axes[1].plot(vol_reg10["scale"], vol_reg10["mean_acc"], "s-", label="Reg10")
    axes[1].set_xlabel("Perturbation scale")
    axes[1].set_ylabel("Mean train accuracy")
    axes[1].set_title("Last-layer perturbation accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "perturbation_volume.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / "perturbation_volume.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_hessian_spectrum(eigvals_normal: torch.Tensor, eigvals_reg10: torch.Tensor, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    en = np.sort(eigvals_normal.numpy())[::-1]
    er = np.sort(eigvals_reg10.numpy())[::-1]
    axes[0].semilogy(en[:500], label="Normal")
    axes[0].semilogy(er[:500], label="Reg10")
    axes[0].set_title("Last-layer Hessian eigenspectrum")
    axes[0].set_xlabel("Eigenvalue index")
    axes[0].set_ylabel("Eigenvalue")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].hist(np.log10(en[en > 1e-15] + 1e-20), bins=80, alpha=0.6, label="Normal")
    axes[1].hist(np.log10(er[er > 1e-15] + 1e-20), bins=80, alpha=0.6, label="Reg10")
    axes[1].set_title("Hessian log-spectrum histogram")
    axes[1].set_xlabel("log10 eigenvalue")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "hessian_spectrum.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / "hessian_spectrum.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_bit_flip_results(flip_normal: dict[str, list[float]], flip_reg10: dict[str, list[float]], out_dir: Path) -> None:
    metrics = [
        ("test_accuracy", "Test Accuracy", False),
        ("hessian_trace", "Hessian Trace", True),
        ("hessian_log_det", "Hessian Log-Det", False),
        ("optimal_loss_e_star", "Optimal Loss e*", True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (key, title, log_scale) in zip(axes.flat, metrics):
        ax.plot(flip_normal["flip_count"], flip_normal[key], "o-", label="Normal")
        ax.plot(flip_reg10["flip_count"], flip_reg10[key], "s-", label="Reg10")
        ax.set_title(title)
        ax.set_xlabel("High-MI bits flipped off")
        ax.set_ylabel(title)
        if log_scale:
            ax.set_yscale("symlog", linthresh=1e-3)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "bit_flip_analysis.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / "bit_flip_analysis.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_weight_norms(model_normal: AnalysisFFNN, model_reg10: AnalysisFFNN, out_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    def norms(model: AnalysisFFNN) -> dict[str, float]:
        return {
            "W1": float(math.sqrt(sum(layer.weight.detach().pow(2).sum().item() for layer in model.hidden_layers))),
            "b1": float(math.sqrt(sum(layer.bias.detach().pow(2).sum().item() for layer in model.hidden_layers))),
            "W2": float(model.output_layer.weight.detach().norm().item()),
            "b2": float(model.output_layer.bias.detach().norm().item()),
        }

    normal = norms(model_normal)
    reg10 = norms(model_reg10)
    keys = list(normal.keys())
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    ax.bar(x - width / 2, [normal[key] for key in keys], width, label="Normal")
    ax.bar(x + width / 2, [reg10[key] for key in keys], width, label="Reg10")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylabel("Norm")
    ax.set_title("Weight norms")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "weight_norms.png", dpi=160, bbox_inches="tight")
    fig.savefig(out_dir / "weight_norms.pdf", bbox_inches="tight")
    plt.close(fig)
    return normal, reg10


def maybe_compile(model: AnalysisFFNN, enabled: bool) -> AnalysisFFNN:
    if not enabled or not hasattr(torch, "compile"):
        return model
    return torch.compile(model, mode="max-autotune")


def bundle_from_checkpoint(name: str, checkpoint_path: Path, device: torch.device, compile_model: bool) -> ModelBundle:
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    model = maybe_compile(model, compile_model)
    return ModelBundle(name=name, checkpoint_path=checkpoint_path, model=model, checkpoint=checkpoint)


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        configure_torch_for_gpu()
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    normal_bundle = bundle_from_checkpoint("Normal", args.normal_ckpt, device, args.compile)
    reg10_bundle = bundle_from_checkpoint("Reg10", args.reg10_ckpt, device, args.compile)

    train_ds, test_ds, dataset_config = build_dataset_from_checkpoint(normal_bundle.checkpoint, args.data_root)
    train_subset = stratified_subset(train_ds, args.train_subset_size, args.seed)
    train_loader = build_loader(train_subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = build_loader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    weight_norms_normal, weight_norms_reg10 = plot_weight_norms(normal_bundle.model, reg10_bundle.model, out_dir)

    preacts_n, labels_n = extract_preactivations_and_labels(normal_bundle.model, train_loader, device, args.autocast_dtype)
    preacts_r, labels_r = extract_preactivations_and_labels(reg10_bundle.model, train_loader, device, args.autocast_dtype)
    gates_n = compute_gate_bits(preacts_n)
    gates_r = compute_gate_bits(preacts_r)
    mi_normal = compute_per_bit_mi(gates_n, labels_n.numpy(), normal_bundle.model.num_classes)
    mi_reg10 = compute_per_bit_mi(gates_r, labels_r.numpy(), reg10_bundle.model.num_classes)
    mi_rank_normal = np.argsort(-mi_normal)
    mi_rank_reg10 = np.argsort(-mi_reg10)
    plot_mi_histogram(mi_normal, mi_reg10, out_dir)

    scales = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.01, 5),
                np.linspace(0.02, 0.1, 5),
                np.linspace(0.15, min(0.5, args.perturbation_max_scale), 4),
                np.linspace(0.75, args.perturbation_max_scale, 4),
            ]
        )
    )
    scales = scales[scales <= args.perturbation_max_scale]
    vol_normal = perturbation_volume_analysis(
        normal_bundle.model,
        train_loader,
        device,
        scales=scales,
        n_samples=args.perturbation_samples,
        seed=args.seed,
        autocast_dtype=args.autocast_dtype,
    )
    vol_reg10 = perturbation_volume_analysis(
        reg10_bundle.model,
        train_loader,
        device,
        scales=scales,
        n_samples=args.perturbation_samples,
        seed=args.seed,
        autocast_dtype=args.autocast_dtype,
    )
    plot_perturbation_volume(vol_normal, vol_reg10, out_dir)

    _, eigvals_n, trace_n, logdet_n, e_star_n = compute_last_layer_hessian(
        normal_bundle.model,
        train_loader,
        device,
        max_samples=args.hessian_max_samples,
        autocast_dtype=args.autocast_dtype,
        store_matrix=True,
    )
    _, eigvals_r, trace_r, logdet_r, e_star_r = compute_last_layer_hessian(
        reg10_bundle.model,
        train_loader,
        device,
        max_samples=args.hessian_max_samples,
        autocast_dtype=args.autocast_dtype,
        store_matrix=True,
    )
    assert eigvals_n is not None and eigvals_r is not None
    plot_hessian_spectrum(eigvals_n, eigvals_r, out_dir)

    total_bits = int(gates_n.shape[1])
    flip_counts = sorted(
        {
            0,
            1,
            2,
            5,
            10,
            20,
            50,
            100,
            200,
            500,
            *[int(x) for x in np.linspace(0, min(total_bits, 2000), 20)],
        }
    )
    flip_counts = [count for count in flip_counts if count <= total_bits]
    flip_normal = bit_flip_analysis(
        normal_bundle.model,
        train_loader,
        test_loader,
        device,
        mi_rank_normal,
        flip_counts,
        hessian_max_samples=args.hessian_max_samples,
        autocast_dtype=args.autocast_dtype,
    )
    flip_reg10 = bit_flip_analysis(
        reg10_bundle.model,
        train_loader,
        test_loader,
        device,
        mi_rank_reg10,
        flip_counts,
        hessian_max_samples=args.hessian_max_samples,
        autocast_dtype=args.autocast_dtype,
    )
    plot_bit_flip_results(flip_normal, flip_reg10, out_dir)

    full_weight_params_normal = [param for param in normal_bundle.model.parameters() if param.requires_grad]
    full_weight_params_reg10 = [param for param in reg10_bundle.model.parameters() if param.requires_grad]
    last_layer_params_normal = [normal_bundle.model.output_layer.weight, normal_bundle.model.output_layer.bias]
    last_layer_params_reg10 = [reg10_bundle.model.output_layer.weight, reg10_bundle.model.output_layer.bias]
    sharpness = {
        "Normal": {
            "full_top_eig": top_hessian_eigenvalue(
                normal_bundle.model,
                train_loader,
                full_weight_params_normal,
                device,
                power_iters=args.sharpness_power_iters,
                max_batches=2,
            ),
            "last_layer_top_eig": top_hessian_eigenvalue(
                normal_bundle.model,
                train_loader,
                last_layer_params_normal,
                device,
                power_iters=args.sharpness_power_iters,
                max_batches=2,
            ),
        },
        "Reg10": {
            "full_top_eig": top_hessian_eigenvalue(
                reg10_bundle.model,
                train_loader,
                full_weight_params_reg10,
                device,
                power_iters=args.sharpness_power_iters,
                max_batches=2,
            ),
            "last_layer_top_eig": top_hessian_eigenvalue(
                reg10_bundle.model,
                train_loader,
                last_layer_params_reg10,
                device,
                power_iters=args.sharpness_power_iters,
                max_batches=2,
            ),
        },
    }

    summary = {
        "dataset_config": dataset_config,
        "checkpoints": {
            "normal": str(args.normal_ckpt),
            "reg10": str(args.reg10_ckpt),
        },
        "weight_norms": {
            "Normal": weight_norms_normal,
            "Reg10": weight_norms_reg10,
        },
        "mi_summary": {
            "Normal": {
                "mean": float(mi_normal.mean()),
                "median": float(np.median(mi_normal)),
                "max": float(mi_normal.max()),
            },
            "Reg10": {
                "mean": float(mi_reg10.mean()),
                "median": float(np.median(mi_reg10)),
                "max": float(mi_reg10.max()),
            },
        },
        "hessian": {
            "Normal": {"trace": trace_n, "log_det": logdet_n, "e_star": e_star_n},
            "Reg10": {"trace": trace_r, "log_det": logdet_r, "e_star": e_star_r},
        },
        "sharpness_decomposition": sharpness,
        "bit_flip_normal": flip_normal,
        "bit_flip_reg10": flip_reg10,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    np.savez_compressed(
        out_dir / "all_results.npz",
        mi_normal=mi_normal,
        mi_reg10=mi_reg10,
        mi_rank_normal=mi_rank_normal,
        mi_rank_reg10=mi_rank_reg10,
        hessian_eigvals_normal=eigvals_n.numpy(),
        hessian_eigvals_reg10=eigvals_r.numpy(),
        vol_scales=vol_normal["scale"],
        vol_normal_loss=vol_normal["mean_loss"],
        vol_reg10_loss=vol_reg10["mean_loss"],
        vol_normal_acc=vol_normal["mean_acc"],
        vol_reg10_acc=vol_reg10["mean_acc"],
    )

    print(json.dumps(summary["hessian"], indent=2))
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
