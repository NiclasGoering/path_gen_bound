#!/usr/bin/env python3
"""
Empirical diagnostics for the two assumptions used in the gate-domination appendix.

Assumption 1 in the paper is
    E[M_j | S] = E[M_j | S_j].
Directly estimating the full conditional expectation over the complete sign code is
not practical on this grid because the code space is combinatorial and mostly sparse.
This script therefore uses a pairwise proxy: after fixing S_j, how much does one
additional bit S_k change the conditional mean magnitude of neuron j?

Assumption 2 is checked more directly: using the canonical gauge built from the
train split, we form pairwise residuals on the test split, normalize them by the
sign-conditional variance proxy, and compare the observed standardized tails to the
sub-Gaussian reference bound.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from compute_sign_nn_bounds_compare import DEFAULT_DATA_ROOT, load_gate_stab_model


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = (
    Path("/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn2/model_checkpoints")
)
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "gate_dom_assumption_checks_wle_1024"
CHECKPOINT_RE = re.compile(r"^d(?P<depth>\d+)_w(?P<width>\d+)\.pt$")

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
SIGN_FROM_PREACTIVATION = {"relu", "silu", "gelu", "tanh"}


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_checkpoint_name(path: Path) -> tuple[int, int]:
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported checkpoint name: {path}")
    return int(match.group("depth")), int(match.group("width"))


def make_svhn_dataset(split: str, data_root: Path) -> Dataset[Any]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return datasets.SVHN(
        root=str(data_root),
        split=split,
        transform=transform,
        download=True,
    )


def maybe_subset_dataset(dataset: Dataset[Any], limit: int, seed: int) -> Dataset[Any]:
    if limit <= 0 or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(dataset), generator=generator)[: int(limit)].tolist()
    return Subset(dataset, indices)


def build_loader(dataset: Dataset[Any], *, batch_size: int, num_workers: int) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(int(num_workers) > 0),
    )


@torch.inference_mode()
def extract_last_hidden_batch(
    model,
    inputs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = inputs.view(inputs.size(0), -1)
    last_pre = None
    for layer in model.hidden_layers:
        last_pre = layer(hidden)
        hidden = model.activation(last_pre)
    if last_pre is None:
        raise ValueError("Model has no hidden layers")

    activation_name = str(getattr(model, "activation_name", "")).lower()
    sign_source = last_pre if activation_name in SIGN_FROM_PREACTIVATION else hidden
    signs = torch.where(sign_source > 0, torch.ones_like(sign_source), -torch.ones_like(sign_source))
    magnitudes = hidden.abs()
    logits = model.output_layer(hidden)
    return signs.to(torch.float32), magnitudes.to(torch.float32), logits.to(torch.float32)


def resolve_targets(
    checkpoint_dir: Path,
    *,
    max_width: int,
    depths: Iterable[int] | None,
    widths: Iterable[int] | None,
    limit: int,
) -> list[dict[str, Any]]:
    depth_filter = None if depths is None else {int(value) for value in depths}
    width_filter = None if widths is None else {int(value) for value in widths}

    targets: list[dict[str, Any]] = []
    for checkpoint_path in sorted(checkpoint_dir.glob("d*_w*.pt")):
        depth, width = parse_checkpoint_name(checkpoint_path)
        if width > int(max_width):
            continue
        if depth_filter is not None and depth not in depth_filter:
            continue
        if width_filter is not None and width not in width_filter:
            continue
        targets.append(
            {
                "depth": int(depth),
                "width": int(width),
                "checkpoint_path": checkpoint_path.resolve(),
            }
        )
    if limit > 0:
        targets = targets[: int(limit)]
    return targets


@torch.inference_mode()
def accumulate_train_statistics(
    model,
    loader: DataLoader[Any],
    device: torch.device,
) -> dict[str, torch.Tensor | int | float]:
    width = int(model.width)
    counts_pos = torch.zeros(width, dtype=torch.float32, device=device)
    counts_neg = torch.zeros(width, dtype=torch.float32, device=device)
    sums_pos = torch.zeros(width, dtype=torch.float32, device=device)
    sums_neg = torch.zeros(width, dtype=torch.float32, device=device)
    sq_sums_pos = torch.zeros(width, dtype=torch.float32, device=device)
    sq_sums_neg = torch.zeros(width, dtype=torch.float32, device=device)

    counts_pp = torch.zeros((width, width), dtype=torch.float32, device=device)
    counts_pn = torch.zeros((width, width), dtype=torch.float32, device=device)
    counts_np = torch.zeros((width, width), dtype=torch.float32, device=device)
    counts_nn = torch.zeros((width, width), dtype=torch.float32, device=device)

    sums_pp = torch.zeros((width, width), dtype=torch.float32, device=device)
    sums_pn = torch.zeros((width, width), dtype=torch.float32, device=device)
    sums_np = torch.zeros((width, width), dtype=torch.float32, device=device)
    sums_nn = torch.zeros((width, width), dtype=torch.float32, device=device)

    total_examples = 0
    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        signs, magnitudes, _ = extract_last_hidden_batch(model, inputs)
        pos = (signs > 0).to(torch.float32)
        neg = 1.0 - pos
        sq = magnitudes.square()
        mag_pos = magnitudes * pos
        mag_neg = magnitudes * neg

        counts_pos += pos.sum(dim=0)
        counts_neg += neg.sum(dim=0)
        sums_pos += mag_pos.sum(dim=0)
        sums_neg += mag_neg.sum(dim=0)
        sq_sums_pos += (sq * pos).sum(dim=0)
        sq_sums_neg += (sq * neg).sum(dim=0)

        counts_pp += pos.transpose(0, 1) @ pos
        counts_pn += pos.transpose(0, 1) @ neg
        counts_np += neg.transpose(0, 1) @ pos
        counts_nn += neg.transpose(0, 1) @ neg

        sums_pp += mag_pos.transpose(0, 1) @ pos
        sums_pn += mag_pos.transpose(0, 1) @ neg
        sums_np += mag_neg.transpose(0, 1) @ pos
        sums_nn += mag_neg.transpose(0, 1) @ neg
        total_examples += int(inputs.size(0))

    mu_pos = sums_pos / counts_pos.clamp_min(1.0)
    mu_neg = sums_neg / counts_neg.clamp_min(1.0)
    var_pos = (sq_sums_pos / counts_pos.clamp_min(1.0) - mu_pos.square()).clamp_min(0.0)
    var_neg = (sq_sums_neg / counts_neg.clamp_min(1.0) - mu_neg.square()).clamp_min(0.0)

    return {
        "total_examples": int(total_examples),
        "counts_pos": counts_pos,
        "counts_neg": counts_neg,
        "mu_pos": mu_pos,
        "mu_neg": mu_neg,
        "var_pos": var_pos,
        "var_neg": var_neg,
        "counts_pp": counts_pp,
        "counts_pn": counts_pn,
        "counts_np": counts_np,
        "counts_nn": counts_nn,
        "sums_pp": sums_pp,
        "sums_pn": sums_pn,
        "sums_np": sums_np,
        "sums_nn": sums_nn,
    }


def summarize_assumption1(
    train_stats: dict[str, torch.Tensor | int | float],
    *,
    rel_eps: float,
) -> dict[str, float]:
    mu_pos = train_stats["mu_pos"]
    mu_neg = train_stats["mu_neg"]
    counts_pp = train_stats["counts_pp"]
    counts_pn = train_stats["counts_pn"]
    counts_np = train_stats["counts_np"]
    counts_nn = train_stats["counts_nn"]
    sums_pp = train_stats["sums_pp"]
    sums_pn = train_stats["sums_pn"]
    sums_np = train_stats["sums_np"]
    sums_nn = train_stats["sums_nn"]

    assert isinstance(mu_pos, torch.Tensor)
    assert isinstance(mu_neg, torch.Tensor)
    assert isinstance(counts_pp, torch.Tensor)
    assert isinstance(counts_pn, torch.Tensor)
    assert isinstance(counts_np, torch.Tensor)
    assert isinstance(counts_nn, torch.Tensor)
    assert isinstance(sums_pp, torch.Tensor)
    assert isinstance(sums_pn, torch.Tensor)
    assert isinstance(sums_np, torch.Tensor)
    assert isinstance(sums_nn, torch.Tensor)

    mean_pp = sums_pp / counts_pp.clamp_min(1.0)
    mean_pn = sums_pn / counts_pn.clamp_min(1.0)
    mean_np = sums_np / counts_np.clamp_min(1.0)
    mean_nn = sums_nn / counts_nn.clamp_min(1.0)

    denom_pos = mu_pos.abs().unsqueeze(1).clamp_min(float(rel_eps))
    denom_neg = mu_neg.abs().unsqueeze(1).clamp_min(float(rel_eps))
    shift_pos = (mean_pp - mean_pn).abs() / denom_pos
    shift_neg = (mean_np - mean_nn).abs() / denom_neg
    pair_shift = 0.5 * (shift_pos + shift_neg)

    width = int(mu_pos.numel())
    offdiag = ~torch.eye(width, dtype=torch.bool, device=mu_pos.device)
    valid = (
        offdiag
        & (counts_pp > 0)
        & (counts_pn > 0)
        & (counts_np > 0)
        & (counts_nn > 0)
    )
    values = pair_shift[valid]
    if values.numel() == 0:
        return {
            "pair_mean_shift_mean": float("nan"),
            "pair_mean_shift_median": float("nan"),
            "pair_mean_shift_p95": float("nan"),
            "pair_mean_shift_max": float("nan"),
            "valid_pair_fraction": 0.0,
            "mu_pos_mean": float(mu_pos.mean().item()),
            "mu_neg_mean": float(mu_neg.mean().item()),
            "var_pos_mean": float(train_stats["var_pos"].mean().item()),
            "var_neg_mean": float(train_stats["var_neg"].mean().item()),
        }

    return {
        "pair_mean_shift_mean": float(values.mean().item()),
        "pair_mean_shift_median": float(values.median().item()),
        "pair_mean_shift_p95": float(torch.quantile(values, 0.95).item()),
        "pair_mean_shift_max": float(values.max().item()),
        "valid_pair_fraction": float(valid.to(torch.float32).mean().item()),
        "mu_pos_mean": float(mu_pos.mean().item()),
        "mu_neg_mean": float(mu_neg.mean().item()),
        "var_pos_mean": float(train_stats["var_pos"].mean().item()),
        "var_neg_mean": float(train_stats["var_neg"].mean().item()),
    }


@torch.inference_mode()
def summarize_assumption2(
    model,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    train_stats: dict[str, torch.Tensor | int | float],
    thresholds: list[float],
    sigma_floor: float,
) -> dict[str, Any]:
    mu_pos = train_stats["mu_pos"]
    mu_neg = train_stats["mu_neg"]
    var_pos = train_stats["var_pos"]
    var_neg = train_stats["var_neg"]

    assert isinstance(mu_pos, torch.Tensor)
    assert isinstance(mu_neg, torch.Tensor)
    assert isinstance(var_pos, torch.Tensor)
    assert isinstance(var_neg, torch.Tensor)

    mu_pos = mu_pos.to(device=device, dtype=torch.float32)
    mu_neg = mu_neg.to(device=device, dtype=torch.float32)
    var_pos = var_pos.to(device=device, dtype=torch.float32)
    var_neg = var_neg.to(device=device, dtype=torch.float32)
    output_weight = model.output_layer.weight.detach().to(device=device, dtype=torch.float32)

    tail_counts = {float(threshold): 0 for threshold in thresholds}
    gaussian_bounds = {
        float(threshold): min(1.0, float(2.0 * math.exp(-0.5 * float(threshold) * float(threshold))))
        for threshold in thresholds
    }
    total_pairs = 0
    sum_u = 0.0
    sum_u2 = 0.0
    sum_u4 = 0.0

    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        signs, magnitudes, logits = extract_last_hidden_batch(model, inputs)
        mu = torch.where(signs > 0, mu_pos.unsqueeze(0), mu_neg.unsqueeze(0))
        cond_var = torch.where(signs > 0, var_pos.unsqueeze(0), var_neg.unsqueeze(0))
        centered = signs * (magnitudes - mu)

        pred = logits.argmax(dim=1)
        weight_pred = output_weight.index_select(0, pred)
        weight_diff = weight_pred.unsqueeze(1) - output_weight.unsqueeze(0)

        residual = torch.einsum("bcd,bd->bc", weight_diff, centered)
        sigma_sq = torch.einsum("bcd,bd->bc", weight_diff.square(), cond_var).clamp_min(float(sigma_floor))

        competitor_mask = torch.ones_like(residual, dtype=torch.bool)
        competitor_mask.scatter_(1, pred.unsqueeze(1), False)
        standardized = residual[competitor_mask] / sigma_sq[competitor_mask].sqrt()
        abs_standardized = standardized.abs()

        total_pairs += int(standardized.numel())
        sum_u += float(standardized.sum().item())
        sum_u2 += float(standardized.square().sum().item())
        sum_u4 += float(standardized.pow(4).sum().item())
        for threshold in thresholds:
            tail_counts[float(threshold)] += int((abs_standardized >= float(threshold)).sum().item())

    if total_pairs <= 0:
        return {
            "num_pairwise_residuals": 0,
            "thresholds": [float(threshold) for threshold in thresholds],
            "gaussian_bounds": {f"t_{threshold:g}": float(gaussian_bounds[float(threshold)]) for threshold in thresholds},
            "empirical_tail_probs": {f"t_{threshold:g}": float("nan") for threshold in thresholds},
            "tail_ratio_by_t": {f"t_{threshold:g}": float("nan") for threshold in thresholds},
            "max_tail_ratio": float("nan"),
            "standardized_mean": float("nan"),
            "standardized_std": float("nan"),
            "raw_kurtosis": float("nan"),
        }

    mean_u = sum_u / float(total_pairs)
    mean_u2 = sum_u2 / float(total_pairs)
    std_u = math.sqrt(max(mean_u2 - mean_u * mean_u, 0.0))
    raw_kurtosis = (sum_u4 / float(total_pairs)) / max(mean_u2 * mean_u2, 1.0e-12)

    empirical_tail_probs = {
        f"t_{threshold:g}": float(tail_counts[float(threshold)] / float(total_pairs))
        for threshold in thresholds
    }
    tail_ratio_by_t = {
        f"t_{threshold:g}": (
            empirical_tail_probs[f"t_{threshold:g}"] / max(gaussian_bounds[float(threshold)], 1.0e-12)
        )
        for threshold in thresholds
    }

    return {
        "num_pairwise_residuals": int(total_pairs),
        "thresholds": [float(threshold) for threshold in thresholds],
        "gaussian_bounds": {f"t_{threshold:g}": float(gaussian_bounds[float(threshold)]) for threshold in thresholds},
        "empirical_tail_probs": empirical_tail_probs,
        "tail_ratio_by_t": {key: float(value) for key, value in tail_ratio_by_t.items()},
        "max_tail_ratio": float(max(tail_ratio_by_t.values())) if tail_ratio_by_t else float("nan"),
        "standardized_mean": float(mean_u),
        "standardized_std": float(std_u),
        "raw_kurtosis": float(raw_kurtosis),
    }


def flatten_summary_row(payload: dict[str, Any]) -> dict[str, Any]:
    assumption1 = payload["assumption1"]
    assumption2 = payload["assumption2"]
    return {
        "depth": int(payload["depth"]),
        "width": int(payload["width"]),
        "train_examples_used": int(payload["train_examples_used"]),
        "test_examples_used": int(payload["test_examples_used"]),
        "assumption1_pair_mean_shift_mean": float(assumption1["pair_mean_shift_mean"]),
        "assumption1_pair_mean_shift_median": float(assumption1["pair_mean_shift_median"]),
        "assumption1_pair_mean_shift_p95": float(assumption1["pair_mean_shift_p95"]),
        "assumption1_pair_mean_shift_max": float(assumption1["pair_mean_shift_max"]),
        "assumption1_valid_pair_fraction": float(assumption1["valid_pair_fraction"]),
        "assumption1_mu_pos_mean": float(assumption1["mu_pos_mean"]),
        "assumption1_mu_neg_mean": float(assumption1["mu_neg_mean"]),
        "assumption2_max_tail_ratio": float(assumption2["max_tail_ratio"]),
        "assumption2_tail_ratio_t2": float(assumption2["tail_ratio_by_t"].get("t_2", float("nan"))),
        "assumption2_tail_ratio_t3": float(assumption2["tail_ratio_by_t"].get("t_3", float("nan"))),
        "assumption2_tail_ratio_t4": float(assumption2["tail_ratio_by_t"].get("t_4", float("nan"))),
        "assumption2_standardized_mean": float(assumption2["standardized_mean"]),
        "assumption2_standardized_std": float(assumption2["standardized_std"]),
        "assumption2_raw_kurtosis": float(assumption2["raw_kurtosis"]),
        "assumption2_num_pairwise_residuals": int(assumption2["num_pairwise_residuals"]),
    }


def build_matrix(rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, list[int], list[int]]:
    depths = sorted({int(row["depth"]) for row in rows})
    widths = sorted({int(row["width"]) for row in rows})
    depth_index = {depth: idx for idx, depth in enumerate(depths)}
    width_index = {width: idx for idx, width in enumerate(widths)}
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for row in rows:
        value = row.get(key)
        if value is None or not math.isfinite(float(value)):
            continue
        matrix[depth_index[int(row["depth"])], width_index[int(row["width"])]] = float(value)
    return matrix, widths, depths


def format_value(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.1f}"
    if abs_value >= 10:
        return f"{value:.2f}"
    if abs_value >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def draw_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    widths: list[int],
    depths: list[int],
    *,
    title: str,
    colorbar_label: str,
) -> None:
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#E6E6E6")
    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, aspect="auto", origin="lower", cmap=cmap)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels([str(width) for width in widths], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    valid = matrix[np.isfinite(matrix)]
    threshold = float(valid.min() + 0.55 * (valid.max() - valid.min())) if valid.size else 0.0
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            if not math.isfinite(value):
                continue
            ax.text(
                col_index,
                row_index,
                format_value(float(value)),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if value >= threshold else "black",
            )
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label)


def render_summary_figure(rows: list[dict[str, Any]], output_dir: Path) -> None:
    metric_specs = [
        (
            "assumption1_pair_mean_shift_mean",
            "A1 Mean Pair Shift",
            r"mean relative shift",
        ),
        (
            "assumption1_pair_mean_shift_p95",
            "A1 P95 Pair Shift",
            r"p95 relative shift",
        ),
        (
            "assumption2_max_tail_ratio",
            "A2 Max Tail Ratio",
            r"empirical / bound",
        ),
        (
            "assumption2_tail_ratio_t3",
            "A2 Tail Ratio @ 3",
            r"empirical / bound",
        ),
        (
            "assumption2_standardized_std",
            "A2 Std Of R/$\\sigma$",
            r"std",
        ),
        (
            "assumption2_raw_kurtosis",
            "A2 Raw Kurtosis",
            r"kurtosis",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.5))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.08, top=0.92, wspace=0.28, hspace=0.28)
    for ax, (key, title, label) in zip(axes.flat, metric_specs):
        matrix, widths, depths = build_matrix(rows, key)
        draw_heatmap(ax, matrix, widths, depths, title=title, colorbar_label=label)
    fig.suptitle("Gate-Domination Assumption Diagnostics (SVHN SiLU, inferno)", fontsize=15)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "gate_dom_assumption_heatmaps.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "gate_dom_assumption_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate empirical diagnostics for the two gate-domination assumptions "
            "on the SVHN SiLU checkpoint sweep and render inferno heatmaps."
        )
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-width", type=int, default=1024)
    parser.add_argument("--depths", type=int, nargs="*", default=None)
    parser.add_argument("--widths", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--tail-thresholds", type=float, nargs="+", default=[2.0, 3.0, 4.0])
    parser.add_argument("--sigma-floor", type=float, default=1.0e-8)
    parser.add_argument("--rel-eps", type=float, default=1.0e-6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {args.device}, but CUDA is unavailable.")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    checkpoint_dir = args.checkpoint_dir.resolve()
    output_dir = args.output_dir.resolve()
    per_model_dir = output_dir / "per_model_json"
    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"

    targets = resolve_targets(
        checkpoint_dir,
        max_width=int(args.max_width),
        depths=args.depths,
        widths=args.widths,
        limit=int(args.limit),
    )
    if not targets:
        raise ValueError(f"No checkpoints found in {checkpoint_dir} with width <= {args.max_width}")

    train_dataset = maybe_subset_dataset(
        make_svhn_dataset("train", args.data_root.resolve()),
        int(args.train_limit),
        int(args.subset_seed),
    )
    test_dataset = maybe_subset_dataset(
        make_svhn_dataset("test", args.data_root.resolve()),
        int(args.test_limit),
        int(args.subset_seed) + 1,
    )
    train_loader = build_loader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    test_loader = build_loader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers)

    log(f"Selected {len(targets)} checkpoints from {checkpoint_dir}")
    log(f"Train examples used: {len(train_dataset)} | test examples used: {len(test_dataset)}")
    log(f"Using device {device}")

    summary_rows: list[dict[str, Any]] = []
    for index, target in enumerate(targets, start=1):
        depth = int(target["depth"])
        width = int(target["width"])
        checkpoint_path = Path(target["checkpoint_path"])
        tag = f"[{index}/{len(targets)} d={depth:02d} w={width:04d}]"
        output_path = per_model_dir / f"d{depth:02d}_w{width:04d}.assumption_checks.json"

        if output_path.exists() and not args.overwrite:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            summary_rows.append(flatten_summary_row(payload))
            log(f"{tag} Reusing {output_path.name}")
            continue

        log(f"{tag} Loading checkpoint")
        start_time = time.time()
        model, metadata = load_gate_stab_model(
            checkpoint_path,
            device,
            normal_train_subset_size=0,
            normal_train_subset_seed=0,
        )

        log(f"{tag} Accumulating train-side canonical gauge statistics")
        train_stats = accumulate_train_statistics(model, train_loader, device)
        assumption1 = summarize_assumption1(train_stats, rel_eps=float(args.rel_eps))

        log(f"{tag} Checking pairwise residual tails on test data")
        assumption2 = summarize_assumption2(
            model,
            test_loader,
            device,
            train_stats=train_stats,
            thresholds=[float(threshold) for threshold in args.tail_thresholds],
            sigma_floor=float(args.sigma_floor),
        )

        payload = {
            "depth": depth,
            "width": width,
            "checkpoint_path": str(checkpoint_path),
            "train_examples_used": int(len(train_dataset)),
            "test_examples_used": int(len(test_dataset)),
            "assumption1": assumption1,
            "assumption2": assumption2,
            "metadata": metadata,
            "runtime": {
                "device": str(device),
                "batch_size": int(args.batch_size),
                "num_workers": int(args.num_workers),
                "train_limit": int(args.train_limit),
                "test_limit": int(args.test_limit),
                "subset_seed": int(args.subset_seed),
                "sigma_floor": float(args.sigma_floor),
                "rel_eps": float(args.rel_eps),
            },
            "created_at": timestamp(),
            "elapsed_sec": float(time.time() - start_time),
        }
        atomic_write_json(output_path, payload)
        summary_rows.append(flatten_summary_row(payload))
        log(f"{tag} Wrote {output_path.name} in {payload['elapsed_sec']:.1f}s")

        del model
        del train_stats
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_rows = sorted(summary_rows, key=lambda row: (int(row["depth"]), int(row["width"])))
    summary_payload = {
        "created_at": timestamp(),
        "checkpoint_dir": str(checkpoint_dir),
        "data_root": str(args.data_root.resolve()),
        "device": str(device),
        "train_examples_used": int(len(train_dataset)),
        "test_examples_used": int(len(test_dataset)),
        "tail_thresholds": [float(threshold) for threshold in args.tail_thresholds],
        "rows": summary_rows,
    }
    atomic_write_json(summary_json_path, summary_payload)
    write_csv(summary_csv_path, summary_rows)
    render_summary_figure(summary_rows, output_dir)
    log(f"Wrote summary JSON to {summary_json_path}")
    log(f"Wrote summary CSV to {summary_csv_path}")
    log(f"Wrote heatmaps to {output_dir}")


if __name__ == "__main__":
    main()
