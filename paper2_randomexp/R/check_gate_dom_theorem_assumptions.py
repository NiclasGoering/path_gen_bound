#!/usr/bin/env python3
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

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from compute_sign_nn_bounds_compare import DEFAULT_DATA_ROOT, load_gate_stab_model


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = (
    Path("/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn2/model_checkpoints")
)
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "gate_dom_theorem_assumptions"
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
    depths: Iterable[int] | None,
    widths: Iterable[int] | None,
    limit: int,
) -> list[dict[str, Any]]:
    depth_filter = None if depths is None else {int(value) for value in depths}
    width_filter = None if widths is None else {int(value) for value in widths}

    targets: list[dict[str, Any]] = []
    for checkpoint_path in sorted(checkpoint_dir.glob("d*_w*.pt")):
        depth, width = parse_checkpoint_name(checkpoint_path)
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
def accumulate_train_gauge_statistics(
    model,
    loader: DataLoader[Any],
    device: torch.device,
) -> dict[str, Any]:
    width = int(model.width)
    counts_pos = torch.zeros(width, dtype=torch.float64, device=device)
    counts_neg = torch.zeros(width, dtype=torch.float64, device=device)
    sums_pos = torch.zeros(width, dtype=torch.float64, device=device)
    sums_neg = torch.zeros(width, dtype=torch.float64, device=device)
    sq_sums_pos = torch.zeros(width, dtype=torch.float64, device=device)
    sq_sums_neg = torch.zeros(width, dtype=torch.float64, device=device)

    train_examples = 0
    total_magnitude_sq_sum = 0.0
    max_abs_magnitude = 0.0
    nonfinite_magnitude_count = 0
    nonfinite_logit_count = 0

    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        signs, magnitudes, logits = extract_last_hidden_batch(model, inputs)

        pos = (signs > 0).to(torch.float64)
        neg = 1.0 - pos
        magnitudes64 = magnitudes.to(torch.float64)
        sq = magnitudes64.square()

        counts_pos += pos.sum(dim=0)
        counts_neg += neg.sum(dim=0)
        sums_pos += (magnitudes64 * pos).sum(dim=0)
        sums_neg += (magnitudes64 * neg).sum(dim=0)
        sq_sums_pos += (sq * pos).sum(dim=0)
        sq_sums_neg += (sq * neg).sum(dim=0)

        train_examples += int(inputs.size(0))
        total_magnitude_sq_sum += float(sq.sum().item())
        max_abs_magnitude = max(max_abs_magnitude, float(magnitudes.abs().amax().item()))
        nonfinite_magnitude_count += int((~torch.isfinite(magnitudes)).sum().item())
        nonfinite_logit_count += int((~torch.isfinite(logits)).sum().item())

    mu_pos = (sums_pos / counts_pos.clamp_min(1.0)).to(torch.float32)
    mu_neg = (sums_neg / counts_neg.clamp_min(1.0)).to(torch.float32)
    var_pos = (sq_sums_pos / counts_pos.clamp_min(1.0) - mu_pos.to(torch.float64).square()).clamp_min(0.0).to(torch.float32)
    var_neg = (sq_sums_neg / counts_neg.clamp_min(1.0) - mu_neg.to(torch.float64).square()).clamp_min(0.0).to(torch.float32)

    return {
        "train_examples": int(train_examples),
        "counts_pos": counts_pos.to(torch.float32),
        "counts_neg": counts_neg.to(torch.float32),
        "mu_pos": mu_pos,
        "mu_neg": mu_neg,
        "var_pos": var_pos,
        "var_neg": var_neg,
        "train_magnitude_sq_mean": float(total_magnitude_sq_sum / max(train_examples * width, 1)),
        "train_max_abs_magnitude": float(max_abs_magnitude),
        "train_nonfinite_magnitude_count": int(nonfinite_magnitude_count),
        "train_nonfinite_logit_count": int(nonfinite_logit_count),
    }


def choose_unit_subset(width: int, max_units: int, seed: int) -> torch.Tensor:
    if max_units <= 0 or width <= max_units:
        return torch.arange(width, dtype=torch.int64)
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(width, generator=generator)[: int(max_units)].to(torch.int64)


def summarize_tensor(values: torch.Tensor) -> dict[str, float]:
    if values.numel() == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    values = values.to(torch.float32)
    return {
        "mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "p10": float(torch.quantile(values, 0.10).item()),
        "p90": float(torch.quantile(values, 0.90).item()),
        "p95": float(torch.quantile(values, 0.95).item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
    }


def correlation_summary(z: np.ndarray) -> dict[str, float]:
    if z.ndim != 2 or z.shape[0] < 3 or z.shape[1] < 2:
        return {
            "n_examples_used": int(z.shape[0]) if z.ndim == 2 else 0,
            "n_units_used": int(z.shape[1]) if z.ndim == 2 else 0,
            "mean_offdiag_corr": float("nan"),
            "mean_abs_offdiag_corr": float("nan"),
            "median_abs_offdiag_corr": float("nan"),
            "max_abs_offdiag_corr": float("nan"),
        }

    centered = z - z.mean(axis=0, keepdims=True)
    std = centered.std(axis=0)
    valid = std > 1.0e-6
    centered = centered[:, valid]
    std = std[valid]
    if centered.shape[1] < 2:
        return {
            "n_examples_used": int(z.shape[0]),
            "n_units_used": int(centered.shape[1]),
            "mean_offdiag_corr": float("nan"),
            "mean_abs_offdiag_corr": float("nan"),
            "median_abs_offdiag_corr": float("nan"),
            "max_abs_offdiag_corr": float("nan"),
        }

    normalized = centered / std[None, :]
    corr = (normalized.T @ normalized) / float(normalized.shape[0])
    mask = ~np.eye(corr.shape[0], dtype=bool)
    offdiag = corr[mask]
    abs_offdiag = np.abs(offdiag)
    return {
        "n_examples_used": int(normalized.shape[0]),
        "n_units_used": int(normalized.shape[1]),
        "mean_offdiag_corr": float(np.mean(offdiag)),
        "mean_abs_offdiag_corr": float(np.mean(abs_offdiag)),
        "median_abs_offdiag_corr": float(np.median(abs_offdiag)),
        "max_abs_offdiag_corr": float(np.max(abs_offdiag)),
    }


@torch.inference_mode()
def evaluate_theorem_assumptions(
    model,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    train_stats: dict[str, Any],
    corr_sample_examples: int,
    corr_max_units: int,
    corr_seed: int,
    sigma_floor: float,
    tie_tol: float,
) -> dict[str, Any]:
    mu_pos = train_stats["mu_pos"].to(device=device, dtype=torch.float32)
    mu_neg = train_stats["mu_neg"].to(device=device, dtype=torch.float32)
    var_pos = train_stats["var_pos"].to(device=device, dtype=torch.float32)
    var_neg = train_stats["var_neg"].to(device=device, dtype=torch.float32)
    weight = model.output_layer.weight.detach().to(device=device, dtype=torch.float32)
    bias = model.output_layer.bias.detach().to(device=device, dtype=torch.float32)

    width = int(weight.size(1))
    num_classes = int(weight.size(0))
    unit_subset = choose_unit_subset(width, corr_max_units, corr_seed).to(device)

    pairwise_positive = 0
    total_competitors = 0
    all_competitors_positive = 0
    gate_matches_full = 0
    full_tie_count = 0
    gate_tie_count = 0
    test_examples = 0

    min_vote_bias_values: list[torch.Tensor] = []
    ratio_values: list[torch.Tensor] = []
    residual_sq_values: list[torch.Tensor] = []
    diag_var_values: list[torch.Tensor] = []
    standardized_rows: list[torch.Tensor] = []

    nonfinite_gate_feature_count = 0
    nonfinite_residual_count = 0
    nonfinite_diag_var_count = 0
    nonfinite_logit_count = 0
    nonfinite_magnitude_count = 0
    max_abs_logit = 0.0
    max_abs_gate_logit = 0.0
    max_abs_residual = 0.0
    max_abs_centered_magnitude = 0.0

    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        signs, magnitudes, logits = extract_last_hidden_batch(model, inputs)

        gate_features = torch.where(signs > 0, mu_pos.unsqueeze(0), -mu_neg.unsqueeze(0))
        gate_logits = gate_features @ weight.T + bias.unsqueeze(0)
        full_pred = logits.argmax(dim=1)
        gate_pred = gate_logits.argmax(dim=1)

        full_top2 = torch.topk(logits, k=min(2, num_classes), dim=1).values
        gate_top2 = torch.topk(gate_logits, k=min(2, num_classes), dim=1).values
        if full_top2.size(1) >= 2:
            full_tie_count += int(((full_top2[:, 0] - full_top2[:, 1]).abs() <= float(tie_tol)).sum().item())
            gate_tie_count += int(((gate_top2[:, 0] - gate_top2[:, 1]).abs() <= float(tie_tol)).sum().item())

        full_scores = gate_logits.gather(1, full_pred.unsqueeze(1))
        margins = full_scores - gate_logits
        competitor_mask = torch.ones_like(margins, dtype=torch.bool)
        competitor_mask.scatter_(1, full_pred.unsqueeze(1), False)
        competitor_margins = margins[competitor_mask].view(signs.size(0), num_classes - 1)

        min_margin = competitor_margins.min(dim=1).values
        min_vote_bias = min_margin / float(width)
        min_vote_bias_values.append(min_vote_bias.detach().cpu())

        pairwise_positive += int((competitor_margins > 0).sum().item())
        total_competitors += int(competitor_margins.numel())
        all_competitors_positive += int((min_margin > 0).sum().item())
        gate_matches_full += int((gate_pred == full_pred).sum().item())

        competitor_logits = gate_logits.masked_fill(~competitor_mask, float("-inf"))
        hardest_competitor = competitor_logits.argmax(dim=1)
        weight_diff = weight.index_select(0, full_pred) - weight.index_select(0, hardest_competitor)

        cond_mu = torch.where(signs > 0, mu_pos.unsqueeze(0), mu_neg.unsqueeze(0))
        cond_var = torch.where(signs > 0, var_pos.unsqueeze(0), var_neg.unsqueeze(0))
        centered = magnitudes - cond_mu
        signed_centered = signs * centered
        per_unit_residual = weight_diff * signed_centered
        residual = per_unit_residual.sum(dim=1)
        diag_proxy_var = (weight_diff.square() * cond_var).sum(dim=1).clamp_min(float(sigma_floor))
        ratio = residual.square() / diag_proxy_var

        ratio_values.append(ratio.detach().cpu())
        residual_sq_values.append(residual.square().detach().cpu())
        diag_var_values.append(diag_proxy_var.detach().cpu())

        remaining = int(corr_sample_examples) - sum(int(chunk.size(0)) for chunk in standardized_rows)
        if remaining > 0:
            take = min(remaining, signs.size(0))
            sigma_unit = (weight_diff.abs() * cond_var.sqrt()).clamp_min(math.sqrt(float(sigma_floor)))
            standardized = (per_unit_residual / sigma_unit).index_select(1, unit_subset)
            standardized_rows.append(standardized[:take].detach().cpu())

        nonfinite_gate_feature_count += int((~torch.isfinite(gate_features)).sum().item())
        nonfinite_residual_count += int((~torch.isfinite(residual)).sum().item())
        nonfinite_diag_var_count += int((~torch.isfinite(diag_proxy_var)).sum().item())
        nonfinite_logit_count += int((~torch.isfinite(logits)).sum().item() + (~torch.isfinite(gate_logits)).sum().item())
        nonfinite_magnitude_count += int((~torch.isfinite(magnitudes)).sum().item() + (~torch.isfinite(centered)).sum().item())

        max_abs_logit = max(max_abs_logit, float(logits.abs().amax().item()))
        max_abs_gate_logit = max(max_abs_gate_logit, float(gate_logits.abs().amax().item()))
        max_abs_residual = max(max_abs_residual, float(residual.abs().amax().item()))
        max_abs_centered_magnitude = max(max_abs_centered_magnitude, float(centered.abs().amax().item()))
        test_examples += int(signs.size(0))

    min_vote_bias_tensor = torch.cat(min_vote_bias_values, dim=0) if min_vote_bias_values else torch.empty(0)
    ratio_tensor = torch.cat(ratio_values, dim=0) if ratio_values else torch.empty(0)
    residual_sq_tensor = torch.cat(residual_sq_values, dim=0) if residual_sq_values else torch.empty(0)
    diag_var_tensor = torch.cat(diag_var_values, dim=0) if diag_var_values else torch.empty(0)
    standardized_np = (
        torch.cat(standardized_rows, dim=0).numpy().astype(np.float32, copy=False)
        if standardized_rows
        else np.empty((0, 0), dtype=np.float32)
    )

    positive_vote_bias = {
        "pairwise_positive_fraction": float(pairwise_positive / max(total_competitors, 1)),
        "example_all_competitors_positive_fraction": float(all_competitors_positive / max(test_examples, 1)),
        "sign_only_matches_full_fraction": float(gate_matches_full / max(test_examples, 1)),
        "min_vote_bias": summarize_tensor(min_vote_bias_tensor),
    }

    residual_scaling = {
        "rho_hat_from_standardized_residuals": correlation_summary(standardized_np),
        "residual_sq_over_diagonal_proxy": summarize_tensor(ratio_tensor),
        "residual_sq": summarize_tensor(residual_sq_tensor),
        "diagonal_proxy_var": summarize_tensor(diag_var_tensor),
    }

    finite_second_moments = {
        "all_train_gauge_values_finite": bool(
            torch.isfinite(train_stats["mu_pos"]).all().item()
            and torch.isfinite(train_stats["mu_neg"]).all().item()
            and torch.isfinite(train_stats["var_pos"]).all().item()
            and torch.isfinite(train_stats["var_neg"]).all().item()
        ),
        "train_nonfinite_magnitude_count": int(train_stats["train_nonfinite_magnitude_count"]),
        "train_nonfinite_logit_count": int(train_stats["train_nonfinite_logit_count"]),
        "test_nonfinite_gate_feature_count": int(nonfinite_gate_feature_count),
        "test_nonfinite_residual_count": int(nonfinite_residual_count),
        "test_nonfinite_diag_var_count": int(nonfinite_diag_var_count),
        "test_nonfinite_logit_count": int(nonfinite_logit_count),
        "test_nonfinite_magnitude_count": int(nonfinite_magnitude_count),
        "train_magnitude_sq_mean": float(train_stats["train_magnitude_sq_mean"]),
        "train_max_abs_magnitude": float(train_stats["train_max_abs_magnitude"]),
        "test_residual_sq": summarize_tensor(residual_sq_tensor),
        "test_diagonal_proxy_var": summarize_tensor(diag_var_tensor),
        "max_abs_logit": float(max_abs_logit),
        "max_abs_gate_logit": float(max_abs_gate_logit),
        "max_abs_residual": float(max_abs_residual),
        "max_abs_centered_magnitude": float(max_abs_centered_magnitude),
    }

    ties = {
        "full_classifier_near_tie_fraction": float(full_tie_count / max(test_examples, 1)),
        "sign_only_classifier_near_tie_fraction": float(gate_tie_count / max(test_examples, 1)),
        "tie_tolerance": float(tie_tol),
    }

    return {
        "num_classes": int(num_classes),
        "width": int(width),
        "test_examples": int(test_examples),
        "positive_vote_bias": positive_vote_bias,
        "residual_scaling": residual_scaling,
        "finite_second_moments": finite_second_moments,
        "ties": ties,
    }


def flatten_summary_row(payload: dict[str, Any]) -> dict[str, Any]:
    pvb = payload["positive_vote_bias"]
    rs = payload["residual_scaling"]
    rho_hat = rs["rho_hat_from_standardized_residuals"]
    fsm = payload["finite_second_moments"]
    ties = payload["ties"]
    return {
        "depth": int(payload["depth"]),
        "width": int(payload["width"]),
        "train_examples_used": int(payload["train_examples_used"]),
        "test_examples_used": int(payload["test_examples_used"]),
        "vote_pairwise_positive_fraction": float(pvb["pairwise_positive_fraction"]),
        "vote_all_competitors_positive_fraction": float(pvb["example_all_competitors_positive_fraction"]),
        "vote_sign_only_matches_full_fraction": float(pvb["sign_only_matches_full_fraction"]),
        "vote_min_bias_median": float(pvb["min_vote_bias"]["median"]),
        "vote_min_bias_p10": float(pvb["min_vote_bias"]["p10"]),
        "vote_min_bias_mean": float(pvb["min_vote_bias"]["mean"]),
        "rho_hat_mean_abs_offdiag_corr": float(rho_hat["mean_abs_offdiag_corr"]),
        "rho_hat_median_abs_offdiag_corr": float(rho_hat["median_abs_offdiag_corr"]),
        "rho_hat_max_abs_offdiag_corr": float(rho_hat["max_abs_offdiag_corr"]),
        "rho_hat_n_examples_used": int(rho_hat["n_examples_used"]),
        "rho_hat_n_units_used": int(rho_hat["n_units_used"]),
        "residual_sq_over_diag_median": float(rs["residual_sq_over_diagonal_proxy"]["median"]),
        "residual_sq_over_diag_p90": float(rs["residual_sq_over_diagonal_proxy"]["p90"]),
        "residual_sq_over_diag_mean": float(rs["residual_sq_over_diagonal_proxy"]["mean"]),
        "finite_all_train_gauge_values": bool(fsm["all_train_gauge_values_finite"]),
        "finite_train_nonfinite_magnitude_count": int(fsm["train_nonfinite_magnitude_count"]),
        "finite_test_nonfinite_residual_count": int(fsm["test_nonfinite_residual_count"]),
        "finite_test_nonfinite_diag_var_count": int(fsm["test_nonfinite_diag_var_count"]),
        "finite_test_nonfinite_logit_count": int(fsm["test_nonfinite_logit_count"]),
        "finite_test_nonfinite_magnitude_count": int(fsm["test_nonfinite_magnitude_count"]),
        "finite_train_magnitude_sq_mean": float(fsm["train_magnitude_sq_mean"]),
        "finite_test_residual_sq_mean": float(fsm["test_residual_sq"]["mean"]),
        "finite_test_residual_sq_p95": float(fsm["test_residual_sq"]["p95"]),
        "finite_test_diag_var_mean": float(fsm["test_diagonal_proxy_var"]["mean"]),
        "full_near_tie_fraction": float(ties["full_classifier_near_tie_fraction"]),
        "sign_only_near_tie_fraction": float(ties["sign_only_classifier_near_tie_fraction"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check the three empirical gate-domination theorem conditions over the "
            "SVHN SiLU checkpoint sweep: positive vote bias, residual scaling, and finite second moments."
        )
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--depths", type=int, nargs="*", default=None)
    parser.add_argument("--widths", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--corr-sample-examples", type=int, default=4096)
    parser.add_argument("--corr-max-units", type=int, default=256)
    parser.add_argument("--rho-threshold", type=float, default=0.1)
    parser.add_argument("--sigma-floor", type=float, default=1.0e-8)
    parser.add_argument("--tie-tol", type=float, default=1.0e-8)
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
        depths=args.depths,
        widths=args.widths,
        limit=int(args.limit),
    )
    if not targets:
        raise ValueError(f"No checkpoints found in {checkpoint_dir}")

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
    pass_counts = {
        "positive_vote_bias_all_positive": 0,
        "rho_hat_below_threshold": 0,
        "finite_second_moments": 0,
    }

    for index, target in enumerate(targets, start=1):
        depth = int(target["depth"])
        width = int(target["width"])
        checkpoint_path = Path(target["checkpoint_path"])
        tag = f"[{index}/{len(targets)} d={depth:02d} w={width:04d}]"
        output_path = per_model_dir / f"d{depth:02d}_w{width:04d}.theorem_assumptions.json"

        if output_path.exists() and not args.overwrite:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            row = flatten_summary_row(payload)
            summary_rows.append(row)
            pass_counts["positive_vote_bias_all_positive"] += int(
                row["vote_all_competitors_positive_fraction"] >= 0.999999
            )
            rho_value = float(row["rho_hat_mean_abs_offdiag_corr"])
            pass_counts["rho_hat_below_threshold"] += int(math.isfinite(rho_value) and rho_value <= float(args.rho_threshold))
            pass_counts["finite_second_moments"] += int(
                bool(row["finite_all_train_gauge_values"])
                and int(row["finite_test_nonfinite_residual_count"]) == 0
                and int(row["finite_test_nonfinite_diag_var_count"]) == 0
                and int(row["finite_test_nonfinite_logit_count"]) == 0
                and int(row["finite_test_nonfinite_magnitude_count"]) == 0
            )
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

        log(f"{tag} Building train-side sign-conditional gauge")
        train_stats = accumulate_train_gauge_statistics(model, train_loader, device)

        log(f"{tag} Evaluating positive vote bias, residual scaling, and finiteness")
        diagnostics = evaluate_theorem_assumptions(
            model,
            test_loader,
            device,
            train_stats=train_stats,
            corr_sample_examples=int(args.corr_sample_examples),
            corr_max_units=int(args.corr_max_units),
            corr_seed=int(args.subset_seed) + depth * 100_000 + width,
            sigma_floor=float(args.sigma_floor),
            tie_tol=float(args.tie_tol),
        )

        payload = {
            "depth": depth,
            "width": width,
            "checkpoint_path": str(checkpoint_path),
            "train_examples_used": int(len(train_dataset)),
            "test_examples_used": int(len(test_dataset)),
            "positive_vote_bias": diagnostics["positive_vote_bias"],
            "residual_scaling": diagnostics["residual_scaling"],
            "finite_second_moments": diagnostics["finite_second_moments"],
            "ties": diagnostics["ties"],
            "metadata": metadata,
            "runtime": {
                "device": str(device),
                "batch_size": int(args.batch_size),
                "num_workers": int(args.num_workers),
                "train_limit": int(args.train_limit),
                "test_limit": int(args.test_limit),
                "subset_seed": int(args.subset_seed),
                "corr_sample_examples": int(args.corr_sample_examples),
                "corr_max_units": int(args.corr_max_units),
                "rho_threshold": float(args.rho_threshold),
                "sigma_floor": float(args.sigma_floor),
                "tie_tol": float(args.tie_tol),
            },
            "created_at": timestamp(),
            "elapsed_sec": float(time.time() - start_time),
        }
        atomic_write_json(output_path, payload)

        row = flatten_summary_row(payload)
        summary_rows.append(row)
        pass_counts["positive_vote_bias_all_positive"] += int(
            row["vote_all_competitors_positive_fraction"] >= 0.999999
        )
        rho_value = float(row["rho_hat_mean_abs_offdiag_corr"])
        pass_counts["rho_hat_below_threshold"] += int(math.isfinite(rho_value) and rho_value <= float(args.rho_threshold))
        pass_counts["finite_second_moments"] += int(
            bool(row["finite_all_train_gauge_values"])
            and int(row["finite_test_nonfinite_residual_count"]) == 0
            and int(row["finite_test_nonfinite_diag_var_count"]) == 0
            and int(row["finite_test_nonfinite_logit_count"]) == 0
            and int(row["finite_test_nonfinite_magnitude_count"]) == 0
        )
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
        "rho_threshold": float(args.rho_threshold),
        "rows": summary_rows,
        "pass_counts": pass_counts,
        "num_models": int(len(summary_rows)),
    }
    atomic_write_json(summary_json_path, summary_payload)
    write_csv(summary_csv_path, summary_rows)
    log(f"Wrote summary JSON to {summary_json_path}")
    log(f"Wrote summary CSV to {summary_csv_path}")


if __name__ == "__main__":
    main()
