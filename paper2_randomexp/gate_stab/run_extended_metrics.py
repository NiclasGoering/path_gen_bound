import argparse
import csv
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from run import (
    FFNN,
    atomic_write_json,
    count_distinct_sign_codes,
    get_dataloaders,
    get_dataset_config,
    sign_knn_accuracy,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = THIS_DIR / "config.yaml"
DEFAULT_RESULTS_JSON = THIS_DIR / "outputs_silusvhn2" / "results.json"
DEFAULT_CHECKPOINT_DIR = THIS_DIR / "outputs_silusvhn2" / "model_checkpoints"
DEFAULT_MAX_WIDTH = 1024
DEFAULT_TOP_EIG_MAX_WIDTH = 2048
DEFAULT_TOP_EIG_ITERS = 20
DEFAULT_THRESHOLDS = (0.01, 0.1, 0.5, 1.0)
ACTIVE_ENTROPY_THRESHOLD = 0.01
CHECKPOINT_RE = re.compile(r"^d(?P<depth>\d+)_w(?P<width>\d+)\.pt$")


def timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(message: str) -> None:
    print(f"{timestamp()} {message}", flush=True)


def is_sign_preserving_activation(name: str) -> bool:
    return str(name).lower() in {"silu", "gelu", "tanh"}


def parse_checkpoint_name(path: Path) -> tuple[int, int]:
    match = CHECKPOINT_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unsupported checkpoint name: {path}")
    return int(match.group("depth")), int(match.group("width"))


def load_results_lookup(results_json: Path | None) -> dict[tuple[int, int], dict[str, object]]:
    if results_json is None or not results_json.exists():
        return {}
    with open(results_json) as f:
        rows = json.load(f)
    lookup: dict[tuple[int, int], dict[str, object]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        depth = row.get("depth")
        width = row.get("width")
        if depth is None or width is None:
            continue
        lookup[(int(depth), int(width))] = row
    return lookup


def select_targets(
    checkpoint_dir: Path,
    results_lookup: dict[tuple[int, int], dict[str, object]],
    *,
    max_width: int,
    limit: int | None,
) -> list[dict[str, object]]:
    targets: list[dict[str, object]] = []
    for checkpoint_path in sorted(checkpoint_dir.glob("d*_w*.pt")):
        depth, width = parse_checkpoint_name(checkpoint_path)
        if width > max_width:
            continue
        row = results_lookup.get((depth, width), {})
        targets.append(
            {
                "depth": depth,
                "width": width,
                "checkpoint_path": checkpoint_path.resolve(),
                "result_row": row,
            }
        )
    if limit is not None:
        targets = targets[: max(int(limit), 0)]
    return targets


def build_model_from_checkpoint(checkpoint_path: Path, cfg: dict[str, object], device: torch.device) -> tuple[FFNN, dict[str, object]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"{checkpoint_path} is not a supported gate_stab checkpoint")

    dataset_name = str(checkpoint.get("dataset", cfg["dataset"])).lower()
    activation = str(checkpoint.get("activation", cfg["activation"])).lower()
    dataset_cfg = get_dataset_config(dataset_name)

    model = FFNN(
        depth=int(checkpoint["depth"]),
        width=int(checkpoint["width"]),
        activation=activation,
        input_dim=int(checkpoint.get("input_dim", dataset_cfg["input_dim"])),
        num_classes=int(checkpoint.get("num_classes", dataset_cfg["num_classes"])),
        parameterization=str(checkpoint.get("parameterization", cfg.get("parameterization", "standard"))).lower(),
        mup_reference_width=int(checkpoint.get("mup_reference_width", cfg.get("mup_reference_width", 128))),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    metadata = {
        "dataset": dataset_name,
        "activation": activation,
        "num_classes": int(checkpoint.get("num_classes", dataset_cfg["num_classes"])),
        "input_dim": int(checkpoint.get("input_dim", dataset_cfg["input_dim"])),
        "seed": checkpoint.get("seed"),
        "parameterization": checkpoint.get("parameterization", cfg.get("parameterization", "standard")),
    }
    return model, metadata


def forward_last_hidden(model: FFNN, inputs: torch.Tensor, activation_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = inputs.view(inputs.size(0), -1)
    last_z = None
    for layer in model.hidden_layers:
        last_z = layer(hidden)
        hidden = model.activation(last_z)
    if last_z is None:
        raise ValueError("Model has no hidden layers; expected at least one")
    logits = model.output_layer(hidden)
    if is_sign_preserving_activation(activation_name):
        sign_source = last_z
    else:
        sign_source = hidden
    return logits, last_z, sign_source


def tensor_percentile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return float("nan")
    return float(torch.quantile(values.to(torch.float32), torch.tensor(q, dtype=torch.float32)).item())


def compute_hamming_geometry_from_class_means(m_by_class: torch.Tensor) -> dict[str, object]:
    if m_by_class.ndim != 2:
        raise ValueError("Expected class means tensor with shape (num_classes_used, d)")
    if m_by_class.size(0) == 0:
        return {
            "within_class_hamming": float("nan"),
            "between_class_hamming": float("nan"),
            "delta_h": float("nan"),
            "per_pair": {},
        }
    if m_by_class.size(1) == 0:
        return {
            "within_class_hamming": 0.0,
            "between_class_hamming": 0.0,
            "delta_h": 0.0,
            "per_pair": {},
        }

    within = 0.5 * (1.0 - m_by_class.square().mean(dim=1))
    within_mean = float(within.mean().item())

    per_pair: dict[str, float] = {}
    pair_values: list[float] = []
    for left in range(m_by_class.size(0)):
        for right in range(left + 1, m_by_class.size(0)):
            value = 0.5 * (1.0 - float((m_by_class[left] * m_by_class[right]).mean().item()))
            per_pair[f"{left}_{right}"] = value
            pair_values.append(value)
    between_mean = float(np.mean(np.asarray(pair_values, dtype=np.float64))) if pair_values else float("nan")
    delta_h = float(between_mean - within_mean) if math.isfinite(between_mean) else float("nan")
    return {
        "within_class_hamming": within_mean,
        "between_class_hamming": between_mean,
        "delta_h": delta_h,
        "per_pair": per_pair,
    }


def compute_code_distribution_stats(signs: torch.Tensor) -> dict[str, float]:
    if signs.ndim != 2:
        raise ValueError("Expected sign matrix with shape (n, d)")
    if signs.size(0) == 0:
        return {
            "distinct_codes": 0,
            "effective_codebook_size": float("nan"),
        }
    if signs.size(1) == 0:
        return {
            "distinct_codes": 1,
            "effective_codebook_size": 1.0,
        }

    packed = np.packbits((signs.numpy() > 0).astype(np.uint8), axis=1)
    _, counts = np.unique(packed, axis=0, return_counts=True)
    probs = counts.astype(np.float64) / float(counts.sum())
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))
    return {
        "distinct_codes": int(counts.size),
        "effective_codebook_size": float(np.exp(entropy)),
    }


def compute_mean_within_class_bit_correlation(
    signs: torch.Tensor,
    labels: torch.Tensor,
    active_mask: torch.Tensor,
    *,
    num_classes: int,
) -> dict[str, object]:
    if signs.ndim != 2:
        raise ValueError("Expected sign matrix with shape (n, d)")
    active_indices = active_mask.nonzero(as_tuple=True)[0]
    if active_indices.numel() < 2:
        return {
            "mean_within_class_bit_correlation": 0.0,
            "per_class_mean_abs_correlation": {},
        }

    active_signs = signs.index_select(1, active_indices).to(torch.float32)
    per_class: dict[str, float] = {}
    values: list[float] = []
    for class_index in range(num_classes):
        class_mask = labels == class_index
        class_count = int(class_mask.sum().item())
        if class_count < 2:
            continue
        x = active_signs[class_mask]
        centered = x - x.mean(dim=0, keepdim=True)
        std = centered.square().mean(dim=0).sqrt()
        valid_dims = std > 1e-6
        if int(valid_dims.sum().item()) < 2:
            per_class[str(class_index)] = 0.0
            values.append(0.0)
            continue
        z = centered[:, valid_dims] / std[valid_dims].unsqueeze(0)
        corr = (z.transpose(0, 1) @ z) / float(z.size(0))
        offdiag = ~torch.eye(corr.size(0), dtype=torch.bool)
        mean_abs = float(corr[offdiag].abs().mean().item()) if offdiag.any() else 0.0
        per_class[str(class_index)] = mean_abs
        values.append(mean_abs)
    return {
        "mean_within_class_bit_correlation": float(np.mean(np.asarray(values, dtype=np.float64))) if values else 0.0,
        "per_class_mean_abs_correlation": per_class,
    }


@torch.no_grad()
def compute_extended_metrics(
    model: FFNN,
    train_loader,
    test_loader,
    device: torch.device,
    *,
    activation: str,
    num_classes: int,
    thresholds: tuple[float, ...],
    top_eig_max_width: int,
    top_eig_iters: int,
    hessian_batch_size: int,
    class_sign_bias_npz_path: Path,
) -> dict[str, object]:
    width = int(model.width)
    sign_sum_by_class = torch.zeros(num_classes, width, dtype=torch.float64)
    class_counts = torch.zeros(num_classes, dtype=torch.long)
    train_examples = 0
    train_sign_rows: list[torch.Tensor] = []
    train_label_rows: list[torch.Tensor] = []

    for inputs, labels in train_loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        _, _, sign_source = forward_last_hidden(model, inputs, activation)
        signs = torch.sign(sign_source)
        signs[signs == 0] = 1.0
        signs_cpu = signs.to(dtype=torch.float32).cpu()
        labels_cpu = labels.cpu()
        sign_sum_by_class.index_add_(0, labels_cpu, signs_cpu.to(torch.float64))
        class_counts += torch.bincount(labels_cpu, minlength=num_classes)
        train_examples += int(labels_cpu.numel())
        train_sign_rows.append(signs.to(torch.int8).cpu())
        train_label_rows.append(labels_cpu)

    valid_classes = (class_counts > 0)
    valid_class_indices = valid_classes.nonzero(as_tuple=True)[0]
    if not valid_classes.any():
        raise ValueError("No class counts collected from training loader")

    train_signs = torch.cat(train_sign_rows, dim=0)
    train_labels = torch.cat(train_label_rows, dim=0)
    class_counts_f = class_counts.to(torch.float64).clamp_min(1.0).unsqueeze(1)
    m_by_class = sign_sum_by_class / class_counts_f
    m_matrix = m_by_class.transpose(0, 1).contiguous()
    valid_m = m_by_class[valid_classes]
    class_mean_deviation = valid_m - valid_m.mean(dim=0, keepdim=True)
    fro_sq = float(class_mean_deviation.square().sum().item())

    pair_values: dict[str, float] = {}
    pair_distances: list[float] = []
    valid_label_list = valid_class_indices.tolist()
    for left in range(valid_m.size(0)):
        for right in range(left + 1, valid_m.size(0)):
            class_a = int(valid_label_list[left])
            class_b = int(valid_label_list[right])
            distance = 0.5 * (1.0 - float((valid_m[left] * valid_m[right]).mean().item()))
            pair_values[f"{class_a}_{class_b}"] = distance
            pair_distances.append(distance)
    pair_array = np.asarray(pair_distances, dtype=np.float64)
    between_class_hamming = {
        "num_class_pairs": int(pair_array.size),
        "mean": float(pair_array.mean()) if pair_array.size else float("nan"),
        "median": float(np.median(pair_array)) if pair_array.size else float("nan"),
        "per_pair": pair_values,
    }
    full_hamming_geometry = compute_hamming_geometry_from_class_means(valid_m.to(torch.float32))

    per_bit_var_c = valid_m.var(dim=0, correction=0).to(torch.float32)
    per_bit_w = (1.0 - valid_m.square()).mean(dim=0).to(torch.float32)
    b_sign = float(per_bit_var_c.sum().item())
    w_sign = float(per_bit_w.sum().item())
    fisher_sign = {
        "B_sign": b_sign,
        "W_sign": w_sign,
        "F_sign": float(b_sign / (w_sign + 1e-12)),
        "per_bit_var_c_stats": {
            "mean": float(per_bit_var_c.mean().item()),
            "median": float(per_bit_var_c.median().item()),
            "max": float(per_bit_var_c.max().item()),
            "p90": tensor_percentile(per_bit_var_c, 0.9),
        },
        "class_mean_deviation_fro_sq": fro_sq,
    }

    thresholds_list = [float(tau) for tau in thresholds]
    total_test_examples = 0
    total_test_pairs = 0
    total_trace = 0.0
    frac_below_counts = {tau: 0 for tau in thresholds_list}
    stable_above_counts = {tau: torch.zeros(width, dtype=torch.long) for tau in thresholds_list}
    abs_z_rows: list[torch.Tensor] = []
    phi_rows: list[torch.Tensor] = []
    prob_rows: list[torch.Tensor] = []
    test_sign_rows: list[torch.Tensor] = []
    test_label_rows: list[torch.Tensor] = []

    for inputs, labels in test_loader:
        inputs = inputs.to(device, non_blocking=True)
        logits, last_z, sign_source = forward_last_hidden(model, inputs, activation)
        probs = torch.softmax(logits, dim=1)
        h = model.activation(last_z)
        phi = torch.cat(
            [
                h,
                torch.ones(h.size(0), 1, dtype=h.dtype, device=h.device),
            ],
            dim=1,
        )
        abs_z = last_z.abs()

        phi_norm_sq = phi.square().sum(dim=1)
        trace_weights = (probs * (1.0 - probs)).sum(dim=1)
        total_trace += float((trace_weights * phi_norm_sq).sum().item())

        abs_z_cpu = abs_z.to(torch.float32).cpu()
        abs_z_rows.append(abs_z_cpu)
        phi_rows.append(phi.to(torch.float32).cpu())
        prob_rows.append(probs.to(torch.float32).cpu())
        test_signs = torch.sign(sign_source)
        test_signs[test_signs == 0] = 1.0
        test_sign_rows.append(test_signs.to(torch.int8).cpu())
        test_label_rows.append(labels.cpu())
        batch_examples = int(abs_z_cpu.size(0))
        total_test_examples += batch_examples
        total_test_pairs += int(abs_z_cpu.numel())
        for tau in thresholds_list:
            below_mask = abs_z_cpu < tau
            frac_below_counts[tau] += int(below_mask.sum().item())
            stable_above_counts[tau] += (abs_z_cpu > tau).sum(dim=0)

    abs_z_all = torch.cat(abs_z_rows, dim=0)
    per_neuron_median_abs = abs_z_all.median(dim=0).values
    sign_stability = {
        "per_neuron_median_abs_preactivation_summary": {
            "median": float(per_neuron_median_abs.median().item()),
            "mean": float(per_neuron_median_abs.mean().item()),
            "p10": tensor_percentile(per_neuron_median_abs, 0.1),
            "p90": tensor_percentile(per_neuron_median_abs, 0.9),
        }
    }
    for tau in thresholds_list:
        tau_key = tau_to_key(tau)
        sign_stability[f"frac_below_tau_{tau_key}"] = float(frac_below_counts[tau] / max(total_test_pairs, 1))

    stability_weighted = {}
    for tau in thresholds_list:
        tau_key = tau_to_key(tau)
        stable_prob = stable_above_counts[tau].to(torch.float32) / max(total_test_examples, 1)
        stability_weighted[f"G_sign_{tau_key}"] = float((per_bit_var_c * stable_prob).sum().item())

    test_signs = torch.cat(test_sign_rows, dim=0)
    test_labels = torch.cat(test_label_rows, dim=0)
    phi_all = torch.cat(phi_rows, dim=0).to(device=device, non_blocking=(device.type == "cuda"))
    probs_all = torch.cat(prob_rows, dim=0).to(device=device, non_blocking=(device.type == "cuda"))
    hessian_trace = float(total_trace / max(total_test_examples, 1))
    if width <= int(top_eig_max_width):
        top_eig = power_iteration_hessian_top_eigenvalue(
            phi_all,
            probs_all,
            num_iters=top_eig_iters,
            batch_size=hessian_batch_size,
        )
    else:
        top_eig = None
    hessian_last_layer = {
        "trace": hessian_trace,
        "top_eigenvalue": top_eig,
    }

    sign_mean = train_signs.to(torch.float32).mean(dim=0)
    p_plus = ((sign_mean + 1.0) * 0.5).clamp(1e-12, 1.0 - 1e-12)
    sign_entropy = -(p_plus * p_plus.log() + (1.0 - p_plus) * (1.0 - p_plus).log())
    active_mask = sign_entropy > float(ACTIVE_ENTROPY_THRESHOLD)
    active_indices = active_mask.nonzero(as_tuple=True)[0]
    num_active_bits = int(active_mask.sum().item())
    num_frozen_bits = int(width - num_active_bits)
    active_bits = {
        "entropy_threshold": float(ACTIVE_ENTROPY_THRESHOLD),
        "num_active_bits": num_active_bits,
        "num_frozen_bits": num_frozen_bits,
        "active_fraction": float(num_active_bits / max(width, 1)),
        "mean_bit_entropy": float(sign_entropy.mean().item()),
        "median_bit_entropy": float(sign_entropy.median().item()),
        "p10_bit_entropy": tensor_percentile(sign_entropy, 0.1),
        "p90_bit_entropy": tensor_percentile(sign_entropy, 0.9),
        "active_bit_indices": [int(index) for index in active_indices.tolist()],
    }

    train_active = train_signs.index_select(1, active_indices) if num_active_bits > 0 else train_signs[:, :0]
    test_active = test_signs.index_select(1, active_indices) if num_active_bits > 0 else test_signs[:, :0]
    active_valid_m = valid_m[:, active_mask] if num_active_bits > 0 else valid_m[:, :0]
    active_hamming = compute_hamming_geometry_from_class_means(active_valid_m.to(torch.float32))
    active_sign_knn_accuracy = float(
        sign_knn_accuracy(
            train_active,
            train_labels,
            test_active,
            test_labels,
            k=5,
            device=device,
            batch_size=256,
        )
    )
    active_per_bit_var = active_valid_m.var(dim=0, correction=0).to(torch.float32) if num_active_bits > 0 else torch.zeros(0, dtype=torch.float32)
    active_fisher_sign = {
        "B_sign_active": float(active_per_bit_var.sum().item()) if num_active_bits > 0 else 0.0,
        "mean_per_bit_var_active": float(active_per_bit_var.mean().item()) if num_active_bits > 0 else 0.0,
        "median_per_bit_var_active": float(active_per_bit_var.median().item()) if num_active_bits > 0 else 0.0,
    }
    full_codebook_stats = compute_code_distribution_stats(train_signs)
    active_codebook_stats = compute_code_distribution_stats(train_active)
    codebook_stats = {
        "distinct_codes_full": int(full_codebook_stats["distinct_codes"]),
        "distinct_codes_active": int(active_codebook_stats["distinct_codes"]),
        "effective_codebook_size_full": float(full_codebook_stats["effective_codebook_size"]),
        "effective_codebook_size_active": float(active_codebook_stats["effective_codebook_size"]),
        "distinct_codes_full_count_distinct_sign_codes": int(count_distinct_sign_codes(train_signs)),
        "distinct_codes_active_count_distinct_sign_codes": int(count_distinct_sign_codes(train_active)) if num_active_bits > 0 else 1,
    }
    redundancy = compute_mean_within_class_bit_correlation(
        train_signs,
        train_labels,
        active_mask,
        num_classes=num_classes,
    )

    class_sign_bias_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        class_sign_bias_npz_path,
        m=m_matrix.numpy().astype(np.float32, copy=False),
        class_counts=class_counts.numpy().astype(np.int64, copy=False),
        classes=valid_class_indices.numpy().astype(np.int64, copy=False),
    )

    return {
        "between_class_hamming": between_class_hamming,
        "full_hamming_geometry": full_hamming_geometry,
        "fisher_sign": fisher_sign,
        "hessian_last_layer": hessian_last_layer,
        "sign_stability": sign_stability,
        "stability_weighted_separation": stability_weighted,
        "active_bits": active_bits,
        "active_hamming_geometry": {
            **active_hamming,
            "sign_knn_accuracy_active": active_sign_knn_accuracy,
        },
        "active_fisher_sign": active_fisher_sign,
        "codebook_stats": codebook_stats,
        "redundancy": redundancy,
        "class_sign_bias_matrix_path": str(class_sign_bias_npz_path.resolve()),
        "metadata": {
            "num_classes": int(num_classes),
            "num_train_examples": int(train_examples),
            "num_test_examples": int(total_test_examples),
            "sign_code_dim": int(width),
            "thresholds": thresholds_list,
        },
    }


def tau_to_key(tau: float) -> str:
    text = f"{tau:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "")


def hessian_matvec(
    phi: torch.Tensor,
    probs: torch.Tensor,
    vector: torch.Tensor,
    *,
    batch_size: int,
) -> torch.Tensor:
    num_examples = phi.size(0)
    output = torch.zeros_like(vector)
    for start in range(0, num_examples, batch_size):
        end = min(start + batch_size, num_examples)
        phi_batch = phi[start:end]
        probs_batch = probs[start:end]
        scores = phi_batch @ vector.transpose(0, 1)
        centered = scores - (scores * probs_batch).sum(dim=1, keepdim=True)
        coeff = probs_batch * centered
        output += coeff.transpose(0, 1) @ phi_batch
    return output / max(num_examples, 1)


def power_iteration_hessian_top_eigenvalue(
    phi: torch.Tensor,
    probs: torch.Tensor,
    *,
    num_iters: int,
    batch_size: int,
) -> float:
    num_classes = probs.size(1)
    feature_dim = phi.size(1)
    vector = torch.randn(num_classes, feature_dim, device=phi.device, dtype=phi.dtype)
    vector = vector / (vector.norm() + 1e-12)
    for _ in range(max(int(num_iters), 1)):
        hv = hessian_matvec(phi, probs, vector, batch_size=batch_size)
        norm = hv.norm()
        if float(norm.item()) <= 1e-12:
            return 0.0
        vector = hv / norm
    hv = hessian_matvec(phi, probs, vector, batch_size=batch_size)
    return float((vector * hv).sum().item())


def extract_selected_existing_metrics(row: dict[str, object]) -> dict[str, object]:
    selected = {}
    for key in (
        "train_acc",
        "test_acc",
        "sign_knn_test_acc",
        "prototype_test_acc",
        "gamma_code",
        "gamma_code_normalised",
        "z_code_median",
        "n_distinct_codes",
        "delta_inter",
        "r_intra",
    ):
        if key in row:
            selected[key] = row[key]
    return selected


def flatten_metrics_for_summary(payload: dict[str, object]) -> dict[str, object]:
    summary = {
        "depth": payload["depth"],
        "width": payload["width"],
        "checkpoint_path": payload["checkpoint_path"],
        "class_sign_bias_matrix_path": payload["extended_metrics"]["class_sign_bias_matrix_path"],
    }
    existing = payload.get("existing_metrics", {})
    summary.update(existing)

    between = payload["extended_metrics"]["between_class_hamming"]
    full_hamming = payload["extended_metrics"]["full_hamming_geometry"]
    fisher = payload["extended_metrics"]["fisher_sign"]
    fisher_stats = fisher["per_bit_var_c_stats"]
    hessian = payload["extended_metrics"]["hessian_last_layer"]
    stability = payload["extended_metrics"]["sign_stability"]
    weighted = payload["extended_metrics"]["stability_weighted_separation"]
    active_bits = payload["extended_metrics"]["active_bits"]
    active_hamming = payload["extended_metrics"]["active_hamming_geometry"]
    active_fisher = payload["extended_metrics"]["active_fisher_sign"]
    codebook_stats = payload["extended_metrics"]["codebook_stats"]
    redundancy = payload["extended_metrics"]["redundancy"]

    summary["between_class_hamming_mean"] = between["mean"]
    summary["between_class_hamming_median"] = between["median"]
    summary["between_class_hamming_num_pairs"] = between["num_class_pairs"]
    summary["within_class_hamming_mean"] = full_hamming["within_class_hamming"]
    summary["delta_h"] = full_hamming["delta_h"]
    summary["fisher_B_sign"] = fisher["B_sign"]
    summary["fisher_W_sign"] = fisher["W_sign"]
    summary["fisher_F_sign"] = fisher["F_sign"]
    summary["fisher_per_bit_var_mean"] = fisher_stats["mean"]
    summary["fisher_per_bit_var_median"] = fisher_stats["median"]
    summary["fisher_per_bit_var_max"] = fisher_stats["max"]
    summary["fisher_per_bit_var_p90"] = fisher_stats["p90"]
    summary["class_mean_deviation_fro_sq"] = fisher["class_mean_deviation_fro_sq"]
    summary["hessian_trace"] = hessian["trace"]
    summary["hessian_top_eigenvalue"] = hessian["top_eigenvalue"]

    neuron_stats = stability["per_neuron_median_abs_preactivation_summary"]
    summary["sign_stability_neuron_median"] = neuron_stats["median"]
    summary["sign_stability_neuron_mean"] = neuron_stats["mean"]
    summary["sign_stability_neuron_p10"] = neuron_stats["p10"]
    summary["sign_stability_neuron_p90"] = neuron_stats["p90"]
    for key, value in stability.items():
        if key.startswith("frac_below_tau_"):
            summary[f"sign_stability_{key}"] = value
    summary.update(weighted)
    summary["num_active_bits"] = active_bits["num_active_bits"]
    summary["num_frozen_bits"] = active_bits["num_frozen_bits"]
    summary["active_fraction"] = active_bits["active_fraction"]
    summary["mean_bit_entropy"] = active_bits["mean_bit_entropy"]
    summary["median_bit_entropy"] = active_bits["median_bit_entropy"]
    summary["active_within_class_hamming"] = active_hamming["within_class_hamming"]
    summary["active_between_class_hamming"] = active_hamming["between_class_hamming"]
    summary["active_delta_h"] = active_hamming["delta_h"]
    summary["active_sign_knn_accuracy"] = active_hamming["sign_knn_accuracy_active"]
    summary["active_fisher_B_sign"] = active_fisher["B_sign_active"]
    summary["active_fisher_per_bit_var_mean"] = active_fisher["mean_per_bit_var_active"]
    summary["active_fisher_per_bit_var_median"] = active_fisher["median_per_bit_var_active"]
    summary["distinct_codes_full"] = codebook_stats["distinct_codes_full"]
    summary["distinct_codes_active"] = codebook_stats["distinct_codes_active"]
    summary["effective_codebook_size_full"] = codebook_stats["effective_codebook_size_full"]
    summary["effective_codebook_size_active"] = codebook_stats["effective_codebook_size_active"]
    summary["mean_within_class_bit_correlation"] = redundancy["mean_within_class_bit_correlation"]
    return summary


def payload_has_active_metrics(payload: dict[str, object]) -> bool:
    extended = payload.get("extended_metrics", {})
    if not isinstance(extended, dict):
        return False
    required = {
        "active_bits",
        "active_hamming_geometry",
        "active_fisher_sign",
        "codebook_stats",
        "redundancy",
    }
    return required.issubset(set(extended.keys()))


def write_summary_csv(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_scalar_column(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def build_summary_payload(
    rows: list[dict[str, object]],
    *,
    source_checkpoint_dir: Path,
    results_json: Path | None,
    dataset: str,
    activation: str,
    device: str,
    max_width: int,
) -> dict[str, object]:
    scalar_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float)) and key not in {"depth", "width"}
        }
    )
    global_summary = {
        key: summarize_scalar_column(
            [
                float(row[key])
                for row in rows
                if row.get(key) is not None and not isinstance(row.get(key), bool)
                and math.isfinite(float(row[key]))
            ]
        )
        for key in scalar_keys
        if any(
            row.get(key) is not None
            and not isinstance(row.get(key), bool)
            and math.isfinite(float(row[key]))
            for row in rows
        )
    }

    by_width: dict[str, dict[str, float]] = {}
    for width in sorted({int(row["width"]) for row in rows}):
        width_rows = [row for row in rows if int(row["width"]) == width]
        stats: dict[str, float] = {}
        for key in scalar_keys:
            values = [
                float(row[key])
                for row in width_rows
                if row.get(key) is not None
                and not isinstance(row.get(key), bool)
                and math.isfinite(float(row[key]))
            ]
            if values:
                stats[key] = float(np.mean(np.asarray(values, dtype=np.float64)))
        by_width[str(width)] = stats

    by_depth: dict[str, dict[str, float]] = {}
    for depth in sorted({int(row["depth"]) for row in rows}):
        depth_rows = [row for row in rows if int(row["depth"]) == depth]
        stats = {}
        for key in scalar_keys:
            values = [
                float(row[key])
                for row in depth_rows
                if row.get(key) is not None
                and not isinstance(row.get(key), bool)
                and math.isfinite(float(row[key]))
            ]
            if values:
                stats[key] = float(np.mean(np.asarray(values, dtype=np.float64)))
        by_depth[str(depth)] = stats

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": {
            "checkpoint_dir": str(source_checkpoint_dir.resolve()),
            "results_json": None if results_json is None else str(results_json.resolve()),
            "dataset": dataset,
            "activation": activation,
            "device": device,
            "max_width_inclusive": int(max_width),
            "num_models": int(len(rows)),
        },
        "rows": rows,
        "aggregates": {
            "global": global_summary,
            "by_width_mean": by_width,
            "by_depth_mean": by_depth,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute extended sign-geometry metrics for saved gate_stab checkpoints.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--top-eig-max-width", type=int, default=DEFAULT_TOP_EIG_MAX_WIDTH)
    parser.add_argument("--top-eig-iters", type=int, default=DEFAULT_TOP_EIG_ITERS)
    parser.add_argument("--hessian-batch-size", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg["dataset"] = str(cfg.get("dataset", "svhn")).lower()
    cfg["activation"] = str(cfg.get("activation", "silu")).lower()
    dataset_cfg = get_dataset_config(cfg["dataset"])
    cfg.setdefault("num_classes", dataset_cfg["num_classes"])
    cfg.setdefault("input_dim", dataset_cfg["input_dim"])

    checkpoint_dir = args.checkpoint_dir.resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    results_json = args.results_json.resolve() if args.results_json is not None else None
    results_lookup = load_results_lookup(results_json)
    targets = select_targets(
        checkpoint_dir,
        results_lookup,
        max_width=int(args.max_width),
        limit=args.limit,
    )
    if not targets:
        raise ValueError(f"No checkpoints found in {checkpoint_dir} with width <= {args.max_width}")

    if args.output_dir is None:
        output_root = checkpoint_dir.parent / f"extended_metrics_wle_{int(args.max_width):04d}"
    else:
        output_root = args.output_dir.resolve()
    per_model_dir = output_root / "per_model_json"
    class_bias_dir = output_root / "class_sign_bias_npz"
    summary_json_path = output_root / "summary.json"
    summary_csv_path = output_root / "summary.csv"

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device {args.device}, but CUDA is not available in this environment."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    log(f"Selected {len(targets)} checkpoints from {checkpoint_dir}")
    log(f"Saving outputs to {output_root}")
    log(f"Using device {requested_device}")

    first_model, first_meta = build_model_from_checkpoint(
        Path(targets[0]["checkpoint_path"]),
        cfg,
        requested_device,
    )
    del first_model
    dataset_name = str(first_meta["dataset"]).lower()
    activation_name = str(first_meta["activation"]).lower()
    num_classes = int(first_meta["num_classes"])
    batch_size = int(args.batch_size or cfg.get("batch_size", 256))
    num_workers = int(args.num_workers if args.num_workers is not None else cfg.get("num_workers", 2))

    _, test_loader, train_eval_loader = get_dataloaders(
        dataset_name,
        batch_size,
        cfg.get("train_subset"),
        cfg.get("test_subset"),
        num_workers,
    )

    summary_rows: list[dict[str, object]] = []
    for index, target in enumerate(targets, start=1):
        depth = int(target["depth"])
        width = int(target["width"])
        checkpoint_path = Path(target["checkpoint_path"])
        tag = f"[{index}/{len(targets)} d={depth:02d} w={width:04d}]"
        per_model_json_path = per_model_dir / f"d{depth:02d}_w{width:04d}.extended_metrics.json"
        class_sign_bias_npz_path = class_bias_dir / f"d{depth:02d}_w{width:04d}.class_sign_bias.npz"

        if per_model_json_path.exists() and class_sign_bias_npz_path.exists() and not args.overwrite:
            with open(per_model_json_path) as f:
                payload = json.load(f)
            if payload_has_active_metrics(payload):
                log(f"{tag} Reusing existing outputs")
                summary_rows.append(flatten_metrics_for_summary(payload))
                continue
            log(f"{tag} Recomputing because existing output is missing active-code metrics")

        log(f"{tag} Loading checkpoint")
        start_time = time.time()
        model, metadata = build_model_from_checkpoint(checkpoint_path, cfg, requested_device)
        if str(metadata["dataset"]).lower() != dataset_name:
            raise ValueError(
                f"Mixed datasets are not supported in one run: saw {metadata['dataset']} and {dataset_name}"
            )
        if str(metadata["activation"]).lower() != activation_name:
            raise ValueError(
                f"Mixed activations are not supported in one run: saw {metadata['activation']} and {activation_name}"
            )

        extended_metrics = compute_extended_metrics(
            model,
            train_eval_loader,
            test_loader,
            requested_device,
            activation=activation_name,
            num_classes=num_classes,
            thresholds=DEFAULT_THRESHOLDS,
            top_eig_max_width=int(args.top_eig_max_width),
            top_eig_iters=int(args.top_eig_iters),
            hessian_batch_size=int(args.hessian_batch_size),
            class_sign_bias_npz_path=class_sign_bias_npz_path,
        )
        payload = {
            "depth": depth,
            "width": width,
            "checkpoint_path": str(checkpoint_path.resolve()),
            "metadata": metadata,
            "existing_metrics": extract_selected_existing_metrics(dict(target.get("result_row", {}))),
            "extended_metrics": extended_metrics,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": float(time.time() - start_time),
        }
        atomic_write_json(per_model_json_path, payload)
        summary_rows.append(flatten_metrics_for_summary(payload))
        log(f"{tag} Saved {per_model_json_path.name} in {payload['elapsed_sec']:.1f}s")

        del model
        if requested_device.type == "cuda":
            torch.cuda.empty_cache()

    summary_rows = sorted(summary_rows, key=lambda row: (int(row["depth"]), int(row["width"])))
    summary_payload = build_summary_payload(
        summary_rows,
        source_checkpoint_dir=checkpoint_dir,
        results_json=results_json,
        dataset=dataset_name,
        activation=activation_name,
        device=str(requested_device),
        max_width=int(args.max_width),
    )
    atomic_write_json(summary_json_path, summary_payload)
    write_summary_csv(summary_rows, summary_csv_path)
    log(f"Wrote summary JSON to {summary_json_path}")
    log(f"Wrote summary CSV to {summary_csv_path}")


if __name__ == "__main__":
    main()
