#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from compute_sign_nn_bounds_compare import (
    DEFAULT_DATA_ROOT,
    DEFAULT_NORMAL_CHECKPOINT,
    DEFAULT_REG10_CHECKPOINT,
    FFNN,
    SIGN_PRESERVING_ACTIVATIONS,
    build_loader,
    load_gate_stab_model,
    load_reg10_model,
    make_svhn_dataset,
    normalize_svhn_labels,
    sample_subset,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = THIS_DIR / "outputs" / "sign_label_purity_svhn_silu_w1024_d8.json"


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


def normalize_metric_k_values(raw_values: Any, *, default: list[int]) -> list[int]:
    values = raw_values if raw_values is not None else default
    if not isinstance(values, (list, tuple)):
        values = [values]
    normalized: list[int] = []
    seen: set[int] = set()
    for item in values:
        k = int(item)
        if k <= 0 or k in seen:
            continue
        normalized.append(k)
        seen.add(k)
    if not normalized:
        raise ValueError("Expected at least one positive k value")
    normalized.sort()
    return normalized


def majority_vote(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    ones = torch.ones_like(neighbor_labels, dtype=torch.int32)
    counts.scatter_add_(1, neighbor_labels, ones)
    return counts.argmax(dim=1)


def trapezoid_area_columns(*, x_values: list[int], y_columns: torch.Tensor) -> torch.Tensor:
    if y_columns.ndim != 2:
        raise ValueError("y_columns must have shape (n, m)")
    if y_columns.size(1) != len(x_values):
        raise ValueError("x_values length must match the second dimension of y_columns")
    if len(x_values) == 1:
        return y_columns[:, 0]
    x_tensor = torch.tensor(x_values, dtype=torch.float32)
    dx = x_tensor[1:] - x_tensor[:-1]
    avg_height = 0.5 * (y_columns[:, 1:] + y_columns[:, :-1])
    return (avg_height * dx.unsqueeze(0)).sum(dim=1)


def normalize_curve_auc(*, curve_auc: torch.Tensor, x_values: list[int]) -> torch.Tensor:
    if curve_auc.ndim != 1:
        raise ValueError("curve_auc must be a vector")
    if len(x_values) <= 1:
        return curve_auc
    x_range = float(x_values[-1] - x_values[0])
    if x_range <= 0.0:
        return curve_auc
    return curve_auc / x_range


def summarize_neighbor_label_purity_split(
    *,
    neighbor_labels: torch.Tensor,
    reference_labels: torch.Tensor,
    requested_k_values: list[int],
) -> dict[str, object]:
    if neighbor_labels.ndim != 2:
        raise ValueError("neighbor_labels must have shape (n, k)")
    if reference_labels.ndim != 1:
        raise ValueError("reference_labels must have shape (n,)")
    if neighbor_labels.size(0) != reference_labels.size(0):
        raise ValueError("neighbor_labels and reference_labels must have matching first dimension")

    same_label = (neighbor_labels == reference_labels.unsqueeze(1)).to(torch.float32)
    cumulative_matches = torch.cumsum(same_label, dim=1)
    effective_k_values: list[int] = []
    mean_by_k: dict[str, float] = {}
    p10_by_k: dict[str, float] = {}
    unique_effective_k_values: list[int] = []
    unique_curve_columns: list[torch.Tensor] = []

    for requested_k in requested_k_values:
        effective_k = max(1, min(int(requested_k), int(neighbor_labels.size(1))))
        effective_k_values.append(int(effective_k))
        purity_at_k = cumulative_matches[:, effective_k - 1] / float(effective_k)
        mean_by_k[f"k_{requested_k}"] = float(purity_at_k.mean().item())
        p10_by_k[f"k_{requested_k}"] = float(torch.quantile(purity_at_k, 0.1).item())
        if not unique_effective_k_values or effective_k != unique_effective_k_values[-1]:
            unique_effective_k_values.append(int(effective_k))
            unique_curve_columns.append(purity_at_k)

    purity_curve = torch.stack(unique_curve_columns, dim=1)
    curve_auc = trapezoid_area_columns(x_values=unique_effective_k_values, y_columns=purity_curve)
    curve_auc_normalized = normalize_curve_auc(curve_auc=curve_auc, x_values=unique_effective_k_values)
    return {
        "effective_k_values": effective_k_values,
        "mean_by_k": mean_by_k,
        "p10_by_k": p10_by_k,
        "curve_auc_mean": float(curve_auc.mean().item()),
        "curve_auc_p10": float(torch.quantile(curve_auc, 0.1).item()),
        "curve_auc_normalized_mean": float(curve_auc_normalized.mean().item()),
        "curve_auc_normalized_p10": float(torch.quantile(curve_auc_normalized, 0.1).item()),
    }


def summarize_neighbor_label_purity(
    *,
    test_neighbor_labels: torch.Tensor,
    test_reference_labels: torch.Tensor,
    train_loo_neighbor_labels: torch.Tensor,
    train_reference_labels: torch.Tensor,
    k_values: list[int],
) -> dict[str, object]:
    requested_k_values = normalize_metric_k_values(k_values, default=[1, 5, 15])
    test_summary = summarize_neighbor_label_purity_split(
        neighbor_labels=test_neighbor_labels.cpu(),
        reference_labels=test_reference_labels.to(torch.long).cpu(),
        requested_k_values=requested_k_values,
    )
    train_summary = summarize_neighbor_label_purity_split(
        neighbor_labels=train_loo_neighbor_labels.cpu(),
        reference_labels=train_reference_labels.to(torch.long).cpu(),
        requested_k_values=requested_k_values,
    )
    return {
        "requested_k_values": [int(value) for value in requested_k_values],
        "effective_k_values": {
            "test": list(test_summary["effective_k_values"]),
            "train_loo": list(train_summary["effective_k_values"]),
        },
        "test": dict(test_summary["mean_by_k"]),
        "train_loo": dict(train_summary["mean_by_k"]),
        "test_p10": dict(test_summary["p10_by_k"]),
        "train_loo_p10": dict(train_summary["p10_by_k"]),
        "test_curve_auc_mean": float(test_summary["curve_auc_mean"]),
        "train_loo_curve_auc_mean": float(train_summary["curve_auc_mean"]),
        "test_curve_auc_p10": float(test_summary["curve_auc_p10"]),
        "train_loo_curve_auc_p10": float(train_summary["curve_auc_p10"]),
        "test_curve_auc_normalized_mean": float(test_summary["curve_auc_normalized_mean"]),
        "train_loo_curve_auc_normalized_mean": float(train_summary["curve_auc_normalized_mean"]),
        "test_curve_auc_normalized_p10": float(test_summary["curve_auc_normalized_p10"]),
        "train_loo_curve_auc_normalized_p10": float(train_summary["curve_auc_normalized_p10"]),
    }


def knn_topk_neighbor_labels_sign(
    *,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    effective_k = max(1, min(int(k), int(train_features.size(0))))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    prefer_int8_matmul = (
        train_features.dtype == torch.int8
        and test_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and test_features.ndim == 2
        and train_features.size(1) == test_features.size(1)
        and train_features.size(1) % 16 == 0
    )
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []
    use_int8_matmul = bool(prefer_int8_matmul)

    for test_start in range(0, test_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, test_features.size(0))
        query = test_features[test_start:test_end].to(
            device=device,
            dtype=(torch.int8 if use_int8_matmul else compute_dtype),
            non_blocking=True,
        )
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(
                device=device,
                dtype=(torch.int8 if use_int8_matmul else compute_dtype),
                non_blocking=True,
            )
            if use_int8_matmul:
                try:
                    scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
                except RuntimeError:
                    use_int8_matmul = False
                    query = query.to(dtype=compute_dtype)
                    bank = bank.to(dtype=compute_dtype)
                    scores = (query @ bank.T).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)
            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)
        neighbor_labels.append(best_labels.cpu())

    return torch.cat(neighbor_labels, dim=0)


def scan_train_neighbors_loo_sign(
    *,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if train_features.size(0) <= 1:
        raise ValueError("LOO kNN requires at least two training examples")

    effective_k = max(1, min(int(k), int(train_features.size(0)) - 1))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    prefer_int8_matmul = (
        train_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and train_features.size(1) % 16 == 0
    )
    train_labels_device = train_labels.to(device=device, dtype=torch.long, non_blocking=True)
    neighbor_labels: list[torch.Tensor] = []
    nearest_same_scores: list[torch.Tensor] = []
    nearest_diff_scores: list[torch.Tensor] = []
    use_int8_matmul = bool(prefer_int8_matmul)

    for test_start in range(0, train_features.size(0), test_chunk_size):
        test_end = min(test_start + test_chunk_size, train_features.size(0))
        query = train_features[test_start:test_end].to(
            device=device,
            dtype=(torch.int8 if use_int8_matmul else compute_dtype),
            non_blocking=True,
        )
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)
        query_labels = train_labels_device[test_start:test_end]
        best_same_scores = torch.full((query.size(0),), -float("inf"), device=device)
        best_diff_scores = torch.full((query.size(0),), -float("inf"), device=device)

        for train_start in range(0, train_features.size(0), train_block_size):
            train_end = min(train_start + train_block_size, train_features.size(0))
            bank = train_features[train_start:train_end].to(
                device=device,
                dtype=(torch.int8 if use_int8_matmul else compute_dtype),
                non_blocking=True,
            )
            if use_int8_matmul:
                try:
                    scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
                except RuntimeError:
                    use_int8_matmul = False
                    query = query.to(dtype=compute_dtype)
                    bank = bank.to(dtype=compute_dtype)
                    scores = (query @ bank.T).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)

            overlap_start = max(test_start, train_start)
            overlap_end = min(test_end, train_end)
            if overlap_start < overlap_end:
                overlap_size = overlap_end - overlap_start
                row_indices = torch.arange(overlap_size, device=device) + (overlap_start - test_start)
                col_indices = torch.arange(overlap_size, device=device) + (overlap_start - train_start)
                scores[row_indices, col_indices] = -float("inf")

            candidate_labels = train_labels_device[train_start:train_end].unsqueeze(0).expand(query.size(0), -1)
            same_mask = candidate_labels == query_labels.unsqueeze(1)
            diff_mask = ~same_mask
            block_same_scores = scores.masked_fill(~same_mask, -float("inf")).max(dim=1).values
            block_diff_scores = scores.masked_fill(~diff_mask, -float("inf")).max(dim=1).values
            best_same_scores = torch.maximum(best_same_scores, block_same_scores)
            best_diff_scores = torch.maximum(best_diff_scores, block_diff_scores)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, candidate_labels], dim=1)
            topk_scores, topk_indices = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_indices)

        neighbor_labels.append(best_labels.cpu())
        nearest_same_scores.append(best_same_scores.cpu())
        nearest_diff_scores.append(best_diff_scores.cpu())

    return (
        torch.cat(neighbor_labels, dim=0),
        torch.cat(nearest_same_scores, dim=0),
        torch.cat(nearest_diff_scores, dim=0),
    )


@torch.inference_mode()
def extract_hidden_sign_layers(
    model: FFNN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor, float]:
    layer_outputs: list[list[torch.Tensor]] = []
    labels: list[torch.Tensor] = []
    correct = 0
    total = 0
    use_pre_activation = model.activation_name in SIGN_PRESERVING_ACTIVATIONS

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        norm_labels = normalize_svhn_labels(targets).cpu()
        hidden = inputs.view(inputs.size(0), -1)
        batch_layers: list[torch.Tensor] = []
        for layer in model.hidden_layers:
            pre = layer(hidden)
            hidden = model.activation(pre)
            sign_source = pre if use_pre_activation else hidden
            signs = torch.sign(sign_source)
            signs[signs == 0] = 1
            batch_layers.append(signs.to(torch.int8).cpu())

        logits = model.output_layer(hidden)
        preds = logits.argmax(dim=1).cpu()
        correct += int((preds == norm_labels).sum().item())
        total += int(norm_labels.numel())

        if not layer_outputs:
            layer_outputs = [[] for _ in batch_layers]
        for idx, signs in enumerate(batch_layers):
            layer_outputs[idx].append(signs)
        labels.append(norm_labels)

    return [torch.cat(chunks, dim=0) for chunks in layer_outputs], torch.cat(labels, dim=0), float(correct / max(total, 1))


def compute_label_purity_for_model(
    *,
    model_name: str,
    model: FFNN,
    metadata: dict[str, Any],
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    spans: list[int],
    purity_k_values: list[int],
    knn_test_chunk_size: int,
    knn_train_block_size: int,
    use_fp16_distance: bool,
    device: torch.device,
) -> dict[str, Any]:
    log(f"[{model_name}] extracting hidden sign layers")
    train_layers, train_labels, train_model_accuracy = extract_hidden_sign_layers(model, train_loader, device)
    test_layers, test_labels, test_model_accuracy = extract_hidden_sign_layers(model, test_loader, device)

    layer_names = [f"layer_{idx}" for idx in range(len(train_layers))]
    num_classes = int(train_labels.max().item()) + 1
    max_metric_k = max(purity_k_values)
    results: dict[str, Any] = {}

    for span in spans:
        if span <= 0 or span > len(train_layers):
            raise ValueError(f"Invalid span={span} for model with {len(train_layers)} hidden layers")

        log(f"[{model_name}] computing purity for last_{span}")
        train_sign_codes = torch.cat(train_layers[-span:], dim=1)
        test_sign_codes = torch.cat(test_layers[-span:], dim=1)
        train_features = train_sign_codes.to(torch.float32)
        test_features = test_sign_codes.to(torch.float32)

        test_neighbor_labels = knn_topk_neighbor_labels_sign(
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            k=max_metric_k,
            device=device,
            test_chunk_size=knn_test_chunk_size,
            train_block_size=knn_train_block_size,
            use_fp16_distance=use_fp16_distance,
        )
        loo_neighbor_labels, _, _ = scan_train_neighbors_loo_sign(
            train_features=train_features,
            train_labels=train_labels,
            k=max_metric_k,
            device=device,
            test_chunk_size=knn_test_chunk_size,
            train_block_size=knn_train_block_size,
            use_fp16_distance=use_fp16_distance,
        )

        effective_knn_k_test = max(1, min(max_metric_k, int(test_neighbor_labels.size(1))))
        effective_knn_k_train = max(1, min(max_metric_k, int(loo_neighbor_labels.size(1))))
        test_predictions = majority_vote(test_neighbor_labels[:, :effective_knn_k_test], num_classes=num_classes)
        loo_predictions = majority_vote(loo_neighbor_labels[:, :effective_knn_k_train], num_classes=num_classes)
        test_knn_accuracy = float((test_predictions == test_labels).to(torch.float32).mean().item())
        train_loo_accuracy = float((loo_predictions == train_labels).to(torch.float32).mean().item())

        label_purity_summary = summarize_neighbor_label_purity(
            test_neighbor_labels=test_neighbor_labels,
            test_reference_labels=test_labels,
            train_loo_neighbor_labels=loo_neighbor_labels,
            train_reference_labels=train_labels,
            k_values=purity_k_values,
        )

        results[f"last_{span}"] = {
            "layers": layer_names[-span:],
            "num_bits": int(train_sign_codes.size(1)),
            "test_knn_accuracy_at_max_requested_k": test_knn_accuracy,
            "train_loo_accuracy_at_max_requested_k": train_loo_accuracy,
            "label_purity": label_purity_summary,
        }

    return {
        "metadata": metadata,
        "model_accuracy": {
            "train": train_model_accuracy,
            "test": test_model_accuracy,
        },
        "spans": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute correlation_fig-style sign label purity summaries for reg10 vs normal SVHN SiLU FFNNs."
    )
    parser.add_argument("--reg10-checkpoint", default=str(DEFAULT_REG10_CHECKPOINT))
    parser.add_argument("--normal-checkpoint", default=str(DEFAULT_NORMAL_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--device", default="")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--knn-test-chunk-size", type=int, default=1024)
    parser.add_argument("--knn-train-block-size", type=int, default=8192)
    parser.add_argument("--use-fp16-distance", action="store_true", default=False)
    parser.add_argument("--purity-k-values", type=int, nargs="+", default=[1, 5, 15])
    parser.add_argument("--spans", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--normal-train-subset-size", type=int, default=0)
    parser.add_argument("--normal-train-subset-seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    reg10_checkpoint = Path(args.reg10_checkpoint).resolve()
    normal_checkpoint = Path(args.normal_checkpoint).resolve()
    output_path = Path(args.output).resolve()
    data_root = Path(args.data_root).resolve()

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

    purity_k_values = normalize_metric_k_values(args.purity_k_values, default=[1, 5, 15])
    spans = [int(span) for span in args.spans]

    log(f"device={device}")
    log(f"data_root={data_root}")

    reg10_model, reg10_meta = load_reg10_model(reg10_checkpoint, device)
    normal_model, normal_meta = load_gate_stab_model(
        normal_checkpoint,
        device,
        normal_train_subset_size=int(args.normal_train_subset_size),
        normal_train_subset_seed=int(args.normal_train_subset_seed),
    )

    train_full = make_svhn_dataset("train", data_root)
    test_full = make_svhn_dataset("test", data_root)

    reg10_train_ds = sample_subset(train_full, int(reg10_meta["train_subset_size"]), int(reg10_meta["train_subset_seed"]))
    if int(args.normal_train_subset_size) > 0:
        normal_train_ds = sample_subset(train_full, int(args.normal_train_subset_size), int(args.normal_train_subset_seed))
        normal_meta["train_selection_mode"] = "sample_subset"
        normal_meta["train_subset_size"] = int(args.normal_train_subset_size)
        normal_meta["train_subset_seed"] = int(args.normal_train_subset_seed)
    else:
        normal_train_ds = train_full

    reg10_train_loader = build_loader(reg10_train_ds, args.batch_size, args.num_workers)
    normal_train_loader = build_loader(normal_train_ds, args.batch_size, args.num_workers)
    test_loader = build_loader(test_full, args.batch_size, args.num_workers)

    reg10_result = compute_label_purity_for_model(
        model_name="reg10",
        model=reg10_model,
        metadata=reg10_meta,
        train_loader=reg10_train_loader,
        test_loader=test_loader,
        spans=spans,
        purity_k_values=purity_k_values,
        knn_test_chunk_size=int(args.knn_test_chunk_size),
        knn_train_block_size=int(args.knn_train_block_size),
        use_fp16_distance=bool(args.use_fp16_distance),
        device=device,
    )
    normal_result = compute_label_purity_for_model(
        model_name="normal",
        model=normal_model,
        metadata=normal_meta,
        train_loader=normal_train_loader,
        test_loader=test_loader,
        spans=spans,
        purity_k_values=purity_k_values,
        knn_test_chunk_size=int(args.knn_test_chunk_size),
        knn_train_block_size=int(args.knn_train_block_size),
        use_fp16_distance=bool(args.use_fp16_distance),
        device=device,
    )

    payload = {
        "created_at": timestamp(),
        "device": str(device),
        "data_root": str(data_root),
        "notes": [
            "Purity summaries match the correlation_fig label_purity definition on sign-kNN neighbor labels.",
            "For each requested k, purity(x) is the fraction of top-k neighbors whose label matches the reference label.",
            "Train purity uses leave-one-out neighbors on the training bank; test purity uses train-bank neighbors for test queries.",
            "The reg10 bank uses the exact correlation_fig seeded 50k SVHN subset from seed=0.",
            "The normal bank uses the full SVHN train set unless --normal-train-subset-size is provided.",
        ],
        "config": {
            "purity_k_values": purity_k_values,
            "spans": spans,
            "knn_test_chunk_size": int(args.knn_test_chunk_size),
            "knn_train_block_size": int(args.knn_train_block_size),
            "use_fp16_distance": bool(args.use_fp16_distance),
        },
        "models": {
            "reg10": reg10_result,
            "normal": normal_result,
        },
    }
    atomic_write_json(output_path, payload)
    log(f"wrote {output_path}")


if __name__ == "__main__":
    main()
