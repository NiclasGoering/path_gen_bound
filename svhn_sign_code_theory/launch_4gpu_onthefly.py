from __future__ import annotations

import argparse
import copy
import itertools
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEFAULT_ANALYSIS_SUBSET,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_EXTRACT_BATCH_SIZE,
    DEFAULT_HESSIAN_SUBSET,
    DEFAULT_JACOBIAN_SAMPLES,
    DEFAULT_KNN_SUBSET,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    DEPTHS,
    FFNN,
    INPUT_DIM,
    RESULTS_DIR,
    WIDTHS,
    analysis_subset_index_path,
    apply_last_layer_ablation,
    chernoff_information_vectorized,
    checkpoint_path,
    clear_cuda,
    compute_gate_domination_stats,
    compute_layerwise_cvm,
    compute_mutual_information,
    compute_naive_bayes_statistics,
    compute_participation_ratio,
    compute_positive_activation_means,
    config_key,
    create_adam_optimizer,
    ensure_dirs,
    evaluate_linear_readout_accuracy,
    evaluate_model,
    extract_sign_codes_and_magnitudes,
    fit_origin_line,
    get_dataset_labels,
    get_device,
    get_layer_slices,
    get_or_create_stratified_subset_indices,
    get_selected_configs,
    get_svhn_datasets,
    get_svhn_loaders,
    last_layer_hessian_top_eigenvalue,
    last_layer_hessian_trace,
    logistic_regression_cv_accuracy,
    magnitude_replacement_accuracy,
    maybe_compile_model,
    naive_bayes_nll,
    naive_bayes_predict,
    nearest_neighbor_statistics,
    perturb_last_layer_accuracy,
    route_jacobian_operator_norm,
    route_jacobian_operator_norm_torch,
    save_json,
    set_seed,
    should_subsample_train_codes,
    stratified_split_indices,
    train_epoch,
    validate_codes,
    weighted_hamming_knn_predict,
)


REPRESENTATIVE_CONFIGS = {(6, 1024), (12, 2048), (2, 256), (8, 512)}
ABLATION_KS = [0, 50, 100, 200, 500, 1000, 2000]
PERTURB_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
DEFAULT_STAGES = ["training", "exp1", "exp2", "exp3", "exp4", "exp5", "exp5_ablation", "exp5_perturbation"]
SHARD_DIR = RESULTS_DIR / "onthefly_shards"
LOG_DIR = RESULTS_DIR / "onthefly_logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-GPU on-the-fly SVHN sign-code pipeline.")
    parser.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU ids.")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs per config.")
    parser.add_argument("--python", default=sys.executable, help="Python executable for worker launches.")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Keep best checkpoints after per-config analysis.")
    parser.add_argument(
        "--logreg-train-cap",
        type=int,
        default=5000,
        help="Cap the logistic-regression train set with a stratified subset. Use 0 to disable.",
    )
    parser.add_argument("--logreg-cv-folds", type=int, default=3, help="Cross-validation folds for logistic regression.")
    parser.add_argument("--logreg-max-iter", type=int, default=300, help="Maximum iterations for logistic regression.")
    parser.add_argument("--skip-logreg", action="store_true", help="Skip the logistic-regression decoder in exp1.")
    parser.add_argument("--skip-summarize", action="store_true", help="Do not run summarize.py after merging shards.")
    parser.add_argument("--dry-run", action="store_true", help="Print the worker plan without executing.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--configs", default="", help=argparse.SUPPRESS)
    return parser.parse_args()


def parse_config_csv(text: str) -> list[tuple[int, int]]:
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    configs: list[tuple[int, int]] = []
    for token in tokens:
        depth_str, width_str = token.split("x", maxsplit=1)
        configs.append((int(depth_str), int(width_str)))
    return configs


def format_config_csv(configs: list[tuple[int, int]]) -> str:
    return ",".join(f"{depth}x{width}" for depth, width in configs)


def estimate_config_cost(depth: int, width: int, epochs: int) -> int:
    hidden_cost = INPUT_DIM * width + max(depth - 1, 0) * width * width + width * 10
    return int(hidden_cost * epochs)


def shard_configs(configs: list[tuple[int, int]], num_shards: int, epochs: int) -> list[list[tuple[int, int]]]:
    shards: list[list[tuple[int, int]]] = [[] for _ in range(num_shards)]
    loads = [0 for _ in range(num_shards)]
    for depth, width in sorted(configs, key=lambda item: estimate_config_cost(*item, epochs), reverse=True):
        shard_idx = min(range(num_shards), key=lambda idx: loads[idx])
        shards[shard_idx].append((depth, width))
        loads[shard_idx] += estimate_config_cost(depth, width, epochs)
    for shard in shards:
        shard.sort()
    return shards


def build_loader(dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    num_workers = min(8, os.cpu_count() or 1)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    return DataLoader(dataset, **kwargs)


def maybe_subsample(features: np.ndarray, logits: np.ndarray, labels: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if features.shape[0] <= max_n:
        return features, logits, labels
    idx = np.linspace(0, features.shape[0] - 1, max_n, dtype=np.int64)
    return features[idx], logits[idx], labels[idx]


def maybe_knn_subset(sign_codes: np.ndarray, labels: np.ndarray, subset_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sign_codes.shape[0] <= subset_size:
        indices = np.arange(sign_codes.shape[0], dtype=np.int64)
        return sign_codes, labels, indices
    indices = get_or_create_stratified_subset_indices(
        labels,
        subset_size=subset_size,
        path=RESULTS_DIR / f"knn_subset_{subset_size}_n{labels.shape[0]}.npy",
        seed=DEFAULT_SEED,
    )
    return sign_codes[indices], labels[indices], indices


def maybe_logreg_subset(sign_codes: np.ndarray, labels: np.ndarray, subset_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if subset_size <= 0 or sign_codes.shape[0] <= subset_size:
        indices = np.arange(sign_codes.shape[0], dtype=np.int64)
        return sign_codes, labels, indices
    indices = get_or_create_stratified_subset_indices(
        labels,
        subset_size=subset_size,
        path=RESULTS_DIR / f"logreg_subset_{subset_size}_n{labels.shape[0]}.npy",
        seed=DEFAULT_SEED,
    )
    return sign_codes[indices], labels[indices], indices


def best_decoder_acc(*values: Any) -> float:
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return float(max(finite)) if finite else float("nan")


def shard_path(stage: str, key: str) -> Path:
    return SHARD_DIR / stage / f"{key}.json"


def save_shard(stage: str, key: str, payload: dict[str, Any]) -> None:
    save_json(shard_path(stage, key), payload)


def load_all_shards(stage: str) -> dict[str, Any]:
    path = SHARD_DIR / stage
    merged: dict[str, Any] = {}
    if not path.exists():
        return merged
    for file_path in sorted(path.glob("*.json")):
        merged[file_path.stem] = json_load(file_path)
    return merged


def json_load(path: Path) -> dict[str, Any]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def bundle_to_codes(bundle, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "sign_codes": bundle.sign_codes,
        "magnitudes": bundle.magnitudes,
        "last_layer_signs": bundle.last_layer_signs,
        "last_layer_magnitudes": bundle.last_layer_magnitudes,
        "last_hidden": bundle.last_hidden,
        "labels": bundle.labels,
        "logits": bundle.logits,
        "layer_dims": bundle.layer_dims,
        "metadata": metadata,
    }


def train_single_config(
    depth: int,
    width: int,
    epochs: int,
    device: torch.device,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> tuple[FFNN, dict[str, Any]]:
    model = FFNN(depth=depth, width=width).to(device)
    train_model = maybe_compile_model(model)
    optimizer = create_adam_optimizer(model, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(train_model, train_loader, optimizer, criterion, device)
        test_acc = evaluate_model(train_model, test_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_acc": float(train_acc),
                "test_acc": float(test_acc),
            }
        )
        print(
            f"[onthefly-train] {config_key(depth, width)} epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}",
            flush=True,
        )
        if test_acc >= best_acc:
            best_acc = float(test_acc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError(f"Training produced no checkpoint for {config_key(depth, width)}")
    model.load_state_dict(best_state)
    training_record = {
        "depth": depth,
        "width": width,
        "best_test_acc": best_acc,
        "best_epoch": best_epoch,
        "final_train_acc": history[-1]["train_acc"],
        "final_test_acc": history[-1]["test_acc"],
        "history": history,
        "checkpoint": str(checkpoint_path(depth, width).relative_to(SCRIPT_DIR)),
    }
    return model, training_record


def analyze_exp1(
    train_codes: dict[str, Any],
    test_codes: dict[str, Any],
    model_acc: float,
    depth: int,
    width: int,
    *,
    skip_logreg: bool,
    logreg_train_cap: int,
    logreg_cv_folds: int,
    logreg_max_iter: int,
) -> dict[str, Any]:
    train_full = train_codes["sign_codes"]
    train_last = train_codes["last_layer_signs"]
    train_labels = train_codes["labels"]
    test_full = test_codes["sign_codes"]
    test_last = test_codes["last_layer_signs"]
    test_labels = test_codes["labels"]

    train_knn_full, train_knn_labels, knn_indices = maybe_knn_subset(train_full, train_labels, DEFAULT_KNN_SUBSET)
    train_knn_last = train_last[knn_indices]

    gate_knn_full_pred = weighted_hamming_knn_predict(train_knn_full, train_knn_labels, test_full, k=15)
    gate_knn_last_pred = weighted_hamming_knn_predict(train_knn_last, train_knn_labels, test_last, k=15)
    gate_knn_full_acc = float(np.mean(gate_knn_full_pred == test_labels))
    gate_knn_last_acc = float(np.mean(gate_knn_last_pred == test_labels))

    nb_probs, nb_log_priors = compute_naive_bayes_statistics(train_full, train_labels)
    nb_pred = naive_bayes_predict(test_full, nb_probs, nb_log_priors)
    naive_bayes_acc = float(np.mean(nb_pred == test_labels))

    if skip_logreg:
        print(f"[onthefly-exp1] {config_key(depth, width)} skipping logistic-regression CV", flush=True)
        logreg_acc = None
        best_c = None
        logreg_train_size = 0
    else:
        logreg_train, logreg_labels, logreg_indices = maybe_logreg_subset(train_full, train_labels, logreg_train_cap)
        logreg_train_size = int(logreg_indices.shape[0])
        print(
            f"[onthefly-exp1] {config_key(depth, width)} running logistic-regression CV "
            f"(train={logreg_train_size}, folds={logreg_cv_folds}, max_iter={logreg_max_iter})",
            flush=True,
        )
        logreg_acc, best_c = logistic_regression_cv_accuracy(
            logreg_train,
            logreg_labels,
            test_full,
            test_labels,
            n_splits=logreg_cv_folds,
            max_iter=logreg_max_iter,
        )

    mi_bits = compute_mutual_information(train_full, train_labels)
    mi_knn_pred = weighted_hamming_knn_predict(
        train_knn_full,
        train_knn_labels,
        test_full,
        k=15,
        weights=mi_bits.astype(np.float32),
    )
    mi_weighted_knn_acc = float(np.mean(mi_knn_pred == test_labels))

    return {
        "depth": depth,
        "width": width,
        "model_acc": model_acc,
        "gate_knn_full_acc": gate_knn_full_acc,
        "gate_knn_last_acc": gate_knn_last_acc,
        "naive_bayes_acc": naive_bayes_acc,
        "logreg_acc": logreg_acc,
        "logreg_best_c": best_c,
        "mi_weighted_knn_acc": mi_weighted_knn_acc,
        "knn_train_size": int(knn_indices.shape[0]),
        "logreg_train_size": logreg_train_size,
    }


def analyze_exp2(train_codes: dict[str, Any], training_record: dict[str, Any], exp1_record: dict[str, Any], depth: int, width: int) -> dict[str, Any]:
    sign_codes = train_codes["sign_codes"]
    labels = train_codes["labels"]
    layer_dims = train_codes["layer_dims"]

    mi_bits = compute_mutual_information(sign_codes, labels)
    s_add = float(mi_bits.sum())
    pr = float(compute_participation_ratio(mi_bits))

    nb_probs, _ = compute_naive_bayes_statistics(sign_codes, labels)
    class_pair_sums = []
    for cls_a, cls_b in itertools.combinations(range(10), 2):
        cvec = chernoff_information_vectorized(nb_probs[cls_a], nb_probs[cls_b])
        class_pair_sums.append(float(cvec.sum()))
    min_chernoff = float(np.min(class_pair_sums)) if class_pair_sums else float("nan")
    mean_chernoff = float(np.mean(class_pair_sums)) if class_pair_sums else float("nan")

    fit_idx, val_idx = stratified_split_indices(labels, val_fraction=0.2)
    fit_codes = sign_codes[fit_idx]
    fit_labels = labels[fit_idx]
    val_codes = sign_codes[val_idx]
    val_labels = labels[val_idx]

    fit_probs, fit_log_priors = compute_naive_bayes_statistics(fit_codes, fit_labels)
    held_out_nll = float(naive_bayes_nll(val_codes, val_labels, fit_probs, fit_log_priors))

    layerwise_nlls = []
    cumulative_slices = get_layer_slices(layer_dims)
    for layer_idx in range(depth):
        sl = slice(0, cumulative_slices[layer_idx].stop)
        part_probs, part_log_priors = compute_naive_bayes_statistics(fit_codes[:, sl], fit_labels)
        layerwise_nlls.append(float(naive_bayes_nll(val_codes[:, sl], val_labels, part_probs, part_log_priors)))

    return {
        "depth": depth,
        "width": width,
        "model_acc": float(training_record["best_test_acc"]),
        "weighted_decoder_acc": best_decoder_acc(
            exp1_record["naive_bayes_acc"],
            exp1_record["logreg_acc"],
            exp1_record["mi_weighted_knn_acc"],
        ),
        "S_add": s_add,
        "PR": pr,
        "mean_bit_mi": float(np.mean(mi_bits)) if mi_bits.size else 0.0,
        "min_chernoff": min_chernoff,
        "mean_chernoff": mean_chernoff,
        "held_out_nll": held_out_nll,
        "layerwise_nlls": layerwise_nlls,
    }


def analyze_exp3(
    model: FFNN,
    train_codes: dict[str, Any],
    device: torch.device,
    full_train_loader: DataLoader,
    test_loader: DataLoader,
    training_record: dict[str, Any],
    depth: int,
    width: int,
) -> dict[str, Any]:
    layerwise_cvm = compute_layerwise_cvm(train_codes["sign_codes"], train_codes["magnitudes"], train_codes["layer_dims"])
    last_layer_cvm = float(layerwise_cvm[-1])

    global_mean, layer_scalar_means, _ = compute_positive_activation_means(model, full_train_loader, device)
    full_replaced_acc = magnitude_replacement_accuracy(
        model,
        test_loader,
        device,
        replace_layers=set(range(depth)),
        replacement_values={idx: global_mean for idx in range(depth)},
    )
    model_acc = float(training_record["best_test_acc"])
    magnitude_drop_full = model_acc - full_replaced_acc

    propagated_per_layer_drops = []
    for layer_idx in range(depth):
        replaced_acc = magnitude_replacement_accuracy(
            model,
            test_loader,
            device,
            replace_layers={layer_idx},
            replacement_values={layer_idx: layer_scalar_means[layer_idx]},
        )
        propagated_per_layer_drops.append(model_acc - replaced_acc)

    gamma_min, epsilon_max, gate_dom_ratio = compute_gate_domination_stats(train_codes, model)
    return {
        "depth": depth,
        "width": width,
        "model_acc": model_acc,
        "per_layer_cvm": layerwise_cvm,
        "last_layer_cvm": last_layer_cvm,
        "magnitude_drop_full": magnitude_drop_full,
        "propagated_per_layer_drops": propagated_per_layer_drops,
        "per_layer_drops": propagated_per_layer_drops,
        "gamma_min": gamma_min,
        "epsilon_max": epsilon_max,
        "gate_dom_ratio": gate_dom_ratio,
    }


def analyze_exp4(
    model: FFNN,
    train_codes: dict[str, Any],
    test_codes: dict[str, Any],
    exp1_record: dict[str, Any],
    device: torch.device,
    depth: int,
    width: int,
) -> dict[str, Any]:
    train_sign_codes = train_codes["sign_codes"]
    train_labels = train_codes["labels"]
    if train_sign_codes.shape[0] > DEFAULT_KNN_SUBSET:
        subset_idx = get_or_create_stratified_subset_indices(
            train_labels,
            subset_size=DEFAULT_KNN_SUBSET,
            path=RESULTS_DIR / f"tightness_subset_{DEFAULT_KNN_SUBSET}_n{train_labels.shape[0]}.npy",
        )
        train_sign_codes = train_sign_codes[subset_idx]
        train_labels = train_labels[subset_idx]
        train_logits = train_codes["logits"][subset_idx]
    else:
        train_logits = train_codes["logits"]

    nn_stats = nearest_neighbor_statistics(
        train_sign_codes=train_sign_codes,
        train_labels=train_labels,
        test_sign_codes=test_codes["sign_codes"],
        test_labels=test_codes["labels"],
        train_logits=train_logits,
        test_logits=test_codes["logits"],
        output_weights=model.output_layer.weight.detach().cpu().numpy(),
        chunk_size=256 if device.type == "cuda" else 32,
    )

    model_acc = float(exp1_record["model_acc"])
    best_weighted = best_decoder_acc(
        exp1_record["naive_bayes_acc"],
        exp1_record["logreg_acc"],
        exp1_record["mi_weighted_knn_acc"],
    )
    jacobian_norms: list[float] = []
    if width != 2048:
        layer_slices = get_layer_slices(test_codes["layer_dims"])
        weight_cache = None
        if device.type == "cuda":
            weight_cache = [layer.weight.detach().to(device=device, dtype=torch.float32) for layer in model.hidden_layers]
        sample_count = min(DEFAULT_JACOBIAN_SAMPLES, test_codes["sign_codes"].shape[0])
        sample_idx = np.linspace(0, test_codes["sign_codes"].shape[0] - 1, sample_count, dtype=np.int64)
        for layer_idx in range(depth):
            norms = []
            for idx in sample_idx:
                sample_sign = test_codes["sign_codes"][idx]
                gates = [(sample_sign[layer_slice] > 0).astype(np.float32) for layer_slice in layer_slices]
                if device.type == "cuda":
                    norms.append(
                        route_jacobian_operator_norm_torch(
                            model,
                            gates,
                            start_layer=layer_idx,
                            device=device,
                            weights=weight_cache,
                            iters=5,
                        )
                    )
                else:
                    norms.append(route_jacobian_operator_norm(model, gates, start_layer=layer_idx, iters=5))
            jacobian_norms.append(float(np.mean(norms)))

    return {
        "depth": depth,
        "width": width,
        "median_eta": nn_stats["median_eta"],
        "mean_eta": nn_stats["mean_eta"],
        "mean_same_class_hamming": nn_stats["mean_same_class_hamming"],
        "mean_diff_class_hamming": nn_stats["mean_diff_class_hamming"],
        "model_knn_gap": model_acc - float(exp1_record["gate_knn_full_acc"]),
        "model_weighted_gap": model_acc - best_weighted,
        "per_layer_jacobian_norms": jacobian_norms,
    }


def analyze_exp5(
    model: FFNN,
    train_codes: dict[str, Any],
    test_codes: dict[str, Any],
    exp1_record: dict[str, Any],
    exp2_record: dict[str, Any],
    depth: int,
    width: int,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    features = train_codes["last_hidden"].astype(np.float64)
    logits = train_codes["logits"].astype(np.float64)
    labels = train_codes["labels"].astype(np.int64)
    features_sub, logits_sub, labels_sub = maybe_subsample(features, logits, labels, DEFAULT_HESSIAN_SUBSET)

    trace = last_layer_hessian_trace(features_sub, logits_sub)
    top_eig = last_layer_hessian_top_eigenvalue(features_sub, logits_sub, iters=15)
    weight = model.output_layer.weight.detach().cpu().numpy().astype(np.float64)
    bias = model.output_layer.bias.detach().cpu().numpy().astype(np.float64)

    exp5_record = {
        "depth": depth,
        "width": width,
        "hessian_trace": trace,
        "top_eigenvalue": top_eig,
        "mean_mi": float(exp2_record["mean_bit_mi"]),
        "participation_ratio": float(exp2_record["PR"]),
        "model_acc": float(exp1_record["model_acc"]),
        "best_decoder_acc": best_decoder_acc(
            exp1_record["naive_bayes_acc"],
            exp1_record["logreg_acc"],
            exp1_record["mi_weighted_knn_acc"],
        ),
        "output_weight_norm": float(np.linalg.norm(weight)),
    }

    if (depth, width) not in REPRESENTATIVE_CONFIGS:
        return exp5_record, None, None

    train_features = features
    train_logits = logits
    test_features = test_codes["last_hidden"].astype(np.float64)
    test_labels = test_codes["labels"].astype(np.int64)
    last_layer_mi = compute_mutual_information(train_codes["last_layer_signs"], train_codes["labels"])
    ranked_bits = np.argsort(last_layer_mi)[::-1]

    ablation_curve: list[dict[str, Any]] = []
    for k in ABLATION_KS:
        chosen = ranked_bits[: min(k, ranked_bits.shape[0])]
        ablated_train = apply_last_layer_ablation(train_features, chosen)
        ablated_test = apply_last_layer_ablation(test_features, chosen)
        ablated_logits = ablated_train @ weight.T + bias[None, :]
        ablation_curve.append(
            {
                "k": int(k),
                "test_accuracy": evaluate_linear_readout_accuracy(ablated_test, weight, bias, test_labels),
                "hessian_trace": last_layer_hessian_trace(ablated_train, ablated_logits),
            }
        )

    perturb_curve = perturb_last_layer_accuracy(
        features=train_features,
        labels=train_codes["labels"],
        weight=weight,
        bias=bias,
        sigmas=PERTURB_SIGMAS,
        trials=5,
    )
    return exp5_record, ablation_curve, perturb_curve


def worker_main(args: argparse.Namespace) -> None:
    ensure_dirs()
    set_seed(DEFAULT_SEED, deterministic=False)
    device = get_device()
    configs = parse_config_csv(args.configs)
    if not configs:
        raise ValueError("Worker received no configs.")

    print(f"[onthefly-worker] device={device} configs={', '.join(config_key(d, w) for d, w in configs)}", flush=True)
    train_set, test_set = get_svhn_datasets()
    train_labels = get_dataset_labels(train_set)
    analysis_indices = get_or_create_stratified_subset_indices(
        train_labels,
        subset_size=DEFAULT_ANALYSIS_SUBSET,
        path=analysis_subset_index_path(),
        seed=DEFAULT_SEED,
    )
    train_loader, test_loader = get_svhn_loaders(
        batch_size=DEFAULT_BATCH_SIZE,
        train_dataset=train_set,
        test_dataset=test_set,
        eval_batch_size=DEFAULT_EVAL_BATCH_SIZE,
    )
    extract_test_loader = build_loader(test_set, batch_size=DEFAULT_EXTRACT_BATCH_SIZE, shuffle=False)
    full_train_eval_loader = build_loader(train_set, batch_size=DEFAULT_BATCH_SIZE, shuffle=False)

    for depth, width in configs:
        key = config_key(depth, width)
        if all(shard_path(stage, key).exists() for stage in ["training", "exp1", "exp2", "exp3", "exp4", "exp5"]):
            print(f"[onthefly-worker] skipping {key}; shards already exist", flush=True)
            continue

        print(f"[onthefly-worker] starting {key}", flush=True)
        model, training_record = train_single_config(depth, width, args.epochs, device, train_loader, test_loader)
        save_shard("training", key, training_record)

        if args.keep_checkpoints:
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "depth": depth,
                    "width": width,
                    "best_test_acc": training_record["best_test_acc"],
                    "best_epoch": training_record["best_epoch"],
                    "history": training_record["history"],
                    "runtime": {
                        "torch_compile": False,
                        "eval_batch_size": DEFAULT_EVAL_BATCH_SIZE,
                        "mixed_precision": device.type == "cuda",
                    },
                },
                checkpoint_path(depth, width),
            )

        use_subset = should_subsample_train_codes(depth, width)
        train_dataset = Subset(train_set, analysis_indices.tolist()) if use_subset else train_set
        extract_train_loader = build_loader(train_dataset, batch_size=DEFAULT_EXTRACT_BATCH_SIZE, shuffle=False)

        train_bundle = extract_sign_codes_and_magnitudes(model, extract_train_loader, device)
        test_bundle = extract_sign_codes_and_magnitudes(model, extract_test_loader, device)
        train_codes = bundle_to_codes(
            train_bundle,
            {
                "depth": depth,
                "width": width,
                "train_split": "analysis_subset" if use_subset else "full_train",
                "train_num_samples": int(train_bundle.labels.shape[0]),
                "test_num_samples": int(test_bundle.labels.shape[0]),
                "analysis_subset_size": int(DEFAULT_ANALYSIS_SUBSET),
                "used_analysis_subset": bool(use_subset),
                "checkpoint_best_test_acc": float(training_record["best_test_acc"]),
            },
        )
        test_codes = bundle_to_codes(test_bundle, train_codes["metadata"])
        validate_codes(train_codes, depth, width, "train")
        validate_codes(test_codes, depth, width, "test")

        exp1_record = analyze_exp1(
            train_codes,
            test_codes,
            float(training_record["best_test_acc"]),
            depth,
            width,
            skip_logreg=args.skip_logreg,
            logreg_train_cap=args.logreg_train_cap,
            logreg_cv_folds=args.logreg_cv_folds,
            logreg_max_iter=args.logreg_max_iter,
        )
        save_shard("exp1", key, exp1_record)

        exp2_record = analyze_exp2(train_codes, training_record, exp1_record, depth, width)
        save_shard("exp2", key, exp2_record)

        exp3_record = analyze_exp3(model, train_codes, device, full_train_eval_loader, test_loader, training_record, depth, width)
        save_shard("exp3", key, exp3_record)

        exp4_record = analyze_exp4(model, train_codes, test_codes, exp1_record, device, depth, width)
        save_shard("exp4", key, exp4_record)

        exp5_record, ablation_curve, perturb_curve = analyze_exp5(model, train_codes, test_codes, exp1_record, exp2_record, depth, width)
        save_shard("exp5", key, exp5_record)
        if ablation_curve is not None:
            save_shard("exp5_ablation", key, {"curve": ablation_curve})
        if perturb_curve is not None:
            save_shard("exp5_perturbation", key, {"curve": perturb_curve})

        del model, train_bundle, test_bundle, train_codes, test_codes
        clear_cuda()
        print(f"[onthefly-worker] finished {key}", flush=True)


def merge_shards(args: argparse.Namespace) -> None:
    ensure_dirs()
    training = load_all_shards("training")
    training["meta"] = {
        "seed": DEFAULT_SEED,
        "optimizer": "Adam",
        "lr": DEFAULT_LR,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "batch_size": DEFAULT_BATCH_SIZE,
        "epochs": args.epochs,
        "scheduler": "CosineAnnealingLR",
        "mode": "onthefly_4gpu",
    }
    save_json(RESULTS_DIR / "training_results.json", training)

    exp1 = load_all_shards("exp1")
    exp1["meta"] = {
        "k": 15,
        "knn_train_cap": DEFAULT_KNN_SUBSET,
        "logreg_c_values": [0.01, 0.1, 1.0, 10.0],
        "logreg_train_cap": args.logreg_train_cap,
        "logreg_cv_folds": args.logreg_cv_folds,
        "logreg_max_iter": args.logreg_max_iter,
        "skip_logreg": bool(args.skip_logreg),
        "mode": "onthefly_4gpu",
    }
    save_json(RESULTS_DIR / "exp1_decoders.json", exp1)

    exp2 = load_all_shards("exp2")
    exp2["meta"] = {"chernoff_lambda_grid": 33, "holdout_fraction": 0.2, "mode": "onthefly_4gpu"}
    save_json(RESULTS_DIR / "exp2_evidence.json", exp2)

    exp3 = load_all_shards("exp3")
    exp3["meta"] = {
        "magnitude_replacement": "cached gates with absolute preactivation magnitudes",
        "full_drop_definition": "replace every hidden-layer magnitude by the global positive-activation mean while preserving cached gates",
        "per_layer_drop_mode": "propagated_fixed_gates",
        "per_layer_drop_definition": "replace one layer magnitude and propagate the intervention through later layers while keeping downstream gates fixed",
        "mode": "onthefly_4gpu",
    }
    save_json(RESULTS_DIR / "exp3_cvm.json", exp3)

    exp4 = load_all_shards("exp4")
    exp4["meta"] = {"knn_cap": DEFAULT_KNN_SUBSET, "jacobian_samples": DEFAULT_JACOBIAN_SAMPLES, "mode": "onthefly_4gpu"}
    save_json(RESULTS_DIR / "exp4_tightness.json", exp4)

    exp5 = load_all_shards("exp5")
    exp5["meta"] = {"hessian_subset": DEFAULT_HESSIAN_SUBSET, "mode": "onthefly_4gpu"}
    valid = [record for key, record in exp5.items() if key != "meta"]
    metric_names = ["hessian_trace", "top_eigenvalue", "mean_mi", "participation_ratio", "model_acc", "best_decoder_acc"]
    corr_table: dict[str, dict[str, dict[str, float]]] = {}
    if valid:
        from utils import correlation_pair

        for a, b in itertools.combinations(metric_names, 2):
            corr_table[f"{a}__vs__{b}"] = correlation_pair(
                [row[a] for row in valid],
                [row[b] for row in valid],
            )
    exp5["correlations"] = corr_table
    save_json(RESULTS_DIR / "exp5_flatness.json", exp5)

    ablations = {key: value["curve"] for key, value in load_all_shards("exp5_ablation").items()}
    ablations["meta"] = {"ks": ABLATION_KS, "note": "MI ranking uses last-layer sign bits for causal ablation", "mode": "onthefly_4gpu"}
    save_json(RESULTS_DIR / "exp5_ablation.json", ablations)

    perturb = {key: value["curve"] for key, value in load_all_shards("exp5_perturbation").items()}
    perturb["meta"] = {"sigmas": PERTURB_SIGMAS, "trials": 5, "mode": "onthefly_4gpu"}
    save_json(RESULTS_DIR / "exp5_perturbation.json", perturb)


def launch_workers(args: argparse.Namespace) -> None:
    ensure_dirs()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    configs = get_selected_configs()
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    if not gpus:
        raise ValueError("No GPUs provided.")
    shards = shard_configs(configs, len(gpus), args.epochs)

    print(f"[onthefly] gpus={gpus} epochs={args.epochs} configs={', '.join(config_key(d, w) for d, w in configs)}", flush=True)
    procs: list[tuple[subprocess.Popen[str], str, Path]] = []
    for gpu_id, shard in zip(gpus, shards, strict=True):
        if not shard:
            continue
        cmd = [
            args.python,
            "-u",
            str(SCRIPT_DIR / "launch_4gpu_onthefly.py"),
            "--worker",
            "--epochs",
            str(args.epochs),
            "--configs",
            format_config_csv(shard),
            "--logreg-train-cap",
            str(args.logreg_train_cap),
            "--logreg-cv-folds",
            str(args.logreg_cv_folds),
            "--logreg-max-iter",
            str(args.logreg_max_iter),
        ]
        if args.keep_checkpoints:
            cmd.append("--keep-checkpoints")
        if args.skip_logreg:
            cmd.append("--skip-logreg")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        log_path = LOG_DIR / f"worker_gpu{gpu_id}.log"
        print(f"[onthefly] gpu={gpu_id} configs={', '.join(config_key(d, w) for d, w in shard)} log={log_path.relative_to(SCRIPT_DIR)}", flush=True)
        if args.dry_run:
            continue
        log_handle = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR, env=env, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
        procs.append((proc, gpu_id, log_path))

    if args.dry_run:
        return

    failures: list[tuple[str, int, Path]] = []
    for proc, gpu_id, log_path in procs:
        code = proc.wait()
        if code != 0:
            failures.append((gpu_id, code, log_path))
    if failures:
        detail = "; ".join(f"gpu={gpu_id} code={code} log={log_path.relative_to(SCRIPT_DIR)}" for gpu_id, code, log_path in failures)
        raise RuntimeError(f"On-the-fly workers failed: {detail}")

    merge_shards(args)
    if not args.skip_summarize:
        subprocess.run([args.python, "-u", str(SCRIPT_DIR / "summarize.py")], cwd=SCRIPT_DIR, check=True)


def main() -> None:
    args = parse_args()
    if args.worker:
        worker_main(args)
    else:
        launch_workers(args)


if __name__ == "__main__":
    main()
