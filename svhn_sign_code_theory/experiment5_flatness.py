from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEFAULT_HESSIAN_SUBSET,
    DEPTHS,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    apply_last_layer_ablation,
    compute_mutual_information,
    config_key,
    configure_plotting,
    correlation_pair,
    draw_heatmap,
    ensure_dirs,
    evaluate_linear_readout_accuracy,
    get_selected_configs,
    last_layer_hessian_top_eigenvalue,
    last_layer_hessian_trace,
    load_codes,
    load_json,
    load_model_from_checkpoint,
    perturb_last_layer_accuracy,
    save_json,
    to_grid,
    validate_codes,
)


RESULTS_PATH = RESULTS_DIR / "exp5_flatness.json"
ABLATION_PATH = RESULTS_DIR / "exp5_ablation.json"
PERT_PATH = RESULTS_DIR / "exp5_perturbation.json"
EXP2_PATH = RESULTS_DIR / "exp2_evidence.json"
EXP1_PATH = RESULTS_DIR / "exp1_decoders.json"
REPRESENTATIVE_CONFIGS = [(6, 1024), (12, 2048), (2, 256), (8, 512)]
ABLATION_KS = [0, 50, 100, 200, 500, 1000, 2000]
PERTURB_SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]


def maybe_subsample(features: np.ndarray, logits: np.ndarray, labels: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if features.shape[0] <= max_n:
        return features, logits, labels
    idx = np.linspace(0, features.shape[0] - 1, max_n, dtype=np.int64)
    return features[idx], logits[idx], labels[idx]


def main() -> None:
    ensure_dirs()
    configure_plotting()
    selected_configs = get_selected_configs()
    print(f"[exp5] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    exp2 = load_json(EXP2_PATH, default={})
    exp1 = load_json(EXP1_PATH, default={})
    results: dict[str, object] = {"meta": {"hessian_subset": DEFAULT_HESSIAN_SUBSET}}
    ablation_results: dict[str, object] = {"meta": {"ks": ABLATION_KS, "note": "MI ranking uses last-layer sign bits for causal ablation"}}
    perturb_results: dict[str, object] = {"meta": {"sigmas": PERTURB_SIGMAS, "trials": 5}}

    summary_rows = []
    for depth, width in selected_configs:
            key = config_key(depth, width)
            try:
                train_codes = load_codes(depth, width, "train")
                validate_codes(train_codes, depth, width, "train")
                model, _ = load_model_from_checkpoint(depth, width, device=torch.device("cpu"))
            except FileNotFoundError:
                print(f"[exp5] missing prerequisites for {key}; skipping", flush=True)
                continue

            features = train_codes["last_hidden"].astype(np.float64)
            logits = train_codes["logits"].astype(np.float64)
            labels = train_codes["labels"].astype(np.int64)
            features_sub, logits_sub, labels_sub = maybe_subsample(features, logits, labels, DEFAULT_HESSIAN_SUBSET)

            trace = last_layer_hessian_trace(features_sub, logits_sub)
            top_eig = last_layer_hessian_top_eigenvalue(features_sub, logits_sub, iters=15)
            output_weight_norm = float(np.linalg.norm(model.output_layer.weight.detach().cpu().numpy()))

            exp2_record = exp2.get(key, {})
            results[key] = {
                "depth": depth,
                "width": width,
                "hessian_trace": trace,
                "top_eigenvalue": top_eig,
                "mean_mi": float(exp2_record.get("mean_bit_mi", float("nan"))),
                "participation_ratio": float(exp2_record.get("PR", float("nan"))),
                "model_acc": float(exp1.get(key, {}).get("model_acc", float("nan"))),
                "best_decoder_acc": max(
                    float(exp1.get(key, {}).get("naive_bayes_acc", float("nan"))),
                    float(exp1.get(key, {}).get("logreg_acc", float("nan"))),
                    float(exp1.get(key, {}).get("mi_weighted_knn_acc", float("nan"))),
                ),
                "output_weight_norm": output_weight_norm,
            }
            save_json(RESULTS_PATH, results)
            summary_rows.append(results[key])

    metric_names = ["hessian_trace", "top_eigenvalue", "mean_mi", "participation_ratio", "model_acc", "best_decoder_acc"]
    corr_table: dict[str, dict[str, dict[str, float]]] = {}
    for a, b in itertools.combinations(metric_names, 2):
        corr_table[f"{a}__vs__{b}"] = correlation_pair(
            [row[a] for row in summary_rows],
            [row[b] for row in summary_rows],
        )
    results = load_json(RESULTS_PATH, default={})
    results["correlations"] = corr_table
    save_json(RESULTS_PATH, results)

    for depth, width in REPRESENTATIVE_CONFIGS:
        key = config_key(depth, width)
        try:
            train_codes = load_codes(depth, width, "train")
            test_codes = load_codes(depth, width, "test")
            validate_codes(train_codes, depth, width, "train")
            validate_codes(test_codes, depth, width, "test")
            model, _ = load_model_from_checkpoint(depth, width, device=torch.device("cpu"))
        except FileNotFoundError:
            continue

        train_features = train_codes["last_hidden"].astype(np.float64)
        train_logits = train_codes["logits"].astype(np.float64)
        test_features = test_codes["last_hidden"].astype(np.float64)
        test_labels = test_codes["labels"].astype(np.int64)
        weight = model.output_layer.weight.detach().cpu().numpy().astype(np.float64)
        bias = model.output_layer.bias.detach().cpu().numpy().astype(np.float64)

        last_layer_mi = compute_mutual_information(train_codes["last_layer_signs"], train_codes["labels"])
        ranked_bits = np.argsort(last_layer_mi)[::-1]

        ablation_curve = []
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
        ablation_results[key] = ablation_curve
        save_json(ABLATION_PATH, ablation_results)

        perturb_curve = perturb_last_layer_accuracy(
            features=train_features,
            labels=train_codes["labels"],
            weight=weight,
            bias=bias,
            sigmas=PERTURB_SIGMAS,
            trials=5,
        )
        perturb_results[key] = perturb_curve
        save_json(PERT_PATH, perturb_results)

    saved = load_json(RESULTS_PATH, default={})
    valid = [saved[config_key(depth, width)] for depth in DEPTHS for width in WIDTHS if isinstance(saved.get(config_key(depth, width)), dict)]

    plt.figure(figsize=(10, 8))
    sc = plt.scatter(
        [record["participation_ratio"] for record in valid],
        [record["hessian_trace"] for record in valid],
        c=[record["model_acc"] for record in valid],
        cmap="viridis",
        s=90,
        edgecolors="black",
        linewidths=0.4,
    )
    plt.yscale("log")
    plt.xlabel("Participation ratio")
    plt.ylabel("Hessian trace")
    plt.title("Hessian Trace vs Participation Ratio")
    plt.colorbar(sc, label="Model accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_hessian_vs_pr.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.scatter(
        [record["mean_mi"] for record in valid],
        [record["hessian_trace"] for record in valid],
        s=90,
        edgecolors="black",
        linewidths=0.4,
        c=[record["participation_ratio"] for record in valid],
        cmap="viridis",
    )
    plt.yscale("log")
    plt.xlabel("Mean per-bit MI")
    plt.ylabel("Hessian trace")
    plt.title("Hessian Trace vs Mean MI")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_hessian_vs_mi.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (depth, width) in zip(axes.flat, REPRESENTATIVE_CONFIGS, strict=True):
        key = config_key(depth, width)
        curve = ablation_results.get(key)
        if not isinstance(curve, list):
            continue
        xs = [point["k"] for point in curve]
        accs = [point["test_accuracy"] for point in curve]
        traces = [point["hessian_trace"] for point in curve]
        ax.plot(xs, accs, marker="o", color="tab:blue")
        ax.set_xlabel("Ablated bits")
        ax.set_ylabel("Test accuracy", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax2 = ax.twinx()
        ax2.plot(xs, traces, marker="s", color="tab:red")
        ax2.set_ylabel("Hessian trace", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax.set_title(f"L={depth}, D={width}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_ablation_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    for depth, width in REPRESENTATIVE_CONFIGS:
        key = config_key(depth, width)
        curve = perturb_results.get(key)
        if not isinstance(curve, list):
            continue
        plt.plot([point["sigma"] for point in curve], [point["accuracy"] for point in curve], marker="o", label=key)
    plt.xlabel("Sigma")
    plt.ylabel("Train accuracy after perturbing last layer")
    plt.title("Perturbation Volume Curves")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp5_perturbation_curves.png", dpi=150)
    plt.close()

    draw_heatmap(to_grid(saved, "hessian_trace"), "Hessian Trace Heatmap", PLOTS_DIR / "exp5_hessian_heatmap.png", fmt=".2f")


if __name__ == "__main__":
    main()
