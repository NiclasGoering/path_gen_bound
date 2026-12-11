from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEPTHS,
    NUM_CLASSES,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    chernoff_information_vectorized,
    compute_mutual_information,
    compute_naive_bayes_statistics,
    compute_participation_ratio,
    compute_r2,
    config_key,
    configure_plotting,
    draw_heatmap,
    ensure_dirs,
    get_layer_slices,
    get_selected_configs,
    load_codes,
    load_json,
    naive_bayes_nll,
    save_json,
    stratified_split_indices,
    to_grid,
    validate_codes,
)


RESULTS_PATH = RESULTS_DIR / "exp2_evidence.json"
TRAINING_PATH = RESULTS_DIR / "training_results.json"
EXP1_PATH = RESULTS_DIR / "exp1_decoders.json"


def main() -> None:
    ensure_dirs()
    configure_plotting()
    selected_configs = get_selected_configs()
    print(f"[exp2] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    training = load_json(TRAINING_PATH, default={})
    exp1 = load_json(EXP1_PATH, default={})
    results: dict[str, object] = {"meta": {"chernoff_lambda_grid": 33, "holdout_fraction": 0.2}}

    for depth, width in selected_configs:
            key = config_key(depth, width)
            try:
                train_codes = load_codes(depth, width, "train")
                validate_codes(train_codes, depth, width, "train")
            except FileNotFoundError:
                print(f"[exp2] missing train codes for {key}; skipping", flush=True)
                continue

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
                partial_fit = fit_codes[:, sl]
                partial_val = val_codes[:, sl]
                part_probs, part_log_priors = compute_naive_bayes_statistics(partial_fit, fit_labels)
                layerwise_nlls.append(float(naive_bayes_nll(partial_val, val_labels, part_probs, part_log_priors)))

            results[key] = {
                "depth": depth,
                "width": width,
                "model_acc": float(training.get(key, {}).get("best_test_acc", float("nan"))),
                "weighted_decoder_acc": max(
                    float(exp1.get(key, {}).get("naive_bayes_acc", float("nan"))),
                    float(exp1.get(key, {}).get("logreg_acc", float("nan"))),
                    float(exp1.get(key, {}).get("mi_weighted_knn_acc", float("nan"))),
                ),
                "S_add": s_add,
                "PR": pr,
                "mean_bit_mi": float(np.mean(mi_bits)) if mi_bits.size else 0.0,
                "min_chernoff": min_chernoff,
                "mean_chernoff": mean_chernoff,
                "held_out_nll": held_out_nll,
                "layerwise_nlls": layerwise_nlls,
            }
            save_json(RESULTS_PATH, results)
            print(f"[exp2] {key} S_add={s_add:.4f} PR={pr:.2f} NLL={held_out_nll:.4f}", flush=True)

    saved = load_json(RESULTS_PATH, default={})
    valid_records = [saved[config_key(depth, width)] for depth in DEPTHS for width in WIDTHS if isinstance(saved.get(config_key(depth, width)), dict)]
    xs_sadd = np.asarray([record["S_add"] for record in valid_records], dtype=np.float64)
    ys_acc = np.asarray([record["model_acc"] for record in valid_records], dtype=np.float64)
    xs_nll = np.asarray([record["held_out_nll"] for record in valid_records], dtype=np.float64)
    xs_decoder = np.asarray([record["weighted_decoder_acc"] for record in valid_records], dtype=np.float64)
    depths = [int(record["depth"]) for record in valid_records]
    widths = [int(record["width"]) for record in valid_records]

    colors = {depth: color for depth, color in zip(DEPTHS, plt.cm.viridis(np.linspace(0.1, 0.9, len(DEPTHS))), strict=True)}
    sizes = {width: 40 + 20 * idx for idx, width in enumerate(WIDTHS)}

    plt.figure(figsize=(10, 8))
    for idx, record in enumerate(valid_records):
        plt.scatter(xs_sadd[idx], ys_acc[idx], c=[colors[depths[idx]]], s=sizes[widths[idx]], edgecolors="black", linewidths=0.4)
        plt.annotate(f"L{depths[idx]} D{widths[idx]}", (xs_sadd[idx], ys_acc[idx]), fontsize=6, alpha=0.8, xytext=(3, 3), textcoords="offset points")
    coeffs = np.polyfit(xs_sadd, ys_acc, deg=2)
    x_line = np.linspace(xs_sadd.min(), xs_sadd.max(), 200)
    plt.plot(x_line, np.polyval(coeffs, x_line), color="black", linestyle="--", linewidth=1.2, label=f"quadratic fit, R²={compute_r2(xs_sadd, ys_acc, degree=2):.3f}")
    plt.xlabel("Additive evidence S_add")
    plt.ylabel("Model test accuracy")
    plt.title("Model Accuracy vs Code Evidence")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_accuracy_vs_evidence.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    for idx, record in enumerate(valid_records):
        plt.scatter(xs_nll[idx], ys_acc[idx], c=[colors[depths[idx]]], s=sizes[widths[idx]], edgecolors="black", linewidths=0.4)
        plt.annotate(f"L{depths[idx]} D{widths[idx]}", (xs_nll[idx], ys_acc[idx]), fontsize=6, alpha=0.8, xytext=(3, 3), textcoords="offset points")
    coeffs = np.polyfit(xs_nll, ys_acc, deg=2)
    x_line = np.linspace(xs_nll.min(), xs_nll.max(), 200)
    plt.plot(x_line, np.polyval(coeffs, x_line), color="black", linestyle="--", linewidth=1.2, label=f"quadratic fit, R²={compute_r2(xs_nll, ys_acc, degree=2):.3f}")
    plt.xlabel("Held-out sign-only NLL")
    plt.ylabel("Model test accuracy")
    plt.title("Model Accuracy vs Sign-only Held-out NLL")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_accuracy_vs_nll.png", dpi=150)
    plt.close()

    draw_heatmap(to_grid(saved, "PR"), "Participation Ratio", PLOTS_DIR / "exp2_pr_heatmap.png", fmt=".1f")

    plt.figure(figsize=(12, 8))
    prior_nll = -np.log(1.0 / NUM_CLASSES)
    for record in valid_records:
        nlls = np.asarray(record["layerwise_nlls"], dtype=np.float64)
        delta = np.r_[prior_nll - nlls[0], nlls[:-1] - nlls[1:]]
        layers = np.arange(1, len(nlls) + 1)
        plt.plot(layers, delta, alpha=0.6, label=f"L={record['depth']}, D={record['width']}")
    plt.xlabel("Layer index")
    plt.ylabel("NLL decrease from adding layer")
    plt.title("Layerwise Conditional Information Proxy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_layerwise_info.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    for idx, record in enumerate(valid_records):
        plt.scatter(xs_sadd[idx], xs_decoder[idx], c=[colors[depths[idx]]], s=sizes[widths[idx]], edgecolors="black", linewidths=0.4)
        plt.annotate(f"L{depths[idx]} D{widths[idx]}", (xs_sadd[idx], xs_decoder[idx]), fontsize=6, alpha=0.8, xytext=(3, 3), textcoords="offset points")
    coeffs = np.polyfit(xs_sadd, xs_decoder, deg=2)
    x_line = np.linspace(xs_sadd.min(), xs_sadd.max(), 200)
    plt.plot(x_line, np.polyval(coeffs, x_line), color="black", linestyle="--", linewidth=1.2, label=f"quadratic fit, R²={compute_r2(xs_sadd, xs_decoder, degree=2):.3f}")
    plt.xlabel("Additive evidence S_add")
    plt.ylabel("Best weighted decoder accuracy")
    plt.title("Weighted Decoder Accuracy vs Code Evidence")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_decoder_vs_evidence.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
