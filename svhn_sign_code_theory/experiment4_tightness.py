from __future__ import annotations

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
    DEFAULT_JACOBIAN_SAMPLES,
    DEFAULT_KNN_SUBSET,
    DEPTHS,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    config_key,
    configure_plotting,
    draw_heatmap,
    ensure_dirs,
    fit_origin_line,
    get_device,
    get_layer_slices,
    get_or_create_stratified_subset_indices,
    get_selected_configs,
    load_codes,
    load_json,
    load_model_from_checkpoint,
    nearest_neighbor_statistics,
    route_jacobian_operator_norm,
    route_jacobian_operator_norm_torch,
    save_json,
    validate_codes,
)


RESULTS_PATH = RESULTS_DIR / "exp4_tightness.json"
EXP1_PATH = RESULTS_DIR / "exp1_decoders.json"


def main() -> None:
    ensure_dirs()
    configure_plotting()
    device = get_device()
    selected_configs = get_selected_configs()
    print(f"[exp4] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    exp1 = load_json(EXP1_PATH, default={})
    results: dict[str, object] = {"meta": {"knn_cap": DEFAULT_KNN_SUBSET, "jacobian_samples": DEFAULT_JACOBIAN_SAMPLES}}

    for depth, width in selected_configs:
            key = config_key(depth, width)
            try:
                train_codes = load_codes(depth, width, "train")
                test_codes = load_codes(depth, width, "test")
                validate_codes(train_codes, depth, width, "train")
                validate_codes(test_codes, depth, width, "test")
                model, _ = load_model_from_checkpoint(depth, width, device=device)
            except FileNotFoundError:
                print(f"[exp4] missing prerequisites for {key}; skipping", flush=True)
                continue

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

            record_exp1 = exp1.get(key, {})
            model_acc = float(record_exp1.get("model_acc", float("nan")))
            best_weighted = max(
                float(record_exp1.get("naive_bayes_acc", float("nan"))),
                float(record_exp1.get("logreg_acc", float("nan"))),
                float(record_exp1.get("mi_weighted_knn_acc", float("nan"))),
            )

            layer_slices = get_layer_slices(test_codes["layer_dims"])
            jacobian_norms: list[float] = []
            if width == 2048:
                jacobian_norms = []
            else:
                weight_cache = None
                if device.type == "cuda":
                    weight_cache = [layer.weight.detach().to(device=device, dtype=torch.float32) for layer in model.hidden_layers]
                sample_count = min(DEFAULT_JACOBIAN_SAMPLES, test_codes["sign_codes"].shape[0])
                sample_idx = np.linspace(0, test_codes["sign_codes"].shape[0] - 1, sample_count, dtype=np.int64)
                for layer_idx in range(depth):
                    norms = []
                    for idx in sample_idx:
                        sample_sign = test_codes["sign_codes"][idx]
                        gates = [
                            (sample_sign[layer_slice] > 0).astype(np.float32)
                            for layer_slice in layer_slices
                        ]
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

            results[key] = {
                "depth": depth,
                "width": width,
                "median_eta": nn_stats["median_eta"],
                "mean_eta": nn_stats["mean_eta"],
                "mean_same_class_hamming": nn_stats["mean_same_class_hamming"],
                "mean_diff_class_hamming": nn_stats["mean_diff_class_hamming"],
                "model_knn_gap": model_acc - float(record_exp1.get("gate_knn_full_acc", float("nan"))),
                "model_weighted_gap": model_acc - best_weighted,
                "per_layer_jacobian_norms": jacobian_norms,
            }
            save_json(RESULTS_PATH, results)
            print(f"[exp4] {key} eta={nn_stats['median_eta']:.4f} knn_gap={results[key]['model_knn_gap']:.4f}", flush=True)

    saved = load_json(RESULTS_PATH, default={})
    valid_records = [saved[config_key(depth, width)] for depth in DEPTHS for width in WIDTHS if isinstance(saved.get(config_key(depth, width)), dict)]
    xs = np.asarray([math.sqrt(record["depth"] / record["width"]) for record in valid_records], dtype=np.float64)
    ys = np.asarray([record["median_eta"] for record in valid_records], dtype=np.float64)
    slope, r2 = fit_origin_line(xs, ys)

    plt.figure(figsize=(10, 8))
    width_colors = {width: color for width, color in zip(WIDTHS, plt.cm.viridis(np.linspace(0.1, 0.9, len(WIDTHS))), strict=True)}
    for record in valid_records:
        plt.scatter(math.sqrt(record["depth"] / record["width"]), record["median_eta"], c=[width_colors[record["width"]]], s=80, edgecolors="black", linewidths=0.4)
    x_line = np.linspace(xs.min(), xs.max(), 200)
    plt.plot(x_line, slope * x_line, linestyle="--", color="black", label=f"fit through origin, R²={r2:.3f}")
    plt.xlabel("sqrt(L / D)")
    plt.ylabel("Median eta")
    plt.title("Eta vs sqrt(L/D)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp4_eta_vs_sqrtLD.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(WIDTHS), figsize=(20, 4), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        points = [record for record in valid_records if record["width"] == width]
        xw = [math.sqrt(record["depth"] / record["width"]) for record in points]
        yw = [record["median_eta"] for record in points]
        ax.scatter(xw, yw, color=width_colors[width], edgecolors="black", linewidths=0.4)
        ax.set_title(f"D={width}")
        ax.set_xlabel("sqrt(L / D)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Median eta")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp4_eta_by_width.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    plt.scatter(
        [record["median_eta"] for record in valid_records],
        [record["model_knn_gap"] for record in valid_records],
        label="Model - Gate-kNN",
        marker="o",
        s=80,
    )
    plt.scatter(
        [record["median_eta"] for record in valid_records],
        [record["model_weighted_gap"] for record in valid_records],
        label="Model - Best weighted decoder",
        marker="s",
        s=80,
    )
    plt.xlabel("Median eta")
    plt.ylabel("Accuracy gap")
    plt.title("Decoder Gaps vs Eta")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp4_gap_vs_eta.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(WIDTHS), figsize=(20, 4), sharey=True)
    for ax, width in zip(axes, WIDTHS, strict=True):
        for depth in DEPTHS:
            record = saved.get(config_key(depth, width))
            if not isinstance(record, dict) or not record.get("per_layer_jacobian_norms"):
                continue
            layers = np.arange(1, len(record["per_layer_jacobian_norms"]) + 1)
            ax.plot(layers, record["per_layer_jacobian_norms"], marker="o", label=f"L={depth}")
        ax.set_title(f"D={width}")
        ax.set_xlabel("Layer")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Mean ||J_{l->L}||_op")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(DEPTHS))
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(PLOTS_DIR / "exp4_jacobian_profiles.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
