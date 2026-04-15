from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEFAULT_KNN_SUBSET,
    DEFAULT_SEED,
    DEPTHS,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    compute_mutual_information,
    config_key,
    configure_plotting,
    draw_heatmap,
    ensure_dirs,
    get_or_create_stratified_subset_indices,
    get_selected_configs,
    load_codes,
    load_json,
    naive_bayes_predict,
    compute_naive_bayes_statistics,
    logistic_regression_cv_accuracy,
    save_json,
    to_grid,
    validate_codes,
    weighted_hamming_knn_predict,
)


RESULTS_PATH = RESULTS_DIR / "exp1_decoders.json"
TRAINING_PATH = RESULTS_DIR / "training_results.json"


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


def main() -> None:
    ensure_dirs()
    configure_plotting()
    selected_configs = get_selected_configs()
    print(f"[exp1] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    training = load_json(TRAINING_PATH, default={})
    results: dict[str, object] = {
        "meta": {
            "k": 15,
            "knn_train_cap": DEFAULT_KNN_SUBSET,
            "logreg_c_values": [0.01, 0.1, 1.0, 10.0],
        }
    }

    for depth, width in selected_configs:
            key = config_key(depth, width)
            try:
                train_codes = load_codes(depth, width, "train")
                test_codes = load_codes(depth, width, "test")
                validate_codes(train_codes, depth, width, "train")
                validate_codes(test_codes, depth, width, "test")
            except FileNotFoundError:
                print(f"[exp1] missing codes for {key}; skipping", flush=True)
                continue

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

            logreg_acc, best_c = logistic_regression_cv_accuracy(train_full, train_labels, test_full, test_labels)

            mi_bits = compute_mutual_information(train_full, train_labels)
            mi_knn_pred = weighted_hamming_knn_predict(train_knn_full, train_knn_labels, test_full, k=15, weights=mi_bits.astype(np.float32))
            mi_weighted_knn_acc = float(np.mean(mi_knn_pred == test_labels))

            model_acc = float(training.get(key, {}).get("best_test_acc", float("nan")))
            results[key] = {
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
            }
            save_json(RESULTS_PATH, results)
            print(
                f"[exp1] {key} model={model_acc:.4f} knn_full={gate_knn_full_acc:.4f} nb={naive_bayes_acc:.4f} logreg={logreg_acc:.4f} mi_knn={mi_weighted_knn_acc:.4f}",
                flush=True,
            )

    saved = load_json(RESULTS_PATH, default={})
    metric_fields = [
        ("model_acc", "Model"),
        ("gate_knn_full_acc", "Gate-kNN Full"),
        ("gate_knn_last_acc", "Gate-kNN Last"),
        ("naive_bayes_acc", "Naive Bayes"),
        ("logreg_acc", "LogReg"),
        ("mi_weighted_knn_acc", "MI-kNN"),
    ]
    grids = [to_grid(saved, field) for field, _ in metric_fields]
    finite = np.concatenate([grid[np.isfinite(grid)] for grid in grids if np.isfinite(grid).any()])
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))

    plt.figure(figsize=(22, 6))
    for idx, ((field, title), grid) in enumerate(zip(metric_fields, grids, strict=True), start=1):
        ax = plt.subplot(1, 6, idx)
        im = ax.imshow(grid, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(WIDTHS)), labels=WIDTHS)
        ax.set_yticks(np.arange(len(DEPTHS)), labels=DEPTHS)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
        if idx == 6:
            plt.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Width D")
        if idx == 1:
            ax.set_ylabel("Depth L")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_decoder_heatmaps.png", dpi=150)
    plt.close()

    gap_records: dict[str, dict[str, float]] = {}
    for depth in DEPTHS:
        for width in WIDTHS:
            key = config_key(depth, width)
            record = saved.get(key)
            if not isinstance(record, dict):
                continue
            best_weighted = max(float(record["naive_bayes_acc"]), float(record["logreg_acc"]), float(record["mi_weighted_knn_acc"]))
            gap_records[key] = {"decoder_gap": best_weighted - float(record["gate_knn_full_acc"])}
    draw_heatmap(to_grid(gap_records, "decoder_gap"), "Best Weighted Decoder - Plain Gate-kNN", PLOTS_DIR / "exp1_decoder_gap.png")

    plt.figure(figsize=(10, 8))
    depth_colors = {depth: color for depth, color in zip(DEPTHS, plt.cm.viridis(np.linspace(0.1, 0.9, len(DEPTHS))), strict=True)}
    scatter_fields = [
        ("gate_knn_full_acc", "Gate-kNN Full", "o"),
        ("naive_bayes_acc", "Naive Bayes", "s"),
        ("logreg_acc", "LogReg", "^"),
        ("mi_weighted_knn_acc", "MI-kNN", "D"),
    ]
    for field, label, marker in scatter_fields:
        xs = []
        ys = []
        cs = []
        for depth in DEPTHS:
            for width in WIDTHS:
                key = config_key(depth, width)
                record = saved.get(key)
                if not isinstance(record, dict) or field not in record:
                    continue
                xs.append(float(record["model_acc"]))
                ys.append(float(record[field]))
                cs.append(depth_colors[depth])
        plt.scatter(xs, ys, label=label, marker=marker, c=cs, s=70, alpha=0.8, edgecolors="black", linewidths=0.4)
    diagonal = np.linspace(vmin, vmax, 100)
    plt.plot(diagonal, diagonal, linestyle="--", color="black", linewidth=1)
    plt.xlabel("Model test accuracy")
    plt.ylabel("Decoder accuracy")
    plt.title("Decoder Accuracy vs Model Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=min(DEPTHS), vmax=max(DEPTHS)))
    sm.set_array([])
    plt.colorbar(sm, label="Depth L")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_decoder_scatter.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
