from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEFAULT_BATCH_SIZE,
    DEPTHS,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    compute_gate_domination_stats,
    compute_layerwise_cvm,
    compute_positive_activation_means,
    config_key,
    configure_plotting,
    draw_heatmap,
    ensure_dirs,
    get_device,
    get_selected_configs,
    get_svhn_datasets,
    load_codes,
    load_json,
    load_model_from_checkpoint,
    magnitude_replacement_accuracy,
    save_json,
    to_grid,
    validate_codes,
)


RESULTS_PATH = RESULTS_DIR / "exp3_cvm.json"
TRAINING_PATH = RESULTS_DIR / "training_results.json"


def build_loader(dataset, batch_size: int, shuffle: bool = False):
    import os
    import torch

    num_workers = min(8, os.cpu_count() or 1)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def main() -> None:
    ensure_dirs()
    configure_plotting()
    device = get_device()
    selected_configs = get_selected_configs()
    print(f"[exp3] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    train_set, test_set = get_svhn_datasets()
    train_loader = build_loader(train_set, DEFAULT_BATCH_SIZE, shuffle=False)
    test_loader = build_loader(test_set, DEFAULT_BATCH_SIZE, shuffle=False)
    training = load_json(TRAINING_PATH, default={})
    results: dict[str, object] = {
        "meta": {
            "magnitude_replacement": "cached gates with absolute preactivation magnitudes",
            "full_drop_definition": "replace every hidden-layer magnitude by the global positive-activation mean while preserving cached gates",
            "per_layer_drop_mode": "propagated_fixed_gates",
            "per_layer_drop_definition": "replace one layer magnitude and propagate the intervention through later layers while keeping downstream gates fixed",
        }
    }

    for depth, width in selected_configs:
            key = config_key(depth, width)
            try:
                model, _ = load_model_from_checkpoint(depth, width, device)
                train_codes = load_codes(depth, width, "train")
                validate_codes(train_codes, depth, width, "train")
            except FileNotFoundError:
                print(f"[exp3] missing prerequisites for {key}; skipping", flush=True)
                continue

            layerwise_cvm = compute_layerwise_cvm(train_codes["sign_codes"], train_codes["magnitudes"], train_codes["layer_dims"])
            last_layer_cvm = float(layerwise_cvm[-1])

            global_mean, layer_scalar_means, _ = compute_positive_activation_means(model, train_loader, device)
            full_replaced_acc = magnitude_replacement_accuracy(
                model,
                test_loader,
                device,
                replace_layers=set(range(depth)),
                replacement_values={idx: global_mean for idx in range(depth)},
            )
            model_acc = float(training.get(key, {}).get("best_test_acc", float("nan")))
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
            results[key] = {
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
            save_json(RESULTS_PATH, results)
            print(f"[exp3] {key} cv_last={last_layer_cvm:.4f} drop={magnitude_drop_full:.4f} gate_dom={gate_dom_ratio:.4f}", flush=True)

    saved = load_json(RESULTS_PATH, default={})

    plt.figure(figsize=(10, 8))
    for depth in DEPTHS:
        xs = []
        ys = []
        for width in WIDTHS:
            record = saved.get(config_key(depth, width))
            if not isinstance(record, dict):
                continue
            xs.append(width)
            ys.append(float(record["last_layer_cvm"]))
        xs_arr = np.asarray(xs, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        if xs_arr.size == 0:
            continue
        slope, intercept = np.polyfit(np.log(xs_arr), np.log(np.clip(ys_arr, 1.0e-12, None)), deg=1)
        plt.plot(xs_arr, ys_arr, marker="o", label=f"L={depth}, slope={slope:.2f}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Width D")
    plt.ylabel("Last-layer CV(m)")
    plt.title("CV(m) vs Width")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_cvm_vs_width.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    colors = {depth: color for depth, color in zip(DEPTHS, plt.cm.viridis(np.linspace(0.1, 0.9, len(DEPTHS))), strict=True)}
    for depth in DEPTHS:
        for width in WIDTHS:
            record = saved.get(config_key(depth, width))
            if not isinstance(record, dict):
                continue
            plt.scatter(float(record["last_layer_cvm"]), float(record["magnitude_drop_full"]), c=[colors[depth]], s=80, edgecolors="black", linewidths=0.4)
    plt.xlabel("Last-layer CV(m)")
    plt.ylabel("Magnitude replacement accuracy drop")
    plt.title("Full Magnitude-Replacement Drop vs CV(m)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_drop_vs_cvm.png", dpi=150)
    plt.close()

    draw_heatmap(to_grid(saved, "gate_dom_ratio"), "Gate-domination ratio", PLOTS_DIR / "exp3_gate_dom_heatmap.png")
    draw_heatmap(to_grid(saved, "magnitude_drop_full"), "Magnitude replacement drop", PLOTS_DIR / "exp3_mag_drop_heatmap.png")

    plt.figure(figsize=(10, 8))
    fixed_width = 1024
    for depth in DEPTHS:
        record = saved.get(config_key(depth, fixed_width))
        if not isinstance(record, dict):
            continue
        layers = np.arange(1, depth + 1)
        plt.plot(layers, record["per_layer_cvm"], marker="o", label=f"L={depth}")
    plt.xlabel("Layer index")
    plt.ylabel("CV(m)")
    plt.title(f"Per-layer CV(m) curves at D={fixed_width}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_perlayer_cvm.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
