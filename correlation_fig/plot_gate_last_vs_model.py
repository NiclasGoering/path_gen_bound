from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from slim_plotter import apply


FAMILY_ORDER = [
    ("ffnn", {"ffnn"}, "ffnn"),
    ("resnet", {"resnet18", "resnet18_scaled"}, "resnet"),
    ("vit", {"vit"}, "vit"),
]
ACTIVATION_ORDER = ["relu", "silu", "gelu", "tanh"]
TITLE_FONT_SIZE = 22
SUBPLOT_TITLE_FONT_SIZE = 17
AXIS_LABEL_FONT_SIZE = 15
TICK_LABEL_FONT_SIZE = 12
ANNOTATION_FONT_SIZE = 9


def load_results(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list")
    return results


def resolve_input_path(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_dir():
        raise ValueError(f"Expected file or directory input path, got: {path}")

    preferred = path / "correlation_results_silu.json"
    if preferred.exists():
        return preferred

    candidates = sorted(path.glob("correlation_results*.json"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No correlation_results*.json found in {path}")
    raise ValueError(
        f"Multiple correlation result JSON files found in {path}. "
        f"Please pass --input with an explicit file path."
    )


def architecture_coords(item: dict[str, object]) -> tuple[int, int]:
    if "arch_width" in item and "arch_depth" in item:
        return int(item["arch_width"]), int(item["arch_depth"])

    family = str(item.get("family"))
    hyperparameters = item.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        hyperparameters = {}

    if family == "ffnn":
        return int(hyperparameters["ffnn_hidden_dim"]), int(hyperparameters["ffnn_depth"])
    if family == "vit":
        return int(hyperparameters["vit_embed_dim"]), int(hyperparameters["vit_depth"])
    if family.startswith("resnet"):
        if "resnet_stage_blocks" in hyperparameters and isinstance(hyperparameters["resnet_stage_blocks"], list):
            depth = int(sum(int(value) for value in hyperparameters["resnet_stage_blocks"]))
        elif "resnet_blocks_per_stage" in hyperparameters:
            depth = 4 * int(hyperparameters["resnet_blocks_per_stage"])
        else:
            depth = 8
        if "resnet_width_mult" in hyperparameters and "resnet_base_width" in hyperparameters:
            width = int(hyperparameters["resnet_base_width"]) * int(hyperparameters["resnet_width_mult"])
        else:
            width = int(item.get("arch_width", 1))
        return width, depth
    raise KeyError(f"Could not resolve width/depth for family '{family}'")


def model_test_accuracy(item: dict[str, object]) -> float:
    return float(item["test_accuracy"])


def model_train_accuracy(item: dict[str, object]) -> float:
    return float(item["train_accuracy"])


def gate_last1_test_accuracy(item: dict[str, object]) -> float:
    gate_knn = item["gate_knn"]
    if "last_1" in gate_knn:
        return float(gate_knn["last_1"]["accuracy"])
    feature_name = "block_output_sign" if str(item.get("family")) == "vit" else "default"
    return float(gate_knn[feature_name]["last_1"]["accuracy"])


def gate_robustness_r50(item: dict[str, object]) -> float:
    gate_robustness = item.get("gate_robustness")
    if not isinstance(gate_robustness, dict):
        return float("nan")
    feature_name = "mlp_hidden_sign" if str(item.get("family")) == "vit" else "default"
    feature_payload = gate_robustness.get(feature_name)
    if not isinstance(feature_payload, dict):
        return float("nan")
    full_payload = feature_payload.get("full")
    if not isinstance(full_payload, dict):
        return float("nan")
    value = full_payload.get("r_50")
    if value is None:
        return float("nan")
    return float(value)


def gate_robustness_tau(item: dict[str, object], tau_key: str) -> float:
    gate_robustness = item.get("gate_robustness")
    if not isinstance(gate_robustness, dict):
        return float("nan")
    feature_name = "mlp_hidden_sign" if str(item.get("family")) == "vit" else "default"
    feature_payload = gate_robustness.get(feature_name)
    if not isinstance(feature_payload, dict):
        return float("nan")
    full_payload = feature_payload.get("full")
    if not isinstance(full_payload, dict):
        return float("nan")
    value = full_payload.get(tau_key)
    if value is None:
        return float("nan")
    return float(value)


def select_subset_size(results: list[dict[str, object]], dataset: str, requested_subset_size: int | None) -> int:
    dataset_sizes = sorted({int(item["subset_size"]) for item in results if str(item.get("dataset")) == dataset})
    if not dataset_sizes:
        raise ValueError(f"No rows found for dataset '{dataset}'")
    if requested_subset_size is None:
        return dataset_sizes[-1]
    if requested_subset_size not in dataset_sizes:
        raise ValueError(
            f"subset_size={requested_subset_size} is unavailable for dataset '{dataset}'. "
            f"Available values: {dataset_sizes}"
        )
    return requested_subset_size


def build_matrix(
    rows: list[dict[str, object]],
    value_fn: Callable[[dict[str, object]], float],
) -> tuple[np.ndarray, list[int], list[int]]:
    aggregated: dict[tuple[int, int], list[float]] = {}
    for item in rows:
        value = float(value_fn(item))
        if math.isnan(value):
            continue
        width, depth = architecture_coords(item)
        aggregated.setdefault((depth, width), []).append(value)

    depths = sorted({depth for depth, _ in aggregated})
    widths = sorted({width for _, width in aggregated})
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)

    for (depth, width), values in aggregated.items():
        row_index = depths.index(depth)
        col_index = widths.index(width)
        matrix[row_index, col_index] = float(np.mean(values))

    return matrix, widths, depths


def present_families(results: list[dict[str, object]]) -> list[tuple[str, set[str], str]]:
    families_present = {str(item.get("family")) for item in results}
    return [entry for entry in FAMILY_ORDER if any(name in families_present for name in entry[1])]


def present_activations(results: list[dict[str, object]]) -> list[str]:
    activations_present = {str(item.get("activation")) for item in results}
    return [activation for activation in ACTIVATION_ORDER if activation in activations_present]


def render_heatmap_grid(
    rows: list[dict[str, object]],
    *,
    output_path: Path,
    metric_title: str,
    metric_label: str,
    value_fn: Callable[[dict[str, object]], float],
    na_families: set[str] | None = None,
) -> None:
    families = present_families(rows)
    activations = present_activations(rows)
    if not families:
        raise ValueError("No families available to plot")
    if not activations:
        raise ValueError("No activations available to plot")

    apply(theme="light", serif=True)
    fig, axes = plt.subplots(
        nrows=len(families),
        ncols=len(activations),
        figsize=(4.2 * len(activations), 3.2 * len(families) + 1.0),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.12, top=0.86, wspace=0.28, hspace=0.28)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#E6E6E6")
    image = None

    for row_index, (_panel_name, family_names, display_name) in enumerate(families):
        for col_index, activation in enumerate(activations):
            ax = axes[row_index, col_index]
            subset = [
                item
                for item in rows
                if str(item.get("family")) in family_names and str(item.get("activation")) == activation
            ]
            matrix, widths, depths = build_matrix(subset, value_fn=value_fn)
            if matrix.size == 0 or np.isnan(matrix).all():
                show_na = na_families is not None and any(name in na_families for name in family_names)
                ax.text(
                    0.5,
                    0.5,
                    "n/a" if show_na else "No runs",
                    ha="center",
                    va="center",
                    fontsize=SUBPLOT_TITLE_FONT_SIZE,
                    color="gray",
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if row_index == 0:
                    ax.set_title(activation, fontsize=SUBPLOT_TITLE_FONT_SIZE)
                if col_index == 0:
                    label = display_name.upper() if display_name == "vit" else display_name
                    ax.set_ylabel(f"{label}\nDepth", fontsize=AXIS_LABEL_FONT_SIZE)
                if row_index == len(families) - 1:
                    ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
                continue

            masked = np.ma.masked_invalid(matrix)
            image = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", origin="lower")
            ax.set_xticks(np.arange(len(widths)))
            ax.set_xticklabels([str(width) for width in widths], fontsize=TICK_LABEL_FONT_SIZE)
            ax.set_yticks(np.arange(len(depths)))
            ax.set_yticklabels([str(depth) for depth in depths], fontsize=TICK_LABEL_FONT_SIZE)
            ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
            ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
            ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
            ax.tick_params(which="minor", bottom=False, left=False)

            for depth_index in range(len(depths)):
                for width_index in range(len(widths)):
                    value = matrix[depth_index, width_index]
                    if np.isnan(value):
                        continue
                    text_color = "white" if value >= 0.58 else "black"
                    ax.text(
                        width_index,
                        depth_index,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=ANNOTATION_FONT_SIZE,
                        color=text_color,
                    )

            if row_index == 0:
                ax.set_title(activation, fontsize=SUBPLOT_TITLE_FONT_SIZE)
            if col_index == 0:
                label = display_name.upper() if display_name == "vit" else display_name
                ax.set_ylabel(f"{label}\nDepth", fontsize=AXIS_LABEL_FONT_SIZE)
            if row_index == len(families) - 1:
                ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)

    if image is None:
        raise ValueError(f"Nothing to plot for metric '{metric_title}'")

    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.set_label(metric_label, fontsize=AXIS_LABEL_FONT_SIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    fig.suptitle(metric_title, fontsize=TITLE_FONT_SIZE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot width-depth heatmaps for model accuracy, gate-kNN, and robustness.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results_0304_heat"),
    )
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/model_test_accuracy_heatmap.png"),
    )
    parser.add_argument(
        "--output-train",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/model_train_accuracy_heatmap.png"),
    )
    parser.add_argument(
        "--output-gate",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_last1_test_accuracy_heatmap.png"),
    )
    parser.add_argument(
        "--output-robustness",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_robustness_r50_heatmap.png"),
    )
    parser.add_argument(
        "--output-robustness-r25",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_robustness_r25_heatmap.png"),
    )
    parser.add_argument(
        "--output-robustness-r75",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_robustness_r75_heatmap.png"),
    )
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    results = load_results(input_path)
    dataset = str(args.dataset).lower()
    subset_size = select_subset_size(results, dataset, args.subset_size)
    filtered = [
        item
        for item in results
        if str(item.get("dataset")) == dataset and int(item.get("subset_size", -1)) == subset_size
    ]
    if not filtered:
        raise ValueError(f"No rows available for dataset='{dataset}' and subset_size={subset_size}")

    render_heatmap_grid(
        filtered,
        output_path=args.output_train,
        metric_title=f"{dataset.upper()} | subset={subset_size} | model train accuracy",
        metric_label="train accuracy",
        value_fn=model_train_accuracy,
    )
    render_heatmap_grid(
        filtered,
        output_path=args.output_model,
        metric_title=f"{dataset.upper()} | subset={subset_size} | model test accuracy",
        metric_label="test accuracy",
        value_fn=model_test_accuracy,
    )
    render_heatmap_grid(
        filtered,
        output_path=args.output_gate,
        metric_title=f"{dataset.upper()} | subset={subset_size} | last-layer gate-kNN test accuracy",
        metric_label="gate-kNN test accuracy",
        value_fn=gate_last1_test_accuracy,
    )
    render_heatmap_grid(
        filtered,
        output_path=args.output_robustness_r25,
        metric_title=f"{dataset.upper()} | subset={subset_size} | sign-code robustness R25",
        metric_label="R25",
        value_fn=lambda item: gate_robustness_tau(item, "r_25"),
        na_families={"resnet18", "resnet18_scaled"},
    )
    render_heatmap_grid(
        filtered,
        output_path=args.output_robustness,
        metric_title=f"{dataset.upper()} | subset={subset_size} | sign-code robustness R50",
        metric_label="R50",
        value_fn=gate_robustness_r50,
        na_families={"resnet18", "resnet18_scaled"},
    )
    render_heatmap_grid(
        filtered,
        output_path=args.output_robustness_r75,
        metric_title=f"{dataset.upper()} | subset={subset_size} | sign-code robustness R75",
        metric_label="R75",
        value_fn=lambda item: gate_robustness_tau(item, "r_75"),
        na_families={"resnet18", "resnet18_scaled"},
    )


if __name__ == "__main__":
    main()
