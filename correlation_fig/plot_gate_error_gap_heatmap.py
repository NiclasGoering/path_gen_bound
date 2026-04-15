from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from slim_plotter import apply


FAMILY_PANELS = [
    ("ffnn", {"ffnn"}, "ffnn"),
    ("resnet", {"resnet18", "resnet18_scaled"}, "resnet"),
    ("vit", {"vit"}, "vit"),
]
ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
TITLE_FONT_SIZE = 24
SUBPLOT_TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 16
TICK_LABEL_FONT_SIZE = 12
ANNOTATION_FONT_SIZE = 9


def load_results(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list")
    return results


def gate_last1_test_error(item: dict[str, object]) -> float:
    gate_knn = item["gate_knn"]
    if "last_1" in gate_knn:
        return float(gate_knn["last_1"]["test_error"])
    feature_name = "block_output_sign" if str(item.get("family")) == "vit" else "default"
    return float(gate_knn[feature_name]["last_1"]["test_error"])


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
        if "resnet_width_mult" in hyperparameters:
            width_mult = int(hyperparameters["resnet_width_mult"])
        else:
            width_mult = 1
        if isinstance(hyperparameters.get("resnet_stage_blocks"), list):
            depth = int(sum(int(item) for item in hyperparameters["resnet_stage_blocks"]))
        elif "resnet_blocks_per_stage" in hyperparameters:
            depth = 4 * int(hyperparameters["resnet_blocks_per_stage"])
        else:
            depth = 8 if family == "resnet18" else 16 if family == "resnet50" else 8
        return width_mult, depth
    raise KeyError(f"Could not resolve width/depth for family '{family}'")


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


def build_matrix(rows: list[dict[str, object]]) -> tuple[np.ndarray, list[int], list[int]]:
    aggregated: dict[tuple[int, int], list[float]] = {}
    for item in rows:
        width, depth = architecture_coords(item)
        delta = gate_last1_test_error(item) - float(item["test_error"])
        aggregated.setdefault((depth, width), []).append(delta)

    depths = sorted({depth for depth, _ in aggregated})
    widths = sorted({width for _, width in aggregated})
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)

    for (depth, width), values in aggregated.items():
        row_index = depths.index(depth)
        col_index = widths.index(width)
        matrix[row_index, col_index] = float(np.mean(values))

    return matrix, widths, depths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot a width-depth heatmap for one dataset. Color encodes "
            "gate-kNN(last-layer) test error minus full-model test error."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/correlation_results.json"),
    )
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_error_gap_heatmap.png"),
    )
    args = parser.parse_args()

    apply(theme="light", serif=True)
    results = load_results(args.input)
    dataset = str(args.dataset).lower()
    subset_size = select_subset_size(results, dataset, args.subset_size)

    filtered = [
        item
        for item in results
        if str(item.get("dataset")) == dataset and int(item.get("subset_size", -1)) == subset_size
    ]
    if not filtered:
        raise ValueError(f"No rows available for dataset='{dataset}' and subset_size={subset_size}")

    all_deltas = [gate_last1_test_error(item) - float(item["test_error"]) for item in filtered]
    max_abs_delta = max(abs(value) for value in all_deltas) if all_deltas else 1.0
    if max_abs_delta == 0.0:
        max_abs_delta = 1e-6

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E6E6E6")
    norm = TwoSlopeNorm(vmin=-max_abs_delta, vcenter=0.0, vmax=max_abs_delta)

    fig, axes = plt.subplots(
        nrows=len(FAMILY_PANELS),
        ncols=len(ACTIVATIONS),
        figsize=(13.6, 9.8),
        sharex=False,
        sharey=False,
    )
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.12, top=0.84, wspace=0.28, hspace=0.26)

    image = None
    for row_index, (_panel_name, family_names, display_name) in enumerate(FAMILY_PANELS):
        for col_index, activation in enumerate(ACTIVATIONS):
            ax = axes[row_index, col_index]
            subset = [
                item
                for item in filtered
                if str(item.get("family")) in family_names and str(item.get("activation")) == activation
            ]
            if not subset:
                ax.text(0.5, 0.5, "No runs", ha="center", va="center", fontsize=SUBPLOT_TITLE_FONT_SIZE - 2)
                ax.set_axis_off()
                continue

            matrix, widths, depths = build_matrix(subset)
            masked = np.ma.masked_invalid(matrix)
            image = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto", origin="lower")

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
                    text_color = "white" if abs(value) > 0.5 * max_abs_delta else "black"
                    ax.text(
                        width_index,
                        depth_index,
                        f"{value:+.3f}",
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
            if row_index == len(FAMILY_PANELS) - 1:
                ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)

    if image is None:
        raise ValueError("Nothing to plot")

    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.set_label("Gate-kNN test error - model test error", fontsize=AXIS_LABEL_FONT_SIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    fig.suptitle(
        f"{dataset.upper()} | subset={subset_size} | last-layer gate-kNN error gap",
        fontsize=TITLE_FONT_SIZE,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
