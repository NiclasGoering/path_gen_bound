from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

from slim_plotter import apply, color


FAMILIES = ["ffnn", "resnet18", "vit"]
ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
DATASET_COLORS = {
    "mnist": color("red"),
    "cifar10": color("blue"),
    "cifar100": "#8FD3FF",
}
TRAIN_SET_SIZES = {
    "mnist": 60_000,
    "cifar10": 50_000,
    "cifar100": 50_000,
}
MARKER_SIZE_MIN = 64.0
MARKER_SIZE_MAX = 88.0
AXIS_TICKS = [0.0, 0.5, 1.0]
AXIS_TICK_LABELS = ["0", "0.5", "1.0"]
MINOR_AXIS_TICKS = [index / 10 for index in range(11)]
SUBPLOT_TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 17
TICK_LABEL_FONT_SIZE = 14
LEGEND_FONT_SIZE = 16


def load_results(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list")
    return results


def model_test_error(item: dict[str, object]) -> float:
    if "test_error" in item:
        return float(item["test_error"])

    invalid_reference = item.get("invalid_reference")
    if isinstance(invalid_reference, dict) and "full_data_test_accuracy" in invalid_reference:
        return 1.0 - float(invalid_reference["full_data_test_accuracy"])

    if "mean_complement_test_acc" in item:
        return 1.0 - float(item["mean_complement_test_acc"])

    raise KeyError("Could not resolve model test error from result item")


def crossfit_knn1_test_error(item: dict[str, object]) -> float:
    crossfit_bounds = item.get("crossfit_bounds")
    if not isinstance(crossfit_bounds, dict):
        raise KeyError("Missing 'crossfit_bounds' in crossfit result item")
    knn_1 = crossfit_bounds.get("knn_1")
    if not isinstance(knn_1, dict) or "mean_test_gate_knn_error" not in knn_1:
        raise KeyError("Missing 'crossfit_bounds[\"knn_1\"][\"mean_test_gate_knn_error\"]'")
    return float(knn_1["mean_test_gate_knn_error"])


def resolve_metric(item: dict[str, object], metric_key: str) -> float:
    if metric_key in item:
        return float(item[metric_key])

    if metric_key == "final_layer_gate_knn_test_error":
        return crossfit_knn1_test_error(item)
    if metric_key == "d4_kl_bound_r0":
        if "best_crossfit_kl_bound" in item:
            return float(item["best_crossfit_kl_bound"])

    raise KeyError(f"Could not resolve metric '{metric_key}' from result item")


def train_set_marker_size(dataset: str, item: dict[str, object]) -> float:
    train_set_size = TRAIN_SET_SIZES.get(dataset)
    if train_set_size is None:
        train_set_size = int(item.get("subset_size", 0) or 0)

    lo = min(TRAIN_SET_SIZES.values())
    hi = max(TRAIN_SET_SIZES.values())
    if hi == lo:
        return MARKER_SIZE_MIN
    return MARKER_SIZE_MIN + (MARKER_SIZE_MAX - MARKER_SIZE_MIN) * ((train_set_size - lo) / (hi - lo))


def plot_grid(
    results: list[dict[str, object]],
    metric_key: str,
    y_label_suffix: str,
    output_path: Path,
) -> None:
    nrows = len(FAMILIES)
    ncols = len(ACTIVATIONS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12.4, 9.6),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.14, top=0.82, wspace=0.22, hspace=0.16)

    legend_handles = {}

    for row_index, family in enumerate(FAMILIES):
        for col_index, activation in enumerate(ACTIVATIONS):
            ax = axes[row_index, col_index]
            ax.set_box_aspect(1)
            subset = [
                item
                for item in results
                if str(item.get("family")) == family and str(item.get("activation")) == activation
            ]

            for dataset in DATASET_COLORS:
                dataset_rows = [item for item in subset if str(item.get("dataset")) == dataset]
                if not dataset_rows:
                    continue
                x = [model_test_error(item) for item in dataset_rows]
                y = [resolve_metric(item, metric_key) for item in dataset_rows]
                marker_size = train_set_marker_size(dataset, dataset_rows[0])
                scatter = ax.scatter(
                    x,
                    y,
                    s=marker_size,
                    alpha=0.9,
                    color=DATASET_COLORS[dataset],
                    edgecolors="white",
                    linewidths=0.5,
                    label=dataset,
                    zorder=2,
                )
                legend_handles.setdefault(dataset, scatter)

            ax.plot(
                [0.0, 1.0],
                [0.0, 1.0],
                linestyle="--",
                linewidth=1.0,
                color=color("greyblack"),
                alpha=0.6,
                zorder=0,
            )
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.xaxis.set_major_locator(FixedLocator(AXIS_TICKS))
            ax.yaxis.set_major_locator(FixedLocator(AXIS_TICKS))
            ax.xaxis.set_minor_locator(FixedLocator(MINOR_AXIS_TICKS))
            ax.yaxis.set_minor_locator(FixedLocator(MINOR_AXIS_TICKS))
            ax.xaxis.set_major_formatter(FixedFormatter(AXIS_TICK_LABELS))
            ax.yaxis.set_major_formatter(FixedFormatter(AXIS_TICK_LABELS))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE)
            ax.tick_params(axis="both", which="minor", length=3, width=0.8, color="black")
            ax.grid(False)

            if row_index == 0:
                ax.set_title(activation, fontsize=SUBPLOT_TITLE_FONT_SIZE)
            if col_index == 0:
                ax.set_ylabel(
                    f"{family.upper() if family == 'vit' else family}\n{y_label_suffix}",
                    fontsize=AXIS_LABEL_FONT_SIZE,
                )
            if row_index != nrows - 1:
                ax.tick_params(axis="x", which="major", labelbottom=False)

    fig.legend(
        [legend_handles[name] for name in DATASET_COLORS if name in legend_handles],
        [name for name in DATASET_COLORS if name in legend_handles],
        loc="upper center",
        ncol=len(legend_handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.885),
        fontsize=LEGEND_FONT_SIZE,
    )
    fig.supxlabel("Full model test error", y=0.06, fontsize=AXIS_LABEL_FONT_SIZE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/results/bound_results_cross.json"),
    )
    parser.add_argument(
        "--output-gate-knn",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/results/bound_results_cross/gate_last_vs_model_test_error_grid_crossfit.png"),
    )
    parser.add_argument(
        "--output-bound",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/results/bound_results_cross/crossfit_bound_vs_model_test_error_grid.png"),
    )
    args = parser.parse_args()

    apply(theme="light", serif=True)
    results = load_results(args.input)

    plot_grid(
        results=results,
        metric_key="final_layer_gate_knn_test_error",
        y_label_suffix="Last-layer gate test error",
        output_path=args.output_gate_knn,
    )
    plot_grid(
        results=results,
        metric_key="d4_kl_bound_r0",
        y_label_suffix="Bound value",
        output_path=args.output_bound,
    )


if __name__ == "__main__":
    main()
