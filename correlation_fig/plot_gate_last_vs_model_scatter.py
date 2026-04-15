from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

from slim_plotter import apply, color


FAMILIES = ["ffnn", "resnet18", "vit"]
ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
FAMILY_LABELS = {
    "ffnn": "FFNN",
    "resnet18": "ResNet18",
    "vit": "ViT",
}
ACTIVATION_LABELS = {
    "relu": "ReLU",
    "silu": "SiLU",
    "gelu": "GELU",
    "tanh": "Tanh",
}
DATASET_COLORS = {
    "mnist": color("red"),
    "cifar10": color("blue"),
    "cifar100": "#8FD3FF",
}
DATASET_LABELS = {
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
}
TRAIN_SET_SIZES = {
    "mnist": 60_000,
    "cifar10": 50_000,
    "cifar100": 50_000,
}
MARKER_SIZE_MIN = 84.0
MARKER_SIZE_MAX = 116.0
AXIS_TICKS = [0.0, 0.5, 1.0]
AXIS_TICK_LABELS = ["0", "0.5", "1.0"]
MINOR_AXIS_TICKS = [index / 10 for index in range(11)]
SUBPLOT_TITLE_FONT_SIZE = 18
AXIS_LABEL_FONT_SIZE = 17
TICK_LABEL_FONT_SIZE = 14
LEGEND_FONT_SIZE = 15
SPINE_LINE_WIDTH = 1.15
MAJOR_TICK_WIDTH = 1.0
MINOR_TICK_WIDTH = 0.9
ROW_Y_LABEL = "Gate-kNN last-layer acc."


def load_results(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list")
    return results


def gate_last1_accuracy(item: dict[str, object]) -> float:
    gate_knn = item["gate_knn"]
    if "last_1" in gate_knn:
        return float(gate_knn["last_1"]["accuracy"])
    feature_name = "block_output_sign" if str(item.get("family")) == "vit" else "default"
    return float(gate_knn[feature_name]["last_1"]["accuracy"])


def train_set_marker_size(dataset: str, item: dict[str, object]) -> float:
    train_set_size = TRAIN_SET_SIZES.get(dataset)
    if train_set_size is None:
        train_set_size = int(item.get("subset_size", 0) or 0)

    lo = min(TRAIN_SET_SIZES.values())
    hi = max(TRAIN_SET_SIZES.values())
    if hi == lo:
        return MARKER_SIZE_MIN
    return MARKER_SIZE_MIN + (MARKER_SIZE_MAX - MARKER_SIZE_MIN) * ((train_set_size - lo) / (hi - lo))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/correlation_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results/gate_last_vs_model_accuracy_grid.png"),
    )
    args = parser.parse_args()

    apply(theme="light", serif=True)
    results = load_results(args.input)

    nrows = len(FAMILIES)
    ncols = len(ACTIVATIONS)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(10.0, 7.6),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.14, top=0.775, wspace=0.2, hspace=0.14)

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
                x = [float(item["test_accuracy"]) for item in dataset_rows]
                y = [gate_last1_accuracy(item) for item in dataset_rows]
                marker_size = train_set_marker_size(dataset, dataset_rows[0])
                scatter = ax.scatter(
                    x,
                    y,
                    s=marker_size,
                    alpha=0.9,
                    color=DATASET_COLORS[dataset],
                    edgecolors="white",
                    linewidths=0.7,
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
            for spine in ax.spines.values():
                spine.set_linewidth(SPINE_LINE_WIDTH)
                spine.set_color("black")
            ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=MAJOR_TICK_WIDTH)
            ax.tick_params(axis="both", which="minor", length=3, width=MINOR_TICK_WIDTH, color="black")
            ax.grid(False)

            if row_index == 0:
                ax.set_title(ACTIVATION_LABELS[activation], fontsize=SUBPLOT_TITLE_FONT_SIZE)
            if col_index == 0:
                ax.set_ylabel(FAMILY_LABELS[family], fontsize=AXIS_LABEL_FONT_SIZE)
            if row_index != nrows - 1:
                ax.tick_params(axis="x", which="major", labelbottom=False)

    fig.legend(
        [legend_handles[name] for name in DATASET_COLORS if name in legend_handles],
        [DATASET_LABELS[name] for name in DATASET_COLORS if name in legend_handles],
        loc="upper center",
        ncol=len(legend_handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
        fontsize=LEGEND_FONT_SIZE,
    )
    fig.supylabel(ROW_Y_LABEL, x=0.04, fontsize=AXIS_LABEL_FONT_SIZE)
    fig.supxlabel("Full model test accuracy", y=0.06, fontsize=AXIS_LABEL_FONT_SIZE)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
