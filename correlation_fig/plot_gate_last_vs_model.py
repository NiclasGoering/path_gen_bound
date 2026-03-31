from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from slim_plotter import apply, color


FAMILIES = ["ffnn", "resnet18", "vit"]
ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
DATASET_COLORS = {
    "mnist": color("green"),
    "cifar10": color("red"),
    "cifar100": color("purple"),
}
TRAIN_SET_SIZES = {
    "mnist": 60_000,
    "cifar10": 50_000,
    "cifar100": 50_000,
}
MARKER_SIZE_MIN = 64.0
MARKER_SIZE_MAX = 88.0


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
        figsize=(9.2, 7.4),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.09, top=0.86, wspace=0.12, hspace=0.12)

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
                    edgecolors=color("greyblack"),
                    linewidths=0.25,
                    label=dataset,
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
            ax.minorticks_on()
            ax.grid(False)

            if row_index == 0:
                ax.set_title(activation)
            if col_index == 0:
                ax.set_ylabel(
                    f"{family.upper() if family == 'vit' else family}\nGate-kNN last-layer accuracy"
                )
            if row_index == nrows - 1:
                ax.set_xlabel("Full model test accuracy")

    fig.legend(
        [legend_handles[name] for name in DATASET_COLORS if name in legend_handles],
        [name for name in DATASET_COLORS if name in legend_handles],
        loc="upper center",
        ncol=len(legend_handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
    )
    fig.suptitle("Last-Layer Gate-kNN vs Full Model Test Accuracy", y=0.965)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
