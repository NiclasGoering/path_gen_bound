from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, ticker

THIS_FILE = Path(__file__).resolve()
for candidate in [THIS_FILE.parent, *THIS_FILE.parents]:
    if (candidate / "plot_family_metric_heatmaps.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from plot_family_metric_heatmaps import (
    abs_gate_gap,
    magnitude_last1_test_error,
    load_results,
    present_families,
    resolve_input_path,
    select_subset_size,
)
from slim_plotter import apply


DEFAULT_INPUT = Path("/home/goring/path_gen_bound/correlation_fig/results_magknn_small/correlation_results.json")
DEFAULT_OUTPUT = THIS_FILE.with_name("stacked_abs_mag_vs_sign_knn_minus_test_error_silu_logwidth_inferno.png")
FAMILY_DISPLAY = {
    "ffnn": "FFNN",
    "resnet": "ResNet18",
    "vit": "ViT",
}
DATASET_DISPLAY = {
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
}
ACTIVATION_DISPLAY = {
    "relu": "ReLU",
    "silu": "SiLU",
    "gelu": "GELU",
    "tanh": "Tanh",
}
TITLE_FONT_SIZE = 16
AXIS_LABEL_FONT_SIZE = 14
TICK_LABEL_FONT_SIZE = 11
COLORBAR_FONT_SIZE = 13
HEATMAP_LOG_VMIN = 1.0e-2
HEATMAP_LOG_VMAX = 5.0e-1
HEATMAP_CMAP_COLORS = [
    "#EBE6FA",
    "#C8D7F0",
    "#8CC8D7",
    "#41B4B4",
    "#1E8C8C",
    "#0F5F64",
    "#052D32",
]


def geometric_edges(widths: list[int]) -> np.ndarray:
    log_widths = np.log2(np.asarray(widths, dtype=np.float64))
    centers = np.power(2.0, log_widths)
    edges = np.empty(len(widths) + 1, dtype=np.float64)
    if len(widths) == 1:
        edges[0] = centers[0] / math.sqrt(2.0)
        edges[1] = centers[0] * math.sqrt(2.0)
        return edges
    midpoints = np.power(2.0, 0.5 * (log_widths[:-1] + log_widths[1:]))
    edges[1:-1] = midpoints
    edges[0] = np.power(2.0, log_widths[0] - 0.5 * (log_widths[1] - log_widths[0]))
    edges[-1] = np.power(2.0, log_widths[-1] + 0.5 * (log_widths[-1] - log_widths[-2]))
    return edges


def linear_edges(values: list[int]) -> np.ndarray:
    centers = np.asarray(values, dtype=np.float64)
    edges = np.empty(len(values) + 1, dtype=np.float64)
    if len(values) == 1:
        edges[0] = centers[0] - 0.5
        edges[1] = centers[0] + 0.5
        return edges
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return edges


def architecture_coords(item: dict[str, object]) -> tuple[int, int]:
    return int(item["arch_width"]), int(item["arch_depth"])


def magnitude_abs_gap(item: dict[str, object]) -> float:
    mag_error = magnitude_last1_test_error(item)
    if math.isnan(mag_error):
        return float("nan")
    return abs(mag_error - float(item["test_error"]))


def build_overlap_matrices(
    rows: list[dict[str, object]],
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    sign_values: dict[tuple[int, int], list[float]] = {}
    mag_values: dict[tuple[int, int], list[float]] = {}

    for item in rows:
        sign_value = float(abs_gate_gap(item))
        mag_value = float(magnitude_abs_gap(item))
        if math.isnan(sign_value) or math.isnan(mag_value):
            continue
        width, depth = architecture_coords(item)
        key = (depth, width)
        sign_values.setdefault(key, []).append(sign_value)
        mag_values.setdefault(key, []).append(mag_value)

    overlap = sorted(set(sign_values) & set(mag_values))
    if not overlap:
        raise ValueError("No overlapping sign/magnitude coordinates found")

    depths = sorted({depth for depth, _width in overlap})
    widths = sorted({width for _depth, width in overlap})
    sign_matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    mag_matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)

    for depth, width in overlap:
        row_index = depths.index(depth)
        col_index = widths.index(width)
        sign_matrix[row_index, col_index] = float(np.mean(sign_values[(depth, width)]))
        mag_matrix[row_index, col_index] = float(np.mean(mag_values[(depth, width)]))

    valid_cols = [
        index
        for index in range(len(widths))
        if not (np.isnan(sign_matrix[:, index]).all() or np.isnan(mag_matrix[:, index]).all())
    ]
    valid_rows = [
        index
        for index in range(len(depths))
        if not (np.isnan(sign_matrix[index, :]).all() or np.isnan(mag_matrix[index, :]).all())
    ]
    sign_matrix = sign_matrix[np.ix_(valid_rows, valid_cols)]
    mag_matrix = mag_matrix[np.ix_(valid_rows, valid_cols)]
    filtered_widths = [widths[index] for index in valid_cols]
    filtered_depths = [depths[index] for index in valid_rows]
    return mag_matrix, sign_matrix, filtered_widths, filtered_depths


def save_figure_with_svg(fig: plt.Figure, output_path: Path, *, dpi: int = 220) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    fig.savefig(output_path.with_suffix(".svg"))


def render_comparison_heatmaps(
    entries: list[tuple[str, np.ndarray, np.ndarray, list[int], list[int]]],
    *,
    output_path: Path,
    activation: str,
    dataset: str,
    subset_size: int | None,
) -> None:
    norm = colors.LogNorm(vmin=HEATMAP_LOG_VMIN, vmax=HEATMAP_LOG_VMAX, clip=True)
    cmap = colors.LinearSegmentedColormap.from_list("lavender_teal_forest", HEATMAP_CMAP_COLORS).copy()
    cmap.set_bad("#E6E6E6")

    apply(theme="light", serif=True)
    fig, axes = plt.subplots(
        nrows=len(entries),
        ncols=2,
        figsize=(13.4, 6.1),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.09, right=0.9, bottom=0.11, top=0.9, hspace=0.18, wspace=0.1)

    image = None
    for row_index, (family_label, mag_matrix, sign_matrix, widths, depths) in enumerate(entries):
        x_edges = geometric_edges(widths)
        y_edges = linear_edges(depths)
        for col_index, (matrix, title) in enumerate(
            [
                (mag_matrix, "Magnitude kNN"),
                (sign_matrix, "Sign kNN"),
            ]
        ):
            ax = axes[row_index, col_index]
            image = ax.pcolormesh(
                x_edges,
                y_edges,
                np.ma.masked_invalid(matrix),
                cmap=cmap,
                norm=norm,
                shading="flat",
            )
            ax.set_xscale("log", base=2)
            ax.set_xlim(x_edges[0], x_edges[-1])
            ax.set_ylim(y_edges[0], y_edges[-1])
            ax.set_xticks(widths)
            ax.set_xticklabels([str(width) for width in widths], fontsize=TICK_LABEL_FONT_SIZE)
            ax.set_yticks(depths)
            ax.set_yticklabels([str(depth) for depth in depths], fontsize=TICK_LABEL_FONT_SIZE)
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.set_box_aspect(0.34)
            ax.set_facecolor("#F4F4F4")
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
            ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=1.0, length=4)
            if col_index == 0:
                ax.set_ylabel(f"{FAMILY_DISPLAY[family_label]}\nDepth", fontsize=AXIS_LABEL_FONT_SIZE)
            else:
                ax.set_ylabel("")
            if row_index == 0:
                ax.set_title(title, fontsize=TITLE_FONT_SIZE)

    axes[-1, 0].set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
    axes[-1, 1].set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
    fig.suptitle(
        f"{DATASET_DISPLAY.get(dataset, dataset)} | {ACTIVATION_DISPLAY.get(activation, activation)} | "
        r"$|$kNN test error $-$ model test error$|$"
        + (
            f" | subset={subset_size:,}" if subset_size is not None else ""
        ),
        fontsize=TITLE_FONT_SIZE,
    )

    if image is None:
        raise ValueError("Failed to render any heatmap panels")

    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.98, pad=0.015)
    cbar.set_label(r"$|$kNN test error $-$ model test error$|$", fontsize=COLORBAR_FONT_SIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    save_figure_with_svg(fig, output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot stacked family heatmaps comparing magnitude and sign kNN error gaps."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--activation", type=str, default="silu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    results = load_results(input_path)
    dataset = str(args.dataset).lower()
    activation = str(args.activation).lower()
    subset_size = select_subset_size(results, dataset, args.subset_size)
    filtered = [
        item
        for item in results
        if str(item.get("dataset")) == dataset
        and int(item.get("subset_size", -1)) == subset_size
        and str(item.get("activation")) == activation
    ]
    if not filtered:
        raise ValueError(f"No rows available for dataset='{dataset}', activation='{activation}', subset_size={subset_size}")

    entries: list[tuple[str, np.ndarray, np.ndarray, list[int], list[int]]] = []
    for family_label, family_names in present_families(filtered):
        family_rows = [item for item in filtered if str(item.get("family")) in family_names]
        if not family_rows:
            continue
        mag_matrix, sign_matrix, widths, depths = build_overlap_matrices(family_rows)
        entries.append((family_label, mag_matrix, sign_matrix, widths, depths))

    render_comparison_heatmaps(
        entries,
        output_path=args.output,
        activation=activation,
        dataset=dataset,
        subset_size=subset_size,
    )


if __name__ == "__main__":
    main()
