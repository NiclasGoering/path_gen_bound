from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.ticker import FixedLocator, FuncFormatter

THIS_FILE = Path(__file__).resolve()
for candidate in [THIS_FILE.parent, *THIS_FILE.parents]:
    if (candidate / "plot_family_metric_heatmaps.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from plot_family_metric_heatmaps import (
    abs_gate_gap,
    architecture_coords,
    epsilon_1_true,
    load_results,
    resolve_input_path,
    select_subset_size,
    z1_median,
)
from slim_plotter import apply


DEFAULT_INPUTS = [
    Path("/home/goring/path_gen_bound/correlation_fig/results_0404_heat_ffnn"),
    Path("/home/goring/path_gen_bound/correlation_fig/results_0404_heat_ffnn_s1"),
]
DEFAULT_OUTPUT = THIS_FILE.with_name("ffnn_avg_metric_triptych.svg")
FAMILY_DISPLAY = {
    "ffnn": "FFNN",
    "resnet18": "ResNet18",
    "resnet18_scaled": "ResNet18",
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
TITLE_FONT_SIZE = 15
SUBPLOT_TITLE_FONT_SIZE = 13
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 10
COLORBAR_FONT_SIZE = 11
SHARED_LOG_VMIN = 5.0e-3
SHARED_LOG_VMAX = 1.0
Z1_LOG_VMAX = 2.4
HEATMAP_CMAP_COLORS = [
    "#EBE6FA",
    "#C8D7F0",
    "#8CC8D7",
    "#41B4B4",
    "#1E8C8C",
    "#0F5F64",
    "#052D32",
]


def sparse_width_ticks(widths: list[int]) -> list[int]:
    if len(widths) <= 8:
        return widths
    step = 2
    chosen = widths[::step]
    if chosen[-1] != widths[-1]:
        chosen.append(widths[-1])
    return chosen


def dataset_model_metadata(dataset: str) -> tuple[int, int]:
    normalized = str(dataset).lower()
    if normalized == "mnist":
        return 28 * 28, 10
    if normalized == "cifar10":
        return 32 * 32 * 3, 10
    if normalized == "cifar100":
        return 32 * 32 * 3, 100
    raise ValueError(f"Unsupported dataset '{dataset}' for parameter-threshold overlay")


def ffnn_parameter_count(width: float, depth: int, input_dim: int, num_classes: int) -> float:
    hidden_width = float(width)
    hidden_depth = int(depth)
    if hidden_depth <= 0:
        return float(input_dim * num_classes + num_classes)
    first_layer = (float(input_dim) + 1.0) * hidden_width
    hidden_layers = max(hidden_depth - 1, 0) * (hidden_width + 1.0) * hidden_width
    output_layer = (hidden_width + 1.0) * float(num_classes)
    return first_layer + hidden_layers + output_layer


def ffnn_interpolation_threshold_width(depth: int, subset_size: int, input_dim: int, num_classes: int) -> float | None:
    target = float(subset_size)
    if target <= 0.0:
        return None
    if int(depth) <= 0:
        return None

    if int(depth) == 1:
        linear_coeff = float(input_dim + num_classes + 1)
        if linear_coeff <= 0.0:
            return None
        return target / linear_coeff

    a = float(depth - 1)
    b = float(input_dim + num_classes + depth)
    c = float(num_classes - target)
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    return (-b + math.sqrt(discriminant)) / (2.0 * a)


def within_class_hamming(row: dict[str, object]) -> float:
    gate_atlas = row.get("gate_atlas")
    if not isinstance(gate_atlas, dict):
        return float("nan")
    feature_payload = gate_atlas.get("default")
    if not isinstance(feature_payload, dict):
        return float("nan")
    last_layer_payload = feature_payload.get("last_1")
    if not isinstance(last_layer_payload, dict):
        return float("nan")
    value = last_layer_payload.get("mean_within_class_hamming")
    if value is None:
        return float("nan")
    return float(value)


def aggregate_matrix(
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
        matrix[depths.index(depth), widths.index(width)] = float(np.mean(values))
    return matrix, widths, depths


def aggregate_width_curves_by_depth(
    rows: list[dict[str, object]],
    value_fn: Callable[[dict[str, object]], float],
) -> tuple[list[int], list[int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    grouped: dict[tuple[int, int], list[float]] = {}
    for item in rows:
        value = float(value_fn(item))
        if math.isnan(value):
            continue
        width, depth = architecture_coords(item)
        grouped.setdefault((depth, width), []).append(value)

    depths = sorted({depth for depth, _width in grouped})
    widths = sorted({width for _depth, width in grouped})
    means_by_depth: dict[int, np.ndarray] = {}
    stds_by_depth: dict[int, np.ndarray] = {}
    for depth in depths:
        mean_values: list[float] = []
        std_values: list[float] = []
        for width in widths:
            values = grouped.get((depth, width), [])
            if not values:
                mean_values.append(float("nan"))
                std_values.append(float("nan"))
                continue
            mean_values.append(float(np.mean(values)))
            std_values.append(float(np.std(values)))
        means_by_depth[depth] = np.asarray(mean_values, dtype=np.float64)
        stds_by_depth[depth] = np.asarray(std_values, dtype=np.float64)
    return widths, depths, means_by_depth, stds_by_depth


def collect_filtered_rows(
    inputs: list[Path],
    *,
    family: str,
    dataset: str,
    activation: str,
    subset_size: int | None,
) -> tuple[list[dict[str, object]], int]:
    all_rows: list[dict[str, object]] = []
    chosen_subset_size = subset_size

    for input_path in inputs:
        resolved = resolve_input_path(input_path)
        rows = load_results(resolved)
        if chosen_subset_size is None:
            chosen_subset_size = select_subset_size(rows, dataset, subset_size)
        filtered = [
            item
            for item in rows
            if str(item.get("family")) == family
            and str(item.get("dataset")) == dataset
            and str(item.get("activation")) == activation
            and int(item.get("subset_size", -1)) == chosen_subset_size
        ]
        all_rows.extend(filtered)

    if not all_rows:
        raise ValueError(
            f"No rows found for family='{family}', dataset='{dataset}', activation='{activation}', "
            f"subset_size={chosen_subset_size}"
        )
    if chosen_subset_size is None:
        raise ValueError("Failed to resolve subset_size")

    return all_rows, chosen_subset_size


def metric_specs() -> list[tuple[str, str, Callable[[dict[str, object]], float], colors.Normalize | None]]:
    return [
        (
            "difference",
            r"$|$gate-kNN error $-$ test error$|$",
            abs_gate_gap,
            colors.LogNorm(vmin=SHARED_LOG_VMIN, vmax=SHARED_LOG_VMAX, clip=True),
        ),
        (
            "Z1",
            r"$Z_1$ median",
            z1_median,
            colors.LogNorm(vmin=SHARED_LOG_VMIN, vmax=Z1_LOG_VMAX, clip=True),
        ),
        (
            "epsilon1",
            r"$\varepsilon_1$",
            epsilon_1_true,
            colors.Normalize(vmin=0.0, vmax=1.0),
        ),
    ]


def render_triptych(
    rows: list[dict[str, object]],
    *,
    family: str,
    dataset: str,
    activation: str,
    subset_size: int,
    n_inputs: int,
    output_path: Path,
) -> None:
    specs = metric_specs()
    matrices: list[tuple[str, str, np.ndarray, list[int], list[int], colors.Normalize | None]] = []
    for slug, title, value_fn, norm in specs:
        matrix, widths, depths = aggregate_matrix(rows, value_fn=value_fn)
        if matrix.size == 0 or np.isnan(matrix).all():
            raise ValueError(f"No valid values found for metric '{slug}'")
        matrices.append((slug, title, matrix, widths, depths, norm))

    scatter_x = []
    scatter_y = []
    for item in rows:
        x_value = float(z1_median(item))
        y_value = float(epsilon_1_true(item))
        if math.isnan(x_value) or math.isnan(y_value) or y_value <= 0.0:
            continue
        scatter_x.append(x_value)
        scatter_y.append(y_value)
    if not scatter_x:
        raise ValueError("No valid values found for scatter panel")

    apply(theme="light", serif=True)
    fig, axes = plt.subplots(1, len(matrices) + 1, figsize=(12.6, 3.6), squeeze=False)
    axes_flat = axes[0]
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.18, top=0.78, wspace=0.42)

    cmap = colors.LinearSegmentedColormap.from_list("lavender_teal_forest", HEATMAP_CMAP_COLORS).copy()
    cmap.set_bad("#E6E6E6")

    for ax, (_slug, title, matrix, widths, depths, norm), panel_label in zip(
        axes_flat[: len(matrices)],
        matrices,
        ["(a)", "(b)", "(c)"],
        strict=True,
    ):
        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap=cmap,
            norm=norm,
            aspect="auto",
            origin="lower",
        )
        ax.set_box_aspect(1)
        shown_widths = sparse_width_ticks(widths)
        ax.set_xticks([widths.index(width) for width in shown_widths])
        ax.set_xticklabels([str(width) for width in shown_widths], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_yticks(np.arange(len(depths)))
        ax.set_yticklabels([str(depth) for depth in depths], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_title(f"{panel_label} {title}", fontsize=SUBPLOT_TITLE_FONT_SIZE)
        ax.tick_params(axis="both", which="major", width=1.0, length=4, labelsize=TICK_LABEL_FONT_SIZE)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

        cbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.03)
        if _slug == "Z1":
            z1_ticks = [SHARED_LOG_VMIN, 1.0e-2, 1.0e-1, 1.0, Z1_LOG_VMAX]
            cbar.locator = FixedLocator(z1_ticks)
            cbar.formatter = FuncFormatter(
                lambda value, _pos: "2.4" if np.isclose(value, Z1_LOG_VMAX) else f"{value:g}"
            )
            cbar.update_ticks()
        cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
        cbar.set_label(title, fontsize=COLORBAR_FONT_SIZE)

    axes_flat[0].set_ylabel("Depth", fontsize=AXIS_LABEL_FONT_SIZE)
    for ax in axes_flat[1:len(matrices)]:
        ax.set_yticklabels([])

    scatter_ax = axes_flat[len(matrices)]
    scatter_ax.set_box_aspect(1)
    scatter_ax.scatter(
        scatter_x,
        scatter_y,
        s=18,
        color="black",
        alpha=0.65,
        linewidths=0.0,
        label="all models",
    )
    x_max = max(scatter_x)
    x_grid = np.linspace(0.0, x_max, 512)
    theory = np.minimum(1.0, 18.0 * np.exp(-0.5 * x_grid**2))
    theory = np.clip(theory, 1.0e-6, 1.0)
    scatter_ax.plot(
        x_grid,
        theory,
        color="#C23B22",
        linewidth=1.8,
        label=r"$18 e^{-Z_1^2/2}$",
    )
    scatter_ax.set_yscale("log")
    scatter_ax.set_ylim(5.0e-3, 1.0)
    scatter_ax.set_xlim(0.0, x_max * 1.03)
    scatter_ax.set_xlabel(r"$Z_1$", fontsize=AXIS_LABEL_FONT_SIZE)
    scatter_ax.set_ylabel(r"$\varepsilon_1$", fontsize=AXIS_LABEL_FONT_SIZE)
    scatter_ax.set_title(r"(d) $Z_1$ vs $\varepsilon_1$", fontsize=SUBPLOT_TITLE_FONT_SIZE)
    scatter_ax.tick_params(axis="both", which="major", width=1.0, length=4, labelsize=TICK_LABEL_FONT_SIZE)
    for spine in scatter_ax.spines.values():
        spine.set_linewidth(1.0)
    scatter_ax.legend(loc="lower left", frameon=False, fontsize=9, handlelength=1.8)

    fig.suptitle(
        f"{FAMILY_DISPLAY.get(family, family)} | {DATASET_DISPLAY.get(dataset, dataset)} | "
        f"{ACTIVATION_DISPLAY.get(activation, activation)} | subset={subset_size:,}",
        fontsize=TITLE_FONT_SIZE,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Delta_sgn, Z1, and varepsilon_1 heatmaps plus a Z1 vs varepsilon_1 scatter."
    )
    parser.add_argument("--inputs", type=Path, nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument("--family", type=str, default="ffnn")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--activation", type=str, default="silu")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    family = str(args.family)
    dataset = str(args.dataset).lower()
    activation = str(args.activation).lower()

    rows, subset_size = collect_filtered_rows(
        list(args.inputs),
        family=family,
        dataset=dataset,
        activation=activation,
        subset_size=args.subset_size,
    )
    render_triptych(
        rows,
        family=family,
        dataset=dataset,
        activation=activation,
        subset_size=subset_size,
        n_inputs=len(args.inputs),
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
