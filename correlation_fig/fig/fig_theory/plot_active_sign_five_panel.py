from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors


THIS_FILE = Path(__file__).resolve()
for candidate in [THIS_FILE.parent, *THIS_FILE.parents]:
    if (candidate / "plot_family_metric_heatmaps.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from plot_family_metric_heatmaps import architecture_coords, load_results, resolve_input_path, select_subset_size
from slim_plotter import apply


DEFAULT_INPUT = Path("/home/goring/path_gen_bound/correlation_fig/results_0904_heat_ffnn_silu2/correlation_results_gelu.json")
DEFAULT_OUTPUT = THIS_FILE.with_name("ffnn_avg_metric_panel_abcdfg_silu2_seed0_square.svg")
TITLE_FONT_SIZE = 15
SUBPLOT_TITLE_FONT_SIZE = 12
AXIS_LABEL_FONT_SIZE = 11
TICK_LABEL_FONT_SIZE = 9
COLORBAR_FONT_SIZE = 10
MARKER_SIZE = 3.2
LINE_WIDTH = 1.6


def sparse_width_ticks(widths: list[int]) -> list[int]:
    if len(widths) <= 8:
        return widths
    chosen = widths[::2]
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
    raise ValueError(f"Unsupported dataset '{dataset}'")


def ffnn_interpolation_threshold_width(depth: int, subset_size: int, input_dim: int, num_classes: int) -> float | None:
    target = float(subset_size)
    if target <= 0.0 or int(depth) <= 0:
        return None

    if int(depth) == 1:
        linear_coeff = float(input_dim + num_classes + 1)
        return target / linear_coeff if linear_coeff > 0.0 else None

    a = float(depth - 1)
    b = float(input_dim + num_classes + depth)
    c = float(num_classes - target)
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    return (-b + math.sqrt(discriminant)) / (2.0 * a)


def atlas_value(row: dict[str, object], key: str) -> float:
    gate_atlas = row.get("gate_atlas")
    if not isinstance(gate_atlas, dict):
        return float("nan")
    feature_payload = gate_atlas.get("default")
    if not isinstance(feature_payload, dict):
        return float("nan")
    last_layer_payload = feature_payload.get("last_1")
    if not isinstance(last_layer_payload, dict):
        return float("nan")
    value = last_layer_payload.get(key)
    if value is None:
        return float("nan")
    return float(value)


def within_class_hamming(row: dict[str, object]) -> float:
    return atlas_value(row, "mean_within_class_hamming")


def num_active_bits(row: dict[str, object]) -> float:
    return atlas_value(row, "num_active_bits")


def full_sign_knn_accuracy(row: dict[str, object]) -> float:
    return atlas_value(row, "full_sign_knn_accuracy")


def active_only_sign_knn_accuracy(row: dict[str, object]) -> float:
    return atlas_value(row, "active_only_sign_knn_accuracy")


def active_mean_var_c(row: dict[str, object]) -> float:
    return atlas_value(row, "active_mean_var_c")


def atlas_threshold_sweep(row: dict[str, object]) -> list[dict[str, object]]:
    gate_atlas = row.get("gate_atlas")
    if not isinstance(gate_atlas, dict):
        return []
    feature_payload = gate_atlas.get("default")
    if not isinstance(feature_payload, dict):
        return []
    last_layer_payload = feature_payload.get("last_1")
    if not isinstance(last_layer_payload, dict):
        return []
    sweep = last_layer_payload.get("active_entropy_threshold_sweep")
    if not isinstance(sweep, list):
        return []
    return [entry for entry in sweep if isinstance(entry, dict)]


def threshold_sweep_metric(row: dict[str, object], sweep_index: int, key: str) -> float:
    sweep = atlas_threshold_sweep(row)
    if sweep_index < 0 or sweep_index >= len(sweep):
        return float("nan")
    value = sweep[sweep_index].get(key)
    if value is None:
        return float("nan")
    return float(value)


def threshold_sweep_values(rows: list[dict[str, object]]) -> list[float]:
    for row in rows:
        sweep = atlas_threshold_sweep(row)
        if sweep:
            return [float(entry["entropy_threshold_bits"]) for entry in sweep if "entropy_threshold_bits" in entry]
    return []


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
    input_path: Path,
    *,
    family: str,
    dataset: str,
    activation: str,
    subset_size: int | None,
) -> tuple[list[dict[str, object]], int]:
    resolved = resolve_input_path(input_path)
    rows = load_results(resolved)
    chosen_subset_size = select_subset_size(rows, dataset, subset_size)
    filtered = [
        item
        for item in rows
        if str(item.get("family")) == family
        and str(item.get("dataset")) == dataset
        and str(item.get("activation")) == activation
        and int(item.get("subset_size", -1)) == chosen_subset_size
    ]
    if not filtered:
        raise ValueError(
            f"No rows found for family='{family}', dataset='{dataset}', activation='{activation}', "
            f"subset_size={chosen_subset_size}"
        )
    return filtered, chosen_subset_size


def plot_depth_curves(
    ax: plt.Axes,
    *,
    widths: list[int],
    depths: list[int],
    means_by_depth: dict[int, np.ndarray],
    stds_by_depth: dict[int, np.ndarray],
    depth_cmap: colors.Colormap,
    depth_norm: colors.Normalize,
    ylabel: str,
    title: str,
    vertical_line_x: float | None = None,
    interpolation_thresholds: dict[int, float] | None = None,
    y_log: bool = False,
) -> None:
    ax.set_box_aspect(1)
    for depth in depths:
        color = depth_cmap(depth_norm(depth))
        mean_values = means_by_depth[depth]
        std_values = stds_by_depth[depth]
        valid_mask = np.isfinite(mean_values)
        if y_log:
            valid_mask &= mean_values > 0.0
        if not np.any(valid_mask):
            continue
        width_values = np.asarray(widths, dtype=np.float64)[valid_mask]
        mean_array = mean_values[valid_mask]
        std_array = np.nan_to_num(std_values[valid_mask], nan=0.0)
        ax.fill_between(
            width_values,
            mean_array - std_array,
            mean_array + std_array,
            color=color,
            alpha=0.12,
            linewidth=0.0,
        )
        ax.plot(
            width_values,
            mean_array,
            color=color,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
        )

    if vertical_line_x is not None:
        ax.axvline(vertical_line_x, color="#6C6C6C", linestyle="--", linewidth=1.2, alpha=0.9)
    if interpolation_thresholds:
        for depth, threshold_width in interpolation_thresholds.items():
            ax.axvline(
                threshold_width,
                color=depth_cmap(depth_norm(depth)),
                linestyle="--",
                linewidth=1.0,
                alpha=0.55,
                zorder=1,
            )

    ax.set_xscale("log", base=2)
    if y_log:
        ax.set_yscale("log")
    ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=SUBPLOT_TITLE_FONT_SIZE)
    shown_widths = sparse_width_ticks(widths)
    ax.set_xticks(shown_widths)
    ax.set_xticklabels([str(width) for width in shown_widths], fontsize=TICK_LABEL_FONT_SIZE)
    ax.tick_params(axis="both", which="major", width=1.0, length=4, labelsize=TICK_LABEL_FONT_SIZE)
    ax.grid(True, which="major", alpha=0.22)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def render_five_panel(
    rows: list[dict[str, object]],
    *,
    family: str,
    dataset: str,
    activation: str,
    subset_size: int,
    output_path: Path,
) -> None:
    widths_ham, depths_ham, hamming_means, hamming_stds = aggregate_width_curves_by_depth(
        rows,
        value_fn=within_class_hamming,
    )
    widths_active, depths_active, active_means, active_stds = aggregate_width_curves_by_depth(
        rows,
        value_fn=num_active_bits,
    )
    widths_varc, depths_varc, varc_means, varc_stds = aggregate_width_curves_by_depth(
        rows,
        value_fn=active_mean_var_c,
    )
    sweep_thresholds = threshold_sweep_values(rows)
    if not widths_ham or not depths_ham:
        raise ValueError("No valid Hamming values found")

    all_depths = sorted({*depths_ham, *depths_active, *depths_varc})
    if not all_depths:
        raise ValueError("No depth values found")

    interpolation_thresholds: dict[int, float] = {}
    if family == "ffnn":
        input_dim, num_classes = dataset_model_metadata(dataset)
        for depth in depths_ham:
            threshold_width = ffnn_interpolation_threshold_width(
                depth=depth,
                subset_size=subset_size,
                input_dim=input_dim,
                num_classes=num_classes,
            )
            if threshold_width is not None and threshold_width > 0.0:
                interpolation_thresholds[depth] = float(threshold_width)

    scatter_full = []
    scatter_active = []
    scatter_depths = []
    for item in rows:
        full_value = float(full_sign_knn_accuracy(item))
        active_value = float(active_only_sign_knn_accuracy(item))
        width, depth = architecture_coords(item)
        if math.isnan(full_value) or math.isnan(active_value):
            continue
        scatter_full.append(full_value)
        scatter_active.append(active_value)
        scatter_depths.append(depth)

    if not scatter_full:
        raise ValueError("No valid active-only/full sign-kNN scatter values found")

    apply(theme="light", serif=True)
    fig = plt.figure(figsize=(23.5, 6.0))
    outer = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 2.15], wspace=0.34)
    axes_flat = [fig.add_subplot(outer[0, index]) for index in range(5)]
    threshold_grid = outer[0, 5].subgridspec(2, 5, wspace=0.08, hspace=0.16)
    threshold_axes = [fig.add_subplot(threshold_grid[row, col]) for row in range(2) for col in range(5)]
    fig.subplots_adjust(left=0.045, right=0.93, bottom=0.18, top=0.83)

    depth_norm = colors.Normalize(vmin=min(all_depths), vmax=max(all_depths))
    depth_cmap = plt.get_cmap("viridis")

    plot_depth_curves(
        axes_flat[0],
        widths=widths_ham,
        depths=depths_ham,
        means_by_depth=hamming_means,
        stds_by_depth=hamming_stds,
        depth_cmap=depth_cmap,
        depth_norm=depth_norm,
        ylabel="Mean within-class Hamming",
        title="(a) Within-class Hamming",
        vertical_line_x=64.0,
    )
    plot_depth_curves(
        axes_flat[1],
        widths=widths_active,
        depths=depths_active,
        means_by_depth=active_means,
        stds_by_depth=active_stds,
        depth_cmap=depth_cmap,
        depth_norm=depth_norm,
        ylabel="Active bits",
        title="(b) Active bits vs width",
        y_log=True,
    )

    scatter_ax = axes_flat[2]
    scatter_ax.set_box_aspect(1)
    point_colors = [depth_cmap(depth_norm(depth)) for depth in scatter_depths]
    scatter_ax.scatter(
        scatter_full,
        scatter_active,
        c=point_colors,
        s=32,
        alpha=0.85,
        edgecolors="none",
    )
    scatter_ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#7A7A7A", linewidth=1.2)
    scatter_ax.set_xlim(0.0, 1.0)
    scatter_ax.set_ylim(0.0, 1.0)
    scatter_ax.set_xlabel("Full sign-kNN accuracy", fontsize=AXIS_LABEL_FONT_SIZE)
    scatter_ax.set_ylabel("Active-only sign-kNN accuracy", fontsize=AXIS_LABEL_FONT_SIZE)
    scatter_ax.set_title("(c) Active-only vs full sign-kNN", fontsize=SUBPLOT_TITLE_FONT_SIZE)
    scatter_ax.tick_params(axis="both", which="major", width=1.0, length=4, labelsize=TICK_LABEL_FONT_SIZE)
    scatter_ax.grid(True, which="major", alpha=0.22)
    for spine in scatter_ax.spines.values():
        spine.set_linewidth(1.0)

    plot_depth_curves(
        axes_flat[3],
        widths=widths_varc,
        depths=depths_varc,
        means_by_depth=varc_means,
        stds_by_depth=varc_stds,
        depth_cmap=depth_cmap,
        depth_norm=depth_norm,
        ylabel=r"Active mean per-bit Var$_c$",
        title=r"(d) Active-only mean Var$_c$",
    )
    plot_depth_curves(
        axes_flat[4],
        widths=widths_ham,
        depths=depths_ham,
        means_by_depth=hamming_means,
        stds_by_depth=hamming_stds,
        depth_cmap=depth_cmap,
        depth_norm=depth_norm,
        ylabel="Mean within-class Hamming",
        title="(f) Existing panel-f style",
        interpolation_thresholds=interpolation_thresholds,
    )

    for ax in threshold_axes:
        ax.set_visible(False)
    for sweep_index, threshold_value in enumerate(sweep_thresholds[: len(threshold_axes)]):
        ax = threshold_axes[sweep_index]
        ax.set_visible(True)
        widths_sweep, depths_sweep, means_sweep, _ = aggregate_width_curves_by_depth(
            rows,
            value_fn=lambda item, sweep_index=sweep_index: threshold_sweep_metric(
                item,
                sweep_index,
                "num_informative_active_bits",
            ),
        )
        ax.set_box_aspect(1)
        for depth in depths_sweep:
            color = depth_cmap(depth_norm(depth))
            mean_values = means_sweep[depth]
            valid_mask = np.isfinite(mean_values) & (mean_values > 0.0)
            if not np.any(valid_mask):
                continue
            width_values = np.asarray(widths_sweep, dtype=np.float64)[valid_mask]
            mean_array = mean_values[valid_mask]
            ax.plot(
                width_values,
                mean_array,
                color=color,
                linewidth=1.15,
                alpha=0.95,
                marker="o",
                markersize=2.6,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, which="major", alpha=0.18)
        ax.tick_params(axis="both", which="major", width=0.8, length=2.5, labelsize=6.5, pad=1.5)
        shown_widths = [widths_sweep[0], widths_sweep[-1]] if len(widths_sweep) >= 2 else widths_sweep
        ax.set_xticks(shown_widths)
        ax.set_xticklabels([str(int(width)) for width in shown_widths], fontsize=6.5)
        if sweep_index % 5 != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Bits", fontsize=7)
        ax.set_title(f"{threshold_value:.3f}", fontsize=7, pad=2.5)
        if sweep_index >= 5:
            ax.set_xlabel("W", fontsize=7, labelpad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    if sweep_thresholds:
        threshold_axes[0].text(
            -0.08,
            1.28,
            "(g) Informative active bits across entropy thresholds",
            transform=threshold_axes[0].transAxes,
            fontsize=SUBPLOT_TITLE_FONT_SIZE,
            ha="left",
            va="bottom",
        )
        threshold_axes[0].text(
            2.75,
            1.18,
            r"threshold $H_j$",
            transform=threshold_axes[0].transAxes,
            fontsize=AXIS_LABEL_FONT_SIZE - 1,
            ha="center",
            va="bottom",
        )

    depth_sm = plt.cm.ScalarMappable(norm=depth_norm, cmap=depth_cmap)
    depth_sm.set_array([])
    depth_cbar = fig.colorbar(depth_sm, ax=[*axes_flat, *threshold_axes], fraction=0.025, pad=0.01)
    depth_cbar.set_label("Depth", fontsize=COLORBAR_FONT_SIZE)
    depth_cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    fig.suptitle(
        f"FFNN | {dataset.upper()} | {activation} | subset={subset_size:,}",
        fontsize=TITLE_FONT_SIZE,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render active-sign panels (a,b,c,d) next to panel (f).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--family", type=str, default="ffnn")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--activation", type=str, default="silu")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows, subset_size = collect_filtered_rows(
        args.input,
        family=str(args.family),
        dataset=str(args.dataset).lower(),
        activation=str(args.activation).lower(),
        subset_size=args.subset_size,
    )
    render_five_panel(
        rows,
        family=str(args.family),
        dataset=str(args.dataset).lower(),
        activation=str(args.activation).lower(),
        subset_size=subset_size,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
