from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, patches, ticker

THIS_FILE = Path(__file__).resolve()
for candidate in [THIS_FILE.parent, *THIS_FILE.parents]:
    if (candidate / "plot_family_metric_heatmaps.py").exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from plot_family_metric_heatmaps import (
    abs_gate_gap,
    build_matrix,
    load_results,
    present_families,
    resolve_input_path,
    select_subset_size,
)
from slim_plotter import apply


DEFAULT_INPUTS = [
    Path("/home/goring/path_gen_bound/correlation_fig/results_0404_heat_ffnn"),
    Path("/home/goring/path_gen_bound/correlation_fig/results_0504_heat_res_fixed"),
    Path("/home/goring/path_gen_bound/correlation_fig/results_0404_heat_vit"),
]
DEFAULT_FFNN_INPUT = DEFAULT_INPUTS[0]
DEFAULT_RESNET_INPUT = DEFAULT_INPUTS[1]
DEFAULT_FFNN_SILU_SEED_INPUT = Path(
    "/home/goring/path_gen_bound/correlation_fig/results_0404_heat_ffnn_seeds"
)
DEFAULT_RESNET_EXTRA_INPUTS = [
    Path("/home/goring/path_gen_bound/correlation_fig/results_0504_heat_res2/correlation_results_silu.json"),
]
LEGACY_RESNET_INPUTS = [
    Path("/home/goring/path_gen_bound/correlation_fig/results_0504_heat_res_fixed"),
    Path("/home/goring/path_gen_bound/correlation_fig/results_0404_heat_res"),
    *DEFAULT_RESNET_EXTRA_INPUTS,
]
DEFAULT_OUTPUT = THIS_FILE.with_name("stacked_abs_last_layer_sign_knn_minus_test_error_silu_logwidth_inferno.png")
DEFAULT_PHASE_OUTPUT = THIS_FILE.with_name("stacked_abs_last_layer_sign_knn_minus_test_error_silu_phase_bw.png")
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
DEFAULT_PHASE_THRESHOLD = 1.0e-1
HEATMAP_CMAP_COLORS = [
    "#EBE6FA",
    "#C8D7F0",
    "#8CC8D7",
    "#41B4B4",
    "#1E8C8C",
    "#0F5F64",
    "#052D32",
]
SHARED_SIGN_DIM_WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
RESNET_MATCHED_RAW_WIDTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DEFAULT_DEPTHS = list(range(1, 13))
EXCLUDED_DISPLAY_WIDTHS = {4096}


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


def family_rows_from_inputs(
    input_paths: list[Path],
    *,
    dataset: str,
    subset_size: int | None,
    activation: str,
) -> tuple[str, np.ndarray, list[int], list[int]]:
    resolved_paths = [resolve_input_path(path) for path in input_paths]
    results: list[dict[str, object]] = []
    for input_path, resolved_path in zip(input_paths, resolved_paths, strict=True):
        if input_path.is_dir():
            runs_dir = input_path / f"correlation_results_{activation}" / "runs"
            run_files = sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []
            if run_files:
                for run_file in run_files:
                    payload = json.loads(run_file.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        results.append(payload)
                continue
        results.extend(load_results(resolved_path))

    chosen_subset_size = select_subset_size(results, dataset, subset_size)
    filtered = [
        item
        for item in results
        if str(item.get("dataset")) == dataset
        and int(item.get("subset_size", -1)) == chosen_subset_size
        and str(item.get("activation")) == activation
    ]
    if not filtered:
        raise ValueError(
            f"No rows available in {resolved_paths} for dataset='{dataset}', activation='{activation}', "
            f"and subset_size={chosen_subset_size}"
        )

    families = present_families(filtered)
    if len(families) != 1:
        raise ValueError(
            f"Expected exactly one family in {resolved_paths}, found {[label for label, _names in families]}"
        )
    family_label, family_names = families[0]
    family_filtered = [item for item in filtered if str(item.get("family")) in family_names]
    matrix, widths, depths = build_matrix(family_filtered, value_fn=abs_gate_gap)
    if matrix.size == 0 or np.isnan(matrix).all():
        raise ValueError(f"No valid metric values found in {resolved_paths}")
    return family_label, matrix, widths, depths


def resolve_seed_averaged_input(input_path: Path, *, activation: str) -> Path:
    if activation != "silu" or not DEFAULT_FFNN_SILU_SEED_INPUT.exists():
        return input_path

    resolved_input = resolve_input_path(input_path)
    resolved_default_ffnn = resolve_input_path(DEFAULT_FFNN_INPUT)
    if resolved_input == resolved_default_ffnn:
        return DEFAULT_FFNN_SILU_SEED_INPUT
    return input_path


def resolve_resnet_blended_inputs(input_path: Path) -> list[Path]:
    resolved_input = resolve_input_path(input_path)
    resolved_legacy_inputs = {
        resolve_input_path(path)
        for path in LEGACY_RESNET_INPUTS
        if path.exists()
    }
    if resolved_input not in resolved_legacy_inputs:
        return [input_path]

    blended_inputs: list[Path] = [DEFAULT_RESNET_INPUT]
    blended_inputs.extend(path for path in DEFAULT_RESNET_EXTRA_INPUTS if path.exists())
    deduped_inputs: list[Path] = []
    seen: set[Path] = set()
    for path in blended_inputs:
        resolved_path = resolve_input_path(path)
        if resolved_path in seen:
            continue
        seen.add(resolved_path)
        deduped_inputs.append(path)
    return deduped_inputs


def align_family_widths_for_display(
    family_label: str,
    matrix: np.ndarray,
    widths: list[int],
) -> tuple[np.ndarray, list[int], list[int]]:
    if not widths:
        return matrix, widths, []

    if family_label == "resnet" and min(widths) <= 2:
        mapped_widths = [int(width) * 16 for width in widths]
    elif family_label == "vit" and 4 not in widths:
        mapped_widths = list(widths)
    else:
        return matrix, widths, []

    aligned = np.full((matrix.shape[0], len(SHARED_SIGN_DIM_WIDTHS)), np.nan, dtype=np.float64)
    width_to_index = {width: idx for idx, width in enumerate(SHARED_SIGN_DIM_WIDTHS)}
    for src_idx, mapped_width in enumerate(mapped_widths):
        if mapped_width not in width_to_index:
            continue
        aligned[:, width_to_index[mapped_width]] = matrix[:, src_idx]
    striped_widths = [width for width in SHARED_SIGN_DIM_WIDTHS if width < min(mapped_widths)]
    return aligned, SHARED_SIGN_DIM_WIDTHS, striped_widths


def add_striped_unavailable_columns(
    ax: plt.Axes,
    *,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    widths: list[int],
    striped_widths: list[int],
) -> None:
    if not striped_widths:
        return

    width_to_index = {width: idx for idx, width in enumerate(widths)}
    for width in striped_widths:
        index = width_to_index.get(width)
        if index is None:
            continue
        rect = patches.Rectangle(
            (x_edges[index], y_edges[0]),
            x_edges[index + 1] - x_edges[index],
            y_edges[-1] - y_edges[0],
            facecolor="#D0D0D0",
            edgecolor="#D0D0D0",
            linewidth=0.0,
            zorder=6,
        )
        ax.add_patch(rect)


def filter_display_widths(
    matrix: np.ndarray,
    widths: list[int],
    striped_widths: list[int],
) -> tuple[np.ndarray, list[int], list[int]]:
    keep_indices = [index for index, width in enumerate(widths) if width not in EXCLUDED_DISPLAY_WIDTHS]
    if len(keep_indices) == len(widths):
        return matrix, widths, striped_widths

    filtered_matrix = matrix[:, keep_indices]
    filtered_widths = [widths[index] for index in keep_indices]
    filtered_striped_widths = [width for width in striped_widths if width not in EXCLUDED_DISPLAY_WIDTHS]
    return filtered_matrix, filtered_widths, filtered_striped_widths


def save_figure_with_svg(fig: plt.Figure, output_path: Path, *, dpi: int = 220) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    fig.savefig(output_path.with_suffix(".svg"))


def render_stacked_heatmaps(
    entries: list[tuple[str, np.ndarray, list[int], list[int]]],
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
        ncols=1,
        figsize=(10.8, 6.1),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.11, top=0.9, hspace=0.14)

    image = None
    for ax, (family_label, matrix, widths, depths) in zip(axes_flat, entries, strict=True):
        matrix, widths, striped_widths = align_family_widths_for_display(family_label, matrix, widths)
        matrix, widths, striped_widths = filter_display_widths(matrix, widths, striped_widths)
        x_edges = geometric_edges(widths)
        y_edges = linear_edges(depths)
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
        add_striped_unavailable_columns(
            ax,
            x_edges=x_edges,
            y_edges=y_edges,
            widths=widths,
            striped_widths=striped_widths,
        )
        ax.set_ylabel(f"{FAMILY_DISPLAY[family_label]}\nDepth", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_box_aspect(0.34)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=1.0, length=4)
        ax.set_facecolor("#F4F4F4")

    axes_flat[-1].set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
    fig.suptitle(
        f"{DATASET_DISPLAY.get(dataset, dataset)} | {ACTIVATION_DISPLAY.get(activation, activation)} | "
        f"subset={subset_size:,}" if subset_size is not None else
        f"{DATASET_DISPLAY.get(dataset, dataset)} | {ACTIVATION_DISPLAY.get(activation, activation)}",
        fontsize=TITLE_FONT_SIZE,
    )

    if image is None:
        raise ValueError("Failed to render any heatmap panels")

    cbar = fig.colorbar(image, ax=axes_flat.tolist(), shrink=0.98, pad=0.015)
    cbar.set_label(r"$|$gate-kNN test error $-$ model test error$|$", fontsize=COLORBAR_FONT_SIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    save_figure_with_svg(fig, output_path, dpi=220)
    plt.close(fig)


def render_stacked_phase_heatmaps(
    entries: list[tuple[str, np.ndarray, list[int], list[int]]],
    *,
    output_path: Path,
    activation: str,
    dataset: str,
    subset_size: int | None,
    threshold: float,
) -> None:
    cmap = colors.ListedColormap(["#D0D0D0", "#101010"])
    cmap.set_bad("#E6E6E6")
    norm = colors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5], ncolors=cmap.N)

    apply(theme="light", serif=True)
    fig, axes = plt.subplots(
        nrows=len(entries),
        ncols=1,
        figsize=(10.8, 6.1),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    fig.subplots_adjust(left=0.12, right=0.86, bottom=0.11, top=0.9, hspace=0.14)

    image = None
    for ax, (family_label, matrix, widths, depths) in zip(axes_flat, entries, strict=True):
        matrix, widths, striped_widths = align_family_widths_for_display(family_label, matrix, widths)
        matrix, widths, striped_widths = filter_display_widths(matrix, widths, striped_widths)
        x_edges = geometric_edges(widths)
        y_edges = linear_edges(depths)
        phase_matrix = np.where(np.ma.masked_invalid(matrix) >= threshold, 1.0, 0.0)
        phase_masked = np.ma.masked_where(~np.isfinite(matrix), phase_matrix)
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            phase_masked,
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
        add_striped_unavailable_columns(
            ax,
            x_edges=x_edges,
            y_edges=y_edges,
            widths=widths,
            striped_widths=striped_widths,
        )
        ax.set_ylabel(f"{FAMILY_DISPLAY[family_label]}\nDepth", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_box_aspect(0.34)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONT_SIZE, width=1.0, length=4)
        ax.set_facecolor("#F4F4F4")

    axes_flat[-1].set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
    fig.suptitle(
        f"{DATASET_DISPLAY.get(dataset, dataset)} | {ACTIVATION_DISPLAY.get(activation, activation)} | "
        f"subset={subset_size:,} | phase threshold={threshold:.0e}" if subset_size is not None else
        f"{DATASET_DISPLAY.get(dataset, dataset)} | {ACTIVATION_DISPLAY.get(activation, activation)} | "
        f"phase threshold={threshold:.0e}",
        fontsize=TITLE_FONT_SIZE,
    )

    if image is None:
        raise ValueError("Failed to render any phase heatmap panels")

    cbar = fig.colorbar(image, ax=axes_flat.tolist(), shrink=0.98, pad=0.015, ticks=[0.25, 0.75])
    cbar.ax.set_yticklabels([fr"$< {threshold:.0e}$", fr"$\geq {threshold:.0e}$"])
    cbar.set_label(r"$|$gate-kNN test error $-$ model test error$|$", fontsize=COLORBAR_FONT_SIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    save_figure_with_svg(fig, output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot stacked family heatmaps for |last-layer sign-kNN test error - model test error|."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=DEFAULT_INPUTS,
        help="Results directories or correlation_results JSON files. One family is expected per input.",
    )
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--activation", type=str, default="silu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase-output", type=Path, default=DEFAULT_PHASE_OUTPUT)
    parser.add_argument("--phase-threshold", type=float, default=None)
    args = parser.parse_args()

    dataset = str(args.dataset).lower()
    activation = str(args.activation).lower()

    entries: list[tuple[str, np.ndarray, list[int], list[int]]] = []
    resolved_subset_size = args.subset_size
    for input_path in args.inputs:
        effective_input_path = resolve_seed_averaged_input(input_path, activation=activation)
        effective_input_paths = resolve_resnet_blended_inputs(effective_input_path)
        family_label, matrix, widths, depths = family_rows_from_inputs(
            effective_input_paths,
            dataset=dataset,
            subset_size=resolved_subset_size,
            activation=activation,
        )
        entries.append((family_label, matrix, widths, depths))
        if resolved_subset_size is None:
            results: list[dict[str, object]] = []
            for source_path in effective_input_paths:
                resolved = resolve_input_path(source_path)
                results.extend(load_results(resolved))
            resolved_subset_size = select_subset_size(results, dataset, args.subset_size)

    render_stacked_heatmaps(
        entries,
        output_path=args.output,
        activation=activation,
        dataset=dataset,
        subset_size=resolved_subset_size,
    )
    if args.phase_threshold is not None:
        render_stacked_phase_heatmaps(
            entries,
            output_path=args.phase_output,
            activation=activation,
            dataset=dataset,
            subset_size=resolved_subset_size,
            threshold=float(args.phase_threshold),
        )


if __name__ == "__main__":
    main()
