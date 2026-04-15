from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from slim_plotter import apply


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "ffnn_nn_summary.json"
DEFAULT_OUTPUT = ROOT / "ffnn_nn_summary_heatmaps"


def slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def metric_label(metric: str) -> str:
    return metric.replace("_minus_", " - ").replace(".", "\n")


def choose_cmap(values: np.ndarray, metric: str):
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return plt.get_cmap("viridis"), None
    vmin = float(np.min(valid))
    vmax = float(np.max(valid))
    if "_minus_" in metric or (vmin < 0.0 < vmax):
        max_abs = max(abs(vmin), abs(vmax), 1.0e-12)
        return plt.get_cmap("RdBu_r"), TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    return plt.get_cmap("viridis"), None


def format_value(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.1f}"
    if abs_value >= 10:
        return f"{value:.2f}"
    if abs_value >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def load_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"src", "ds", "act", "mc", "m", "k", "v"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Summary file missing keys: {sorted(missing)}")
    return payload


def build_model_lookup(summary: dict[str, Any]) -> dict[int, dict[str, Any]]:
    cols = list(summary["mc"])
    col_index = {name: idx for idx, name in enumerate(cols)}
    models: dict[int, dict[str, Any]] = {}
    for model_id, row in enumerate(summary["m"]):
        src_idx = int(row[col_index["src"]])
        ds_idx = int(row[col_index["dataset"]])
        act_idx = int(row[col_index["activation"]])
        models[model_id] = {
            "source": str(summary["src"][src_idx]),
            "dataset": str(summary["ds"][ds_idx]),
            "activation": str(summary["act"][act_idx]),
            "seed": int(row[col_index["seed"]]),
            "width": int(row[col_index["width"]]),
            "depth": int(row[col_index["depth"]]),
        }
    return models


def build_slice_metric_tables(summary: dict[str, Any], models: dict[int, dict[str, Any]]):
    metrics = list(summary["k"])
    tables: dict[tuple[str, str, str], dict[int, dict[tuple[int, int], list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for model_id_raw, metric_id_raw, value_raw in summary["v"]:
        model_id = int(model_id_raw)
        metric_id = int(metric_id_raw)
        value = float(value_raw)
        if not math.isfinite(value):
            continue
        model = models[model_id]
        slice_key = (model["source"], model["dataset"], model["activation"])
        cell = (model["depth"], model["width"])
        tables[slice_key][metric_id][cell].append(value)
    return metrics, tables


def build_matrix(
    cell_values: dict[tuple[int, int], list[float]],
    widths: list[int],
    depths: list[int],
) -> np.ndarray:
    width_index = {width: idx for idx, width in enumerate(widths)}
    depth_index = {depth: idx for idx, depth in enumerate(depths)}
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for (depth, width), values in cell_values.items():
        matrix[depth_index[depth], width_index[width]] = float(np.mean(values))
    return matrix


def plot_metric_heatmap(
    matrix: np.ndarray,
    widths: list[int],
    depths: list[int],
    title: str,
    metric: str,
    output_path: Path,
) -> None:
    cmap, norm = choose_cmap(matrix, metric)
    cmap = cmap.copy()
    cmap.set_bad("#E6E6E6")
    masked = np.ma.masked_invalid(matrix)

    fig_width = max(6.0, 1.08 * len(widths) + 2.8)
    fig_height = max(4.6, 0.72 * len(depths) + 2.4)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    image = ax.imshow(masked, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels([str(width) for width in widths])
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title(title)

    ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

    finite = np.isfinite(matrix)
    if finite.sum() <= 144:
        for depth_idx in range(matrix.shape[0]):
            for width_idx in range(matrix.shape[1]):
                value = matrix[depth_idx, width_idx]
                if not math.isfinite(value):
                    continue
                ax.text(
                    width_idx,
                    depth_idx,
                    format_value(float(value)),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) > 0.55 else "black",
                )

    colorbar = fig.colorbar(image, ax=ax, shrink=0.9)
    colorbar.set_label(metric_label(metric).replace("\n", " "))

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot all FFNN NN-summary metrics as width-depth heatmaps.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--include-singletons", action="store_true", help="Also plot slices without a real width-depth grid.")
    parser.add_argument("--include-flat", action="store_true", help="Also plot metrics that are constant within a slice.")
    args = parser.parse_args()

    apply(theme="light", serif=True)

    summary = load_summary(args.input)
    models = build_model_lookup(summary)
    metrics, tables = build_slice_metric_tables(summary, models)

    manifest: list[dict[str, Any]] = []
    written = 0
    skipped_singletons = 0
    skipped_flat = 0

    for slice_key in sorted(tables):
        source, dataset, activation = slice_key
        metric_tables = tables[slice_key]
        all_cells = {cell for cell_table in metric_tables.values() for cell in cell_table}
        widths = sorted({width for _, width in all_cells})
        depths = sorted({depth for depth, _ in all_cells})

        if (len(widths) < 2 or len(depths) < 2) and not args.include_singletons:
            skipped_singletons += len(metric_tables)
            continue

        source_slug = slugify(source)
        base_dir = args.output_dir / source_slug / dataset / activation

        for metric_id, cell_values in sorted(metric_tables.items()):
            metric = metrics[metric_id]
            matrix = build_matrix(cell_values, widths, depths)
            valid = matrix[np.isfinite(matrix)]
            if valid.size == 0:
                continue
            if not args.include_flat and len({round(float(v), 12) for v in valid}) <= 1:
                skipped_flat += 1
                continue

            output_path = base_dir / f"{metric_id:03d}_{slugify(metric)}.png"
            title = f"{dataset} | {activation} | {metric}\n{source}"
            plot_metric_heatmap(matrix, widths, depths, title, metric, output_path)
            manifest.append(
                {
                    "source": source,
                    "dataset": dataset,
                    "activation": activation,
                    "metric_id": metric_id,
                    "metric": metric,
                    "widths": widths,
                    "depths": depths,
                    "path": str(output_path.relative_to(args.output_dir)),
                }
            )
            written += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Wrote {written} heatmaps to {args.output_dir} "
        f"(skipped_singletons={skipped_singletons}, skipped_flat={skipped_flat})"
    )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
