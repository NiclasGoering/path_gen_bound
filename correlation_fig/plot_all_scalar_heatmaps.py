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


NUMERIC = (int, float, np.integer, np.floating)
TOP_LEVEL_ORDER = [
    "epochs_trained",
    "learning_rate",
    "learning_rate_scale",
    "train_accuracy",
    "train_error",
    "test_accuracy",
    "test_error",
]
ATLAS_SIZE_SUFFIXES = (
    ".mean_n_eff_prototypes",
    ".median_n_eff_prototypes",
    ".max_n_eff_prototypes",
    ".total_n_eff_prototypes",
)
SKIP_EXACT = {
    "subset_size",
    "seed",
    "knn_k",
    "arch_width",
    "arch_depth",
}
SKIP_PREFIXES = (
    "hyperparameters.",
)
SKIP_SUFFIXES = (
    ".num_bits",
    ".num_informative_bits",
    ".informative_threshold_bits",
    ".sampled_pairs_per_class_cap",
    ".num_classes_used",
)
SKIP_CONTAINS = (
    ".classes_used",
    ".per_class_",
)


def flatten_numeric_scalars(obj: Any, prefix: str = "") -> dict[str, float]:
    scalars: dict[str, float] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            scalars.update(flatten_numeric_scalars(value, child_prefix))
        return scalars
    if isinstance(obj, list) or isinstance(obj, tuple) or isinstance(obj, bool):
        return scalars
    if isinstance(obj, NUMERIC):
        scalars[prefix] = float(obj)
    return scalars


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results", [])
        if not isinstance(results, list):
            raise ValueError(f"Expected 'results' list in {path}")
        return [row for row in results if isinstance(row, dict)]

    run_dir = path / "runs" if (path / "runs").is_dir() else path
    files = sorted(run_dir.glob("*.json"))
    if not files:
        raise ValueError(f"No run JSON files found in {run_dir}")
    return [json.loads(file.read_text(encoding="utf-8")) for file in files]


def derive_metrics(base: dict[str, float]) -> dict[str, float]:
    derived: dict[str, float] = {}
    model_test_accuracy = base.get("test_accuracy")
    model_test_error = base.get("test_error")
    model_train_accuracy = base.get("train_accuracy")
    model_train_error = base.get("train_error")

    for key, value in list(base.items()):
        if not key.startswith("gate_knn.") or "last_" not in key:
            continue
        if key.endswith(".test_error") and model_test_error is not None:
            derived[f"{key}_minus_model_test_error"] = value - model_test_error
        elif key.endswith(".accuracy") and model_test_accuracy is not None:
            derived[f"{key}_minus_model_test_accuracy"] = value - model_test_accuracy
        elif key.endswith(".train_loo_error") and model_train_error is not None:
            derived[f"{key}_minus_model_train_error"] = value - model_train_error
        elif key.endswith(".train_loo_accuracy") and model_train_accuracy is not None:
            derived[f"{key}_minus_model_train_accuracy"] = value - model_train_accuracy
    return derived


def is_interesting_metric(path: str, values: list[float]) -> bool:
    if path in SKIP_EXACT:
        return False
    if any(path.startswith(prefix) for prefix in SKIP_PREFIXES):
        return False
    if any(path.endswith(suffix) for suffix in SKIP_SUFFIXES):
        return False
    if any(token in path for token in SKIP_CONTAINS):
        return False
    unique_values = {round(value, 12) for value in values if math.isfinite(value)}
    return len(unique_values) > 1


def metric_sort_key(metric: str) -> tuple[int, int, str]:
    if metric in TOP_LEVEL_ORDER:
        return (0, TOP_LEVEL_ORDER.index(metric), metric)
    if metric.startswith("gate_knn."):
        return (1, 0, metric)
    if metric.startswith("gate_mi."):
        return (2, 0, metric)
    if metric.startswith("gate_atlas."):
        return (3, 0, metric)
    return (4, 0, metric)


def is_last1_focus_metric(metric: str) -> bool:
    if metric.startswith("gate_knn.") and ".last_1." in metric:
        return True

    if metric.startswith("gate_mi.") and ".last_1." in metric:
        return True

    if metric.startswith("gate_atlas.") and ".last_1." in metric:
        return any(metric.endswith(suffix) for suffix in ATLAS_SIZE_SUFFIXES)

    return False


def family_slug(family: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", family).strip("_").lower()


def metric_slug(metric: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", metric).strip("_").lower()


def metric_label(metric: str) -> str:
    label = metric.replace("_minus_", " - ").replace(".", "\n")
    return label


def choose_cmap(values: np.ndarray, metric: str) -> tuple[Any, Any]:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return plt.get_cmap("viridis"), None
    vmin = float(np.min(valid))
    vmax = float(np.max(valid))
    is_gap_metric = "_minus_" in metric or (vmin < 0.0 < vmax)
    if is_gap_metric:
        max_abs = max(abs(vmin), abs(vmax))
        if max_abs == 0.0:
            max_abs = 1e-9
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


def build_matrix(
    rows: list[dict[str, Any]],
    metric: str,
    widths: list[int],
    depths: list[int],
) -> np.ndarray:
    width_index = {width: idx for idx, width in enumerate(widths)}
    depth_index = {depth: idx for idx, depth in enumerate(depths)}
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)

    for row in rows:
        width = int(row["arch_width"])
        depth = int(row["arch_depth"])
        scalars = flatten_numeric_scalars(row)
        scalars.update(derive_metrics(scalars))
        value = scalars.get(metric)
        if value is None or not math.isfinite(value):
            continue
        grouped[(depth, width)].append(float(value))

    for (depth, width), values in grouped.items():
        matrix[depth_index[depth], width_index[width]] = float(np.mean(values))
    return matrix


def plot_metric_heatmap(
    matrix: np.ndarray,
    widths: list[int],
    depths: list[int],
    metric: str,
    family: str,
    output_path: Path,
) -> None:
    cmap, norm = choose_cmap(matrix, metric)
    cmap = cmap.copy()
    cmap.set_bad("#E6E6E6")
    masked = np.ma.masked_invalid(matrix)

    fig_width = max(6.0, 1.1 * len(widths) + 2.6)
    fig_height = max(4.2, 0.72 * len(depths) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    image = ax.imshow(masked, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels([str(width) for width in widths])
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title(f"{family} | {metric}")

    ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    valid = matrix[np.isfinite(matrix)]
    if valid.size:
        if norm is not None:
            max_abs = max(abs(float(np.min(valid))), abs(float(np.max(valid))))
            threshold = 0.45 * max_abs if max_abs > 0 else 0.0
        else:
            threshold = float(np.min(valid) + 0.55 * (np.max(valid) - np.min(valid)))

        for row_index in range(matrix.shape[0]):
            for col_index in range(matrix.shape[1]):
                value = matrix[row_index, col_index]
                if not math.isfinite(value):
                    continue
                text_color = "white" if value >= threshold else "black"
                if norm is not None and abs(value) < threshold:
                    text_color = "black"
                ax.text(
                    col_index,
                    row_index,
                    format_value(float(value)),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color,
                )

    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label(metric_label(metric))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot width-depth heatmaps for all non-trivial scalar metrics in correlation run JSONs."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Run directory (or parent directory containing runs/) or aggregate correlation_results JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write heatmaps into. Defaults to <input>/heatmaps or <input parent>/heatmaps.",
    )
    parser.add_argument(
        "--families",
        nargs="*",
        default=None,
        help="Optional subset of families to render.",
    )
    parser.add_argument(
        "--selection",
        choices=("all", "last1_focus"),
        default="all",
        help="Metric subset to render. 'last1_focus' keeps only last-layer kNN, MI, and atlas-size metrics.",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    apply(theme="light", serif=True)

    if args.output_dir is None:
        base_dir = args.input if args.input.is_dir() else args.input.parent
        output_dir = base_dir / "heatmaps"
    else:
        output_dir = args.output_dir

    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "arch_width" not in row or "arch_depth" not in row or "family" not in row:
            continue
        family = str(row["family"])
        if args.families and family not in set(args.families):
            continue
        family_rows[family].append(row)

    manifest: dict[str, Any] = {}
    for family, family_items in sorted(family_rows.items()):
        widths = sorted({int(row["arch_width"]) for row in family_items})
        depths = sorted({int(row["arch_depth"]) for row in family_items})

        metric_values: dict[str, list[float]] = defaultdict(list)
        for row in family_items:
            scalars = flatten_numeric_scalars(row)
            scalars.update(derive_metrics(scalars))
            for metric, value in scalars.items():
                metric_values[metric].append(value)

        metrics = sorted(
            [
                metric
                for metric, values in metric_values.items()
                if is_interesting_metric(metric, values)
                and (args.selection == "all" or is_last1_focus_metric(metric))
            ],
            key=metric_sort_key,
        )
        if not metrics:
            continue

        family_dir = output_dir / family_slug(family)
        family_manifest: dict[str, Any] = {
            "widths": widths,
            "depths": depths,
            "metrics": [],
        }
        for metric in metrics:
            matrix = build_matrix(family_items, metric, widths, depths)
            if np.isfinite(matrix).sum() < 2:
                continue
            output_path = family_dir / f"{metric_slug(metric)}.png"
            plot_metric_heatmap(matrix, widths, depths, metric, family, output_path)
            family_manifest["metrics"].append(
                {
                    "metric": metric,
                    "output": str(output_path),
                    "num_finite_cells": int(np.isfinite(matrix).sum()),
                }
            )

        manifest[family] = family_manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote heatmaps to {output_dir}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
