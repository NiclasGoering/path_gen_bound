#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append("/home/goring/path_gen_bound/correlation_fig")
from slim_plotter import apply, color


DEFAULT_RESULTS_DIR = Path("FFNN_reg/results_0504/results_reg10_dd_all")
DEFAULT_OUTPUT_NAME = "width_sweep_metrics.png"
WIDTH_PATTERN = re.compile(r"_w(\d+)$")


@dataclass(frozen=True)
class SweepPoint:
    width: int
    final_epoch: float
    train_accuracy: float
    test_accuracy: float
    train_error: float
    test_error: float
    epsilon_1_true: float
    z1_median: float
    knn_sign_subset_error: float
    knn_bank_split: str
    knn_query_split: str
    source_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot final train/test error, epsilon_1/Z1, and sign-KNN test error against width "
            "for a width-sweep results directory."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing per-width JSON result files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path. Defaults to <results-dir>/width_sweep_metrics.png.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def parse_width(path: Path) -> int:
    match = WIDTH_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"Could not parse width from filename {path.name}")
    return int(match.group(1))


def coerce_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if math.isfinite(result):
        return result
    return float("nan")


def extract_final_eval_row(payload: dict[str, Any]) -> dict[str, Any]:
    eval_history = payload.get("eval_history")
    if isinstance(eval_history, list):
        rows = [row for row in eval_history if isinstance(row, dict)]
        if rows:
            rows_with_epoch = [row for row in rows if row.get("epoch") is not None]
            if rows_with_epoch:
                return max(rows_with_epoch, key=lambda row: coerce_float(row.get("epoch")))
            return rows[-1]
    final_metrics = payload.get("final_metrics")
    if isinstance(final_metrics, dict):
        return final_metrics
    return payload


def extract_metric(row: dict[str, Any], payload: dict[str, Any], key: str) -> float:
    row_value = coerce_float(row.get(key))
    if math.isfinite(row_value):
        return row_value
    payload_value = coerce_float(payload.get(key))
    if math.isfinite(payload_value):
        return payload_value
    nested = row.get("last_layer_theory")
    if isinstance(nested, dict):
        nested_value = coerce_float(nested.get(key))
        if math.isfinite(nested_value):
            return nested_value
    return float("nan")


def extract_knn_sign_subset_error(row: dict[str, Any], payload: dict[str, Any]) -> float:
    error_value = extract_metric(row, payload, "last_hidden_knn_error")
    if math.isfinite(error_value):
        return error_value
    accuracy_value = extract_metric(row, payload, "last_hidden_knn_accuracy")
    if math.isfinite(accuracy_value):
        return 1.0 - accuracy_value
    return float("nan")


def load_sweep_points(results_dir: Path) -> list[SweepPoint]:
    json_paths = sorted(
        path
        for path in results_dir.glob("*.json")
        if path.is_file() and "_split_indices" not in path.stem
    )
    if not json_paths:
        raise FileNotFoundError(f"No result JSON files found in {results_dir}")

    points: list[SweepPoint] = []
    for path in json_paths:
        payload = load_json(path)
        row = extract_final_eval_row(payload)
        points.append(
            SweepPoint(
                width=parse_width(path),
                final_epoch=extract_metric(row, payload, "epoch"),
                train_accuracy=extract_metric(row, payload, "train_accuracy"),
                test_accuracy=extract_metric(row, payload, "test_accuracy"),
                train_error=extract_metric(row, payload, "train_error"),
                test_error=extract_metric(row, payload, "test_error"),
                epsilon_1_true=extract_metric(row, payload, "epsilon_1_true"),
                z1_median=extract_metric(row, payload, "z1_median"),
                knn_sign_subset_error=extract_knn_sign_subset_error(row, payload),
                knn_bank_split=str(row.get("last_hidden_knn_bank_split", "train_subset")),
                knn_query_split=str(row.get("last_hidden_knn_query_split", "train_subset")),
                source_path=path,
            )
        )
    points.sort(key=lambda point: point.width)
    return points


def apply_common_x_axis(ax: plt.Axes, widths: np.ndarray) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(int(width)) for width in widths], rotation=45, ha="right")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("Width")


def plot_panel_errors(ax: plt.Axes, widths: np.ndarray, points: list[SweepPoint]) -> None:
    train_error = np.array([point.train_error for point in points], dtype=float)
    test_error = np.array([point.test_error for point in points], dtype=float)
    ax.plot(widths, train_error, marker="o", linewidth=2.4, color=color("red"), label="Train error")
    ax.plot(widths, test_error, marker="o", linewidth=2.4, color=color("blue"), label="Test error")
    ax.set_title("Train/Test Error vs Width")
    ax.set_ylabel("Error")
    apply_common_x_axis(ax, widths)
    ax.legend(frameon=False)


def plot_panel_accuracies(ax: plt.Axes, widths: np.ndarray, points: list[SweepPoint]) -> None:
    train_accuracy = np.array([point.train_accuracy for point in points], dtype=float)
    test_accuracy = np.array([point.test_accuracy for point in points], dtype=float)
    ax.plot(widths, train_accuracy, marker="o", linewidth=2.4, color=color("red"), label="Train accuracy")
    ax.plot(widths, test_accuracy, marker="o", linewidth=2.4, color=color("blue"), label="Test accuracy")
    ax.set_title("Train/Test Accuracy vs Width")
    ax.set_ylabel("Accuracy")
    apply_common_x_axis(ax, widths)
    ax.legend(frameon=False)


def plot_panel_theory(ax: plt.Axes, widths: np.ndarray, points: list[SweepPoint]) -> None:
    epsilon_1_true = np.array([point.epsilon_1_true for point in points], dtype=float)
    z1_median = np.array([point.z1_median for point in points], dtype=float)

    ax.plot(widths, epsilon_1_true, marker="o", linewidth=2.4, color=color("orange"), label=r"$\epsilon_1$")
    ax.set_title(r"$\epsilon_1$ and $Z_1$ vs Width")
    ax.set_ylabel(r"$\epsilon_1$")
    apply_common_x_axis(ax, widths)

    twin_ax = ax.twinx()
    twin_ax.plot(widths, z1_median, marker="s", linewidth=2.4, color=color("green"), label=r"$Z_1$")
    twin_ax.set_ylabel(r"$Z_1$ median")

    handles_1, labels_1 = ax.get_legend_handles_labels()
    handles_2, labels_2 = twin_ax.get_legend_handles_labels()
    ax.legend(handles_1 + handles_2, labels_1 + labels_2, frameon=False, loc="upper right")


def plot_panel_knn(ax: plt.Axes, widths: np.ndarray, points: list[SweepPoint]) -> None:
    knn_sign_subset_error = np.array([point.knn_sign_subset_error for point in points], dtype=float)
    bank_splits = sorted({point.knn_bank_split for point in points})
    query_splits = sorted({point.knn_query_split for point in points})
    if len(bank_splits) == 1 and len(query_splits) == 1:
        panel_label = f"Sign KNN {query_splits[0].replace('_', ' ')} error"
        panel_title = (
            f"Sign KNN {bank_splits[0].replace('_', ' ').title()} "
            f"to {query_splits[0].replace('_', ' ').title()} Error vs Width"
        )
    else:
        panel_label = "Sign KNN error"
        panel_title = "Sign KNN Error vs Width"
    ax.plot(
        widths,
        knn_sign_subset_error,
        marker="o",
        linewidth=2.4,
        color=color("greyblack"),
        label=panel_label,
    )
    ax.set_title(panel_title)
    ax.set_ylabel("Error")
    apply_common_x_axis(ax, widths)
    ax.legend(frameon=False)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    output_path = (args.output.resolve() if args.output is not None else results_dir / DEFAULT_OUTPUT_NAME)

    apply(theme="light", serif=True)
    points = load_sweep_points(results_dir)
    widths = np.array([point.width for point in points], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)
    flat_axes = axes.ravel()
    plot_panel_errors(flat_axes[0], widths, points)
    plot_panel_accuracies(flat_axes[1], widths, points)
    plot_panel_theory(flat_axes[2], widths, points)
    plot_panel_knn(flat_axes[3], widths, points)
    final_epochs = sorted({int(point.final_epoch) for point in points if math.isfinite(point.final_epoch)})
    epoch_suffix = f" | final epoch {final_epochs[-1]}" if final_epochs else ""
    fig.suptitle(f"{results_dir.name}{epoch_suffix}", fontsize=13)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
