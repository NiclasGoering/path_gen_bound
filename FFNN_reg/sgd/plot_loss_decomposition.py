from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results" / "svhn_loss_decomposition"
DEFAULT_OUTPUT_SUBDIR = "plots"
ACTIVATION_COLORS = {
    "relu": "#d1495b",
    "silu": "#2e86ab",
    "gelu": "#3d9970",
    "tanh": "#f18f01",
}
DECOMPOSITION_COLORS = {
    "magnitude": "#2e86de",
    "routing": "#d1495b",
    "total": "#222222",
}
SCALAR_RECORD_EXCLUDE = {"epoch", "step", "step_in_epoch"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot all stored SGD routing/magnitude decomposition quantities versus epoch."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory containing one subdirectory per activation with epoch_records.json and step_records.jsonl.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Optional output directory. Defaults to <results_dir>/plots.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Figure DPI.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def is_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    return is_numeric_scalar(value) and math.isfinite(float(value))


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "plot"


def humanize_metric_name(name: str) -> str:
    text = name.replace("__", " ").replace("_", " ").strip()
    return " ".join(part.upper() if part in {"lr"} else part.capitalize() for part in text.split())


def activation_sort_key(name: str) -> tuple[int, str]:
    canonical = ["relu", "silu", "gelu", "tanh"]
    if name in canonical:
        return (canonical.index(name), name)
    return (len(canonical), name)


def load_epoch_records(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    records_by_activation: dict[str, list[dict[str, Any]]] = {}
    for activation_dir in sorted(
        [path for path in results_dir.iterdir() if path.is_dir()],
        key=lambda path: activation_sort_key(path.name),
    ):
        epoch_path = activation_dir / "epoch_records.json"
        if epoch_path.exists():
            payload = load_json(epoch_path)
            if isinstance(payload, list):
                records_by_activation[activation_dir.name] = payload
    if not records_by_activation:
        raise ValueError(f"No activation epoch records found under {results_dir}")
    return records_by_activation


def aggregate_step_records_by_epoch(step_path: Path) -> list[dict[str, float | int | None]]:
    grouped: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with step_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            epoch = int(record["epoch"])
            for key, value in record.items():
                if key in SCALAR_RECORD_EXCLUDE or not is_finite_number(value):
                    continue
                grouped[epoch][key].append(float(value))

    aggregated: list[dict[str, float | int | None]] = []
    for epoch in sorted(grouped):
        values_by_key = grouped[epoch]
        row: dict[str, float | int | None] = {"epoch": epoch}
        for key, values in values_by_key.items():
            row[key] = float(np.mean(values)) if values else None
        aggregated.append(row)
    return aggregated


def aggregate_step_array_records_by_epoch(step_path: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with step_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            epoch = int(record["epoch"])
            for key, value in record.items():
                if key in SCALAR_RECORD_EXCLUDE or not isinstance(value, list):
                    continue
                if not value:
                    continue
                if not all(is_numeric_scalar(item) and math.isfinite(float(item)) for item in value):
                    continue
                for layer_idx, item in enumerate(value, start=1):
                    grouped[key][epoch][layer_idx].append(float(item))

    aggregated: dict[str, list[dict[str, Any]]] = {}
    for metric, epochs in grouped.items():
        rows: list[dict[str, Any]] = []
        for epoch in sorted(epochs):
            layer_values = epochs[epoch]
            row: dict[str, Any] = {"epoch": epoch}
            for layer_idx in sorted(layer_values):
                values = layer_values[layer_idx]
                row[f"layer_{layer_idx}"] = float(np.mean(values)) if values else None
            rows.append(row)
        aggregated[metric] = rows
    return aggregated


def load_step_mean_records(results_dir: Path) -> dict[str, list[dict[str, float | int | None]]]:
    records_by_activation: dict[str, list[dict[str, float | int | None]]] = {}
    for activation_dir in sorted(
        [path for path in results_dir.iterdir() if path.is_dir()],
        key=lambda path: activation_sort_key(path.name),
    ):
        step_path = activation_dir / "step_records.jsonl"
        if step_path.exists():
            records_by_activation[activation_dir.name] = aggregate_step_records_by_epoch(step_path)
    if not records_by_activation:
        raise ValueError(f"No activation step records found under {results_dir}")
    return records_by_activation


def load_step_array_mean_records(results_dir: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    records_by_activation: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for activation_dir in sorted(
        [path for path in results_dir.iterdir() if path.is_dir()],
        key=lambda path: activation_sort_key(path.name),
    ):
        step_path = activation_dir / "step_records.jsonl"
        if step_path.exists():
            records_by_activation[activation_dir.name] = aggregate_step_array_records_by_epoch(step_path)
    return records_by_activation


def collect_scalar_metric_names(records_by_activation: dict[str, list[dict[str, Any]]]) -> list[str]:
    names: set[str] = set()
    for records in records_by_activation.values():
        for record in records:
            for key, value in record.items():
                if key in SCALAR_RECORD_EXCLUDE:
                    continue
                if is_numeric_scalar(value) or value is None:
                    names.add(key)
    return sorted(names)


def build_series_for_metric(
    records_by_activation: dict[str, list[dict[str, Any]]],
    metric: str,
) -> dict[str, tuple[list[int], list[float]]]:
    series: dict[str, tuple[list[int], list[float]]] = {}
    for activation, records in records_by_activation.items():
        xs: list[int] = []
        ys: list[float] = []
        for record in records:
            value = record.get(metric)
            if not is_finite_number(value):
                continue
            xs.append(int(record["epoch"]))
            ys.append(float(value))
        if xs:
            series[activation] = (xs, ys)
    return series


def flatten_series_values(series_by_activation: dict[str, tuple[list[int], list[float]]]) -> list[float]:
    values: list[float] = []
    for _activation, (_xs, ys) in series_by_activation.items():
        values.extend(float(value) for value in ys if math.isfinite(float(value)))
    return values


def infer_plot_scale(metric: str, values: list[float]) -> str:
    if not values:
        return "linear"
    arr = np.asarray(values, dtype=np.float64)
    positives = arr[arr > 0]
    negatives = arr[arr < 0]
    abs_max = float(np.max(np.abs(arr)))
    has_pos = positives.size > 0
    has_neg = negatives.size > 0
    metric_lower = metric.lower()

    if "acc" in metric_lower or "fraction" in metric_lower:
        return "linear"
    if "phi" in metric_lower:
        return "symlog" if has_pos and has_neg and abs_max > 0.0 else "linear"
    if "loss" in metric_lower:
        return "linear"
    if "sign_flip" in metric_lower or metric_lower.startswith("n_") or metric_lower in {"num_steps", "probe_reference_size"}:
        if has_neg:
            return "symlog"
        if positives.size >= 2 and float(np.max(positives) / max(np.min(positives), 1.0)) >= 10.0:
            return "log"
        return "linear"
    if "routing" in metric_lower or "magnitude" in metric_lower or metric_lower == "total":
        return "symlog" if has_pos and has_neg else ("log" if has_pos and positives.size >= 2 and float(np.max(positives) / max(np.min(positives), 1e-12)) >= 100.0 else "linear")
    if "lr" == metric_lower or "param_delta" in metric_lower:
        if has_neg:
            return "symlog"
        if positives.size >= 2 and float(np.max(positives) / max(np.min(positives), 1e-12)) >= 10.0:
            return "log"
    if has_pos and has_neg and abs_max > 0.0:
        return "symlog"
    if positives.size >= 2 and float(np.max(positives) / max(np.min(positives), 1e-12)) >= 100.0:
        return "log"
    return "linear"


def apply_axis_scale(ax: plt.Axes, scale: str, values: list[float]) -> None:
    if scale == "log":
        positive_values = [value for value in values if value > 0]
        if positive_values:
            ax.set_yscale("log")
    elif scale == "symlog":
        non_zero = [abs(value) for value in values if value != 0]
        linthresh = max(min(non_zero), 1.0e-6) if non_zero else 1.0e-6
        ax.set_yscale("symlog", linthresh=linthresh)


def maybe_set_fraction_bounds(ax: plt.Axes, metric: str, values: list[float]) -> None:
    metric_lower = metric.lower()
    if ("acc" in metric_lower or "fraction" in metric_lower) and values:
        ymin = min(values)
        ymax = max(values)
        if ymin >= -0.05 and ymax <= 1.05:
            ax.set_ylim(max(-0.02, ymin - 0.05), min(1.02, ymax + 0.05))


def collect_array_metric_names(records_by_activation: dict[str, dict[str, list[dict[str, Any]]]]) -> list[str]:
    metrics: set[str] = set()
    for metric_map in records_by_activation.values():
        metrics.update(metric_map.keys())
    return sorted(metrics)


def collect_layer_names(records: list[dict[str, Any]]) -> list[str]:
    layers: set[str] = set()
    for record in records:
        for key, value in record.items():
            if key == "epoch":
                continue
            if is_numeric_scalar(value) or value is None:
                layers.add(key)
    return sorted(layers, key=lambda name: int(name.split("_")[-1]))


def plot_array_metric(
    *,
    metric: str,
    records_by_activation: dict[str, dict[str, list[dict[str, Any]]]],
    out_path: Path,
    title_prefix: str,
    dpi: int,
) -> None:
    metric_records = {
        activation: metric_map[metric]
        for activation, metric_map in records_by_activation.items()
        if metric in metric_map
    }
    if not metric_records:
        return
    layers: list[str] = []
    for records in metric_records.values():
        layers = collect_layer_names(records)
        if layers:
            break
    if not layers:
        return

    n_layers = len(layers)
    ncols = 2 if n_layers > 1 else 1
    nrows = int(math.ceil(n_layers / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(9.0, 2.8 * nrows + 0.6),
        constrained_layout=True,
        squeeze=False,
    )
    axes_flat = axes.flatten()
    for layer_index, layer_name in enumerate(layers):
        ax = axes_flat[layer_index]
        layer_series_by_activation: dict[str, tuple[list[int], list[float]]] = {}
        for activation, records in metric_records.items():
            xs: list[int] = []
            ys: list[float] = []
            for record in records:
                value = record.get(layer_name)
                if not is_finite_number(value):
                    continue
                xs.append(int(record["epoch"]))
                ys.append(float(value))
            if xs:
                layer_series_by_activation[activation] = (xs, ys)
        if not layer_series_by_activation:
            ax.set_visible(False)
            continue
        values = flatten_series_values(layer_series_by_activation)
        scale = infer_plot_scale(metric, values)
        for activation in sorted(layer_series_by_activation, key=activation_sort_key):
            xs, ys = layer_series_by_activation[activation]
            ax.plot(
                xs,
                ys,
                label=activation,
                color=ACTIVATION_COLORS.get(activation, None),
                linewidth=1.8,
                alpha=0.95,
            )
        apply_axis_scale(ax, scale, values)
        if scale in {"linear", "symlog"} and any(value < 0 for value in values) and any(value > 0 for value in values):
            ax.axhline(0.0, color="#777777", linewidth=0.9, alpha=0.8)
        maybe_set_fraction_bounds(ax, metric, values)
        ax.set_title(layer_name.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(humanize_metric_name(metric))
        ax.grid(True, which="major", alpha=0.28)
        ax.grid(True, which="minor", alpha=0.12)

    for ax in axes_flat[n_layers:]:
        ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 4), frameon=False)
    fig.suptitle(f"{title_prefix}: {humanize_metric_name(metric)}", fontsize=13)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_metric(
    *,
    metric: str,
    series_by_activation: dict[str, tuple[list[int], list[float]]],
    out_path: Path,
    title_prefix: str,
    dpi: int,
) -> None:
    if not series_by_activation:
        return
    values = flatten_series_values(series_by_activation)
    scale = infer_plot_scale(metric, values)

    fig, ax = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    for activation in sorted(series_by_activation, key=activation_sort_key):
        xs, ys = series_by_activation[activation]
        ax.plot(
            xs,
            ys,
            label=activation,
            color=ACTIVATION_COLORS.get(activation, None),
            linewidth=2.0,
            alpha=0.95,
        )
    apply_axis_scale(ax, scale, values)
    if scale in {"linear", "symlog"} and any(value < 0 for value in values) and any(value > 0 for value in values):
        ax.axhline(0.0, color="#777777", linewidth=1.0, alpha=0.8)
    maybe_set_fraction_bounds(ax, metric, values)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(humanize_metric_name(metric))
    ax.set_title(f"{title_prefix}: {humanize_metric_name(metric)}")
    ax.grid(True, which="major", alpha=0.28)
    ax.grid(True, which="minor", alpha=0.12)
    ax.legend(frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_epoch_decomposition_summary(
    *,
    epoch_records: dict[str, list[dict[str, Any]]],
    out_path: Path,
    dpi: int,
) -> None:
    activations = sorted(epoch_records, key=activation_sort_key)
    n_panels = len(activations)
    ncols = 2 if n_panels > 1 else 1
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(10.0, 3.2 * nrows + 0.5),
        constrained_layout=True,
        squeeze=False,
        sharex=False,
    )
    axes_flat = axes.flatten()

    for panel_idx, activation in enumerate(activations):
        ax = axes_flat[panel_idx]
        records = epoch_records[activation]
        epochs = [int(record["epoch"]) for record in records]
        magnitude = np.asarray(
            [float(record["total_magnitude_improvement"]) for record in records],
            dtype=np.float64,
        )
        routing = np.asarray(
            [float(record["total_routing_improvement"]) for record in records],
            dtype=np.float64,
        )
        total = magnitude + routing

        ax.fill_between(
            epochs,
            0.0,
            magnitude,
            color=DECOMPOSITION_COLORS["magnitude"],
            alpha=0.35,
            linewidth=0.0,
            label="Magnitude",
        )
        ax.plot(
            epochs,
            magnitude,
            color=DECOMPOSITION_COLORS["magnitude"],
            linewidth=1.8,
        )
        ax.fill_between(
            epochs,
            0.0,
            routing,
            color=DECOMPOSITION_COLORS["routing"],
            alpha=0.30,
            linewidth=0.0,
            label="Routing",
        )
        ax.plot(
            epochs,
            routing,
            color=DECOMPOSITION_COLORS["routing"],
            linewidth=1.6,
        )
        ax.plot(
            epochs,
            total,
            color=DECOMPOSITION_COLORS["total"],
            linewidth=1.5,
            alpha=0.9,
            label="Total",
        )
        ax.axhline(0.0, color="#777777", linewidth=0.9, alpha=0.8)
        ax.set_title(activation)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Epoch Improvement")
        ax.grid(True, which="major", alpha=0.28)
        ax.grid(True, which="minor", alpha=0.12)

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Epoch Decomposition: Magnitude vs Routing", fontsize=13)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def write_manifest(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")
    out_dir = Path(args.outdir).resolve() if args.outdir is not None else results_dir / DEFAULT_OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    epoch_records = load_epoch_records(results_dir)
    step_mean_records = load_step_mean_records(results_dir)
    step_array_mean_records = load_step_array_mean_records(results_dir)

    manifest: dict[str, Any] = {
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "epoch_metrics": [],
        "step_mean_metrics": [],
        "step_array_mean_metrics": [],
        "summary_figures": [],
    }

    for metric in collect_scalar_metric_names(epoch_records):
        if metric == "gate_knn_acc":
            series_by_activation = build_series_for_metric(epoch_records, metric)
            if not series_by_activation:
                continue
        else:
            series_by_activation = build_series_for_metric(epoch_records, metric)
        if not series_by_activation:
            continue
        filename = sanitize_filename(metric) + ".png"
        out_path = out_dir / "epoch_records" / filename
        plot_metric(
            metric=metric,
            series_by_activation=series_by_activation,
            out_path=out_path,
            title_prefix="Epoch Records",
            dpi=args.dpi,
        )
        manifest["epoch_metrics"].append({"metric": metric, "path": str(out_path)})

    for metric in collect_scalar_metric_names(step_mean_records):
        series_by_activation = build_series_for_metric(step_mean_records, metric)
        if not series_by_activation:
            continue
        filename = sanitize_filename(metric) + ".png"
        out_path = out_dir / "step_mean_by_epoch" / filename
        plot_metric(
            metric=metric,
            series_by_activation=series_by_activation,
            out_path=out_path,
            title_prefix="Per-Step Mean By Epoch",
            dpi=args.dpi,
        )
        manifest["step_mean_metrics"].append({"metric": metric, "path": str(out_path)})

    for metric in collect_array_metric_names(step_array_mean_records):
        out_path = out_dir / "step_array_mean_by_epoch" / (sanitize_filename(metric) + ".png")
        plot_array_metric(
            metric=metric,
            records_by_activation=step_array_mean_records,
            out_path=out_path,
            title_prefix="Per-Step Mean By Epoch",
            dpi=args.dpi,
        )
        manifest["step_array_mean_metrics"].append({"metric": metric, "path": str(out_path)})

    decomposition_out_path = out_dir / "summary" / "epoch_decomposition_magnitude_vs_routing.png"
    plot_epoch_decomposition_summary(
        epoch_records=epoch_records,
        out_path=decomposition_out_path,
        dpi=args.dpi,
    )
    manifest["summary_figures"].append(
        {
            "figure": "epoch_decomposition_magnitude_vs_routing",
            "path": str(decomposition_out_path),
        }
    )

    write_manifest(out_dir / "plot_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
