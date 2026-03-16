from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class RunData:
    label: str
    path: Path
    history: list[dict[str, Any]]


@dataclass(frozen=True)
class MetricFamily:
    title: str
    keys: tuple[str, ...]


FAMILIES: tuple[MetricFamily, ...] = (
    MetricFamily(
        title="Spectral Complexity",
        keys=(
            "spectral_complexity_minmargin",
            "spectral_complexity_q10margin",
            "spectral_bound_proxy_minmargin",
            "spectral_bound_proxy_q10margin",
        ),
    ),
    MetricFamily(
        title="PAC-Bayes Proxies",
        keys=(
            "noisy_train_ce",
            "pacbayes_kl_proxy",
            "pacbayes_bound_proxy_ce",
        ),
    ),
    MetricFamily(
        title="Compression Proxies",
        keys=(
            "compression_bits_total",
            "compression_bits_per_param",
            "compression_bound_proxy",
        ),
    ),
    MetricFamily(
        title="Path Norm",
        keys=(
            "path_norm_sq",
            "path_norm",
            "path_norm_bound_proxy",
        ),
    ),
    MetricFamily(
        title="Sharpness",
        keys=(
            "normalized_sharpness",
            "normalized_sharpness_relative",
            "sharpness_base_loss",
            "sharpness_perturbed_loss",
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two training-result JSON files.")
    parser.add_argument("json_a", type=Path)
    parser.add_argument("json_b", type=Path)
    parser.add_argument("--label-a", type=str, default="")
    parser.add_argument("--label-b", type=str, default="")
    parser.add_argument("--output", type=Path, default=Path("FFNN_reg/results/compare_runs.png"))
    return parser.parse_args()


def load_run(path: Path, label: str) -> RunData:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload.get("metrics_history", [])
    if not isinstance(history, list):
        raise ValueError(f"{path} has invalid metrics_history")
    history = sorted((row for row in history if isinstance(row, dict)), key=lambda row: row.get("epoch", -1))
    run_label = label.strip() if label.strip() else path.stem
    return RunData(label=run_label, path=path, history=history)


def extract_series(run: RunData, key: str) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = []
    ys: list[float] = []
    for row in run.history:
        x = row.get("epoch")
        y = row.get(key)
        if x is None or y is None:
            continue
        try:
            x_val = float(x)
            y_val = float(y)
        except (TypeError, ValueError):
            continue
        if math.isnan(y_val) or math.isinf(y_val):
            continue
        xs.append(x_val)
        ys.append(y_val)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def should_use_log_scale(series_list: list[np.ndarray]) -> bool:
    positive = [series[series > 0.0] for series in series_list if series.size > 0]
    positive = [series for series in positive if series.size > 0]
    if not positive:
        return False
    joined = np.concatenate(positive)
    ymin = float(joined.min())
    ymax = float(joined.max())
    if ymin <= 0.0:
        return False
    return ymax / ymin >= 100.0


def prettify_key(key: str) -> str:
    return key.replace("_", " ")


def plot_error_panel(ax: plt.Axes, runs: tuple[RunData, RunData]) -> None:
    run_colors = ("#1f77b4", "#d62728")
    split_styles = {
        "train_error": ("solid", "train"),
        "test_error": ((0, (5, 2)), "test"),
    }
    all_series: list[np.ndarray] = []
    for run, color in zip(runs, run_colors):
        for key, (linestyle, short_name) in split_styles.items():
            xs, ys = extract_series(run, key)
            if ys.size == 0:
                acc_key = "train_accuracy" if key == "train_error" else "test_accuracy"
                xs, acc = extract_series(run, acc_key)
                if acc.size > 0:
                    ys = 1.0 - acc
            if ys.size == 0:
                continue
            all_series.append(ys)
            ax.plot(
                xs,
                ys,
                color=color,
                linestyle=linestyle,
                linewidth=2.2,
                label=f"{run.label} {short_name}",
            )
    if should_use_log_scale(all_series):
        ax.set_yscale("log")
    ax.set_title("Train/Test Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=9)


def plot_family_panel(ax: plt.Axes, family: MetricFamily, runs: tuple[RunData, RunData]) -> None:
    metric_colors = plt.get_cmap("tab10")
    run_styles = ("solid", (0, (5, 2)))
    all_series: list[np.ndarray] = []
    plotted = 0
    for metric_idx, key in enumerate(family.keys):
        color = metric_colors(metric_idx % 10)
        label_key = prettify_key(key)
        for run, linestyle in zip(runs, run_styles):
            xs, ys = extract_series(run, key)
            if ys.size == 0:
                continue
            plotted += 1
            all_series.append(ys)
            ax.plot(
                xs,
                ys,
                color=color,
                linestyle=linestyle,
                linewidth=1.9,
                alpha=0.95,
                label=f"{label_key} | {run.label}",
            )
    ax.set_title(family.title)
    ax.set_xlabel("Epoch")
    if should_use_log_scale(all_series):
        ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    if plotted > 0:
        ax.legend(frameon=False, fontsize=8, ncol=1)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)


def main() -> None:
    args = parse_args()
    run_a = load_run(args.json_a, args.label_a)
    run_b = load_run(args.json_b, args.label_b)
    runs = (run_a, run_b)

    fig = plt.figure(figsize=(16, 18), constrained_layout=True)
    mosaic = [
        ["errors", "errors"],
        ["spectral", "pacbayes"],
        ["compression", "pathnorm"],
        ["sharpness", "sharpness"],
    ]
    axes = fig.subplot_mosaic(mosaic)

    plot_error_panel(axes["errors"], runs)
    plot_family_panel(axes["spectral"], FAMILIES[0], runs)
    plot_family_panel(axes["pacbayes"], FAMILIES[1], runs)
    plot_family_panel(axes["compression"], FAMILIES[2], runs)
    plot_family_panel(axes["pathnorm"], FAMILIES[3], runs)
    plot_family_panel(axes["sharpness"], FAMILIES[4], runs)

    fig.suptitle(f"{run_a.label} vs {run_b.label}", fontsize=16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
