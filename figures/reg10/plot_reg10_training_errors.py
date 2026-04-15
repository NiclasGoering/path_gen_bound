#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

sys.path.append("/home/goring/path_gen_bound/correlation_fig")
from slim_plotter import apply, color


DEFAULT_FFNN_JSON = Path("FFNN_reg/results_0604/results_reg10_full_all/0204.json")
DEFAULT_RESNET_JSON = Path("Resnet/results_0404/train_resnet_results_all.json")
DEFAULT_OUTPUT_DIR = Path("figures/reg10")
DEFAULT_BASENAME = "reg10_training"
ACTIVATIONS = ("relu", "silu", "gelu", "tanh")
DISPLAY_EPOCH_TICKS = [100.0, 1000.0, 5000.0]
X_AXIS_MAX = 5000.0
MOVING_AVERAGE_WINDOW = 5

TRAIN_COLOR = color("red")
TEST_COLOR = color("blue")
KNN_COLOR = color("greyblack")
LINEWIDTH = 3.375


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot partial or complete Reg10 training curves.")
    parser.add_argument("--ffnn-json", type=Path, default=DEFAULT_FFNN_JSON)
    parser.add_argument("--resnet-json", type=Path, default=DEFAULT_RESNET_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basename", type=str, default=DEFAULT_BASENAME)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def activation_path(base_path: Path, activation: str) -> Path:
    return base_path.with_name(f"{base_path.stem}_{activation}{base_path.suffix}")


def seed_glob(path: Path) -> list[Path]:
    return sorted(
        candidate
        for candidate in path.parent.glob(f"{path.stem}_seed*{path.suffix}")
        if "_split_indices" not in candidate.stem
    )


def find_activation_payloads(base_path: Path, activation: str) -> list[dict[str, Any]]:
    if base_path.exists():
        root_payload = load_json(base_path)
        runs = root_payload.get("runs")
        if isinstance(runs, list):
            matched_runs = [
                run for run in runs if isinstance(run, dict) and str(run.get("activation", "")).lower() == activation
            ]
            if matched_runs:
                return matched_runs

    suffixed_path = activation_path(base_path, activation)
    suffixed_seed_paths = seed_glob(suffixed_path)
    if suffixed_seed_paths:
        return [load_json(path) for path in suffixed_seed_paths]
    if suffixed_path.exists():
        return [load_json(suffixed_path)]

    base_seed_paths = seed_glob(base_path)
    if base_seed_paths:
        matched_payloads = []
        for path in base_seed_paths:
            payload = load_json(path)
            config = payload.get("config")
            if isinstance(config, dict) and str(config.get("activation", "")).lower() == activation:
                matched_payloads.append(payload)
        if matched_payloads:
            return matched_payloads

    if base_path.exists():
        payload = load_json(base_path)
        config = payload.get("config")
        if isinstance(config, dict) and str(config.get("activation", "")).lower() == activation:
            return [payload]

    return []


def extract_eval_history(payload: dict[str, Any], source_label: str) -> list[dict[str, float]]:
    eval_history = payload.get("eval_history")
    if isinstance(eval_history, list) and eval_history:
        history = []
        for entry in eval_history:
            if not isinstance(entry, dict):
                continue
            epoch = entry.get("epoch")
            train_accuracy = entry.get("train_accuracy")
            test_accuracy = entry.get("test_accuracy")
            train_error = entry.get("train_error")
            test_error = entry.get("test_error")
            last_hidden_knn_accuracy = entry.get("last_hidden_knn_accuracy")
            if epoch is None:
                continue
            if train_accuracy is None and train_error is not None:
                train_accuracy = 1.0 - float(train_error)
            if test_accuracy is None and test_error is not None:
                test_accuracy = 1.0 - float(test_error)
            if train_error is None and train_accuracy is not None:
                train_error = 1.0 - float(train_accuracy)
            if test_error is None and test_accuracy is not None:
                test_error = 1.0 - float(test_accuracy)
            if None in (train_accuracy, test_accuracy, train_error, test_error):
                continue
            history.append(
                {
                    "epoch": float(epoch),
                    "train_error": float(train_error),
                    "test_error": float(test_error),
                    "train_accuracy": float(train_accuracy),
                    "test_accuracy": float(test_accuracy),
                    "last_hidden_knn_accuracy": (
                        float(last_hidden_knn_accuracy) if last_hidden_knn_accuracy is not None else float("nan")
                    ),
                }
            )
        if history:
            return history

    metrics_history = payload.get("metrics_history")
    if isinstance(metrics_history, list) and metrics_history:
        history = []
        for entry in metrics_history:
            if not isinstance(entry, dict):
                continue
            epoch = entry.get("epoch")
            train_accuracy = entry.get("train_accuracy")
            test_accuracy = entry.get("test_accuracy")
            if epoch is None or train_accuracy is None or test_accuracy is None:
                continue
            history.append(
                {
                    "epoch": float(epoch),
                    "train_error": 1.0 - float(train_accuracy),
                    "test_error": 1.0 - float(test_accuracy),
                    "train_accuracy": float(train_accuracy),
                    "test_accuracy": float(test_accuracy),
                    "last_hidden_knn_accuracy": float("nan"),
                }
            )
        if history:
            return history

    raise ValueError(
        f"{source_label} does not contain `eval_history` or usable `metrics_history`. "
        "Re-run training after the trainer update so epoch curves are written."
    )


def average_histories(histories: list[list[dict[str, float]]]) -> dict[str, np.ndarray]:
    metric_names = ("train_error", "test_error", "train_accuracy", "test_accuracy", "last_hidden_knn_accuracy")
    by_epoch: dict[float, dict[str, list[float]]] = defaultdict(lambda: {name: [] for name in metric_names})
    for history in histories:
        for entry in history:
            epoch = entry["epoch"]
            for metric_name in metric_names:
                by_epoch[epoch][metric_name].append(entry[metric_name])

    epochs = np.array(sorted(by_epoch), dtype=float)
    series: dict[str, np.ndarray] = {"epochs": epochs}
    for metric_name in metric_names:
        series[metric_name] = np.array(
            [
                (
                    float(np.mean([value for value in by_epoch[epoch][metric_name] if np.isfinite(value)]))
                    if any(np.isfinite(value) for value in by_epoch[epoch][metric_name])
                    else float("nan")
                )
                for epoch in epochs
            ],
            dtype=float,
        )
    return series


def load_activation_curves(base_path: Path, activation: str, family_label: str) -> dict[str, np.ndarray]:
    payloads = find_activation_payloads(base_path, activation)
    if not payloads:
        expected_single = activation_path(base_path, activation)
        expected_seed_pattern = expected_single.parent / f"{expected_single.stem}_seed*{expected_single.suffix}"
        raise FileNotFoundError(
            f"Could not find {family_label} results for activation '{activation}'. "
            f"Expected {expected_single} or files matching {expected_seed_pattern}."
        )
    histories = [
        extract_eval_history(payload, f"{family_label} payload for activation '{activation}'")
        for payload in payloads
    ]
    return average_histories(histories)


def try_load_activation_curves(
    base_path: Path, activation: str, family_label: str
) -> tuple[dict[str, np.ndarray] | None, str | None]:
    try:
        return load_activation_curves(base_path, activation, family_label), None
    except (FileNotFoundError, ValueError) as exc:
        return None, str(exc)


def summarize_missing_reason(message: str, family_label: str) -> str:
    lower_message = message.lower()
    if "does not contain `eval_history`" in lower_message or "metrics_history" in lower_message:
        return f"{family_label} pending history"
    if "could not find" in lower_message:
        return f"{family_label} pending run"
    return f"{family_label} unavailable"


def pretty_activation_name(activation: str) -> str:
    if activation == "relu":
        return "ReLU"
    if activation == "silu":
        return "SiLU"
    if activation == "gelu":
        return "GELU"
    return "tanh"


def collect_activation_data(
    ffnn_json: Path, resnet_json: Path
) -> tuple[dict[str, dict[str, np.ndarray] | None], dict[str, list[str]]]:
    del resnet_json
    activation_curves: dict[str, dict[str, np.ndarray] | None] = {}
    activation_messages: dict[str, list[str]] = {}
    for activation in ACTIVATIONS:
        ffnn_curves, ffnn_error = try_load_activation_curves(ffnn_json, activation, "FFNN")
        activation_curves[activation] = ffnn_curves
        messages: list[str] = []
        if ffnn_error is not None:
            messages.append(summarize_missing_reason(ffnn_error, "FFNN"))
        activation_messages[activation] = messages
    return activation_curves, activation_messages


def build_epoch_axis(activation_curves: dict[str, dict[str, np.ndarray] | None]) -> tuple[float, float, list[float]]:
    all_epochs: list[float] = []
    for curves in activation_curves.values():
        if curves is None:
            continue
        all_epochs.extend(epoch for epoch in curves["epochs"].tolist() if epoch > 0)

    min_epoch = min(all_epochs) if all_epochs else 1.0
    max_epoch = max(X_AXIS_MAX, max(all_epochs)) if all_epochs else X_AXIS_MAX
    xticks = [tick for tick in DISPLAY_EPOCH_TICKS if min_epoch <= tick <= max_epoch]
    return min_epoch, max_epoch, xticks


def style_axis(ax: plt.Axes, ylabel: str, min_epoch: float, max_epoch: float, xticks: list[float]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xlim(min_epoch, max_epoch)
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(False)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.tick_params(axis="both", which="minor", length=2.5, width=0.8)
    ax.tick_params(top=False, right=False)


def add_metric_legend(ax: plt.Axes, train_label: str, test_label: str) -> None:
    ax.legend(
        handles=[
            Line2D([0], [0], color=TRAIN_COLOR, linewidth=LINEWIDTH, label=train_label),
            Line2D([0], [0], color=TEST_COLOR, linewidth=LINEWIDTH, label=test_label),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9,
    )


def moving_average_and_ribbon(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    smoothed = np.zeros_like(values)
    lower = np.zeros_like(values)
    upper = np.zeros_like(values)
    radius = max(window // 2, 0)
    for idx in range(len(values)):
        start = max(0, idx - radius)
        end = min(len(values), idx + radius + 1)
        window_values = values[start:end]
        finite_values = window_values[np.isfinite(window_values)]
        if finite_values.size == 0:
            smoothed[idx] = float("nan")
            lower[idx] = float("nan")
            upper[idx] = float("nan")
            continue
        mean = float(np.mean(finite_values))
        std = float(np.std(finite_values))
        smoothed[idx] = mean
        lower[idx] = mean - std
        upper[idx] = mean + std
    return smoothed, lower, upper


def plot_metric_family(
    activation_curves: dict[str, dict[str, np.ndarray] | None],
    activation_messages: dict[str, list[str]],
    *,
    train_metric: str,
    test_metric: str,
    ylabel: str,
    basename: str,
    output_dir: Path,
    include_knn_curve: bool = False,
) -> list[Path]:
    min_epoch, max_epoch, xticks = build_epoch_axis(activation_curves)

    all_values: list[float] = []
    for curves in activation_curves.values():
        if curves is None:
            continue
        all_values.extend(curves[train_metric].tolist())
        all_values.extend(curves[test_metric].tolist())
        if include_knn_curve:
            all_values.extend([value for value in curves["last_hidden_knn_accuracy"].tolist() if np.isfinite(value)])

    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.15), dpi=220, sharex=True, sharey=True)

    for ax, activation in zip(axes, ACTIVATIONS):
        ffnn_curves = activation_curves[activation]

        if ffnn_curves is not None:
            train_smoothed, train_lower, train_upper = moving_average_and_ribbon(
                ffnn_curves[train_metric], MOVING_AVERAGE_WINDOW
            )
            test_smoothed, test_lower, test_upper = moving_average_and_ribbon(
                ffnn_curves[test_metric], MOVING_AVERAGE_WINDOW
            )
            ax.fill_between(
                ffnn_curves["epochs"],
                train_lower,
                train_upper,
                color=TRAIN_COLOR,
                alpha=0.16,
                linewidth=0.0,
            )
            ax.fill_between(
                ffnn_curves["epochs"],
                test_lower,
                test_upper,
                color=TEST_COLOR,
                alpha=0.16,
                linewidth=0.0,
            )
            ax.plot(
                ffnn_curves["epochs"],
                train_smoothed,
                color=TRAIN_COLOR,
                linewidth=LINEWIDTH,
            )
            ax.plot(
                ffnn_curves["epochs"],
                test_smoothed,
                color=TEST_COLOR,
                linewidth=LINEWIDTH,
            )
            if include_knn_curve:
                knn_smoothed, knn_lower, knn_upper = moving_average_and_ribbon(
                    ffnn_curves["last_hidden_knn_accuracy"], MOVING_AVERAGE_WINDOW
                )
                finite_mask = np.isfinite(knn_smoothed)
                if np.any(finite_mask):
                    ax.plot(
                        ffnn_curves["epochs"][finite_mask],
                        knn_smoothed[finite_mask],
                        color=KNN_COLOR,
                        linewidth=LINEWIDTH * 0.8,
                        zorder=7,
                    )

        style_axis(ax, ylabel, min_epoch, max_epoch, xticks)
        ax.set_title(pretty_activation_name(activation), fontsize=11, pad=4)

        if activation_messages[activation]:
            ax.text(
                0.03,
                0.97,
                "\n".join(activation_messages[activation]),
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.0,
                color="0.35",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
            )

    if "error" in train_metric:
        axes[0].axhline(0.0, color=color("greyblack"), linewidth=0.9, alpha=0.7)
        add_metric_legend(axes[0], "train error", "test error")
    else:
        handles = [
            Line2D([0], [0], color=TRAIN_COLOR, linewidth=LINEWIDTH, label="train acc"),
            Line2D([0], [0], color=TEST_COLOR, linewidth=LINEWIDTH, label="test acc"),
        ]
        if include_knn_curve:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=KNN_COLOR,
                    linewidth=LINEWIDTH * 0.8,
                    label="Q1",
                )
            )
        axes[0].legend(handles=handles, loc="upper right", frameon=False, fontsize=9)

    if all_values:
        y_min = min(all_values)
        y_max = max(all_values)
        pad = 0.06 * (y_max - y_min if y_max > y_min else 1.0)
        if "error" in train_metric:
            lower = min(0.0, y_min - pad)
            upper = min(1.0, y_max + pad)
        else:
            lower = max(0.0, y_min - pad)
            upper = min(1.0, y_max + pad)
        axes[0].set_ylim(lower, upper)
    else:
        axes[0].set_ylim(0.0, 1.0)
        fig.text(
            0.5,
            0.5,
            "No usable eval histories found yet.\nRe-run training after the trainer update to populate curves.",
            ha="center",
            va="center",
            fontsize=12,
            color="0.35",
        )

    fig.tight_layout(w_pad=0.8, pad=0.25)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{basename}.png",
        output_dir / f"{basename}.pdf",
        output_dir / f"{basename}.svg",
    ]
    for output_path in outputs:
        fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return outputs


def main() -> None:
    args = parse_args()
    apply(theme="light", serif=True)
    activation_curves, activation_messages = collect_activation_data(args.ffnn_json, args.resnet_json)

    outputs = []
    outputs.extend(
        plot_metric_family(
            activation_curves,
            activation_messages,
            train_metric="train_error",
            test_metric="test_error",
            ylabel="Error",
            basename=f"{args.basename}_errors",
            output_dir=args.output_dir,
        )
    )
    outputs.extend(
        plot_metric_family(
            activation_curves,
            activation_messages,
            train_metric="train_accuracy",
            test_metric="test_accuracy",
            ylabel="Accuracy",
            basename=f"{args.basename}_accuracy",
            output_dir=args.output_dir,
            include_knn_curve=True,
        )
    )
    for output_path in outputs:
        print(output_path)


if __name__ == "__main__":
    main()
