from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT_DIR = Path(__file__).resolve().parents[1]
CORR_DIR = ROOT_DIR / "correlation_fig"
if str(CORR_DIR) not in sys.path:
    sys.path.insert(0, str(CORR_DIR))

from slim_plotter import apply, color


ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
METRIC_COLORS = {
    "gate_flip": color("red"),
    "projected_magnitude": color("blue"),
}
FAMILY_LINESTYLES = {
    "ffnn": "-",
    "resnet": "--",
}
LINE_WIDTH = 3.0
TICK_LABEL_SIZE = 13
RANDOM_CHANCE_THRESHOLD = 0.15
ANNOTATION_TEXT_X_SHIFT = 0.015
ANNOTATION_MIN_LABEL_Y = 0.2
ANNOTATION_X_OFFSETS = {
    "ffnn": 0.014,
    "resnet": -0.014,
}


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def infer_activation(name: str) -> str:
    lowered = name.lower()
    for activation in ACTIVATIONS:
        if activation in lowered:
            return activation
    raise ValueError(f"Could not infer activation from checkpoint name: {name}")


def summarize_seed_series(seed_to_values: dict[int, dict[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = sorted({float(x) for values in seed_to_values.values() for x in values})
    means = []
    stds = []
    for x_value in x_values:
        seed_values = [values[x_value] for values in seed_to_values.values() if x_value in values]
        means.append(float(np.mean(seed_values)))
        stds.append(float(np.std(seed_values)))
    return (
        np.asarray(x_values, dtype=float),
        np.asarray(means, dtype=float),
        np.asarray(stds, dtype=float),
    )


def collect_ffnn_top_series(
    gate_flip_payload: dict[str, Any],
    projected_payload: dict[str, Any],
) -> dict[str, dict[str, dict[int, dict[float, float]]]]:
    data: dict[str, dict[str, dict[int, dict[float, float]]]] = {
        activation: {
            "gate_flip": defaultdict(dict),
            "projected_magnitude": defaultdict(dict),
        }
        for activation in ACTIVATIONS
    }

    for item in gate_flip_payload.get("results", []):
        activation = str(item["activation"])
        seed = int(item["seed_index"])
        for row in item["gate_flip"]["results"]:
            data[activation]["gate_flip"][seed][float(row["flip_prob"])] = float(row["mean_accuracy"])

    for item in projected_payload.get("results", []):
        activation = str(item["activation"])
        seed = int(item["seed_index"])
        for row in item["projected_magnitude"]["results"]:
            if str(row.get("scope")) != "all_layers":
                continue
            data[activation]["projected_magnitude"][seed][float(row["replace_prob"])] = float(row["mean_accuracy"])

    return data


def collect_resnet_top_series(
    gate_flip_payload: dict[str, Any],
    projected_payload: dict[str, Any],
) -> dict[str, dict[str, dict[int, dict[float, float]]]]:
    data: dict[str, dict[str, dict[int, dict[float, float]]]] = {
        activation: {
            "gate_flip": defaultdict(dict),
            "projected_magnitude": defaultdict(dict),
        }
        for activation in ACTIVATIONS
    }

    for item in gate_flip_payload.get("results", []):
        activation = infer_activation(str(item["checkpoint_name"]))
        seed = int(item.get("seed_index", 0))
        grouped: dict[float, list[float]] = defaultdict(list)
        for row in item["results"]:
            grouped[float(row["flip_prob"])].append(float(row["accuracy"]))
        for prob, values in grouped.items():
            data[activation]["gate_flip"][seed][prob] = float(np.mean(values))

    for item in projected_payload.get("results", []):
        activation = infer_activation(str(item["checkpoint_name"]))
        seed = int(item.get("seed_index", 0))
        grouped: dict[float, list[float]] = defaultdict(list)
        for row in item["results"]:
            if str(row.get("scope")) != "all_layers":
                continue
            grouped[float(row["replace_prob"])].append(float(row["accuracy"]))
        for prob, values in grouped.items():
            data[activation]["projected_magnitude"][seed][prob] = float(np.mean(values))

    return data


def build_mode_series(
    *,
    ffnn_dir: Path,
    resnet_dir: Path,
) -> dict[str, dict[str, dict[str, dict[int, dict[float, float]]]]]:
    ffnn_gate = load_json(ffnn_dir / "gate_flip_all_checkpoints.json")
    ffnn_projected = load_json(ffnn_dir / "projected_magnitude_all_checkpoints.json")
    resnet_gate = load_json(resnet_dir / "gate_flip_results.json")
    resnet_projected = load_json(resnet_dir / "projected_magnitude_results.json")
    return {
        "ffnn": collect_ffnn_top_series(ffnn_gate, ffnn_projected),
        "resnet": collect_resnet_top_series(resnet_gate, resnet_projected),
    }


def plot_family_metric(
    ax: plt.Axes,
    seed_to_values: dict[int, dict[float, float]],
    *,
    family: str,
    metric: str,
) -> None:
    if not seed_to_values:
        return
    x_values, means, stds = summarize_seed_series(seed_to_values)
    ribbon_alpha = 0.12 if family == "ffnn" else 0.18
    lower = np.clip(means - stds, 0.0, 1.0)
    upper = np.clip(means + stds, 0.0, 1.0)
    ax.fill_between(
        x_values,
        lower,
        upper,
        color=METRIC_COLORS[metric],
        alpha=ribbon_alpha,
        linewidth=0.0,
    )
    ax.plot(
        x_values,
        means,
        color=METRIC_COLORS[metric],
        linestyle=FAMILY_LINESTYLES[family],
        linewidth=LINE_WIDTH,
    )


def summarize_mean_series(seed_to_values: dict[int, dict[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    x_values, means, _ = summarize_seed_series(seed_to_values)
    return x_values, means


def find_random_chance_gap(
    gate_seed_to_values: dict[int, dict[float, float]],
    magnitude_seed_to_values: dict[int, dict[float, float]],
    *,
    threshold: float = RANDOM_CHANCE_THRESHOLD,
) -> tuple[float, float, float] | None:
    if not gate_seed_to_values or not magnitude_seed_to_values:
        return None

    gate_x, gate_mean = summarize_mean_series(gate_seed_to_values)
    mag_x, mag_mean = summarize_mean_series(magnitude_seed_to_values)
    candidates = np.flatnonzero(gate_mean <= threshold)
    if candidates.size == 0:
        return None

    idx = int(candidates[0])
    x_value = float(gate_x[idx])
    gate_y = float(gate_mean[idx])
    magnitude_y = float(np.interp(x_value, mag_x, mag_mean))
    return x_value, gate_y, magnitude_y


def annotate_random_chance_gap(
    ax: plt.Axes,
    *,
    family: str,
    gap_info: tuple[float, float, float] | None,
) -> None:
    if gap_info is None:
        return

    x_value, gate_y, magnitude_y = gap_info
    if magnitude_y <= gate_y:
        return

    display_x = float(np.clip(x_value + ANNOTATION_X_OFFSETS[family], 0.02, 0.98))
    ax.annotate(
        "",
        xy=(display_x, magnitude_y),
        xytext=(display_x, gate_y),
        arrowprops=dict(
            arrowstyle="<->",
            color="black",
            lw=1.4,
            linestyle=FAMILY_LINESTYLES[family],
            shrinkA=0.0,
            shrinkB=0.0,
        ),
        zorder=6,
    )
    label_y = max((gate_y + magnitude_y) / 2.0, ANNOTATION_MIN_LABEL_Y)
    label_x = display_x + ANNOTATION_TEXT_X_SHIFT if family == "ffnn" else display_x - ANNOTATION_TEXT_X_SHIFT
    ax.text(
        label_x,
        label_y,
        f"{(magnitude_y - gate_y) * 100:.0f} pp",
        fontsize=9,
        color="black",
        rotation=90,
        va="center",
        ha="left" if family == "ffnn" else "right",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
    )


def plot_mode_figure(
    *,
    mode_label: str,
    series_by_family: dict[str, dict[str, dict[str, dict[int, dict[float, float]]]]],
    output_path: Path,
) -> None:
    apply(theme="light", serif=True)
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.2), sharey=True)

    for ax, activation in zip(axes, ACTIVATIONS):
        for metric in ("gate_flip", "projected_magnitude"):
            for family in ("ffnn", "resnet"):
                plot_family_metric(
                    ax,
                    series_by_family[family][activation][metric],
                    family=family,
                    metric=metric,
                )
        for family in ("ffnn", "resnet"):
            annotate_random_chance_gap(
                ax,
                family=family,
                gap_info=find_random_chance_gap(
                    series_by_family[family][activation]["gate_flip"],
                    series_by_family[family][activation]["projected_magnitude"],
                ),
            )

        ax.set_title(activation, fontsize=14)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(r"Intervention strength $\alpha$", fontsize=11)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)

    axes[0].set_ylabel("Accuracy", fontsize=11)

    legend_handles = [
        Line2D([0], [0], color=METRIC_COLORS["gate_flip"], lw=LINE_WIDTH, linestyle="-", label="Gate flip"),
        Line2D([0], [0], color=METRIC_COLORS["projected_magnitude"], lw=LINE_WIDTH, linestyle="-", label="Magnitude replacement"),
        Line2D([0], [0], color="black", lw=2.05, linestyle="-", label="FFNN"),
        Line2D([0], [0], color="black", lw=2.05, linestyle="--", label="ResNet"),
    ]
    fig.legend(
        handles=legend_handles,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
        frameon=False,
        fontsize=10,
        handlelength=1.2,
        columnspacing=1.6,
    )
    fig.text(0.015, 0.5, "Gate Flip And Magnitude Replacement", rotation=90, va="center", fontsize=12)
    fig.suptitle(mode_label, fontsize=13, y=1.12)
    fig.tight_layout(rect=(0.04, 0.02, 1.0, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot FFNN vs ResNet sign-flip and magnitude-replacement top-row figures.")
    parser.add_argument(
        "--ffnn-constant-dir",
        type=Path,
        default=ROOT_DIR / "FFNN_reg" / "results" / "projected_magnitude_constant_only",
    )
    parser.add_argument(
        "--ffnn-gaussian-dir",
        type=Path,
        default=ROOT_DIR / "FFNN_reg" / "results" / "projected_magnitude_gaussian_only",
    )
    parser.add_argument(
        "--resnet-constant-dir",
        type=Path,
        default=ROOT_DIR / "Resnet" / "results" / "projected_magnitude_constant_only",
    )
    parser.add_argument(
        "--resnet-gaussian-dir",
        type=Path,
        default=ROOT_DIR / "Resnet" / "results" / "projected_magnitude_gaussian_only",
    )
    parser.add_argument(
        "--constant-out",
        type=Path,
        default=ROOT_DIR / "interventions" / "results" / "ffnn_resnet_top_constant.png",
    )
    parser.add_argument(
        "--gaussian-out",
        type=Path,
        default=ROOT_DIR / "interventions" / "results" / "ffnn_resnet_top_gaussian.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    constant_series = build_mode_series(
        ffnn_dir=args.ffnn_constant_dir,
        resnet_dir=args.resnet_constant_dir,
    )
    gaussian_series = build_mode_series(
        ffnn_dir=args.ffnn_gaussian_dir,
        resnet_dir=args.resnet_gaussian_dir,
    )

    plot_mode_figure(
        mode_label="Constant Magnitude Replacement",
        series_by_family=constant_series,
        output_path=args.constant_out,
    )
    plot_mode_figure(
        mode_label="Gaussian Magnitude Replacement",
        series_by_family=gaussian_series,
        output_path=args.gaussian_out,
    )


if __name__ == "__main__":
    main()
