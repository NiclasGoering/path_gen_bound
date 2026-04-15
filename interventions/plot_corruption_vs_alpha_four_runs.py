from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
CORR_DIR = ROOT_DIR / "correlation_fig"
if str(CORR_DIR) not in sys.path:
    sys.path.insert(0, str(CORR_DIR))

from slim_plotter import apply


ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
ACTIVATION_COLORS = {
    "relu": "#d95f02",
    "silu": "#1b9e77",
    "gelu": "#7570b3",
    "tanh": "#e7298a",
}
METHOD_LINESTYLES = {
    "gate_flip": "-",
    "projected_magnitude": "--",
}
METHOD_LABELS = {
    "gate_flip": "sign flip",
    "projected_magnitude": "magnitude",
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
    raise ValueError(f"Could not infer activation from {name}")


def summarize_seed_series(seed_to_values: dict[int, dict[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = sorted({float(x) for values in seed_to_values.values() for x in values})
    means: list[float] = []
    stds: list[float] = []
    for x_value in x_values:
        sample = [values[x_value] for values in seed_to_values.values() if x_value in values]
        means.append(float(np.mean(sample)))
        stds.append(float(np.std(sample)))
    return np.asarray(x_values), np.asarray(means), np.asarray(stds)


def collect_ffnn_run(run_dir: Path) -> dict[str, dict[str, dict[int, dict[float, float]]]]:
    data: dict[str, dict[str, dict[int, dict[float, float]]]] = {
        activation: {
            "gate_flip": defaultdict(dict),
            "projected_magnitude": defaultdict(dict),
        }
        for activation in ACTIVATIONS
    }

    for path in sorted(run_dir.glob("*/*gate_flip_results.json")):
        payload = load_json(path)
        activation = str(payload["activation"])
        seed = int(payload["seed_index"])
        for row in payload["gate_flip"]["results"]:
            data[activation]["gate_flip"][seed][float(row["flip_prob"])] = 1.0 - float(row["mean_accuracy"])

    for path in sorted(run_dir.glob("*/*projected_magnitude_results.json")):
        payload = load_json(path)
        activation = str(payload["activation"])
        seed = int(payload["seed_index"])
        for row in payload["projected_magnitude"]["results"]:
            if str(row.get("scope")) != "all_layers":
                continue
            data[activation]["projected_magnitude"][seed][float(row["replace_prob"])] = 1.0 - float(row["mean_accuracy"])

    return data


def collect_resnet_run(run_dir: Path) -> dict[str, dict[str, dict[int, dict[float, float]]]]:
    data: dict[str, dict[str, dict[int, dict[float, float]]]] = {
        activation: {
            "gate_flip": defaultdict(dict),
            "projected_magnitude": defaultdict(dict),
        }
        for activation in ACTIVATIONS
    }

    for path in sorted(run_dir.glob("*/*gate_flip_results.json")):
        payload = load_json(path)
        activation = infer_activation(str(payload["checkpoint_name"]))
        seed = int(payload.get("seed_index", 0))
        grouped: dict[float, list[float]] = defaultdict(list)
        for row in payload["results"]:
            grouped[float(row["flip_prob"])].append(1.0 - float(row["accuracy"]))
        for alpha, values in grouped.items():
            data[activation]["gate_flip"][seed][alpha] = float(np.mean(values))

    for path in sorted(run_dir.glob("*/*projected_magnitude_results.json")):
        payload = load_json(path)
        activation = infer_activation(str(payload["checkpoint_name"]))
        seed = int(payload.get("seed_index", 0))
        grouped: dict[float, list[float]] = defaultdict(list)
        for row in payload["results"]:
            if str(row.get("scope")) != "all_layers":
                continue
            grouped[float(row["replace_prob"])].append(1.0 - float(row["accuracy"]))
        for alpha, values in grouped.items():
            data[activation]["projected_magnitude"][seed][alpha] = float(np.mean(values))

    return data


def plot_panel(
    ax: plt.Axes,
    panel_data: dict[str, dict[str, dict[int, dict[float, float]]]],
    title: str,
) -> None:
    for activation in ACTIVATIONS:
        for method in ("gate_flip", "projected_magnitude"):
            seed_to_values = panel_data[activation][method]
            if not seed_to_values:
                continue
            xs, means, stds = summarize_seed_series(seed_to_values)
            ax.plot(
                xs,
                means,
                color=ACTIVATION_COLORS[activation],
                linestyle=METHOD_LINESTYLES[method],
                linewidth=2.0,
                label=f"{activation} {METHOD_LABELS[method]}",
            )
            ax.fill_between(xs, means - stds, means + stds, color=ACTIVATION_COLORS[activation], alpha=0.12)

    ax.set_title(title, fontsize=14)
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"Intervention strength $\alpha$")
    ax.set_ylabel("Corruption (1 - accuracy)")
    ax.grid(alpha=0.22)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ffnn-constant",
        type=Path,
        default=Path("/home/goring/path_gen_bound/FFNN_reg/results/projected_magnitude_constant_only"),
    )
    parser.add_argument(
        "--ffnn-gaussian",
        type=Path,
        default=Path("/home/goring/path_gen_bound/FFNN_reg/results/projected_magnitude_gaussian_only"),
    )
    parser.add_argument(
        "--resnet-constant",
        type=Path,
        default=Path("/home/goring/path_gen_bound/Resnet/results/projected_magnitude_constant_only"),
    )
    parser.add_argument(
        "--resnet-gaussian",
        type=Path,
        default=Path("/home/goring/path_gen_bound/Resnet/results/projected_magnitude_gaussian_only"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/interventions/results/corruption_vs_alpha_four_runs.png"),
    )
    args = parser.parse_args()

    apply(theme="light", serif=True)

    panel_specs = [
        ("FFNN constant", collect_ffnn_run(args.ffnn_constant)),
        ("FFNN gaussian", collect_ffnn_run(args.ffnn_gaussian)),
        ("ResNet constant", collect_resnet_run(args.resnet_constant)),
        ("ResNet gaussian", collect_resnet_run(args.resnet_gaussian)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), sharex=True, sharey=True)
    for ax, (title, panel_data) in zip(axes.flat, panel_specs, strict=True):
        plot_panel(ax, panel_data, title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Corruption Vs Alpha Across Four Reruns", fontsize=16)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
