from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
CORR_DIR = ROOT_DIR / "correlation_fig"
if str(CORR_DIR) not in sys.path:
    sys.path.insert(0, str(CORR_DIR))

from slim_plotter import apply, color


ACTIVATIONS = ["relu", "silu", "gelu", "tanh"]
TOP_METRICS = {
    "gate_flip": color("red"),
    "projected_magnitude": color("blue"),
}
TRANSPLANT_COLORS = {
    ("same_class", "sign_from_recipient_mag_from_donor"): color("blue"),
    ("same_class", "sign_from_donor_mag_from_recipient"): color("orange"),
    ("different_class", "sign_from_recipient_mag_from_donor"): color("green"),
    ("different_class", "sign_from_donor_mag_from_recipient"): color("red"),
}
FAMILY_LINESTYLE = {
    "ffnn": "-",
    "resnet": "--",
}
FAMILY_RIBBON_ALPHA = {
    "ffnn": 0.12,
    "resnet": 0.18,
}
TOP_ROW_TITLE = "Gate Flip And Magnitude Replacement"
BOTTOM_ROW_TITLE = "Transplant By Layer"
RESNET_TRANSPLANT_TITLE = "ResNet Transplant By Site"


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def infer_activation(name: str) -> str:
    lowered = name.lower()
    for activation in ACTIVATIONS:
        if activation in lowered:
            return activation
    raise ValueError(f"Could not infer activation from: {name}")


def summarize_seed_series(seed_to_values: dict[int, dict[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_values = sorted({float(x) for values in seed_to_values.values() for x in values})
    means = []
    stds = []
    for x_value in x_values:
        seed_values = [values[x_value] for values in seed_to_values.values() if x_value in values]
        means.append(float(np.mean(seed_values)))
        stds.append(float(np.std(seed_values)))
    return np.asarray(x_values), np.asarray(means), np.asarray(stds)


def summarize_seed_layers(seed_to_values: dict[int, dict[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return summarize_seed_series(seed_to_values)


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


def collect_ffnn_transplant_series(payload: dict[str, Any]) -> dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]]:
    data: dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]] = {
        activation: {key: defaultdict(dict) for key in TRANSPLANT_COLORS}
        for activation in ACTIVATIONS
    }

    for item in payload.get("results", []):
        activation = str(item["activation"])
        seed = int(item["seed_index"])
        for row in item["transplant"]["results"]:
            if str(row.get("scope")) != "single_layer":
                continue
            key = (str(row["pairing"]), str(row["direction"]))
            layer_index = float(row["layer_index"])
            data[activation][key][seed][layer_index] = float(row["mean_accuracy"])
    return data


def ordered_resnet_scope_items(scopes: Iterable[str]) -> list[tuple[float, str]]:
    ordered: list[tuple[float, str]] = []
    if "stem" in scopes:
        ordered.append((1.0, "stem"))
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        for block_index in (0, 1):
            for suffix in ("branch", "output"):
                scope = f"{layer_name}.{block_index}.{suffix}"
                if scope in scopes:
                    ordered.append((float(len(ordered) + 1), scope))
    return ordered


def collect_resnet_transplant_series(
    payload: dict[str, Any],
) -> tuple[dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]], dict[float, str]]:
    data: dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]] = {
        activation: {key: defaultdict(dict) for key in TRANSPLANT_COLORS}
        for activation in ACTIVATIONS
    }
    seen_scopes: set[str] = set()

    for item in payload.get("results", []):
        activation = infer_activation(str(item["checkpoint_name"]))
        seed = int(item.get("seed_index", 0))
        grouped: dict[tuple[tuple[str, str], str], list[float]] = defaultdict(list)
        for row in item["results"]:
            scope = str(row["scope"])
            if scope == "all_layers":
                continue
            key = (str(row["pairing"]), str(row["direction"]))
            grouped[(key, scope)].append(float(row["accuracy"]))
            seen_scopes.add(scope)
        scope_positions = dict(ordered_resnet_scope_items(seen_scopes))
        inverse_scope_positions = {scope: xpos for xpos, scope in scope_positions.items()}
        for (key, scope), values in grouped.items():
            data[activation][key][seed][inverse_scope_positions[scope]] = float(np.mean(values))

    scope_positions = dict(ordered_resnet_scope_items(seen_scopes))
    return data, scope_positions


def plot_seed_summary(
    ax: plt.Axes,
    seed_to_values: dict[int, dict[float, float]],
    *,
    color_value: str,
    linestyle: str,
    label: str | None,
) -> None:
    if not seed_to_values:
        return
    x_values, means, stds = summarize_seed_series(seed_to_values)
    ax.plot(x_values, means, color=color_value, linestyle=linestyle, linewidth=2.0, label=label)
    ax.fill_between(x_values, means - stds, means + stds, color=color_value, alpha=0.14 if linestyle == "-" else 0.18)


def plot_top_row(
    axes: np.ndarray,
    ffnn_top: dict[str, dict[str, dict[int, dict[float, float]]]],
    resnet_top: dict[str, dict[str, dict[int, dict[float, float]]]],
) -> None:
    for col_index, activation in enumerate(ACTIVATIONS):
        ax = axes[0, col_index]
        ax.set_box_aspect(1)

        for metric_name, metric_color in TOP_METRICS.items():
            plot_seed_summary(
                ax,
                ffnn_top[activation][metric_name],
                color_value=metric_color,
                linestyle=FAMILY_LINESTYLE["ffnn"],
                label=f"FFNN {metric_name.replace('_', ' ')}" if col_index == 0 else None,
            )
            plot_seed_summary(
                ax,
                resnet_top[activation][metric_name],
                color_value=metric_color,
                linestyle=FAMILY_LINESTYLE["resnet"],
                label=f"ResNet {metric_name.replace('_', ' ')}" if col_index == 0 else None,
            )

        ax.set_title(activation, fontsize=16)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(r"Intervention strength $\alpha$", fontsize=13)
        ax.grid(alpha=0.22)
        if col_index == 0:
            ax.set_ylabel("Accuracy", fontsize=13)


def plot_transplant_family(
    ax: plt.Axes,
    activation: str,
    family: str,
    family_data: dict[tuple[str, str], dict[int, dict[float, float]]],
    *,
    label_prefix: str | None,
) -> None:
    for key, curve_color in TRANSPLANT_COLORS.items():
        seed_to_values = family_data[key]
        if not seed_to_values:
            continue
        x_values, means, stds = summarize_seed_layers(seed_to_values)
        pairing, direction = key
        label = None
        if label_prefix is not None:
            label = f"{label_prefix} | {pairing} | {direction}"
        ax.plot(
            x_values,
            means,
            color=curve_color,
            linestyle=FAMILY_LINESTYLE[family],
            linewidth=2.0,
            label=label,
        )
        ax.fill_between(
            x_values,
            means - stds,
            means + stds,
            color=curve_color,
            alpha=FAMILY_RIBBON_ALPHA[family],
        )


def plot_bottom_row(
    axes: np.ndarray,
    ffnn_transplant: dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]],
    resnet_scope_positions: dict[float, str],
) -> None:
    resnet_tick_positions = sorted(resnet_scope_positions)
    resnet_tick_labels = [resnet_scope_positions[pos].replace("layer", "L").replace(".branch", "b").replace(".output", "o") for pos in resnet_tick_positions]

    for col_index, activation in enumerate(ACTIVATIONS):
        ax = axes[1, col_index]
        ax.set_box_aspect(1)

        plot_transplant_family(
            ax,
            activation,
            "ffnn",
            ffnn_transplant[activation],
            label_prefix="FFNN" if col_index == 0 else None,
        )

        ax.grid(alpha=0.22)
        if col_index == 0:
            ax.set_ylabel("Accuracy", fontsize=13)
        ax.set_xlabel("Layer index", fontsize=13)

        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.set_xticklabels(["1", "2", "3", "4", "5", "6"])


def plot_resnet_transplant_grid(
    resnet_transplant: dict[str, dict[tuple[str, str], dict[int, dict[float, float]]]],
    resnet_scope_positions: dict[float, str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(
        nrows=1,
        ncols=4,
        figsize=(16.0, 4.9),
        sharey=True,
    )
    fig.subplots_adjust(left=0.07, right=0.995, top=0.83, bottom=0.29, wspace=0.18)

    tick_positions = sorted(resnet_scope_positions)
    tick_labels = [
        resnet_scope_positions[pos].replace("layer", "L").replace(".branch", "b").replace(".output", "o")
        for pos in tick_positions
    ]

    for col_index, activation in enumerate(ACTIVATIONS):
        ax = axes[col_index]
        ax.set_box_aspect(1)
        plot_transplant_family(
            ax,
            activation,
            "resnet",
            resnet_transplant[activation],
            label_prefix="ResNet" if col_index == 0 else None,
        )
        ax.set_title(activation, fontsize=16)
        ax.grid(alpha=0.22)
        ax.set_xlabel("ResNet site", fontsize=13)
        if col_index == 0:
            ax.set_ylabel("Accuracy", fontsize=13)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=55, ha="right", fontsize=9)

    transplant_handles = [
        plt.Line2D([], [], color=curve_color, linestyle="--", linewidth=2.0, label=f"{pairing} | {direction}")
        for (pairing, direction), curve_color in TRANSPLANT_COLORS.items()
    ]
    fig.legend(
        handles=transplant_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(RESNET_TRANSPLANT_TITLE, fontsize=17, y=0.995)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_legends(fig: plt.Figure, axes: np.ndarray) -> None:
    metric_handles = [
        plt.Line2D([], [], color=TOP_METRICS["gate_flip"], linestyle="-", linewidth=2.0, label="Gate flip"),
        plt.Line2D([], [], color=TOP_METRICS["projected_magnitude"], linestyle="-", linewidth=2.0, label="Magnitude replacement"),
        plt.Line2D([], [], color="black", linestyle="-", linewidth=2.0, label="FFNN"),
        plt.Line2D([], [], color="black", linestyle="--", linewidth=2.0, label="ResNet"),
    ]
    transplant_handles = [
        plt.Line2D([], [], color=curve_color, linestyle="-", linewidth=2.0, label=f"{pairing} | {direction}")
        for (pairing, direction), curve_color in TRANSPLANT_COLORS.items()
    ]

    fig.legend(
        handles=metric_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        frameon=False,
        fontsize=12,
    )
    fig.legend(
        handles=transplant_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        fontsize=11,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ffnn-gate-flip",
        type=Path,
        default=Path("/home/goring/path_gen_bound/FFNN_reg/results/sign_geometry_gate_flip4/gate_flip_all_checkpoints.json"),
    )
    parser.add_argument(
        "--ffnn-projected",
        type=Path,
        default=Path("/home/goring/path_gen_bound/FFNN_reg/results/sign_geometry_gate_flip4/projected_magnitude_all_checkpoints.json"),
    )
    parser.add_argument(
        "--ffnn-transplant",
        type=Path,
        default=Path("/home/goring/path_gen_bound/FFNN_reg/results/sign_geometry_gate_flip4/transplant_all_checkpoints.json"),
    )
    parser.add_argument(
        "--resnet-gate-flip",
        type=Path,
        default=Path("/home/goring/path_gen_bound/Resnet/results/sign_geometry_gate_flip3/gate_flip_results.json"),
    )
    parser.add_argument(
        "--resnet-projected",
        type=Path,
        default=Path("/home/goring/path_gen_bound/Resnet/results/sign_geometry_gate_flip3/projected_magnitude_results.json"),
    )
    parser.add_argument(
        "--resnet-transplant",
        type=Path,
        default=Path("/home/goring/path_gen_bound/Resnet/results/sign_geometry_gate_flip3/transplant_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/interventions/results/ffnn_resnet_interventions_grid2.png"),
    )
    parser.add_argument(
        "--resnet-transplant-output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/interventions/results/resnet_transplant_grid2.png"),
    )
    args = parser.parse_args()

    apply(theme="light", serif=True)

    ffnn_top = collect_ffnn_top_series(
        load_json(args.ffnn_gate_flip),
        load_json(args.ffnn_projected),
    )
    resnet_top = collect_resnet_top_series(
        load_json(args.resnet_gate_flip),
        load_json(args.resnet_projected),
    )
    ffnn_transplant = collect_ffnn_transplant_series(load_json(args.ffnn_transplant))
    resnet_transplant, resnet_scope_positions = collect_resnet_transplant_series(load_json(args.resnet_transplant))

    fig, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(16.0, 9.2),
        sharey="row",
    )
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.16, wspace=0.18, hspace=0.33)

    plot_top_row(axes, ffnn_top, resnet_top)
    plot_bottom_row(axes, ffnn_transplant, resnet_scope_positions)
    build_legends(fig, axes)

    fig.text(0.012, 0.73, TOP_ROW_TITLE, rotation=90, va="center", ha="center", fontsize=15)
    fig.text(0.012, 0.29, BOTTOM_ROW_TITLE, rotation=90, va="center", ha="center", fontsize=15)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    plot_resnet_transplant_grid(resnet_transplant, resnet_scope_positions, args.resnet_transplant_output)


if __name__ == "__main__":
    main()
