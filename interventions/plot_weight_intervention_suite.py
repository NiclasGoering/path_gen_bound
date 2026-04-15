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

from slim_plotter import apply, color


INTERVENTION_STYLES = {
    "random_weight": ("Standard Perturbation", "#111111"),
    "magnitude_only": ("Magnitude Only", color("blue")),
    "targeted_sign_flip": ("Targeted Sign Flip", color("red")),
    "mutual_information_sign_flip": ("MI Sign Flip", color("green")),
    "efficiency_sign_flip": ("Efficiency Sign Flip", color("orange")),
}
INTERVENTION_MARKERS = {
    "random_weight": None,
    "magnitude_only": None,
    "targeted_sign_flip": "o",
    "mutual_information_sign_flip": "s",
    "efficiency_sign_flip": "D",
}
ACTIVATIONS = ("relu", "silu", "gelu", "tanh")


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _row_value(row: dict[str, Any], key: str) -> float:
    if key in row:
        return float(row[key])
    if key == "test_error_mean" and "test_error" in row:
        return float(row["test_error"])
    if key == "epsilon_observed" and "epsilon_fraction_observed" in row:
        return float(row["epsilon_fraction_observed"])
    raise KeyError(key)


def summarize_seed_rows(
    seed_rows: dict[int, list[dict[str, Any]]],
    *,
    x_key: str,
    y_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not seed_rows:
        return np.asarray([]), np.asarray([]), np.asarray([])
    length = min(len(rows) for rows in seed_rows.values())
    xs = []
    ys = []
    for index in range(length):
        xs.append(float(np.mean([_row_value(rows[index], x_key) for rows in seed_rows.values()])))
        ys.append([_row_value(rows[index], y_key) for rows in seed_rows.values()])
    means = np.asarray([float(np.mean(values)) for values in ys], dtype=float)
    stds = np.asarray([float(np.std(values)) for values in ys], dtype=float)
    return np.asarray(xs, dtype=float), means, stds


def collect_series(
    payload: dict[str, Any],
    *,
    family: str,
) -> dict[str, dict[str, dict[int, list[dict[str, Any]]]]]:
    series: dict[str, dict[str, dict[int, list[dict[str, Any]]]]] = {
        activation: {name: defaultdict(list) for name in INTERVENTION_STYLES}
        for activation in ACTIVATIONS
    }
    for item in payload.get("results", []):
        if str(item.get("family", "")).lower() != family:
            continue
        activation = str(item["activation"]).lower()
        if activation not in series:
            continue
        seed = int(item.get("seed_index", 0) or 0)
        interventions = item.get("interventions", {})
        for intervention_name in INTERVENTION_STYLES:
            rows = interventions.get(intervention_name, {}).get("results", [])
            if rows:
                series[activation][intervention_name][seed] = rows
    return series


def validate_series(series: dict[str, dict[str, dict[int, list[dict[str, Any]]]]]) -> None:
    total_standard = sum(len(series[activation]["random_weight"]) for activation in ACTIVATIONS)
    if total_standard == 0:
        raise ValueError(
            "No FFNN standard-perturbation curves were found in the results JSON. "
            "This usually means the suite was run before the random-weight fix; rerun the FFNN suite first."
        )


def available_activations(series: dict[str, dict[str, dict[int, list[dict[str, Any]]]]]) -> list[str]:
    ordered: list[str] = []
    for activation in ACTIVATIONS:
        if any(series[activation][name] for name in INTERVENTION_STYLES):
            ordered.append(activation)
    return ordered


def _plot_activation_panel(
    ax: plt.Axes,
    series_for_activation: dict[str, dict[int, list[dict[str, Any]]]],
) -> None:
    for intervention_name, (label, line_color) in INTERVENTION_STYLES.items():
        seed_rows = series_for_activation[intervention_name]
        x_values, means, stds = summarize_seed_rows(
            seed_rows,
            x_key="epsilon_fraction_observed",
            y_key="test_error_mean",
        )
        if x_values.size == 0:
            continue
        order = np.argsort(x_values)
        x_values = x_values[order]
        means = means[order]
        stds = stds[order]
        ax.plot(
            x_values,
            means,
            color=line_color,
            linewidth=2.6,
            label=label,
            marker=INTERVENTION_MARKERS[intervention_name],
            markersize=5.0 if INTERVENTION_MARKERS[intervention_name] else 0.0,
        )
        ax.fill_between(x_values, means - stds, means + stds, color=line_color, alpha=0.14)


def plot_ffnn_panel(payload: dict[str, Any], output_path: Path) -> None:
    series = collect_series(payload, family="ffnn")
    validate_series(series)
    activations = available_activations(series)
    if not activations:
        raise ValueError("No FFNN activations with data were found in the results JSON.")
    fig, axes = plt.subplots(1, len(activations), figsize=(4.6 * len(activations), 4.6), constrained_layout=True)
    apply()
    if len(activations) == 1:
        axes = [axes]
    for col_index, activation in enumerate(activations):
        ax = axes[col_index]
        ax.set_box_aspect(1)
        _plot_activation_panel(ax, series[activation])
        ax.set_title(activation, fontsize=16)
        if col_index == 0:
            ax.set_ylabel("FFNN Test Error", fontsize=14)
        ax.set_xlabel(r"$\epsilon / \|W\|_2$", fontsize=13)
        ax.set_xscale("symlog", linthresh=1.0e-5, linscale=1.0)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(handles), 5), frameon=False, bbox_to_anchor=(0.5, 1.08))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ffnn_individual(payload: dict[str, Any], outdir: Path) -> None:
    series = collect_series(payload, family="ffnn")
    validate_series(series)
    for activation in available_activations(series):
        fig, ax = plt.subplots(figsize=(6.2, 4.8), constrained_layout=True)
        apply()
        _plot_activation_panel(ax, series[activation])
        ax.set_title(f"FFNN | {activation}", fontsize=15)
        ax.set_xlabel(r"$\epsilon / \|W\|_2$", fontsize=13)
        ax.set_ylabel("Test Error", fontsize=13)
        ax.set_xscale("symlog", linthresh=1.0e-5, linscale=1.0)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.18)
        ax.legend(frameon=False)
        path = outdir / f"ffnn_{activation}_epsilon_vs_test_error.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot FFNN epsilon-vs-test-error curves for the weight intervention suite.")
    parser.add_argument(
        "results_json",
        nargs="?",
        default=ROOT_DIR / "interventions" / "results" / "weight_intervention_suite" / "combined_results.json",
        type=Path,
        help="Path to combined_results.json from run_weight_intervention_suite.py",
    )
    parser.add_argument(
        "--panel-out",
        type=Path,
        default=ROOT_DIR / "interventions" / "results" / "weight_intervention_suite" / "ffnn_epsilon_vs_test_error_panel.png",
        help="Output path for the FFNN 1x4 panel plot.",
    )
    parser.add_argument(
        "--individual-dir",
        type=Path,
        default=ROOT_DIR / "interventions" / "results" / "weight_intervention_suite" / "ffnn_by_activation",
        help="Directory for individual FFNN activation plots.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = load_json(args.results_json)
    if payload.get("errors"):
        print(f"Warning: plotter found {len(payload['errors'])} checkpoint errors in {args.results_json}", flush=True)
    plot_ffnn_panel(payload, args.panel_out)
    plot_ffnn_individual(payload, args.individual_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
