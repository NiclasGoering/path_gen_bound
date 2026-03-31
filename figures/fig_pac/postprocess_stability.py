"""
Postprocess PAC stability results.

Reads an existing results.json, adds relative collapse metrics, writes an
augmented JSON file, and plots Panel B with family-aware styling.

Usage:
  python postprocess_stability.py \
    --results /home/goring/path_gen_bound/figures/fig_pac/stability_out/results.json \
    --outdir /home/goring/path_gen_bound/figures/fig_pac/stability_out
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


COLORS = {
    "relu": "#e74c3c",
    "silu": "#3498db",
    "gelu": "#2ecc71",
    "tanh": "#9b59b6",
    "relu_cf10": "#f1948a",
    "relu_cf20": "#f5b7b1",
    "relu_cf40": "#fadbd8",
    "ffnn": "#e67e22",
    "resnet50_pretrained": "#1abc9c",
    "vit_b16_pretrained": "#2980b9",
    "dinov2_b14_pretrained": "#8e44ad",
    "relu_traj_ep1": "#fadbd8",
    "relu_traj_ep5": "#f1948a",
    "relu_traj_ep10": "#ec7063",
    "relu_traj_ep25": "#e74c3c",
    "relu_traj_ep50": "#cb4335",
    "relu_traj_ep100": "#b03a2e",
    "relu_traj_ep200": "#922b21",
}

Y_KEY_MAP = {
    "abs90": "collapse_knn_90",
    "abs80": "collapse_knn_80",
    "net90": "collapse_net_90",
    "graph50": "collapse_graph_50",
    "rel95": "collapse_rel_95",
    "rel90": "collapse_rel_90",
    "rel80": "collapse_rel_80",
}

FAMILY_STYLE = {
    "cifar_resnet18": {"marker": "o", "size": 80, "label": "CIFAR ResNet-18"},
    "pretrained": {"marker": "D", "size": 90, "label": "Pretrained (ImageNet)"},
    "ffnn": {"marker": "s", "size": 80, "label": "FFNN"},
    "resnet18_traj": {"marker": "^", "size": 70, "label": "Training trajectory"},
    "unknown": {"marker": "o", "size": 70, "label": "Unknown"},
}


def load_results(path):
    with open(path) as f:
        return json.load(f)


def save_results(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def interpolate_collapse(sigmas, accs, threshold):
    for idx in range(1, len(sigmas)):
        a0 = accs[idx - 1]
        a1 = accs[idx]
        if a0 >= threshold > a1:
            x0 = math.log10(sigmas[idx - 1])
            x1 = math.log10(sigmas[idx])
            frac = (threshold - a0) / (a1 - a0)
            return 10 ** (x0 + frac * (x1 - x0))
    return None


def add_relative_collapse_fields(data):
    for model in data.get("models", []):
        sigma_results = model.get("sigma_results", [])
        sigmas = [row.get("sigma") for row in sigma_results]
        knn_accs = [row.get("knn_acc") for row in sigma_results]
        clean_knn_acc = model.get("clean_knn_acc")
        if not sigmas or clean_knn_acc is None:
            model["collapse_rel_95"] = None
            model["collapse_rel_90"] = None
            model["collapse_rel_80"] = None
            continue
        model["collapse_rel_95"] = interpolate_collapse(sigmas, knn_accs, clean_knn_acc * 0.95)
        model["collapse_rel_90"] = interpolate_collapse(sigmas, knn_accs, clean_knn_acc * 0.90)
        model["collapse_rel_80"] = interpolate_collapse(sigmas, knn_accs, clean_knn_acc * 0.80)
    return data


def get_model_color(model):
    return COLORS.get(model["name"], COLORS.get(model.get("act", ""), "#4b5563"))


def valid_xy(x, y):
    if x is None or y is None:
        return False
    if not np.isfinite(x) or not np.isfinite(y):
        return False
    return x > 0 and y > 0


def make_y_axis_label(y_key):
    if y_key == "collapse_rel_95":
        pct = 95
    elif y_key == "collapse_rel_90":
        pct = 90
    elif y_key == "collapse_rel_80":
        pct = 80
    else:
        pct = None

    if pct is not None:
        return f"σ_collapse (k-NN acc drops to {pct}% of clean)  [×10⁻³]"
    if y_key == "collapse_knn_90":
        return "σ_collapse (k-NN acc drops below 90%)  [×10⁻³]"
    if y_key == "collapse_knn_80":
        return "σ_collapse (k-NN acc drops below 80%)  [×10⁻³]"
    if y_key == "collapse_net_90":
        return "σ_collapse (network acc drops below 90%)  [×10⁻³]"
    if y_key == "collapse_graph_50":
        return "σ_collapse (graph preservation drops below 50%)  [×10⁻³]"
    return "σ_collapse  [×10⁻³]"


def plot_panel_b(data, outdir, panel_b_y):
    y_key = Y_KEY_MAP[panel_b_y]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))

    grouped = {}
    for model in data.get("models", []):
        family = model.get("family", "unknown") or "unknown"
        grouped.setdefault(family, []).append(model)

    traj_points = []
    all_x = []
    all_y = []

    for family, models in grouped.items():
        style = FAMILY_STYLE.get(family, FAMILY_STYLE["unknown"])
        for model in models:
            x = model.get("s_star_old")
            y = model.get(y_key)
            if not valid_xy(x, y):
                continue
            x_ms = x * 1000.0
            y_ms = y * 1000.0
            all_x.append(x_ms)
            all_y.append(y_ms)
            ax.scatter(
                x_ms,
                y_ms,
                c=get_model_color(model),
                marker=style["marker"],
                s=style["size"],
                edgecolors="black",
                linewidth=0.6,
                zorder=5,
            )
            if family == "resnet18_traj":
                traj_points.append((model.get("checkpoint_epoch"), x_ms, y_ms))

    traj_points = [
        point for point in traj_points
        if point[0] is not None and valid_xy(point[1] / 1000.0, point[2] / 1000.0)
    ]
    traj_points.sort(key=lambda point: point[0])
    if len(traj_points) >= 2:
        ax.plot(
            [point[1] for point in traj_points],
            [point[2] for point in traj_points],
            linestyle="--",
            color="#6b7280",
            linewidth=1.2,
            zorder=2,
        )

    if len(all_x) >= 2:
        coeffs = np.polyfit(np.array(all_x), np.array(all_y), 1)
        x_fit = np.linspace(min(all_x) * 0.9, max(all_x) * 1.1, 100)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(x_fit, y_fit, color="#9ca3af", linewidth=1.0, alpha=0.6, zorder=1)
        r_val = np.corrcoef(np.array(all_x), np.array(all_y))[0, 1]
        ax.text(
            0.05,
            0.93,
            f"$r = {r_val:.3f}$",
            transform=ax.transAxes,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d1d5db", alpha=0.9),
        )

    ax.set_xlabel(r"$\bar{\gamma}/\bar{\rho}$  [$\times 10^{-3}$]", fontsize=10)
    ax.set_ylabel(make_y_axis_label(y_key), fontsize=10)
    ax.set_title("B.  Margin-to-sensitivity ratio predicts collapse", fontsize=11.5, fontweight="bold", loc="left")
    ax.grid(True, alpha=0.15)

    ax.text(
        0.98,
        0.42,
        "$\\bar{\\gamma}/\\bar{\\rho}$ controls both:\n"
        "• Our bound ($\\gamma$ large $\\Rightarrow$ $Q_1$ small)\n"
        "• PAC-Bayes ($s \\ll \\gamma/\\rho$ sufficient)",
        transform=ax.transAxes,
        fontsize=7.5,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f9fafb", ec="#d1d5db", alpha=0.9),
    )

    legend_items = []
    for family in ("cifar_resnet18", "pretrained", "ffnn", "resnet18_traj"):
        if family not in grouped:
            continue
        style = FAMILY_STYLE[family]
        legend_items.append(
            Line2D(
                [0],
                [0],
                marker=style["marker"],
                linestyle="None",
                markersize=math.sqrt(style["size"]),
                markerfacecolor="#9ca3af",
                markeredgecolor="black",
                label=style["label"],
            )
        )
    if legend_items:
        ax.legend(handles=legend_items, fontsize=8, loc="lower right")

    plt.tight_layout()
    outdir = Path(outdir)
    fig.savefig(outdir / "panel_b_postprocessed.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(outdir / "panel_b_postprocessed.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="/home/goring/path_gen_bound/figures/fig_pac/stability_out/results.json",
    )
    parser.add_argument(
        "--outdir",
        default="/home/goring/path_gen_bound/figures/fig_pac/stability_out",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Path for the augmented JSON. Default: <outdir>/results_postprocessed.json",
    )
    parser.add_argument(
        "--panel-b-y",
        choices=["abs90", "abs80", "net90", "graph50", "rel95", "rel90", "rel80"],
        default="rel95",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_results(args.results)
    data = add_relative_collapse_fields(data)

    output_json = Path(args.output_json) if args.output_json else outdir / "results_postprocessed.json"
    save_results(output_json, data)
    plot_panel_b(data, outdir, args.panel_b_y)


if __name__ == "__main__":
    main()
