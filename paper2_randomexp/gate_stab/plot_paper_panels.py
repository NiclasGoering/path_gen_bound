from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COMPLETE_STATUSES = {"complete", "done", "ok"}
THIS_DIR = Path(__file__).resolve().parent
DEFAULT_ERASURE_JSON = THIS_DIR / "outputs_silusvhn" / "results.json"
DEFAULT_METRICS_JSON = THIS_DIR / "outputs_silusvhn" / "supplementary_metrics.json"
DEFAULT_OUTPUT = THIS_DIR / "outputs_silusvhn" / "paper_figure_svhn.pdf"
DEPTHS = [1, 2, 4, 6, 8, 10]
HEATMAP_WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
ERASURE_PANEL_WIDTHS = [16, 32, 64, 128, 256, 512]
COLLAPSE_WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
ERASURE_FRACTIONS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEPTH_COLORS = {
    1: "#440154",
    2: "#46327E",
    4: "#365C8D",
    6: "#277F8E",
    8: "#1FA187",
    10: "#4AC16D",
}


def load_rows(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("results", [])
        if not rows:
            rows = next((value for value in payload.values() if isinstance(value, list)), [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of rows in {path}")
    return [row for row in rows if isinstance(row, dict)]


def is_complete(row: dict[str, object]) -> bool:
    status = row.get("status")
    if status is None:
        return True
    return str(status).lower() in COMPLETE_STATUSES


def should_exclude(row: dict[str, object]) -> bool:
    test_acc = row.get("test_acc")
    if test_acc is not None and float(test_acc) < 0.25:
        return True
    width = row.get("width")
    depth = row.get("depth")
    if width == 2048 and depth is not None and int(depth) >= 8:
        return True
    n_distinct = row.get("n_distinct_codes")
    if n_distinct is not None and int(n_distinct) <= 1:
        return True
    return False


def load_and_merge(erasure_path: Path, metrics_path: Path) -> dict[tuple[int, int], dict[str, object]]:
    erasure_rows = [row for row in load_rows(erasure_path) if is_complete(row)]
    metrics_rows = [row for row in load_rows(metrics_path) if is_complete(row)]

    merged: dict[tuple[int, int], dict[str, object]] = {}
    for row in erasure_rows:
        if should_exclude(row):
            continue
        key = (int(row["depth"]), int(row["width"]))
        merged[key] = dict(row)

    for row in metrics_rows:
        if should_exclude(row):
            continue
        key = (int(row["depth"]), int(row["width"]))
        if key not in merged:
            merged[key] = dict(row)
        else:
            for field, value in row.items():
                if field not in merged[key] or merged[key].get(field) is None:
                    merged[key][field] = value

    return merged


def curve_mean(row: dict[str, object], frac: float) -> float | None:
    curves = row.get("erasure_curves")
    if not isinstance(curves, dict):
        return None
    payload = curves.get(str(frac))
    if not isinstance(payload, dict):
        return None
    mean = payload.get("mean")
    return None if mean is None else float(mean)


def compute_retained(row: dict[str, object], frac: float = 0.5) -> float | None:
    base = curve_mean(row, 0.0)
    retained = curve_mean(row, frac)
    if base is None or retained is None or base < 0.05:
        return None
    return retained / base


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_erasure_panel(ax: plt.Axes, data: dict[tuple[int, int], dict[str, object]]) -> None:
    cmap = plt.cm.viridis
    for index, width in enumerate(ERASURE_PANEL_WIDTHS):
        row = data.get((8, width))
        if row is None:
            continue
        means = [curve_mean(row, frac) for frac in ERASURE_FRACTIONS]
        if any(value is None for value in means):
            continue
        color = cmap(index / max(len(ERASURE_PANEL_WIDTHS) - 1, 1))
        if width >= 128:
            linewidth = 2.0
            alpha = 1.0
            linestyle = "-"
        else:
            linewidth = 1.0
            alpha = 0.75
            linestyle = "--"
        ax.plot(
            ERASURE_FRACTIONS,
            means,
            marker="o",
            markersize=2.5,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            color=color,
            label=f"w={width}",
        )

    ax.axhline(0.1, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title("(a) Erasure curves (depth 8)", fontsize=9)
    ax.set_xlabel("Erasure fraction", fontsize=8)
    ax.set_ylabel("Sign-kNN test acc.", fontsize=8)
    ax.set_xlim(0.0, 0.9)
    ax.set_ylim(0.05, 0.85)
    ax.legend(fontsize=6, loc="lower left", ncol=2, framealpha=0.9)
    style_axes(ax)


def plot_certificate_panel(ax: plt.Axes, data: dict[tuple[int, int], dict[str, object]]) -> None:
    xs = []
    ys = []
    colors = []
    for row in data.values():
        cert = row.get("B_over_D_avg_test_median")
        sign_knn = row.get("sign_knn_test_acc")
        retained = compute_retained(row, 0.5)
        if cert is None or sign_knn is None or retained is None:
            continue
        cert = float(cert)
        sign_knn = float(sign_knn)
        if cert <= -0.5 or sign_knn <= 0.2:
            continue
        xs.append(cert)
        ys.append(retained)
        colors.append(DEPTH_COLORS.get(int(row["depth"]), "#777777"))

    ax.scatter(xs, ys, c=colors, s=25, alpha=0.85, edgecolors="none")
    x_min = min(xs) if xs else -0.3
    x_max = max(xs) if xs else 0.6
    diag_min = min(x_min, 0.0)
    diag_max = max(x_max, 1.0)
    ax.plot([diag_min, diag_max], [diag_min, diag_max], color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(min(-0.3, x_min - 0.03), max(0.55, x_max + 0.03))
    ax.set_ylim(0.3, 1.05)
    ax.set_title("(b) Certificate vs. empirical", fontsize=9)
    ax.set_xlabel(r"Avg-case cert. $\bar{B}/D$", fontsize=8)
    ax.set_ylabel("Accuracy retained\nat 50% erasure", fontsize=8)
    for depth in DEPTHS:
        ax.scatter([], [], c=DEPTH_COLORS[depth], s=18, label=f"d={depth}")
    ax.legend(fontsize=5, loc="lower right", framealpha=0.9, ncol=2)
    style_axes(ax)


def plot_retained_heatmap(fig: plt.Figure, ax: plt.Axes, data: dict[tuple[int, int], dict[str, object]]) -> None:
    matrix = np.full((len(DEPTHS), len(HEATMAP_WIDTHS)), np.nan, dtype=np.float64)
    for depth_index, depth in enumerate(DEPTHS):
        for width_index, width in enumerate(HEATMAP_WIDTHS):
            row = data.get((depth, width))
            if row is None:
                continue
            retained = compute_retained(row, 0.5)
            if retained is not None:
                matrix[depth_index, width_index] = retained

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#2B2B2B")
    image = ax.imshow(matrix, aspect="auto", origin="lower", vmin=0.3, vmax=1.0, cmap=cmap)
    ax.set_title("(c) Fraction retained at 50% erasure", fontsize=9)
    ax.set_xlabel("Width", fontsize=8)
    ax.set_ylabel("Depth", fontsize=8)
    ax.set_xticks(range(len(HEATMAP_WIDTHS)))
    ax.set_xticklabels(HEATMAP_WIDTHS, fontsize=6, rotation=45)
    ax.set_yticks(range(len(DEPTHS)))
    ax.set_yticklabels(DEPTHS, fontsize=7)
    style_axes(ax)

    for depth_index in range(len(DEPTHS)):
        for width_index in range(len(HEATMAP_WIDTHS)):
            value = matrix[depth_index, width_index]
            if np.isnan(value):
                continue
            color = "white" if value < 0.58 else "black"
            ax.text(width_index, depth_index, f"{value:.2f}", ha="center", va="center", fontsize=5, color=color)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=6)


def plot_collapse_panel(ax: plt.Axes, data: dict[tuple[int, int], dict[str, object]]) -> None:
    ax_right = ax.twinx()
    widths = []
    code_ratios = []
    sign_knn = []

    for width in COLLAPSE_WIDTHS:
        row = data.get((8, width))
        if row is None:
            continue
        n_distinct = row.get("n_distinct_codes")
        n_train = row.get("n_train")
        knn = row.get("sign_knn_test_acc")
        if n_distinct is None or n_train is None or knn is None:
            continue
        widths.append(width)
        code_ratios.append(float(n_distinct) / max(float(n_train), 1.0))
        sign_knn.append(float(knn))

    ax.plot(widths, code_ratios, color="#1F77B4", marker="o", markersize=4, linewidth=1.8, label=r"Distinct codes / $n$")
    ax_right.plot(widths, sign_knn, color="#D62728", marker="s", markersize=4, linewidth=1.8, linestyle="--", label="Sign-kNN test acc.")

    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(width) for width in widths], fontsize=6, rotation=45)
    ax.set_title("(d) Codebook collapse (depth 8)", fontsize=9)
    ax.set_xlabel("Width", fontsize=8)
    ax.set_ylabel(r"Distinct codes / $n$", fontsize=8, color="#1F77B4")
    ax_right.set_ylabel("Sign-kNN test acc.", fontsize=8, color="#D62728")
    ax.set_ylim(-0.05, 1.05)
    ax_right.set_ylim(0.1, 0.85)
    ax.tick_params(axis="y", labelsize=7, colors="#1F77B4")
    ax_right.tick_params(axis="y", labelsize=7, colors="#D62728")
    ax.spines["top"].set_visible(False)
    ax_right.spines["top"].set_visible(False)

    left_handles, left_labels = ax.get_legend_handles_labels()
    right_handles, right_labels = ax_right.get_legend_handles_labels()
    ax.legend(left_handles + right_handles, left_labels + right_labels, fontsize=5, loc="center left", framealpha=0.9)


def plot_signknn_vs_ncm(ax: plt.Axes, data: dict[tuple[int, int], dict[str, object]]) -> None:
    xs = []
    ys = []
    colors = []
    for row in data.values():
        ncm = row.get("nc4_ncm_test_acc")
        sign_knn = row.get("sign_knn_test_acc")
        if ncm is None or sign_knn is None:
            continue
        ncm = float(ncm)
        sign_knn = float(sign_knn)
        if sign_knn <= 0.2:
            continue
        xs.append(ncm)
        ys.append(sign_knn)
        colors.append(DEPTH_COLORS.get(int(row["depth"]), "#777777"))

    ax.scatter(xs, ys, c=colors, s=25, alpha=0.85, edgecolors="none")
    ax.plot([0.1, 0.85], [0.1, 0.85], color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(0.1, 0.85)
    ax.set_ylim(0.1, 0.85)
    ax.set_title("(e) Sign-kNN vs. NCM", fontsize=9)
    ax.set_xlabel("NCM test acc. (continuous)", fontsize=8)
    ax.set_ylabel("Sign-kNN test acc. (binary)", fontsize=8)
    for depth in DEPTHS:
        ax.scatter([], [], c=DEPTH_COLORS[depth], s=18, label=f"d={depth}")
    ax.legend(fontsize=5, loc="lower right", framealpha=0.9, ncol=2)
    style_axes(ax)


def print_key_summary(data: dict[tuple[int, int], dict[str, object]]) -> None:
    print(f"Loaded {len(data)} merged models after filtering.", flush=True)
    for depth, width in [(8, 64), (8, 128), (8, 256), (10, 128), (10, 256)]:
        row = data.get((depth, width))
        if row is None:
            continue
        retained = compute_retained(row, 0.5)
        cert = row.get("B_over_D_avg_test_median")
        ncm = row.get("nc4_ncm_test_acc")
        nc1 = row.get("nc1_sw_over_sb")
        print(
            f"depth {depth} width {width}: "
            f"kNN={float(row['sign_knn_test_acc']):.3f}, "
            f"retained@50%={retained:.3f}, "
            f"B_avg/D={float(cert):.3f}, "
            f"distinct={int(row['n_distinct_codes'])}/{int(row['n_train'])}, "
            f"NCM={float(ncm):.3f}, "
            f"NC1={float(nc1):.2f}, "
            f"eps1={row.get('epsilon_1', '?')}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the final paper figure for the SVHN sign-code erasure experiment.")
    parser.add_argument("--erasure_json", type=Path, default=DEFAULT_ERASURE_JSON)
    parser.add_argument("--metrics_json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6,
            "grid.alpha": 0.25,
        }
    )

    data = load_and_merge(args.erasure_json, args.metrics_json)
    if not data:
        raise ValueError("No valid merged models found after filtering.")

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), gridspec_kw={"wspace": 0.45})
    plot_erasure_panel(axes[0], data)
    plot_certificate_panel(axes[1], data)
    plot_retained_heatmap(fig, axes[2], data)
    plot_collapse_panel(axes[3], data)
    plot_signknn_vs_ncm(axes[4], data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.output}", flush=True)
    print_key_summary(data)


if __name__ == "__main__":
    main()
