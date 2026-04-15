from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SUMMARY_JSON = (
    THIS_DIR / "outputs_silusvhn2" / "extended_metrics_wle_1024" / "summary.json"
)


def load_rows(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("rows", [])
        if not rows:
            rows = next((value for value in payload.values() if isinstance(value, list)), [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list-like rows in {path}")
    return [row for row in rows if isinstance(row, dict)]


def require_keys(rows: list[dict[str, object]], keys: list[str]) -> None:
    missing = [key for key in keys if not any(row.get(key) is not None for row in rows)]
    if missing:
        raise ValueError(
            "Summary is missing required active-code metrics. "
            f"Missing keys: {missing}. Re-run run_extended_metrics.py with --overwrite."
        )


def aggregate_rows(rows: list[dict[str, object]], key: str) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in rows:
        if row.get(key) is None:
            continue
        grouped[(int(row["depth"]), int(row["width"]))].append(float(row[key]))

    aggregated = []
    for (depth, width), values in sorted(grouped.items()):
        aggregated.append(
            {
                "depth": depth,
                "width": width,
                key: float(np.mean(np.asarray(values, dtype=np.float64))),
            }
        )
    return aggregated


def make_depth_colors(depths: list[int]) -> dict[int, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("viridis")
    if len(depths) == 1:
        return {depths[0]: cmap(0.7)}
    values = np.linspace(0.08, 0.95, len(depths))
    return {depth: cmap(value) for depth, value in zip(depths, values, strict=True)}


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10, width=1.1)


def collect_plot_series(rows: list[dict[str, object]], key: str) -> tuple[list[int], list[int], dict[tuple[int, int], float]]:
    aggregated = aggregate_rows(rows, key)
    if not aggregated:
        raise ValueError(f"No rows with metric {key}")
    widths = sorted({int(row["width"]) for row in aggregated})
    depths = sorted({int(row["depth"]) for row in aggregated})
    lookup = {
        (int(row["depth"]), int(row["width"])): float(row[key])
        for row in aggregated
    }
    return widths, depths, lookup


def plot_width_panel(
    ax: plt.Axes,
    *,
    widths: list[int],
    depths: list[int],
    lookup: dict[tuple[int, int], float],
    depth_colors: dict[int, tuple[float, float, float, float]],
    ylabel: str,
    title: str,
    show_legend: bool,
) -> None:
    for depth in depths:
        xs = []
        ys = []
        for width in widths:
            value = lookup.get((depth, width))
            if value is None:
                continue
            xs.append(width)
            ys.append(value)
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            color=depth_colors[depth],
            marker="o",
            markersize=4.2,
            linewidth=2.0,
            label=f"d={depth}",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(width) for width in widths], rotation=45)
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel("Width", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(axis="y", alpha=0.18, linewidth=0.8)
    style_axes(ax)
    if show_legend:
        ax.legend(title="Depth", frameon=False, fontsize=8, title_fontsize=9, ncol=2)


def plot_depth_scatter(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    *,
    x_key: str,
    y_key: str,
    depth_colors: dict[int, tuple[float, float, float, float]],
    xlabel: str,
    ylabel: str,
    title: str,
    identity_line: bool = False,
    show_legend: bool = False,
) -> None:
    seen = set()
    x_values = []
    y_values = []
    for row in rows:
        if row.get(x_key) is None or row.get(y_key) is None:
            continue
        depth = int(row["depth"])
        x = float(row[x_key])
        y = float(row[y_key])
        x_values.append(x)
        y_values.append(y)
        label = f"d={depth}" if depth not in seen else None
        seen.add(depth)
        ax.scatter(
            x,
            y,
            color=depth_colors[depth],
            s=34,
            alpha=0.88,
            edgecolors="none",
            label=label,
        )

    if identity_line and x_values and y_values:
        lo = min(min(x_values), min(y_values))
        hi = max(max(x_values), max(y_values))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.3, color="#666666")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.18, linewidth=0.8)
    style_axes(ax)
    if show_legend:
        ax.legend(title="Depth", frameon=False, fontsize=8, title_fontsize=9, ncol=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the six-panel active-code summary figure.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args()

    summary_json = args.summary_json.resolve()
    if not summary_json.exists():
        raise FileNotFoundError(summary_json)

    rows = load_rows(summary_json)
    require_keys(
        rows,
        [
            "num_active_bits",
            "active_delta_h",
            "active_sign_knn_accuracy",
            "sign_knn_test_acc",
            "active_fisher_per_bit_var_mean",
            "mean_within_class_bit_correlation",
            "test_acc",
        ],
    )

    if args.output_prefix is None:
        output_prefix = summary_json.parent / "plots" / "active_code_summary"
    else:
        output_prefix = args.output_prefix.resolve()

    widths, depths, active_bits_lookup = collect_plot_series(rows, "num_active_bits")
    widths_b, depths_b, active_delta_lookup = collect_plot_series(rows, "active_delta_h")
    widths_d, depths_d, active_var_lookup = collect_plot_series(rows, "active_fisher_per_bit_var_mean")
    widths_e, depths_e, redundancy_lookup = collect_plot_series(rows, "mean_within_class_bit_correlation")
    if widths != widths_b or widths != widths_d or widths != widths_e or depths != depths_b or depths != depths_d or depths != depths_e:
        raise ValueError("Width/depth grids do not match across active-code panels")

    depth_colors = make_depth_colors(depths)

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2))
    plot_width_panel(
        axes[0, 0],
        widths=widths,
        depths=depths,
        lookup=active_bits_lookup,
        depth_colors=depth_colors,
        ylabel="Number of active bits",
        title="(a) Active Bits vs Width",
        show_legend=False,
    )
    plot_width_panel(
        axes[0, 1],
        widths=widths,
        depths=depths,
        lookup=active_delta_lookup,
        depth_colors=depth_colors,
        ylabel=r"Active-only $\Delta_H$",
        title="(b) Active-only Hamming Gap",
        show_legend=False,
    )
    plot_depth_scatter(
        axes[0, 2],
        rows,
        x_key="sign_knn_test_acc",
        y_key="active_sign_knn_accuracy",
        depth_colors=depth_colors,
        xlabel="Full sign-kNN accuracy",
        ylabel="Active-only sign-kNN accuracy",
        title="(c) Active-only vs Full sign-kNN",
        identity_line=True,
        show_legend=True,
    )
    plot_width_panel(
        axes[1, 0],
        widths=widths,
        depths=depths,
        lookup=active_var_lookup,
        depth_colors=depth_colors,
        ylabel=r"Active-only mean per-bit $\mathrm{Var}_c$",
        title="(d) Active-only Mean per-bit Var_c",
        show_legend=False,
    )
    plot_width_panel(
        axes[1, 1],
        widths=widths,
        depths=depths,
        lookup=redundancy_lookup,
        depth_colors=depth_colors,
        ylabel="Mean within-class abs bit correlation",
        title="(e) Redundancy vs Width",
        show_legend=False,
    )
    plot_depth_scatter(
        axes[1, 2],
        rows,
        x_key="num_active_bits",
        y_key="test_acc",
        depth_colors=depth_colors,
        xlabel="Number of active bits",
        ylabel="Test accuracy",
        title="(f) Test Accuracy vs Active Bits",
        identity_line=False,
        show_legend=False,
    )
    axes[1, 2].set_ylim(0.0, 1.0)

    fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    print(f"Saved figure to {output_prefix.with_suffix('.png')} and {output_prefix.with_suffix('.pdf')}", flush=True)


if __name__ == "__main__":
    main()
