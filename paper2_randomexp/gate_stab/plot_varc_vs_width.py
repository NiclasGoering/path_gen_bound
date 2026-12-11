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


def compute_hamming_quantities_from_bias_matrix(path: Path) -> dict[str, float]:
    payload = np.load(path)
    matrix = np.asarray(payload["m"], dtype=np.float64)
    class_counts = np.asarray(payload["class_counts"], dtype=np.int64)
    valid = class_counts > 0
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D class-sign-bias matrix in {path}")

    matrix = matrix[:, valid].T
    if matrix.shape[0] == 0:
        return {
            "h_same": float("nan"),
            "h_diff": float("nan"),
            "delta_h": float("nan"),
        }

    h_same_per_class = 0.5 * (1.0 - np.mean(matrix ** 2, axis=1))
    h_same = float(np.mean(h_same_per_class))

    pair_values = []
    for left in range(matrix.shape[0]):
        for right in range(left + 1, matrix.shape[0]):
            pair_values.append(0.5 * (1.0 - float(np.mean(matrix[left] * matrix[right]))))
    h_diff = float(np.mean(np.asarray(pair_values, dtype=np.float64))) if pair_values else float("nan")
    return {
        "h_same": h_same,
        "h_diff": h_diff,
        "delta_h": float(h_diff - h_same) if np.isfinite(h_same) and np.isfinite(h_diff) else float("nan"),
    }


def enrich_rows_with_hamming_gap(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    enriched = []
    for row in rows:
        updated = dict(row)
        bias_path = row.get("class_sign_bias_matrix_path")
        if bias_path is not None:
            updated.update(compute_hamming_quantities_from_bias_matrix(Path(str(bias_path))))
        enriched.append(updated)
    return enriched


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


def plot_metric_panel(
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
            markersize=4.5,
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
        ax.legend(
            title="Depth",
            frameon=False,
            fontsize=8,
            title_fontsize=9,
            ncol=2,
        )


def plot_varc_vs_width(
    rows: list[dict[str, object]],
    *,
    metric_key: str,
    total_metric_key: str,
    gap_metric_key: str,
    accuracy_metric_key: str,
    output_prefix: Path,
    title: str,
) -> None:
    widths, depths, mean_lookup = collect_plot_series(rows, metric_key)
    total_widths, total_depths, total_lookup = collect_plot_series(rows, total_metric_key)
    gap_widths, gap_depths, gap_lookup = collect_plot_series(rows, gap_metric_key)
    acc_widths, acc_depths, acc_lookup = collect_plot_series(rows, accuracy_metric_key)
    if (
        widths != total_widths
        or depths != total_depths
        or widths != gap_widths
        or depths != gap_depths
        or widths != acc_widths
        or depths != acc_depths
    ):
        raise ValueError("Metric grids do not match across panels")
    depth_colors = make_depth_colors(depths)

    fig, axes = plt.subplots(1, 4, figsize=(24.0, 5.2), sharex=False)
    plot_metric_panel(
        axes[0],
        widths=widths,
        depths=depths,
        lookup=mean_lookup,
        depth_colors=depth_colors,
        ylabel=r"Mean per-bit $\mathrm{Var}_c(m_c^{(j)})$",
        title=title,
        show_legend=False,
    )
    plot_metric_panel(
        axes[1],
        widths=widths,
        depths=depths,
        lookup=total_lookup,
        depth_colors=depth_colors,
        ylabel=r"Total $B_{\mathrm{sign}} = \sum_j \mathrm{Var}_c(m_c^{(j)})$",
        title=r"Total $B_{\mathrm{sign}}$ vs Width",
        show_legend=False,
    )
    plot_metric_panel(
        axes[2],
        widths=widths,
        depths=depths,
        lookup=gap_lookup,
        depth_colors=depth_colors,
        ylabel=r"$\Delta_H = H_{\mathrm{diff}} - H_{\mathrm{same}}$",
        title=r"Hamming Separation Gap vs Width",
        show_legend=False,
    )
    plot_metric_panel(
        axes[3],
        widths=widths,
        depths=depths,
        lookup=acc_lookup,
        depth_colors=depth_colors,
        ylabel="Test accuracy",
        title="Test Accuracy vs Width",
        show_legend=True,
    )
    axes[3].set_ylim(bottom=0.0, top=1.0)

    fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot average per-bit Var_c against width with depth color coded.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--metric-key", type=str, default="fisher_per_bit_var_mean")
    parser.add_argument("--total-metric-key", type=str, default="fisher_B_sign")
    parser.add_argument("--gap-metric-key", type=str, default="delta_h")
    parser.add_argument("--accuracy-metric-key", type=str, default="test_acc")
    parser.add_argument("--output-prefix", type=Path, default=None)
    parser.add_argument("--title", type=str, default="Per-bit Var_c vs Width")
    args = parser.parse_args()

    summary_json = args.summary_json.resolve()
    if not summary_json.exists():
        raise FileNotFoundError(summary_json)

    if args.output_prefix is None:
        output_prefix = summary_json.parent / "plots" / "var_c_vs_width"
    else:
        output_prefix = args.output_prefix.resolve()

    rows = enrich_rows_with_hamming_gap(load_rows(summary_json))
    plot_varc_vs_width(
        rows,
        metric_key=str(args.metric_key),
        total_metric_key=str(args.total_metric_key),
        gap_metric_key=str(args.gap_metric_key),
        accuracy_metric_key=str(args.accuracy_metric_key),
        output_prefix=output_prefix,
        title=str(args.title),
    )
    print(f"Saved plot to {output_prefix.with_suffix('.png')} and {output_prefix.with_suffix('.pdf')}", flush=True)


if __name__ == "__main__":
    main()
