from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, ticker


COMPLETE_STATUSES = {"complete", "done", "ok"}


def resolve_supplementary_path(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_dir():
        raise ValueError(f"Expected directory or JSON file, got {path}")

    for candidate in [
        path / "supplementary_metrics.json",
        path / "supplementary_metrics.partial.json",
        path / "supplementary_job_results",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No supplementary metrics found in {path}")


def load_rows(path: Path) -> list[dict[str, object]]:
    if path.is_dir():
        rows = []
        for child in sorted(path.glob("d*_w*.json")):
            try:
                rows.append(json.loads(child.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return [row for row in rows if isinstance(row, dict)]

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("results", [])
        if not rows:
            rows = next((value for value in payload.values() if isinstance(value, list)), [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}")
    return [row for row in rows if isinstance(row, dict)]


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        status = str(row.get("status", "")).lower()
        if status and status not in COMPLETE_STATUSES:
            continue
        if row.get("nc1_sw_over_sb") is None:
            continue
        grouped[(int(row["depth"]), int(row["width"]))].append(row)

    aggregated = []
    for (depth, width), group in sorted(grouped.items()):
        aggregated.append(
            {
                "depth": depth,
                "width": width,
                "nc1_sw_over_sb": float(np.mean([float(item["nc1_sw_over_sb"]) for item in group])),
                "nc2_etf_deviation": float(np.mean([float(item["nc2_etf_deviation"]) for item in group])),
                "nc3_weight_mean_alignment": float(np.mean([float(item["nc3_weight_mean_alignment"]) for item in group])),
                "nc4_ncm_test_acc": float(np.mean([float(item["nc4_ncm_test_acc"]) for item in group])),
                "sign_purity": float(np.mean([float(item["sign_purity"]) for item in group if item.get("sign_purity") is not None])),
                "B_over_D_test_median": float(np.mean([float(item["B_over_D_test_median"]) for item in group if item.get("B_over_D_test_median") is not None])),
            }
        )
    return aggregated


def geometric_edges(widths: list[int]) -> np.ndarray:
    log_widths = np.log2(np.asarray(widths, dtype=np.float64))
    edges = np.empty(len(widths) + 1, dtype=np.float64)
    if len(widths) == 1:
        edges[0] = 2.0 ** (log_widths[0] - 0.5)
        edges[1] = 2.0 ** (log_widths[0] + 0.5)
        return edges
    edges[1:-1] = 2.0 ** (0.5 * (log_widths[:-1] + log_widths[1:]))
    edges[0] = 2.0 ** (log_widths[0] - 0.5 * (log_widths[1] - log_widths[0]))
    edges[-1] = 2.0 ** (log_widths[-1] + 0.5 * (log_widths[-1] - log_widths[-2]))
    return edges


def linear_edges(values: list[int]) -> np.ndarray:
    centers = np.asarray(values, dtype=np.float64)
    edges = np.empty(len(values) + 1, dtype=np.float64)
    if len(values) == 1:
        edges[0] = centers[0] - 0.5
        edges[1] = centers[0] + 0.5
        return edges
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return edges


def build_matrix(rows: list[dict[str, object]], widths: list[int], depths: list[int], key: str) -> np.ndarray:
    lookup = {(int(row["depth"]), int(row["width"])): row for row in rows}
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for depth_index, depth in enumerate(depths):
        for width_index, width in enumerate(widths):
            row = lookup.get((depth, width))
            if row is None or row.get(key) is None:
                continue
            matrix[depth_index, width_index] = float(row[key])
    return matrix


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10, width=1.2)


def add_heatmap(fig: plt.Figure, ax: plt.Axes, rows: list[dict[str, object]], widths: list[int], depths: list[int], *, key: str, title: str, cmap_name: str, norm=None, vmin=None, vmax=None) -> None:
    matrix = build_matrix(rows, widths, depths, key)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#E6E6E6")
    x_edges = geometric_edges(widths)
    y_edges = linear_edges(depths)
    image = ax.pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(matrix),
        shading="flat",
        cmap=cmap,
        norm=norm,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xscale("log", base=2)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_xticks(widths)
    ax.set_xticklabels([str(width) for width in widths])
    ax.set_yticks(depths)
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel("Width", fontsize=11)
    ax.set_ylabel("Depth", fontsize=11)
    ax.set_title(title, fontsize=12)
    style_axes(ax)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    colorbar.ax.tick_params(labelsize=9)


def add_nc_reference_lines(ax: plt.Axes, metric: str) -> None:
    if metric == "nc3_weight_mean_alignment":
        ax.axhline(1.0, color="#606060", linestyle=":", linewidth=1.2)
    if metric == "nc2_etf_deviation":
        ax.axhline(0.0, color="#606060", linestyle=":", linewidth=1.2)


def plot_line_summary(ax: plt.Axes, rows: list[dict[str, object]], widths: list[int], *, target_depths: list[int]) -> None:
    lookup = {(int(row["depth"]), int(row["width"])): row for row in rows}
    colors_for_depth = plt.get_cmap("cividis")(np.linspace(0.12, 0.9, len(target_depths)))
    for color, depth in zip(colors_for_depth, target_depths, strict=True):
        xs = []
        nc1 = []
        nc2 = []
        nc3 = []
        nc4 = []
        for width in widths:
            row = lookup.get((depth, width))
            if row is None:
                continue
            xs.append(width)
            nc1.append(float(row["nc1_sw_over_sb"]))
            nc2.append(float(row["nc2_etf_deviation"]))
            nc3.append(float(row["nc3_weight_mean_alignment"]))
            nc4.append(float(row["nc4_ncm_test_acc"]))
        if not xs:
            continue
        ax.plot(xs, nc1, color=color, linewidth=2.4, linestyle="-", label=f"NC1 d={depth}")
        ax.plot(xs, nc2, color=color, linewidth=2.0, linestyle="--", label=f"NC2 d={depth}")
        ax.plot(xs, nc3, color=color, linewidth=2.0, linestyle="-.", label=f"NC3 d={depth}")
        ax.plot(xs, nc4, color=color, linewidth=2.0, linestyle=":", label=f"NC4 d={depth}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width", fontsize=11)
    ax.set_ylabel("Metric value", fontsize=11)
    ax.set_title("NC Summary Curves", fontsize=12)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    style_axes(ax)


def save_figure(fig: plt.Figure, output_prefix: Path) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".svg"), bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot partial neural-collapse diagnostics from supplementary gate-stability outputs.")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("/home/goring/path_gen_bound/paper2_randomexp/gate_stab/outputs_silusvhn"),
        help="Results directory or supplementary metrics JSON.",
    )
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args()

    supp_path = resolve_supplementary_path(args.results)
    rows = aggregate_rows(load_rows(supp_path))
    if not rows:
        raise ValueError(f"No completed supplementary rows found in {supp_path}")

    widths = sorted({int(row["width"]) for row in rows})
    depths = sorted({int(row["depth"]) for row in rows})
    full_grid = len(rows) == len(widths) * len(depths)

    if args.output_prefix is None:
        if args.results.is_dir():
            output_prefix = args.results / ("nc_panels" if full_grid else "nc_panels_partial")
        else:
            output_prefix = supp_path.with_name(f"{supp_path.stem}_nc_panels")
    else:
        output_prefix = args.output_prefix

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.5))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.92, wspace=0.26, hspace=0.28)

    add_heatmap(fig, axes[0, 0], rows, widths, depths, key="nc1_sw_over_sb", title="NC1: Sw / Sb", cmap_name="magma", norm=colors.LogNorm(vmin=max(1e-1, np.nanmin(build_matrix(rows, widths, depths, 'nc1_sw_over_sb'))), vmax=np.nanmax(build_matrix(rows, widths, depths, 'nc1_sw_over_sb'))))
    add_heatmap(fig, axes[0, 1], rows, widths, depths, key="nc2_etf_deviation", title="NC2: ETF deviation", cmap_name="viridis", vmin=0.0, vmax=max(0.12, float(np.nanmax(build_matrix(rows, widths, depths, 'nc2_etf_deviation')))))
    add_heatmap(fig, axes[0, 2], rows, widths, depths, key="nc3_weight_mean_alignment", title="NC3: weight/mean alignment", cmap_name="cividis", vmin=0.0, vmax=1.0)
    add_heatmap(fig, axes[1, 0], rows, widths, depths, key="nc4_ncm_test_acc", title="NC4: NCM test accuracy", cmap_name="plasma", vmin=0.0, vmax=max(0.8, float(np.nanmax(build_matrix(rows, widths, depths, 'nc4_ncm_test_acc')))))
    add_heatmap(fig, axes[1, 1], rows, widths, depths, key="sign_purity", title="Sign purity", cmap_name="inferno", vmin=0.0, vmax=1.0)
    plot_line_summary(axes[1, 2], rows, widths, target_depths=depths)

    fig.suptitle(
        f"Neural Collapse Diagnostics{' (Partial)' if not full_grid else ''}\n"
        f"source={supp_path.parent.name if supp_path.parent != supp_path else supp_path.name}",
        fontsize=14,
    )
    save_figure(fig, output_prefix)
    plt.close(fig)
    print(f"Saved {output_prefix.with_suffix('.png')}", flush=True)
    print(f"Saved {output_prefix.with_suffix('.svg')}", flush=True)


if __name__ == "__main__":
    main()
