#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SUMMARY_JSON = THIS_DIR / "outputs" / "gate_dom_theorem_assumptions" / "summary.json"
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "gate_dom_theorem_assumptions"
DEFAULT_MAX_WIDTH = 1024


def load_rows(summary_json: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No rows found in {summary_json}")
    return rows, payload


def filter_rows_by_max_width(rows: list[dict[str, Any]], max_width: int) -> list[dict[str, Any]]:
    filtered = [row for row in rows if int(row["width"]) <= int(max_width)]
    if not filtered:
        raise ValueError(f"No rows remain after filtering to width <= {max_width}")
    return filtered


def build_matrix(
    rows: list[dict[str, Any]],
    metric_fn: Callable[[dict[str, Any]], float],
) -> tuple[np.ndarray, list[int], list[int]]:
    depths = sorted({int(row["depth"]) for row in rows})
    widths = sorted({int(row["width"]) for row in rows})
    depth_index = {depth: idx for idx, depth in enumerate(depths)}
    width_index = {width: idx for idx, width in enumerate(widths)}
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for row in rows:
        value = metric_fn(row)
        if value is None or not math.isfinite(float(value)):
            continue
        matrix[depth_index[int(row["depth"])], width_index[int(row["width"])]] = float(value)
    return matrix, widths, depths


def format_value(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 100:
        return f"{value:.1f}"
    if abs_value >= 10:
        return f"{value:.2f}"
    if abs_value >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def threshold_text_color(value: float, valid: np.ndarray) -> float:
    finite = valid[np.isfinite(valid)]
    if finite.size == 0:
        return 0.0
    return float(finite.min() + 0.55 * (finite.max() - finite.min()))


def draw_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    widths: list[int],
    depths: list[int],
    *,
    title: str,
    colorbar_label: str,
    cmap_name: str = "inferno",
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#E6E6E6")
    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels([str(width) for width in widths], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    text_threshold = threshold_text_color(matrix, matrix)
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            if not math.isfinite(value):
                continue
            ax.text(
                col_index,
                row_index,
                format_value(float(value)),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if value >= text_threshold else "black",
            )
    cbar = plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label)


def bool_metric(value: bool) -> float:
    return 1.0 if bool(value) else 0.0


def no_nonfinite_counts(row: dict[str, Any]) -> bool:
    return (
        bool(row["finite_all_train_gauge_values"])
        and int(row["finite_test_nonfinite_residual_count"]) == 0
        and int(row["finite_test_nonfinite_diag_var_count"]) == 0
        and int(row["finite_test_nonfinite_logit_count"]) == 0
        and int(row["finite_test_nonfinite_magnitude_count"]) == 0
    )


def positive_vote_bias_pass(row: dict[str, Any]) -> bool:
    return float(row["vote_all_competitors_positive_fraction"]) >= 0.999999


def residual_scaling_pass(row: dict[str, Any], rho_threshold: float) -> bool:
    rho_hat = float(row["rho_hat_mean_abs_offdiag_corr"])
    return math.isfinite(rho_hat) and rho_hat <= float(rho_threshold)


def combined_pass_count(row: dict[str, Any], rho_threshold: float) -> float:
    return float(
        int(positive_vote_bias_pass(row))
        + int(residual_scaling_pass(row, rho_threshold))
        + int(no_nonfinite_counts(row))
    )


def render_summary_figure(rows: list[dict[str, Any]], payload: dict[str, Any], output_dir: Path, rho_threshold: float) -> None:
    metric_specs: list[tuple[str, Callable[[dict[str, Any]], float], str, str, str, float | None, float | None]] = [
        (
            "Vote Positive Fraction",
            lambda row: float(row["vote_all_competitors_positive_fraction"]),
            "fraction",
            "inferno",
            "vote_all_competitors_positive_fraction",
            0.0,
            1.0,
        ),
        (
            "Min Vote Bias Median",
            lambda row: float(row["vote_min_bias_median"]),
            "median min m_c",
            "inferno",
            "vote_min_bias_median",
            None,
            None,
        ),
        (
            "Sign-Only Agreement",
            lambda row: float(row["vote_sign_only_matches_full_fraction"]),
            "fraction",
            "inferno",
            "vote_sign_only_matches_full_fraction",
            0.0,
            1.0,
        ),
        (
            "Rho Hat Mean |Corr|",
            lambda row: float(row["rho_hat_mean_abs_offdiag_corr"]),
            "mean abs offdiag corr",
            "viridis_r",
            "rho_hat_mean_abs_offdiag_corr",
            0.0,
            None,
        ),
        (
            "Residual^2 / Diag Var",
            lambda row: float(row["residual_sq_over_diag_median"]),
            "median ratio",
            "viridis",
            "residual_sq_over_diag_median",
            0.0,
            None,
        ),
        (
            "Finite-Moment Pass",
            lambda row: bool_metric(no_nonfinite_counts(row)),
            "pass",
            "cividis",
            "finite_pass",
            0.0,
            1.0,
        ),
        (
            "Positive Vote Bias Pass",
            lambda row: bool_metric(positive_vote_bias_pass(row)),
            "pass",
            "cividis",
            "vote_pass",
            0.0,
            1.0,
        ),
        (
            "Residual Scaling Pass",
            lambda row: bool_metric(residual_scaling_pass(row, rho_threshold)),
            "pass",
            "cividis",
            "rho_pass",
            0.0,
            1.0,
        ),
        (
            "Assumptions Passed",
            lambda row: combined_pass_count(row, rho_threshold),
            "count / 3",
            "cividis",
            "combined_pass_count",
            0.0,
            3.0,
        ),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18.0, 13.5))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.08, top=0.92, wspace=0.28, hspace=0.28)
    for ax, (title, metric_fn, colorbar_label, cmap_name, _slug, vmin, vmax) in zip(axes.flat, metric_specs):
        matrix, widths, depths = build_matrix(rows, metric_fn)
        draw_heatmap(
            ax,
            matrix,
            widths,
            depths,
            title=title,
            colorbar_label=colorbar_label,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )
    fig.suptitle(
        f"Gate-Domination Theorem Assumptions (rho threshold = {rho_threshold:g})",
        fontsize=15,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "gate_dom_theorem_assumption_heatmaps.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "gate_dom_theorem_assumption_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def render_three_condition_figure(rows: list[dict[str, Any]], output_dir: Path) -> None:
    metric_specs: list[tuple[str, Callable[[dict[str, Any]], float], str, str, float | None, float | None]] = [
        (
            "Positive Vote Bias",
            lambda row: float(row["vote_all_competitors_positive_fraction"]),
            "fraction with min $m_c > 0$",
            "inferno",
            0.0,
            1.0,
        ),
        (
            "Residual Scaling",
            lambda row: float(row["residual_sq_over_diag_median"]),
            r"median $R^2 / D_c$",
            "viridis",
            0.0,
            None,
        ),
        (
            "Finite Second Moments",
            lambda row: bool_metric(no_nonfinite_counts(row)),
            "finite-pass indicator",
            "cividis",
            0.0,
            1.0,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.14, top=0.86, wspace=0.30)
    for ax, (title, metric_fn, colorbar_label, cmap_name, vmin, vmax) in zip(axes.flat, metric_specs):
        matrix, widths, depths = build_matrix(rows, metric_fn)
        draw_heatmap(
            ax,
            matrix,
            widths,
            depths,
            title=title,
            colorbar_label=colorbar_label,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )
    fig.suptitle("Checkable Conditions For Gate Domination", fontsize=15)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "gate_dom_theorem_three_condition_heatmaps.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "gate_dom_theorem_three_condition_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def render_tie_figure(rows: list[dict[str, Any]], output_dir: Path) -> None:
    metric_specs: list[tuple[str, Callable[[dict[str, Any]], float], str, str, float | None, float | None]] = [
        (
            "Full Near-Tie Fraction",
            lambda row: float(row["full_near_tie_fraction"]),
            "fraction",
            "magma",
            0.0,
            1.0,
        ),
        (
            "Sign-Only Near-Tie Fraction",
            lambda row: float(row["sign_only_near_tie_fraction"]),
            "fraction",
            "magma",
            0.0,
            1.0,
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.13, top=0.88, wspace=0.30)
    for ax, (title, metric_fn, colorbar_label, cmap_name, vmin, vmax) in zip(axes.flat, metric_specs):
        matrix, widths, depths = build_matrix(rows, metric_fn)
        draw_heatmap(
            ax,
            matrix,
            widths,
            depths,
            title=title,
            colorbar_label=colorbar_label,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )
    fig.suptitle("Classifier Tie Diagnostics", fontsize=14)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "gate_dom_theorem_tie_heatmaps.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / "gate_dom_theorem_tie_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot depth-width heatmaps from gate-domination theorem assumption summary outputs."
    )
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--rho-threshold", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, payload = load_rows(args.summary_json.resolve())
    rows = filter_rows_by_max_width(rows, int(args.max_width))
    rho_threshold = (
        float(args.rho_threshold)
        if args.rho_threshold is not None
        else float(payload.get("rho_threshold", 0.1))
    )
    output_dir = args.output_dir.resolve()
    render_three_condition_figure(rows, output_dir)
    render_summary_figure(rows, payload, output_dir, rho_threshold)
    render_tie_figure(rows, output_dir)
    print(f"Wrote heatmaps to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
