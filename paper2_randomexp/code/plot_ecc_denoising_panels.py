#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parent
DEFAULT_RESULTS_JSON = PAPER_DIR / "gate_stab" / "outputs_silusvhn2" / "ecc_analysis" / "all_ecc_results.json"
DEFAULT_OUTDIR = DEFAULT_RESULTS_JSON.parent


def load_results(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("results", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list-like results in {path}")
    return [row for row in rows if isinstance(row, dict) and "error" not in row]


def load_results_dir(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    for file_path in sorted(path.glob("*_ecc.json")):
        try:
            row = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "error" not in row:
            rows.append(row)
    return rows


def depth_style(rows: list[dict[str, Any]]) -> tuple[plt.Colormap, plt.Normalize]:
    depths = sorted({int(row["depth"]) for row in rows})
    cmap = plt.cm.inferno
    norm = plt.Normalize(min(depths), max(depths)) if depths else plt.Normalize(0, 1)
    return cmap, norm


def width_alpha(width: float, widths: np.ndarray) -> float:
    if widths.size == 0:
        return 0.6
    log_widths = np.log2(widths.astype(float))
    lo = float(log_widths.min())
    hi = float(log_widths.max())
    if hi <= lo:
        return 0.6
    t = (math.log2(float(width)) - lo) / (hi - lo)
    return 0.18 + 0.60 * float(t)


def last_layer_within_hamming(row: dict[str, Any]) -> float | None:
    values = row.get("per_layer_within_hamming") or []
    if not values:
        return None
    return float(values[-1])


def last_layer_epsilon(row: dict[str, Any]) -> float | None:
    if row.get("per_layer_epsilon_bar"):
        return float(row["per_layer_epsilon_bar"][-1])
    value = row.get("epsilon_bar_last")
    return None if value is None else float(value)


def per_layer_epsilon_ratio(row: dict[str, Any]) -> np.ndarray:
    eps = np.asarray(row.get("per_layer_epsilon_bar") or [], dtype=float)
    if eps.size < 2:
        return np.asarray([], dtype=float)
    prev = eps[:-1]
    nxt = eps[1:]
    mask = prev > 0
    if not np.any(mask):
        return np.asarray([], dtype=float)
    ratio = np.full(prev.shape, np.nan, dtype=float)
    ratio[mask] = nxt[mask] / prev[mask]
    return ratio


def per_model_denoising_rate(row: dict[str, Any]) -> float | None:
    ratio = per_layer_epsilon_ratio(row)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if ratio.size == 0:
        return None
    return float(np.exp(np.mean(np.log(ratio))))


def predicted_rho_min(row: dict[str, Any]) -> float | None:
    r = per_model_denoising_rate(row)
    if r is None or r >= 1.0:
        return None
    depth = int(row.get("depth", 0))
    if depth <= 0:
        return None
    return float((1.0 - r) ** depth)


def make_combined_figure(rows: list[dict[str, Any]], outdir: Path) -> None:
    if not rows:
        raise ValueError("No valid rows to plot")

    cmap, norm = depth_style(rows)
    widths = np.array([float(row["width"]) for row in rows], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    # Panel A: last-layer within-class Hamming vs width
    panel_a_rows = [row for row in rows if last_layer_within_hamming(row) is not None]
    x_a = np.array([float(row["width"]) for row in panel_a_rows], dtype=float)
    y_a = np.array([float(last_layer_within_hamming(row)) for row in panel_a_rows], dtype=float)
    c_a = np.array([float(row["depth"]) for row in panel_a_rows], dtype=float)
    sc_a = ax_a.scatter(x_a, y_a, c=c_a, cmap=cmap, norm=norm, s=48, edgecolors="k", linewidths=0.35)
    ax_a.set_xscale("log", base=2)
    ax_a.set_xlabel("Width")
    ax_a.set_ylabel("Last-layer within-class Hamming")
    ax_a.set_title("(a) Within-class Hamming vs width")
    ax_a.grid(True, alpha=0.2, linewidth=0.6)

    # Panel B: per-layer epsilon ratio cascade
    panel_b_rows = [row for row in rows if len(row.get("per_layer_epsilon_bar") or []) >= 2]
    max_depth = max(int(row["depth"]) for row in panel_b_rows) if panel_b_rows else 1
    for row in sorted(panel_b_rows, key=lambda item: (int(item["depth"]), int(item["width"]))):
        ratio = per_layer_epsilon_ratio(row)
        if ratio.size == 0:
            continue
        x = np.arange(1, ratio.size + 1, dtype=int)
        color = cmap(norm(float(row["depth"])))
        alpha = width_alpha(float(row["width"]), widths)
        ax_b.plot(x, ratio, color=color, alpha=alpha, linewidth=1.2)
        ax_b.scatter(x[-1], ratio[-1], color=color, alpha=min(alpha + 0.15, 0.95), s=10)
    ax_b.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)
    ax_b.set_xlim(1, max(max_depth - 1, 1))
    ax_b.set_xticks(range(1, max(max_depth, 2)))
    ax_b.set_xlabel(r"Layer transition $\ell \rightarrow \ell+1$")
    ax_b.set_ylabel(r"$\bar{\varepsilon}^{(\ell+1)} / \bar{\varepsilon}^{(\ell)}$")
    ax_b.set_title("(b) Per-layer denoising ratio")
    ax_b.grid(True, alpha=0.2, linewidth=0.6)

    # Panel C: last-layer epsilon vs test error
    panel_c_rows = [row for row in rows if last_layer_epsilon(row) is not None and row.get("test_accuracy") is not None]
    x_c = np.array([float(last_layer_epsilon(row)) for row in panel_c_rows], dtype=float)
    y_c = np.array([1.0 - float(row["test_accuracy"]) for row in panel_c_rows], dtype=float)
    c_c = np.array([float(row["depth"]) for row in panel_c_rows], dtype=float)
    ax_c.scatter(x_c, y_c, c=c_c, cmap=cmap, norm=norm, s=48, edgecolors="k", linewidths=0.35)
    ax_c.set_xlabel(r"Last-layer noise rate $\bar{\varepsilon}^{(L)}$")
    ax_c.set_ylabel("Test error")
    ax_c.set_title(r"(c) $\bar{\varepsilon}^{(L)}$ vs test error")
    ax_c.grid(True, alpha=0.2, linewidth=0.6)

    # Panel D: rho_min vs predicted (1-r)^L
    panel_d_rows = [
        row
        for row in rows
        if predicted_rho_min(row) is not None and row.get("delta_min_last") is not None
    ]
    x_d = np.array([predicted_rho_min(row) for row in panel_d_rows], dtype=float)
    y_d = np.array([float(row["delta_min_last"]) for row in panel_d_rows], dtype=float)
    c_d = np.array([float(row["depth"]) for row in panel_d_rows], dtype=float)
    mask = (x_d > 0) & (y_d > 0)
    if np.any(mask):
        sc_d = ax_d.scatter(x_d[mask], y_d[mask], c=c_d[mask], cmap=cmap, norm=norm, s=48, edgecolors="k", linewidths=0.35)
        ax_d.set_xscale("log")
        ax_d.set_yscale("log")
        ax_d.set_xlabel(r"Predicted $(1-r)^L$")
        ax_d.set_ylabel(r"Observed $\delta_{\min}^{(last)}$")
        ax_d.set_title("(d) Predicted vs observed $\\rho_{min}$")
        ax_d.grid(True, alpha=0.2, linewidth=0.6)
    else:
        sc_d = None
        ax_d.set_visible(False)

    fig.colorbar(sc_a, ax=axes, label="Depth", shrink=0.84)
    fig.tight_layout()
    fig.savefig(outdir / "ecc_denoising_panels.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "ecc_denoising_panels.pdf", bbox_inches="tight")
    plt.close(fig)


def make_separate_panels(rows: list[dict[str, Any]], outdir: Path) -> None:
    cmap, norm = depth_style(rows)
    widths = np.array([float(row["width"]) for row in rows], dtype=float)

    # Panel A
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    panel_rows = [row for row in rows if last_layer_within_hamming(row) is not None]
    x = np.array([float(row["width"]) for row in panel_rows], dtype=float)
    y = np.array([float(last_layer_within_hamming(row)) for row in panel_rows], dtype=float)
    c = np.array([float(row["depth"]) for row in panel_rows], dtype=float)
    sc = ax.scatter(x, y, c=c, cmap=cmap, norm=norm, s=50, edgecolors="k", linewidths=0.35)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width")
    ax.set_ylabel("Last-layer within-class Hamming")
    ax.set_title("Within-class Hamming vs width")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    fig.colorbar(sc, ax=ax, label="Depth")
    fig.tight_layout()
    fig.savefig(outdir / "within_class_hamming_vs_width.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "within_class_hamming_vs_width.pdf", bbox_inches="tight")
    plt.close(fig)

    # Panel B
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    panel_rows = [row for row in rows if len(row.get("per_layer_epsilon_bar") or []) >= 2]
    max_depth = max(int(row["depth"]) for row in panel_rows) if panel_rows else 1
    for row in sorted(panel_rows, key=lambda item: (int(item["depth"]), int(item["width"]))):
        ratio = per_layer_epsilon_ratio(row)
        if ratio.size == 0:
            continue
        color = cmap(norm(float(row["depth"])))
        alpha = width_alpha(float(row["width"]), widths)
        x = np.arange(1, ratio.size + 1, dtype=int)
        ax.plot(x, ratio, color=color, alpha=alpha, linewidth=1.2)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.5)
    ax.set_xlim(1, max(max_depth - 1, 1))
    ax.set_xticks(range(1, max(max_depth, 2)))
    ax.set_xlabel(r"Layer transition $\ell \rightarrow \ell+1$")
    ax.set_ylabel(r"$\bar{\varepsilon}^{(\ell+1)} / \bar{\varepsilon}^{(\ell)}$")
    ax.set_title("Per-layer denoising ratio")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(outdir / "per_layer_epsilon_ratio.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "per_layer_epsilon_ratio.pdf", bbox_inches="tight")
    plt.close(fig)

    # Panel C
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    panel_rows = [row for row in rows if last_layer_epsilon(row) is not None and row.get("test_accuracy") is not None]
    x = np.array([float(last_layer_epsilon(row)) for row in panel_rows], dtype=float)
    y = np.array([1.0 - float(row["test_accuracy"]) for row in panel_rows], dtype=float)
    c = np.array([float(row["depth"]) for row in panel_rows], dtype=float)
    sc = ax.scatter(x, y, c=c, cmap=cmap, norm=norm, s=50, edgecolors="k", linewidths=0.35)
    ax.set_xlabel(r"Last-layer noise rate $\bar{\varepsilon}^{(L)}$")
    ax.set_ylabel("Test error")
    ax.set_title(r"$\bar{\varepsilon}^{(L)}$ vs test error")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    fig.colorbar(sc, ax=ax, label="Depth")
    fig.tight_layout()
    fig.savefig(outdir / "last_layer_epsilon_vs_test_error.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "last_layer_epsilon_vs_test_error.pdf", bbox_inches="tight")
    plt.close(fig)

    # Panel D
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    panel_rows = [
        row
        for row in rows
        if predicted_rho_min(row) is not None and row.get("delta_min_last") is not None
    ]
    x = np.array([predicted_rho_min(row) for row in panel_rows], dtype=float)
    y = np.array([float(row["delta_min_last"]) for row in panel_rows], dtype=float)
    c = np.array([float(row["depth"]) for row in panel_rows], dtype=float)
    mask = (x > 0) & (y > 0)
    if np.any(mask):
        sc = ax.scatter(x[mask], y[mask], c=c[mask], cmap=cmap, norm=norm, s=50, edgecolors="k", linewidths=0.35)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Predicted $(1-r)^L$")
        ax.set_ylabel(r"Observed $\delta_{\min}^{(last)}$")
        ax.set_title(r"Predicted vs observed $\rho_{\min}$")
        ax.grid(True, alpha=0.2, linewidth=0.6)
        fig.colorbar(sc, ax=ax, label="Depth")
    fig.tight_layout()
    fig.savefig(outdir / "rho_min_vs_predicted.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "rho_min_vs_predicted.pdf", bbox_inches="tight")
    plt.close(fig)


def make_width_faceted_epsilon_cascade(rows: list[dict[str, Any]], outdir: Path) -> None:
    cmap, norm = depth_style(rows)
    panel_rows = [row for row in rows if row.get("per_layer_epsilon_bar")]
    if not panel_rows:
        return

    depth_set = sorted({int(row["depth"]) for row in panel_rows})
    expected_depths = set(depth_set)
    widths = []
    for width in sorted({int(row["width"]) for row in panel_rows}):
        depths_w = {int(row["depth"]) for row in panel_rows if int(row["width"]) == width}
        if expected_depths.issubset(depths_w):
            widths.append(width)
    ncols = len(widths)
    if ncols == 0:
        return
    fig, axes = plt.subplots(1, ncols, figsize=(2.8 * ncols, 4.8), sharey=True)
    if ncols == 1:
        axes = [axes]

    for ax, width in zip(axes, widths):
        rows_w = [row for row in panel_rows if int(row["width"]) == width]
        if not rows_w:
            ax.set_visible(False)
            continue
        max_depth = max(int(row["depth"]) for row in rows_w)
        for row in sorted(rows_w, key=lambda item: int(item["depth"])):
            eps = np.asarray(row.get("per_layer_epsilon_bar") or [], dtype=float)
            if eps.size == 0:
                continue
            x = np.arange(1, eps.size + 1, dtype=int)
            color = cmap(norm(float(row["depth"])))
            ax.plot(x, eps, color=color, linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xlim(1, max(max_depth, 1))
        ax.set_xticks(range(1, max(max_depth + 1, 2)))
        ax.set_title(f"w = {width}")
        ax.grid(True, alpha=0.2, linewidth=0.6)
        if ax is axes[0]:
            ax.set_ylabel(r"Per-layer noise rate $\bar{\varepsilon}^{(\ell)}$")
        ax.set_xlabel(r"Layer $\ell$")

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        label="Depth",
        shrink=0.82,
    )
    fig.suptitle("Per-layer noise rate by width", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "per_layer_epsilon_cascade_by_width.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "per_layer_epsilon_cascade_by_width.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot denoising panels from ECC analysis JSON")
    parser.add_argument(
        "--results-json",
        type=str,
        default=str(DEFAULT_RESULTS_JSON),
        help="Path to all_ecc_results.json",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="",
        help="Directory containing per-checkpoint *_ecc.json files (optional)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(DEFAULT_OUTDIR),
        help="Output directory for plots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_json = Path(args.results_json).resolve()
    results_dir = Path(args.results_dir).resolve() if args.results_dir else None
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if results_dir:
        rows = load_results_dir(results_dir)
    else:
        rows = load_results(results_json)
        if results_json.parent.exists():
            dir_rows = load_results_dir(results_json.parent)
            if len(dir_rows) > len(rows):
                rows = dir_rows
    if not rows:
        raise SystemExit(f"No valid rows found in {results_json}")

    make_combined_figure(rows, outdir)
    make_separate_panels(rows, outdir)
    make_width_faceted_epsilon_cascade(rows, outdir)
    print(f"Wrote denoising plots to {outdir}", flush=True)


if __name__ == "__main__":
    main()
