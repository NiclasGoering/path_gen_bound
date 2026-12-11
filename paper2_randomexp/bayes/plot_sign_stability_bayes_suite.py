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
DEFAULT_RESULTS_JSON = THIS_DIR / "sign_stability_bayes_suite" / "combined_results.json"
DEFAULT_OUTDIR = DEFAULT_RESULTS_JSON.parent / "plots"
DEFAULT_SUMMARY_JSON = DEFAULT_RESULTS_JSON.parent / "main_summary.json"


def load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict payload in {path}")
    return payload


def valid_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Payload is missing a list-valued 'results'")
    return [row for row in rows if isinstance(row, dict) and "error" not in row]


def nearest_value(values: list[float], target: float) -> float:
    return min(values, key=lambda value: (abs(value - target), value))


def sorted_depths(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({int(row["depth"]) for row in rows})


def sorted_widths(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({int(row["width"]) for row in rows})


def sorted_sigmas(rows: list[dict[str, Any]]) -> list[float]:
    return sorted({float(noise["sigma"]) for row in rows for noise in row.get("noise_results", [])})


def sorted_taus(rows: list[dict[str, Any]]) -> list[float]:
    return sorted({float(item["tau"]) for row in rows for item in row.get("sign_margin_summary", {}).get("d_active", [])})


def sorted_z1_thresholds(rows: list[dict[str, Any]]) -> list[float]:
    thresholds: set[float] = set()
    for row in rows:
        for item in row.get("clean_gate_summary", {}).get("z1_fraction_above_thresholds", []):
            if isinstance(item, dict) and item.get("threshold") is not None:
                thresholds.add(float(item["threshold"]))
        for noise in row.get("noise_results", []):
            if not isinstance(noise, dict):
                continue
            for item in noise.get("v_z1_ge_thresholds", []):
                if isinstance(item, dict) and item.get("threshold") is not None:
                    thresholds.add(float(item["threshold"]))
    return sorted(thresholds)


def row_lookup(rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(int(row["depth"]), int(row["width"])): row for row in rows}


def noise_lookup(row: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {float(item["sigma"]): item for item in row.get("noise_results", []) if isinstance(item, dict)}


def d_active_lookup(row: dict[str, Any]) -> dict[float, dict[str, Any]]:
    return {
        float(item["tau"]): item
        for item in row.get("sign_margin_summary", {}).get("d_active", [])
        if isinstance(item, dict)
    }


def matrix_from_rows(
    rows: list[dict[str, Any]],
    depths: list[int],
    widths: list[int],
    getter,
) -> np.ndarray:
    lookup = row_lookup(rows)
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for depth_index, depth in enumerate(depths):
        for width_index, width in enumerate(widths):
            row = lookup.get((depth, width))
            if row is None:
                continue
            value = getter(row)
            if value is None:
                continue
            matrix[depth_index, width_index] = float(value)
    return matrix


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if math.isfinite(numeric):
        return numeric
    return None


def mean_defined(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return float(np.mean(np.asarray(clean, dtype=np.float64)))


def heatmap(
    fig: plt.Figure,
    ax: plt.Axes,
    matrix: np.ndarray,
    widths: list[int],
    depths: list[int],
    *,
    title: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar_label: str,
) -> None:
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    ax.set_title(title)
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels([str(width) for width in widths], rotation=45, ha="right")
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels([str(depth) for depth in depths])
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    fig.colorbar(im, ax=ax, shrink=0.85, label=colorbar_label)


def clean_error(row: dict[str, Any]) -> float | None:
    return maybe_float(row.get("clean", {}).get("error"))


def epsilon_bar_global(row: dict[str, Any]) -> float | None:
    return maybe_float(row.get("sign_margin_summary", {}).get("epsilon_bar", {}).get("global"))


def d_active_fraction(row: dict[str, Any], tau: float) -> float | None:
    entry = d_active_lookup(row).get(float(tau))
    if entry is None:
        return None
    return maybe_float(entry.get("fraction"))


def noise_metric(row: dict[str, Any], sigma: float, key: str) -> float | None:
    entry = noise_lookup(row).get(float(sigma))
    if entry is None:
        return None
    return maybe_float(entry.get(key))


def clean_gate_metric(row: dict[str, Any], key: str) -> float | None:
    return maybe_float(row.get("clean_gate_summary", {}).get(key))


def _threshold_fraction(items: list[dict[str, Any]] | None, threshold: float) -> float | None:
    if not items:
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        if float(item.get("threshold", float("nan"))) == float(threshold):
            return maybe_float(item.get("fraction"))
    return None


def clean_z1_fraction(row: dict[str, Any], threshold: float) -> float | None:
    return _threshold_fraction(row.get("clean_gate_summary", {}).get("z1_fraction_above_thresholds"), threshold)


def noise_z1_fraction(row: dict[str, Any], sigma: float, threshold: float) -> float | None:
    entry = noise_lookup(row).get(float(sigma))
    if entry is None:
        return None
    return _threshold_fraction(entry.get("v_z1_ge_thresholds"), threshold)


def build_short_summary(
    payload: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    source_results_json: Path,
    selected_sigma: float,
    selected_tau: float,
    selected_z1_threshold: float,
) -> dict[str, Any]:
    sigma_summary: list[dict[str, Any]] = []
    for sigma in sorted_sigmas(rows):
        sigma_rows = [noise_lookup(row).get(float(sigma)) for row in rows]
        sigma_rows = [row for row in sigma_rows if row is not None]

        def mean(key: str) -> float | None:
            return mean_defined([maybe_float(item.get(key)) for item in sigma_rows])

        sigma_summary.append(
            {
                "sigma": float(sigma),
                "mean_v_sign_full": mean("v_sign_full"),
                "mean_v_sign_last": mean("v_sign_last"),
                "mean_v_gibbs": mean("v_gibbs"),
                "mean_v_acc_given_sign": mean("v_acc_given_sign"),
                "mean_product_lower_bound_acc": mean("product_lower_bound_acc"),
                "mean_gap_gibbs_vs_product_acc": mean("gap_gibbs_vs_product_acc"),
                "mean_flip_fraction_full": mean("flip_fraction_full"),
                "mean_weighted_flip_fraction_margin": mean("weighted_flip_fraction_margin"),
                "mean_v_gate_label": mean("v_gate_label"),
                "mean_v_gate_margin_sign": mean("v_gate_margin_sign"),
                "mean_v_gate_margin_sign_all_competitors": mean("v_gate_margin_sign_all_competitors"),
                "mean_v_full_given_gate_label": mean("v_full_given_gate_label"),
                "mean_v_acc_given_gate_label": mean("v_acc_given_gate_label"),
                "mean_v_full_given_margin_sign": mean("v_full_given_margin_sign"),
                "mean_v_acc_given_margin_sign": mean("v_acc_given_margin_sign"),
                "mean_product_gate_label_acc": mean("product_gate_label_acc"),
                "mean_product_margin_sign_acc": mean("product_margin_sign_acc"),
                "mean_gap_gibbs_vs_gate_label_acc": mean("gap_gibbs_vs_gate_label_acc"),
                "mean_gap_gibbs_vs_margin_sign_acc": mean("gap_gibbs_vs_margin_sign_acc"),
                "mean_v_gate_full_agreement_noisy": mean("v_gate_full_agreement_noisy"),
                "mean_v_z1_ge_selected_threshold": mean_defined(
                    [noise_z1_fraction(row, sigma, selected_z1_threshold) for row in rows]
                ),
            }
        )

    per_checkpoint: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: (int(item["depth"]), int(item["width"]))):
        noise = noise_lookup(row).get(float(selected_sigma), {})
        per_checkpoint.append(
            {
                "depth": int(row["depth"]),
                "width": int(row["width"]),
                "clean_accuracy": maybe_float(row.get("clean", {}).get("accuracy")),
                "clean_error": maybe_float(row.get("clean", {}).get("error")),
                "clean_gate_accuracy": clean_gate_metric(row, "clean_gate_accuracy"),
                "clean_gate_vs_full_agreement": clean_gate_metric(row, "clean_gate_vs_full_agreement"),
                "clean_z1_median": maybe_float(row.get("clean_gate_summary", {}).get("clean_z1_summary", {}).get("median_signed_margin")),
                "clean_z1_p10": maybe_float(row.get("clean_gate_summary", {}).get("clean_z1_summary", {}).get("p10_signed_margin")),
                "clean_gate_margin_median": maybe_float(row.get("clean_gate_summary", {}).get("clean_gate_margin_summary", {}).get("median_signed_margin")),
                "clean_z1_fraction_selected_threshold": clean_z1_fraction(row, selected_z1_threshold),
                "epsilon_bar_global": epsilon_bar_global(row),
                "d_active_fraction_selected_tau": d_active_fraction(row, selected_tau),
                "selected_tau": float(selected_tau),
                "selected_sigma": float(selected_sigma),
                "selected_z1_threshold": float(selected_z1_threshold),
                "v_sign_full": maybe_float(noise.get("v_sign_full")),
                "v_sign_last": maybe_float(noise.get("v_sign_last")),
                "v_gibbs": maybe_float(noise.get("v_gibbs")),
                "v_acc_given_sign": maybe_float(noise.get("v_acc_given_sign")),
                "product_lower_bound_acc": maybe_float(noise.get("product_lower_bound_acc")),
                "gap_gibbs_vs_product_acc": maybe_float(noise.get("gap_gibbs_vs_product_acc")),
                "flip_fraction_full": maybe_float(noise.get("flip_fraction_full")),
                "weighted_flip_fraction_margin": maybe_float(noise.get("weighted_flip_fraction_margin")),
                "v_gate_label": maybe_float(noise.get("v_gate_label")),
                "v_gate_margin_sign": maybe_float(noise.get("v_gate_margin_sign")),
                "v_gate_margin_sign_all_competitors": maybe_float(noise.get("v_gate_margin_sign_all_competitors")),
                "v_full_given_gate_label": maybe_float(noise.get("v_full_given_gate_label")),
                "v_acc_given_gate_label": maybe_float(noise.get("v_acc_given_gate_label")),
                "v_full_given_margin_sign": maybe_float(noise.get("v_full_given_margin_sign")),
                "v_acc_given_margin_sign": maybe_float(noise.get("v_acc_given_margin_sign")),
                "product_gate_label_acc": maybe_float(noise.get("product_gate_label_acc")),
                "product_margin_sign_acc": maybe_float(noise.get("product_margin_sign_acc")),
                "gap_gibbs_vs_gate_label_acc": maybe_float(noise.get("gap_gibbs_vs_gate_label_acc")),
                "gap_gibbs_vs_margin_sign_acc": maybe_float(noise.get("gap_gibbs_vs_margin_sign_acc")),
                "v_gate_full_agreement_noisy": maybe_float(noise.get("v_gate_full_agreement_noisy")),
                "v_z1_ge_selected_threshold": noise_z1_fraction(row, selected_sigma, selected_z1_threshold),
            }
        )

    return {
        "source_results_json": str(source_results_json),
        "num_results": len(rows),
        "num_errors": len(payload.get("errors", [])),
        "depths": sorted_depths(rows),
        "widths": sorted_widths(rows),
        "available_sigmas": sorted_sigmas(rows),
        "available_taus": sorted_taus(rows),
        "available_z1_thresholds": sorted_z1_thresholds(rows),
        "selected_sigma": float(selected_sigma),
        "selected_tau": float(selected_tau),
        "selected_z1_threshold": float(selected_z1_threshold),
        "global_clean_gate_summary": {
            "mean_clean_gate_accuracy": mean_defined([clean_gate_metric(row, "clean_gate_accuracy") for row in rows]),
            "mean_clean_gate_vs_full_agreement": mean_defined([clean_gate_metric(row, "clean_gate_vs_full_agreement") for row in rows]),
            "mean_clean_z1_fraction_selected_threshold": mean_defined([clean_z1_fraction(row, selected_z1_threshold) for row in rows]),
        },
        "sigma_summary": sigma_summary,
        "per_checkpoint": per_checkpoint,
    }


def plot_clean_heatmaps(rows: list[dict[str, Any]], outdir: Path, *, selected_tau: float) -> None:
    depths = sorted_depths(rows)
    widths = sorted_widths(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6), constrained_layout=True)

    clean_error_matrix = matrix_from_rows(rows, depths, widths, clean_error)
    epsilon_bar_matrix = matrix_from_rows(rows, depths, widths, epsilon_bar_global)
    d_active_matrix = matrix_from_rows(rows, depths, widths, lambda row: d_active_fraction(row, selected_tau))

    heatmap(
        fig,
        axes[0],
        clean_error_matrix,
        widths,
        depths,
        title="Clean Error",
        cmap="magma_r",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Error",
    )
    heatmap(
        fig,
        axes[1],
        epsilon_bar_matrix,
        widths,
        depths,
        title="Epsilon Bar",
        cmap="viridis",
        colorbar_label="epsilon_bar",
    )
    heatmap(
        fig,
        axes[2],
        d_active_matrix,
        widths,
        depths,
        title=rf"D_active Fraction @ tau={selected_tau:g}",
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Fraction",
    )
    fig.savefig(outdir / "clean_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "clean_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_clean_gate_heatmaps(rows: list[dict[str, Any]], outdir: Path, *, selected_z1_threshold: float) -> None:
    depths = sorted_depths(rows)
    widths = sorted_widths(rows)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0), constrained_layout=True)

    gate_acc_matrix = matrix_from_rows(rows, depths, widths, lambda row: clean_gate_metric(row, "clean_gate_accuracy"))
    gate_agree_matrix = matrix_from_rows(rows, depths, widths, lambda row: clean_gate_metric(row, "clean_gate_vs_full_agreement"))
    z1_fraction_matrix = matrix_from_rows(rows, depths, widths, lambda row: clean_z1_fraction(row, selected_z1_threshold))
    gate_margin_matrix = matrix_from_rows(
        rows,
        depths,
        widths,
        lambda row: maybe_float(row.get("clean_gate_summary", {}).get("clean_gate_margin_summary", {}).get("median_signed_margin")),
    )

    heatmap(fig, axes[0, 0], gate_acc_matrix, widths, depths, title="Clean Gate Accuracy", cmap="viridis", vmin=0.0, vmax=1.0, colorbar_label="Accuracy")
    heatmap(fig, axes[0, 1], gate_agree_matrix, widths, depths, title="Clean Gate vs Full Agreement", cmap="viridis", vmin=0.0, vmax=1.0, colorbar_label="Agreement")
    heatmap(
        fig,
        axes[1, 0],
        z1_fraction_matrix,
        widths,
        depths,
        title=rf"Clean Z1 Fraction >= {selected_z1_threshold:g}",
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Fraction",
    )
    heatmap(
        fig,
        axes[1, 1],
        gate_margin_matrix,
        widths,
        depths,
        title="Clean Gate Margin Median",
        cmap="magma",
        colorbar_label="Median margin",
    )
    fig.savefig(outdir / "clean_gate_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "clean_gate_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_bridge_heatmaps(rows: list[dict[str, Any]], outdir: Path, *, selected_sigma: float) -> None:
    depths = sorted_depths(rows)
    widths = sorted_widths(rows)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), constrained_layout=True)

    v_sign_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "v_sign_full"))
    v_gibbs_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "v_gibbs"))
    product_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "product_lower_bound_acc"))
    gap_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "gap_gibbs_vs_product_acc"))

    heatmap(
        fig,
        axes[0, 0],
        v_sign_matrix,
        widths,
        depths,
        title=rf"V_sign_full @ sigma={selected_sigma:g}",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Probability",
    )
    heatmap(
        fig,
        axes[0, 1],
        v_gibbs_matrix,
        widths,
        depths,
        title=rf"V_gibbs @ sigma={selected_sigma:g}",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Accuracy",
    )
    heatmap(
        fig,
        axes[1, 0],
        product_matrix,
        widths,
        depths,
        title=rf"V_sign * V_acc|sign @ sigma={selected_sigma:g}",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Lower bound",
    )
    heatmap(
        fig,
        axes[1, 1],
        gap_matrix,
        widths,
        depths,
        title=rf"V_gibbs - product @ sigma={selected_sigma:g}",
        cmap="coolwarm",
        colorbar_label="Gap",
    )
    fig.savefig(outdir / "bridge_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "bridge_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gate_bridge_heatmaps(
    rows: list[dict[str, Any]],
    outdir: Path,
    *,
    selected_sigma: float,
    selected_z1_threshold: float,
) -> None:
    depths = sorted_depths(rows)
    widths = sorted_widths(rows)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.2), constrained_layout=True)

    specs = [
        ("v_gate_label", rf"V_gate_label @ sigma={selected_sigma:g}", "viridis", 0.0, 1.0, "Probability"),
        ("v_gate_margin_sign", rf"V_gate_margin_sign @ sigma={selected_sigma:g}", "viridis", 0.0, 1.0, "Probability"),
        ("v_acc_given_gate_label", rf"V_acc|gate_label @ sigma={selected_sigma:g}", "viridis", 0.0, 1.0, "Accuracy"),
        ("product_gate_label_acc", rf"Gate-label product @ sigma={selected_sigma:g}", "viridis", 0.0, 1.0, "Lower bound"),
        ("gap_gibbs_vs_gate_label_acc", rf"V_gibbs - gate-label product @ sigma={selected_sigma:g}", "coolwarm", None, None, "Gap"),
        ("v_gate_full_agreement_noisy", rf"Full vs noisy gate @ sigma={selected_sigma:g}", "viridis", 0.0, 1.0, "Agreement"),
    ]
    for ax, (key, title, cmap, vmin, vmax, label) in zip(axes.ravel(), specs, strict=True):
        matrix = matrix_from_rows(rows, depths, widths, lambda row, metric_key=key: noise_metric(row, selected_sigma, metric_key))
        heatmap(fig, ax, matrix, widths, depths, title=title, cmap=cmap, vmin=vmin, vmax=vmax, colorbar_label=label)

    fig.savefig(outdir / "gate_bridge_heatmaps.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "gate_bridge_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), constrained_layout=True)
    z1_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_z1_fraction(row, selected_sigma, selected_z1_threshold))
    product_margin_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "product_margin_sign_acc"))
    gap_margin_matrix = matrix_from_rows(rows, depths, widths, lambda row: noise_metric(row, selected_sigma, "gap_gibbs_vs_margin_sign_acc"))
    heatmap(fig, axes[0], z1_matrix, widths, depths, title=rf"V[Z1 >= {selected_z1_threshold:g}] @ sigma={selected_sigma:g}", cmap="cividis", vmin=0.0, vmax=1.0, colorbar_label="Fraction")
    heatmap(fig, axes[1], product_margin_matrix, widths, depths, title=rf"Margin-sign product @ sigma={selected_sigma:g}", cmap="viridis", vmin=0.0, vmax=1.0, colorbar_label="Lower bound")
    heatmap(fig, axes[2], gap_margin_matrix, widths, depths, title=rf"V_gibbs - margin-sign product @ sigma={selected_sigma:g}", cmap="coolwarm", colorbar_label="Gap")
    fig.savefig(outdir / "gate_bridge_heatmaps_margin.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "gate_bridge_heatmaps_margin.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_sigma_curves(rows: list[dict[str, Any]], outdir: Path) -> None:
    depths = sorted_depths(rows)
    widths = sorted_widths(rows)
    sigmas = [sigma for sigma in sorted_sigmas(rows) if sigma > 0.0]
    if not sigmas:
        return

    colors = plt.cm.inferno(np.linspace(0.15, 0.9, len(depths)))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), constrained_layout=True)
    metric_specs = [
        ("v_sign_full", "V_sign_full", axes[0]),
        ("v_gibbs", "V_gibbs", axes[1]),
        ("gap_gibbs_vs_product_acc", "V_gibbs - product", axes[2]),
    ]

    for color, depth in zip(colors, depths, strict=True):
        depth_rows = [row for row in rows if int(row["depth"]) == depth]
        for metric_key, label, ax in metric_specs:
            ys: list[float] = []
            for sigma in sigmas:
                values = [noise_metric(row, sigma, metric_key) for row in depth_rows]
                values = [value for value in values if value is not None]
                ys.append(float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan"))
            ax.plot(sigmas, ys, marker="o", linewidth=2.0, color=color, label=f"d={depth}")
            ax.set_xscale("log")
            ax.set_xlabel("Sigma")
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.22, linewidth=0.6)

    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(outdir / "sigma_curves_by_depth.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "sigma_curves_by_depth.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gate_sigma_curves(rows: list[dict[str, Any]], outdir: Path, *, selected_z1_threshold: float) -> None:
    depths = sorted_depths(rows)
    sigmas = [sigma for sigma in sorted_sigmas(rows) if sigma > 0.0]
    if not sigmas:
        return

    colors = plt.cm.inferno(np.linspace(0.15, 0.9, len(depths)))
    fig, axes = plt.subplots(1, 4, figsize=(20.0, 4.8), constrained_layout=True)
    metric_specs = [
        ("v_gate_label", "V_gate_label", axes[0]),
        ("v_gate_margin_sign", "V_gate_margin_sign", axes[1]),
        ("product_gate_label_acc", "Gate-label product", axes[2]),
        ("v_gate_full_agreement_noisy", "Full vs noisy gate", axes[3]),
    ]

    for color, depth in zip(colors, depths, strict=True):
        depth_rows = [row for row in rows if int(row["depth"]) == depth]
        for metric_key, label, ax in metric_specs:
            ys: list[float] = []
            for sigma in sigmas:
                values = [noise_metric(row, sigma, metric_key) for row in depth_rows]
                values = [value for value in values if value is not None]
                ys.append(float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan"))
            ax.plot(sigmas, ys, marker="o", linewidth=2.0, color=color, label=f"d={depth}")
            ax.set_xscale("log")
            ax.set_xlabel("Sigma")
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.22, linewidth=0.6)

    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(outdir / "gate_sigma_curves_by_depth.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "gate_sigma_curves_by_depth.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)
    for color, depth in zip(colors, depths, strict=True):
        depth_rows = [row for row in rows if int(row["depth"]) == depth]
        ys: list[float] = []
        for sigma in sigmas:
            values = [noise_z1_fraction(row, sigma, selected_z1_threshold) for row in depth_rows]
            values = [value for value in values if value is not None]
            ys.append(float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan"))
        ax.plot(sigmas, ys, marker="o", linewidth=2.0, color=color, label=f"d={depth}")
    ax.set_xscale("log")
    ax.set_xlabel("Sigma")
    ax.set_ylabel(rf"V[Z1 >= {selected_z1_threshold:g}]")
    ax.grid(True, alpha=0.22, linewidth=0.6)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(outdir / "z1_sigma_curves_by_depth.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "z1_sigma_curves_by_depth.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_bridge_scatter(rows: list[dict[str, Any]], outdir: Path, *, selected_sigma: float) -> None:
    depths = sorted_depths(rows)
    depth_to_index = {depth: index for index, depth in enumerate(depths)}
    xs: list[float] = []
    ys: list[float] = []
    cs: list[float] = []
    ss: list[float] = []

    for row in rows:
        product = noise_metric(row, selected_sigma, "product_lower_bound_acc")
        gibbs = noise_metric(row, selected_sigma, "v_gibbs")
        if product is None or gibbs is None:
            continue
        xs.append(product)
        ys.append(gibbs)
        cs.append(depth_to_index[int(row["depth"])])
        ss.append(36.0 + 14.0 * math.log2(float(row["width"])))

    if not xs:
        return

    fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
    scatter = ax.scatter(xs, ys, c=cs, s=ss, cmap="inferno", edgecolors="k", linewidths=0.35, alpha=0.9)
    lo = min(min(xs), min(ys))
    hi = max(max(xs), max(ys))
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, color="black", alpha=0.6)
    ax.set_xlabel("Product lower bound on accuracy")
    ax.set_ylabel("V_gibbs")
    ax.set_title(rf"Bridge scatter @ sigma={selected_sigma:g}")
    ax.grid(True, alpha=0.2, linewidth=0.6)
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.88)
    cbar.set_ticks(range(len(depths)))
    cbar.set_ticklabels([str(depth) for depth in depths])
    cbar.set_label("Depth")
    fig.savefig(outdir / "bridge_scatter.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "bridge_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_gate_bridge_scatter(rows: list[dict[str, Any]], outdir: Path, *, selected_sigma: float) -> None:
    depths = sorted_depths(rows)
    depth_to_index = {depth: index for index, depth in enumerate(depths)}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), constrained_layout=True)
    specs = [
        ("product_gate_label_acc", "Gate-label product", axes[0]),
        ("product_margin_sign_acc", "Margin-sign product", axes[1]),
    ]
    scatter = None
    for product_key, xlabel, ax in specs:
        xs: list[float] = []
        ys: list[float] = []
        cs: list[float] = []
        ss: list[float] = []
        for row in rows:
            product = noise_metric(row, selected_sigma, product_key)
            gibbs = noise_metric(row, selected_sigma, "v_gibbs")
            if product is None or gibbs is None:
                continue
            xs.append(product)
            ys.append(gibbs)
            cs.append(depth_to_index[int(row["depth"])])
            ss.append(36.0 + 14.0 * math.log2(float(row["width"])))
        if not xs:
            continue
        scatter = ax.scatter(xs, ys, c=cs, s=ss, cmap="inferno", edgecolors="k", linewidths=0.35, alpha=0.9)
        lo = min(min(xs), min(ys))
        hi = max(max(xs), max(ys))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0, color="black", alpha=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("V_gibbs")
        ax.grid(True, alpha=0.2, linewidth=0.6)
        ax.set_title(rf"{xlabel} vs V_gibbs @ sigma={selected_sigma:g}")
    if scatter is None:
        plt.close(fig)
        return
    cbar = fig.colorbar(scatter, ax=axes, shrink=0.88)
    cbar.set_ticks(range(len(depths)))
    cbar.set_ticklabels([str(depth) for depth in depths])
    cbar.set_label("Depth")
    fig.savefig(outdir / "gate_bridge_scatter.png", dpi=200, bbox_inches="tight")
    fig.savefig(outdir / "gate_bridge_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot main sign-stability Bayes suite results and write a compact summary.")
    parser.add_argument(
        "--results-json",
        type=Path,
        default=DEFAULT_RESULTS_JSON,
        help="Path to combined_results.json from run_sign_stability_bayes_suite.py",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="Directory for output plots.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help="Output path for the compact JSON summary.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.001,
        help="Target sigma for heatmaps/scatter. The nearest available sigma is used.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.001,
        help="Target tau for D_active heatmaps. The nearest available tau is used.",
    )
    parser.add_argument(
        "--z1-threshold",
        type=float,
        default=2.5,
        help="Target Z1 threshold for clean/noisy gate plots. The nearest available threshold is used.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = load_payload(args.results_json)
    rows = valid_rows(payload)
    if not rows:
        raise SystemExit(f"No valid result rows found in {args.results_json}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    available_sigmas = sorted_sigmas(rows)
    available_taus = sorted_taus(rows)
    available_z1_thresholds = sorted_z1_thresholds(rows)
    selected_sigma = nearest_value(available_sigmas, float(args.sigma))
    selected_tau = nearest_value(available_taus, float(args.tau))
    selected_z1_threshold = nearest_value(available_z1_thresholds, float(args.z1_threshold)) if available_z1_thresholds else float(args.z1_threshold)

    plot_clean_heatmaps(rows, args.outdir, selected_tau=selected_tau)
    plot_clean_gate_heatmaps(rows, args.outdir, selected_z1_threshold=selected_z1_threshold)
    plot_bridge_heatmaps(rows, args.outdir, selected_sigma=selected_sigma)
    plot_gate_bridge_heatmaps(rows, args.outdir, selected_sigma=selected_sigma, selected_z1_threshold=selected_z1_threshold)
    plot_sigma_curves(rows, args.outdir)
    plot_gate_sigma_curves(rows, args.outdir, selected_z1_threshold=selected_z1_threshold)
    plot_bridge_scatter(rows, args.outdir, selected_sigma=selected_sigma)
    plot_gate_bridge_scatter(rows, args.outdir, selected_sigma=selected_sigma)

    summary = build_short_summary(
        payload,
        rows,
        source_results_json=args.results_json,
        selected_sigma=selected_sigma,
        selected_tau=selected_tau,
        selected_z1_threshold=selected_z1_threshold,
    )
    write_summary(args.summary_json, summary)

    print(
        f"Wrote plots to {args.outdir} and summary to {args.summary_json} "
        f"(sigma={selected_sigma:g}, tau={selected_tau:g}, z1={selected_z1_threshold:g})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
