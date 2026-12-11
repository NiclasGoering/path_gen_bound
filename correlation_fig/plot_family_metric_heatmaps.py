from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from slim_plotter import apply


FAMILY_ORDER = [
    ("ffnn", {"ffnn"}),
    ("resnet", {"resnet18", "resnet18_scaled"}),
    ("vit", {"vit"}),
]
ACTIVATION_ORDER = ["relu", "silu", "gelu", "tanh"]
TITLE_FONT_SIZE = 20
AXIS_LABEL_FONT_SIZE = 15
TICK_LABEL_FONT_SIZE = 12
ANNOTATION_FONT_SIZE = 9


def resolve_input_path(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_dir():
        raise ValueError(f"Expected file or directory input path, got: {path}")

    preferred = path / "correlation_results_silu.json"
    if preferred.exists():
        return preferred

    candidates = sorted(path.glob("correlation_results*.json"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No correlation_results*.json found in {path}")
    raise ValueError(
        f"Multiple correlation result JSON files found in {path}. "
        f"Please pass --input with an explicit file path."
    )


def load_results(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list")
    return results


def architecture_coords(item: dict[str, object]) -> tuple[int, int]:
    if "arch_width" in item and "arch_depth" in item:
        return int(item["arch_width"]), int(item["arch_depth"])

    family = str(item.get("family"))
    hyperparameters = item.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        hyperparameters = {}

    if family == "ffnn":
        return int(hyperparameters["ffnn_hidden_dim"]), int(hyperparameters["ffnn_depth"])
    if family == "vit":
        return int(hyperparameters["vit_embed_dim"]), int(hyperparameters["vit_depth"])
    if family.startswith("resnet"):
        if "resnet_stage_blocks" in hyperparameters and isinstance(hyperparameters["resnet_stage_blocks"], list):
            depth = int(sum(int(value) for value in hyperparameters["resnet_stage_blocks"]))
        elif "resnet_blocks_per_stage" in hyperparameters:
            depth = 4 * int(hyperparameters["resnet_blocks_per_stage"])
        else:
            depth = int(item.get("arch_depth", 8))
        if "resnet_width_mult" in hyperparameters and "resnet_base_width" in hyperparameters:
            width = int(hyperparameters["resnet_base_width"]) * int(hyperparameters["resnet_width_mult"])
        else:
            width = int(item.get("arch_width", 1))
        return width, depth
    raise KeyError(f"Could not resolve width/depth for family '{family}'")


def gate_last1_test_error(item: dict[str, object]) -> float:
    payload = knn_span_payload(item, "gate_knn", 1)
    if not isinstance(payload, dict):
        return float("nan")
    return float(payload["test_error"])


def magnitude_last1_test_error(item: dict[str, object]) -> float:
    payload = knn_span_payload(item, "magnitude_knn", 1)
    if not isinstance(payload, dict):
        return float("nan")
    return float(payload["test_error"])


def magnitude_last1_accuracy(item: dict[str, object]) -> float:
    payload = knn_span_payload(item, "magnitude_knn", 1)
    if not isinstance(payload, dict):
        return float("nan")
    return float(payload["accuracy"])


def magnitude_maxspan_test_error(item: dict[str, object]) -> float:
    payload = knn_max_span_payload(item, "magnitude_knn")
    if not isinstance(payload, dict):
        return float("nan")
    return float(payload["test_error"])


def magnitude_maxspan_accuracy(item: dict[str, object]) -> float:
    payload = knn_max_span_payload(item, "magnitude_knn")
    if not isinstance(payload, dict):
        return float("nan")
    return float(payload["accuracy"])


def knn_span_payload(item: dict[str, object], field_name: str, span: int) -> dict[str, object] | None:
    knn = item.get(field_name)
    if not isinstance(knn, dict):
        return None
    span_key = f"last_{span}"
    if span_key in knn:
        payload = knn[span_key]
    else:
        feature_name = "block_output_sign" if field_name == "gate_knn" and str(item.get("family")) == "vit" else "default"
        if field_name == "magnitude_knn" and str(item.get("family")) == "vit":
            feature_name = "block_output_magnitude"
        payload = knn.get(feature_name, {}).get(span_key)
    return payload if isinstance(payload, dict) else None


def knn_max_span_payload(item: dict[str, object], field_name: str) -> dict[str, object] | None:
    knn = item.get(field_name)
    if not isinstance(knn, dict):
        return None
    feature_name = "block_output_sign" if field_name == "gate_knn" and str(item.get("family")) == "vit" else "default"
    if field_name == "magnitude_knn" and str(item.get("family")) == "vit":
        feature_name = "block_output_magnitude"
    payload = knn.get(feature_name, knn)
    if not isinstance(payload, dict):
        return None

    max_span = -1
    max_span_payload: dict[str, object] | None = None
    for key, value in payload.items():
        if not isinstance(value, dict) or not key.startswith("last_"):
            continue
        try:
            span = int(key.split("_", 1)[1])
        except ValueError:
            continue
        if span > max_span:
            max_span = span
            max_span_payload = value
    return max_span_payload


def epsilon_1_true(item: dict[str, object]) -> float:
    value = gate_theory_variant_value(item, "epsilon_1_true", variant=None)
    return float(value) if value is not None else float("nan")


def gate_theory_variant_value(item: dict[str, object], key: str, variant: str | None) -> float | None:
    gate_theory = item.get("gate_theory")
    if not isinstance(gate_theory, dict):
        return None
    if variant is None:
        value = gate_theory.get(key)
        return float(value) if value is not None else None
    variants = gate_theory.get("variants")
    if not isinstance(variants, dict):
        return None
    payload = variants.get(variant)
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    return float(value) if value is not None else float("nan")


def z1_median(item: dict[str, object]) -> float:
    value = gate_theory_variant_value(item, "z1_median", variant=None)
    return float(value) if value is not None else float("nan")


def epsilon_1_true_resnet_pre_avgpool(item: dict[str, object]) -> float:
    value = gate_theory_variant_value(item, "epsilon_1_true", variant="pre_avgpool")
    return float(value) if value is not None else float("nan")


def z1_median_resnet_pre_avgpool(item: dict[str, object]) -> float:
    value = gate_theory_variant_value(item, "z1_median", variant="pre_avgpool")
    return float(value) if value is not None else float("nan")


def test_accuracy(item: dict[str, object]) -> float:
    return float(item["test_accuracy"])


def train_accuracy(item: dict[str, object]) -> float:
    return float(item["train_accuracy"])


def abs_gate_gap(item: dict[str, object]) -> float:
    gate_error = gate_last1_test_error(item)
    if math.isnan(gate_error):
        return float("nan")
    return abs(gate_error - float(item["test_error"]))


METRICS: list[tuple[str, str, Callable[[dict[str, object]], float], tuple[float, float] | None]] = [
    ("train_accuracy", "train accuracy", train_accuracy, (0.0, 1.0)),
    ("test_accuracy", "test accuracy", test_accuracy, (0.0, 1.0)),
    ("last_layer_sign_knn_error", "last-layer sign kNN test error", gate_last1_test_error, (0.0, 1.0)),
    ("last_layer_magnitude_knn_accuracy", "last-layer magnitude kNN accuracy", magnitude_last1_accuracy, (0.0, 1.0)),
    ("last_layer_magnitude_knn_error", "last-layer magnitude kNN test error", magnitude_last1_test_error, (0.0, 1.0)),
    (
        "full_network_magnitude_knn_accuracy",
        "largest-saved-tail-span magnitude kNN accuracy",
        magnitude_maxspan_accuracy,
        (0.0, 1.0),
    ),
    (
        "full_network_magnitude_knn_error",
        "largest-saved-tail-span magnitude kNN test error",
        magnitude_maxspan_test_error,
        (0.0, 1.0),
    ),
    ("abs_last_layer_sign_knn_minus_test_error", "|last-layer sign kNN error - test error|", abs_gate_gap, (0.0, 1.0)),
    ("epsilon1", "epsilon_1", epsilon_1_true, (0.0, 1.0)),
    ("z1", "Z_1 median", z1_median, None),
]


def select_subset_size(results: list[dict[str, object]], dataset: str, requested_subset_size: int | None) -> int:
    dataset_sizes = sorted({int(item["subset_size"]) for item in results if str(item.get("dataset")) == dataset})
    if not dataset_sizes:
        raise ValueError(f"No rows found for dataset '{dataset}'")
    if requested_subset_size is None:
        return dataset_sizes[-1]
    if requested_subset_size not in dataset_sizes:
        raise ValueError(
            f"subset_size={requested_subset_size} is unavailable for dataset '{dataset}'. "
            f"Available values: {dataset_sizes}"
        )
    return requested_subset_size


def build_matrix(
    rows: list[dict[str, object]],
    value_fn: Callable[[dict[str, object]], float],
) -> tuple[np.ndarray, list[int], list[int]]:
    aggregated: dict[tuple[int, int], list[float]] = {}
    for item in rows:
        value = float(value_fn(item))
        if math.isnan(value):
            continue
        width, depth = architecture_coords(item)
        aggregated.setdefault((depth, width), []).append(value)

    depths = sorted({depth for depth, _ in aggregated})
    widths = sorted({width for _, width in aggregated})
    matrix = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for (depth, width), values in aggregated.items():
        matrix[depths.index(depth), widths.index(width)] = float(np.mean(values))
    return matrix, widths, depths


def present_families(rows: list[dict[str, object]]) -> list[tuple[str, set[str]]]:
    present = {str(item.get("family")) for item in rows}
    return [entry for entry in FAMILY_ORDER if any(name in present for name in entry[1])]


def present_activations(rows: list[dict[str, object]]) -> list[str]:
    present = {str(item.get("activation")) for item in rows}
    return [activation for activation in ACTIVATION_ORDER if activation in present]


def render_family_heatmap(
    rows: list[dict[str, object]],
    *,
    family_label: str,
    family_names: set[str],
    activation: str,
    metric_slug: str,
    metric_label: str,
    value_fn: Callable[[dict[str, object]], float],
    output_path: Path,
    color_limits: tuple[float, float] | None,
) -> None:
    family_rows = [
        item
        for item in rows
        if str(item.get("family")) in family_names and str(item.get("activation")) == activation
    ]
    matrix, widths, depths = build_matrix(family_rows, value_fn=value_fn)
    if matrix.size == 0 or np.isnan(matrix).all():
        return

    apply(theme="light", serif=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.14, top=0.86, wspace=0.28)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#E6E6E6")
    valid = matrix[np.isfinite(matrix)]
    if color_limits is None:
        if valid.size == 0:
            vmin, vmax = 0.0, 1.0
        else:
            vmin = float(valid.min())
            vmax = float(valid.max())
            if math.isclose(vmin, vmax):
                vmax = vmin + 1.0e-6
    else:
        vmin, vmax = color_limits

    positive_valid = valid[valid > 0.0] if valid.size else np.empty(0, dtype=np.float64)
    if positive_valid.size:
        log_vmin = max(float(positive_valid.min()), 1.0e-12)
        log_vmax = max(float(valid.max()), log_vmin * (1.0 + 1.0e-6))
        log_norm: colors.Normalize | None = colors.LogNorm(vmin=log_vmin, vmax=log_vmax)
    else:
        log_norm = None

    def draw_panel(ax: plt.Axes, *, norm: colors.Normalize | None, title_suffix: str) -> None:
        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap=cmap,
            norm=norm,
            vmin=None if norm is not None else vmin,
            vmax=None if norm is not None else vmax,
            aspect="auto",
            origin="lower",
        )
        ax.set_xticks(np.arange(len(widths)))
        ax.set_xticklabels([str(width) for width in widths], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_yticks(np.arange(len(depths)))
        ax.set_yticklabels([str(depth) for depth in depths], fontsize=TICK_LABEL_FONT_SIZE)
        ax.set_xticks(np.arange(-0.5, len(widths), 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, len(depths), 1.0), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("Width", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_ylabel("Depth", fontsize=AXIS_LABEL_FONT_SIZE)
        ax.set_title(
            f"{family_label.upper() if family_label == 'vit' else family_label} | {activation} | {metric_label}\n{title_suffix}",
            fontsize=TITLE_FONT_SIZE,
        )

        threshold = vmin + 0.58 * (vmax - vmin)
        for depth_index in range(len(depths)):
            for width_index in range(len(widths)):
                value = matrix[depth_index, width_index]
                if np.isnan(value):
                    continue
                text_color = "white" if value >= threshold else "black"
                ax.text(
                    width_index,
                    depth_index,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=ANNOTATION_FONT_SIZE,
                    color=text_color,
                )

        cbar = fig.colorbar(image, ax=ax, shrink=0.92, pad=0.02)
        cbar.set_label(f"{metric_label} ({title_suffix.lower()})", fontsize=AXIS_LABEL_FONT_SIZE)
        cbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)

    draw_panel(axes[0], norm=None, title_suffix="Linear Scale")
    if log_norm is not None:
        draw_panel(axes[1], norm=log_norm, title_suffix="Log Scale")
    else:
        axes[1].axis("off")
        axes[1].text(
            0.5,
            0.5,
            "log scale n/a",
            ha="center",
            va="center",
            fontsize=TITLE_FONT_SIZE,
            color="gray",
            transform=axes[1].transAxes,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write per-family depth-width heatmaps for key grid metrics.")
    parser.add_argument("--input", type=Path, required=True, help="Results directory or correlation_results JSON file.")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output PNGs. Defaults to <input_dir>/family_metric_heatmaps.",
    )
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    results = load_results(input_path)
    dataset = str(args.dataset).lower()
    subset_size = select_subset_size(results, dataset, args.subset_size)
    filtered = [
        item
        for item in results
        if str(item.get("dataset")) == dataset and int(item.get("subset_size", -1)) == subset_size
    ]
    if not filtered:
        raise ValueError(f"No rows available for dataset='{dataset}' and subset_size={subset_size}")

    if args.output_dir is None:
        base_dir = input_path.parent if input_path.is_file() else input_path
        output_dir = base_dir / "family_metric_heatmaps"
    else:
        output_dir = args.output_dir

    for family_label, family_names in present_families(filtered):
        for activation in present_activations(filtered):
            family_activation_rows = [
                item
                for item in filtered
                if str(item.get("family")) in family_names and str(item.get("activation")) == activation
            ]
            if not family_activation_rows:
                continue
            for metric_slug, metric_label, value_fn, color_limits in METRICS:
                if family_label == "resnet" and metric_slug in {"epsilon1", "z1"}:
                    for variant_suffix, variant_label, variant_fn in [
                        ("final_head", "final head", value_fn),
                        ("pre_avgpool", "pre-avgpool", epsilon_1_true_resnet_pre_avgpool if metric_slug == "epsilon1" else z1_median_resnet_pre_avgpool),
                    ]:
                        output_path = output_dir / f"{metric_slug}_{family_label}_{variant_suffix}_{activation}.png"
                        render_family_heatmap(
                            filtered,
                            family_label=family_label,
                            family_names=family_names,
                            activation=activation,
                            metric_slug=metric_slug,
                            metric_label=f"{metric_label} ({variant_label})",
                            value_fn=variant_fn,
                            output_path=output_path,
                            color_limits=color_limits,
                        )
                    continue

                output_path = output_dir / f"{metric_slug}_{family_label}_{activation}.png"
                render_family_heatmap(
                    filtered,
                    family_label=family_label,
                    family_names=family_names,
                    activation=activation,
                    metric_slug=metric_slug,
                    metric_label=metric_label,
                    value_fn=value_fn,
                    output_path=output_path,
                    color_limits=color_limits,
                )


if __name__ == "__main__":
    main()
