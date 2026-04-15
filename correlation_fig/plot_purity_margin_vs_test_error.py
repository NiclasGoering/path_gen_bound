from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path("/home/goring/path_gen_bound/correlation_fig")
DEFAULT_INPUTS = [
    ROOT / "results_1204_heat_ffnn_pure_svhn",
    ROOT / "results_1204_heat_res_pure_svhn",
]
DEFAULT_OUTPUT = ROOT / "fig" / "purity" / "purity_margin_vs_test_error.png"
DEFAULT_RESULT_FILENAME = "correlation_results_gelu.json"

FAMILY_COLORS = {
    "ffnn": "#1f77b4",
    "resnet18": "#d62728",
    "resnet18_scaled": "#d62728",
    "resnet50": "#9467bd",
    "vit": "#2ca02c",
}
FAMILY_LABELS = {
    "ffnn": "FFNN",
    "resnet18": "ResNet18",
    "resnet18_scaled": "ResNet18-Scaled",
    "resnet50": "ResNet50",
    "vit": "ViT",
}
DATASET_MARKERS = {
    "mnist": "o",
    "svhn": "^",
    "cifar10": "s",
    "cifar100": "D",
}
DATASET_LABELS = {
    "mnist": "MNIST",
    "svhn": "SVHN",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
}
MARKER_SIZE_MIN = 60.0
MARKER_SIZE_MAX = 220.0
TITLE_SIZE = 11
LABEL_SIZE = 11
TICK_SIZE = 9
LEGEND_SIZE = 9


def resolve_input_path(path: Path) -> Path:
    if path.is_dir():
        return path / DEFAULT_RESULT_FILENAME
    return path


def load_results(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_path in paths:
        path = resolve_input_path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results", [])
        if not isinstance(results, list):
            raise ValueError(f"Expected 'results' list in {path}")
        rows.extend(item for item in results if isinstance(item, dict))
    if not rows:
        raise ValueError("No results found in the provided inputs")
    return rows


def family_label(family: str) -> str:
    return FAMILY_LABELS.get(family, family)


def dataset_label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def family_color(family: str) -> str:
    return FAMILY_COLORS.get(family, "#4d4d4d")


def dataset_marker(dataset: str) -> str:
    return DATASET_MARKERS.get(dataset, "o")


def preferred_gate_knn_feature(row: dict[str, Any]) -> str:
    gate_knn = row.get("gate_knn", {})
    if not isinstance(gate_knn, dict) or not gate_knn:
        raise KeyError("Missing gate_knn payload")
    if "default" in gate_knn:
        return "default"
    if "block_output_sign" in gate_knn:
        return "block_output_sign"
    return str(next(iter(gate_knn)))


def last_span_payload(row: dict[str, Any], span: int) -> dict[str, Any]:
    gate_knn = row.get("gate_knn", {})
    if not isinstance(gate_knn, dict):
        raise KeyError("Missing gate_knn payload")
    feature_name = preferred_gate_knn_feature(row)
    feature_payload = gate_knn.get(feature_name)
    if not isinstance(feature_payload, dict):
        raise KeyError(f"Missing gate_knn feature payload '{feature_name}'")
    span_payload = feature_payload.get(f"last_{span}")
    if not isinstance(span_payload, dict):
        raise KeyError(f"Missing gate_knn last_{span} payload")
    return span_payload


def nested_float(mapping: dict[str, Any], path: list[str]) -> float:
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict):
            return float("nan")
        current = current.get(key)
    if current is None:
        return float("nan")
    return float(current)


def marker_size(value: int, all_values: list[int]) -> float:
    if not all_values:
        return MARKER_SIZE_MIN
    lo = min(all_values)
    hi = max(all_values)
    if hi <= lo:
        return 0.5 * (MARKER_SIZE_MIN + MARKER_SIZE_MAX)
    fraction = (float(value) - float(lo)) / float(hi - lo)
    return MARKER_SIZE_MIN + (MARKER_SIZE_MAX - MARKER_SIZE_MIN) * fraction


def build_metric_specs(rows: list[dict[str, Any]], span: int) -> list[dict[str, Any]]:
    requested_k_values: set[int] = set()
    for row in rows:
        span_payload = last_span_payload(row, span)
        label_purity = span_payload.get("label_purity", {})
        if not isinstance(label_purity, dict):
            continue
        values = label_purity.get("requested_k_values", [])
        if isinstance(values, list):
            for item in values:
                requested_k_values.add(int(item))
    sorted_k_values = sorted(requested_k_values)

    metric_specs: list[dict[str, Any]] = []
    for split_key, split_label in [("test", "Test"), ("train_loo", "Train LOO")]:
        for requested_k in sorted_k_values:
            metric_specs.append(
                {
                    "label": f"{split_label} Purity Mean k={requested_k}",
                    "extractor": lambda row, span=span, split_key=split_key, requested_k=requested_k: nested_float(
                        last_span_payload(row, span),
                        ["label_purity", split_key, f"k_{requested_k}"],
                    ),
                }
            )
        for requested_k in sorted_k_values:
            suffix = "test_p10" if split_key == "test" else "train_loo_p10"
            metric_specs.append(
                {
                    "label": f"{split_label} Purity P10 k={requested_k}",
                    "extractor": lambda row, span=span, suffix=suffix, requested_k=requested_k: nested_float(
                        last_span_payload(row, span),
                        ["label_purity", suffix, f"k_{requested_k}"],
                    ),
                }
            )
        metric_specs.append(
            {
                "label": f"{split_label} Purity Curve AUC Mean",
                "extractor": lambda row, span=span, split_key=split_key: nested_float(
                    last_span_payload(row, span),
                    ["label_purity", f"{split_key}_curve_auc_mean"],
                ),
            }
        )
        metric_specs.append(
            {
                "label": f"{split_label} Purity Curve AUC P10",
                "extractor": lambda row, span=span, split_key=split_key: nested_float(
                    last_span_payload(row, span),
                    ["label_purity", f"{split_key}_curve_auc_p10"],
                ),
            }
        )

    metric_specs.extend(
        [
            {
                "label": "Local Margin Median",
                "extractor": lambda row, span=span: nested_float(
                    last_span_payload(row, span),
                    ["local_hamming_margin", "margin_median_bits"],
                ),
            },
            {
                "label": "Local Margin P05",
                "extractor": lambda row, span=span: nested_float(
                    last_span_payload(row, span),
                    ["local_hamming_margin", "margin_p05_bits"],
                ),
            },
            {
                "label": "Local Margin Positive Fraction",
                "extractor": lambda row, span=span: nested_float(
                    last_span_payload(row, span),
                    ["local_hamming_margin", "positive_fraction"],
                ),
            },
        ]
    )
    return metric_specs


def plot_metric_panel(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    *,
    metric_label: str,
    extractor: Callable[[dict[str, Any]], float],
    subset_sizes: list[int],
) -> None:
    plotted_any = False
    for row in rows:
        x_value = extractor(row)
        y_value = float(row.get("test_error", float("nan")))
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            continue
        family = str(row.get("family", "unknown"))
        dataset = str(row.get("dataset", "unknown"))
        subset_size = int(row.get("subset_size", 0) or 0)
        ax.scatter(
            x_value,
            y_value,
            s=marker_size(subset_size, subset_sizes),
            c=family_color(family),
            marker=dataset_marker(dataset),
            edgecolors="black",
            linewidths=0.55,
            alpha=0.84,
            zorder=3,
        )
        plotted_any = True

    ax.set_title(metric_label, fontsize=TITLE_SIZE)
    ax.set_ylabel("Test Error", fontsize=LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.grid(True, alpha=0.18, linewidth=0.6)
    if not plotted_any:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", fontsize=10)


def build_family_legend(rows: list[dict[str, Any]]) -> list[Line2D]:
    families = sorted({str(row.get("family", "unknown")) for row in rows})
    handles: list[Line2D] = []
    for family in families:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=family_color(family),
                markeredgecolor="black",
                markersize=8,
                label=family_label(family),
            )
        )
    return handles


def build_dataset_legend(rows: list[dict[str, Any]]) -> list[Line2D]:
    datasets = sorted({str(row.get("dataset", "unknown")) for row in rows})
    handles: list[Line2D] = []
    for dataset in datasets:
        handles.append(
            Line2D(
                [0],
                [0],
                marker=dataset_marker(dataset),
                linestyle="None",
                markerfacecolor="#bdbdbd",
                markeredgecolor="black",
                markersize=8,
                label=dataset_label(dataset),
            )
        )
    return handles


def build_subset_size_legend(subset_sizes: list[int]) -> list[Line2D]:
    unique_sizes = sorted(set(subset_sizes))
    if not unique_sizes:
        return []
    if len(unique_sizes) <= 3:
        sizes_for_legend = unique_sizes
    else:
        sizes_for_legend = [unique_sizes[0], unique_sizes[len(unique_sizes) // 2], unique_sizes[-1]]
    handles: list[Line2D] = []
    for subset_size in sizes_for_legend:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor="#bdbdbd",
                markeredgecolor="black",
                markersize=math.sqrt(marker_size(subset_size, subset_sizes)),
                label=f"{subset_size:,}",
            )
        )
    return handles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scatter last-layer purity and local-margin metrics against model test error."
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=DEFAULT_INPUTS,
        help="Aggregate result JSON files or directories containing correlation_results_gelu.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output image path.",
    )
    parser.add_argument(
        "--span",
        type=int,
        default=1,
        help="Last-layer span to plot from gate_knn.last_<span>.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=4,
        help="Number of subplot columns.",
    )
    args = parser.parse_args()

    rows = load_results(list(args.inputs))
    metric_specs = build_metric_specs(rows, args.span)
    subset_sizes = [int(row.get("subset_size", 0) or 0) for row in rows]

    ncols = max(int(args.cols), 1)
    nrows = math.ceil(len(metric_specs) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.6 * ncols, 3.9 * nrows), squeeze=False)
    axes_flat = list(axes.flat)

    for ax, spec in zip(axes_flat, metric_specs):
        plot_metric_panel(
            ax,
            rows,
            metric_label=str(spec["label"]),
            extractor=spec["extractor"],
            subset_sizes=subset_sizes,
        )

    for ax in axes_flat[len(metric_specs):]:
        ax.axis("off")

    for index, ax in enumerate(axes_flat[:len(metric_specs)]):
        if index // ncols == nrows - 1:
            ax.set_xlabel("Metric Value", fontsize=LABEL_SIZE)

    family_handles = build_family_legend(rows)
    dataset_handles = build_dataset_legend(rows)
    size_handles = build_subset_size_legend(subset_sizes)

    if family_handles:
        fig.legend(
            handles=family_handles,
            loc="upper center",
            bbox_to_anchor=(0.2, 0.995),
            frameon=False,
            ncol=max(1, len(family_handles)),
            fontsize=LEGEND_SIZE,
            title="Family",
            title_fontsize=LEGEND_SIZE,
        )
    if dataset_handles:
        fig.legend(
            handles=dataset_handles,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.995),
            frameon=False,
            ncol=max(1, len(dataset_handles)),
            fontsize=LEGEND_SIZE,
            title="Dataset",
            title_fontsize=LEGEND_SIZE,
        )
    if size_handles:
        fig.legend(
            handles=size_handles,
            loc="upper center",
            bbox_to_anchor=(0.84, 0.995),
            frameon=False,
            ncol=max(1, len(size_handles)),
            fontsize=LEGEND_SIZE,
            title="Subset Size",
            title_fontsize=LEGEND_SIZE,
        )

    fig.suptitle(
        "Purity and Local Hamming Margin vs Test Error",
        fontsize=14,
        y=1.035,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[purity_margin] wrote {args.output}")


if __name__ == "__main__":
    main()
