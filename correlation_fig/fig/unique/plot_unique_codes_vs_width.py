from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/goring/path_gen_bound/correlation_fig")
OUTPUT_DIR = ROOT / "fig" / "unique"
DEFAULT_INPUTS = [
    ROOT / "results_0804_heat_ffnn_gelu" / "correlation_results_gelu.json",
    ROOT / "results_0804_heat_res_gelu" / "correlation_results_gelu.json",
]

TITLE_SIZE = 14
LABEL_SIZE = 12
TICK_SIZE = 10


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_unique_metric(row: dict[str, Any]) -> float:
    gate_knn = row.get("gate_knn", {})
    if not isinstance(gate_knn, dict):
        return float("nan")
    feature_payload = gate_knn.get("default")
    if not isinstance(feature_payload, dict):
        return float("nan")
    last_layer_payload = feature_payload.get("last_1")
    if not isinstance(last_layer_payload, dict):
        return float("nan")
    value = last_layer_payload.get("num_unique_train_sign_codes")
    if value is None:
        return float("nan")
    return float(value)


def extract_within_class_hamming_metric(row: dict[str, Any]) -> float:
    gate_atlas = row.get("gate_atlas", {})
    if not isinstance(gate_atlas, dict):
        return float("nan")
    feature_payload = gate_atlas.get("default")
    if not isinstance(feature_payload, dict):
        return float("nan")
    last_layer_payload = feature_payload.get("last_1")
    if not isinstance(last_layer_payload, dict):
        return float("nan")
    value = last_layer_payload.get("mean_within_class_hamming")
    if value is None:
        return float("nan")
    return float(value)


def aggregate_rows(rows: list[dict[str, Any]], metric_fn: Any, metric_key: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)
    template_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        width = int(row["arch_width"])
        depth = int(row["arch_depth"])
        value = float(metric_fn(row))
        if math.isnan(value):
            continue
        key = (width, depth)
        grouped[key].append(value)
        template_by_key[key] = row

    aggregated: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda item: (item[1], item[0])):
        width, depth = key
        template = template_by_key[key]
        aggregated.append(
            {
                "family": str(template["family"]),
                "dataset": str(template["dataset"]),
                "activation": str(template["activation"]),
                "subset_size": int(template["subset_size"]),
                "arch_width": width,
                "arch_depth": depth,
                metric_key: float(np.mean(grouped[key])),
                "num_seeds": len(grouped[key]),
            }
        )
    return aggregated


def family_display_name(family: str) -> str:
    mapping = {
        "ffnn": "FFNN",
        "resnet18": "ResNet18",
        "resnet18_scaled": "ResNet18-Scaled",
        "vit": "ViT",
    }
    return mapping.get(family, family)


def plot_run(
    input_path: Path,
    *,
    metric_fn: Any,
    metric_key: str,
    y_label: str,
    title_metric: str,
    output_suffix: str,
    yscale: str,
) -> Path:
    payload = load_payload(input_path)
    rows = payload.get("results", [])
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No results found in {input_path}")

    aggregated = aggregate_rows(rows, metric_fn=metric_fn, metric_key=metric_key)
    if not aggregated:
        raise ValueError(f"No metric rows found in {input_path} for '{metric_key}'")

    family = str(aggregated[0]["family"])
    dataset = str(aggregated[0]["dataset"])
    activation = str(aggregated[0]["activation"])
    subset_size = int(aggregated[0]["subset_size"])

    widths = np.asarray([int(row["arch_width"]) for row in aggregated], dtype=np.float64)
    depths = np.asarray([int(row["arch_depth"]) for row in aggregated], dtype=np.float64)
    metric_values = np.asarray([float(row[metric_key]) for row in aggregated], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    scatter = ax.scatter(
        widths,
        metric_values,
        c=depths,
        cmap="viridis",
        s=90,
        alpha=0.9,
        edgecolors="black",
        linewidths=0.45,
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale(yscale)
    ax.set_xlabel("Width", fontsize=LABEL_SIZE)
    ax.set_ylabel(y_label, fontsize=LABEL_SIZE)
    ax.set_title(
        f"{family_display_name(family)} | {dataset} | {activation} | {title_metric} | subset={subset_size:,}",
        fontsize=TITLE_SIZE,
    )
    ax.grid(True, which="major", alpha=0.25)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)

    xticks = sorted({int(value) for value in widths.tolist()})
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(value) for value in xticks])

    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("Depth", fontsize=LABEL_SIZE)
    depth_ticks = sorted({int(value) for value in depths.tolist()})
    colorbar.set_ticks(depth_ticks)
    colorbar.ax.tick_params(labelsize=TICK_SIZE)

    output_stem = f"{family}_{activation}_{output_suffix}_vs_width_by_depth"
    output_path = OUTPUT_DIR / f"{output_stem}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_specs = [
        {
            "metric_fn": extract_unique_metric,
            "metric_key": "num_unique_train_sign_codes",
            "y_label": "Unique Train Last-Layer Sign Codes",
            "title_metric": "Unique Codes",
            "output_suffix": "unique_codes",
            "yscale": "log",
        },
        {
            "metric_fn": extract_within_class_hamming_metric,
            "metric_key": "mean_within_class_hamming",
            "y_label": "Mean Within-Class Hamming Distance",
            "title_metric": "Within-Class Hamming",
            "output_suffix": "within_class_hamming",
            "yscale": "linear",
        },
    ]
    for input_path in DEFAULT_INPUTS:
        for spec in metric_specs:
            output_path = plot_run(input_path, **spec)
            print(f"[unique_codes] wrote {output_path}")


if __name__ == "__main__":
    main()
