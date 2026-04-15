from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_SUMMARY = ROOT / "ffnn_nn_summary.json"


def load_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"src", "ds", "act", "mc", "m", "k", "v"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Summary file missing keys: {sorted(missing)}")
    return payload


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return float("nan")
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return float("nan")
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return cov / math.sqrt(var_x * var_y)


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j - 1) / 2.0 + 1.0
        for k in range(i, j):
            out[ordered[k][0]] = avg_rank
        i = j
    return out


def spearman(xs: list[float], ys: list[float]) -> float:
    return pearson(ranks(xs), ranks(ys))


def fmt(value: float) -> str:
    return "" if not math.isfinite(value) else f"{value:.12g}"


def default_output_dir(source: str, dataset: str, activation: str) -> Path:
    source_slug = source.replace("/", "_").replace(".", "_")
    return ROOT / "ffnn_nn_summary_heatmaps" / source_slug / dataset / activation


def main() -> None:
    parser = argparse.ArgumentParser(description="Export per-metric correlations for one FFNN summary slice.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--target-metric", default="test_error")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    summary = load_summary(args.summary)
    cols = {name: idx for idx, name in enumerate(summary["mc"])}
    metric_names = list(summary["k"])
    if args.target_metric not in metric_names:
        raise ValueError(f"Unknown target metric: {args.target_metric}")

    selected_model_ids: set[int] = set()
    model_meta: dict[int, dict[str, int]] = {}
    for model_id, row in enumerate(summary["m"]):
        source = summary["src"][row[cols["src"]]]
        dataset = summary["ds"][row[cols["dataset"]]]
        activation = summary["act"][row[cols["activation"]]]
        if (source, dataset, activation) != (args.source, args.dataset, args.activation):
            continue
        selected_model_ids.add(model_id)
        model_meta[model_id] = {
            "seed": int(row[cols["seed"]]),
            "width": int(row[cols["width"]]),
            "depth": int(row[cols["depth"]]),
        }

    if not selected_model_ids:
        raise ValueError("No models matched the requested source/dataset/activation slice")

    metric_values: dict[int, dict[int, float]] = {metric_id: {} for metric_id in range(len(metric_names))}
    for model_id, metric_id, value in summary["v"]:
        if model_id in selected_model_ids:
            metric_values[int(metric_id)][int(model_id)] = float(value)

    target_metric_id = metric_names.index(args.target_metric)
    target_by_model = metric_values[target_metric_id]

    rows: list[dict[str, str | int]] = []
    for metric_id, metric_name in enumerate(metric_names):
        values_by_model = metric_values.get(metric_id, {})
        shared_models = sorted(set(target_by_model) & set(values_by_model))
        xs = [values_by_model[model_id] for model_id in shared_models]
        ys = [target_by_model[model_id] for model_id in shared_models]
        unique_values = {round(value, 12) for value in xs if math.isfinite(value)}
        pearson_r = pearson(xs, ys)
        spearman_r = spearman(xs, ys)
        mean_value = float(sum(xs) / len(xs)) if xs else float("nan")
        std_value = (
            float(math.sqrt(sum((x - mean_value) ** 2 for x in xs) / len(xs)))
            if xs and math.isfinite(mean_value)
            else float("nan")
        )
        rows.append(
            {
                "source": args.source,
                "dataset": args.dataset,
                "activation": args.activation,
                "target_metric": args.target_metric,
                "metric_id": metric_id,
                "metric": metric_name,
                "n_shared": len(shared_models),
                "n_unique_values": len(unique_values),
                "is_constant": int(len(unique_values) <= 1),
                "mean_metric_value": fmt(mean_value),
                "std_metric_value": fmt(std_value),
                "pearson_r": fmt(pearson_r),
                "abs_pearson_r": fmt(abs(pearson_r) if math.isfinite(pearson_r) else float("nan")),
                "spearman_r": fmt(spearman_r),
                "abs_spearman_r": fmt(abs(spearman_r) if math.isfinite(spearman_r) else float("nan")),
            }
        )

    rows.sort(
        key=lambda row: (
            row["pearson_r"] == "",
            -abs(float(row["pearson_r"])) if row["pearson_r"] != "" else 0.0,
            str(row["metric"]),
        ),
    )
    for rank, row in enumerate(rows, start=1):
        row["rank_abs_pearson"] = rank

    output_path = args.output
    if output_path is None:
        output_path = default_output_dir(args.source, args.dataset, args.activation) / f"{args.target_metric}_correlations.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "rank_abs_pearson",
        "source",
        "dataset",
        "activation",
        "target_metric",
        "metric_id",
        "metric",
        "n_shared",
        "n_unique_values",
        "is_constant",
        "mean_metric_value",
        "std_metric_value",
        "pearson_r",
        "abs_pearson_r",
        "spearman_r",
        "abs_spearman_r",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
