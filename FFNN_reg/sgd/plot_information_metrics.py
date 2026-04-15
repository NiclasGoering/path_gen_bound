from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from plot_loss_decomposition import (
    build_series_for_metric,
    is_finite_number,
    is_numeric_scalar,
    load_epoch_records,
    plot_array_metric,
    plot_metric,
    sanitize_filename,
    write_manifest,
)


DEFAULT_RESULTS_PARENT = Path(__file__).resolve().parent / "results"
DEFAULT_OUTPUT_SUBDIR = "plots_information"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot all epoch-level kNN information metrics versus epoch."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=None,
        help="Directory containing one subdirectory per activation with epoch_records.json.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Optional output directory. Defaults to <results_dir>/plots_information.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Figure DPI.",
    )
    return parser.parse_args()


def discover_results_dir() -> Path:
    if not DEFAULT_RESULTS_PARENT.exists():
        raise FileNotFoundError(
            f"Results parent directory does not exist: {DEFAULT_RESULTS_PARENT}"
        )

    candidates = sorted(path for path in DEFAULT_RESULTS_PARENT.iterdir() if path.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"No result directories found under {DEFAULT_RESULTS_PARENT}"
        )
    if len(candidates) == 1:
        return candidates[0]

    svhn_candidates = [path for path in candidates if path.name.startswith("svhn_loss_decomposition")]
    if len(svhn_candidates) == 1:
        return svhn_candidates[0]
    if svhn_candidates:
        return sorted(svhn_candidates)[-1]
    return candidates[-1]


def information_metric_sort_key(name: str) -> tuple[int, int, int, str]:
    representation_rank = 3
    if "_full_" in name:
        representation_rank = 0
    elif "_sign_" in name:
        representation_rank = 1
    elif "_magnitude_" in name:
        representation_rank = 2

    scope_rank = 0
    if "_last_layer_" in name:
        scope_rank = 1
    elif "_per_layer_" in name:
        scope_rank = 2

    statistic_rank = 3
    if name.endswith("_acc"):
        statistic_rank = 0
    elif name.endswith("_cond_entropy_bits"):
        statistic_rank = 1
    elif name.endswith("_mi_bits"):
        statistic_rank = 2

    return (representation_rank, scope_rank, statistic_rank, name)


def collect_information_metrics(
    epoch_records: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], list[str]]:
    scalar_metrics: set[str] = set()
    array_metrics: set[str] = set()
    for records in epoch_records.values():
        for record in records:
            for key, value in record.items():
                if not key.startswith("knn_"):
                    continue
                if isinstance(value, list):
                    if value and all(is_numeric_scalar(item) and is_finite_number(item) for item in value):
                        array_metrics.add(key)
                    continue
                if is_numeric_scalar(value) or value is None:
                    scalar_metrics.add(key)
    return (
        sorted(scalar_metrics, key=information_metric_sort_key),
        sorted(array_metrics, key=information_metric_sort_key),
    )


def build_epoch_array_records(
    epoch_records: dict[str, list[dict[str, Any]]],
    metrics: list[str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    records_by_activation: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for activation, records in epoch_records.items():
        metric_map: dict[str, list[dict[str, Any]]] = {}
        for metric in metrics:
            rows: list[dict[str, Any]] = []
            for record in records:
                value = record.get(metric)
                if not isinstance(value, list):
                    continue
                if not value:
                    continue
                if not all(is_numeric_scalar(item) and is_finite_number(item) for item in value):
                    continue
                row: dict[str, Any] = {"epoch": int(record["epoch"])}
                for layer_idx, item in enumerate(value, start=1):
                    row[f"layer_{layer_idx}"] = float(item)
                rows.append(row)
            if rows:
                metric_map[metric] = rows
        if metric_map:
            records_by_activation[activation] = metric_map
    return records_by_activation


def main() -> None:
    args = parse_args()
    results_dir = (
        Path(args.results_dir).resolve()
        if args.results_dir is not None
        else discover_results_dir()
    )
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")
    out_dir = Path(args.outdir).resolve() if args.outdir is not None else results_dir / DEFAULT_OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    epoch_records = load_epoch_records(results_dir)
    scalar_metrics, array_metrics = collect_information_metrics(epoch_records)
    epoch_array_records = build_epoch_array_records(epoch_records, array_metrics)

    manifest: dict[str, Any] = {
        "results_dir": str(results_dir),
        "out_dir": str(out_dir),
        "scalar_metrics": [],
        "per_layer_metrics": [],
    }

    for metric in scalar_metrics:
        series_by_activation = build_series_for_metric(epoch_records, metric)
        if not series_by_activation:
            continue
        out_path = out_dir / "scalars" / (sanitize_filename(metric) + ".png")
        plot_metric(
            metric=metric,
            series_by_activation=series_by_activation,
            out_path=out_path,
            title_prefix="Epoch Information Metrics",
            dpi=args.dpi,
        )
        manifest["scalar_metrics"].append({"metric": metric, "path": str(out_path)})

    for metric in array_metrics:
        out_path = out_dir / "per_layer" / (sanitize_filename(metric) + ".png")
        plot_array_metric(
            metric=metric,
            records_by_activation=epoch_array_records,
            out_path=out_path,
            title_prefix="Epoch Information Metrics",
            dpi=args.dpi,
        )
        manifest["per_layer_metrics"].append({"metric": metric, "path": str(out_path)})

    write_manifest(out_dir / "plot_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
