#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "ffnn_nn_summary.json"

EXCLUDE_METRICS = {
    "arch_depth",
    "arch_width",
    "batch_size_scale",
    "knn_k",
    "learning_rate",
    "learning_rate_scale",
    "seed",
    "subset_size",
}


def numeric_leaves(obj: Any, prefix: str = ""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            yield from numeric_leaves(value, next_prefix)
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield prefix, float(obj)


def is_valid_value(value: float) -> bool:
    return math.isfinite(value)


def rel_source(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def row_width(row: dict[str, Any]) -> int | None:
    width = row.get("arch_width")
    if width is not None:
        return int(width)
    hyper = row.get("hyperparameters", {})
    width = hyper.get("ffnn_hidden_dim")
    return None if width is None else int(width)


def row_depth(row: dict[str, Any]) -> int | None:
    depth = row.get("arch_depth")
    if depth is not None:
        return int(depth)
    hyper = row.get("hyperparameters", {})
    depth = hyper.get("ffnn_depth")
    return None if depth is None else int(depth)


def build_summary() -> dict[str, Any]:
    result_files = sorted(ROOT.glob("results*/correlation_results*.json"))

    src_vocab: list[str] = []
    src_to_idx: dict[str, int] = {}
    dataset_vocab: list[str] = []
    dataset_to_idx: dict[str, int] = {}
    activation_vocab: list[str] = []
    activation_to_idx: dict[str, int] = {}
    metric_vocab: list[str] = []
    metric_to_idx: dict[str, int] = {}
    model_rows: list[list[int]] = []
    model_to_idx: dict[tuple[int, int, int, int, int, int], int] = {}
    values: list[list[float]] = []

    def vocab_index(vocab: list[str], mapping: dict[str, int], value: str) -> int:
        idx = mapping.get(value)
        if idx is not None:
            return idx
        idx = len(vocab)
        vocab.append(value)
        mapping[value] = idx
        return idx

    def model_index(model_key: tuple[int, int, int, int, int, int]) -> int:
        idx = model_to_idx.get(model_key)
        if idx is not None:
            return idx
        idx = len(model_rows)
        model_to_idx[model_key] = idx
        model_rows.append(list(model_key))
        return idx

    for path in result_files:
        payload = json.loads(path.read_text())
        for row in payload.get("results", []):
            if row.get("family") != "ffnn":
                continue

            width = row_width(row)
            depth = row_depth(row)
            seed = row.get("seed")
            dataset = row.get("dataset")
            activation = row.get("activation")
            if None in (width, depth, seed, dataset, activation):
                continue

            src_idx = vocab_index(src_vocab, src_to_idx, rel_source(path))
            dataset_idx = vocab_index(dataset_vocab, dataset_to_idx, str(dataset))
            activation_idx = vocab_index(activation_vocab, activation_to_idx, str(activation))
            model_idx = model_index((src_idx, dataset_idx, activation_idx, int(seed), int(width), int(depth)))

            for metric_name, metric_value in numeric_leaves(row):
                if metric_name.startswith("hyperparameters."):
                    continue
                if metric_name in EXCLUDE_METRICS:
                    continue
                if not is_valid_value(metric_value):
                    continue
                metric_idx = metric_to_idx.get(metric_name)
                if metric_idx is None:
                    metric_idx = len(metric_vocab)
                    metric_vocab.append(metric_name)
                    metric_to_idx[metric_name] = metric_idx
                values.append([model_idx, metric_idx, metric_value])

    return {
        "class": "ffnn",
        "src": src_vocab,
        "ds": dataset_vocab,
        "act": activation_vocab,
        "mc": ["src", "dataset", "activation", "seed", "width", "depth"],
        "m": model_rows,
        "k": metric_vocab,
        "v": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact FFNN metric summary for NN ingestion.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summary = build_summary()
    args.output.write_text(json.dumps(summary, separators=(",", ":")))
    print(
        f"wrote {args.output} "
        f"models={len(summary['m'])} metrics={len(summary['k'])} values={len(summary['v'])}"
    )


if __name__ == "__main__":
    main()
