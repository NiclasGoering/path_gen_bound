from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from slim_plotter import apply, color


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = ROOT / "bound" / "results" / "resnet18_cifar10_n_sweep" / "fold_certificate" / "runs"
DEFAULT_OUTPUT = ROOT / "bound" / "results" / "resnet18_cifar10_n_sweep" / "test_error_vs_bound.pdf"
BOUND_COLOR = color("red")
TEST_ERROR_COLOR = color("blue")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _extract_run_record(payload: dict[str, Any], source: Path) -> dict[str, Any]:
    spec = payload.get("spec")
    certificate = payload.get("certificate")
    full_model = payload.get("full_model")
    if not isinstance(spec, dict) or not isinstance(certificate, dict):
        raise ValueError(f"{source} is not a per-run fold output with spec/certificate fields")
    if not isinstance(full_model, dict) or "train_acc" not in full_model:
        raise ValueError(f"{source} is missing full_model.train_acc")

    required = [
        "family",
        "dataset",
        "activation",
        "subset_size",
        "seed",
    ]
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError(f"{source} is missing spec fields: {', '.join(missing)}")

    return {
        "family": str(spec["family"]).lower(),
        "dataset": str(spec["dataset"]).lower(),
        "activation": str(spec["activation"]).lower(),
        "subset_size": int(spec["subset_size"]),
        "seed": int(spec["seed"]),
        "train_error": 1.0 - float(full_model["train_acc"]),
        "test_error": float(certificate["full_test_error"]),
        "bound": float(certificate["best_bound"]),
        "q1": float(certificate["B_q1"]),
        "q2": float(certificate["B_q2"]),
        "q3": float(certificate["B_q3"]),
    }


def load_run_records(input_path: Path) -> list[dict[str, Any]]:
    if input_path.is_dir():
        json_paths = sorted(input_path.glob("*.json"))
        if not json_paths:
            raise FileNotFoundError(f"No JSON files found in {input_path}")
        records: list[dict[str, Any]] = []
        skipped = 0
        for path in json_paths:
            try:
                records.append(_extract_run_record(_load_json(path), path))
            except ValueError:
                skipped += 1
        if not records:
            raise ValueError(f"No compatible per-run fold outputs found in {input_path}")
        if skipped:
            print(f"[plot] skipped {skipped} incompatible JSON files in {input_path}")
        return records

    payload = _load_json(input_path)
    if "spec" in payload and "certificate" in payload:
        return [_extract_run_record(payload, input_path)]

    if "results" in payload:
        results = payload["results"]
        if not isinstance(results, list):
            raise ValueError(f"{input_path} has a non-list 'results' field")
        records: list[dict[str, Any]] = []
        for index, item in enumerate(results):
            if not isinstance(item, dict):
                raise ValueError(f"{input_path} results[{index}] is not a JSON object")
            records.append(_extract_run_record(item, input_path))
        if not records:
            raise ValueError(f"{input_path} contains no per-run records in 'results'")
        return records

    raise ValueError(f"Unsupported input format for {input_path}")


def summarize_records(
    records: list[dict[str, Any]],
    family: str,
    dataset: str,
    activation: str,
) -> dict[str, np.ndarray]:
    grouped: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"train_error": [], "test_error": [], "bound": [], "q1": [], "q2": [], "q3": []}
    )

    for record in records:
        if record["family"] != family or record["dataset"] != dataset or record["activation"] != activation:
            continue
        bucket = grouped[int(record["subset_size"])]
        bucket["train_error"].append(float(record["train_error"]))
        bucket["test_error"].append(float(record["test_error"]))
        bucket["bound"].append(float(record["bound"]))
        bucket["q1"].append(float(record["q1"]))
        bucket["q2"].append(float(record["q2"]))
        bucket["q3"].append(float(record["q3"]))

    if not grouped:
        raise ValueError(
            "No matching records found for "
            f"family={family}, dataset={dataset}, activation={activation}"
        )

    subset_sizes = np.array(sorted(grouped), dtype=float)
    means = {
        name: np.array([np.mean(grouped[int(n)][name]) for n in subset_sizes], dtype=float)
        for name in ["train_error", "test_error", "bound", "q1", "q2", "q3"]
    }
    mins = {
        f"{name}_min": np.array([np.min(grouped[int(n)][name]) for n in subset_sizes], dtype=float)
        for name in ["train_error", "test_error", "bound"]
    }
    maxs = {
        f"{name}_max": np.array([np.max(grouped[int(n)][name]) for n in subset_sizes], dtype=float)
        for name in ["train_error", "test_error", "bound"]
    }
    seed_counts = np.array([len(grouped[int(n)]["test_error"]) for n in subset_sizes], dtype=int)

    return {
        "subset_sizes": subset_sizes,
        "seed_counts": seed_counts,
        **means,
        **mins,
        **maxs,
    }


def make_plot(summary: dict[str, np.ndarray], output_path: Path, title: str | None) -> None:
    apply(theme="light", serif=True)
    fig, ax = plt.subplots(figsize=(5.8, 3.04))

    subset_sizes = summary["subset_sizes"]
    x = np.arange(len(subset_sizes), dtype=float)
    grayscale_specs = [
        ("q1", "Q1", "0.30"),
        ("q2", "Q2", "0.55"),
        ("q3", "Q3", "0.78"),
    ]
    q_bar_scale = 2.0 / 3.0
    bar_width = 0.18
    offsets = [-bar_width, 0.0, bar_width]
    for (key, label, shade), offset in zip(grayscale_specs, offsets, strict=True):
        ax.bar(
            x + offset,
            q_bar_scale * summary[key],
            width=bar_width,
            color=shade,
            alpha=0.75,
            edgecolor="black",
            linewidth=0.8,
            zorder=1,
            label=label,
            align="center",
        )

    ax.fill_between(
        x,
        summary["test_error"],
        summary["bound"],
        color="#F3E6A1",
        alpha=0.45,
        zorder=1.5,
        linewidth=0.0,
    )
    ax.fill_between(
        x,
        summary["bound_min"],
        summary["bound_max"],
        color=BOUND_COLOR,
        alpha=0.28,
        zorder=2,
        linewidth=0.0,
    )
    ax.fill_between(
        x,
        summary["test_error_min"],
        summary["test_error_max"],
        color=TEST_ERROR_COLOR,
        alpha=0.28,
        zorder=2,
        linewidth=0.0,
    )

    ax.plot(
        x,
        summary["train_error"],
        color="#C9A227",
        marker="o",
        linewidth=1.8,
        markersize=3.6,
        zorder=3,
        label="Train error",
    )
    ax.plot(
        x,
        summary["bound"],
        color=BOUND_COLOR,
        marker="o",
        linewidth=2.2,
        markersize=4.0,
        zorder=3,
        label="Bound",
    )
    ax.plot(
        x,
        summary["test_error"],
        color=TEST_ERROR_COLOR,
        marker="o",
        linewidth=2.2,
        markersize=4.0,
        zorder=4,
        label="Test error",
    )

    gap_pp = 100.0 * (summary["bound"] - summary["test_error"])
    for xi, test_err, bound, gap in zip(x, summary["test_error"], summary["bound"], gap_pp, strict=True):
        ax.annotate(
            "",
            xy=(xi, bound),
            xytext=(xi, test_err),
            arrowprops={
                "arrowstyle": "<->",
                "color": "black",
                "linewidth": 0.9,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
                "alpha": 0.85,
            },
            zorder=5,
        )
        ax.text(
            xi + 0.06,
            0.5 * (bound + test_err),
            f"{gap:.1f} pp",
            fontsize=8,
            color="black",
            va="center",
            ha="left",
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v):d}" for v in subset_sizes], rotation=0)
    ax.set_xlabel("Train set size n")
    ax.set_ylabel("Error / bound")
    if title:
        ax.set_title(title, pad=6)
    ax.grid(True, which="major", linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="best", ncol=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot mean test error and mean bound versus train set size, with Q1/Q2/Q3 "
            "decomposition terms shown as grayscale background curves."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Directory of per-run JSON files, a single per-run JSON, or an aggregate JSON.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--family", type=str, default="resnet18")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--activation", type=str, default="relu")
    parser.add_argument("--title", type=str, default="ResNet18 on CIFAR-10")
    args = parser.parse_args()

    records = load_run_records(args.input)
    summary = summarize_records(
        records=records,
        family=args.family.strip().lower(),
        dataset=args.dataset.strip().lower(),
        activation=args.activation.strip().lower(),
    )
    make_plot(summary=summary, output_path=args.output, title=args.title)
    print(f"[plot] wrote {args.output}")


if __name__ == "__main__":
    main()
