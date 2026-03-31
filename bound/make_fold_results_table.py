from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate fold-bound run JSONs into a LaTeX table."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/results/bound_results_fold_tuned4/runs"),
        help="Directory containing per-run JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bound/results/bound_results_fold/fold_results_table.tex"),
        help="Where to write the LaTeX table.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Number of decimals for floating-point columns.",
    )
    parser.add_argument(
        "--include-seed-count",
        action="store_true",
        help="Include the number of seeds contributing to each mean.",
    )
    return parser.parse_args()


def latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def format_float(value: float | None, decimals: int) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.{decimals}f}"


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def architecture_label(payload: dict[str, Any]) -> str:
    family = str(payload["family"]).lower()
    if family == "ffnn":
        return "FFNN"

    if family == "resnet18":
        return "ResNet-18"

    if family == "resnet50":
        return "ResNet-50"

    if family == "vit":
        return "ViT"

    return family.upper()


def load_runs(input_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(input_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["_path"] = str(path)
        runs.append(payload)
    if not runs:
        raise FileNotFoundError(f"No JSON runs found in {input_dir}")
    return runs


def build_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        key = (
            architecture_label(run),
            str(run["dataset"]).lower(),
            int(run["subset_size"]),
            str(run["activation"]).lower(),
        )
        grouped[key].append(run)

    rows: list[dict[str, Any]] = []
    for key, items in grouped.items():
        architecture, dataset, subset_size, activation = key
        full_network_test_errors = [
            1.0 - float(item["mean_complement_test_acc"])
            for item in items
            if item.get("mean_complement_test_acc") is not None
        ]
        folded_network_test_errors = [
            float(item["mean_fold_network_test_error"])
            for item in items
            if item.get("mean_fold_network_test_error") is not None
        ]
        gate_fold_bounds = [
            float(item["representations"]["gate"]["best_network_kl_bound"])
            for item in items
            if item.get("representations", {}).get("gate", {}).get("best_network_kl_bound") is not None
        ]
        l2_fold_bounds = [
            float(item["representations"]["activation_l2"]["best_network_kl_bound"])
            for item in items
            if item.get("representations", {}).get("activation_l2", {}).get("best_network_kl_bound") is not None
        ]
        seeds = sorted(
            int(item["seed"])
            for item in items
            if item.get("seed") is not None
        )
        mean_full_network_test_error = mean(full_network_test_errors)
        mean_gate_fold_bound = mean(gate_fold_bounds)
        rows.append(
            {
                "model": f"{architecture} ({activation})",
                "dataset": dataset,
                "subset_size": subset_size,
                "seed_count": len(seeds),
                "seeds": seeds,
                "mean_full_network_test_error": mean_full_network_test_error,
                "mean_folded_network_test_error": mean(folded_network_test_errors),
                "mean_gate_fold_bound": mean_gate_fold_bound,
                "mean_l2_fold_bound": mean(l2_fold_bounds),
                "mean_full_test_vs_gate_bound_gap": (
                    None
                    if mean_full_network_test_error is None or mean_gate_fold_bound is None
                    else mean_gate_fold_bound - mean_full_network_test_error
                ),
            }
        )

    dataset_order = {"mnist": 0, "cifar10": 1, "cifar100": 2}
    model_order = {"FFNN": 0, "ResNet-18": 1, "ResNet-50": 2, "ViT": 3}

    def sort_key(row: dict[str, Any]) -> tuple[int, int, str, int]:
        model_name = str(row["model"]).split(" (", 1)[0]
        dataset_name = str(row["dataset"]).lower()
        return (
            model_order.get(model_name, 999),
            dataset_order.get(dataset_name, 999),
            dataset_name,
            int(row["subset_size"]),
        )

    rows.sort(key=sort_key)
    return rows


def render_latex(rows: list[dict[str, Any]], decimals: int, include_seed_count: bool) -> str:
    columns = [
        "Model",
        "Dataset",
        "Dataset Size",
    ]
    align = ["l", "l", "r"]
    if include_seed_count:
        columns.append("Seeds")
        align.append("r")
    columns.extend(
        [
            "Full Test Error",
            "Folded Net Error",
            "Fold Bound (Gates)",
            "Fold Bound (L2)",
            "Full Test vs Fold Bound Gap",
        ]
    )
    align.extend(["r", "r", "r", "r", "r"])

    lines = []
    lines.append(r"\begin{tabular}{" + "".join(align) + "}")
    lines.append(r"\toprule")
    lines.append(" & ".join(columns) + r" \\")
    lines.append(r"\midrule")

    for row in rows:
        fields = [
            latex_escape(str(row["model"])),
            latex_escape(str(row["dataset"])),
            str(int(row["subset_size"])),
        ]
        if include_seed_count:
            fields.append(str(int(row["seed_count"])))
        fields.extend(
            [
                format_float(row["mean_full_network_test_error"], decimals),
                format_float(row["mean_folded_network_test_error"], decimals),
                format_float(row["mean_gate_fold_bound"], decimals),
                format_float(row["mean_l2_fold_bound"], decimals),
                format_float(row["mean_full_test_vs_gate_bound_gap"], decimals),
            ]
        )
        lines.append(" & ".join(fields) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    runs = load_runs(args.input_dir)
    rows = build_rows(runs)
    table = render_latex(rows, decimals=args.decimals, include_seed_count=args.include_seed_count)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table, encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
