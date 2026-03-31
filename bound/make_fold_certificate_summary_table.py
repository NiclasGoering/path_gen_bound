from __future__ import annotations

import argparse
import ast
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a LaTeX summary table from fold certificate run JSONs."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/bound2.yaml"),
        help="YAML config used for the fold certificate sweep.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory containing per-run JSON files. Defaults to <output_json parent>/runs from the YAML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/bound/results/bound_results_fold/fold_certificate_summary_table.tex"),
        help="Where to write the LaTeX table.",
    )
    parser.add_argument(
        "--label",
        default="tab:fold_certificate_summary",
        help="LaTeX label for the table.",
    )
    parser.add_argument(
        "--caption",
        default=(
            "Fold certificate summary. Each entry reports mean $\\pm$ standard deviation "
            "across seeds in percentage points."
        ),
        help="LaTeX caption for the table.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=1,
        help="Number of decimals for percentage values.",
    )
    parser.add_argument(
        "--include-table-env",
        action="store_true",
        help="Wrap the tabular in a full table environment.",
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


def load_config(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    keys_of_interest = {"output_json", "families", "datasets", "activations"}

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            if key not in keys_of_interest:
                continue

            value = value.strip()
            if not value:
                continue

            if value.startswith("[") and value.endswith("]"):
                inner = value[1:-1].strip()
                if not inner:
                    data[key] = []
                else:
                    parts = [part.strip() for part in inner.split(",")]
                    parsed_parts = []
                    for part in parts:
                        if not part:
                            continue
                        try:
                            parsed_parts.append(ast.literal_eval(part))
                        except (ValueError, SyntaxError):
                            parsed_parts.append(part.strip("'\""))
                    data[key] = parsed_parts
            else:
                data[key] = value.strip("'\"")

    missing = keys_of_interest.difference(data)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Missing required keys in {path}: {missing_text}")
    return data


def resolve_runs_dir(config: dict[str, Any], config_path: Path, runs_dir: Path | None) -> Path:
    if runs_dir is not None:
        return runs_dir
    output_json = config.get("output_json")
    if not output_json:
        raise ValueError("Config is missing output_json, so --runs-dir is required.")
    output_path = (config_path.parent.parent / output_json).resolve()
    return output_path.with_suffix("") / "runs"


def family_label(family: str) -> str:
    mapping = {
        "ffnn": "FFNN",
        "resnet18": "ResNet-18",
        "resnet50": "ResNet-50",
        "vit": "ViT",
    }
    return mapping.get(family.lower(), family)


def activation_label(activation: str) -> str:
    mapping = {
        "relu": "ReLU",
        "silu": "SiLU",
        "gelu": "GELU",
        "tanh": "Tanh",
    }
    return mapping.get(activation.lower(), activation)


def dataset_label(dataset: str) -> str:
    mapping = {
        "mnist": "MNIST",
        "cifar10": "CIFAR-10",
        "cifar100": "CIFAR-100",
        "imagenet": "ImageNet",
        "imagenet_v2": "ImageNet-V2",
        "imagenetv2": "ImageNet-V2",
    }
    return mapping.get(dataset.lower(), dataset)


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["_path"] = str(path)
        runs.append(payload)
    if not runs:
        raise FileNotFoundError(f"No JSON runs found in {runs_dir}")
    return runs


def sample_std(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    mu = sum(values) / len(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def extract_seed_metrics(run: dict[str, Any]) -> dict[str, float] | None:
    certificate = run.get("certificate") or {}
    full_model = run.get("full_model") or {}
    bound = certificate.get("best_bound")
    if bound is None:
        return None

    full_test_error = certificate.get("full_test_error")
    if full_test_error is None:
        test_acc = full_model.get("test_acc")
        if test_acc is None:
            return None
        full_test_error = 1.0 - float(test_acc)

    err_pct = 100.0 * float(full_test_error)
    bnd_pct = 100.0 * float(bound)
    gap_pct = bnd_pct - err_pct
    return {
        "err_pct": err_pct,
        "bnd_pct": bnd_pct,
        "gap_pct": gap_pct,
    }


def aggregate_runs(
    runs: list[dict[str, Any]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seeds_by_group: dict[tuple[str, str, str], list[int]] = defaultdict(list)

    for run in runs:
        spec = run.get("spec") or {}
        family = str(spec.get("family", "")).lower()
        dataset = str(spec.get("dataset", "")).lower()
        activation = str(spec.get("activation", "")).lower()
        key = (family, activation, dataset)

        metrics = extract_seed_metrics(run)
        if metrics is None:
            continue

        for metric_name, value in metrics.items():
            grouped[key][metric_name].append(value)

        seed = spec.get("seed")
        if seed is not None:
            seeds_by_group[key].append(int(seed))

    aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, metric_lists in grouped.items():
        aggregated[key] = {
            "n": len(metric_lists["err_pct"]),
            "seeds": sorted(seeds_by_group.get(key, [])),
        }
        for metric_name, values in metric_lists.items():
            aggregated[key][metric_name] = {
                "mean": mean(values),
                "std": sample_std(values),
            }
    return aggregated


def format_stat(stat: dict[str, float] | None, decimals: int) -> str:
    if not stat:
        return "---"
    mean_value = stat.get("mean")
    std_value = stat.get("std")
    if mean_value is None or std_value is None:
        return "---"
    return f"{mean_value:.{decimals}f} $\\pm$ {std_value:.{decimals}f}"


def render_table(
    aggregated: dict[tuple[str, str, str], dict[str, Any]],
    families: list[str],
    activations: list[str],
    datasets: list[str],
    decimals: int,
    label: str,
    caption: str,
    include_table_env: bool,
) -> str:
    dataset_columns = " ".join(["ccc"] * len(datasets))
    lines: list[str] = []

    if include_table_env:
        lines.append(r"\begin{table}")
        lines.append(r"\centering")

    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{3.2pt}")
    lines.append(r"\begin{tabular}{@{}ll " + dataset_columns + r"@{}}")
    lines.append(r"\toprule")

    header_top = ["", ""]
    for dataset in datasets:
        header_top.append(rf"\multicolumn{{3}}{{c}}{{{latex_escape(dataset_label(dataset))}}}")
    lines.append(" & ".join(header_top) + r" \\")

    cmidrules = []
    start_col = 3
    for _ in datasets:
        cmidrules.append(rf"\cmidrule(lr){{{start_col}-{start_col + 2}}}")
        start_col += 3
    lines.append("".join(cmidrules))

    header_bottom = ["Model", "Seeds"]
    for _ in datasets:
        header_bottom.extend(["Err (\\%)", "Bnd (\\%)", "Gap (pp)"])
    lines.append(" & ".join(header_bottom) + r" \\")
    lines.append(r"\midrule")

    row_count = 0
    for family_index, family in enumerate(families):
        family_rows = []
        for activation in activations:
            model_name = f"{family_label(family)} ({activation_label(activation)})"
            seed_counts = [
                aggregated.get((family, activation, dataset), {}).get("n", 0)
                for dataset in datasets
            ]
            nonzero_seed_counts = [count for count in seed_counts if count > 0]
            if not nonzero_seed_counts:
                seeds_cell = "---"
            elif len(set(seed_counts)) == 1:
                seeds_cell = str(seed_counts[0])
            else:
                seeds_cell = "/".join(str(count) if count > 0 else "-" for count in seed_counts)

            fields = [latex_escape(model_name), seeds_cell]
            for dataset in datasets:
                stats = aggregated.get((family, activation, dataset), {})
                fields.append(format_stat(stats.get("err_pct"), decimals))
                fields.append(format_stat(stats.get("bnd_pct"), decimals))
                fields.append(format_stat(stats.get("gap_pct"), decimals))
            family_rows.append(" & ".join(fields) + r" \\")

        lines.extend(family_rows)
        row_count += len(family_rows)
        if family_index != len(families) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    if include_table_env:
        lines.append(rf"\caption{{{caption}}}")
        lines.append(rf"\label{{{label}}}")
        lines.append(r"\end{table}")

    if not include_table_env:
        lines.append(f"% label: {label}")
        lines.append(f"% caption: {caption}")

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    runs_dir = resolve_runs_dir(config, args.config, args.runs_dir)
    runs = load_runs(runs_dir)

    families = [str(item).lower() for item in config.get("families", [])]
    activations = [str(item).lower() for item in config.get("activations", [])]
    datasets = [str(item).lower() for item in config.get("datasets", [])]

    aggregated = aggregate_runs(runs)
    table = render_table(
        aggregated=aggregated,
        families=families,
        activations=activations,
        datasets=datasets,
        decimals=args.decimals,
        label=args.label,
        caption=args.caption,
        include_table_env=args.include_table_env,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table, encoding="utf-8")
    print(f"Wrote table to {args.output}")
    print(f"Loaded runs from {runs_dir}")


if __name__ == "__main__":
    main()
