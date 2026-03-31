from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a LaTeX table from aggregate fold-certificate results.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "fold_certificate.json",
        help="Aggregate JSON written by bound/run_bound.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "fold_certificate_table.tex",
        help="Output LaTeX table path",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Decimal places for percentage fields",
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
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def model_label(spec: dict[str, Any]) -> str:
    family = str(spec["family"]).lower()
    activation = str(spec["activation"]).lower()
    family_label = {
        "ffnn": "FFNN",
        "resnet18": "ResNet-18",
        "resnet50": "ResNet-50",
        "vit": "ViT",
    }.get(family, family)
    return f"{family_label} ({activation.capitalize()})"


def dataset_label(name: str) -> str:
    lowered = name.lower()
    if lowered == "mnist":
        return "MNIST"
    if lowered == "cifar10":
        return "CIFAR-10"
    if lowered == "cifar100":
        return "CIFAR-100"
    return name


def format_pct(value: float, decimals: int) -> str:
    return f"{100.0 * value:.{decimals}f}\\%"


def format_gap_pp(value: float, decimals: int) -> str:
    return f"{100.0 * value:.{decimals}f}"


def load_results(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(f"No completed results found in {path}")
    return results


def build_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        spec = result["spec"]
        certificate = result["certificate"]
        rows.append(
            {
                "model": model_label(spec),
                "dataset": dataset_label(str(spec["dataset"])),
                "n": int(spec["subset_size"]),
                "test_error": float(certificate["full_test_error"]),
                "bound": float(certificate["best_bound"]),
                "gap": float(certificate["best_bound"]) - float(certificate["full_test_error"]),
                "best_k": int(certificate["best_k"]),
                "best_j": int(certificate["best_j"]),
                "B_q1": float(certificate["B_q1"]),
                "B_q2": float(certificate["B_q2"]),
                "B_q3": float(certificate["B_q3"]),
            }
        )

    dataset_order = {"MNIST": 0, "CIFAR-10": 1, "CIFAR-100": 2}
    model_order = {"FFNN": 0, "ResNet-18": 1, "ResNet-50": 2, "ViT": 3}

    def sort_key(row: dict[str, Any]) -> tuple[int, int, str]:
        family_name = str(row["model"]).split(" (", 1)[0]
        return (
            model_order.get(family_name, 999),
            dataset_order.get(str(row["dataset"]), 999),
            str(row["model"]),
        )

    rows.sort(key=sort_key)
    return rows


def render_table(rows: list[dict[str, Any]], decimals: int) -> str:
    lines = [
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Model & Dataset & n & Test err & Bound & Gap & best $k$ & best $j$ & $B_{q1}$ & $B_{q2}$ & $B_{q3}$ \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    latex_escape(str(row["model"])),
                    latex_escape(str(row["dataset"])),
                    str(row["n"]),
                    format_pct(float(row["test_error"]), decimals),
                    format_pct(float(row["bound"]), decimals),
                    format_gap_pp(float(row["gap"]), decimals),
                    str(row["best_k"]),
                    str(row["best_j"]),
                    format_pct(float(row["B_q1"]), decimals),
                    format_pct(float(row["B_q2"]), decimals),
                    format_pct(float(row["B_q3"]), decimals),
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    rows = build_rows(load_results(args.input))
    table = render_table(rows, args.decimals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table, encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
