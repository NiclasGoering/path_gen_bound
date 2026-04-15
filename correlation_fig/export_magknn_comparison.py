from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def nested_metric(payload: dict[str, object], feature_name: str, span: int, key: str) -> float:
    feature_payload = payload.get(feature_name, {})
    if not isinstance(feature_payload, dict):
        return float("nan")
    span_payload = feature_payload.get(f"last_{span}", {})
    if not isinstance(span_payload, dict):
        return float("nan")
    value = span_payload.get(key)
    return float(value) if value is not None else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sign-kNN vs magnitude-kNN comparison CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results_magknn_small/correlation_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/goring/path_gen_bound/correlation_fig/results_magknn_small/magknn_comparison.csv"),
    )
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Expected 'results' to be a list")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "family",
                "dataset",
                "activation",
                "seed",
                "arch_width",
                "arch_depth",
                "model_accuracy",
                "model_test_error",
                "sign_knn_last_1",
                "sign_knn_last_2",
                "sign_knn_last_3",
                "mag_knn_last_1",
                "mag_knn_last_2",
                "mag_knn_last_3",
            ],
        )
        writer.writeheader()
        for row in rows:
            if not isinstance(row, dict):
                continue
            sign_feature_name = "block_output_sign" if str(row.get("family")) == "vit" else "default"
            magnitude_feature_name = "block_output_magnitude" if str(row.get("family")) == "vit" else "default"
            gate_knn = row.get("gate_knn", {})
            magnitude_knn = row.get("magnitude_knn", {})
            writer.writerow(
                {
                    "family": row.get("family"),
                    "dataset": row.get("dataset"),
                    "activation": row.get("activation"),
                    "seed": row.get("seed"),
                    "arch_width": row.get("arch_width"),
                    "arch_depth": row.get("arch_depth"),
                    "model_accuracy": row.get("test_accuracy"),
                    "model_test_error": row.get("test_error"),
                    "sign_knn_last_1": nested_metric(gate_knn, sign_feature_name, 1, "accuracy"),
                    "sign_knn_last_2": nested_metric(gate_knn, sign_feature_name, 2, "accuracy"),
                    "sign_knn_last_3": nested_metric(gate_knn, sign_feature_name, 3, "accuracy"),
                    "mag_knn_last_1": nested_metric(magnitude_knn, magnitude_feature_name, 1, "accuracy"),
                    "mag_knn_last_2": nested_metric(magnitude_knn, magnitude_feature_name, 2, "accuracy"),
                    "mag_knn_last_3": nested_metric(magnitude_knn, magnitude_feature_name, 3, "accuracy"),
                }
            )


if __name__ == "__main__":
    main()
