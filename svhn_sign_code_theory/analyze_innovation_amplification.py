from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
OUTPUT_PATH = RESULTS_DIR / "innovation_amplification_analysis.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def local_gains_from_cumulative(cumulative: list[float]) -> list[float]:
    if not cumulative:
        return []
    gains: list[float] = []
    for idx in range(len(cumulative) - 1):
        denom = float(cumulative[idx + 1])
        numer = float(cumulative[idx])
        gains.append(float(numer / denom) if abs(denom) > 1.0e-12 else 0.0)
    gains.append(1.0)
    return gains


def summarize_config(key: str, exp3_record: dict[str, Any], exp4_record: dict[str, Any]) -> dict[str, Any] | None:
    cvm = [float(value) for value in exp3_record.get("per_layer_cvm", [])]
    cumulative = [float(value) for value in exp4_record.get("per_layer_jacobian_norms", [])]
    if not cvm or not cumulative or len(cvm) != len(cumulative):
        return None

    cv2 = [float(value * value) for value in cvm]
    local_gains = local_gains_from_cumulative(cumulative)

    # This is not the exact innovation decomposition from the derivation because the
    # layerwise mean magnitudes are not stored in the experiment JSONs. It is a
    # measurable proxy: local residual size times downstream squared amplification.
    amplified_proxy = [float((cumulative[idx] ** 2) * cv2[idx]) for idx in range(len(cvm))]
    total_proxy = float(sum(amplified_proxy))
    proxy_share = [float(value / total_proxy) if total_proxy > 0 else 0.0 for value in amplified_proxy]

    dominant_idx = int(np.argmax(amplified_proxy))
    top_order = np.argsort(np.asarray(amplified_proxy))[::-1]
    top_layers = [
        {
            "layer": int(layer_idx + 1),
            "proxy_score": float(amplified_proxy[layer_idx]),
            "proxy_share": float(proxy_share[layer_idx]),
            "A_to_L": float(cumulative[layer_idx]),
            "cv_m": float(cvm[layer_idx]),
        }
        for layer_idx in top_order[: min(3, len(top_order))]
    ]

    return {
        "depth": int(exp3_record["depth"]),
        "width": int(exp3_record["width"]),
        "model_acc": float(exp3_record["model_acc"]),
        "last_layer_cvm": float(exp3_record["last_layer_cvm"]),
        "last_layer_cvm_sq": float(exp3_record["last_layer_cvm"] ** 2),
        "per_layer_cvm": cvm,
        "per_layer_cvm_sq": cv2,
        "A_to_L": cumulative,
        "local_lambda": local_gains,
        "amplified_residual_proxy": amplified_proxy,
        "amplified_residual_proxy_share": proxy_share,
        "dominant_layer_by_proxy": int(dominant_idx + 1),
        "top_layers_by_proxy": top_layers,
        "notes": {
            "A_to_L_definition": "cumulative route Jacobian norm from layer l to the last hidden layer",
            "local_lambda_definition": "local gain inferred from cumulative gains via A_l/A_{l+1}",
            "proxy_definition": "A_{l->L}^2 * CV_l^2; this is a measurable dominance proxy, not the exact A^2 * delta_l^2 term",
            "limitation": "exact innovation variances delta_l^2 require layerwise mean magnitudes, which are not stored in the current result JSONs",
        },
    }


def main() -> None:
    exp3 = load_json(RESULTS_DIR / "exp3_cvm.json")
    exp4 = load_json(RESULTS_DIR / "exp4_tightness.json")

    per_config: dict[str, Any] = {}
    for key, exp3_record in exp3.items():
        if key == "meta" or key not in exp4:
            continue
        record = summarize_config(key, exp3_record, exp4[key])
        if record is not None:
            per_config[key] = record

    ranked = sorted(
        (
            {
                "config": key,
                "depth": record["depth"],
                "width": record["width"],
                "model_acc": record["model_acc"],
                "dominant_layer_by_proxy": record["dominant_layer_by_proxy"],
                "dominant_share": record["amplified_residual_proxy_share"][record["dominant_layer_by_proxy"] - 1],
                "top_layers_by_proxy": record["top_layers_by_proxy"],
            }
            for key, record in per_config.items()
        ),
        key=lambda item: (item["depth"], item["width"]),
    )

    output = {
        "meta": {
            "source_files": ["exp3_cvm.json", "exp4_tightness.json"],
            "num_configs_with_profiles": len(per_config),
            "excluded_reason": "width-2048 configs have no stored per-layer Jacobian profile; collapsed configs are still included if a profile exists",
        },
        "configs": per_config,
        "summary": ranked,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)

    print(f"[innovation] wrote {OUTPUT_PATH}")
    for item in ranked:
        layers = ", ".join(
            f"L{entry['layer']} ({entry['proxy_share']:.2%})"
            for entry in item["top_layers_by_proxy"]
        )
        print(
            f"[innovation] {item['config']}: dominant={item['dominant_layer_by_proxy']} "
            f"share={item['dominant_share']:.2%} top={layers}"
        )


if __name__ == "__main__":
    main()
