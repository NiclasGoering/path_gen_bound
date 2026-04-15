from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEPTHS,
    PLOTS_DIR,
    RESULTS_DIR,
    WIDTHS,
    compute_r2,
    config_key,
    configure_plotting,
    correlation_pair,
    ensure_dirs,
    load_json,
    save_json,
    to_grid,
)


TRAINING_PATH = RESULTS_DIR / "training_results.json"
EXP1_PATH = RESULTS_DIR / "exp1_decoders.json"
EXP2_PATH = RESULTS_DIR / "exp2_evidence.json"
EXP3_PATH = RESULTS_DIR / "exp3_cvm.json"
EXP4_PATH = RESULTS_DIR / "exp4_tightness.json"
EXP5_PATH = RESULTS_DIR / "exp5_flatness.json"
SUMMARY_TXT = RESULTS_DIR / "master_summary.txt"


def build_table_line(values: list[object], widths: list[int]) -> str:
    parts = []
    for value, width in zip(values, widths, strict=True):
        if isinstance(value, float):
            parts.append(f"{value:>{width}.4f}")
        else:
            parts.append(f"{str(value):>{width}}")
    return " ".join(parts)


def main() -> None:
    ensure_dirs()
    configure_plotting()
    training = load_json(TRAINING_PATH, default={})
    exp1 = load_json(EXP1_PATH, default={})
    exp2 = load_json(EXP2_PATH, default={})
    exp3 = load_json(EXP3_PATH, default={})
    exp4 = load_json(EXP4_PATH, default={})
    exp5 = load_json(EXP5_PATH, default={})
    ablations = load_json(RESULTS_DIR / "exp5_ablation.json", default={})

    rows = []
    for depth in DEPTHS:
        for width in WIDTHS:
            key = config_key(depth, width)
            if not all(isinstance(store.get(key), dict) for store in [training, exp1, exp2, exp3, exp4, exp5]):
                continue
            rows.append(
                {
                    "L": depth,
                    "D": width,
                    "ModelAcc": float(training[key]["best_test_acc"]),
                    "kNN": float(exp1[key]["gate_knn_full_acc"]),
                    "NB": float(exp1[key]["naive_bayes_acc"]),
                    "LogReg": float(exp1[key]["logreg_acc"]),
                    "MIkNN": float(exp1[key]["mi_weighted_knn_acc"]),
                    "CVm": float(exp3[key]["last_layer_cvm"]),
                    "Drop": float(exp3[key]["magnitude_drop_full"]),
                    "Sadd": float(exp2[key]["S_add"]),
                    "PR": float(exp2[key]["PR"]),
                    "eta": float(exp4[key]["median_eta"]),
                    "HessTrace": float(exp5[key]["hessian_trace"]),
                    "GateDom": float(exp3[key]["gate_dom_ratio"]),
                }
            )

    header = ["L", "D", "ModelAcc", "kNN", "NB", "LogReg", "MI-kNN", "CV(m)", "Drop", "S_add", "PR", "eta", "HessTrace", "GateDomRatio"]
    col_widths = [4, 6, 10, 8, 8, 8, 8, 8, 8, 10, 8, 8, 12, 12]
    lines = [build_table_line(header, col_widths)]
    for row in rows:
        lines.append(
            build_table_line(
                [
                    row["L"],
                    row["D"],
                    row["ModelAcc"],
                    row["kNN"],
                    row["NB"],
                    row["LogReg"],
                    row["MIkNN"],
                    row["CVm"],
                    row["Drop"],
                    row["Sadd"],
                    row["PR"],
                    row["eta"],
                    row["HessTrace"],
                    row["GateDom"],
                ],
                col_widths,
            )
        )
    SUMMARY_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    heatmaps = [
        (to_grid(training, "best_test_acc"), "Model test accuracy", axes[0, 0]),
        (
            np.maximum.reduce(
                [
                    to_grid(exp1, "naive_bayes_acc"),
                    to_grid(exp1, "logreg_acc"),
                    to_grid(exp1, "mi_weighted_knn_acc"),
                ]
            ),
            "Best decoder accuracy",
            axes[0, 1],
        ),
        (to_grid(exp3, "magnitude_drop_full"), "Magnitude replacement drop", axes[0, 2]),
    ]
    for grid, title, ax in heatmaps:
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(np.arange(len(WIDTHS)), labels=WIDTHS)
        ax.set_yticks(np.arange(len(DEPTHS)), labels=DEPTHS)
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    sadd = np.asarray([row["Sadd"] for row in rows], dtype=np.float64)
    model_acc = np.asarray([row["ModelAcc"] for row in rows], dtype=np.float64)
    eta = np.asarray([row["eta"] for row in rows], dtype=np.float64)
    sqrt_ld = np.asarray([math.sqrt(row["L"] / row["D"]) for row in rows], dtype=np.float64)
    pr = np.asarray([row["PR"] for row in rows], dtype=np.float64)
    hess = np.asarray([row["HessTrace"] for row in rows], dtype=np.float64)

    axes[1, 0].scatter(sadd, model_acc, c=[row["L"] for row in rows], cmap="viridis", s=80)
    axes[1, 0].set_title(f"Accuracy vs S_add (R²={compute_r2(sadd, model_acc, degree=2):.3f})")
    axes[1, 0].set_xlabel("S_add")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].scatter(sqrt_ld, eta, c=[row["D"] for row in rows], cmap="viridis", s=80)
    axes[1, 1].set_title("Eta vs sqrt(L/D)")
    axes[1, 1].set_xlabel("sqrt(L / D)")
    axes[1, 1].set_ylabel("eta")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].scatter(pr, hess, c=model_acc, cmap="viridis", s=80)
    axes[1, 2].set_yscale("log")
    axes[1, 2].set_title("Hessian trace vs PR")
    axes[1, 2].set_xlabel("PR")
    axes[1, 2].set_ylabel("Hessian trace")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "master_summary.png", dpi=150)
    plt.close()

    weighted_improvements = [max(row["NB"], row["LogReg"], row["MIkNN"]) - row["kNN"] for row in rows]
    pr_vs_hess = correlation_pair(pr.tolist(), np.log(np.clip(hess, 1.0e-12, None)).tolist())
    curvature_increases = False
    for key, curve in ablations.items():
        if not isinstance(curve, list) or len(curve) < 2:
            continue
        start = float(curve[0].get("hessian_trace", float("nan")))
        end = float(curve[-1].get("hessian_trace", float("nan")))
        if np.isfinite(start) and np.isfinite(end) and end > start * 1.5:
            curvature_increases = True
            break
    scorecard = [
        "Prediction 1 (Weighted decoders close gap):",
        f"  Max decoder gap improvement = {max(weighted_improvements):.4f}",
        f"  Supported at small L/D? {'YES' if max(weighted_improvements) > 0.02 else 'NO'}",
        "",
        "Prediction 2 (Code evidence predicts accuracy):",
        f"  Best R² (model acc vs S_add) = {compute_r2(sadd, model_acc, degree=2):.4f}",
        f"  Best R² (model acc vs held-out NLL) = {compute_r2(np.asarray([exp2[config_key(row['L'], row['D'])]['held_out_nll'] for row in rows], dtype=np.float64), model_acc, degree=2):.4f}",
        f"  Collapses grid? {'YES' if compute_r2(sadd, model_acc, degree=2) > 0.85 else 'NO'}",
        "",
        "Prediction 3 (CV(m) ~ 1/sqrt(D)):",
        f"  Fitted exponent alpha = {np.polyfit(np.log(np.asarray([row['D'] for row in rows], dtype=np.float64)), np.log(np.clip(np.asarray([row['CVm'] for row in rows], dtype=np.float64), 1.0e-12, None)), 1)[0]:.4f}",
        f"  Drop vs CV(m) monotone? {'YES' if correlation_pair([row['CVm'] for row in rows], [row['Drop'] for row in rows])['spearman'] > 0.5 else 'NO'}",
        "",
        "Prediction 4 (eta ~ sqrt(L/D)):",
        f"  Pearson r = {correlation_pair(sqrt_ld.tolist(), eta.tolist())['pearson']:.4f}  R² = {compute_r2(sqrt_ld, eta, degree=1):.4f}",
        f"  kNN gap correlates with eta? {'YES' if correlation_pair(eta.tolist(), [row['ModelAcc'] - row['kNN'] for row in rows])['spearman'] > 0.5 else 'NO'}",
        f"  Weighted decoder gap small at large eta? {'YES' if correlation_pair(eta.tolist(), [row['ModelAcc'] - max(row['NB'], row['LogReg'], row['MIkNN']) for row in rows])['spearman'] < 0.3 else 'NO'}",
        "",
        "Prediction 5 (Distributed codes -> flat readouts):",
        f"  Corr(PR, log Hessian trace) = {pr_vs_hess['pearson']:.4f}",
        f"  Ablation increases curvature? {'YES' if curvature_increases else 'NO'}",
    ]
    with SUMMARY_TXT.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        handle.write("\n".join(scorecard))
        handle.write("\n")


if __name__ == "__main__":
    main()
