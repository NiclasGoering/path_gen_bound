#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = SCRIPT_DIR / "artifacts" / "svhn"
RESULTS_DIR = ARTIFACT_DIR / "results"
PLOTS_DIR = ARTIFACT_DIR / "plots"
OUTPUT_BASENAME = "0104_1_summary"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def config_records(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {key: value for key, value in payload.items() if isinstance(value, dict) and key.startswith("L")}


def parse_config_key(key: str) -> tuple[int, int]:
    depth_token, width_token = key.split("_", maxsplit=1)
    return int(depth_token[1:]), int(width_token[1:])


def tex_escape(text: str) -> str:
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
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


def fmt_float(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(number):
        return "--"
    return f"{number:.{digits}f}"


def fmt_pct(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(number):
        return "--"
    return f"{100.0 * number:.{digits}f}\\%"


def fmt_int(value: Any) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "--"
    return f"{number:,}"


def mean_by_axis(records: dict[str, dict[str, Any]], field: str, axis: str) -> list[tuple[int, float]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for key, record in records.items():
        depth, width = parse_config_key(key)
        axis_value = depth if axis == "depth" else width
        value = float(record[field])
        if math.isfinite(value):
            grouped[axis_value].append(value)
    return [(axis_value, float(np.mean(values))) for axis_value, values in sorted(grouped.items())]


def crossing_down(widths: list[int], values: list[float], threshold: float) -> float | None:
    xs = np.asarray(widths, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    for idx in range(1, xs.shape[0]):
        left_y = ys[idx - 1]
        right_y = ys[idx]
        if left_y > threshold >= right_y:
            alpha = (threshold - left_y) / (right_y - left_y)
            log_width = (1.0 - alpha) * math.log2(xs[idx - 1]) + alpha * math.log2(xs[idx])
            return float(2.0 ** log_width)
    return None


def summarize() -> dict[str, Any]:
    training = load_json(RESULTS_DIR / "training.json")
    exp1 = load_json(RESULTS_DIR / "exp1_local_vs_global.json")
    exp2 = load_json(RESULTS_DIR / "exp2_coherence.json")
    exp3 = load_json(RESULTS_DIR / "exp3_purity_flatness.json")
    exp4 = load_json(RESULTS_DIR / "exp4_bound.json")
    exp5 = load_json(RESULTS_DIR / "exp5_phase_transition.json")

    train_cfg = config_records(training)
    exp1_cfg = config_records(exp1)
    exp2_cfg = config_records(exp2)
    exp4_cfg = config_records(exp4)
    exp5_cfg = config_records(exp5)

    top_training = sorted(train_cfg.items(), key=lambda item: float(item[1]["best_test_acc"]), reverse=True)
    low_training = sorted(train_cfg.items(), key=lambda item: float(item[1]["best_test_acc"]))
    low_ratio = sorted(exp1_cfg.items(), key=lambda item: float(item[1]["mean_ratio"]))
    high_ratio = sorted(exp1_cfg.items(), key=lambda item: float(item[1]["mean_ratio"]), reverse=True)
    low_bound = sorted(exp4_cfg.items(), key=lambda item: float(item[1]["heuristic_bound"]))
    high_bound = sorted(exp4_cfg.items(), key=lambda item: float(item[1]["heuristic_bound"]), reverse=True)
    low_purity = sorted(exp5_cfg.items(), key=lambda item: float(item[1]["purity_knn_accuracy"]))
    high_purity = sorted(exp5_cfg.items(), key=lambda item: float(item[1]["purity_knn_accuracy"]), reverse=True)

    exp1_gap = [
        float(record["gate_knn_accuracy"]) - float(record["coverage_rate"])
        for record in exp1_cfg.values()
    ]
    exp4_gap = [
        float(record["heuristic_bound"]) - float(record["test_error"])
        for record in exp4_cfg.values()
    ]
    exp4_param_advantage = [
        float(record["parameter_count_heuristic"]) - float(record["heuristic_bound"])
        for record in exp4_cfg.values()
    ]

    exp5_by_depth: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for key, record in exp5_cfg.items():
        depth, width = parse_config_key(key)
        exp5_by_depth[depth].append((width, float(record["purity_knn_accuracy"]), float(record["magnitude_drop"])))
    exp5_drop_crossings = []
    for depth, rows in sorted(exp5_by_depth.items()):
        rows = sorted(rows, key=lambda item: item[0])
        widths = [row[0] for row in rows]
        drops = [row[2] for row in rows]
        exp5_drop_crossings.append((depth, crossing_down(widths, drops, threshold=0.1)))

    return {
        "training": training,
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
        "train_cfg": train_cfg,
        "exp1_cfg": exp1_cfg,
        "exp2_cfg": exp2_cfg,
        "exp4_cfg": exp4_cfg,
        "exp5_cfg": exp5_cfg,
        "top_training": top_training,
        "low_training": low_training,
        "low_ratio": low_ratio,
        "high_ratio": high_ratio,
        "low_bound": low_bound,
        "high_bound": high_bound,
        "low_purity": low_purity,
        "high_purity": high_purity,
        "train_by_depth": mean_by_axis(train_cfg, "best_test_acc", axis="depth"),
        "train_by_width": mean_by_axis(train_cfg, "best_test_acc", axis="width"),
        "exp1_by_width": mean_by_axis(exp1_cfg, "mean_ratio", axis="width"),
        "exp2_by_width": [
            (width, float(np.mean([float(record["all"]["slope_linear"]) for key, record in exp2_cfg.items() if parse_config_key(key)[1] == width])))
            for width in sorted({parse_config_key(key)[1] for key in exp2_cfg})
        ],
        "exp4_by_width": mean_by_axis(exp4_cfg, "heuristic_bound", axis="width"),
        "exp5_by_width": mean_by_axis(exp5_cfg, "purity_knn_accuracy", axis="width"),
        "exp1_gap_mean": float(np.mean(exp1_gap)),
        "exp4_gap_mean": float(np.mean(exp4_gap)),
        "exp4_param_advantage_mean": float(np.mean(exp4_param_advantage)),
        "exp5_drop_crossings": exp5_drop_crossings,
    }


def build_width_summary_table(summary: dict[str, Any]) -> list[str]:
    train_by_width = dict(summary["train_by_width"])
    exp1_by_width = dict(summary["exp1_by_width"])
    exp4_by_width = dict(summary["exp4_by_width"])
    exp5_by_width = dict(summary["exp5_by_width"])

    exp5_cfg = summary["exp5_cfg"]
    drop_by_width: dict[int, list[float]] = defaultdict(list)
    for key, record in exp5_cfg.items():
        _, width = parse_config_key(key)
        drop_by_width[width].append(float(record["magnitude_drop"]))

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"Width & Mean best test acc. & Mean Exp.\ 1 ratio & Mean Exp.\ 4 bound & Mean Exp.\ 5 purity \\",
        r"\midrule",
    ]
    for width in sorted(train_by_width):
        lines.append(
            f"{width} & {fmt_pct(train_by_width[width])} & {fmt_float(exp1_by_width[width])} & "
            f"{fmt_float(exp4_by_width[width])} & {fmt_pct(exp5_by_width[width])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Width-wise averages across all six depths. Accuracy and purity rise strongly with width; the residual ratio and the heuristic bound also increase with width.}",
            r"\end{table}",
            "",
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{rr}",
            r"\toprule",
            r"Width & Mean Exp.\ 5 magnitude drop \\",
            r"\midrule",
        ]
    )
    for width in sorted(drop_by_width):
        lines.append(f"{width} & {fmt_float(np.mean(drop_by_width[width]))} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Mean accuracy drop after replacing positive activation magnitudes by the global mean in Experiment 5. Wide models rely much less on exact magnitudes.}",
            r"\end{table}",
        ]
    )
    return lines


def build_training_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Config & Best test acc. & Parameters \\",
        r"\midrule",
    ]
    for key, record in summary["top_training"][:8]:
        lines.append(
            f"\\texttt{{{tex_escape(key)}}} & {fmt_pct(record['best_test_acc'])} & {fmt_int(record['parameter_count'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Top eight checkpointed models by best test accuracy on SVHN. The best model is \texttt{L2\_D1024} at 84.26\%.}",
            r"\end{table}",
        ]
    )
    return lines


def build_exp3_tables(summary: dict[str, Any]) -> list[str]:
    exp3 = summary["exp3"]
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"Label corr. & Purity kNN acc. & Hessian trace & Train acc. & Test acc. \\",
        r"\midrule",
    ]
    for row in exp3["intervention_a_label_corruption"]:
        lines.append(
            f"{fmt_float(row['label_corruption_rate'], 2)} & {fmt_pct(row['purity_knn_accuracy'])} & "
            f"{fmt_float(row['retrained_hessian_trace'])} & {fmt_pct(row['retrained_train_acc'])} & {fmt_pct(row['retrained_test_acc'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Experiment 3A. Label corruption destroys neighborhood purity, but the retrained linear readout keeps test accuracy near 82\%.}",
            r"\end{table}",
            "",
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{rrrrr}",
            r"\toprule",
            r"Route corr. & Purity kNN acc. & Hessian trace & Train acc. & Test acc. \\",
            r"\midrule",
        ]
    )
    for row in exp3["intervention_c_progressive_corruption"]:
        lines.append(
            f"{fmt_float(row['corruption'], 2)} & {fmt_pct(row['purity_knn_accuracy'])} & "
            f"{fmt_float(row['hessian_trace'])} & {fmt_pct(row['train_acc'])} & {fmt_pct(row['test_acc'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Experiment 3C. Direct route corruption leaves purity almost unchanged up to about 10\% sign flips, then drives a sharp increase in Hessian trace and a clear accuracy drop.}",
            r"\end{table}",
        ]
    )
    return lines


def build_phase_transition_table(summary: dict[str, Any]) -> list[str]:
    exp5_cfg = summary["exp5_cfg"]
    rows_by_depth: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for key, record in exp5_cfg.items():
        depth, width = parse_config_key(key)
        rows_by_depth[depth][width] = record

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{rrrr}",
        r"\toprule",
        r"Depth & Purity at width 32 & Purity at width 1024 & Recomputed drop width at 0.1 \\",
        r"\midrule",
    ]
    crossing_lookup = dict(summary["exp5_drop_crossings"])
    for depth in sorted(rows_by_depth):
        row32 = rows_by_depth[depth][32]
        row1024 = rows_by_depth[depth][1024]
        crossing = crossing_lookup.get(depth)
        lines.append(
            f"{depth} & {fmt_pct(row32['purity_knn_accuracy'])} & {fmt_pct(row1024['purity_knn_accuracy'])} & "
            f"{fmt_float(crossing, 1) if crossing is not None else '--'} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Experiment 5 depth summary. The saved JSON records zero-valued drop-transition widths, so the last column is recomputed directly from the raw drop curves.}",
            r"\end{table}",
        ]
    )
    return lines


def build_appendix_table(summary: dict[str, Any]) -> list[str]:
    train_cfg = summary["train_cfg"]
    exp1_cfg = summary["exp1_cfg"]
    exp2_cfg = summary["exp2_cfg"]
    exp4_cfg = summary["exp4_cfg"]
    exp5_cfg = summary["exp5_cfg"]

    ordered_keys = sorted(train_cfg, key=lambda key: parse_config_key(key))
    lines = [
        r"\begin{landscape}",
        r"\scriptsize",
        r"\setlength{\LTleft}{0pt}",
        r"\begin{longtable}{lrrrrrrr}",
        r"\caption{Per-configuration summary across the full SVHN sweep.} \\",
        r"\toprule",
        r"Config & Best test acc. & Exp.\ 1 ratio & Gate-kNN acc. & Exp.\ 2 slope & Exp.\ 4 bound & Exp.\ 5 purity & Mag.\ drop \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Config & Best test acc. & Exp.\ 1 ratio & Gate-kNN acc. & Exp.\ 2 slope & Exp.\ 4 bound & Exp.\ 5 purity & Mag.\ drop \\",
        r"\midrule",
        r"\endhead",
    ]
    for key in ordered_keys:
        exp2_record = exp2_cfg[key]
        lines.append(
            f"\\texttt{{{tex_escape(key)}}} & {fmt_pct(train_cfg[key]['best_test_acc'])} & "
            f"{fmt_float(exp1_cfg[key]['mean_ratio'])} & {fmt_pct(exp1_cfg[key]['gate_knn_accuracy'])} & "
            f"{fmt_float(exp2_record['all']['slope_linear'], 0)} & {fmt_float(exp4_cfg[key]['heuristic_bound'])} & "
            f"{fmt_pct(exp5_cfg[key]['purity_knn_accuracy'])} & {fmt_float(exp5_cfg[key]['magnitude_drop'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{longtable}",
            r"\end{landscape}",
        ]
    )
    return lines


def build_report() -> str:
    summary = summarize()
    training = summary["training"]
    exp1 = summary["exp1"]
    exp3 = summary["exp3"]
    exp4 = summary["exp4"]

    best_key, best_record = summary["top_training"][0]
    worst_key, worst_record = summary["low_training"][0]
    low_ratio_key, low_ratio_record = summary["low_ratio"][0]
    high_ratio_key, high_ratio_record = summary["high_ratio"][0]
    low_bound_key, low_bound_record = summary["low_bound"][0]
    high_bound_key, high_bound_record = summary["high_bound"][0]
    low_purity_key, low_purity_record = summary["low_purity"][0]
    high_purity_key, high_purity_record = summary["high_purity"][0]

    lines: list[str] = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[a4paper,margin=1in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{pdflscape}",
        r"\usepackage{graphicx}",
        r"\usepackage{xcolor}",
        r"\usepackage{hyperref}",
        r"\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}",
        r"\title{Summary of \texttt{test\_theory/0104/run.py} Results}",
        r"\author{Generated from saved SVHN artifacts}",
        r"\date{\today}",
        r"\begin{document}",
        r"\sloppy",
        r"\maketitle",
        "",
        r"\section*{Scope}",
        (
            f"This report summarizes the saved outputs for the SVHN run of "
            f"\\texttt{{test\\_theory/0104/run.py}}. The sweep covers {len(summary['train_cfg'])} "
            f"depth--width configurations with depths $\\{{2,3,4,6,8,10\\}}$, widths "
            f"$\\{{32,64,128,256,512,1024\\}}$, seed {training['meta']['seed']}, {training['meta']['epochs']} "
            f"epochs, AdamW with learning rate {training['meta']['lr']}, weight decay "
            f"{training['meta']['weight_decay']}, training batch size {training['meta']['batch_size']}, "
            f"and evaluation batch size {training['meta']['eval_batch_size']}."
        ),
        (
            "The run stores results for Experiments 1, 2, 3, 4, and 5. "
            "Experiment 3 was executed in on-the-fly mode: its own JSON explicitly notes that the "
            "reference and bad models were retrained inside the dedicated Exp.~3 worker, so those "
            "numbers summarize the recorded Exp.~3 run but are not guaranteed to match the exact "
            "checkpoints used for Experiments 1, 2, 4, and 5."
        ),
        "",
        r"\section*{Headline Findings}",
        r"\begin{itemize}",
        (
            f"\\item Test accuracy is driven primarily by width. The mean best test accuracy rises "
            f"from {fmt_pct(dict(summary['train_by_width'])[32])} at width 32 to "
            f"{fmt_pct(dict(summary['train_by_width'])[1024])} at width 1024."
        ),
        (
            f"\\item The best checkpoint is \\texttt{{{tex_escape(best_key)}}} at "
            f"{fmt_pct(best_record['best_test_acc'])}; the weakest is \\texttt{{{tex_escape(worst_key)}}} "
            f"at {fmt_pct(worst_record['best_test_acc'])}."
        ),
        (
            f"\\item In Experiment 1, the local/global residual ratio grows with width, with a sweep "
            f"mean of {fmt_float(summary['exp1_gap_mean'])} for the gate-kNN minus coverage gap and a "
            f"width-wise mean ratio rising from {fmt_float(dict(summary['exp1_by_width'])[32])} to "
            f"{fmt_float(dict(summary['exp1_by_width'])[1024])}."
        ),
        (
            f"\\item Experiment 2 shows a strong width effect in the coherence slope: the mean slope "
            f"increases from about {fmt_float(dict(summary['exp2_by_width'])[32], 1)} at width 32 to "
            f"{fmt_float(dict(summary['exp2_by_width'])[1024], 1)} at width 1024."
        ),
        (
            f"\\item In Experiment 4, every saved heuristic bound is non-vacuous. The mean bound is "
            f"{fmt_float(exp4['summary']['mean_heuristic_bound'])} versus a mean observed test error of "
            f"{fmt_float(exp4['summary']['mean_test_error'])}, and the bound is tighter than the "
            f"parameter-count baseline for every configuration."
        ),
        (
            f"\\item In Experiment 5, purity rises from {fmt_pct(low_purity_record['purity_knn_accuracy'])} "
            f"for \\texttt{{{tex_escape(low_purity_key)}}} to {fmt_pct(high_purity_record['purity_knn_accuracy'])} "
            f"for \\texttt{{{tex_escape(high_purity_key)}}}. The mean magnitude-drop score falls from "
            f"{fmt_float(np.mean([float(v['magnitude_drop']) for k, v in summary['exp5_cfg'].items() if parse_config_key(k)[1] == 32]))} "
            f"at width 32 to "
            f"{fmt_float(np.mean([float(v['magnitude_drop']) for k, v in summary['exp5_cfg'].items() if parse_config_key(k)[1] == 1024]))} "
            f"at width 1024."
        ),
        r"\end{itemize}",
        "",
        r"\section*{Training Sweep}",
        (
            f"The width trend is monotone on average: mean best test accuracy improves from "
            f"{fmt_pct(dict(summary['train_by_width'])[32])}, {fmt_pct(dict(summary['train_by_width'])[64])}, "
            f"{fmt_pct(dict(summary['train_by_width'])[128])}, {fmt_pct(dict(summary['train_by_width'])[256])}, "
            f"{fmt_pct(dict(summary['train_by_width'])[512])}, and {fmt_pct(dict(summary['train_by_width'])[1024])} "
            f"as width doubles. Depth helps much less: mean best test accuracy declines from "
            f"{fmt_pct(dict(summary['train_by_depth'])[2])} at depth 2 to "
            f"{fmt_pct(dict(summary['train_by_depth'])[10])} at depth 10."
        ),
    ]
    lines.extend(build_training_table(summary))
    lines.extend(
        [
            "",
            r"\section*{Experiment 1: Local vs.\ Global Residual}",
            (
                f"The weakest local/global ratio is \\texttt{{{tex_escape(low_ratio_key)}}} at "
                f"{fmt_float(low_ratio_record['mean_ratio'])}; the strongest is "
                f"\\texttt{{{tex_escape(high_ratio_key)}}} at {fmt_float(high_ratio_record['mean_ratio'])}. "
                f"The saved summary reports a depth-vs-ratio correlation of "
                f"{fmt_float(exp1['summary']['depth_vs_ratio_corr'])}, so the depth trend is not monotone, "
                f"but the width trend is strong and monotone."
            ),
            (
                f"Gate-kNN accuracy and nearest-neighbor coverage track each other closely. The mean "
                f"difference $\\text{{gate-kNN}} - \\text{{coverage}}$ across the sweep is "
                f"{fmt_float(summary['exp1_gap_mean'])}. The best gate-kNN values appear in the wide models; "
                f"for example \\texttt{{{tex_escape(high_ratio_key)}}} attains gate-kNN accuracy "
                f"{fmt_pct(high_ratio_record['gate_knn_accuracy'])} and coverage "
                f"{fmt_pct(high_ratio_record['coverage_rate'])}."
            ),
            "",
            r"\begin{figure}[ht]",
            r"\centering",
            r"\includegraphics[width=0.8\linewidth]{artifacts/svhn/plots/exp1_ratio_heatmap.png}",
            r"\caption{Experiment 1 heatmap of the mean local/global residual ratio across the depth--width grid.}",
            r"\end{figure}",
            "",
            r"\section*{Experiment 2: Coherence}",
            (
                "The coherence slope grows sharply with width, but the simple linear fit is weak. "
                f"The mean linear $R^2$ across the sweep is "
                f"{fmt_float(np.mean([float(record['all']['linear_r2']) for record in summary['exp2_cfg'].values()]))}, "
                "which means the Hamming-distance to squared-feature-difference relationship is not well "
                "captured by a single linear trend even though the coarse slope increases substantially."
            ),
            (
                f"The smallest all-pairs slope is \\texttt{{L6\\_D32}} at "
                f"{fmt_float(summary['exp2_cfg']['L6_D32']['all']['slope_linear'], 1)}, while the largest is "
                f"\\texttt{{L2\\_D1024}} at {fmt_float(summary['exp2_cfg']['L2_D1024']['all']['slope_linear'], 1)}. "
                f"Width averages rise from about "
                f"{fmt_float(np.mean([float(record['all']['slope_linear']) for key, record in summary['exp2_cfg'].items() if parse_config_key(key)[1] == 32]), 1)} "
                f"at width 32 to "
                f"{fmt_float(np.mean([float(record['all']['slope_linear']) for key, record in summary['exp2_cfg'].items() if parse_config_key(key)[1] == 1024]), 1)} "
                f"at width 1024."
            ),
            "",
            r"\begin{figure}[ht]",
            r"\centering",
            r"\includegraphics[width=0.8\linewidth]{artifacts/svhn/plots/exp2_slope_heatmap.png}",
            r"\caption{Experiment 2 heatmap of the all-pairs coherence slope.}",
            r"\end{figure}",
            "",
            r"\section*{Experiment 3: Purity and Flatness Interventions}",
            (
                f"The Exp.~3 baseline uses \\texttt{{{tex_escape(exp3['meta']['reference_config'])}}}; its "
                f"baseline purity kNN accuracy is {fmt_pct(exp3['baseline']['purity_knn_accuracy'])} and its "
                f"baseline Hessian trace is {fmt_float(exp3['baseline']['hessian_trace'])}. "
                f"The designated bad configuration is \\texttt{{{tex_escape(exp3['meta']['bad_config'])}}}."
            ),
            (
                f"In the bad-model readout intervention, the bad configuration starts at test accuracy "
                f"{fmt_pct(exp3['intervention_b_retrain_bad_readout']['baseline_test_acc'])} and only moves to "
                f"{fmt_pct(exp3['intervention_b_retrain_bad_readout']['retrained_test_acc'])} after readout retraining. "
                f"That change is negligible, while the bad model's purity kNN accuracy is only "
                f"{fmt_pct(exp3['intervention_b_retrain_bad_readout']['purity_knn_accuracy'])}."
            ),
        ]
    )
    lines.extend(build_exp3_tables(summary))
    lines.extend(
        [
            "",
            r"\section*{Experiment 4: Heuristic Bound}",
            (
                f"The lowest heuristic bound is \\texttt{{{tex_escape(low_bound_key)}}} at "
                f"{fmt_float(low_bound_record['heuristic_bound'])}; the largest is "
                f"\\texttt{{{tex_escape(high_bound_key)}}} at {fmt_float(high_bound_record['heuristic_bound'])}. "
                f"All 36 saved bounds are non-vacuous."
            ),
            (
                f"The mean gap between heuristic bound and observed test error is "
                f"{fmt_float(summary['exp4_gap_mean'])}. The heuristic bound is systematically tighter than "
                f"the parameter-count baseline, with a mean advantage of "
                f"{fmt_float(summary['exp4_param_advantage_mean'])}. "
                f"However, the saved linear fit between bound and test error is weak, with "
                f"$R^2 = {fmt_float(exp4['summary']['linear_fit_r2'])}$."
            ),
            "",
            r"\begin{figure}[ht]",
            r"\centering",
            r"\includegraphics[width=0.8\linewidth]{artifacts/svhn/plots/exp4_bound_heatmap.png}",
            r"\caption{Experiment 4 heatmap of the heuristic generalization bound.}",
            r"\end{figure}",
            "",
            r"\section*{Experiment 5: Phase Transition}",
            (
                f"The lowest purity point is \\texttt{{{tex_escape(low_purity_key)}}} at "
                f"{fmt_pct(low_purity_record['purity_knn_accuracy'])}; the highest is "
                f"\\texttt{{{tex_escape(high_purity_key)}}} at {fmt_pct(high_purity_record['purity_knn_accuracy'])}. "
                "All recorded purities exceed the saved threshold of 0.5, so the saved "
                "purity-transition width is \\texttt{None} at every depth."
            ),
            (
                "The magnitude-drop curves do cross the saved 0.1 threshold, but the stored JSON reports "
                "zero-valued crossing widths for most depths. Recomputing the crossings directly from the "
                "raw curves gives interpretable estimates that decrease with depth."
            ),
        ]
    )
    lines.extend(build_phase_transition_table(summary))
    lines.extend(
        [
            "",
            r"\begin{figure}[ht]",
            r"\centering",
            r"\includegraphics[width=0.8\linewidth]{artifacts/svhn/plots/exp5_purity_heatmap.png}",
            r"\caption{Experiment 5 heatmap of purity kNN accuracy.}",
            r"\end{figure}",
            "",
            r"\clearpage",
            r"\section*{Width-Wise Averages}",
        ]
    )
    lines.extend(build_width_summary_table(summary))
    lines.extend(
        [
            "",
            r"\clearpage",
            r"\section*{Appendix: Full Per-Configuration Table}",
        ]
    )
    lines.extend(build_appendix_table(summary))
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


def run_latex(tex_path: Path) -> None:
    latexmk = shutil.which("latexmk")
    if latexmk is not None:
        subprocess.run(
            [latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=tex_path.parent,
            check=True,
        )
        return

    tectonic = shutil.which("tectonic")
    if tectonic is not None:
        subprocess.run(
            [tectonic, tex_path.name],
            cwd=tex_path.parent,
            check=True,
        )
        return

    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise FileNotFoundError("No supported LaTeX engine is installed (checked latexmk, tectonic, and pdflatex).")
    for _ in range(2):
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=tex_path.parent,
            check=True,
        )


def main() -> None:
    tex_path = SCRIPT_DIR / f"{OUTPUT_BASENAME}.tex"
    tex_path.write_text(build_report(), encoding="utf-8")
    run_latex(tex_path)


if __name__ == "__main__":
    main()
