from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch


THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
R_DIR = REPO_ROOT / "paper2_randomexp" / "R"
if str(R_DIR) not in sys.path:
    sys.path.insert(0, str(R_DIR))

from bound.slim_plotter import apply as apply_slim_style, color  # noqa: E402
from compute_sign_label_purity_compare import (  # noqa: E402
    compute_label_purity_for_model,
    normalize_metric_k_values,
)
from compute_sign_nn_bounds_compare import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    build_loader,
    load_reg10_model,
    make_svhn_dataset,
    sample_subset,
)


ACTIVATIONS = ("relu", "silu", "gelu", "tanh")
REG10_COLORS = {
    "relu": color("red"),
    "silu": color("blue"),
    "gelu": color("green"),
    "tanh": color("purple"),
}
GRAYS = {
    "relu": "#c9c9c9",
    "silu": "#9f9f9f",
    "gelu": "#7d7d7d",
    "tanh": color("greyblack"),
}
TRAIN_COLOR = color("red")
TEST_COLOR = color("blue")
PURITY_COLOR = "#b3b3b3"

DEFAULT_RUNS_DIR = ROOT / "results_1204_heat_ffnn_all_reg10" / "correlation_results_gelu" / "runs"
DEFAULT_NORMAL_RUNS_DIR = ROOT / "results_1304_heat_ffnn_all2_noreg10" / "correlation_results_gelu" / "runs"
DEFAULT_OUTPUT = ROOT / "fig" / "purity" / "purity_margin_vs_test_error.png"
DEFAULT_PURITY_CACHE_DIR = REPO_ROOT / "paper2_randomexp" / "R" / "outputs"
DEFAULT_SILU_HISTORY_JSON = REPO_ROOT / "FFNN_reg" / "results_0204" / "results_reg10_all" / "0204_silu.json"
DEFAULT_TANH_REG10_OVERRIDE = (
    ROOT
    / "results_1304_heat_ffnn_all2_reg10_tanh"
    / "correlation_results_gelu"
    / "runs"
    / "ffnn_svhn_50000_tanh_w1024_d8_seed0.json"
)
DEFAULT_FFNN_PURE_RESULTS = ROOT / "results_1204_heat_ffnn_pure_svhn" / "correlation_results_gelu.json"
DEFAULT_RES_PURE_RESULTS = ROOT / "results_1204_heat_res_pure_svhn" / "correlation_results_gelu.json"
DEFAULT_GATE_STAB_PURITY = REPO_ROOT / "paper2_randomexp" / "R" / "outputs" / "gate_stab_trainloo_purity_k5.json"

TITLE_FONTSIZE = 14
LABEL_FONTSIZE = 13
TICK_FONTSIZE = 18
LEGEND_FONTSIZE = 10
ANNOTATION_FONTSIZE = 11
PANEL_F_TITLE_FONTSIZE = 12
PANEL_F_LABEL_FONTSIZE = 11
PANEL_F_TICK_FONTSIZE = 14
PANEL_F_LINE_WIDTH = 1.6
PANEL_F_MARKER_SIZE = 3.2


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def load_results_list(path: Path) -> list[dict[str, Any]]:
    payload = load_json(path)
    results = payload.get("results", [])
    if not isinstance(results, list):
        raise ValueError(f"Expected 'results' list in {path}")
    return [row for row in results if isinstance(row, dict)]


def extract_last1_train_loo_purity(row: dict[str, Any], requested_k: int) -> float:
    gate_knn = row.get("gate_knn", {})
    if not isinstance(gate_knn, dict) or not gate_knn:
        raise KeyError("Missing gate_knn")
    if "default" in gate_knn:
        feature_payload = gate_knn["default"]
    else:
        feature_payload = next(iter(gate_knn.values()))
    if not isinstance(feature_payload, dict):
        raise KeyError("Invalid gate_knn feature payload")
    last_1 = feature_payload.get("last_1")
    if not isinstance(last_1, dict):
        raise KeyError("Missing gate_knn.last_1")
    label_purity = last_1.get("label_purity")
    if not isinstance(label_purity, dict):
        raise KeyError("Missing label_purity")
    return float(label_purity["train_loo"][f"k_{requested_k}"])


def extract_test_accuracy(row: dict[str, Any]) -> float:
    if "test_accuracy" in row and row["test_accuracy"] is not None:
        return float(row["test_accuracy"])
    test_error = row.get("test_error")
    if test_error is None:
        raise KeyError("Missing test_accuracy/test_error")
    return 1.0 - float(test_error)


def collect_background_scatter_rows(
    *,
    ffnn_results_path: Path,
    res_results_path: Path,
    requested_k: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family_label, path, point_color, marker in [
        ("FFNN", ffnn_results_path, "#a8a8a8", "o"),
        ("ResNet", res_results_path, color("greyblack"), "s"),
    ]:
        for row in load_results_list(path):
            try:
                purity = extract_last1_train_loo_purity(row, requested_k)
                test_accuracy = extract_test_accuracy(row)
            except Exception:
                continue
            if not (math.isfinite(purity) and math.isfinite(test_accuracy)):
                continue
            rows.append(
                {
                    "group": family_label,
                    "x": purity,
                    "y": test_accuracy,
                    "color": point_color,
                    "marker": marker,
                }
            )
    return rows


def resolve_run_paths(runs_dir: Path, activation: str) -> tuple[Path, Path]:
    stem = f"ffnn_svhn_50000_{activation}_w1024_d8_seed0"
    json_path = runs_dir / f"{stem}.json"
    checkpoint_path = runs_dir / f"{stem}.pt"
    if not json_path.exists():
        raise FileNotFoundError(f"Missing run JSON: {json_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    return json_path, checkpoint_path


def load_history_rows(path: Path | None) -> tuple[list[dict[str, Any]], str]:
    if path is None or not path.exists():
        return [], "No history JSON provided"
    payload = load_json(path)
    eval_history = payload.get("eval_history")
    if isinstance(eval_history, list) and eval_history:
        rows = [row for row in eval_history if isinstance(row, dict) and row.get("epoch") is not None]
        rows.sort(key=lambda row: int(row["epoch"]))
        return rows, str(path)
    metrics_history = payload.get("metrics_history")
    if isinstance(metrics_history, list) and metrics_history:
        rows = [row for row in metrics_history if isinstance(row, dict) and row.get("epoch") is not None]
        rows.sort(key=lambda row: int(row["epoch"]))
        return rows, str(path)
    return [], f"No eval_history/metrics_history in {path}"


def coerce_accuracy_series(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epochs: list[float] = []
    train_accuracies: list[float] = []
    test_accuracies: list[float] = []
    for row in rows:
        epoch = row.get("epoch")
        if epoch is None:
            continue
        train_accuracy = row.get("train_accuracy")
        test_accuracy = row.get("test_accuracy")
        try:
            epoch_value = float(epoch)
        except (TypeError, ValueError):
            continue

        if train_accuracy is None:
            train_error = row.get("train_error")
            if train_error is not None:
                train_accuracy = 1.0 - float(train_error)
        if test_accuracy is None:
            test_error = row.get("test_error")
            if test_error is not None:
                test_accuracy = 1.0 - float(test_error)
        if train_accuracy is None or test_accuracy is None:
            continue

        epochs.append(epoch_value)
        train_accuracies.append(float(train_accuracy))
        test_accuracies.append(float(test_accuracy))
    return (
        np.asarray(epochs, dtype=float),
        np.asarray(train_accuracies, dtype=float),
        np.asarray(test_accuracies, dtype=float),
    )


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if x.size != y.size or x.size < 2:
        return float("nan")
    rank_x = average_ranks(x)
    rank_y = average_ranks(y)
    centered_x = rank_x - rank_x.mean()
    centered_y = rank_y - rank_y.mean()
    denom = float(np.sqrt(np.sum(centered_x ** 2) * np.sum(centered_y ** 2)))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(centered_x * centered_y) / denom)


def purity_label(requested_k: int) -> str:
    return rf"$\bar{{\pi}}_{{{int(requested_k)}}}$"


def try_load_cached_purity(cache_dir: Path, activation: str, requested_k: int) -> float | None:
    cache_path = cache_dir / f"sign_label_purity_svhn_{activation}_w1024_d8.json"
    if not cache_path.exists():
        return None
    payload = load_json(cache_path)
    try:
        return float(payload["models"]["reg10"]["spans"]["last_1"]["label_purity"]["train_loo"][f"k_{requested_k}"])
    except Exception:
        return None


def collect_reg10_activation_metrics(
    *,
    runs_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    knn_test_chunk_size: int,
    knn_train_block_size: int,
    use_fp16_distance: bool,
    requested_k: int,
    data_root: Path,
    purity_cache_dir: Path | None,
    tanh_override_json: Path | None,
) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    train_full = make_svhn_dataset("train", data_root)
    test_full = make_svhn_dataset("test", data_root)
    test_loader = build_loader(test_full, batch_size, num_workers)

    shared_train_subset = None
    shared_train_loader = None
    shared_subset_signature = None

    for activation in ACTIVATIONS:
        if activation == "tanh" and tanh_override_json is not None:
            override_payload = load_json(tanh_override_json)
            if "results" in override_payload:
                results = override_payload.get("results", [])
                if not isinstance(results, list) or not results:
                    raise ValueError(f"No results in tanh override {tanh_override_json}")
                run_payload = results[0]
            else:
                run_payload = override_payload
            if str(run_payload.get("activation", "")).lower() != "tanh":
                raise ValueError(f"Tanh override does not contain tanh activation: {tanh_override_json}")
            checkpoint_path = Path(run_payload["final_model_path"])
        else:
            run_json_path, checkpoint_path = resolve_run_paths(runs_dir, activation)
            run_payload = load_json(run_json_path)
        checkpoint_path = Path(run_payload.get("final_model_path", checkpoint_path))
        model, metadata = load_reg10_model(checkpoint_path, device)

        subset_signature = (
            int(metadata["train_subset_size"]),
            int(metadata["train_subset_seed"]),
        )
        if shared_train_subset is None or subset_signature != shared_subset_signature:
            shared_train_subset = sample_subset(
                train_full,
                int(metadata["train_subset_size"]),
                int(metadata["train_subset_seed"]),
            )
            shared_train_loader = build_loader(shared_train_subset, batch_size, num_workers)
            shared_subset_signature = subset_signature

        train_loo_purity_k5 = None
        if purity_cache_dir is not None:
            train_loo_purity_k5 = try_load_cached_purity(purity_cache_dir, activation, requested_k)

        if train_loo_purity_k5 is None:
            summary = compute_label_purity_for_model(
                model_name=f"reg10_{activation}",
                model=model,
                metadata=metadata,
                train_loader=shared_train_loader,
                test_loader=test_loader,
                spans=[1],
                purity_k_values=[requested_k],
                knn_test_chunk_size=knn_test_chunk_size,
                knn_train_block_size=knn_train_block_size,
                use_fp16_distance=use_fp16_distance,
                device=device,
            )
            train_loo_purity_k5 = float(
                summary["spans"]["last_1"]["label_purity"]["train_loo"][f"k_{requested_k}"]
            )
            test_purity_k5 = float(
                summary["spans"]["last_1"]["label_purity"]["test"][f"k_{requested_k}"]
            )
        else:
            test_purity_k5 = float("nan")

        gate_knn = run_payload.get("gate_knn", {})
        if not isinstance(gate_knn, dict) or "default" not in gate_knn:
            raise ValueError(f"Missing gate_knn.default in {run_json_path}")
        last_1 = gate_knn["default"].get("last_1", {})
        if not isinstance(last_1, dict):
            raise ValueError(f"Missing gate_knn.default.last_1 in {run_json_path}")

        metrics.append(
            {
                "activation": activation,
                "train_accuracy": float(run_payload["train_accuracy"]),
                "test_accuracy": float(run_payload["test_accuracy"]),
                "train_loo_accuracy": float(last_1["train_loo_accuracy"]),
                "test_knn_error": float(last_1["test_error"]),
                "train_loo_purity_k": float(train_loo_purity_k5),
                "test_purity_k": float(test_purity_k5),
            }
        )

    return metrics


def collect_normal_activation_metrics(
    *,
    runs_dir: Path,
    requested_k: int,
) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for activation in ACTIVATIONS:
        run_json_path, _checkpoint_path = resolve_run_paths(runs_dir, activation)
        run_payload = load_json(run_json_path)

        gate_knn = run_payload.get("gate_knn", {})
        if not isinstance(gate_knn, dict) or "default" not in gate_knn:
            raise ValueError(f"Missing gate_knn.default in {run_json_path}")
        last_1 = gate_knn["default"].get("last_1", {})
        if not isinstance(last_1, dict):
            raise ValueError(f"Missing gate_knn.default.last_1 in {run_json_path}")
        label_purity = last_1.get("label_purity", {})
        if not isinstance(label_purity, dict):
            raise ValueError(f"Missing gate_knn.default.last_1.label_purity in {run_json_path}")
        train_loo_purity = float(label_purity["train_loo"][f"k_{requested_k}"])

        metrics.append(
            {
                "activation": activation,
                "train_accuracy": float(run_payload["train_accuracy"]),
                "test_accuracy": float(run_payload["test_accuracy"]),
                "train_loo_purity_k": train_loo_purity,
            }
        )

    return metrics


def sparse_width_ticks(widths: list[int]) -> list[int]:
    if len(widths) <= 8:
        return widths
    chosen = widths[::2]
    if chosen[-1] != widths[-1]:
        chosen.append(widths[-1])
    return chosen


def load_gate_stab_purity_rows(path: Path, *, max_width: int) -> list[dict[str, Any]]:
    payload = load_json(path)
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        raise ValueError(f"Expected 'rows' in {path}")
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        width = int(row.get("width", -1))
        if width <= 0 or width > int(max_width):
            continue
        purity = row.get("purity", {})
        if not isinstance(purity, dict):
            continue
        mean_val = purity.get("mean")
        if mean_val is None:
            continue
        filtered.append(
            {
                "width": width,
                "depth": int(row.get("depth", -1)),
                "mean": float(mean_val),
            }
        )
    return filtered


def aggregate_width_curves_by_depth(
    rows: list[dict[str, Any]],
) -> tuple[list[int], list[int], dict[int, np.ndarray], dict[int, np.ndarray]]:
    grouped: dict[tuple[int, int], list[float]] = {}
    for item in rows:
        width = int(item["width"])
        depth = int(item["depth"])
        value = float(item["mean"])
        if math.isnan(value):
            continue
        grouped.setdefault((depth, width), []).append(value)

    depths = sorted({depth for depth, _width in grouped})
    widths = sorted({width for _depth, width in grouped})
    means_by_depth: dict[int, np.ndarray] = {}
    stds_by_depth: dict[int, np.ndarray] = {}
    for depth in depths:
        mean_values: list[float] = []
        std_values: list[float] = []
        for width in widths:
            values = grouped.get((depth, width), [])
            if not values:
                mean_values.append(float("nan"))
                std_values.append(float("nan"))
                continue
            mean_values.append(float(np.mean(values)))
            std_values.append(float(np.std(values)))
        means_by_depth[depth] = np.asarray(mean_values, dtype=np.float64)
        stds_by_depth[depth] = np.asarray(std_values, dtype=np.float64)
    return widths, depths, means_by_depth, stds_by_depth


def plot_purity_width_panel(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    *,
    title: str,
    ylabel: str,
) -> None:
    widths, depths, means_by_depth, stds_by_depth = aggregate_width_curves_by_depth(rows)
    if not widths or not depths:
        ax.text(
            0.5,
            0.5,
            "No purity rows found.\nRun compute_gate_stab_trainloo_purity.py first.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
        )
        ax.set_axis_off()
        return

    ax.set_box_aspect(1.0)
    depth_norm = plt.Normalize(vmin=min(depths), vmax=max(depths))
    depth_cmap = plt.get_cmap("inferno")

    for depth in depths:
        line_color = depth_cmap(depth_norm(depth))
        mean_values = means_by_depth[depth]
        std_values = stds_by_depth[depth]
        valid_mask = np.isfinite(mean_values)
        if not np.any(valid_mask):
            continue
        width_values = np.asarray(widths, dtype=np.float64)[valid_mask]
        mean_array = mean_values[valid_mask]
        std_array = np.nan_to_num(std_values[valid_mask], nan=0.0)
        lower = np.clip(mean_array - std_array, 0.0, 1.0)
        upper = np.clip(mean_array + std_array, 0.0, 1.0)
        ax.fill_between(width_values, lower, upper, color=line_color, alpha=0.14, linewidth=0.0)
        ax.plot(
            width_values,
            mean_array,
            color=line_color,
            linewidth=PANEL_F_LINE_WIDTH,
            marker="o",
            markersize=PANEL_F_MARKER_SIZE,
        )

    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width", fontsize=PANEL_F_LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=PANEL_F_LABEL_FONTSIZE)
    ax.set_title(title, fontsize=PANEL_F_TITLE_FONTSIZE)
    shown_widths = sparse_width_ticks(widths)
    ax.set_xticks(shown_widths)
    ax.set_xticklabels([str(width) for width in shown_widths], fontsize=PANEL_F_TICK_FONTSIZE)
    ax.tick_params(axis="both", which="major", width=1.0, length=4, labelsize=PANEL_F_TICK_FONTSIZE)
    ax.grid(True, which="major", alpha=0.22)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    depth_sm = plt.cm.ScalarMappable(norm=depth_norm, cmap=depth_cmap)
    depth_sm.set_array([])
    depth_cbar = ax.figure.colorbar(depth_sm, ax=ax, fraction=0.047, pad=0.03)
    depth_cbar.set_label("Depth", fontsize=PANEL_F_LABEL_FONTSIZE)
    depth_cbar.set_ticks(depths[:: max(1, len(depths) // 6)])
    if depths[-1] not in depth_cbar.get_ticks():
        depth_cbar.set_ticks(sorted(set([*depth_cbar.get_ticks(), depths[-1]])))
    depth_cbar.ax.tick_params(labelsize=PANEL_F_TICK_FONTSIZE)


def plot_scatter_panel(
    ax: plt.Axes,
    metrics: list[dict[str, Any]],
    background_rows: list[dict[str, Any]],
    requested_k: int,
) -> None:
    ax.set_box_aspect(1.0)
    combined_x = [float(row["y"]) for row in background_rows]
    combined_y = [float(row["x"]) for row in background_rows]
    combined_x.extend(float(row["test_accuracy"]) for row in metrics)
    combined_y.extend(float(row["train_loo_purity_k"]) for row in metrics)
    x = np.asarray(combined_x, dtype=float)
    y = np.asarray(combined_y, dtype=float)
    rho = spearman_rho(x, y)

    legend_done: set[str] = set()
    for row in background_rows:
        label = row["group"] if row["group"] not in legend_done else None
        legend_done.add(str(row["group"]))
        ax.scatter(
            row["y"],
            row["x"],
            s=28,
            color=row["color"],
            marker=row["marker"],
            edgecolors="none",
            alpha=0.72,
            zorder=1,
            label=label,
        )

    for row in metrics:
        activation = str(row["activation"])
        ax.scatter(
            row["test_accuracy"],
            row["train_loo_purity_k"],
            s=28,
            color=REG10_COLORS[activation],
            marker="o",
            edgecolors="none",
            alpha=0.72,
            zorder=4,
            label=rf"$\mathcal{{L}}_{{rep}}$ {activation}",
        )
        ax.annotate(
            activation,
            (row["test_accuracy"], row["train_loo_purity_k"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=ANNOTATION_FONTSIZE,
            color=REG10_COLORS[activation],
        )

    if x.size >= 2 and np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
        coeffs = np.polyfit(x, y, deg=1)
        x_line = np.linspace(float(x.min()) * 0.98, float(x.max()) * 1.02, 100)
        y_line = np.polyval(coeffs, x_line)
        ax.plot(x_line, y_line, color=color("greyblack"), linewidth=1.4, zorder=2)

    ax.set_title(f"a) {purity_label(requested_k)} vs Test Accuracy", fontsize=TITLE_FONTSIZE)
    ax.set_xlabel("Test Accuracy", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(f"{purity_label(requested_k)} (last layer)", fontsize=LABEL_FONTSIZE)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.0, 1.0])
    ax.set_yticks([0.0, 1.0])
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.tick_params(top=False, right=False)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE, loc="best")
    ax.text(
        0.03,
        0.97,
        f"Spearman $\\rho$ = {rho:.3f}" if math.isfinite(rho) else "Spearman $\\rho$ = n/a",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=ANNOTATION_FONTSIZE,
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "boxstyle": "round,pad=0.25", "alpha": 0.9},
    )


def plot_history_panel(ax: plt.Axes, history_rows: list[dict[str, Any]], history_note: str) -> None:
    epochs, train_accuracies, test_accuracies = coerce_accuracy_series(history_rows)
    if epochs.size == 0:
        ax.text(
            0.5,
            0.5,
            "No epoch history found.\nPass --silu-history-json with eval_history or metrics_history.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
        )
        ax.set_title("b) SiLU Reg10 Accuracy vs Epoch", fontsize=TITLE_FONTSIZE)
        ax.set_axis_off()
        return

    ax.set_box_aspect(1.0)
    ax.plot(epochs, train_accuracies, color=TRAIN_COLOR, linewidth=2.2, label="Train accuracy")
    ax.plot(epochs, test_accuracies, color=TEST_COLOR, linewidth=2.2, label="Test accuracy")
    ax.set_title("b) SiLU Reg10 Accuracy vs Epoch", fontsize=TITLE_FONTSIZE)
    ax.set_xlabel("Epoch", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Accuracy", fontsize=LABEL_FONTSIZE)
    ax.set_xscale("log")
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.tick_params(top=False, right=False)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE)
    ax.text(
        0.03,
        0.97,
        Path(history_note).name if history_rows else history_note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=LEGEND_FONTSIZE,
        color="#555555",
    )


def plot_bar_panel(
    ax: plt.Axes,
    *,
    reg10_metrics: list[dict[str, Any]],
    normal_metrics: list[dict[str, Any]],
    requested_k: int,
) -> None:
    activations = list(ACTIVATIONS)
    x = np.arange(len(activations), dtype=float)
    metric_offsets = [-0.28, 0.0, 0.28]
    bar_width = 0.13

    def build_lookup(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for row in rows:
            out[str(row["activation"])] = {
                "train_accuracy": float(row["train_accuracy"]),
                "test_accuracy": float(row["test_accuracy"]),
                "train_loo_purity_k": float(row["train_loo_purity_k"]),
            }
        return out

    reg10_lookup = build_lookup(reg10_metrics)
    normal_lookup = build_lookup(normal_metrics)

    metric_keys = ["train_accuracy", "test_accuracy", "train_loo_purity_k"]
    metric_labels = ["Train accuracy", "Test accuracy", purity_label(requested_k)]
    metric_colors = [TRAIN_COLOR, TEST_COLOR, PURITY_COLOR]

    for metric_index, (metric_key, metric_label, metric_color) in enumerate(
        zip(metric_keys, metric_labels, metric_colors)
    ):
        base = x + metric_offsets[metric_index]
        normal_vals = [normal_lookup.get(act, {}).get(metric_key, float("nan")) for act in activations]
        reg10_vals = [reg10_lookup.get(act, {}).get(metric_key, float("nan")) for act in activations]

        ax.bar(
            base - bar_width / 2,
            normal_vals,
            width=bar_width,
            color=metric_color,
            edgecolor="none",
        )
        ax.bar(
            base + bar_width / 2,
            reg10_vals,
            width=bar_width,
            color="none",
            hatch="///",
            edgecolor=metric_color,
            linewidth=1.0,
            alpha=1.0,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(activations, fontsize=10)
    ax.set_title(f"c) Accuracies and {purity_label(requested_k)} by Activation", fontsize=TITLE_FONTSIZE)
    ax.set_ylabel("Value", fontsize=LABEL_FONTSIZE)
    ax.set_ylim(0.0, 1.2)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.tick_params(top=False, right=False)
    ax.grid(False)

    legend_items = [
        Patch(facecolor=TRAIN_COLOR, edgecolor="none", label="Train acc"),
        Patch(facecolor=TEST_COLOR, edgecolor="none", label="Test acc"),
        Patch(facecolor=PURITY_COLOR, edgecolor="none", label=purity_label(requested_k)),
        Patch(facecolor="#d0d0d0", edgecolor="none", label="Normal"),
        Patch(facecolor="#d0d0d0", edgecolor="black", hatch="///", label=rf"$\mathcal{{L}}_{{rep}}$"),
    ]
    ax.legend(
        handles=legend_items,
        frameon=False,
        fontsize=9,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.22),
        handlelength=1.6,
        columnspacing=0.8,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a 3-panel reg10 purity/error figure for SVHN FFNN activations."
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--normal-runs-dir", type=Path, default=DEFAULT_NORMAL_RUNS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--device", default="")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--knn-test-chunk-size", type=int, default=1024)
    parser.add_argument("--knn-train-block-size", type=int, default=8192)
    parser.add_argument("--use-fp16-distance", action="store_true", default=False)
    parser.add_argument("--requested-k", type=int, default=5)
    parser.add_argument("--purity-cache-dir", type=Path, default=DEFAULT_PURITY_CACHE_DIR)
    parser.add_argument("--ffnn-pure-results", type=Path, default=DEFAULT_FFNN_PURE_RESULTS)
    parser.add_argument("--res-pure-results", type=Path, default=DEFAULT_RES_PURE_RESULTS)
    parser.add_argument(
        "--silu-history-json",
        type=Path,
        default=DEFAULT_SILU_HISTORY_JSON,
        help="JSON containing eval_history or metrics_history for the SiLU reg10 epoch curve.",
    )
    parser.add_argument("--tanh-reg10-override-json", type=Path, default=DEFAULT_TANH_REG10_OVERRIDE)
    parser.add_argument("--gate-stab-purity", type=Path, default=DEFAULT_GATE_STAB_PURITY)
    parser.add_argument("--purity-max-width", type=int, default=1024)
    parser.add_argument("--include-width-panel", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_slim_style(theme="light", serif=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    requested_k = normalize_metric_k_values([args.requested_k], default=[5])[0]
    purity_cache_dir = args.purity_cache_dir.resolve() if args.purity_cache_dir is not None else None

    reg10_metrics = collect_reg10_activation_metrics(
        runs_dir=args.runs_dir.resolve(),
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        knn_test_chunk_size=int(args.knn_test_chunk_size),
        knn_train_block_size=int(args.knn_train_block_size),
        use_fp16_distance=bool(args.use_fp16_distance),
        requested_k=int(requested_k),
        data_root=args.data_root.resolve(),
        purity_cache_dir=purity_cache_dir,
        tanh_override_json=args.tanh_reg10_override_json.resolve()
        if args.tanh_reg10_override_json is not None
        else None,
    )
    normal_metrics = collect_normal_activation_metrics(
        runs_dir=args.normal_runs_dir.resolve(),
        requested_k=int(requested_k),
    )
    background_rows = collect_background_scatter_rows(
        ffnn_results_path=args.ffnn_pure_results.resolve(),
        res_results_path=args.res_pure_results.resolve(),
        requested_k=int(requested_k),
    )
    history_rows, history_note = load_history_rows(
        args.silu_history_json.resolve() if args.silu_history_json is not None else None
    )
    purity_rows = load_gate_stab_purity_rows(
        args.gate_stab_purity.resolve(),
        max_width=int(args.purity_max_width),
    )

    if args.include_width_panel:
        fig, axes = plt.subplots(1, 4, figsize=(18.2, 4.2), constrained_layout=True)
        plot_scatter_panel(axes[0], reg10_metrics, background_rows, requested_k)
        plot_history_panel(axes[1], history_rows, history_note)
        plot_bar_panel(
            axes[2],
            reg10_metrics=reg10_metrics,
            normal_metrics=normal_metrics,
            requested_k=requested_k,
        )
        plot_purity_width_panel(
            axes[3],
            purity_rows,
            title=f"d) Width vs {purity_label(requested_k)}",
            ylabel=purity_label(requested_k),
        )
    else:
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(14.8, 4.2),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.0, 1.0, 2.0]},
        )
        plot_scatter_panel(axes[0], reg10_metrics, background_rows, requested_k)
        plot_history_panel(axes[1], history_rows, history_note)
        plot_bar_panel(
            axes[2],
            reg10_metrics=reg10_metrics,
            normal_metrics=normal_metrics,
            requested_k=requested_k,
        )

    fig.subplots_adjust(top=0.82)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    svg_path = args.output.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_reg10_purity_triptych] wrote {args.output}")


if __name__ == "__main__":
    main()
