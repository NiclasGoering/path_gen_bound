from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "correlation_fig"))
from slim_plotter import apply

from run import (
    FFNN,
    default_knn_train_chunk_size,
    get_dataloaders,
    get_dataset_config,
    get_popcount_lut,
    pack_sign_codes,
)


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_JSON = THIS_DIR / "outputs_silusvhn2" / "results.json"
DEFAULT_CHECKPOINT_DIR = THIS_DIR / "outputs_silusvhn2" / "model_checkpoints"
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs_silusvhn2"
DEFAULT_CACHE_JSON = DEFAULT_OUTPUT_DIR / "codebook_collapse_metrics.json"
DEFAULT_SUPPLEMENTARY_JSON = DEFAULT_OUTPUT_DIR / "supplementary_metrics.json"
DEFAULT_DEPTHS = list(range(1, 13))
COMPLETE_STATUSES = {"complete", "done", "ok"}


def make_depth_colors(depths: list[int]) -> dict[int, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("inferno")
    if len(depths) == 1:
        return {depths[0]: cmap(0.7)}
    values = np.linspace(0.12, 0.92, len(depths))
    return {depth: cmap(value) for depth, value in zip(depths, values, strict=True)}


def load_results_rows(path: Path | None) -> list[dict[str, object]]:
    if path is None or not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("results", [])
        if not rows:
            rows = next((value for value in payload.values() if isinstance(value, list)), [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list-like results in {path}")
    return [row for row in rows if isinstance(row, dict)]


def load_supplementary_rows(path: Path | None) -> list[dict[str, object]]:
    return load_results_rows(path)


def infer_subsets(results_rows: list[dict[str, object]]) -> tuple[int | None, int | None]:
    train_counts = [int(row["n_train"]) for row in results_rows if row.get("n_train") is not None]
    test_counts = [int(row["n_test"]) for row in results_rows if row.get("n_test") is not None]
    train_subset = int(round(float(np.median(train_counts)))) if train_counts else None
    test_subset = int(round(float(np.median(test_counts)))) if test_counts else None
    return train_subset, test_subset


def collect_targets(
    checkpoint_dir: Path,
    results_rows: list[dict[str, object]],
    *,
    depths: list[int],
    widths: list[int] | None,
    min_test_acc: float,
) -> list[dict[str, object]]:
    results_by_key = {
        (int(row["depth"]), int(row["width"])): row
        for row in results_rows
        if (row.get("status") is None or str(row.get("status", "")).lower() in COMPLETE_STATUSES)
    }

    checkpoint_paths = sorted(checkpoint_dir.glob("d*_w*.pt"))
    targets = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(checkpoint, dict):
            continue
        depth = int(checkpoint["depth"])
        width = int(checkpoint["width"])
        if depth not in depths:
            continue
        if widths is not None and width not in widths:
            continue
        row = results_by_key.get((depth, width))
        if row is not None and row.get("test_acc") is not None and float(row["test_acc"]) < min_test_acc:
            continue
        targets.append(
            {
                "depth": depth,
                "width": width,
                "checkpoint_path": str(checkpoint_path),
                "dataset": str(checkpoint.get("dataset", "svhn")).lower(),
                "activation": str(checkpoint.get("activation", "silu")).lower(),
                "input_dim": int(checkpoint.get("input_dim", get_dataset_config("svhn")["input_dim"])),
                "num_classes": int(checkpoint.get("num_classes", 10)),
            }
        )
    return targets


def extract_packed_sign_codes(
    model: FFNN,
    loader,
    *,
    device: torch.device,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    model.eval()
    packed_batches = []
    label_batches = []
    total_bits = None
    sign_from_pre_activation = model.activation_name in {"silu", "gelu", "tanh"}

    with torch.inference_mode():
        for inputs, targets in loader:
            hidden = inputs.to(device, non_blocking=True).view(inputs.size(0), -1)
            layer_signs = []
            for layer in model.hidden_layers:
                pre = layer(hidden)
                hidden = model.activation(pre)
                sign_source = pre if sign_from_pre_activation else hidden
                signs = torch.sign(sign_source)
                signs[signs == 0] = 1
                layer_signs.append(signs.to(torch.int8))

            if mode == "last":
                sign_codes = layer_signs[-1]
            elif mode == "full":
                sign_codes = torch.cat(layer_signs, dim=1)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            if total_bits is None:
                total_bits = int(sign_codes.size(1))
            packed_batches.append(pack_sign_codes(sign_codes).cpu())
            label_batches.append(targets.cpu())

    if total_bits is None:
        raise RuntimeError("No data extracted")
    return torch.cat(packed_batches, dim=0), torch.cat(label_batches, dim=0), total_bits


def packed_sign_knn_accuracy(
    train_packed: torch.Tensor,
    train_labels: torch.Tensor,
    test_packed: torch.Tensor,
    test_labels: torch.Tensor,
    *,
    device: torch.device,
    k: int,
    batch_size: int,
    train_chunk_size: int | None,
) -> float:
    device = torch.device(device)
    train_packed = train_packed.to(device=device, dtype=torch.uint8, non_blocking=True)
    test_packed = test_packed.to(device=device, dtype=torch.uint8, non_blocking=True)
    train_labels = train_labels.to(device=device, non_blocking=True)
    test_labels = test_labels.to(device=device, non_blocking=True)

    packed_dim = int(train_packed.size(1))
    if train_chunk_size is None:
        train_chunk_size = default_knn_train_chunk_size(batch_size, packed_dim)
    train_chunk_size = max(int(train_chunk_size), k)
    popcount_lut = get_popcount_lut(device)
    correct = 0

    for start in range(0, test_packed.size(0), batch_size):
        batch = test_packed[start:start + batch_size]
        best_dists = None
        best_labels = None

        for offset in range(0, train_packed.size(0), train_chunk_size):
            train_chunk = train_packed[offset:offset + train_chunk_size]
            xor = torch.bitwise_xor(batch[:, None, :], train_chunk[None, :, :])
            dists = popcount_lut[xor.long()].sum(dim=-1, dtype=torch.int32)
            chunk_labels = train_labels[offset:offset + train_chunk.size(0)].unsqueeze(0).expand(batch.size(0), -1)

            if best_dists is None:
                merged_dists = dists
                merged_labels = chunk_labels
            else:
                merged_dists = torch.cat([best_dists, dists], dim=1)
                merged_labels = torch.cat([best_labels, chunk_labels], dim=1)

            best_dists, topk_idx = merged_dists.topk(k, dim=1, largest=False)
            best_labels = merged_labels.gather(1, topk_idx)

        pred = torch.mode(best_labels, dim=1).values
        correct += (pred == test_labels[start:start + batch_size]).sum().item()

    return correct / max(int(test_packed.size(0)), 1)


def compute_codebook_metrics(packed_codes: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict[str, float]:
    packed_np = packed_codes.numpy()
    labels_np = labels.numpy().astype(np.int64, copy=False)

    _, inverse = np.unique(packed_np, axis=0, return_inverse=True)
    n_codes = int(inverse.max()) + 1 if inverse.size else 0
    counts = np.zeros((n_codes, num_classes), dtype=np.int32)
    np.add.at(counts, (inverse, labels_np), 1)
    code_sizes = counts.sum(axis=1)
    dominant = counts.max(axis=1) if n_codes else np.zeros(0, dtype=np.int32)
    mean_purity = float(dominant.sum() / max(code_sizes.sum(), 1))
    return {
        "n_distinct_codes": n_codes,
        "code_ratio": float(n_codes / max(int(labels.size(0)), 1)),
        "mean_code_purity": mean_purity,
    }


def load_cache(path: Path) -> dict[tuple[str, int, int], dict[str, object]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return {}
    cached = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = (str(row["mode"]), int(row["depth"]), int(row["width"]))
        cached[key] = row
    return cached


def save_cache(path: Path, cache: dict[tuple[str, int, int], dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [cache[key] for key in sorted(cache)]
    path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")


def compute_metrics(
    *,
    targets: list[dict[str, object]],
    modes: list[str],
    cache_path: Path,
    train_subset: int | None,
    test_subset: int | None,
    batch_size: int,
    num_workers: int,
    knn_k: int,
    knn_batch_size: int,
    knn_train_chunk_size: int | None,
    device: torch.device,
    force: bool,
) -> list[dict[str, object]]:
    if not targets:
        return []

    cache = load_cache(cache_path)
    sample_target = targets[0]
    _, test_loader, train_eval_loader = get_dataloaders(
        sample_target["dataset"],
        batch_size,
        train_subset=train_subset,
        test_subset=test_subset,
        num_workers=num_workers,
    )

    for target in targets:
        checkpoint = torch.load(target["checkpoint_path"], map_location="cpu")
        model = FFNN(
            target["depth"],
            target["width"],
            activation=target["activation"],
            input_dim=target["input_dim"],
            num_classes=target["num_classes"],
        )
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict)
        model.to(device)

        for mode in modes:
            key = (mode, int(target["depth"]), int(target["width"]))
            if not force and key in cache:
                continue

            train_packed, train_labels, code_dim = extract_packed_sign_codes(
                model,
                train_eval_loader,
                device=device,
                mode=mode,
            )
            test_packed, test_labels, _ = extract_packed_sign_codes(
                model,
                test_loader,
                device=device,
                mode=mode,
            )

            codebook = compute_codebook_metrics(train_packed, train_labels, int(target["num_classes"]))
            sign_knn = packed_sign_knn_accuracy(
                train_packed,
                train_labels,
                test_packed,
                test_labels,
                device=device,
                k=knn_k,
                batch_size=knn_batch_size,
                train_chunk_size=knn_train_chunk_size,
            )

            row = {
                "mode": mode,
                "depth": int(target["depth"]),
                "width": int(target["width"]),
                "code_dim": int(code_dim),
                "sign_knn_test_acc": float(sign_knn),
                **codebook,
                "checkpoint_path": str(target["checkpoint_path"]),
            }
            cache[key] = row
            save_cache(cache_path, cache)
            print(
                f"{mode:>4s} d={target['depth']:>2d} w={target['width']:>4d}: "
                f"dim={code_dim}, codes/n={row['code_ratio']:.4f}, "
                f"purity={row['mean_code_purity']:.4f}, sign-kNN={sign_knn:.4f}",
                flush=True,
            )

        model.to("cpu")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return [cache[key] for key in sorted(cache)]


def plot_combined_figure(
    rows: list[dict[str, object]],
    supplementary_rows: list[dict[str, object]],
    *,
    depths: list[int],
    output_dir: Path,
) -> None:
    supplementary_lookup = {
        (int(row["depth"]), int(row["width"])): row
        for row in supplementary_rows
        if row.get("nc1_sw_over_sb") is not None
        and (row.get("status") is None or str(row.get("status", "")).lower() in COMPLETE_STATUSES)
    }

    widths = sorted({
        int(row["width"])
        for row in rows
        if int(row["depth"]) in depths
    })
    if not widths:
        raise ValueError("No extracted codebook rows available to plot")

    plot_depths = list(depths)
    depth_colors = make_depth_colors(plot_depths)
    fig, axes = plt.subplots(1, 5, figsize=(20.4, 3.6))
    fig.subplots_adjust(left=0.05, right=0.995, bottom=0.2, top=0.9, wspace=0.32)
    panel_specs = [
        ("last", "code_ratio", "(a) Distinct codes / $n$ (last layer)", "Distinct codes / $n$", (0.0, 1.05)),
        ("full", "code_ratio", "(b) Distinct codes / $n$ (all layers)", "Distinct codes / $n$", (0.0, 1.05)),
    ]

    for ax, (mode, metric, title, ylabel, ylim) in zip(axes[:2], panel_specs, strict=True):
        for depth in plot_depths:
            depth_rows = sorted(
                (
                    row
                    for row in rows
                    if str(row["mode"]) == mode and int(row["depth"]) == depth
                ),
                key=lambda row: int(row["width"]),
            )
            if not depth_rows:
                continue
            xs = [int(row["width"]) for row in depth_rows]
            ys = [float(row[metric]) for row in depth_rows]
            ax.plot(
                xs,
                ys,
                color=depth_colors[depth],
                linewidth=1.8,
                marker="o",
                markersize=3.6,
                label=f"d={depth}",
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([str(width) for width in widths], rotation=45)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Width", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax = axes[2]
    ax_right = ax.twinx()
    collapse_depth = 8
    collapse_rows = sorted(
        (
            row
            for row in rows
            if str(row["mode"]) == "last" and int(row["depth"]) == collapse_depth
        ),
        key=lambda row: int(row["width"]),
    )
    collapse_widths = [int(row["width"]) for row in collapse_rows]
    collapse_codes = [float(row["code_ratio"]) for row in collapse_rows]
    collapse_sign_knn = [float(row["sign_knn_test_acc"]) for row in collapse_rows]
    ax.plot(
        collapse_widths,
        collapse_codes,
        color="#1F4E8C",
        linewidth=2.1,
        marker="o",
        markersize=4.0,
        label=r"Distinct codes / $n$",
    )
    ax_right.plot(
        collapse_widths,
        collapse_sign_knn,
        color="#C73E1D",
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=4.0,
        label="Sign-kNN acc.",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(collapse_widths)
    ax.set_xticklabels([str(width) for width in collapse_widths], rotation=45)
    ax.set_xlabel("Width", fontsize=9)
    ax.set_ylabel(r"Distinct codes / $n$", fontsize=9, color="#1F4E8C")
    ax_right.set_ylabel("Sign-kNN acc.", fontsize=9, color="#C73E1D")
    ax.set_title("(c) Depth-8 collapse vs. accuracy", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax_right.set_ylim(0.0, 0.95)
    ax.tick_params(labelsize=8, axis="y", colors="#1F4E8C")
    ax_right.tick_params(labelsize=8, axis="y", colors="#C73E1D")
    ax.spines["top"].set_visible(False)
    ax_right.spines["top"].set_visible(False)
    left_handles, left_labels = ax.get_legend_handles_labels()
    right_handles, right_labels = ax_right.get_legend_handles_labels()
    ax.legend(left_handles + right_handles, left_labels + right_labels, fontsize=6.5, loc="best")

    ax = axes[3]
    nc1_depth = 8
    xs = []
    ys = []
    for width in widths:
        row = supplementary_lookup.get((nc1_depth, width))
        if row is None:
            continue
        xs.append(width)
        ys.append(float(row["nc1_sw_over_sb"]))
    if xs:
        ax.plot(
            xs,
            ys,
            color=depth_colors.get(nc1_depth, plt.get_cmap("inferno")(0.7)),
            linewidth=2.0,
            marker="o",
            markersize=3.8,
            label=f"d={nc1_depth}",
        )
    ax.axhline(0.1, color="#555555", linestyle="--", linewidth=1.0, label="NC threshold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs if xs else widths)
    ax.set_xticklabels([str(width) for width in (xs if xs else widths)], rotation=45)
    ax.set_xlabel("Width", fontsize=9)
    ax.set_ylabel("NC1: $S_W / S_B$", fontsize=9)
    ax.set_title("(d) NC1 at depth 8", fontsize=10)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.5, loc="best")

    ax = axes[4]
    scatter_xs = []
    scatter_ys = []
    scatter_colors = []
    for depth in plot_depths:
        for width in widths:
            collapse_row = next(
                (
                    row for row in rows
                    if str(row["mode"]) == "last"
                    and int(row["depth"]) == depth
                    and int(row["width"]) == width
                ),
                None,
            )
            supplementary_row = supplementary_lookup.get((depth, width))
            if collapse_row is None or supplementary_row is None:
                continue
            epsilon_1 = supplementary_row.get("epsilon_1")
            code_ratio = collapse_row.get("code_ratio")
            if epsilon_1 is None or code_ratio is None:
                continue
            epsilon_1 = float(epsilon_1)
            code_ratio = float(code_ratio)
            if epsilon_1 <= 0.0:
                continue
            scatter_xs.append(epsilon_1)
            scatter_ys.append(code_ratio)
            scatter_colors.append(depth_colors[depth])

    ax.scatter(
        scatter_xs,
        scatter_ys,
        c=scatter_colors,
        s=24,
        alpha=0.9,
        linewidths=0.0,
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"$\varepsilon_1$", fontsize=9)
    ax.set_ylabel(r"Distinct codes / $n$", fontsize=9)
    ax.set_title(r"(e) Collapse vs. $\varepsilon_1$", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, fontsize=5.5, ncol=3, loc="upper left")

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "codebook_collapse_last_layer.pdf"
    svg_path = output_dir / "codebook_collapse_last_layer.svg"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path}", flush=True)
    print(f"Saved {svg_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract sign-code metrics from gate_stab checkpoints and plot codebook-collapse figures.")
    parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--supplementary-json", type=Path, default=DEFAULT_SUPPLEMENTARY_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-json", type=Path, default=DEFAULT_CACHE_JSON)
    parser.add_argument("--modes", type=str, nargs="+", default=["last", "full"], choices=["last", "full"])
    parser.add_argument("--depths", type=int, nargs="+", default=DEFAULT_DEPTHS)
    parser.add_argument("--widths", type=int, nargs="+", default=None)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--test-subset", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--knn-batch-size", type=int, default=128)
    parser.add_argument("--knn-train-chunk-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-test-acc", type=float, default=0.25)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--max-models", type=int, default=None)
    args = parser.parse_args()

    apply(theme="light", serif=True)

    results_rows = load_results_rows(args.results_json)
    supplementary_rows = load_supplementary_rows(args.supplementary_json)
    inferred_train_subset, inferred_test_subset = infer_subsets(results_rows)
    train_subset = args.train_subset if args.train_subset is not None else inferred_train_subset
    test_subset = args.test_subset if args.test_subset is not None else inferred_test_subset

    if args.plot_only:
        rows = [row for row in load_cache(args.cache_json).values()]
        if not rows:
            raise ValueError(f"No cached extraction rows found in {args.cache_json}")
        print(f"Loaded {len(rows)} cached extraction rows from {args.cache_json}", flush=True)
    else:
        targets = collect_targets(
            args.checkpoints_dir,
            results_rows,
            depths=list(args.depths),
            widths=list(args.widths) if args.widths is not None else None,
            min_test_acc=float(args.min_test_acc),
        )
        if args.max_models is not None:
            targets = targets[: int(args.max_models)]
        if not targets:
            raise ValueError("No checkpoints selected for extraction")

        print(
            f"Selected {len(targets)} checkpoints, modes={args.modes}, "
            f"train_subset={train_subset}, test_subset={test_subset}, device={args.device}",
            flush=True,
        )

        rows = compute_metrics(
            targets=targets,
            modes=list(args.modes),
            cache_path=args.cache_json,
            train_subset=train_subset,
            test_subset=test_subset,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            knn_k=int(args.knn_k),
            knn_batch_size=int(args.knn_batch_size),
            knn_train_chunk_size=args.knn_train_chunk_size,
            device=torch.device(args.device),
            force=bool(args.force),
        )

    plot_combined_figure(rows, supplementary_rows, depths=list(args.depths), output_dir=args.output_dir)


if __name__ == "__main__":
    main()
