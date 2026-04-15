from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Subset

from train_loss_decomposition import (
    build_loader,
    build_model_from_checkpoint_dict,
    compute_knn_information_decomposition,
    configure_runtime,
    load_base_datasets,
    maybe_subset_dataset,
    resolve_amp_dtype,
    resolve_device,
    write_records_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate kNN information decomposition on one checkpoint or a checkpoint directory."
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Path to a checkpoint .pt file or a directory containing epoch_*.pt checkpoints.",
    )
    parser.add_argument(
        "--probe-indices",
        type=Path,
        default=None,
        help="Path to probe_indices.json. Defaults to the activation directory sibling of checkpoints/.",
    )
    parser.add_argument("--k", type=int, default=15, help="k for leave-one-out kNN.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for evaluation, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size used to materialize probe representations.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional dataset root override when checkpoint config paths are stale.",
    )
    parser.add_argument(
        "--per-layer",
        dest="per_layer",
        action="store_true",
        default=True,
        help="Compute per-layer sign and magnitude kNN accuracies.",
    )
    parser.add_argument(
        "--no-per-layer",
        dest="per_layer",
        action="store_false",
        help="Skip per-layer kNN accuracies.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable autocast during representation extraction.",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="bf16",
        help="Autocast dtype when --amp is set.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path. For a checkpoint directory, defaults to knn_info_all.json inside that directory.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def save_csv(path: Path, payload: Any) -> None:
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        write_records_csv(path, payload["results"])
        return
    if isinstance(payload, dict):
        write_records_csv(path, [payload])
        return
    raise TypeError("CSV export expects a dict payload or a dict with a 'results' list")


def resolve_probe_indices_path(checkpoint_path: Path, override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    default_path = checkpoint_path.parent.parent / "probe_indices.json"
    if not default_path.exists():
        raise FileNotFoundError(f"Could not find probe indices at {default_path}")
    return default_path.resolve()


def checkpoint_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"epoch_(\d+)", path.stem)
    if match is not None:
        return (int(match.group(1)), path.name)
    return (10**9, path.name)


def resolve_checkpoint_paths(path: Path) -> list[Path]:
    resolved = path.resolve()
    if resolved.is_file():
        return [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {resolved}")
    checkpoint_paths = sorted(resolved.glob("epoch_*.pt"), key=checkpoint_sort_key)
    if not checkpoint_paths:
        raise FileNotFoundError(f"No epoch_*.pt checkpoints found in {resolved}")
    return checkpoint_paths


def load_probe_loader(
    *,
    checkpoint: dict[str, Any],
    probe_indices_path: Path,
    data_root_override: Path | None,
    batch_size: int,
    device: torch.device,
) -> tuple[Subset, Any]:
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing its training config")

    dataset_name = str(config["dataset"]).strip().lower()
    data_root = (
        data_root_override.resolve()
        if data_root_override is not None
        else Path(str(config["data_root"])).resolve()
    )
    train_subset = int(config["train_subset"]) if config.get("train_subset") is not None else None
    seed = int(config["seed"])

    train_ds, _test_ds, _input_dim = load_base_datasets(dataset_name, data_root)
    train_ds = maybe_subset_dataset(train_ds, train_subset, seed + 1)

    probe_payload = load_json(probe_indices_path)
    probe_indices = probe_payload.get("probe_indices")
    if not isinstance(probe_indices, list) or not probe_indices:
        raise ValueError(f"Expected non-empty 'probe_indices' list in {probe_indices_path}")
    probe_ds = Subset(train_ds, [int(index) for index in probe_indices])
    probe_loader = build_loader(
        dataset=probe_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        device=device,
        seed=seed + 404,
        prefetch_factor=None,
    )
    return probe_ds, probe_loader


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    probe_indices_path: Path,
    data_root_override: Path | None,
    k: int,
    device: torch.device,
    batch_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
    per_layer: bool,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict at {checkpoint_path}")

    model = build_model_from_checkpoint_dict(checkpoint).to(device).eval()
    probe_ds, probe_loader = load_probe_loader(
        checkpoint=checkpoint,
        probe_indices_path=probe_indices_path,
        data_root_override=data_root_override,
        batch_size=batch_size,
        device=device,
    )

    knn_info = compute_knn_information_decomposition(
        model=model,
        loader=probe_loader,
        device=device,
        num_classes=model.num_classes,
        k=k,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        per_layer=per_layer,
    )
    activation_dir = checkpoint_path.parent.parent
    result = {
        "checkpoint": str(checkpoint_path),
        "epoch": int(checkpoint.get("epoch", -1)),
        "activation": activation_dir.name,
        "probe_indices_path": str(probe_indices_path),
        "probe_examples": len(probe_ds),
        "k": k,
        **knn_info,
    }
    return result


def main() -> None:
    args = parse_args()
    checkpoint_paths = resolve_checkpoint_paths(args.checkpoint)
    device = resolve_device(args.device)
    configure_runtime(device, cudnn_benchmark=True)
    amp_dtype = resolve_amp_dtype(args.amp_dtype)
    amp_enabled = bool(args.amp and device.type == "cuda" and amp_dtype is not None)

    results: list[dict[str, Any]] = []
    for checkpoint_path in checkpoint_paths:
        probe_indices_path = resolve_probe_indices_path(checkpoint_path, args.probe_indices)
        result = evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            probe_indices_path=probe_indices_path,
            data_root_override=args.data_root,
            k=args.k,
            device=device,
            batch_size=args.batch_size,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            per_layer=args.per_layer,
        )
        results.append(result)

    if args.output is not None:
        output_path = args.output.resolve()
    elif len(checkpoint_paths) == 1:
        output_path = checkpoint_paths[0].with_suffix(".knn_info.json")
    else:
        output_path = args.checkpoint.resolve() / "knn_info_all.json"

    payload: Any = results[0] if len(results) == 1 else {
        "checkpoint_root": str(args.checkpoint.resolve()),
        "num_checkpoints": len(results),
        "results": results,
    }
    save_json(output_path, payload)
    save_csv(output_path.with_suffix(".csv"), payload)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
