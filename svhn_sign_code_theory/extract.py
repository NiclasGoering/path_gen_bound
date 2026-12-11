from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    DEFAULT_ANALYSIS_SUBSET,
    DEFAULT_EXTRACT_BATCH_SIZE,
    DEFAULT_SEED,
    DEPTHS,
    RESULTS_DIR,
    TRAIN_SAMPLES,
    WIDTHS,
    analysis_subset_index_path,
    clear_cuda,
    code_path,
    config_key,
    ensure_dirs,
    extract_sign_codes_and_magnitudes,
    get_dataset_labels,
    get_device,
    get_or_create_stratified_subset_indices,
    get_selected_configs,
    get_svhn_datasets,
    get_svhn_loaders,
    load_model_from_checkpoint,
    save_extraction_bundle,
    save_json,
    set_seed,
    should_subsample_train_codes,
)


RESULTS_PATH = RESULTS_DIR / "extraction_results.json"


def build_loader_from_dataset(dataset, batch_size: int, shuffle: bool = False):
    num_workers = min(8, __import__("os").cpu_count() or 1)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    return torch.utils.data.DataLoader(
        dataset,
        **kwargs,
    )


def main() -> None:
    ensure_dirs()
    set_seed(DEFAULT_SEED, deterministic=False)
    device = get_device()
    selected_configs = get_selected_configs()
    print(f"[extract] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    train_set, test_set = get_svhn_datasets()
    train_labels = get_dataset_labels(train_set)
    analysis_indices = get_or_create_stratified_subset_indices(
        train_labels,
        subset_size=DEFAULT_ANALYSIS_SUBSET,
        path=analysis_subset_index_path(),
        seed=DEFAULT_SEED,
    )

    summary: dict[str, object] = {
        "meta": {
            "analysis_subset_size": int(DEFAULT_ANALYSIS_SUBSET),
            "analysis_subset_index_file": str(analysis_subset_index_path().relative_to(SCRIPT_DIR)),
            "seed": DEFAULT_SEED,
        }
    }

    for depth, width in selected_configs:
            key = config_key(depth, width)
            train_out = code_path(depth, width, "train")
            test_out = code_path(depth, width, "test")
            if train_out.exists() and test_out.exists():
                print(f"[extract] skipping {key}; codes already exist")
                continue

            try:
                model, payload = load_model_from_checkpoint(depth, width, device)
            except FileNotFoundError:
                print(f"[extract] missing checkpoint for {key}; skipping", flush=True)
                continue

            use_subset = should_subsample_train_codes(depth, width)
            train_dataset = Subset(train_set, analysis_indices.tolist()) if use_subset else train_set
            train_loader = build_loader_from_dataset(train_dataset, batch_size=DEFAULT_EXTRACT_BATCH_SIZE, shuffle=False)
            test_loader = build_loader_from_dataset(test_set, batch_size=DEFAULT_EXTRACT_BATCH_SIZE, shuffle=False)

            print(f"[extract] extracting {key} train={'subset' if use_subset else 'full'}", flush=True)
            train_bundle = extract_sign_codes_and_magnitudes(model, train_loader, device)
            test_bundle = extract_sign_codes_and_magnitudes(model, test_loader, device)

            metadata = {
                "depth": depth,
                "width": width,
                "train_split": "analysis_subset" if use_subset else "full_train",
                "train_num_samples": int(train_bundle.labels.shape[0]),
                "test_num_samples": int(test_bundle.labels.shape[0]),
                "analysis_subset_size": int(DEFAULT_ANALYSIS_SUBSET),
                "used_analysis_subset": bool(use_subset),
                "checkpoint_best_test_acc": float(payload.get("best_test_acc", float("nan"))),
            }
            save_extraction_bundle(train_out, train_bundle, metadata)
            save_extraction_bundle(test_out, test_bundle, metadata)
            summary[key] = metadata
            save_json(RESULTS_PATH, summary)
            clear_cuda()


if __name__ == "__main__":
    main()
