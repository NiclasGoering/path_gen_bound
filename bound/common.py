from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from correlation_fig.common import build_dataset, write_json


@dataclass
class FoldExperimentSpec:
    family: str
    dataset: str
    activation: str
    subset_size: int
    seed: int
    J: int
    K_set: list[int]
    delta: float
    delta_prime: float
    fold_seed: int
    batch_size: int
    eval_batch_size: int
    max_epochs: int
    lr: float
    min_lr: float
    weight_decay: float
    optimizer: str
    momentum: float
    scheduler: str
    warmup_epochs: int
    label_smoothing: float
    no_amp: bool
    tanh_lr_scale: float
    knn_test_chunk_size: int
    knn_train_block_size: int
    num_workers: int
    ffnn_hidden_dim: int
    ffnn_depth: int
    resnet_pool_size: int
    vit_patch_size: int
    vit_embed_dim: int
    vit_depth: int
    vit_num_heads: int
    vit_mlp_ratio: float
    vit_dropout: float
    vit_token_indices: list[int] | None
    output_path: str


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping in {path}")
    return payload


def spec_to_json(spec: FoldExperimentSpec) -> str:
    return json.dumps(spec.__dict__, indent=2) + "\n"


def load_spec(path: Path) -> FoldExperimentSpec:
    return FoldExperimentSpec(**json.loads(path.read_text(encoding="utf-8")))


def parse_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def _resolve_subset_sizes(config: dict[str, Any], dataset: str, family: str) -> list[int]:
    dataset_full_size = len(build_dataset(dataset, family)[0])
    raw_subset_sizes = list(config["subset_sizes"])
    global_max_dataset_size = config.get("max_dataset_size")
    per_dataset_max_sizes = config.get("max_dataset_sizes", {})
    if global_max_dataset_size is not None:
        global_max_dataset_size = int(global_max_dataset_size)
    if not isinstance(per_dataset_max_sizes, dict):
        raise ValueError("max_dataset_sizes must be a mapping when provided")
    dataset_cap = per_dataset_max_sizes.get(dataset, global_max_dataset_size)
    if dataset_cap is not None:
        dataset_cap = int(dataset_cap)

    effective_subset_sizes: list[int] = []
    seen_subset_sizes: set[int] = set()
    for raw_subset_size in raw_subset_sizes:
        if isinstance(raw_subset_size, str) and raw_subset_size.strip().lower() in {
            "max_dataset_size",
            "max_dataset_sizes",
            "max",
            "full",
            "full_dataset",
            "full_dataset_size",
        }:
            requested_size = dataset_full_size
        else:
            requested_size = int(raw_subset_size)
        effective_size = min(requested_size, dataset_cap) if dataset_cap is not None else requested_size
        if effective_size not in seen_subset_sizes:
            seen_subset_sizes.add(effective_size)
            effective_subset_sizes.append(effective_size)
    return effective_subset_sizes


def expand_experiments(config: dict[str, Any]) -> list[FoldExperimentSpec]:
    output_dir = Path(str(config["output_json"])).with_suffix("")
    specs: list[FoldExperimentSpec] = []
    families = [str(item).lower() for item in config["families"]]
    datasets = [str(item).lower() for item in config["datasets"]]
    seeds = [int(item) for item in config["seeds"]]
    activations = [str(item).lower() for item in config["activations"]]
    profile_overrides = config.get("profile_overrides", {})
    if not isinstance(profile_overrides, dict):
        raise ValueError("profile_overrides must be a mapping when provided")

    default_k_set = [int(item) for item in config.get("K_set", [1, 3, 5, 7, 11, 15, 21])]

    for family in families:
        family_overrides = profile_overrides.get(family, {}) or {}
        if not isinstance(family_overrides, dict):
            raise ValueError(f"profile_overrides.{family} must be a mapping")
        for dataset in datasets:
            dataset_overrides = family_overrides.get(dataset, {}) or {}
            if not isinstance(dataset_overrides, dict):
                raise ValueError(f"profile_overrides.{family}.{dataset} must be a mapping")
            subset_sizes = _resolve_subset_sizes(config, dataset, family)
            for subset_size in subset_sizes:
                for seed in seeds:
                    for activation in activations:
                        stem = f"{family}_{dataset}_{subset_size}_{activation}_seed{seed}"
                        specs.append(
                            FoldExperimentSpec(
                                family=family,
                                dataset=dataset,
                                activation=activation,
                                subset_size=subset_size,
                                seed=seed,
                                J=int(dataset_overrides.get("J", config.get("J", 5))),
                                K_set=[int(item) for item in dataset_overrides.get("K_set", default_k_set)],
                                delta=float(dataset_overrides.get("delta", config.get("delta", 0.025))),
                                delta_prime=float(
                                    dataset_overrides.get("delta_prime", config.get("delta_prime", 0.025))
                                ),
                                fold_seed=int(dataset_overrides.get("fold_seed", config.get("fold_seed", 42))),
                                batch_size=int(dataset_overrides.get("batch_size", config["batch_size"])),
                                eval_batch_size=int(
                                    dataset_overrides.get("eval_batch_size", config["eval_batch_size"])
                                ),
                                max_epochs=int(dataset_overrides.get("max_epochs", config["max_epochs"])),
                                lr=float(dataset_overrides.get("lr", config["lr"])),
                                min_lr=float(dataset_overrides.get("min_lr", config.get("min_lr", 0.0))),
                                weight_decay=float(
                                    dataset_overrides.get("weight_decay", config["weight_decay"])
                                ),
                                optimizer=str(
                                    dataset_overrides.get("optimizer", config.get("optimizer", "adamw"))
                                ),
                                momentum=float(
                                    dataset_overrides.get("momentum", config.get("momentum", 0.9))
                                ),
                                scheduler=str(
                                    dataset_overrides.get("scheduler", config.get("scheduler", "none"))
                                ),
                                warmup_epochs=int(
                                    dataset_overrides.get("warmup_epochs", config.get("warmup_epochs", 0))
                                ),
                                label_smoothing=float(
                                    dataset_overrides.get(
                                        "label_smoothing", config.get("label_smoothing", 0.0)
                                    )
                                ),
                                no_amp=bool(config.get("no_amp", False)),
                                tanh_lr_scale=float(
                                    dataset_overrides.get("tanh_lr_scale", config["tanh_lr_scale"])
                                ),
                                knn_test_chunk_size=int(config["knn_test_chunk_size"]),
                                knn_train_block_size=int(config["knn_train_block_size"]),
                                num_workers=int(config.get("num_workers", 0)),
                                ffnn_hidden_dim=int(
                                    dataset_overrides.get("ffnn_hidden_dim", config["ffnn_hidden_dim"])
                                ),
                                ffnn_depth=int(dataset_overrides.get("ffnn_depth", config["ffnn_depth"])),
                                resnet_pool_size=int(
                                    dataset_overrides.get("resnet_pool_size", config["resnet_pool_size"])
                                ),
                                vit_patch_size=int(
                                    dataset_overrides.get("vit_patch_size", config["vit_patch_size"])
                                ),
                                vit_embed_dim=int(
                                    dataset_overrides.get("vit_embed_dim", config["vit_embed_dim"])
                                ),
                                vit_depth=int(dataset_overrides.get("vit_depth", config["vit_depth"])),
                                vit_num_heads=int(
                                    dataset_overrides.get("vit_num_heads", config["vit_num_heads"])
                                ),
                                vit_mlp_ratio=float(
                                    dataset_overrides.get("vit_mlp_ratio", config["vit_mlp_ratio"])
                                ),
                                vit_dropout=float(
                                    dataset_overrides.get("vit_dropout", config["vit_dropout"])
                                ),
                                vit_token_indices=(
                                    [int(item) for item in dataset_overrides["vit_token_indices"]]
                                    if dataset_overrides.get("vit_token_indices") is not None
                                    else [int(item) for item in config["vit_token_indices"]]
                                    if config.get("vit_token_indices") is not None
                                    else None
                                ),
                                output_path=str(output_dir / "runs" / f"{stem}.json"),
                            )
                        )
    return specs


def kl_bernoulli(q: float, p: float) -> float:
    if q <= 0.0:
        return -math.log(max(1.0 - p, 1e-15))
    if q >= 1.0:
        return -math.log(max(p, 1e-15))
    if p <= 0.0 or p >= 1.0:
        return float("inf")
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inv_plus(q: float, c: float, tol: float = 1e-9) -> float:
    if c <= 0.0:
        return q
    lo, hi = q, 1.0 - 1e-12
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if kl_bernoulli(q, mid) <= c:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def compute_fold_bound(
    R_hat: float,
    D_hat: float,
    Delta_hat: float,
    n_j: int,
    m: int,
    K_size: int,
    J: int,
    delta: float,
    delta_prime: float,
) -> tuple[float, float, float, float]:
    c_j = (math.log(2.0 * K_size * J / delta) + math.log(n_j + 1.0)) / n_j
    c_m = (math.log(J / delta_prime) + math.log(m + 1.0)) / m
    B_q1 = kl_inv_plus(R_hat, c_j)
    B_q2 = kl_inv_plus(D_hat, c_j)
    B_q3 = kl_inv_plus(Delta_hat, c_m)
    return min(B_q1 + B_q2 + B_q3, 1.0), B_q1, B_q2, B_q3


def compute_fold_budgets(
    n_j: int,
    m: int,
    K_size: int,
    J: int,
    delta: float,
    delta_prime: float,
) -> tuple[float, float]:
    c_j = (math.log(2.0 * K_size * J / delta) + math.log(n_j + 1.0)) / n_j
    c_m = (math.log(J / delta_prime) + math.log(m + 1.0)) / m
    return c_j, c_m


def make_folds(n: int, J: int, seed: int) -> list[np.ndarray]:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    fold_sizes = [n // J] * J
    for i in range(n % J):
        fold_sizes[i] += 1
    folds: list[np.ndarray] = []
    start = 0
    for size in fold_sizes:
        folds.append(perm[start : start + size])
        start += size
    return folds


@torch.no_grad()
def knn_predict(
    ref_feats: torch.Tensor,
    ref_labels: torch.Tensor,
    query_feats: torch.Tensor,
    k: int,
    num_classes: int,
    batch_size: int = 256,
    train_block_size: int | None = None,
) -> torch.Tensor:
    if ref_feats.ndim != 2 or query_feats.ndim != 2:
        raise ValueError("ref_feats and query_feats must be rank-2 tensors")
    if ref_feats.shape[1] != query_feats.shape[1]:
        raise ValueError("ref_feats and query_feats must have matching feature dimension")

    effective_k = max(1, min(int(k), int(ref_feats.shape[0])))
    ref_device = ref_feats.device
    ref_f = ref_feats.to(dtype=torch.float64)
    query_f = query_feats.to(device=ref_device, dtype=torch.float64)
    ref_labels = ref_labels.to(device=ref_device, dtype=torch.long)
    ref_norm = (ref_f**2).sum(dim=1)
    block_size = int(train_block_size) if train_block_size is not None else int(ref_feats.shape[0])
    block_size = max(1, block_size)

    preds = torch.empty(query_feats.shape[0], dtype=torch.long, device=ref_device)
    for s in range(0, query_feats.shape[0], batch_size):
        e = min(s + batch_size, query_feats.shape[0])
        q = query_f[s:e]
        q_norm = (q**2).sum(dim=1, keepdim=True)
        best_dists = torch.full((e - s, effective_k), float("inf"), device=ref_device, dtype=torch.float64)
        best_labels = torch.zeros((e - s, effective_k), device=ref_device, dtype=torch.long)
        for block_start in range(0, ref_f.shape[0], block_size):
            block_end = min(block_start + block_size, ref_f.shape[0])
            block_ref = ref_f[block_start:block_end]
            block_norm = ref_norm[block_start:block_end]
            dists = q_norm + block_norm.unsqueeze(0) - 2.0 * (q @ block_ref.T)
            block_labels = ref_labels[block_start:block_end].unsqueeze(0).expand(e - s, -1)

            merged_dists = torch.cat([best_dists, dists], dim=1)
            merged_labels = torch.cat([best_labels, block_labels], dim=1)
            sorted_dists, sort_idx = torch.sort(merged_dists, dim=1, stable=True)
            sorted_labels = merged_labels.gather(1, sort_idx)
            best_dists = sorted_dists[:, :effective_k]
            best_labels = sorted_labels[:, :effective_k]

        knn_labels = best_labels
        votes = torch.zeros(e - s, num_classes, device=ref_device, dtype=torch.int32)
        votes.scatter_add_(1, knn_labels, torch.ones_like(knn_labels, dtype=torch.int32))
        preds[s:e] = votes.argmax(dim=1)
    return preds
