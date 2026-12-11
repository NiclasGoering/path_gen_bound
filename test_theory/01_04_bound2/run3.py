#!/usr/bin/env python3
"""
Gate-domination grid experiment with corrected theory bookkeeping.

This script trains a depth x width grid and measures:
  - exact epsilon_1 = P[f != gate-only]
  - exact epsilon_2 = P[gate-only != surrogate-voting gate-kNN]
  - exact error-chain gap against surrogate-voting gate-kNN
  - assumption-based sub-Gaussian epsilon_1 bound
  - exact majority-stability upper bound for epsilon_2
  - separate label-voting correction terms

Important:
  - The epsilon_1 concentration bound is reported explicitly as an
    assumption-based quantity under a user-specified rho_m value.
  - The D* quantity is reported only as a heuristic scaling law.
  - Label-voting gate-kNN is tracked separately from the exact surrogate-voting
    classifier used in the theorem.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class FFNN(nn.Module):
    def __init__(self, dim_in: int, n_cls: int, depth: int, width: int):
        super().__init__()
        self.depth = depth
        self.width = width
        layers = []
        d = dim_in
        for _ in range(depth):
            layers.append(nn.Linear(d, width))
            d = width
        self.hidden = nn.ModuleList(layers)
        self.head = nn.Linear(width, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.flatten(1)
        for layer in self.hidden:
            h = torch.relu(layer(h))
        return self.head(h)

    @torch.no_grad()
    def forward_with_cache(self, x: torch.Tensor) -> dict[str, Any]:
        h = x.flatten(1)
        preacts = []
        for layer in self.hidden:
            z = layer(h)
            preacts.append(z)
            h = torch.relu(z)
        return {"preacts": preacts, "logits": self.head(h)}


DS = {
    "cifar10": dict(
        cls=datasets.CIFAR10,
        C=10,
        dim=3072,
        tr_kw={"train": True},
        te_kw={"train": False},
        tf=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.262)),
            ]
        ),
    ),
    "svhn": dict(
        cls=datasets.SVHN,
        C=10,
        dim=3072,
        tr_kw={"split": "train"},
        te_kw={"split": "test"},
        tf=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197)),
            ]
        ),
    ),
}


def make_loaders(name: str, bs: int, data_dir: str) -> tuple[DataLoader, DataLoader, DataLoader, int, int]:
    spec = DS[name]
    num_workers = min(8, max(1, (torch.get_num_threads() or 1)))
    kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    train_ds = spec["cls"](data_dir, download=True, transform=spec["tf"], **spec["tr_kw"])
    test_ds = spec["cls"](data_dir, download=True, transform=spec["tf"], **spec["te_kw"])
    return (
        DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=False, **kwargs),
        DataLoader(train_ds, batch_size=bs, shuffle=False, drop_last=False, **kwargs),
        DataLoader(test_ds, batch_size=bs, shuffle=False, drop_last=False, **kwargs),
        len(train_ds),
        len(test_ds),
    )


def train_model(
    model: FFNN,
    loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    wd: float,
    dev: torch.device,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    best_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                assert scaler is not None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
        sch.step()
        if epoch == epochs or epoch % 25 == 0:
            acc = accuracy(model, test_loader, dev)
            if acc >= best_acc:
                best_acc = acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return best_acc


@torch.no_grad()
def accuracy(model: FFNN, loader: DataLoader, dev: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        correct += int((model(x).argmax(1) == y).sum().item())
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def extract(model: FFNN, loader: DataLoader, dev: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    gates: list[np.ndarray] = []
    mags: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(dev, non_blocking=True)
        cache = model.forward_with_cache(x)
        z = cache["preacts"][-1].float()
        gates.append((z > 0).cpu().numpy().astype(np.float32))
        mags.append(z.abs().cpu().numpy().astype(np.float32))
        logits.append(cache["logits"].float().cpu().numpy().astype(np.float32))
        labels.append(y.numpy().astype(np.int64))
    return (
        np.concatenate(gates, axis=0),
        np.concatenate(mags, axis=0),
        np.concatenate(logits, axis=0),
        np.concatenate(labels, axis=0),
    )


def gpu_knn(train_gates: np.ndarray, query_gates: np.ndarray, k: int, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.from_numpy(train_gates.astype(np.float32)).to(dev)
    train_ones = train.sum(1)
    n_query = query_gates.shape[0]
    k_eff = min(k, train_gates.shape[0])
    idx_out = np.empty((n_query, k_eff), dtype=np.int64)
    dist_out = np.empty((n_query, k_eff), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_query, chunk):
            query = torch.from_numpy(query_gates[start : start + chunk].astype(np.float32)).to(dev)
            distances = query.sum(1, keepdim=True) + train_ones.unsqueeze(0) - 2.0 * (query @ train.T)
            distances = distances.round()
            vals, idx = distances.topk(k_eff, dim=1, largest=False)
            idx_out[start : start + query.shape[0]] = idx.cpu().numpy()
            dist_out[start : start + query.shape[0]] = vals.cpu().numpy()
    return idx_out, dist_out


def majority_vote(rows: np.ndarray, n_cls: int) -> np.ndarray:
    preds = np.empty(rows.shape[0], dtype=np.int64)
    for i, row in enumerate(rows):
        preds[i] = int(np.bincount(row, minlength=n_cls).argmax())
    return preds


def parse_int_list(text: str) -> list[int]:
    return [int(token.strip()) for token in text.split(",") if token.strip()]


def format_int_list(values: list[int]) -> str:
    return ",".join(str(v) for v in values)


def estimate_config_cost(depth: int, width: int, epochs: int) -> int:
    return int(max(depth, 1) * width * width * max(epochs, 1))


def shard_configs(configs: list[tuple[int, int]], num_shards: int, epochs: int) -> list[list[tuple[int, int]]]:
    shards: list[list[tuple[int, int]]] = [[] for _ in range(num_shards)]
    loads = [0 for _ in range(num_shards)]
    for depth, width in sorted(configs, key=lambda item: estimate_config_cost(item[0], item[1], epochs), reverse=True):
        shard_idx = min(range(num_shards), key=lambda idx: loads[idx])
        shards[shard_idx].append((depth, width))
        loads[shard_idx] += estimate_config_cost(depth, width, epochs)
    for shard in shards:
        shard.sort()
    return shards


def config_key(dataset: str, depth: int, width: int) -> str:
    return f"{dataset}_L{depth}_D{width}"


def resolve_grid(depths_text: str, widths_text: str, grid_preset: str) -> tuple[list[int], list[int]]:
    if grid_preset == "standard":
        return parse_int_list(depths_text), parse_int_list(widths_text)
    if grid_preset == "fine":
        return [1, 2, 3, 4, 5, 6, 8, 10, 12], [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    if grid_preset == "depth":
        return [1, 2, 3, 4, 5, 6, 8, 10, 12, 14], [64, 128, 256, 512, 1024]
    if grid_preset == "width":
        return [1, 2, 3, 4, 6, 8, 10], [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]
    raise ValueError(f"Unknown --grid-preset '{grid_preset}'")


def load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, cls=NpEnc), encoding="utf-8")


def finite_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")


def validate_args(args: argparse.Namespace) -> None:
    if not (0.0 < args.delta < 1.0):
        raise ValueError("--delta must lie in (0, 1).")
    if args.rho_m_assumed <= -1.0:
        raise ValueError("--rho-m-assumed must be greater than -1.")
    if args.nu_floor <= 0.0:
        raise ValueError("--nu-floor must be positive.")


def empirical_corr_proxy(values: np.ndarray, max_dim: int = 256) -> dict[str, Any]:
    width = values.shape[1]
    if width == 0:
        return {
            "n_units_used": 0,
            "mean_offdiag_corr": float("nan"),
            "mean_abs_offdiag_corr": float("nan"),
            "median_abs_offdiag_corr": float("nan"),
        }
    if width > max_dim:
        idx = np.linspace(0, width - 1, num=max_dim, dtype=np.int64)
        x = values[:, idx]
    else:
        x = values
    x = x.astype(np.float64, copy=False)
    mean = np.nanmean(x, axis=0)
    std = np.nanstd(x, axis=0)
    valid = np.isfinite(std) & (std > 1.0e-12)
    x = x[:, valid]
    if x.shape[1] < 2:
        return {
            "n_units_used": int(x.shape[1]),
            "mean_offdiag_corr": float("nan"),
            "mean_abs_offdiag_corr": float("nan"),
            "median_abs_offdiag_corr": float("nan"),
        }
    corrs: list[float] = []
    for left in range(x.shape[1] - 1):
        x_left = x[:, left]
        for right in range(left + 1, x.shape[1]):
            x_right = x[:, right]
            mask = np.isfinite(x_left) & np.isfinite(x_right)
            if int(mask.sum()) < 3:
                continue
            a = x_left[mask]
            b = x_right[mask]
            a = a - a.mean()
            b = b - b.mean()
            a_std = a.std()
            b_std = b.std()
            if a_std <= 1.0e-12 or b_std <= 1.0e-12:
                continue
            corrs.append(float(np.mean((a / a_std) * (b / b_std))))
    if not corrs:
        return {
            "n_units_used": int(x.shape[1]),
            "mean_offdiag_corr": float("nan"),
            "mean_abs_offdiag_corr": float("nan"),
            "median_abs_offdiag_corr": float("nan"),
        }
    upper = np.asarray(corrs, dtype=np.float64)
    return {
        "n_units_used": int(x.shape[1]),
        "mean_offdiag_corr": float(np.mean(upper)),
        "mean_abs_offdiag_corr": float(np.mean(np.abs(upper))),
        "median_abs_offdiag_corr": float(np.median(np.abs(upper))),
    }


def analyze(
    model: FFNN,
    tr_g: np.ndarray,
    tr_m: np.ndarray,
    tr_l: np.ndarray,
    tr_y: np.ndarray,
    te_g: np.ndarray,
    te_m: np.ndarray,
    te_l: np.ndarray,
    te_y: np.ndarray,
    C: int,
    k: int,
    tr_cap: int,
    te_cap: int,
    seed: int,
    delta: float,
    rho_m_assumed: float,
    nu_floor: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)

    tri = np.sort(rng.choice(len(tr_y), size=min(tr_cap, len(tr_y)), replace=False))
    tei = np.sort(rng.choice(len(te_y), size=min(te_cap, len(te_y)), replace=False))
    trG, trM, trL, trY = tr_g[tri], tr_m[tri], tr_l[tri], tr_y[tri]
    teG, teM, teL, teY = te_g[tei], te_m[tei], te_l[tei], te_y[tei]
    n_train = len(trY)
    n_test = len(teY)

    active_counts = trG.sum(0)
    mu_cond = (trG * trM).sum(0) / np.clip(active_counts, 1.0, None)
    nu = np.maximum(mu_cond, nu_floor).astype(np.float32)

    W = model.head.weight.detach().cpu().numpy().astype(np.float32)
    b = model.head.bias.detach().cpu().numpy().astype(np.float32)
    Wt = W * nu[None, :]

    w_inf = 0.0
    for a in range(C):
        for c in range(a + 1, C):
            w_inf = max(w_inf, float(np.max(np.abs(Wt[a] - Wt[c]))))

    gl_te = teG @ Wt.T + b[None, :]
    full_pred = teL.argmax(1)
    gate_pred_te = gl_te.argmax(1)
    full_acc = float(np.mean(full_pred == teY))
    gate_acc = float(np.mean(gate_pred_te == teY))
    eps1_true = float(np.mean(full_pred != gate_pred_te))

    d_act = teG.sum(1)
    d_safe = np.clip(d_act, 1.0, None)
    r_rel = np.where(teG > 0, teM / nu[None, :], 0.0)
    sig_r_sq = np.where(teG > 0, (r_rel - 1.0) ** 2, 0.0).sum(1) / d_safe

    rho_min = np.full(n_test, np.inf, dtype=np.float32)
    rho_min_competitor = np.full(n_test, -1, dtype=np.int64)
    for c in range(C):
        valid = full_pred != c
        if not np.any(valid):
            continue
        v_ac = Wt[full_pred] - Wt[c][None, :]
        gate_margin = gl_te[np.arange(n_test), full_pred] - gl_te[:, c]
        vg_norm = np.sqrt(((v_ac * teG) ** 2).sum(1))
        rho_c = np.abs(gate_margin) / np.clip(vg_norm * np.sqrt(d_safe), 1.0e-12, None)
        better = valid & (rho_c < rho_min)
        rho_min = np.where(better, rho_c, rho_min)
        rho_min_competitor = np.where(better, c, rho_min_competitor)
    rho_min = np.where(np.isfinite(rho_min), rho_min, 0.0).astype(np.float32)

    sg_denom = 2.0 * np.clip(sig_r_sq * (1.0 + rho_m_assumed), 1.0e-12, None)
    exp_arg = d_act * rho_min**2 / sg_denom
    eps1_sg_bound = float(min(2.0 * (C - 1) * np.mean(np.exp(-np.clip(exp_arg, 0.0, 500.0))), 1.0))

    sigma_r = np.sqrt(sig_r_sq)
    z1 = np.sqrt(d_act / max(1.0 + rho_m_assumed, 1.0e-12)) * rho_min / np.clip(sigma_r, 1.0e-12, None)
    sigma_r_med = float(np.median(sigma_r))
    d_act_med = float(np.median(d_act))
    rho_star_unit = sigma_r_med * math.sqrt(
        2.0 * (1.0 + rho_m_assumed) * math.log(max(2 * (C - 1), 2)) / max(d_act_med, 1.0)
    )
    rho_star_delta = sigma_r_med * math.sqrt(
        2.0 * (1.0 + rho_m_assumed) * math.log(max(2.0 * (C - 1) / delta, 1.0 + 1.0e-12)) / max(d_act_med, 1.0)
    )
    rho_star_per_point = sigma_r * np.sqrt(
        2.0 * (1.0 + rho_m_assumed) * math.log(max(2.0 * (C - 1) / delta, 1.0 + 1.0e-12)) / np.clip(d_act, 1.0, None)
    )
    eps1_threshold_mass = float(np.mean(rho_min <= rho_star_per_point))

    gl_tr = trG @ Wt.T + b[None, :]
    gate_pred_tr = gl_tr.argmax(1)
    gate_train_acc = float(np.mean(gate_pred_tr == trY))
    eps0_train_surrogate = float(1.0 - gate_train_acc)

    gamma_tr = np.full(n_train, np.inf, dtype=np.float32)
    for c in range(C):
        valid = gate_pred_tr != c
        if not np.any(valid):
            continue
        margins = gl_tr[np.arange(n_train), gate_pred_tr] - gl_tr[:, c]
        gamma_tr = np.where(valid, np.minimum(gamma_tr, margins), gamma_tr)
    gamma_tr = np.where(np.isfinite(gamma_tr), gamma_tr, 0.0).astype(np.float32)
    bit_margin = gamma_tr / max(w_inf, 1.0e-12)

    nn_idx, nn_dist = gpu_knn(trG, teG, k)
    nn_surrogate_labels = gate_pred_tr[nn_idx]
    nn_true_labels = trY[nn_idx]
    knn_surrogate_pred = majority_vote(nn_surrogate_labels, C)
    knn_label_pred = majority_vote(nn_true_labels, C)

    eps2_true = float(np.mean(gate_pred_te != knn_surrogate_pred))
    knn_surrogate_acc = float(np.mean(knn_surrogate_pred == teY))
    knn_label_acc = float(np.mean(knn_label_pred == teY))
    label_vote_disagreement = float(np.mean(knn_label_pred != knn_surrogate_pred))

    stable_match = (nn_surrogate_labels == gate_pred_te[:, None]) & (nn_dist < bit_margin[nn_idx])
    stable_match_count = stable_match.sum(1).astype(np.int64)
    z2 = stable_match_count.astype(np.float32) / max(nn_idx.shape[1], 1)
    stable_majority = stable_match.sum(1) > (nn_idx.shape[1] // 2)
    eps2_majority_bound = float(np.mean(~stable_majority))
    z2_fraction_above_half = float(np.mean(z2 > 0.5))

    same_label_stable_any = stable_match.any(1)
    eps2_same_label_nn_heuristic = float(np.mean(~same_label_stable_any))

    same_surrogate_neighbor = nn_surrogate_labels == gate_pred_te[:, None]
    first_same_exists = same_surrogate_neighbor.any(1)
    first_same_rank = np.argmax(same_surrogate_neighbor, axis=1)
    safe_rank = np.where(first_same_exists, first_same_rank, 0)
    row_ids = np.arange(n_test)
    nearest_same_surrogate_distance = np.where(
        first_same_exists,
        nn_dist[row_ids, safe_rank],
        np.nan,
    ).astype(np.float32)
    nearest_same_surrogate_train_index = np.where(
        first_same_exists,
        nn_idx[row_ids, safe_rank],
        -1,
    ).astype(np.int64)
    nearest_same_surrogate_bit_margin = np.where(
        first_same_exists,
        bit_margin[nearest_same_surrogate_train_index.clip(min=0)],
        np.nan,
    ).astype(np.float32)
    nearest_same_surrogate_is_stable = first_same_exists & (
        nearest_same_surrogate_distance < nearest_same_surrogate_bit_margin
    )

    full_err = 1.0 - full_acc
    gate_err = 1.0 - gate_acc
    knn_surrogate_err = 1.0 - knn_surrogate_acc
    knn_label_err = 1.0 - knn_label_acc
    theorem_err_gap = abs(full_err - knn_surrogate_err)
    label_err_gap = abs(full_err - knn_label_err)
    theorem_rhs = eps1_true + eps2_true
    label_chain_rhs = eps1_true + eps2_true + label_vote_disagreement

    rho_med = float(np.median(rho_min))
    sig_r_sq_mean = float(np.mean(sig_r_sq))
    D_star_heuristic = (
        4.0 * sig_r_sq_mean * (1.0 + rho_m_assumed) * math.log(max(2.0 * (C - 1) / delta, 1.0 + 1.0e-12))
        / max(rho_med**2, 1.0e-12)
    )
    rho_m_proxy = empirical_corr_proxy(np.where(teG > 0, r_rel - 1.0, np.nan))

    summary = {
        "full_acc": full_acc,
        "gate_acc": gate_acc,
        "gate_train_acc": gate_train_acc,
        "knn_surrogate_acc": knn_surrogate_acc,
        "knn_label_acc": knn_label_acc,
        "agreement_full_vs_gate": 1.0 - eps1_true,
        "agreement_surrogate_vs_label_knn": 1.0 - label_vote_disagreement,
        "eps0_train_surrogate": eps0_train_surrogate,
        "eps1_true": eps1_true,
        "eps1_sg_bound": eps1_sg_bound,
        "eps1_threshold_mass": eps1_threshold_mass,
        "eps2_true": eps2_true,
        "eps2_majority_bound": eps2_majority_bound,
        "eps2_same_label_nn_heuristic": eps2_same_label_nn_heuristic,
        "theorem_rhs": theorem_rhs,
        "theorem_err_gap": theorem_err_gap,
        "theorem_gap_satisfied": bool(theorem_err_gap <= theorem_rhs + 1.0e-12),
        "label_vote_disagreement": label_vote_disagreement,
        "label_chain_rhs": label_chain_rhs,
        "label_err_gap": label_err_gap,
        "label_chain_gap_satisfied": bool(label_err_gap <= label_chain_rhs + 1.0e-12),
        "rho_med": rho_med,
        "rho_p10": float(np.percentile(rho_min, 10.0)),
        "rho_p90": float(np.percentile(rho_min, 90.0)),
        "z1_med": float(np.median(z1)),
        "z1_p10": float(np.percentile(z1, 10.0)),
        "z1_p90": float(np.percentile(z1, 90.0)),
        "z2_med": float(np.median(z2)),
        "z2_fraction_above_half": z2_fraction_above_half,
        "rho_star_unit": rho_star_unit,
        "rho_star_delta": rho_star_delta,
        "rho_star_per_point_med": float(np.median(rho_star_per_point)),
        "rho_star_per_point_p10": float(np.percentile(rho_star_per_point, 10.0)),
        "rho_star_per_point_p90": float(np.percentile(rho_star_per_point, 90.0)),
        "sigma_r_med": sigma_r_med,
        "sigma_r_mean": float(np.mean(sigma_r)),
        "d_act_med": d_act_med,
        "d_act_mean": float(np.mean(d_act)),
        "B_med": float(np.median(bit_margin)),
        "B_p10": float(np.percentile(bit_margin, 10.0)),
        "w_inf": w_inf,
        "r_nn_med": float(np.median(nn_dist[:, 0])) if nn_dist.shape[1] > 0 else float("nan"),
        "D_star_heuristic": D_star_heuristic,
        "rho_m_assumed": float(rho_m_assumed),
        "delta": float(delta),
        "nu_floor": float(nu_floor),
        "nu_dead_fraction": float(np.mean(mu_cond <= nu_floor)),
        "rho_m_proxy_n_units_used": rho_m_proxy["n_units_used"],
        "rho_m_proxy_mean_offdiag_corr": rho_m_proxy["mean_offdiag_corr"],
        "rho_m_proxy_mean_abs_offdiag_corr": rho_m_proxy["mean_abs_offdiag_corr"],
        "rho_m_proxy_median_abs_offdiag_corr": rho_m_proxy["median_abs_offdiag_corr"],
        "n_train_subsample": int(n_train),
        "n_test_subsample": int(n_test),
        "knn_k_effective": int(nn_idx.shape[1]),
        "eps1_bound": eps1_sg_bound,
        "eps2_bound": eps2_majority_bound,
        "rho_star": rho_star_delta,
        "D_star": D_star_heuristic,
        "knn_acc": knn_label_acc,
        "err_gap": theorem_err_gap,
    }
    debug = {
        "meta": {
            "n_classes": int(C),
            "n_train_subsample": int(n_train),
            "n_test_subsample": int(n_test),
            "knn_k_effective": int(nn_idx.shape[1]),
            "rho_m_assumed": float(rho_m_assumed),
            "delta": float(delta),
            "nu_floor": float(nu_floor),
        },
        "summary": summary,
        "train": {
            "subset_indices": tri,
            "labels_true": trY,
            "labels_surrogate": gate_pred_tr,
            "gate_logits": gl_tr.astype(np.float32),
            "gamma": gamma_tr,
            "bit_margin": bit_margin.astype(np.float32),
            "active_counts": trG.sum(1).astype(np.float32),
        },
        "test": {
            "subset_indices": tei,
            "labels_true": teY,
            "pred_full": full_pred.astype(np.int64),
            "pred_gate": gate_pred_te.astype(np.int64),
            "pred_knn_surrogate": knn_surrogate_pred.astype(np.int64),
            "pred_knn_label": knn_label_pred.astype(np.int64),
            "eps1_indicator": (full_pred != gate_pred_te).astype(np.int8),
            "eps2_indicator": (gate_pred_te != knn_surrogate_pred).astype(np.int8),
            "label_vote_indicator": (knn_label_pred != knn_surrogate_pred).astype(np.int8),
            "d_act": d_act.astype(np.float32),
            "sigma_r_sq": sig_r_sq.astype(np.float32),
            "sigma_r": sigma_r.astype(np.float32),
            "rho_min": rho_min.astype(np.float32),
            "rho_min_competitor": rho_min_competitor.astype(np.int64),
            "z1": z1.astype(np.float32),
            "rho_star_unit": np.full(n_test, rho_star_unit, dtype=np.float32),
            "rho_star_delta": np.full(n_test, rho_star_delta, dtype=np.float32),
            "rho_star_per_point": rho_star_per_point.astype(np.float32),
            "stable_match_count": stable_match_count.astype(np.int64),
            "z2": z2.astype(np.float32),
            "stable_majority": stable_majority.astype(np.int8),
            "nearest_neighbor_distance": nn_dist[:, 0].astype(np.float32) if nn_dist.shape[1] > 0 else np.empty(0, dtype=np.float32),
            "nearest_same_surrogate_distance": nearest_same_surrogate_distance,
            "nearest_same_surrogate_train_index": nearest_same_surrogate_train_index,
            "nearest_same_surrogate_bit_margin": nearest_same_surrogate_bit_margin,
            "nearest_same_surrogate_is_stable": nearest_same_surrogate_is_stable.astype(np.int8),
        },
        "neighbors": {
            "train_indices_topk": nn_idx.astype(np.int64),
            "distances_topk": nn_dist.astype(np.float32),
            "surrogate_labels_topk": nn_surrogate_labels.astype(np.int64),
            "true_labels_topk": nn_true_labels.astype(np.int64),
            "stable_match_topk": stable_match.astype(np.int8),
        },
        "weights": {
            "output_weight": W.astype(np.float32),
            "output_bias": b.astype(np.float32),
            "nu": nu.astype(np.float32),
            "mu_cond": mu_cond.astype(np.float32),
            "active_counts_train": active_counts.astype(np.float32),
            "scaled_output_weight": Wt.astype(np.float32),
            "w_inf": float(w_inf),
            "rho_m_proxy": rho_m_proxy,
        },
    }
    return summary, debug


class NpEnc(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def sorted_result_items(results: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    for key, value in results.items():
        if key == "meta" or not isinstance(value, dict) or "depth" not in value or "width" not in value:
            continue
        items.append((key, value))
    return sorted(items, key=lambda item: (item[1]["dataset"], item[1]["depth"], item[1]["width"]))


def load_debug_payload(debug_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(debug_path).read_text(encoding="utf-8"))


def rebuild_results_from_shards(out_dir: Path) -> dict[str, Any]:
    shard_dir = out_dir / "shards"
    existing = load_json(out_dir / "results.json", default={})
    rebuilt: dict[str, Any] = {"meta": existing.get("meta", {}) if isinstance(existing, dict) else {}}
    if not shard_dir.exists():
        return rebuilt
    for path in sorted(shard_dir.glob("*.json")):
        payload = load_json(path, default={})
        key = payload.get("config_key")
        summary = payload.get("summary")
        if isinstance(key, str) and isinstance(summary, dict):
            rebuilt[key] = summary
    if len(rebuilt) > 1:
        save_json(out_dir / "results.json", rebuilt)
    return rebuilt


def plot_all_figures(out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    results_path = out_dir / "results.json"
    results = load_json(results_path)
    items = sorted_result_items(results)
    if not items:
        rebuilt = rebuild_results_from_shards(out_dir)
        items = sorted_result_items(rebuilt)
        if not items:
            print(f"[plots] no configs found in {results_path}", flush=True)
            return
        results = rebuilt
        print(f"[plots] rebuilt merged results from {out_dir / 'shards'}", flush=True)

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    datasets = sorted({record["dataset"] for _, record in items})

    for dataset in datasets:
        ds_items = [(key, record) for key, record in items if record["dataset"] == dataset]
        if not ds_items:
            continue
        depths = sorted({int(record["depth"]) for _, record in ds_items})
        widths = sorted({int(record["width"]) for _, record in ds_items})
        depth_to_color = {depth: plt.cm.viridis(i / max(len(depths) - 1, 1)) for i, depth in enumerate(depths)}

        xs = [float(record["z1_med"]) for _, record in ds_items if "z1_med" in record]
        ys = [float(record["eps1_true"]) for _, record in ds_items if "z1_med" in record]
        cs = [depth_to_color[int(record["depth"])] for _, record in ds_items if "z1_med" in record]
        if xs:
            plt.figure(figsize=(8, 6))
            plt.scatter(xs, ys, c=cs, s=90, edgecolors="black", linewidths=0.4)
            for mark in [2.0, 3.0]:
                plt.axvline(mark, linestyle="--", color="black", alpha=0.3, linewidth=1)
            plt.xlabel("Median $Z_1$")
            plt.ylabel("True $\\varepsilon_1$")
            plt.title(f"{dataset.upper()}: Figure A, $Z_1$ vs $\\varepsilon_1$")
            plt.grid(True, alpha=0.3)
            handles = [
                plt.Line2D([0], [0], marker="o", color="w", label=f"L={depth}",
                           markerfacecolor=depth_to_color[depth], markeredgecolor="black", markersize=8)
                for depth in depths
            ]
            plt.legend(handles=handles, title="Depth")
            plt.tight_layout()
            plt.savefig(plots_dir / f"{dataset}_figure_A_z1_vs_eps1.png", dpi=160)
            plt.close()

        xs = [float(record["z2_fraction_above_half"]) for _, record in ds_items if "z2_fraction_above_half" in record]
        ys = [float(record["eps2_true"]) for _, record in ds_items if "z2_fraction_above_half" in record]
        cs = [depth_to_color[int(record["depth"])] for _, record in ds_items if "z2_fraction_above_half" in record]
        if xs:
            plt.figure(figsize=(8, 6))
            plt.scatter(xs, ys, c=cs, s=90, edgecolors="black", linewidths=0.4)
            plt.xlabel("Fraction of test points with $Z_2 > 1/2$")
            plt.ylabel("True $\\varepsilon_2$")
            plt.title(f"{dataset.upper()}: Figure B, $Z_2$ predicts $\\varepsilon_2$")
            plt.grid(True, alpha=0.3)
            handles = [
                plt.Line2D([0], [0], marker="o", color="w", label=f"L={depth}",
                           markerfacecolor=depth_to_color[depth], markeredgecolor="black", markersize=8)
                for depth in depths
            ]
            plt.legend(handles=handles, title="Depth")
            plt.tight_layout()
            plt.savefig(plots_dir / f"{dataset}_figure_B_z2_vs_eps2.png", dpi=160)
            plt.close()

        xs = [float(record["theorem_rhs"]) for _, record in ds_items]
        ys = [float(record["theorem_err_gap"]) for _, record in ds_items]
        cs = [depth_to_color[int(record["depth"])] for _, record in ds_items]
        if xs:
            upper = max(max(xs), max(ys), 1.0e-6)
            plt.figure(figsize=(8, 6))
            plt.scatter(xs, ys, c=cs, s=90, edgecolors="black", linewidths=0.4)
            plt.plot([0.0, upper], [0.0, upper], linestyle="--", color="black")
            plt.xlabel("$\\varepsilon_1 + \\varepsilon_2$")
            plt.ylabel("$|\\mathrm{err}(f)-\\mathrm{err}(kNN_{g,\\tilde f})|$")
            plt.title(f"{dataset.upper()}: Figure C, error chain verification")
            plt.grid(True, alpha=0.3)
            handles = [
                plt.Line2D([0], [0], marker="o", color="w", label=f"L={depth}",
                           markerfacecolor=depth_to_color[depth], markeredgecolor="black", markersize=8)
                for depth in depths
            ]
            plt.legend(handles=handles, title="Depth")
            plt.tight_layout()
            plt.savefig(plots_dir / f"{dataset}_figure_C_error_chain.png", dpi=160)
            plt.close()

        grid = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
        for _, record in ds_items:
            i = depths.index(int(record["depth"]))
            j = widths.index(int(record["width"]))
            grid[i, j] = float(record["theorem_err_gap"])
        plt.figure(figsize=(10, 6))
        im = plt.imshow(grid, aspect="auto", cmap="viridis_r")
        plt.xticks(np.arange(len(widths)), widths)
        plt.yticks(np.arange(len(depths)), depths)
        plt.xlabel("Width")
        plt.ylabel("Depth")
        plt.title(f"{dataset.upper()}: Figure D, phase diagram of theorem error gap")
        plt.colorbar(im, label="|err(f) - err(kNN)|")
        pred_widths = []
        for depth in depths:
            per_depth = [record for _, record in ds_items if int(record["depth"]) == depth]
            narrow_record = min(per_depth, key=lambda record: int(record["width"]))
            rho_ref = float(narrow_record["rho_med"])
            sigma_ref = float(narrow_record["sigma_r_med"])
            delta = float(narrow_record["delta"])
            rho_m_assumed = float(narrow_record["rho_m_assumed"])
            n_classes = DS[dataset]["C"]
            pred = 4.0 * sigma_ref**2 * (1.0 + rho_m_assumed) * math.log(max(2.0 * (n_classes - 1) / delta, 1.0 + 1.0e-12)) / max(rho_ref**2, 1.0e-12)
            pred_widths.append(pred)
        x_coords = np.interp(pred_widths, widths, np.arange(len(widths)))
        y_coords = np.arange(len(depths))
        plt.plot(x_coords, y_coords, color="white", linewidth=2.5, marker="o", markersize=5, label="$w_c(L)$ heuristic")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{dataset}_figure_D_phase_diagram.png", dpi=160)
        plt.close()

    print(f"[plots] wrote figures to {plots_dir}", flush=True)


def collect_worker_results(out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    shard_dir = out_dir / "shards"
    results: dict[str, Any] = {
        "meta": {
            **vars(args),
            "theory_notes": {
                "eps1_sg_bound": "assumption-based sub-Gaussian bound under rho_m_assumed",
                "eps2_majority_bound": "exact upper bound from majority-stability sufficient condition",
                "D_star_heuristic": "heuristic scaling law, not a theorem",
                "knn_surrogate_acc": "surrogate-voting gate-kNN accuracy used in the exact error chain",
                "knn_label_acc": "label-voting gate-kNN accuracy tracked separately",
            },
        }
    }
    if not shard_dir.exists():
        return results
    for path in sorted(shard_dir.glob("*.json")):
        payload = load_json(path)
        key = payload.get("config_key")
        summary = payload.get("summary")
        if isinstance(key, str) and isinstance(summary, dict):
            results[key] = summary
    return results


def write_shard(out_dir: Path, key: str, summary: dict[str, Any]) -> None:
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_json(shard_dir / f"{key}.json", {"config_key": key, "summary": summary})


def run_experiment(args: argparse.Namespace, worker_configs: list[tuple[int, int]] | None = None) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug"
    if args.save_debug_json:
        debug_dir.mkdir(parents=True, exist_ok=True)

    datasets_run = [token.strip() for token in args.datasets.split(",") if token.strip()]
    depths, widths = resolve_grid(args.depths, args.widths, args.grid_preset)
    total = sum(len(worker_configs) if worker_configs is not None else len(depths) * len(widths) for _ in datasets_run)

    print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name()})" if torch.cuda.is_available() else ""))
    print(f"Epochs={args.epochs} LR={args.lr} BS={args.bs} k={args.k} delta={args.delta} rho_m_assumed={args.rho_m_assumed}", flush=True)

    results = load_json(out_dir / "results.json", default={"meta": {"resumed": True}})
    config_index = 0
    start_time = time.time()

    for ds_name in datasets_run:
        C = DS[ds_name]["C"]
        dim = DS[ds_name]["dim"]
        print(f"\n-- {ds_name.upper()} --", flush=True)
        tr_ld, ev_ld, te_ld, n_tr, n_te = make_loaders(ds_name, args.bs, args.data_dir)
        configs = worker_configs if worker_configs is not None else sorted(
            [(d, w) for d in depths for w in widths],
            key=lambda item: item[0] * item[1] ** 2,
        )

        for depth, width in configs:
            config_index += 1
            key = config_key(ds_name, depth, width)
            print(f"[{config_index:3d}/{total}] {key:>20s}", end="", flush=True)
            config_start = time.time()

            model = FFNN(dim, C, depth, width).to(dev)
            n_params = int(sum(param.numel() for param in model.parameters()))
            best_test_acc = train_model(model, tr_ld, te_ld, args.epochs, args.lr, args.wd, dev)

            trG, trM, trL, trY = extract(model, ev_ld, dev)
            teG, teM, teL, teY = extract(model, te_ld, dev)
            train_acc = float(np.mean(trL.argmax(1) == trY))

            record, debug_payload = analyze(
                model, trG, trM, trL, trY, teG, teM, teL, teY,
                C, args.k, args.tr_cap, args.te_cap, args.seed, args.delta, args.rho_m_assumed, args.nu_floor,
            )
            elapsed = time.time() - config_start
            record.update(
                dataset=ds_name,
                depth=depth,
                width=width,
                n_params=n_params,
                train_acc=train_acc,
                best_test_acc=best_test_acc,
                n_train=n_tr,
                n_test=n_te,
                time_s=elapsed,
            )
            if args.save_debug_json:
                debug_path = debug_dir / f"{key}.json"
                debug_payload["summary"].update(
                    dataset=ds_name,
                    depth=depth,
                    width=width,
                    n_params=n_params,
                    train_acc=train_acc,
                    best_test_acc=best_test_acc,
                    n_train=n_tr,
                    n_test=n_te,
                    time_s=elapsed,
                )
                save_json(debug_path, debug_payload)
                record["debug_json"] = str(debug_path)

            if args.worker:
                write_shard(out_dir, key, record)
            else:
                results[key] = record
                save_json(out_dir / "results.json", results)

            print(
                f" {elapsed:4.0f}s acc={best_test_acc:.3f} "
                f"e1={record['eps1_true']:.3f}({record['eps1_sg_bound']:.3f}) "
                f"e2={record['eps2_true']:.3f}({record['eps2_majority_bound']:.3f}) "
                f"gap={record['theorem_err_gap']:.3f}/{record['theorem_rhs']:.3f} "
                f"z1={record['z1_med']:.3f} z2={record['z2_fraction_above_half']:.3f}",
                flush=True,
            )

            del model, trG, trM, trL, trY, teG, teM, teL, teY
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del tr_ld, ev_ld, te_ld

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}\nDone: {elapsed / 60:.1f}min\n{'=' * 60}\n")

    if args.worker:
        return

    plot_all_figures(out_dir)


def launch_workers(args: argparse.Namespace, depths: list[int], widths: list[int]) -> None:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    configs = [(d, w) for d in depths for w in widths]
    shards = shard_configs(configs, len(gpus), args.epochs)
    script_path = Path(__file__).resolve()
    procs: list[tuple[subprocess.Popen[str], str]] = []

    print(f"[launcher] gpus={gpus} configs={len(configs)} preset={args.grid_preset}", flush=True)
    for gpu, shard in zip(gpus, shards, strict=True):
        if not shard:
            continue
        cmd = [
            args.python,
            "-u",
            str(script_path),
            "--worker",
            "--datasets",
            args.datasets,
            "--depths",
            format_int_list(sorted({d for d, _ in shard})),
            "--widths",
            format_int_list(sorted({w for _, w in shard})),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--wd", str(args.wd),
            "--bs", str(args.bs),
            "--k", str(args.k),
            "--tr-cap", str(args.tr_cap),
            "--te-cap", str(args.te_cap),
            "--seed", str(args.seed),
            "--data-dir", args.data_dir,
            "--out-dir", str(out_dir),
            "--delta", str(args.delta),
            "--rho-m-assumed", str(args.rho_m_assumed),
            "--nu-floor", str(args.nu_floor),
            "--grid-preset", "standard",
        ]
        if args.save_debug_json:
            cmd.append("--save-debug-json")
        else:
            cmd.append("--no-save-debug-json")
        cmd.extend(["--worker-configs", ",".join(f"{d}x{w}" for d, w in shard)])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["PYTHONUNBUFFERED"] = "1"
        print(f"[launcher] gpu={gpu} shard={','.join(f'L{d}_D{w}' for d, w in shard)}", flush=True)
        proc = subprocess.Popen(cmd, cwd=script_path.parent, env=env, text=True)
        procs.append((proc, gpu))

    failures = []
    for proc, gpu in procs:
        code = proc.wait()
        if code != 0:
            failures.append((gpu, code))
    if failures:
        detail = "; ".join(f"gpu={gpu} code={code}" for gpu, code in failures)
        raise RuntimeError(f"Worker failures: {detail}")

    merged = collect_worker_results(out_dir, args)
    save_json(out_dir / "results.json", merged)
    plot_all_figures(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cifar10")
    ap.add_argument("--depths", default="1,2,3,4,6,8,10")
    ap.add_argument("--widths", default="32,64,128,256,512,1024")
    ap.add_argument("--grid-preset", default="standard", choices=["standard", "fine", "depth", "width"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=1.0e-4)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--tr-cap", type=int, default=12000)
    ap.add_argument("--te-cap", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./grid_results_svhn")
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--rho-m-assumed", type=float, default=0.0)
    ap.add_argument("--nu-floor", type=float, default=1.0e-6)
    ap.add_argument("--save-debug-json", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--python", default=str(Path.home() / "miniconda3" / "envs" / "alternate25" / "bin" / "python"))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-configs", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    validate_args(args)
    args.out_dir = str(Path(args.out_dir).expanduser().resolve())
    depths, widths = resolve_grid(args.depths, args.widths, args.grid_preset)
    if args.plot_only:
        plot_all_figures(Path(args.out_dir))
        return
    if args.worker:
        worker_configs = []
        if args.worker_configs.strip():
            for token in args.worker_configs.split(","):
                token = token.strip()
                if not token:
                    continue
                depth_str, width_str = token.lower().split("x", maxsplit=1)
                worker_configs.append((int(depth_str), int(width_str)))
        run_experiment(args, worker_configs=worker_configs)
        return
    gpus = [token.strip() for token in args.gpus.split(",") if token.strip()]
    if len(gpus) > 1:
        launch_workers(args, depths, widths)
        return
    run_experiment(args, worker_configs=None)


if __name__ == "__main__":
    main()
