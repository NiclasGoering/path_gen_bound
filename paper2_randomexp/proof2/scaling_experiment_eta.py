#!/usr/bin/env python3
"""
Extended scaling experiment with Jacobian-weighted residual predictors.

This script preserves the original SVHN FFNN training loop and baseline outputs,
then adds architecture- and route-dependent eta metrics, improved tightness
ratios, predictor ranking, and richer diagnostic plots.

Usage:
    python scaling_experiment_eta.py --outdir scaling_results_eta
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import random
import time
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def set_seed(seed):
    """Set deterministic seeds for Python, NumPy, and Torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def build_svhn(root="./data"):
    """Build normalized SVHN train and test datasets."""
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(SVHN_MEAN, SVHN_STD),
    ])
    return (
        datasets.SVHN(root=root, split="train", download=True, transform=tfm),
        datasets.SVHN(root=root, split="test", download=True, transform=tfm),
    )


def dataloader_kwargs(num_workers, pin_memory):
    """Build stable DataLoader kwargs for this multiprocessing setup."""
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["multiprocessing_context"] = "spawn"
    return kwargs


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class DeepMLP(nn.Module):
    """ReLU MLP used for the scaling experiments."""

    def __init__(self, input_dim=3072, width=1024, depth=6, num_classes=10):
        super().__init__()
        self.width = width
        self.depth = depth
        dims = [input_dim] + [width] * depth
        self.hidden_dims = dims[1:]
        self.hidden_layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(depth)
        ])
        self.output_layer = nn.Linear(width, num_classes)
        self._init_weights()

    def _init_weights(self):
        for layer in self.hidden_layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            h = F.relu(layer(h))
        return self.output_layer(h)

    def forward_with_last(self, x):
        """Return logits and final hidden-layer state for compatibility."""
        h = x.view(x.size(0), -1)
        z = None
        for layer in self.hidden_layers:
            z = layer(h)
            h = F.relu(z)
        return self.output_layer(h), h, z

    def forward_with_all(self, x):
        """Return logits plus per-layer preactivations, activations, and gates."""
        h = x.view(x.size(0), -1)
        zs = []
        hs = []
        gs = []
        for layer in self.hidden_layers:
            z = layer(h)
            g = z > 0
            h = F.relu(z)
            zs.append(z)
            hs.append(h)
            gs.append(g)
        logits = self.output_layer(h)
        return logits, zs, hs, gs


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(model, train_loader, test_loader, device, epochs=50, lr=3e-4, wd=1e-4):
    """Train the model exactly as in the original experiment."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    best_test_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in test_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    correct += (model(x).argmax(1) == y).sum().item()
                    total += y.size(0)
            test_acc = correct / max(total, 1)
            best_test_acc = max(best_test_acc, test_acc)
            print(f"    [ep {ep:02d}] test_acc={test_acc:.4f}", flush=True)

    return best_test_acc


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def _slice_batch(max_n, seen, tensors):
    """Slice batch tensors if the caller requested a maximum sample count."""
    if max_n is None:
        return tensors, None
    batch_size = tensors[0].size(0)
    if seen + batch_size <= max_n:
        return tensors, None
    keep = max_n - seen
    return [t[:keep] for t in tensors], keep


@torch.no_grad()
def collect(model, loader, device, max_n=None):
    """Original collection function retained for compatibility."""
    model.eval()
    labels, logits, hs, gates = [], [], [], []
    n = 0
    for x, y in loader:
        if max_n is not None and n >= max_n:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lo, h, z = model.forward_with_last(x)
        g = z > 0
        sliced, keep = _slice_batch(max_n, n, [y, lo, h, g])
        y, lo, h, g = sliced
        labels.append(y.cpu())
        logits.append(lo.cpu())
        hs.append(h.cpu())
        gates.append(g.cpu())
        n += y.size(0) if keep is None else keep
    return {
        "labels": torch.cat(labels),
        "logits": torch.cat(logits),
        "h": torch.cat(hs),
        "gates": torch.cat(gates),
    }


@torch.no_grad()
def collect_all(model, loader, device, max_n=None, float_dtype=torch.float16):
    """Collect logits, margins, runner-up classes, and all hidden-layer states."""
    model.eval()
    labels = []
    logits = []
    margins = []
    runner_up_classes = []
    top2_classes = []
    zs_by_layer = None
    hs_by_layer = None
    gs_by_layer = None
    n = 0

    for x, y in loader:
        if max_n is not None and n >= max_n:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lo, zs, hs, gs = model.forward_with_all(x)

        top1 = lo.max(dim=1)
        masked_top1 = lo.clone()
        masked_top1[torch.arange(lo.size(0), device=lo.device), top1.indices] = -1e9
        top2 = masked_top1.max(dim=1)
        margin = top1.values - top2.values

        masked_true = lo.clone()
        masked_true[torch.arange(lo.size(0), device=lo.device), y] = -1e9
        runner = masked_true.max(dim=1)

        all_tensors = [y, lo, margin, runner.indices, top2.indices] + zs + hs + gs
        sliced, keep = _slice_batch(max_n, n, all_tensors)

        batch_y = sliced[0]
        batch_lo = sliced[1]
        batch_margin = sliced[2]
        batch_runner = sliced[3]
        batch_top2 = sliced[4]
        offset = 5
        batch_zs = sliced[offset:offset + len(zs)]
        batch_hs = sliced[offset + len(zs):offset + len(zs) + len(hs)]
        batch_gs = sliced[offset + len(zs) + len(hs):]

        if zs_by_layer is None:
            num_layers = len(batch_zs)
            zs_by_layer = [[] for _ in range(num_layers)]
            hs_by_layer = [[] for _ in range(num_layers)]
            gs_by_layer = [[] for _ in range(num_layers)]

        labels.append(batch_y.cpu())
        logits.append(batch_lo.cpu().float())
        margins.append(batch_margin.cpu().float())
        runner_up_classes.append(batch_runner.cpu())
        top2_classes.append(batch_top2.cpu())
        for layer_idx in range(len(batch_zs)):
            zs_by_layer[layer_idx].append(batch_zs[layer_idx].cpu().to(float_dtype))
            hs_by_layer[layer_idx].append(batch_hs[layer_idx].cpu().to(float_dtype))
            gs_by_layer[layer_idx].append(batch_gs[layer_idx].cpu())

        n += batch_y.size(0) if keep is None else keep

    z_list = [torch.cat(parts, dim=0) for parts in zs_by_layer]
    h_list = [torch.cat(parts, dim=0) for parts in hs_by_layer]
    g_list = [torch.cat(parts, dim=0) for parts in gs_by_layer]

    return {
        "labels": torch.cat(labels),
        "logits": torch.cat(logits),
        "margins": torch.cat(margins),
        "runner_up_classes": torch.cat(runner_up_classes),
        "top2_classes": torch.cat(top2_classes),
        "z_list": z_list,
        "h_list": h_list,
        "g_list": g_list,
        "h": h_list[-1],
        "gates": g_list[-1],
    }


# ---------------------------------------------------------------------------
# Reference magnitudes and magnitude replacement
# ---------------------------------------------------------------------------


def compute_reference_magnitudes(train_data):
    """Compute active-conditional and unconditional reference magnitudes per layer."""
    mu_active = []
    mu_unconditional = []
    mean_mu_by_layer = []
    std_mu_by_layer = []
    mean_mu_unconditional_by_layer = []
    std_mu_unconditional_by_layer = []

    for h_cpu, g_cpu in zip(train_data["h_list"], train_data["g_list"]):
        h = h_cpu.float()
        g = g_cpu.float()
        active_count = g.sum(dim=0)
        active_sum = h.sum(dim=0)
        mu_act = torch.where(active_count > 0, active_sum / active_count.clamp_min(1.0), torch.zeros_like(active_sum))
        mu_uncond = h.mean(dim=0)

        mu_active.append(mu_act)
        mu_unconditional.append(mu_uncond)
        mean_mu_by_layer.append(float(mu_act.mean().item()))
        std_mu_by_layer.append(float(mu_act.std(unbiased=False).item()))
        mean_mu_unconditional_by_layer.append(float(mu_uncond.mean().item()))
        std_mu_unconditional_by_layer.append(float(mu_uncond.std(unbiased=False).item()))

    return {
        "mu_active": mu_active,
        "mu_unconditional": mu_unconditional,
        "mean_mu_by_layer": mean_mu_by_layer,
        "std_mu_by_layer": std_mu_by_layer,
        "mean_mu_unconditional_by_layer": mean_mu_unconditional_by_layer,
        "std_mu_unconditional_by_layer": std_mu_unconditional_by_layer,
    }


@torch.no_grad()
def mag_replacement_acc(model, train_data, test_data, device):
    """Original last-layer unconditional-mean magnitude replacement accuracy."""
    z_train = train_data["h"]
    mu = z_train.mean(dim=0, keepdim=True)
    h_replaced = test_data["gates"].float() * mu
    w = model.output_layer.weight.detach().to(device)
    b = model.output_layer.bias.detach().to(device)
    logits = h_replaced.to(device) @ w.T + b
    preds = logits.argmax(dim=1).cpu()
    return (preds == test_data["labels"]).float().mean().item()


@torch.no_grad()
def mag_replacement_acc_with_reference(model, test_data, mu_last, device):
    """Magnitude replacement using a supplied last-layer reference vector."""
    h_replaced = test_data["gates"].float() * mu_last.view(1, -1).float().cpu()
    w = model.output_layer.weight.detach().to(device)
    b = model.output_layer.bias.detach().to(device)
    logits = h_replaced.to(device) @ w.T + b
    preds = logits.argmax(dim=1).cpu()
    return (preds == test_data["labels"]).float().mean().item()


# ---------------------------------------------------------------------------
# Tightness metrics
# ---------------------------------------------------------------------------


def summarize_array(values):
    """Return standard summary statistics for a list or array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "p05": float("nan"),
            "p95": float("nan"),
            "n": 0,
        }
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "n": int(arr.size),
    }


def compute_distributed_agreement(labels, gate_tensor, num_classes=10):
    """Compute per-neuron delta_j and averaged distributed agreement Delta.

    Here S_j(x) is taken to be the binary ReLU gate state g_j(x) in {0, 1}.
    Probabilities are computed exactly under the empirical dataset distribution,
    weighting unordered pairs by their counts.
    """
    labels = labels.cpu()
    gates = gate_tensor.float().cpu()
    num_samples, width = gates.shape
    if num_samples < 2:
        empty = np.zeros(width, dtype=np.float64)
        return {
            "delta_j": empty,
            "prob_same_label_same_state": empty,
            "prob_diff_label_same_state": empty,
            "Delta": float("nan"),
            "mean_prob_same_label_same_state": float("nan"),
            "mean_prob_diff_label_same_state": float("nan"),
        }

    class_counts = torch.zeros(num_classes, dtype=torch.float64)
    active_counts_by_class = torch.zeros(num_classes, width, dtype=torch.float64)
    for cls in range(num_classes):
        mask = labels == cls
        count = int(mask.sum().item())
        class_counts[cls] = count
        if count > 0:
            active_counts_by_class[cls] = gates[mask].sum(dim=0, dtype=torch.float64)

    same_weight = 0.0
    same_accum = torch.zeros(width, dtype=torch.float64)
    for cls in range(num_classes):
        n_c = float(class_counts[cls].item())
        if n_c < 2:
            continue
        weight = 0.5 * n_c * (n_c - 1.0)
        p_c = active_counts_by_class[cls] / n_c
        same_prob = p_c.square() + (1.0 - p_c).square()
        same_accum += weight * same_prob
        same_weight += weight

    diff_weight = 0.0
    diff_accum = torch.zeros(width, dtype=torch.float64)
    for cls_a in range(num_classes):
        n_a = float(class_counts[cls_a].item())
        if n_a <= 0:
            continue
        p_a = active_counts_by_class[cls_a] / n_a
        for cls_b in range(cls_a + 1, num_classes):
            n_b = float(class_counts[cls_b].item())
            if n_b <= 0:
                continue
            weight = n_a * n_b
            p_b = active_counts_by_class[cls_b] / n_b
            diff_prob = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
            diff_accum += weight * diff_prob
            diff_weight += weight

    same_probs = same_accum / same_weight if same_weight > 0 else torch.full((width,), float("nan"), dtype=torch.float64)
    diff_probs = diff_accum / diff_weight if diff_weight > 0 else torch.full((width,), float("nan"), dtype=torch.float64)
    delta_j = same_probs - diff_probs

    return {
        "delta_j": delta_j.numpy(),
        "prob_same_label_same_state": same_probs.numpy(),
        "prob_diff_label_same_state": diff_probs.numpy(),
        "Delta": float(delta_j.mean().item()),
        "mean_prob_same_label_same_state": float(same_probs.mean().item()),
        "mean_prob_diff_label_same_state": float(diff_probs.mean().item()),
    }


@torch.no_grad()
def measure_tightness(model, train_data, test_data, k=15, device="cpu", chunk=256):
    """Original global tightness metric retained for compatibility."""
    improved = measure_tightness_improved(model, train_data, test_data, k=k, device=device, chunk=chunk)
    global_stats = improved["ratio_global"]
    return {
        "median_ratio": global_stats["median"],
        "mean_ratio": global_stats["mean"],
        "p25_ratio": global_stats["p25"],
        "p75_ratio": global_stats["p75"],
        "p05_ratio": global_stats["p05"],
        "p95_ratio": global_stats["p95"],
        "n_ratios": global_stats["n"],
        "W_delta": improved["W_delta"],
    }


@torch.no_grad()
def measure_tightness_improved(model, train_data, test_data, k=15, device="cpu", chunk=256):
    """Compute original and pair-specific tightness ratios using last-layer neighbours."""
    w = model.output_layer.weight.detach().cpu().float()
    c = w.size(0)

    w_delta = 0.0
    w_pair_l2 = torch.zeros(c, c, dtype=torch.float32)
    w_pair_inf = torch.zeros(c, c, dtype=torch.float32)
    for a in range(c):
        for b in range(c):
            diff = w[a] - w[b]
            l2 = diff.norm().item()
            inf = diff.abs().max().item()
            w_pair_l2[a, b] = l2
            w_pair_inf[a, b] = inf
            if a < b:
                w_delta = max(w_delta, l2)

    train_labels = train_data["labels"].numpy()
    train_logits = train_data["logits"].float()
    train_h = train_data["h"].float()
    train_gates = train_data["gates"]
    test_logits = test_data["logits"].float()
    test_h = test_data["h"].float()
    test_gates = test_data["gates"]
    train_runner_class = train_data["runner_up_classes"].numpy()

    train_signs = (2.0 * train_gates.float() - 1.0).to(device)
    test_signs = (2.0 * test_gates.float() - 1.0).to(device)
    train_signs_t = train_signs.T.contiguous()

    ratios_global = []
    ratios_pair_l2 = []
    ratios_pair_hamming = []

    num_test = test_gates.size(0)
    knn_k = min(k, train_gates.size(0))
    for start in range(0, num_test, chunk):
        end = min(start + chunk, num_test)
        sims = (test_signs[start:end] @ train_signs_t).float()
        _, topk_idx = torch.topk(sims, k=knn_k, dim=1, largest=True, sorted=True)
        topk_idx_np = topk_idx.cpu().numpy()

        for local_idx in range(end - start):
            test_idx = start + local_idx
            neigh_idx = topk_idx_np[local_idx]
            h_star = test_h[test_idx]
            logits_star = test_logits[test_idx]
            g_star = test_gates[test_idx]

            for nbr in neigh_idx:
                h_train = train_h[nbr]
                logits_train = train_logits[nbr]
                y_train = int(train_labels[nbr])
                runner = int(train_runner_class[nbr])

                gap_train = logits_train[y_train].item() - logits_train[runner].item()
                gap_star = logits_star[y_train].item() - logits_star[runner].item()
                actual = abs(gap_star - gap_train)

                h_diff_norm = (h_star - h_train).norm().item()
                denom_global = w_delta * h_diff_norm
                if denom_global > 1e-8:
                    ratios_global.append(actual / denom_global)

                pair_l2 = w_pair_l2[y_train, runner].item()
                denom_pair_l2 = pair_l2 * h_diff_norm
                if denom_pair_l2 > 1e-8:
                    ratios_pair_l2.append(actual / denom_pair_l2)

                pair_inf = w_pair_inf[y_train, runner].item()
                hamming = torch.count_nonzero(g_star ^ train_gates[nbr]).item()
                denom_pair_hamming = pair_inf * hamming
                if denom_pair_hamming > 1e-8:
                    ratios_pair_hamming.append(actual / denom_pair_hamming)

    return {
        "ratio_global": summarize_array(ratios_global),
        "ratio_pair_l2": summarize_array(ratios_pair_l2),
        "ratio_pair_hamming": summarize_array(ratios_pair_hamming),
        "W_delta": float(w_delta),
    }


# ---------------------------------------------------------------------------
# Eta metrics
# ---------------------------------------------------------------------------


def compute_route_jacobians_for_sample(model, gate_sample, hidden_weights=None, w_out=None):
    """Compute J_{ell->out} recursively for one sample's downstream gate pattern."""
    if w_out is None:
        w_out = model.output_layer.weight.detach().cpu().float()
    if hidden_weights is None:
        hidden_weights = [layer.weight.detach().cpu().float() for layer in model.hidden_layers]
    num_layers = len(hidden_weights)

    jacobians = [None] * num_layers
    jacobians[-1] = w_out
    current = w_out
    for ell in range(num_layers - 2, -1, -1):
        next_g = gate_sample[ell + 1].float().cpu().view(-1, 1)
        masked_w = hidden_weights[ell + 1] * next_g
        current = current @ masked_w
        jacobians[ell] = current
    return jacobians



def _op_norm_from_jacobian(jacobian):
    """Compute operator norm of a [C, D] Jacobian via the max eigenvalue of JJ^T."""
    gram = jacobian @ jacobian.T
    eigvals = torch.linalg.eigvalsh(gram)
    return float(torch.sqrt(torch.clamp(eigvals[-1], min=0.0)).item())



def compute_eta_metrics(model, test_data, reference_stats, max_samples=None):
    """Compute per-sample eta predictors and layerwise diagnostic summaries."""
    num_layers = len(test_data["h_list"])
    num_samples = test_data["labels"].size(0) if max_samples is None else min(max_samples, test_data["labels"].size(0))
    mu_active = [mu.float() for mu in reference_stats["mu_active"]]
    hidden_weights = [layer.weight.detach().cpu().float() for layer in model.hidden_layers]
    last_w = model.output_layer.weight.detach().cpu().float()
    last_op = _op_norm_from_jacobian(last_w)

    eta_names = [
        "eta_op_act",
        "eta_op_D",
        "eta_frob_act",
        "eta_frob_D",
        "eta_contrib_rss",
        "eta_contrib_sum",
        "eta_margin_rss",
        "eta_last_only",
    ]
    sample_metrics = {name: [] for name in eta_names}
    layer_opnorms = [[] for _ in range(num_layers)]
    layer_frobnorms = [[] for _ in range(num_layers)]
    layer_sigma_active = [[] for _ in range(num_layers)]
    layer_rms_d = [[] for _ in range(num_layers)]
    layer_act_frac = [[] for _ in range(num_layers)]

    for idx in range(num_samples):
        gate_sample = [g[idx] for g in test_data["g_list"]]
        h_sample = [h[idx].float() for h in test_data["h_list"]]
        jacobians = compute_route_jacobians_for_sample(model, gate_sample, hidden_weights=hidden_weights, w_out=last_w)
        margin = float(test_data["margins"][idx].item())

        op_terms_act = []
        op_terms_d = []
        frob_terms_act = []
        frob_terms_d = []
        contribs = []

        for layer_idx in range(num_layers):
            h = h_sample[layer_idx]
            g = gate_sample[layer_idx].float()
            mu = mu_active[layer_idx]
            residual = h - g * mu
            residual_sq = float(torch.dot(residual, residual).item())
            active_count = int(g.sum().item())
            dim = h.numel()
            act_frac = active_count / max(dim, 1)
            sigma_sq = residual_sq / max(active_count, 1)
            rms_d_sq = residual_sq / max(dim, 1)

            j = jacobians[layer_idx]
            op_norm = _op_norm_from_jacobian(j)
            frob_norm = float(torch.linalg.norm(j, ord="fro").item())
            c_vec = j @ residual
            contrib_norm_sq = float(torch.dot(c_vec, c_vec).item())

            op_terms_act.append((op_norm ** 2) * sigma_sq * act_frac)
            op_terms_d.append((op_norm ** 2) * rms_d_sq)
            frob_terms_act.append((frob_norm ** 2) * sigma_sq * act_frac)
            frob_terms_d.append((frob_norm ** 2) * rms_d_sq)
            contribs.append(c_vec)

            layer_opnorms[layer_idx].append(op_norm)
            layer_frobnorms[layer_idx].append(frob_norm)
            layer_sigma_active[layer_idx].append(math.sqrt(sigma_sq))
            layer_rms_d[layer_idx].append(math.sqrt(rms_d_sq))
            layer_act_frac[layer_idx].append(act_frac)

        eta_contrib_rss = math.sqrt(sum(float(torch.dot(v, v).item()) for v in contribs))
        eta_contrib_sum = float(torch.linalg.norm(torch.stack(contribs, dim=0).sum(dim=0)).item())
        eta_margin_rss = eta_contrib_rss / max(margin, 1e-6)
        last_residual = h_sample[-1] - gate_sample[-1].float() * mu_active[-1]
        last_rms_d = math.sqrt(float(torch.dot(last_residual, last_residual).item()) / max(last_residual.numel(), 1))
        eta_last_only = last_op * last_rms_d

        sample_metrics["eta_op_act"].append(math.sqrt(sum(op_terms_act)))
        sample_metrics["eta_op_D"].append(math.sqrt(sum(op_terms_d)))
        sample_metrics["eta_frob_act"].append(math.sqrt(sum(frob_terms_act)))
        sample_metrics["eta_frob_D"].append(math.sqrt(sum(frob_terms_d)))
        sample_metrics["eta_contrib_rss"].append(eta_contrib_rss)
        sample_metrics["eta_contrib_sum"].append(eta_contrib_sum)
        sample_metrics["eta_margin_rss"].append(eta_margin_rss)
        sample_metrics["eta_last_only"].append(eta_last_only)

    eta_summary = {}
    for name, values in sample_metrics.items():
        stats = summarize_array(values)
        eta_summary[f"mean_{name}"] = stats["mean"]
        eta_summary[f"median_{name}"] = stats["median"]
        eta_summary[f"p25_{name}"] = stats["p25"]
        eta_summary[f"p75_{name}"] = stats["p75"]

    layer_summary = {
        "mean_opnorm_by_layer": [float(np.mean(v)) if v else float("nan") for v in layer_opnorms],
        "mean_frobnorm_by_layer": [float(np.mean(v)) if v else float("nan") for v in layer_frobnorms],
        "mean_sigma_active_by_layer": [float(np.mean(v)) if v else float("nan") for v in layer_sigma_active],
        "mean_rms_D_by_layer": [float(np.mean(v)) if v else float("nan") for v in layer_rms_d],
        "mean_act_frac_by_layer": [float(np.mean(v)) if v else float("nan") for v in layer_act_frac],
    }

    return {
        "sample_metrics": sample_metrics,
        "summary": eta_summary,
        "layer_summary": layer_summary,
        "n_samples": num_samples,
    }


# ---------------------------------------------------------------------------
# Predictor ranking
# ---------------------------------------------------------------------------


def rankdata_average(values):
    """Average-tie ranking implemented without SciPy."""
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < arr.size:
        j = i + 1
        while j < arr.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks



def pearson_corr(x, y):
    """Compute Pearson correlation robustly."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])



def spearman_corr(x, y):
    """Compute Spearman correlation via average-tie ranks."""
    x_rank = rankdata_average(x)
    y_rank = rankdata_average(y)
    return pearson_corr(x_rank, y_rank)



def fit_through_origin(x, y):
    """Fit y = a x and report fit metrics."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denom = float(np.dot(x, x))
    slope = float(np.dot(x, y) / denom) if denom > 0 else float("nan")
    y_hat = slope * x if np.isfinite(slope) else np.full_like(y, np.nan)
    ss_res = float(np.sum((y - y_hat) ** 2)) if np.isfinite(slope) else float("nan")
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 and np.isfinite(ss_res) else float("nan")
    mae = float(np.mean(np.abs(y - y_hat))) if np.isfinite(slope) else float("nan")
    rel_mae = mae / max(float(np.mean(np.abs(y))), 1e-12) if np.isfinite(mae) else float("nan")
    return slope, r2, mae, rel_mae



def rank_predictors(results):
    """Rank candidate config-level predictors against target metrics."""
    valid = [r for r in results if not r.get("skipped", False)]
    if len(valid) < 2:
        return [], {}

    candidate_predictors = [
        "sqrt_L_over_D",
        "sqrt_sum_invD",
        "mean_eta_op_act",
        "mean_eta_op_D",
        "mean_eta_frob_act",
        "mean_eta_frob_D",
        "mean_eta_contrib_rss",
        "mean_eta_contrib_sum",
        "mean_eta_margin_rss",
        "median_eta_op_act",
        "median_eta_op_D",
        "median_eta_frob_act",
        "median_eta_frob_D",
        "median_eta_contrib_rss",
        "median_eta_contrib_sum",
        "median_eta_margin_rss",
        "mean_eta_last_only",
        "median_eta_last_only",
    ]
    targets = {
        "median_ratio_global": "A",
        "median_ratio_pair_l2": "B",
        "median_ratio_pair_hamming": "C",
        "mag_drop": "D",
        "gate_dominance": "E",
    }

    ranking_rows = []
    best_by_target = {}
    for target_name in targets:
        y = np.array([r[target_name] for r in valid], dtype=np.float64)
        target_rows = []
        for predictor_name in candidate_predictors:
            x = np.array([r[predictor_name] for r in valid], dtype=np.float64)
            pear = pearson_corr(x, y)
            spear = spearman_corr(x, y)
            slope, r2, mae, rel_mae = fit_through_origin(x, y)
            row = {
                "target": target_name,
                "target_code": targets[target_name],
                "predictor": predictor_name,
                "pearson": pear,
                "spearman": spear,
                "origin_slope": slope,
                "origin_r2": r2,
                "mae": mae,
                "relative_mae": rel_mae,
            }
            ranking_rows.append(row)
            target_rows.append(row)

        target_rows.sort(
            key=lambda item: (-np.nan_to_num(abs(item["pearson"]), nan=-np.inf), np.nan_to_num(item["relative_mae"], nan=np.inf))
        )
        best_by_target[target_name] = target_rows[0] if target_rows else None

    return ranking_rows, best_by_target


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def sort_results(results):
    """Sort result entries deterministically by depth and width."""
    return sorted(results, key=lambda r: (r.get("L", 10 ** 9), r.get("D", 10 ** 9)))



def save_json(path, obj):
    """Write JSON with indentation."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)



def save_results_csv(path, results):
    """Write a flat CSV version of per-configuration results."""
    if not results:
        return
    flat_rows = []
    keys = set()
    for row in results:
        flat = {}
        for key, value in row.items():
            if isinstance(value, (list, dict)):
                flat[key] = json.dumps(value)
            else:
                flat[key] = value
        flat_rows.append(flat)
        keys.update(flat.keys())

    fieldnames = sorted(keys)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in flat_rows:
            writer.writerow(row)



def save_ranking_csv(path, ranking_rows):
    """Write predictor ranking rows to CSV."""
    if not ranking_rows:
        return
    fieldnames = [
        "target",
        "target_code",
        "predictor",
        "pearson",
        "spearman",
        "origin_slope",
        "origin_r2",
        "mae",
        "relative_mae",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in ranking_rows:
            writer.writerow(row)


def make_original_style_plots(results, outdir):
    """Recreate the original baseline architecture plots using the new metrics."""
    valid = [r for r in results if not r.get("skipped", False)]
    if len(valid) < 2:
        return

    sqrt_lds = np.array([r["sqrt_L_over_D"] for r in valid], dtype=np.float64)
    medians = np.array([r["median_ratio_global"] for r in valid], dtype=np.float64)
    mag_drops = np.array([r["mag_drop"] for r in valid], dtype=np.float64)
    widths = np.array([r["D"] for r in valid])
    width_colors = get_width_colors(valid)
    a_fit, _, _, _ = fit_through_origin(sqrt_lds, medians)

    fig, ax = plt.subplots(figsize=(8, 6))
    for row in valid:
        color = width_colors[row["D"]]
        ax.errorbar(
            row["sqrt_L_over_D"],
            row["median_ratio_global"],
            yerr=[[row["median_ratio_global"] - row["p25_ratio_global"]], [row["p75_ratio_global"] - row["median_ratio_global"]]],
            fmt="o",
            color=color,
            markersize=8,
            capsize=3,
            capthick=1.5,
            linewidth=1.5,
        )
    x_line = np.linspace(0, max(float(sqrt_lds.max()), 1e-6) * 1.1, 100)
    ax.plot(x_line, a_fit * x_line, "k--", linewidth=1.5, label=f"fit: ratio = {a_fit:.3f} sqrt(L/D)")
    ax.plot(x_line, x_line, ":", color="gray", linewidth=1, alpha=0.5, label="ratio = sqrt(L/D)")
    for width in sorted(set(widths)):
        ax.scatter([], [], color=width_colors[width], s=60, label=f"D={width}")
    ax.set_xlabel("sqrt(L/D)")
    ax.set_ylabel("Median tightness ratio (global)")
    ax.set_title("Tightness ratio vs sqrt(L/D)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "tightness_vs_sqrtLD.png", dpi=200)
    plt.close(fig)

    unique_widths = sorted(set(widths))
    fig, axes = plt.subplots(1, len(unique_widths), figsize=(5 * len(unique_widths), 5), sharey=True, squeeze=False)
    for ax, width in zip(axes.ravel(), unique_widths):
        subset = [r for r in valid if r["D"] == width]
        xs = [r["sqrt_L_over_D"] for r in subset]
        ys = [r["median_ratio_global"] for r in subset]
        ls = [r["L"] for r in subset]
        ax.plot(xs, ys, "o-", markersize=8, linewidth=2, color=width_colors[width])
        for x, y, depth in zip(xs, ys, ls):
            ax.annotate(f"L={depth}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        xr = np.linspace(0, max(max(xs), 1e-6) * 1.2, 50)
        ax.plot(xr, a_fit * xr, "k--", linewidth=1, alpha=0.5)
        ax.set_xlabel("sqrt(L/D)")
        ax.set_title(f"D = {width}")
        ax.grid(True, alpha=0.3)
    axes.ravel()[0].set_ylabel("Median tightness ratio")
    fig.suptitle("Tightness scaling by width", fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "tightness_by_width.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for row in valid:
        color = width_colors[row["D"]]
        ax.scatter(row["sqrt_L_over_D"], row["mag_drop"], color=color, s=60, zorder=5)
        ax.annotate(f"L={row['L']}", (row["sqrt_L_over_D"], row["mag_drop"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    for width in unique_widths:
        ax.scatter([], [], color=width_colors[width], s=60, label=f"D={width}")
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("sqrt(L/D)")
    ax.set_ylabel("Accuracy drop from magnitude replacement")
    ax.set_title("Magnitude replacement cost vs sqrt(L/D)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "mag_drop_vs_sqrtLD.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for row in valid:
        color = width_colors[row["D"]]
        ax.scatter(row["L"], row["test_acc"], color=color, s=80, zorder=5)
    for width in unique_widths:
        subset = sorted([r for r in valid if r["D"] == width], key=lambda r: r["L"])
        if len(subset) > 1:
            ax.plot([r["L"] for r in subset], [r["test_acc"] for r in subset], "-", color=width_colors[width], alpha=0.5)
        ax.scatter([], [], color=width_colors[width], s=60, label=f"D={width}")
    ax.set_xlabel("Depth L")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Test accuracy across configurations")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "test_accuracy_landscape.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def get_width_colors(valid):
    """Assign colors by width for consistent plotting."""
    widths = sorted({r["D"] for r in valid})
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, max(len(widths), 1)))
    return {w: c for w, c in zip(widths, colors)}



def _scatter_by_width(ax, valid, x_key, y_key, width_colors, annotate_depth=True, label_legend=True):
    """Shared scatter style for architecture plots."""
    for row in valid:
        color = width_colors[row["D"]]
        ax.scatter(row[x_key], row[y_key], color=color, s=60, zorder=5)
        if annotate_depth:
            ax.annotate(f"L={row['L']}", (row[x_key], row[y_key]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    if label_legend:
        for width in sorted(width_colors):
            ax.scatter([], [], color=width_colors[width], s=60, label=f"D={width}")



def plot_scatter_with_origin_fit(path, valid, x_key, y_key, width_colors, title, xlabel, ylabel):
    """Scatter plot with a fit through the origin."""
    x = np.array([row[x_key] for row in valid], dtype=np.float64)
    y = np.array([row[y_key] for row in valid], dtype=np.float64)
    slope, _, _, _ = fit_through_origin(x, y)
    fig, ax = plt.subplots(figsize=(8, 6))
    _scatter_by_width(ax, valid, x_key, y_key, width_colors)
    if np.isfinite(slope):
        xr = np.linspace(0, max(float(x.max()), 1e-6) * 1.1, 200)
        ax.plot(xr, slope * xr, "k--", linewidth=1.5, label=f"fit: y = {slope:.3f} x")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)



def make_heatmap(path, results, value_key, title):
    """Create a depth-width heatmap for a scalar configuration metric."""
    valid = [r for r in results if not r.get("skipped", False)]
    if not valid:
        return
    depths = sorted({r["L"] for r in valid})
    widths = sorted({r["D"] for r in valid})
    grid = np.full((len(depths), len(widths)), np.nan, dtype=np.float64)
    for row in valid:
        i = depths.index(row["L"])
        j = widths.index(row["D"])
        grid[i, j] = row.get(value_key, np.nan)

    fig, ax = plt.subplots(figsize=(1.5 + 1.2 * len(widths), 1.5 + 0.8 * len(depths)))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_yticks(np.arange(len(depths)))
    ax.set_yticklabels(depths)
    ax.set_xlabel("Width D")
    ax.set_ylabel("Depth L")
    ax.set_title(title)
    for i in range(len(depths)):
        for j in range(len(widths)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)



def make_eta_plots(results, ranking_rows, best_by_target, outdir):
    """Generate the requested eta comparison and diagnostic plots."""
    valid = [r for r in results if not r.get("skipped", False)]
    if len(valid) < 1:
        return

    width_colors = get_width_colors(valid)

    if len(valid) >= 2:
        plot_scatter_with_origin_fit(
            outdir / "tightness_pairl2_vs_sqrtLD.png",
            valid,
            "sqrt_L_over_D",
            "median_ratio_pair_l2",
            width_colors,
            "Pair-L2 tightness ratio vs sqrt(L/D)",
            "sqrt(L/D)",
            "Median ratio_pair_l2",
        )

    for target in ["median_ratio_pair_l2", "median_ratio_pair_hamming", "mag_drop"]:
        best = best_by_target.get(target)
        if not best:
            continue
        predictor = best["predictor"]
        x = np.array([row[predictor] for row in valid], dtype=np.float64)
        y = np.array([row[target] for row in valid], dtype=np.float64)
        slope, r2, _, _ = fit_through_origin(x, y)
        pear = pearson_corr(x, y)
        title = f"{target} vs {predictor} | pearson={pear:.3f}, r2={r2:.3f}, y={slope:.3f}x"
        plot_scatter_with_origin_fit(
            outdir / f"{target}_vs_best_predictor.png",
            valid,
            predictor,
            target,
            width_colors,
            title,
            predictor,
            target,
        )

    if len(valid) >= 2:
        pair_rows = [row for row in ranking_rows if row["target"] == "median_ratio_pair_l2"]
        best_pair_predictor = pair_rows[0]["predictor"] if pair_rows else "sqrt_L_over_D"
        panel_predictors = [
            "sqrt_L_over_D",
            "mean_eta_op_act",
            "mean_eta_op_D",
            "mean_eta_contrib_rss",
            "mean_eta_margin_rss",
            best_pair_predictor,
        ]
        seen = []
        panel_predictors = [p for p in panel_predictors if not (p in seen or seen.append(p))]
        ncols = 3
        nrows = int(math.ceil(len(panel_predictors) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.2 * nrows), squeeze=False)
        axes_flat = axes.ravel()
        for ax, predictor in zip(axes_flat, panel_predictors):
            _scatter_by_width(ax, valid, predictor, "median_ratio_pair_l2", width_colors, annotate_depth=False, label_legend=False)
            x = np.array([row[predictor] for row in valid], dtype=np.float64)
            y = np.array([row["median_ratio_pair_l2"] for row in valid], dtype=np.float64)
            slope, _, _, _ = fit_through_origin(x, y)
            if np.isfinite(slope):
                xr = np.linspace(0, max(float(x.max()), 1e-6) * 1.1, 100)
                ax.plot(xr, slope * xr, "k--", linewidth=1.2)
            ax.set_title(predictor)
            ax.set_xlabel(predictor)
            ax.set_ylabel("median_ratio_pair_l2")
            ax.grid(True, alpha=0.3)
        for ax in axes_flat[len(panel_predictors):]:
            ax.axis("off")
        for width in sorted(width_colors):
            axes_flat[0].scatter([], [], color=width_colors[width], s=50, label=f"D={width}")
        axes_flat[0].legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(outdir / "predictor_comparison_panel.png", dpi=200)
        plt.close(fig)

        make_heatmap(outdir / "heatmap_ratio_pairl2.png", valid, "median_ratio_pair_l2", "Median ratio_pair_l2")
        make_heatmap(outdir / "heatmap_mag_drop.png", valid, "mag_drop", "Magnitude replacement drop")
        best_pair = best_by_target.get("median_ratio_pair_l2")
        if best_pair:
            make_heatmap(
                outdir / "heatmap_best_predictor.png",
                valid,
                best_pair["predictor"],
                f"Best predictor values: {best_pair['predictor']}",
            )

        fig, ax = plt.subplots(figsize=(8, 6))
        best_pair = best_by_target.get("median_ratio_pair_l2")
        if best_pair:
            predictor = best_pair["predictor"]
            _scatter_by_width(ax, valid, "sqrt_L_over_D", predictor, width_colors)
            ax.set_xlabel("sqrt(L/D)")
            ax.set_ylabel(predictor)
            ax.set_title(f"{predictor} vs sqrt(L/D)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
            fig.tight_layout()
            fig.savefig(outdir / "eta_vs_sqrtLD.png", dpi=200)
        plt.close(fig)

    widths = sorted({r["D"] for r in valid})
    if widths:
        fig, axes = plt.subplots(1, len(widths), figsize=(5 * len(widths), 5), squeeze=False, sharey=True)
        for ax, width in zip(axes.ravel(), widths):
            subset = sorted([r for r in valid if r["D"] == width], key=lambda row: row["L"])
            for row in subset:
                layers = np.arange(1, len(row["mean_opnorm_by_layer"]) + 1)
                ax.plot(layers, row["mean_opnorm_by_layer"], marker="o", linewidth=1.8, label=f"L={row['L']}")
            ax.set_title(f"D={width}")
            ax.set_xlabel("Layer")
            ax.grid(True, alpha=0.3)
        axes.ravel()[0].set_ylabel("Mean route Jacobian op norm")
        axes.ravel()[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / "layerwise_jacobian_norms_by_depth.png", dpi=200)
        plt.close(fig)

    if valid:
        best_pair = best_by_target.get("median_ratio_pair_l2")
        best_name = best_pair["predictor"] if best_pair else "mean_eta_op_act"
        headers = [
            "L",
            "D",
            "test_acc",
            "mag_drop",
            "median_ratio_global",
            "median_ratio_pair_l2",
            "Delta_final",
            "sqrt(L/D)",
            "mean_eta_op_act",
            "mean_eta_op_D",
            "mean_eta_contrib_rss",
            "best_predictor_value",
        ]
        rows = []
        for row in valid:
            rows.append([
                str(row["L"]),
                str(row["D"]),
                f"{row['test_acc']:.3f}",
                f"{row['mag_drop']:.3f}",
                f"{row['median_ratio_global']:.4f}",
                f"{row['median_ratio_pair_l2']:.4f}",
                f"{row['distributed_agreement_final']:.4f}",
                f"{row['sqrt_L_over_D']:.4f}",
                f"{row['mean_eta_op_act']:.4f}",
                f"{row['mean_eta_op_D']:.4f}",
                f"{row['mean_eta_contrib_rss']:.4f}",
                f"{row[best_name]:.4f}",
            ])
        fig, ax = plt.subplots(figsize=(16, max(4, 0.45 * len(rows) + 1.5)))
        ax.axis("off")
        table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.35)
        for j in range(len(headers)):
            table[0, j].set_facecolor("#2F5D8A")
            table[0, j].set_text_props(color="white", fontweight="bold")
        fig.suptitle(f"Eta summary table | best predictor={best_name}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(outdir / "summary_table_eta.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Per-configuration experiment
# ---------------------------------------------------------------------------


def make_device(device_str):
    """Normalize a device string into a torch.device."""
    return torch.device(device_str)



def build_loaders(args, pin_memory):
    """Construct training and analysis data loaders."""
    train_set, test_set = build_svhn(args.data_root)
    train_kwargs = dataloader_kwargs(args.train_workers, pin_memory)
    eval_kwargs = dataloader_kwargs(args.eval_workers, pin_memory)
    analysis_kwargs = dataloader_kwargs(args.analysis_workers, pin_memory)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        **train_kwargs,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=512,
        shuffle=False,
        **eval_kwargs,
    )
    train_analysis_loader = DataLoader(
        train_set,
        batch_size=512,
        shuffle=False,
        **analysis_kwargs,
    )
    test_analysis_loader = DataLoader(
        test_set,
        batch_size=512,
        shuffle=False,
        **analysis_kwargs,
    )
    return train_loader, test_loader, train_analysis_loader, test_analysis_loader



def run_single_configuration(args, config_idx, total_configs, config, device_str, outdir, loaders=None):
    """Train one configuration and compute all requested metrics."""
    depth, width = config
    print(f"\n[{config_idx + 1}/{total_configs}] device={device_str} L={depth}, D={width}", flush=True)
    print("-" * 60, flush=True)

    set_seed(args.seed + config_idx * 1000)
    device = make_device(device_str)
    if loaders is None:
        pin_memory = device.type == "cuda"
        train_loader, test_loader, train_analysis_loader, test_analysis_loader = build_loaders(args, pin_memory)
    else:
        train_loader, test_loader, train_analysis_loader, test_analysis_loader = loaders

    model = DeepMLP(width=width, depth=depth)
    layer_dims = list(model.hidden_dims)
    sqrt_sum_inv_d = math.sqrt(sum(1.0 / dim for dim in layer_dims)) if layer_dims else float("nan")
    homogeneous = len(set(layer_dims)) == 1
    sqrt_l_over_d = math.sqrt(len(layer_dims) / layer_dims[0]) if homogeneous and layer_dims else float("nan")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}, sqrt(L/D)={sqrt_l_over_d:.4f}, sqrt(sum 1/D)={sqrt_sum_inv_d:.4f}", flush=True)

    t0 = time.time()
    test_acc = train_model(
        model,
        train_loader,
        test_loader,
        device,
        epochs=args.epochs,
        lr=args.lr,
        wd=args.wd,
    )
    train_time = time.time() - t0
    print(f"  Training time: {train_time:.1f}s, test_acc={test_acc:.4f}", flush=True)

    base_entry = {
        "L": depth,
        "D": width,
        "sqrt_L_over_D": float(sqrt_l_over_d),
        "sqrt_sum_invD": float(sqrt_sum_inv_d),
        "layer_dims": layer_dims,
        "test_acc": float(test_acc),
        "train_time": float(train_time),
        "total_params": int(total_params),
        "device": device_str,
        "skipped": False,
    }

    if test_acc < 0.15:
        print("  SKIPPING analysis (test_acc too low)", flush=True)
        base_entry["skipped"] = True
        return base_entry

    print("  Collecting train representations...", flush=True)
    train_data = collect_all(model, train_analysis_loader, device, max_n=args.train_ref_samples)

    pair_test_n = args.pair_samples if args.pair_samples is not None else args.max_test
    pair_test_n = min(pair_test_n, args.max_test)
    jacobian_test_n = min(args.jacobian_samples, args.max_test)
    test_collect_n = max(pair_test_n, jacobian_test_n)

    print("  Collecting test representations...", flush=True)
    test_data = collect_all(model, test_analysis_loader, device, max_n=test_collect_n)
    pair_test_data = test_data if pair_test_n == test_collect_n else {
        key: (value[:pair_test_n] if isinstance(value, torch.Tensor) else [layer[:pair_test_n] for layer in value])
        for key, value in test_data.items()
    }

    print("  Computing reference magnitudes...", flush=True)
    ref_stats = compute_reference_magnitudes(train_data)

    print("  Computing distributed agreement...", flush=True)
    agreement_by_layer = []
    agreement_delta_means_by_layer = []
    for g_layer in train_data["g_list"]:
        layer_agreement = compute_distributed_agreement(train_data["labels"], g_layer)
        agreement_by_layer.append(layer_agreement)
        agreement_delta_means_by_layer.append(layer_agreement["Delta"])
    final_agreement = agreement_by_layer[-1]
    final_delta_summary = summarize_array(final_agreement["delta_j"])

    print("  Measuring tightness metrics...", flush=True)
    t1 = time.time()
    tight = measure_tightness_improved(model, train_data, pair_test_data, k=args.k, device=device_str)
    tight_time = time.time() - t1
    print(
        "  Tightness: "
        f"global={tight['ratio_global']['median']:.4f}, "
        f"pair_l2={tight['ratio_pair_l2']['median']:.4f}, "
        f"pair_hamming={tight['ratio_pair_hamming']['median']:.4f} "
        f"({tight_time:.1f}s)",
        flush=True,
    )

    print("  Computing eta metrics...", flush=True)
    eta = compute_eta_metrics(model, test_data, ref_stats, max_samples=jacobian_test_n)

    print("  Magnitude replacement...", flush=True)
    old_mag_acc = mag_replacement_acc(model, train_data, pair_test_data, device)
    mag_acc = mag_replacement_acc_with_reference(model, pair_test_data, ref_stats["mu_active"][-1], device)
    mag_acc_uncond = mag_replacement_acc_with_reference(model, pair_test_data, ref_stats["mu_unconditional"][-1], device)
    mag_drop = test_acc - mag_acc
    mag_drop_unconditional = test_acc - mag_acc_uncond
    gate_dominance = mag_acc / max(test_acc, 1e-8)

    entry = {
        **base_entry,
        "train_ref_samples": int(train_data["labels"].size(0)),
        "pair_samples": int(pair_test_data["labels"].size(0)),
        "jacobian_samples": int(eta["n_samples"]),
        "median_ratio_global": tight["ratio_global"]["median"],
        "mean_ratio_global": tight["ratio_global"]["mean"],
        "p25_ratio_global": tight["ratio_global"]["p25"],
        "p75_ratio_global": tight["ratio_global"]["p75"],
        "p05_ratio_global": tight["ratio_global"]["p05"],
        "p95_ratio_global": tight["ratio_global"]["p95"],
        "median_ratio_pair_l2": tight["ratio_pair_l2"]["median"],
        "mean_ratio_pair_l2": tight["ratio_pair_l2"]["mean"],
        "p25_ratio_pair_l2": tight["ratio_pair_l2"]["p25"],
        "p75_ratio_pair_l2": tight["ratio_pair_l2"]["p75"],
        "p05_ratio_pair_l2": tight["ratio_pair_l2"]["p05"],
        "p95_ratio_pair_l2": tight["ratio_pair_l2"]["p95"],
        "median_ratio_pair_hamming": tight["ratio_pair_hamming"]["median"],
        "mean_ratio_pair_hamming": tight["ratio_pair_hamming"]["mean"],
        "p25_ratio_pair_hamming": tight["ratio_pair_hamming"]["p25"],
        "p75_ratio_pair_hamming": tight["ratio_pair_hamming"]["p75"],
        "p05_ratio_pair_hamming": tight["ratio_pair_hamming"]["p05"],
        "p95_ratio_pair_hamming": tight["ratio_pair_hamming"]["p95"],
        "W_delta": tight["W_delta"],
        "tightness_time": float(tight_time),
        "mag_replaced_acc_old": float(old_mag_acc),
        "mag_replaced_acc": float(mag_acc),
        "mag_replaced_acc_unconditional": float(mag_acc_uncond),
        "mag_drop": float(mag_drop),
        "mag_drop_unconditional": float(mag_drop_unconditional),
        "gate_dominance": float(gate_dominance),
        "mean_mu_by_layer": ref_stats["mean_mu_by_layer"],
        "std_mu_by_layer": ref_stats["std_mu_by_layer"],
        "mean_mu_unconditional_by_layer": ref_stats["mean_mu_unconditional_by_layer"],
        "std_mu_unconditional_by_layer": ref_stats["std_mu_unconditional_by_layer"],
        "distributed_agreement_by_layer": agreement_delta_means_by_layer,
        "distributed_agreement_final": float(final_agreement["Delta"]),
        "mean_prob_same_label_same_state_final": float(final_agreement["mean_prob_same_label_same_state"]),
        "mean_prob_diff_label_same_state_final": float(final_agreement["mean_prob_diff_label_same_state"]),
        "mean_delta_j_final": float(final_delta_summary["mean"]),
        "median_delta_j_final": float(final_delta_summary["median"]),
        "p25_delta_j_final": float(final_delta_summary["p25"]),
        "p75_delta_j_final": float(final_delta_summary["p75"]),
        "p05_delta_j_final": float(final_delta_summary["p05"]),
        "p95_delta_j_final": float(final_delta_summary["p95"]),
        **eta["summary"],
        **eta["layer_summary"],
    }

    if args.save_sample_metrics:
        sample_dir = outdir / "sample_metrics"
        sample_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            sample_dir / f"samples_L{depth}_D{width}.npz",
            **{name: np.asarray(values, dtype=np.float32) for name, values in eta["sample_metrics"].items()},
        )
        np.savez_compressed(
            sample_dir / f"agreement_L{depth}_D{width}.npz",
            delta_j_final=np.asarray(final_agreement["delta_j"], dtype=np.float32),
            prob_same_label_same_state_final=np.asarray(final_agreement["prob_same_label_same_state"], dtype=np.float32),
            prob_diff_label_same_state_final=np.asarray(final_agreement["prob_diff_label_same_state"], dtype=np.float32),
        )

    print(
        f"  >>> sqrt(L/D)={sqrt_l_over_d:.4f}, "
        f"pair_l2={entry['median_ratio_pair_l2']:.4f}, "
        f"mag_drop={entry['mag_drop']:.4f}, "
        f"Delta_final={entry['distributed_agreement_final']:.4f}",
        flush=True,
    )
    return entry


# ---------------------------------------------------------------------------
# Multi-GPU execution
# ---------------------------------------------------------------------------


def resolve_devices(args):
    """Resolve requested devices, defaulting to up to two visible GPUs."""
    if args.devices:
        return [dev.strip() for dev in args.devices.split(",") if dev.strip()]
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if count >= 2:
            return [f"cuda:{i}" for i in range(2)]
        return ["cuda:0"]
    return ["cpu"]


def resolve_worker_count(explicit_value, default_value, multi_gpu_safe_value, num_devices):
    """Pick a worker count, defaulting to conservative values for multi-GPU runs."""
    if explicit_value is not None:
        return explicit_value
    if num_devices > 1:
        return multi_gpu_safe_value
    return default_value



def worker_main(device_str, worker_id, configs, args, outdir, result_queue):
    """Worker process that handles a subset of configurations on one device."""
    try:
        if device_str.startswith("cuda"):
            torch.cuda.set_device(torch.device(device_str))
        pin_memory = device_str.startswith("cuda")
        loaders = build_loaders(args, pin_memory)
        for config_idx, total_idx, config in configs:
            result = run_single_configuration(args, total_idx, args.total_configs, config, device_str, outdir, loaders=loaders)
            result_queue.put(("result", result))
        result_queue.put(("done", {"worker_id": worker_id, "device": device_str}))
    except Exception as exc:
        result_queue.put(("error", {"worker_id": worker_id, "device": device_str, "error": repr(exc)}))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=str, default="./scaling_results_eta")
    parser.add_argument("--device", type=str, default=None, help="Legacy single-device override.")
    parser.add_argument("--devices", type=str, default=None, help="Comma-separated device list, e.g. cuda:0,cuda:1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--k", type=int, default=15, help="k for Hamming kNN")
    parser.add_argument("--max-train", type=int, default=15000, help="Legacy alias; unused directly in eta path.")
    parser.add_argument("--max-test", type=int, default=3000, help="Max test samples collected for analysis")
    parser.add_argument("--jacobian-samples", type=int, default=1000, help="Test samples used for Jacobian eta metrics")
    parser.add_argument("--pair-samples", type=int, default=None, help="Test samples used for kNN tightness; default=max_test")
    parser.add_argument("--train-ref-samples", type=int, default=15000, help="Train samples used to estimate reference magnitudes")
    parser.add_argument("--train-workers", type=int, default=None, help="Train DataLoader workers; default is conservative on multi-GPU runs")
    parser.add_argument("--eval-workers", type=int, default=None, help="Eval DataLoader workers; default is conservative on multi-GPU runs")
    parser.add_argument("--analysis-workers", type=int, default=None, help="Analysis DataLoader workers; default is conservative on multi-GPU runs")
    parser.add_argument("--save-sample-metrics", action="store_true")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8, 12])
    parser.add_argument("--widths", type=int, nargs="+", default=[128,256, 512, 1024, 2048])
    args = parser.parse_args()

    if args.device and not args.devices:
        args.devices = args.device

    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    devices = resolve_devices(args)
    configs = list(product(args.depths, args.widths))
    args.total_configs = len(configs)
    args.train_workers = resolve_worker_count(args.train_workers, default_value=4, multi_gpu_safe_value=0, num_devices=len(devices))
    args.eval_workers = resolve_worker_count(args.eval_workers, default_value=4, multi_gpu_safe_value=0, num_devices=len(devices))
    args.analysis_workers = resolve_worker_count(args.analysis_workers, default_value=4, multi_gpu_safe_value=0, num_devices=len(devices))

    print("Loading SVHN metadata...", flush=True)
    print("=" * 72, flush=True)
    print(f"Running {len(configs)} configurations: L x D = {args.depths} x {args.widths}", flush=True)
    print(f"Devices: {devices}", flush=True)
    print(
        f"Loader workers: train={args.train_workers}, eval={args.eval_workers}, analysis={args.analysis_workers}",
        flush=True,
    )
    print("=" * 72, flush=True)

    assignments = [[] for _ in devices]
    for idx, config in enumerate(configs):
        assignments[idx % len(devices)].append((len(assignments[idx % len(devices)]), idx, config))

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    workers = []
    for worker_id, (device_str, worker_configs) in enumerate(zip(devices, assignments)):
        if not worker_configs:
            continue
        proc = ctx.Process(
            target=worker_main,
            args=(device_str, worker_id, worker_configs, args, outdir, result_queue),
        )
        proc.start()
        workers.append(proc)

    results = []
    done_count = 0
    while done_count < len(workers):
        msg_type, payload = result_queue.get()
        if msg_type == "result":
            results.append(payload)
            results = sort_results(results)
            save_json(outdir / "results_eta.json", results)
            save_results_csv(outdir / "results_eta.csv", results)
        elif msg_type == "done":
            done_count += 1
        elif msg_type == "error":
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
            raise RuntimeError(f"Worker failure on {payload['device']}: {payload['error']}")

    for proc in workers:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {proc.exitcode}")

    results = sort_results(results)
    save_json(outdir / "results_eta.json", results)
    save_results_csv(outdir / "results_eta.csv", results)

    ranking_rows, best_by_target = rank_predictors(results)
    ranking_rows = sorted(
        ranking_rows,
        key=lambda row: (row["target"], -np.nan_to_num(abs(row["pearson"]), nan=-np.inf), np.nan_to_num(row["relative_mae"], nan=np.inf)),
    )
    save_json(outdir / "predictor_ranking.json", ranking_rows)
    save_results_csv(outdir / "predictor_ranking_flat.csv", ranking_rows)
    save_ranking_csv(outdir / "predictor_ranking.csv", ranking_rows)

    make_original_style_plots(results, outdir)
    make_eta_plots(results, ranking_rows, best_by_target, outdir)

    valid = [r for r in results if not r.get("skipped", False)]
    print("\n" + "=" * 72, flush=True)
    print("RESULTS SUMMARY", flush=True)
    print("=" * 72, flush=True)
    if not valid:
        print("No valid configurations exceeded the accuracy threshold.", flush=True)
        return

    baseline_key = "sqrt_L_over_D"
    for target in ["median_ratio_global", "median_ratio_pair_l2", "median_ratio_pair_hamming", "mag_drop", "gate_dominance"]:
        best = best_by_target.get(target)
        if not best:
            continue
        baseline = next((row for row in ranking_rows if row["target"] == target and row["predictor"] == baseline_key), None)
        material = False
        if baseline and np.isfinite(best["pearson"]) and np.isfinite(baseline["pearson"]):
            material = abs(best["pearson"]) >= abs(baseline["pearson"]) + 0.10
        print(f"Best predictor for {target}: {best['predictor']}", flush=True)
        print(
            f"  Top Pearson: {best['pearson']:.4f}, Spearman: {best['spearman']:.4f}, "
            f"fit: y = {best['origin_slope']:.4f} x, R^2={best['origin_r2']:.4f}",
            flush=True,
        )
        if baseline:
            print(
                f"  Against sqrt(L/D): pearson {baseline['pearson']:.4f} -> {best['pearson']:.4f}, "
                f"material improvement={material}",
                flush=True,
            )
        top5 = [row for row in ranking_rows if row["target"] == target][:5]
        for rank_idx, row in enumerate(top5, start=1):
            print(
                f"    {rank_idx}. {row['predictor']}: pearson={row['pearson']:.4f}, "
                f"spearman={row['spearman']:.4f}, R^2={row['origin_r2']:.4f}",
                flush=True,
            )

    best_pair = best_by_target.get("median_ratio_pair_l2")
    best_name = best_pair["predictor"] if best_pair else "mean_eta_op_act"

    print("\nCompact table", flush=True)
    print(f"{'L':>4} {'D':>6} {'Test':>7} {'Drop':>7} {'PairL2':>9} {'Delta':>8} {'sqrt(L/D)':>10} {best_name:>18}", flush=True)
    print("-" * 92, flush=True)
    for row in valid:
        print(
            f"{row['L']:4d} {row['D']:6d} {row['test_acc']:7.3f} {row['mag_drop']:7.3f} "
            f"{row['median_ratio_pair_l2']:9.4f} {row['distributed_agreement_final']:8.4f} "
            f"{row['sqrt_L_over_D']:10.4f} {row[best_name]:18.4f}",
            flush=True,
        )

    print("\nFinal-layer distributed agreement summary", flush=True)
    for row in valid:
        print(
            f"  L={row['L']}, D={row['D']}: "
            f"Delta={row['distributed_agreement_final']:.4f}, "
            f"mean(delta_j)={row['mean_delta_j_final']:.4f}, "
            f"median(delta_j)={row['median_delta_j_final']:.4f}, "
            f"P_same={row['mean_prob_same_label_same_state_final']:.4f}, "
            f"P_diff={row['mean_prob_diff_label_same_state_final']:.4f}",
            flush=True,
        )

    print(f"\nAll eta results saved to {outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
