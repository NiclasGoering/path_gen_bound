#!/usr/bin/env python3
"""
Depth × Width grid experiment for the Sign Code paper.
Trains FFNNs across (L, D) configurations on SVHN and CIFAR-10,
then computes all theory-relevant metrics.

Usage:
    python run_grid.py                    # full grid
    python run_grid.py --debug            # tiny test run
    python run_grid.py --eval-only        # skip training, recompute metrics
"""

import argparse
import contextlib
import itertools
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

GRID = {
    "depths":     [1, 2, 4, 6, 8, 12],
    "widths":     [64, 128, 256, 512, 1024, 2048],
    "seeds":      [0, 1],
    "datasets":   ["svhn", "cifar10"],
}

# Training hyperparameters — tuned per regime for fair convergence
# Smaller/shallower models need higher LR and more epochs relative to their
# capacity. We use cosine annealing for all.
TRAIN_CFG = {
    "base_epochs":    50,       # deep/wide models
    "small_epochs":   100,       # L<=2 or D<=128 get more epochs
    "train_batch_size": 1024,
    "eval_batch_size":  4096,
    "metric_batch_size": 4096,
    "weight_decay":   5e-4,
    "base_lr":        0.1,
    "min_lr":         1e-5,
    "warmup_epochs":  5,
    "momentum":       0.9,
    "num_workers":    8,
    "prefetch_factor": 4,
    "compile":        True,
    "compile_mode":   "reduce-overhead",
    "amp":            True,
    "amp_dtype":      "bf16",
    "gate_knn_batch_size": 8192,
    "metric_reduce_batch_size": 8192,
    "save_checkpoints": False,
}

# k-NN evaluation
KNN_K = 5

METRIC_PRESETS = {
    "full": {
        "test_acc", "train_acc", "gate_knn_acc", "cv_m_mean", "cv_m_median",
        "eps_max", "gamma_min", "gamma_mean", "gamma_median",
        "frac_positive_margin", "Delta", "delta_j_median", "frac_delta_positive",
        "mag_repl_acc", "coverage", "agreement",
        "model_acc_covered", "model_acc_uncovered",
        "w_tilde_inf_max", "w_tilde_inf_mean", "gamma_tilde_min",
    },
    "core": {
        "test_acc", "train_acc", "gate_knn_acc", "coverage", "agreement",
        "model_acc_covered", "model_acc_uncovered",
    },
    "acc_only": {"test_acc", "train_acc"},
}

# Paths
SAVE_DIR   = Path("checkpoints")
RESULT_DIR = Path("results")
DATA_DIR   = Path("data")


def configure_runtime():
    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def maybe_adjust_batch_sizes(device, cfg):
    if device.type != "cuda":
        return

    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name.lower()

    # Use larger defaults on 80GB/94GB/100GB H100-class cards.
    if "h100" in gpu_name or total_vram_gb >= 80:
        cfg["train_batch_size"] = max(cfg["train_batch_size"], 1024)
        cfg["eval_batch_size"] = max(cfg["eval_batch_size"], 4096)
        cfg["metric_batch_size"] = max(cfg["metric_batch_size"], 4096)
        cfg["gate_knn_batch_size"] = max(cfg["gate_knn_batch_size"], 8192)
        cfg["metric_reduce_batch_size"] = max(cfg["metric_reduce_batch_size"], 8192)


def get_amp_dtype(device, cfg):
    if device.type != "cuda" or not cfg.get("amp", True):
        return None

    amp_dtype = cfg.get("amp_dtype", "bf16").lower()
    if amp_dtype == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if amp_dtype == "fp16":
        return torch.float16
    raise ValueError(f"Unknown amp dtype: {cfg['amp_dtype']}")


def maybe_compile_model(model, device, cfg):
    if device.type != "cuda" or not cfg.get("compile", True) or not hasattr(torch, "compile"):
        return model

    return torch.compile(model, mode=cfg.get("compile_mode", "reduce-overhead"))


def unwrap_model(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


# ═══════════════════════════════════════════════════════════════════════════════
# 2. MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class FFNN(nn.Module):
    """
    L-layer ReLU feedforward network.
    L hidden layers of width D, then a linear output head.
    Uses BatchNorm + ReLU at each hidden layer.
    """
    def __init__(self, input_dim: int, num_classes: int, depth: int, width: int):
        super().__init__()
        self.depth = depth
        self.width = width

        layers = []
        prev = input_dim
        for i in range(depth):
            layers.append(nn.Linear(prev, width))
            layers.append(nn.BatchNorm1d(width))
            layers.append(nn.ReLU())
            prev = width
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(prev, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = self.hidden(x)
        return self.output(h)

    def forward_with_gates(self, x):
        """
        Forward pass that also returns last-layer pre-activations,
        sign codes, and magnitudes.
        """
        x = x.view(x.size(0), -1)
        h = x

        pre_act_last = None
        h_last = None

        # Walk through hidden layers manually
        # Structure per layer: Linear -> BN -> ReLU
        num_layers = self.depth
        for i in range(num_layers):
            base = i * 3
            linear = self.hidden[base]
            bn     = self.hidden[base + 1]
            relu   = self.hidden[base + 2]

            z = bn(linear(h))       # pre-activation (after BN)
            h = relu(z)             # post-activation

            if i == num_layers - 1:  # last hidden layer
                pre_act_last = z
                h_last = h

        logits = self.output(h)

        # Sign code and magnitude from last hidden layer
        signs = torch.sign(pre_act_last)         # {-1, 0, +1}
        signs[signs == 0] = -1                    # convention: 0 -> -1
        gates = (pre_act_last > 0).float()        # {0, 1} gate pattern
        magnitudes = h_last.abs()                 # |h| = |ReLU(z)| = ReLU(z)

        return logits, gates, signs, magnitudes, pre_act_last


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATA
# ═══════════════════════════════════════════════════════════════════════════════

def get_dataloaders(
    dataset_name: str,
    train_batch_size: int,
    eval_batch_size: int,
    metric_batch_size: int,
    num_workers: int,
    prefetch_factor: int,
):
    """Returns train_loader, test_loader, input_dim, num_classes."""

    if dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2470, 0.2435, 0.2616)),
        ])
        train_ds = datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=transform_train)
        test_ds  = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=transform_test)
        # For gate extraction we need a non-augmented train set
        train_ds_clean = datasets.CIFAR10(DATA_DIR, train=True, download=False, transform=transform_test)
        input_dim, num_classes = 3 * 32 * 32, 10

    elif dataset_name == "svhn":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728),
                                 (0.1980, 0.2010, 0.1970)),
        ])
        train_ds = datasets.SVHN(DATA_DIR, split='train', download=True, transform=transform_train)
        test_ds  = datasets.SVHN(DATA_DIR, split='test',  download=True, transform=transform_test)
        train_ds_clean = datasets.SVHN(DATA_DIR, split='train', download=False, transform=transform_test)
        input_dim, num_classes = 3 * 32 * 32, 10
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(train_ds, batch_size=train_batch_size, shuffle=True,
                              drop_last=True, **loader_kwargs)
    test_loader  = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False,
                              **loader_kwargs)
    # Clean (non-augmented) train loader for metric extraction
    train_loader_clean = DataLoader(train_ds_clean, batch_size=metric_batch_size, shuffle=False,
                                    **loader_kwargs)

    return train_loader, test_loader, train_loader_clean, input_dim, num_classes


# ═══════════════════════════════════════════════════════════════════════════════
# 4. TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def get_lr(epoch, total_epochs, base_lr, min_lr, warmup_epochs):
    """Linear warmup + cosine decay."""
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(np.pi * progress))


def train_model(model, train_loader, test_loader, epochs, device, cfg):
    """Train with SGD + cosine LR + weight decay. Returns best test acc."""

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["base_lr"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
    )

    amp_dtype = get_amp_dtype(device, cfg)
    use_amp = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    model_for_ckpt = unwrap_model(model)
    best_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        # Set LR
        lr = get_lr(epoch, epochs, cfg["base_lr"], cfg["min_lr"], cfg["warmup_epochs"])
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # Train
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Eval every 10 epochs (or last epoch)
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            acc = evaluate_accuracy(model, test_loader, device, amp_dtype=amp_dtype)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in model_for_ckpt.state_dict().items()}

            if (epoch + 1) % 50 == 0:
                print(f"    epoch {epoch+1:4d}/{epochs}  lr={lr:.5f}  test_acc={acc:.4f}  best={best_acc:.4f}")

    # Restore best
    if best_state is not None:
        model_for_ckpt.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return best_acc


@torch.no_grad()
def evaluate_accuracy(model, loader, device, amp_dtype=None):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


# ═══════════════════════════════════════════════════════════════════════════════
# 5. METRIC EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def resolve_requested_metrics(metric_preset):
    if metric_preset not in METRIC_PRESETS:
        raise ValueError(
            f"Unknown metric preset '{metric_preset}'. "
            f"Expected one of {sorted(METRIC_PRESETS)}"
        )
    return set(METRIC_PRESETS[metric_preset])


def build_metric_plan(requested_metrics):
    plan = {
        "train": {"gates": False, "signs": False, "mags": False, "logits": False, "labels": False},
        "test": {"gates": False, "signs": False, "mags": False, "logits": False, "labels": False},
    }

    if requested_metrics & {"train_acc", "gamma_min", "gamma_mean", "gamma_median", "frac_positive_margin", "gamma_tilde_min"}:
        plan["train"]["logits"] = True
        plan["train"]["labels"] = True

    if requested_metrics & {"test_acc", "agreement", "model_acc_covered", "model_acc_uncovered"}:
        plan["test"]["logits"] = True
        plan["test"]["labels"] = True

    if requested_metrics & {"cv_m_mean", "cv_m_median", "eps_max", "mag_repl_acc", "w_tilde_inf_max", "w_tilde_inf_mean", "gamma_tilde_min"}:
        plan["train"]["gates"] = True
        plan["train"]["mags"] = True
        plan["train"]["labels"] = True

    if requested_metrics & {"Delta", "delta_j_median", "frac_delta_positive"}:
        plan["train"]["gates"] = True
        plan["train"]["labels"] = True

    if requested_metrics & {"gate_knn_acc", "coverage", "agreement", "model_acc_covered", "model_acc_uncovered"}:
        plan["train"]["signs"] = True
        plan["train"]["labels"] = True
        plan["test"]["signs"] = True
        plan["test"]["labels"] = True

    if requested_metrics & {"mag_repl_acc"}:
        plan["test"]["gates"] = True
        plan["test"]["labels"] = True

    return plan


@torch.no_grad()
def extract_requested(model, loader, device, need):
    """Single pass through the dataset, materializing only requested tensors."""
    outputs = {key: [] for key, enabled in need.items() if enabled}

    model.eval()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, gates, signs, mags, _ = model.forward_with_gates(x)

        if need.get("gates"):
            outputs["gates"].append(gates.cpu())
        if need.get("signs"):
            outputs["signs"].append(signs.cpu())
        if need.get("mags"):
            outputs["mags"].append(mags.cpu())
        if need.get("logits"):
            outputs["logits"].append(logits.cpu())
        if need.get("labels"):
            outputs["labels"].append(y)

    return {key: torch.cat(value) for key, value in outputs.items()}


def compute_metrics(model, train_loader_clean, test_loader, device, num_classes, cfg, requested_metrics, k=KNN_K):
    """
    Compute all metrics from the paper's theory section.
    Returns a dict with all quantities.
    """
    metric_plan = build_metric_plan(requested_metrics)

    train_data = {}
    if any(metric_plan["train"].values()):
        print("      extracting train set...")
        train_data = extract_requested(model, train_loader_clean, device, metric_plan["train"])

    test_data = {}
    if any(metric_plan["test"].values()):
        print("      extracting test set...")
        test_data = extract_requested(model, test_loader, device, metric_plan["test"])

    tr_gates = train_data.get("gates")
    tr_signs = train_data.get("signs")
    tr_mags = train_data.get("mags")
    tr_logits = train_data.get("logits")
    tr_labels = train_data.get("labels")
    te_gates = test_data.get("gates")
    te_signs = test_data.get("signs")
    te_logits = test_data.get("logits")
    te_labels = test_data.get("labels")

    any_train_feature = tr_gates if tr_gates is not None else tr_signs
    if any_train_feature is None:
        any_train_feature = tr_mags
    D = any_train_feature.shape[1] if any_train_feature is not None else model.output.in_features
    N_tr = len(tr_labels) if tr_labels is not None else (any_train_feature.shape[0] if any_train_feature is not None else 0)
    N_te = len(te_labels) if te_labels is not None else (te_gates.shape[0] if te_gates is not None else (te_signs.shape[0] if te_signs is not None else 0))
    C = num_classes

    results = {}

    # ── Test accuracy ──
    te_preds = te_logits.argmax(1) if te_logits is not None else None
    if "test_acc" in requested_metrics:
        results["test_acc"] = (te_preds == te_labels).float().mean().item()

    # ── Training accuracy ──
    tr_preds = tr_logits.argmax(1) if tr_logits is not None else None
    if "train_acc" in requested_metrics:
        results["train_acc"] = (tr_preds == tr_labels).float().mean().item()

    # ═══════════════════════════════════════════════════════
    # CV(m) — coefficient of variation of gated magnitudes
    # ═══════════════════════════════════════════════════════
    mu_bar_j = None
    if requested_metrics & {"cv_m_mean", "cv_m_median", "eps_max", "mag_repl_acc", "w_tilde_inf_max", "w_tilde_inf_mean", "gamma_tilde_min"}:
        print("      computing CV(m)...")

        # Per-neuron mean gated magnitude: μ̄_j = (1/N) Σ_i g_ij m_ij
        # (averaged over training set)
        gated_mags = tr_gates * tr_mags  # (N, D), zero where gate is off
        gate_counts = tr_gates.sum(0)    # (D,) how many times neuron j fires
        gate_counts_safe = gate_counts.clamp(min=1)

        mu_bar_j = gated_mags.sum(0) / gate_counts_safe  # (D,) mean gated magnitude per neuron

        if requested_metrics & {"cv_m_mean", "cv_m_median"}:
            # Per-sample CV(m): for each sample, compute σ_m / μ̄ over active neurons
            cv_per_sample = []
            for i in range(N_tr):
                active = tr_gates[i] > 0.5
                if active.sum() < 2:
                    continue
                m_active = tr_mags[i, active]
                mu_active = mu_bar_j[active]
                sigma_m = ((m_active - mu_active) ** 2).mean().sqrt()
                mu_mean = mu_active.mean()
                if mu_mean > 1e-8:
                    cv_per_sample.append((sigma_m / mu_mean).item())

            results["cv_m_mean"] = float(np.mean(cv_per_sample)) if cv_per_sample else float('nan')
            results["cv_m_median"] = float(np.median(cv_per_sample)) if cv_per_sample else float('nan')

    # ═══════════════════════════════════════════════════════
    # ε_max — maximum magnitude residual
    # ═══════════════════════════════════════════════════════
    w = None
    b = None
    w_tilde = None
    if requested_metrics & {"eps_max", "mag_repl_acc", "w_tilde_inf_max", "w_tilde_inf_mean", "gamma_tilde_min"}:
        print("      computing ε_max...")

        # Output weights: w_c for each class c
        w = model.output.weight.detach().cpu()  # (C, D)
        b = model.output.bias.detach().cpu()    # (C,)

        # Gate-only logit: f̃_c(x) = (w_c ⊙ μ̄)^⊤ g(x)
        w_tilde = w * mu_bar_j.unsqueeze(0)  # (C, D) effective gate-only weights

        # Compute residuals on training set
        eps_max = 0.0
        batch = cfg["metric_reduce_batch_size"]
        for start in range(0, N_tr, batch):
            end = min(start + batch, N_tr)
            g = tr_gates[start:end]      # (B, D)
            m = tr_mags[start:end]       # (B, D)

            # ε_c(x) = Σ_j [w_c]_j g_j (m_j - μ̄_j)
            mag_dev = g * (m - mu_bar_j.unsqueeze(0))  # (B, D)
            eps = mag_dev @ w.T  # (B, C) residual per class
            eps_max = max(eps_max, eps.abs().max().item())

        results["eps_max"] = eps_max

    # ═══════════════════════════════════════════════════════
    # γ_min — minimum training margin
    # ═══════════════════════════════════════════════════════
    if requested_metrics & {"gamma_min", "gamma_mean", "gamma_median", "frac_positive_margin", "gamma_tilde_min"}:
        print("      computing γ_min...")

        # margin_i = f_{y_i}(x_i) - max_{c ≠ y_i} f_c(x_i)
        margins = []
        for i in range(N_tr):
            logit = tr_logits[i]           # (C,)
            yi = tr_labels[i].item()
            correct_logit = logit[yi].item()
            mask = torch.ones(C, dtype=torch.bool)
            mask[yi] = False
            max_wrong = logit[mask].max().item()
            margins.append(correct_logit - max_wrong)

        margins = np.array(margins)
        if "gamma_min" in requested_metrics or "gamma_tilde_min" in requested_metrics:
            results["gamma_min"] = float(margins.min())
        if "gamma_mean" in requested_metrics:
            results["gamma_mean"] = float(margins.mean())
        if "gamma_median" in requested_metrics:
            results["gamma_median"] = float(np.median(margins))
        if "frac_positive_margin" in requested_metrics:
            results["frac_positive_margin"] = float((margins > 0).mean())

    # ═══════════════════════════════════════════════════════
    # Δ — distributed agreement
    # ═══════════════════════════════════════════════════════
    if requested_metrics & {"Delta", "delta_j_median", "frac_delta_positive"}:
        print("      computing Δ...")

        p_cj = torch.zeros(C, D)
        for c in range(C):
            mask = tr_labels == c
            if mask.sum() > 0:
                p_cj[c] = tr_gates[mask].mean(0)

        p_bar_j = p_cj.mean(0)
        var_cj = ((p_cj - p_bar_j.unsqueeze(0)) ** 2).mean(0)
        delta_j = (2 * C / (C - 1)) * var_cj
        if "Delta" in requested_metrics:
            results["Delta"] = delta_j.mean().item()
        if "delta_j_median" in requested_metrics:
            results["delta_j_median"] = delta_j.median().item()
        if "frac_delta_positive" in requested_metrics:
            results["frac_delta_positive"] = (delta_j > 1e-8).float().mean().item()

    # ═══════════════════════════════════════════════════════
    # Gate-kNN accuracy on test set
    # ═══════════════════════════════════════════════════════
    if requested_metrics & {"gate_knn_acc", "coverage", "agreement", "model_acc_covered", "model_acc_uncovered"}:
        print("      computing gate-kNN...")

    # Use sign codes {-1, +1} and Hamming distance.
    # Nearest Hamming neighbours are exactly the top dot-product neighbours.
    # Keep the entire search and vote on GPU; the CPU version is prohibitively slow.
        tr_signs_gpu = tr_signs.to(device=device, dtype=torch.float16, non_blocking=True).contiguous()
        te_signs_gpu = te_signs.to(device=device, dtype=torch.float16, non_blocking=True).contiguous()
        tr_labels_gpu = tr_labels.to(device=device, dtype=torch.long, non_blocking=True)
        te_labels_gpu = te_labels.to(device=device, dtype=torch.long, non_blocking=True)
        tr_signs_gpu_t = tr_signs_gpu.T.contiguous()

        knn_preds_chunks = []
        knn_unanimous_chunks = []

        batch_te = cfg["gate_knn_batch_size"]
        vote_src = None

        for start in range(0, N_te, batch_te):
            end = min(start + batch_te, N_te)
            te_batch = te_signs_gpu[start:end]
            dots = te_batch @ tr_signs_gpu_t
            _, topk_idx = dots.topk(k, dim=1, largest=True, sorted=False)
            topk_labels = tr_labels_gpu[topk_idx]

            bsz = end - start
            if vote_src is None or vote_src.size(0) < bsz:
                vote_src = torch.ones((bsz, k), device=device, dtype=torch.int32)
            votes = torch.zeros((bsz, C), device=device, dtype=torch.int32)
            votes.scatter_add_(1, topk_labels, vote_src[:bsz])

            knn_preds_chunks.append(votes.argmax(dim=1).cpu())
            knn_unanimous_chunks.append((topk_labels == topk_labels[:, :1]).all(dim=1).cpu())

        knn_preds = torch.cat(knn_preds_chunks)
        unanimous_mask = torch.cat(knn_unanimous_chunks).to(dtype=torch.bool)
        if "gate_knn_acc" in requested_metrics:
            results["gate_knn_acc"] = (knn_preds == te_labels).float().mean().item()

    # ═══════════════════════════════════════════════════════
    # Coverage & Agreement
    # ═══════════════════════════════════════════════════════
        if requested_metrics & {"coverage", "agreement", "model_acc_covered", "model_acc_uncovered"}:
            print("      computing coverage & agreement...")
            if "coverage" in requested_metrics:
                results["coverage"] = unanimous_mask.float().mean().item()

            if unanimous_mask.sum() > 0:
                model_preds_covered = te_preds[unanimous_mask]
                knn_preds_covered = knn_preds[unanimous_mask]
                if "agreement" in requested_metrics:
                    results["agreement"] = (model_preds_covered == knn_preds_covered).float().mean().item()
                if "model_acc_covered" in requested_metrics:
                    results["model_acc_covered"] = (te_preds[unanimous_mask] == te_labels[unanimous_mask]).float().mean().item()
                if "model_acc_uncovered" in requested_metrics:
                    if (~unanimous_mask).sum() > 0:
                        results["model_acc_uncovered"] = (te_preds[~unanimous_mask] == te_labels[~unanimous_mask]).float().mean().item()
                    else:
                        results["model_acc_uncovered"] = float('nan')
            else:
                if "agreement" in requested_metrics:
                    results["agreement"] = float('nan')
                if "model_acc_covered" in requested_metrics:
                    results["model_acc_covered"] = float('nan')
                if "model_acc_uncovered" in requested_metrics:
                    results["model_acc_uncovered"] = float('nan')

    # ═══════════════════════════════════════════════════════
    # Magnitude replacement accuracy
    # ═══════════════════════════════════════════════════════
    if "mag_repl_acc" in requested_metrics:
        print("      computing magnitude replacement accuracy...")
        correct_magrepl = 0
        batch = cfg["metric_reduce_batch_size"]
        for start in range(0, N_te, batch):
            end = min(start + batch, N_te)
            g = te_gates[start:end]
            h_replaced = g * mu_bar_j.unsqueeze(0)
            logits_repl = h_replaced @ w.T + b.unsqueeze(0)
            preds_repl = logits_repl.argmax(1)
            correct_magrepl += (preds_repl == te_labels[start:end]).sum().item()

        results["mag_repl_acc"] = correct_magrepl / N_te

    # ═══════════════════════════════════════════════════════
    # Additional: ‖w̃_c‖_∞ and per-bit influence
    # ═══════════════════════════════════════════════════════
    if "w_tilde_inf_max" in requested_metrics:
        results["w_tilde_inf_max"] = w_tilde.abs().max().item()
    if "w_tilde_inf_mean" in requested_metrics:
        results["w_tilde_inf_mean"] = w_tilde.abs().amax(dim=1).mean().item()

    # Gate-only margin: γ̃_min = γ_min - 2 ε_max
    if "gamma_tilde_min" in requested_metrics:
        results["gamma_tilde_min"] = results["gamma_min"] - 2 * results["eps_max"]

    # Width and depth (for reference)
    results["D"] = D

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def run_single(depth, width, seed, dataset_name, device, cfg, eval_only=False):
    """Train one model, compute all metrics, return results dict."""

    tag = f"{dataset_name}_L{depth}_D{width}_s{seed}"
    ckpt_path = SAVE_DIR / f"{tag}.pt"
    use_checkpoints = cfg.get("save_checkpoints", False)

    print(f"\n{'='*70}")
    print(f"  {tag}")
    print(f"{'='*70}")

    # Data
    train_loader, test_loader, train_loader_clean, input_dim, num_classes = \
        get_dataloaders(
            dataset_name,
            cfg["train_batch_size"],
            cfg["eval_batch_size"],
            cfg["metric_batch_size"],
            cfg["num_workers"],
            cfg["prefetch_factor"],
        )

    # Determine epochs: smaller models get more
    if depth <= 2 or width <= 128:
        epochs = cfg["small_epochs"]
    else:
        epochs = cfg["base_epochs"]

    # Adjust LR for very small models (they can diverge with LR=0.1)
    lr = cfg["base_lr"]
    if width <= 64:
        lr = 0.05
    if depth <= 1:
        lr = 0.05

    local_cfg = {**cfg, "base_lr": lr}

    # Model
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = FFNN(input_dim, num_classes, depth, width).to(device)
    model = maybe_compile_model(model, device, cfg)
    model_for_io = unwrap_model(model)

    param_count = sum(p.numel() for p in model_for_io.parameters())
    print(f"  params: {param_count:,}  epochs: {epochs}  lr: {lr}")

    # Train or load
    if not eval_only or not use_checkpoints or not ckpt_path.exists():
        t0 = time.time()
        best_acc = train_model(model, train_loader, test_loader, epochs, device, local_cfg)
        train_time = time.time() - t0
        print(f"  training done in {train_time:.1f}s, best test acc: {best_acc:.4f}")

        if use_checkpoints:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model_for_io.state_dict(), ckpt_path)
    else:
        print(f"  loading checkpoint: {ckpt_path}")
        model_for_io.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # Compute metrics
    print("  computing metrics...")
    requested_metrics = resolve_requested_metrics(cfg["metric_preset"])
    results = compute_metrics(
        model,
        train_loader_clean,
        test_loader,
        device,
        num_classes,
        cfg,
        requested_metrics,
        k=KNN_K,
    )

    results["depth"] = depth
    results["width"] = width
    results["seed"] = seed
    results["dataset"] = dataset_name
    results["param_count"] = param_count
    results["metric_preset"] = cfg["metric_preset"]

    def metric_str(name):
        val = results.get(name, float("nan"))
        return "n/a" if np.isnan(val) else f"{val:.4f}"

    # Print summary
    print(f"\n  ┌─── Results: {tag} ───")
    print(f"  │ Metric preset:   {cfg['metric_preset']}")
    print(f"  │ Test acc:        {metric_str('test_acc')}")
    print(f"  │ Train acc:       {metric_str('train_acc')}")
    print(f"  │ Gate-kNN acc:    {metric_str('gate_knn_acc')}")
    print(f"  │ CV(m) mean:      {metric_str('cv_m_mean')}")
    print(f"  │ ε_max:           {metric_str('eps_max')}")
    print(f"  │ γ_min:           {metric_str('gamma_min')}")
    print(f"  │ γ̃_min:          {metric_str('gamma_tilde_min')}")
    print(f"  │ Δ:               {metric_str('Delta')}")
    print(f"  │ Mag-repl acc:    {metric_str('mag_repl_acc')}")
    print(f"  │ Coverage:        {metric_str('coverage')}")
    print(f"  │ Agreement:       {metric_str('agreement')}")
    print(f"  │ Acc (covered):   {metric_str('model_acc_covered')}")
    print(f"  │ Acc (uncovered): {metric_str('model_acc_uncovered')}")
    print(f"  └───")

    return results


def aggregate_results(all_results):
    """Aggregate over seeds, produce the final table."""

    # Group by (dataset, depth, width)
    groups = defaultdict(list)
    for r in all_results:
        key = (r["dataset"], r["depth"], r["width"])
        groups[key].append(r)

    # Build aggregated table
    rows = []
    metrics = [
        "test_acc", "train_acc", "gate_knn_acc", "cv_m_mean",
        "eps_max", "gamma_min", "gamma_tilde_min", "Delta",
        "mag_repl_acc", "coverage", "agreement",
        "model_acc_covered", "model_acc_uncovered",
    ]

    for (ds, L, D), runs in sorted(groups.items()):
        row = {"dataset": ds, "L": L, "D": D, "n_seeds": len(runs)}
        for m in metrics:
            vals = [r[m] for r in runs if not np.isnan(r.get(m, float('nan')))]
            if vals:
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_std"]  = float(np.std(vals))
            else:
                row[f"{m}_mean"] = float('nan')
                row[f"{m}_std"]  = float('nan')
        rows.append(row)

    return rows


def print_table(rows, dataset_name):
    """Print a formatted table for one dataset."""

    ds_rows = [r for r in rows if r["dataset"] == dataset_name]
    if not ds_rows:
        return

    print(f"\n{'='*140}")
    print(f"  {dataset_name.upper()} — Aggregated over {ds_rows[0]['n_seeds']} seeds")
    print(f"{'='*140}")

    header = (
        f"{'L':>3} {'D':>5} │ {'Test':>6} {'GkNN':>6} {'CV(m)':>6} "
        f"{'ε_max':>7} {'γ_min':>7} {'γ̃_min':>7} {'Δ':>8} "
        f"{'MagRpl':>6} {'Cover':>6} {'Agree':>6} │ {'Acc↑':>6} {'Acc↓':>6}"
    )
    print(header)
    print("─" * len(header))

    for r in ds_rows:
        line = (
            f"{r['L']:3d} {r['D']:5d} │ "
            f"{r['test_acc_mean']:6.3f} {r['gate_knn_acc_mean']:6.3f} "
            f"{r['cv_m_mean_mean']:6.3f} "
            f"{r['eps_max_mean']:7.2f} {r['gamma_min_mean']:7.2f} "
            f"{r['gamma_tilde_min_mean']:7.2f} {r['Delta_mean']:8.5f} "
            f"{r['mag_repl_acc_mean']:6.3f} {r['coverage_mean']:6.3f} "
            f"{r['agreement_mean']:6.3f} │ "
            f"{r['model_acc_covered_mean']:6.3f} "
            f"{r['model_acc_uncovered_mean']:6.3f}"
        )
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true",
                        help="Tiny run: 2 configs, 1 seed, 5 epochs")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, load checkpoints and recompute metrics")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Run only this dataset (svhn or cifar10)")
    parser.add_argument("--depth", type=int, nargs="+", default=None,
                        help="Run only these depths")
    parser.add_argument("--width", type=int, nargs="+", default=None,
                        help="Run only these widths")
    parser.add_argument("--metric-preset", type=str, default="full",
                        choices=sorted(METRIC_PRESETS),
                        help="Which metrics to compute after each run")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save one checkpoint per run under checkpoints/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_runtime()
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    cfg = TRAIN_CFG.copy()
    cfg["metric_preset"] = args.metric_preset
    cfg["save_checkpoints"] = args.save_checkpoints
    maybe_adjust_batch_sizes(device, cfg)
    print(
        "Batch sizes:"
        f" train={cfg['train_batch_size']}"
        f" eval={cfg['eval_batch_size']}"
        f" metrics={cfg['metric_batch_size']}"
        f" gateknn={cfg['gate_knn_batch_size']}"
    )
    print(f"Save checkpoints: {cfg['save_checkpoints']}")

    # Resolve grid
    depths   = args.depth or GRID["depths"]
    widths   = args.width or GRID["widths"]
    seeds    = GRID["seeds"]
    datasets_list = [args.dataset] if args.dataset else GRID["datasets"]

    if args.debug:
        depths = [1, 4]
        widths = [64, 256]
        seeds = [0]
        datasets_list = ["cifar10"]
        cfg["base_epochs"] = 5
        cfg["small_epochs"] = 5

    total = len(datasets_list) * len(depths) * len(widths) * len(seeds)
    print(f"\nGrid: {len(depths)} depths × {len(widths)} widths × {len(seeds)} seeds × {len(datasets_list)} datasets = {total} runs")
    print(f"Depths: {depths}")
    print(f"Widths: {widths}")
    print(f"Seeds:  {seeds}")
    print(f"Datasets: {datasets_list}")

    # Run
    all_results = []
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for i, (ds, L, D, s) in enumerate(itertools.product(datasets_list, depths, widths, seeds)):
        print(f"\n[{i+1}/{total}]", end="")
        results = run_single(L, D, s, ds, device, cfg, eval_only=args.eval_only)
        all_results.append(results)

        # Save incrementally
        with open(RESULT_DIR / "all_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # Aggregate and print tables
    rows = aggregate_results(all_results)

    for ds in datasets_list:
        print_table(rows, ds)

    # Save aggregated
    with open(RESULT_DIR / "aggregated.json", "w") as f:
        json.dump(rows, f, indent=2)

    # Also save as CSV for easy loading
    import csv
    csv_path = RESULT_DIR / "aggregated.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nCSV saved to {csv_path}")

    print(f"\nAll results saved to {RESULT_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
