#!/usr/bin/env python3
"""
Pointwise verification of Theorem 22 (MAP = gate-kNN) from v6.

Given a trained 6-layer MLP on SVHN, this script:

1. Measures (U1) directly:
   - W_delta = max_{a!=b} ||w_a - w_b||  (output layer weight separation)
   - Per-training-point margins gamma_i = f_{y_i}(x_i) - max_{c!=y_i} f_c(x_i)
   - gamma_0 = min_i gamma_i  (or percentiles)

2. For each test point x*, checks (U2) and (U3):
   - Finds k nearest Hamming neighbours in training gate codes
   - (U2): Are all k neighbours unanimous in label?
   - (U3): For each neighbour i, is W_delta * ||h* - h_i|| < gamma_0?

3. Verifies the theorem's prediction:
   - Where (U1)+(U2)+(U3) all hold: does model prediction == gate-kNN prediction?
   - Theorem 22 says this should be 100%.

4. Decomposes failures:
   - For each test point, reports which condition fails.

Usage:
    python verify_theorem22.py --model-path runs/svhn_relu/trained_model.pt --device cuda
    
    # Or train fresh if no model available:
    python verify_theorem22.py --train-fresh --device cuda
"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ── reproducibility ──────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ── dataset ──────────────────────────────────────────────────────────
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD  = (0.1980, 0.2010, 0.1970)

def build_svhn(root="./data"):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)])
    tr = datasets.SVHN(root=root, split="train", download=True, transform=tfm)
    te = datasets.SVHN(root=root, split="test",  download=True, transform=tfm)
    return tr, te

# ── model (same as your experiment) ──────────────────────────────────
class DeepMLP(nn.Module):
    def __init__(self, input_dim=3072, width=1024, depth=6, num_classes=10, activation="relu"):
        super().__init__()
        self.width = width; self.depth = depth; self.num_classes = num_classes
        self.activation_name = activation.lower()
        act_map = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        self.activation = act_map[self.activation_name]()
        dims = [input_dim] + [width]*depth
        self.hidden_layers = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i in range(depth)])
        self.output_layer = nn.Linear(width, num_classes)

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            h = self.activation(layer(h))
        return self.output_layer(h)

    def forward_with_last_hidden(self, x):
        """Returns (logits, h_last, z_last) where z_last = pre-activation, h_last = activation(z_last)."""
        h = x.view(x.size(0), -1)
        for i, layer in enumerate(self.hidden_layers):
            z = layer(h)
            h = self.activation(z)
            if i == self.depth - 1:
                z_last = z
                h_last = h
        logits = self.output_layer(h_last)
        return logits, h_last, z_last

def train_model(model, train_loader, test_loader, device, epochs=25, lr=3e-4, wd=1e-4):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for ep in range(1, epochs+1):
        model.train()
        correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward(); opt.step()
            correct += (model(x).argmax(1) == y).sum().item()  # approximate
            total += y.size(0)
        model.eval()
        te_correct = te_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                te_correct += (model(x).argmax(1) == y).sum().item()
                te_total += y.size(0)
        print(f"  [ep {ep:02d}] train_acc≈{correct/total:.3f}  test_acc={te_correct/te_total:.4f}")


# ── collection ───────────────────────────────────────────────────────
@torch.no_grad()
def collect_all(model, loader, device, max_n=None):
    """Collect labels, logits, last-layer h and gate codes for a dataset."""
    model.eval()
    all_labels, all_logits, all_h, all_gates = [], [], [], []
    n = 0
    for x, y in loader:
        if max_n and n >= max_n: break
        x, y = x.to(device), y.to(device)
        logits, h_last, z_last = model.forward_with_last_hidden(x)
        gates = (z_last > 0).cpu()  # {0,1}^D
        bs = y.size(0)
        if max_n and n + bs > max_n:
            keep = max_n - n
            y, logits, h_last, gates = y[:keep], logits[:keep], h_last[:keep], gates[:keep]
            bs = keep
        all_labels.append(y.cpu())
        all_logits.append(logits.cpu())
        all_h.append(h_last.cpu())
        all_gates.append(gates)
        n += bs
    return {
        "labels": torch.cat(all_labels),
        "logits": torch.cat(all_logits),
        "h":      torch.cat(all_h),
        "gates":  torch.cat(all_gates),  # bool [N, D]
    }


# ── Theorem 22 verification ─────────────────────────────────────────

def measure_U1(model, train_data):
    """
    (U1) = MAP quality:
      W_delta = max_{a!=b} ||w_a - w_b||
      gamma_i = f_{y_i}(x_i) - max_{c!=y_i} f_c(x_i)  for each training point
    """
    W = model.output_layer.weight.detach().cpu()  # [C, D]
    b = model.output_layer.bias.detach().cpu()     # [C]
    C = W.size(0)

    # Pairwise weight distances
    max_W_delta = 0.0
    for a in range(C):
        for c in range(a+1, C):
            d = (W[a] - W[c]).norm().item()
            if d > max_W_delta:
                max_W_delta = d

    # Per-point margins on training set
    logits = train_data["logits"]  # [N, C]
    labels = train_data["labels"]  # [N]
    N = logits.size(0)

    correct_logits = logits[torch.arange(N), labels]  # [N]
    # Mask out correct class to find runner-up
    masked = logits.clone()
    masked[torch.arange(N), labels] = -1e9
    runner_up = masked.max(dim=1).values  # [N]
    margins = correct_logits - runner_up  # [N]

    return {
        "W_delta": max_W_delta,
        "W_F_norm": W.norm().item(),
        "margins": margins.numpy(),
        "gamma_0_min": margins.min().item(),
        "gamma_0_p01": np.percentile(margins.numpy(), 1),
        "gamma_0_p05": np.percentile(margins.numpy(), 5),
        "gamma_0_p10": np.percentile(margins.numpy(), 10),
        "gamma_0_median": np.median(margins.numpy()),
        "frac_positive_margin": (margins > 0).float().mean().item(),
    }


def verify_U2_U3(model, train_data, test_data, u1_info, k=15, device="cpu", chunk=512):
    """
    For each test point:
      (U2) check if k nearest Hamming neighbours are unanimous
      (U3) check if W_delta * ||h* - h_i|| < gamma_0 for each neighbour
    Also check: does model prediction == gate-kNN prediction?
    """
    W_delta = u1_info["W_delta"]
    gamma_0 = u1_info["gamma_0_min"]  # strictest version
    gamma_0_p05 = u1_info["gamma_0_p05"]

    train_gates_f = train_data["gates"].float()  # [N_tr, D]
    test_gates_f  = test_data["gates"].float()    # [N_te, D]
    train_labels  = train_data["labels"].numpy()
    test_labels   = test_data["labels"].numpy()
    train_h       = train_data["h"]                # [N_tr, D]
    test_h        = test_data["h"]                 # [N_te, D]
    test_logits   = test_data["logits"]

    N_te = test_gates_f.size(0)
    D = test_gates_f.size(1)

    # Convert to ±1 for dot-product Hamming
    train_signs = (2*train_gates_f - 1).to(device)  # [N_tr, D]
    test_signs  = (2*test_gates_f  - 1).to(device)  # [N_te, D]

    # Results per test point
    results = {
        "model_pred":     np.empty(N_te, dtype=np.int64),
        "knn_pred":       np.empty(N_te, dtype=np.int64),
        "unanimous":      np.zeros(N_te, dtype=bool),     # (U2)
        "unanimous_label": np.full(N_te, -1, dtype=np.int64),
        "stability_ok":   np.zeros(N_te, dtype=bool),     # (U3) with gamma_0=min
        "stability_ok_p05": np.zeros(N_te, dtype=bool),   # (U3) with gamma_0=5th pctile
        "max_perturbation": np.zeros(N_te, dtype=np.float64),  # max W_delta*||h*-h_i||
        "min_neighbour_margin": np.zeros(N_te, dtype=np.float64),  # min gamma among neighbours
        "mean_hamming_to_neighbours": np.zeros(N_te, dtype=np.float64),
    }

    model_preds = test_logits.argmax(dim=1).numpy()
    results["model_pred"] = model_preds

    train_margins = u1_info["margins"]  # per-training-point

    # Process in chunks for memory
    train_signs_T = train_signs.T.contiguous()  # [D, N_tr]

    for start in range(0, N_te, chunk):
        end = min(start + chunk, N_te)
        batch_signs = test_signs[start:end]  # [bs, D]

        # Hamming similarity via dot product: sim = D - 2*hamming_dist
        sims = (batch_signs @ train_signs_T).float()  # [bs, N_tr]

        topk_sim, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
        topk_idx_np = topk_idx.cpu().numpy()
        topk_sim_np = topk_sim.cpu().numpy()

        for local_i in range(end - start):
            global_i = start + local_i
            nbr_idx = topk_idx_np[local_i]  # [k]
            nbr_sims = topk_sim_np[local_i]

            # Hamming distances
            nbr_hamming = (D - nbr_sims) / 2.0
            results["mean_hamming_to_neighbours"][global_i] = nbr_hamming.mean()

            # (U2) unanimity check
            nbr_labels = train_labels[nbr_idx]
            unique_labels = np.unique(nbr_labels)
            if len(unique_labels) == 1:
                results["unanimous"][global_i] = True
                results["unanimous_label"][global_i] = unique_labels[0]

            # gate-kNN prediction (majority vote)
            counts = np.bincount(nbr_labels, minlength=10)
            results["knn_pred"][global_i] = counts.argmax()

            # (U3) stability check
            h_star = test_h[global_i]  # [D]
            h_nbrs = train_h[nbr_idx]  # [k, D]
            diffs = (h_star.unsqueeze(0) - h_nbrs).norm(dim=1)  # [k]
            perturbations = W_delta * diffs.numpy()
            results["max_perturbation"][global_i] = perturbations.max()

            # Min margin among neighbours
            nbr_margins = train_margins[nbr_idx]
            results["min_neighbour_margin"][global_i] = nbr_margins.min()

            # (U3) with gamma_0 = min margin over all training
            results["stability_ok"][global_i] = (perturbations.max() < gamma_0)
            results["stability_ok_p05"][global_i] = (perturbations.max() < gamma_0_p05)

    return results


def analyze_results(u1_info, v_results, test_labels):
    """Produce the summary analysis."""
    N = len(test_labels)
    model_pred = v_results["model_pred"]
    knn_pred = v_results["knn_pred"]
    unanimous = v_results["unanimous"]
    stability_ok = v_results["stability_ok"]
    stability_ok_p05 = v_results["stability_ok_p05"]

    model_correct = (model_pred == test_labels)
    knn_correct = (knn_pred == test_labels)
    model_eq_knn = (model_pred == knn_pred)

    # All three conditions with strict gamma_0
    u1_ok = u1_info["frac_positive_margin"] == 1.0  # all training margins > 0
    all_hold_strict = unanimous & stability_ok  # U2 & U3 (U1 is global)
    all_hold_p05 = unanimous & stability_ok_p05

    report = {}

    # Basic accuracies
    report["model_accuracy"] = model_correct.mean()
    report["knn_accuracy"] = knn_correct.mean()
    report["model_knn_agreement"] = model_eq_knn.mean()

    # U1 stats
    report["U1_W_delta"] = u1_info["W_delta"]
    report["U1_W_F_norm"] = u1_info["W_F_norm"]
    report["U1_gamma_0_min"] = u1_info["gamma_0_min"]
    report["U1_gamma_0_p05"] = u1_info["gamma_0_p05"]
    report["U1_gamma_0_median"] = u1_info["gamma_0_median"]
    report["U1_frac_positive_margin"] = u1_info["frac_positive_margin"]

    # U2 stats
    report["U2_frac_unanimous"] = unanimous.mean()

    # U3 stats
    report["U3_frac_stability_strict"] = stability_ok.mean()
    report["U3_frac_stability_p05"] = stability_ok_p05.mean()

    # Combined
    report["frac_all_hold_strict"] = all_hold_strict.mean()
    report["frac_all_hold_p05"] = all_hold_p05.mean()

    # THE KEY TEST: among points where all conditions hold, does model == kNN?
    if all_hold_strict.sum() > 0:
        report["theorem_agreement_strict"] = model_eq_knn[all_hold_strict].mean()
        report["theorem_correct_strict"] = model_correct[all_hold_strict].mean()
        report["n_all_hold_strict"] = int(all_hold_strict.sum())
    else:
        report["theorem_agreement_strict"] = None
        report["n_all_hold_strict"] = 0

    if all_hold_p05.sum() > 0:
        report["theorem_agreement_p05"] = model_eq_knn[all_hold_p05].mean()
        report["theorem_correct_p05"] = model_correct[all_hold_p05].mean()
        report["n_all_hold_p05"] = int(all_hold_p05.sum())
    else:
        report["theorem_agreement_p05"] = None
        report["n_all_hold_p05"] = 0

    # Failure decomposition for misclassified test points
    model_wrong = ~model_correct
    if model_wrong.sum() > 0:
        report["misclass_frac_U2_fails"] = (~unanimous[model_wrong]).mean()
        report["misclass_frac_U3_fails"] = (~stability_ok_p05[model_wrong]).mean()
        report["misclass_frac_knn_wrong"] = (~knn_correct[model_wrong]).mean()
    else:
        report["misclass_frac_U2_fails"] = None

    # Where all hold but model != kNN (theorem violations if U1 holds globally)
    if all_hold_p05.sum() > 0:
        violations = all_hold_p05 & ~model_eq_knn
        report["theorem_violations_p05"] = int(violations.sum())
    else:
        report["theorem_violations_p05"] = None

    # Relaxed analysis: just unanimous neighbourhood, ignore stability
    if unanimous.sum() > 0:
        report["unanimous_model_knn_agree"] = model_eq_knn[unanimous].mean()
        report["unanimous_model_acc"] = model_correct[unanimous].mean()
        report["unanimous_knn_acc"] = knn_correct[unanimous].mean()

    # Non-unanimous
    non_unan = ~unanimous
    if non_unan.sum() > 0:
        report["non_unanimous_model_acc"] = model_correct[non_unan].mean()
        report["non_unanimous_knn_acc"] = knn_correct[non_unan].mean()

    return report


# ── plotting ─────────────────────────────────────────────────────────

def plot_margin_histogram(margins, outpath):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(margins, bins=100, edgecolor='none', alpha=0.8)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, label='zero margin')
    ax.axvline(np.percentile(margins, 5), color='orange', linestyle='--', linewidth=1, label='5th pctile')
    ax.set_xlabel('margin γ_i = f_{y_i} - max_{c≠y_i} f_c')
    ax.set_ylabel('count')
    ax.set_title(f'Training-point MAP margins (min={margins.min():.3f}, median={np.median(margins):.2f})')
    ax.legend()
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_perturbation_vs_margin(v_results, u1_info, outpath):
    """Scatter: max perturbation W_delta*||h*-h_i|| vs min neighbour margin."""
    fig, ax = plt.subplots(figsize=(7, 6))
    x = v_results["min_neighbour_margin"]
    y = v_results["max_perturbation"]
    unanimous = v_results["unanimous"]

    ax.scatter(x[unanimous], y[unanimous], alpha=0.15, s=8, c='tab:blue', label='unanimous nbhd')
    ax.scatter(x[~unanimous], y[~unanimous], alpha=0.15, s=8, c='tab:red', label='non-unanimous')
    
    # The stability line: perturbation < margin means (U3) holds
    lim = max(x.max(), y.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', linewidth=1, label='perturbation = margin')
    ax.set_xlabel('min neighbour training margin γ_i')
    ax.set_ylabel('max W_Δ · ‖h* − h_i‖')
    ax.set_title('(U3) stability check: points below diagonal satisfy the condition')
    ax.legend(markerscale=3)
    ax.set_xlim(left=-0.5)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_condition_breakdown(report, outpath):
    """Bar chart showing what fraction of test points satisfy each condition."""
    conditions = [
        ('U2: unanimous\nneighbourhood', report['U2_frac_unanimous']),
        ('U3: stability\n(5th pctile γ₀)', report['U3_frac_stability_p05']),
        ('U2 ∧ U3', report['frac_all_hold_p05']),
    ]
    labels = [c[0] for c in conditions]
    vals = [c[1] for c in conditions]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, vals, color=['#4C72B0', '#55A868', '#C44E52'], width=0.6)
    ax.set_ylabel('fraction of test points')
    ax.set_title('Theorem 22 condition satisfaction')
    ax.set_ylim(0, 1.05)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{v:.3f}', ha='center', fontsize=11)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_accuracy_by_condition(report, outpath):
    """Show model and kNN accuracy split by whether conditions hold."""
    groups = ['All test', 'Unanimous\nnbhd (U2)', 'Non-unanimous', 'U2∧U3 hold\n(5th pctile)']
    model_vals = [
        report['model_accuracy'],
        report.get('unanimous_model_acc', 0),
        report.get('non_unanimous_model_acc', 0),
        report.get('theorem_correct_p05', 0) or 0,
    ]
    knn_vals = [
        report['knn_accuracy'],
        report.get('unanimous_knn_acc', 0),
        report.get('non_unanimous_knn_acc', 0),
        report.get('theorem_correct_p05', 0) or 0,  # when theorem holds, model=knn
    ]
    agree_vals = [
        report['model_knn_agreement'],
        report.get('unanimous_model_knn_agree', 0),
        float('nan'),
        report.get('theorem_agreement_p05', 0) or 0,
    ]

    x = np.arange(len(groups))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, model_vals, w, label='Model accuracy', color='#4C72B0')
    ax.bar(x,     knn_vals,   w, label='Gate-kNN accuracy', color='#55A868')
    ax.bar(x + w, agree_vals, w, label='Model=kNN agreement', color='#C44E52')
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel('fraction')
    ax.set_title('Accuracy and agreement conditioned on Theorem 22 assumptions')
    ax.legend()
    ax.set_ylim(0, 1.08)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default=None, 
                        help="Path to trained_model.pt from your existing experiment")
    parser.add_argument("--train-fresh", action="store_true",
                        help="Train a fresh model instead of loading")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=str, default="./theorem22_verification")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=15, help="k for gate-kNN")
    parser.add_argument("--max-train", type=int, default=20000, 
                        help="Max training points to use (for memory)")
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--activation", type=str, default="relu")
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Loading SVHN...")
    train_set, test_set = build_svhn(args.data_root)

    # Build or load model
    model = DeepMLP(width=args.width, depth=args.depth, activation=args.activation)

    if args.model_path and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        ckpt = torch.load(args.model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    elif args.train_fresh:
        print("Training fresh model...")
        train_loader = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
        test_loader  = DataLoader(test_set,  batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
        train_model(model, train_loader, test_loader, device, epochs=args.epochs)
    else:
        print("ERROR: provide --model-path or --train-fresh")
        return

    model.to(device)
    model.eval()

    # Collect representations
    print(f"Collecting training representations (max {args.max_train})...")
    train_loader = DataLoader(train_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    train_data = collect_all(model, train_loader, device, max_n=args.max_train)
    print(f"  Got {train_data['labels'].size(0)} training points")

    print(f"Collecting test representations (max {args.max_test})...")
    test_data = collect_all(model, test_loader, device, max_n=args.max_test)
    print(f"  Got {test_data['labels'].size(0)} test points")

    # Step 1: Measure (U1)
    print("\n═══ Step 1: Measuring (U1) — MAP quality ═══")
    u1 = measure_U1(model, train_data)
    print(f"  W_delta (max ||w_a - w_b||) = {u1['W_delta']:.4f}")
    print(f"  ||W||_F                     = {u1['W_F_norm']:.4f}")
    print(f"  Fraction positive margins   = {u1['frac_positive_margin']:.4f}")
    print(f"  gamma_0 (min margin)        = {u1['gamma_0_min']:.4f}")
    print(f"  gamma_0 (5th percentile)    = {u1['gamma_0_p05']:.4f}")
    print(f"  gamma_0 (median)            = {u1['gamma_0_median']:.4f}")

    # Step 2: Verify (U2) and (U3)
    print(f"\n═══ Step 2: Checking (U2)+(U3) for {test_data['labels'].size(0)} test points ═══")
    v_results = verify_U2_U3(model, train_data, test_data, u1, k=args.k, device=device)

    # Step 3: Analyze
    print("\n═══ Step 3: Analysis ═══")
    test_labels = test_data["labels"].numpy()
    report = analyze_results(u1, v_results, test_labels)

    print(f"\n  Model test accuracy:        {report['model_accuracy']:.4f}")
    print(f"  Gate-kNN test accuracy:     {report['knn_accuracy']:.4f}")
    print(f"  Model=kNN agreement:        {report['model_knn_agreement']:.4f}")
    print()
    print(f"  (U2) Unanimous k-NN:        {report['U2_frac_unanimous']:.4f}")
    print(f"  (U3) Stability (strict):    {report['U3_frac_stability_strict']:.4f}")
    print(f"  (U3) Stability (5th pctile):{report['U3_frac_stability_p05']:.4f}")
    print(f"  All hold (strict):          {report['frac_all_hold_strict']:.4f}  ({report['n_all_hold_strict']} points)")
    print(f"  All hold (5th pctile):      {report['frac_all_hold_p05']:.4f}  ({report['n_all_hold_p05']} points)")
    print()

    if report.get('theorem_agreement_p05') is not None:
        print(f"  ★ Theorem prediction (U2∧U3, 5th pctile):")
        print(f"    Model=kNN agreement:      {report['theorem_agreement_p05']:.4f}")
        print(f"    Model accuracy:           {report['theorem_correct_p05']:.4f}")
        print(f"    Theorem violations:       {report['theorem_violations_p05']}")

    if report.get('unanimous_model_knn_agree') is not None:
        print(f"\n  Unanimous neighbourhood subset:")
        print(f"    Model=kNN agreement:      {report['unanimous_model_knn_agree']:.4f}")
        print(f"    Model accuracy:           {report['unanimous_model_acc']:.4f}")
        print(f"    kNN accuracy:             {report['unanimous_knn_acc']:.4f}")

    if report.get('non_unanimous_model_acc') is not None:
        print(f"\n  Non-unanimous neighbourhood subset:")
        print(f"    Model accuracy:           {report['non_unanimous_model_acc']:.4f}")
        print(f"    kNN accuracy:             {report['non_unanimous_knn_acc']:.4f}")

    if report.get('misclass_frac_U2_fails') is not None:
        print(f"\n  Failure decomposition (misclassified points):")
        print(f"    U2 fails (non-unanimous): {report['misclass_frac_U2_fails']:.4f}")
        print(f"    U3 fails (unstable):      {report['misclass_frac_U3_fails']:.4f}")
        print(f"    kNN also wrong:           {report['misclass_frac_knn_wrong']:.4f}")

    # Step 4: Plots
    print("\nSaving plots...")
    plot_margin_histogram(u1["margins"], outdir / "training_margins.png")
    plot_perturbation_vs_margin(v_results, u1, outdir / "perturbation_vs_margin.png")
    plot_condition_breakdown(report, outdir / "condition_breakdown.png")
    plot_accuracy_by_condition(report, outdir / "accuracy_by_condition.png")

    # Save full report
    # Convert numpy types for JSON
    json_report = {}
    for k, v in report.items():
        if isinstance(v, (np.floating, np.integer)):
            json_report[k] = float(v) if isinstance(v, np.floating) else int(v)
        elif isinstance(v, (np.bool_,)):
            json_report[k] = bool(v)
        else:
            json_report[k] = v

    with open(outdir / "theorem22_report.json", "w") as f:
        json.dump(json_report, f, indent=2)

    print(f"\nDone. Results saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()