#!/usr/bin/env python3
"""
Test the √(L/D) tightness scaling prediction.

Theory predicts: the ratio (actual logit perturbation) / (Cauchy-Schwarz bound)
should scale as √(L/D) where L = depth (hidden layers) and D = width.

This script:
1. Trains FFNN models on SVHN for all (L, D) combinations
2. Measures the median tightness ratio for each
3. Plots tightness ratio vs √(L/D)

Expected runtime on H100: ~45-60 min for 20 configurations × 50 epochs.

Usage:
    python scaling_experiment.py --device cuda --outdir scaling_results
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Setup ────────────────────────────────────────────────────────────

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD  = (0.1980, 0.2010, 0.1970)

def build_svhn(root="./data"):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)])
    return (datasets.SVHN(root=root, split="train", download=True, transform=tfm),
            datasets.SVHN(root=root, split="test",  download=True, transform=tfm))


# ── Model ────────────────────────────────────────────────────────────

class DeepMLP(nn.Module):
    def __init__(self, input_dim=3072, width=1024, depth=6, num_classes=10):
        super().__init__()
        self.width = width
        self.depth = depth
        dims = [input_dim] + [width] * depth
        self.hidden_layers = nn.ModuleList([nn.Linear(dims[i], dims[i+1]) for i in range(depth)])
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
        """Returns (logits, h_last, z_last)."""
        h = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            z = layer(h)
            h = F.relu(z)
        return self.output_layer(h), h, z


# ── Training ─────────────────────────────────────────────────────────

def train_model(model, train_loader, test_loader, device, epochs=50, lr=3e-4, wd=1e-4):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    
    best_test_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            c = t = 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    c += (model(x).argmax(1) == y).sum().item()
                    t += y.size(0)
            test_acc = c / t
            best_test_acc = max(best_test_acc, test_acc)
            print(f"    [ep {ep:02d}] test_acc={test_acc:.4f}")

    return best_test_acc


# ── Collection ───────────────────────────────────────────────────────

@torch.no_grad()
def collect(model, loader, device, max_n=None):
    model.eval()
    labels, logits, hs, gates = [], [], [], []
    n = 0
    for x, y in loader:
        if max_n and n >= max_n:
            break
        x, y = x.to(device), y.to(device)
        lo, h, z = model.forward_with_last(x)
        g = (z > 0)
        bs = y.size(0)
        if max_n and n + bs > max_n:
            k = max_n - n
            y, lo, h, g = y[:k], lo[:k], h[:k], g[:k]
            bs = k
        labels.append(y.cpu()); logits.append(lo.cpu()); hs.append(h.cpu()); gates.append(g.cpu())
        n += bs
    return {
        "labels": torch.cat(labels), "logits": torch.cat(logits),
        "h": torch.cat(hs), "gates": torch.cat(gates),
    }


# ── Tightness measurement ───────────────────────────────────────────

@torch.no_grad()
def measure_tightness(model, train_data, test_data, k=15, device="cpu", chunk=256):
    """
    For each test point, find k nearest Hamming neighbours in training set.
    Compute:
      - CS bound: W_delta * ||h* - h_i||
      - Actual perturbation: |(f_a - f_b)(x*) - (f_a - f_b)(x_i)|
    Return median tightness ratio = actual / CS.
    """
    W = model.output_layer.weight.detach().cpu()  # [C, D]
    C = W.size(0)

    # W_delta = max pairwise weight distance
    W_delta = 0.0
    for a in range(C):
        for c in range(a + 1, C):
            W_delta = max(W_delta, (W[a] - W[c]).norm().item())

    # Per-class-pair distances
    W_pair = torch.zeros(C, C)
    for a in range(C):
        for c in range(C):
            W_pair[a, c] = (W[a] - W[c]).norm().item()

    train_labels = train_data["labels"].numpy()
    train_logits = train_data["logits"]
    train_h = train_data["h"]
    test_logits = test_data["logits"]
    test_h = test_data["h"]

    N_tr = train_logits.size(0)

    # Training margins and runner-up classes
    correct_tr = train_logits[torch.arange(N_tr), train_data["labels"]]
    masked = train_logits.clone()
    masked[torch.arange(N_tr), train_data["labels"]] = -1e9
    runner_up = masked.max(dim=1)
    train_margins = (correct_tr - runner_up.values).numpy()
    train_runner_class = runner_up.indices.numpy()

    # Hamming kNN
    train_gates_f = train_data["gates"].float()
    test_gates_f = test_data["gates"].float()
    train_signs = (2 * train_gates_f - 1).to(device)
    test_signs = (2 * test_gates_f - 1).to(device)
    train_signs_T = train_signs.T.contiguous()

    N_te = test_gates_f.size(0)
    D = test_gates_f.size(1)

    all_ratios = []

    for start in range(0, N_te, chunk):
        end = min(start + chunk, N_te)
        sims = (test_signs[start:end] @ train_signs_T).float()
        topk_sim, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
        topk_idx_np = topk_idx.cpu().numpy()

        for li in range(end - start):
            gi = start + li
            nbr_idx = topk_idx_np[li]

            h_star = test_h[gi]
            logits_star = test_logits[gi]

            for j_local in range(k):
                j_global = nbr_idx[j_local]
                h_j = train_h[j_global]
                logits_j = train_logits[j_global]
                y_j = train_labels[j_global]
                c_runner = train_runner_class[j_global]

                h_diff_norm = (h_star - h_j).norm().item()

                # CS bound
                cs_bound = W_delta * h_diff_norm

                # Actual perturbation (on the relevant class pair)
                gap_j = logits_j[y_j].item() - logits_j[c_runner].item()
                gap_star = logits_star[y_j].item() - logits_star[c_runner].item()
                actual = abs(gap_star - gap_j)

                if cs_bound > 1e-8:
                    all_ratios.append(actual / cs_bound)

    ratios = np.array(all_ratios)
    return {
        "median_ratio": float(np.median(ratios)),
        "mean_ratio": float(np.mean(ratios)),
        "p25_ratio": float(np.percentile(ratios, 25)),
        "p75_ratio": float(np.percentile(ratios, 75)),
        "p05_ratio": float(np.percentile(ratios, 5)),
        "p95_ratio": float(np.percentile(ratios, 95)),
        "n_ratios": len(ratios),
        "W_delta": W_delta,
    }


# ── Magnitude replacement accuracy ──────────────────────────────────

@torch.no_grad()
def mag_replacement_acc(model, train_data, test_data, device):
    """Replace test magnitudes with training-set global mean, keep gates fixed."""
    z_train = train_data["h"]  # these are post-ReLU, so h = g * m
    # mean gated magnitude per neuron
    mu = z_train.mean(dim=0, keepdim=True)  # [1, D]

    z_test_gates = test_data["gates"].float()  # [N, D]
    # Replace: h_new = g * mu
    h_replaced = z_test_gates * mu

    # Forward through output layer only
    W = model.output_layer.weight.detach().to(device)
    b = model.output_layer.bias.detach().to(device)
    logits = h_replaced.to(device) @ W.T + b

    preds = logits.argmax(dim=1).cpu()
    return (preds == test_data["labels"]).float().mean().item()


# ── Main experiment ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=str, default="./scaling_results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--k", type=int, default=15, help="k for Hamming kNN")
    parser.add_argument("--max-train", type=int, default=15000, help="training points for analysis")
    parser.add_argument("--max-test", type=int, default=3000, help="test points for analysis")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6, 8, 12])
    parser.add_argument("--widths", type=int, nargs="+", default=[256, 512, 1024, 2048])
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Loading SVHN...")
    train_set, test_set = build_svhn(args.data_root)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    # Loaders for analysis (no shuffle, for reproducible collection)
    train_analysis_loader = DataLoader(train_set, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)
    test_analysis_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    configs = list(product(args.depths, args.widths))
    print(f"\n{'='*70}")
    print(f"Running {len(configs)} configurations: L x D = {args.depths} x {args.widths}")
    print(f"{'='*70}\n")

    results = []

    for idx, (L, D) in enumerate(configs):
        sqrt_LD = (L / D) ** 0.5
        print(f"\n[{idx+1}/{len(configs)}] L={L}, D={D}, sqrt(L/D)={sqrt_LD:.4f}")
        print("-" * 50)

        set_seed(args.seed + idx * 1000)

        model = DeepMLP(width=D, depth=L)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {total_params:,}")

        t0 = time.time()
        test_acc = train_model(model, train_loader, test_loader, device, epochs=args.epochs, lr=args.lr, wd=args.wd)
        train_time = time.time() - t0
        print(f"  Training time: {train_time:.1f}s, test_acc={test_acc:.4f}")

        # Skip analysis if model didn't learn (acc < 15%)
        if test_acc < 0.15:
            print(f"  SKIPPING analysis (test_acc too low)")
            results.append({
                "L": L, "D": D, "sqrt_LD": sqrt_LD,
                "test_acc": test_acc, "skipped": True,
            })
            continue

        # Collect representations
        print(f"  Collecting representations...")
        train_data = collect(model, train_analysis_loader, device, max_n=args.max_train)
        test_data = collect(model, test_analysis_loader, device, max_n=args.max_test)

        # Measure tightness
        print(f"  Measuring tightness ratio...")
        t1 = time.time()
        tight = measure_tightness(model, train_data, test_data, k=args.k, device=device)
        tight_time = time.time() - t1
        print(f"  Tightness: median={tight['median_ratio']:.4f}, mean={tight['mean_ratio']:.4f} ({tight_time:.1f}s)")

        # Magnitude replacement
        print(f"  Magnitude replacement...")
        mag_acc = mag_replacement_acc(model, train_data, test_data, device)
        mag_drop = test_acc - mag_acc
        print(f"  Mag-replaced acc={mag_acc:.4f} (drop={mag_drop:.4f})")

        entry = {
            "L": L, "D": D, "sqrt_LD": sqrt_LD,
            "test_acc": test_acc,
            "mag_replaced_acc": mag_acc,
            "mag_drop": mag_drop,
            "median_ratio": tight["median_ratio"],
            "mean_ratio": tight["mean_ratio"],
            "p25_ratio": tight["p25_ratio"],
            "p75_ratio": tight["p75_ratio"],
            "p05_ratio": tight["p05_ratio"],
            "p95_ratio": tight["p95_ratio"],
            "W_delta": tight["W_delta"],
            "train_time": train_time,
            "total_params": total_params,
            "skipped": False,
        }
        results.append(entry)

        # Save intermediate results
        with open(outdir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"  >>> sqrt(L/D)={sqrt_LD:.4f}, median_ratio={tight['median_ratio']:.4f}")

    # ── Final plots ──────────────────────────────────────────────────

    print("\n" + "=" * 70)
    print("Generating plots...")
    print("=" * 70)

    valid = [r for r in results if not r.get("skipped", False)]

    if len(valid) < 2:
        print("Not enough valid results for plots.")
        return

    sqrt_LDs = np.array([r["sqrt_LD"] for r in valid])
    medians = np.array([r["median_ratio"] for r in valid])
    means = np.array([r["mean_ratio"] for r in valid])
    p25s = np.array([r["p25_ratio"] for r in valid])
    p75s = np.array([r["p75_ratio"] for r in valid])
    test_accs = np.array([r["test_acc"] for r in valid])
    mag_drops = np.array([r["mag_drop"] for r in valid])
    depths = np.array([r["L"] for r in valid])
    widths = np.array([r["D"] for r in valid])

    # ── Plot 1: THE plot — tightness ratio vs √(L/D) ────────────────

    fig, ax = plt.subplots(figsize=(8, 6))

    # Color by width
    unique_widths = sorted(set(widths))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(unique_widths)))
    width_colors = {w: c for w, c in zip(unique_widths, colors)}

    for r in valid:
        c = width_colors[r["D"]]
        ax.errorbar(r["sqrt_LD"], r["median_ratio"],
                    yerr=[[r["median_ratio"] - r["p25_ratio"]], [r["p75_ratio"] - r["median_ratio"]]],
                    fmt='o', color=c, markersize=8, capsize=3, capthick=1.5, linewidth=1.5)

    # Fit a line through origin: ratio = a * sqrt(L/D)
    # Using least squares: a = sum(x*y) / sum(x^2)
    a_fit = np.sum(sqrt_LDs * medians) / np.sum(sqrt_LDs ** 2)
    x_line = np.linspace(0, sqrt_LDs.max() * 1.1, 100)
    ax.plot(x_line, a_fit * x_line, 'k--', linewidth=1.5, label=f'fit: ratio = {a_fit:.3f} √(L/D)')

    # Also plot y = √(L/D) for reference
    ax.plot(x_line, x_line, ':', color='gray', linewidth=1, alpha=0.5, label='ratio = √(L/D)')

    # Legend entries for widths
    for w in unique_widths:
        ax.scatter([], [], color=width_colors[w], s=60, label=f'D={w}')

    ax.set_xlabel('√(L/D)', fontsize=13)
    ax.set_ylabel('Median tightness ratio (actual / CS bound)', fontsize=13)
    ax.set_title('Tightness ratio vs √(L/D): testing the depth-width scaling', fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "tightness_vs_sqrtLD.png", dpi=200)
    plt.close(fig)

    # ── Plot 2: Tightness ratio vs √(L/D), separate panels by width ─

    fig, axes = plt.subplots(1, len(unique_widths), figsize=(5 * len(unique_widths), 5), sharey=True)
    if len(unique_widths) == 1:
        axes = [axes]

    for ax, w in zip(axes, unique_widths):
        subset = [r for r in valid if r["D"] == w]
        xs = [r["sqrt_LD"] for r in subset]
        ys = [r["median_ratio"] for r in subset]
        ls = [r["L"] for r in subset]

        ax.plot(xs, ys, 'o-', markersize=8, linewidth=2, color=width_colors[w])
        for x, y, l in zip(xs, ys, ls):
            ax.annotate(f'L={l}', (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)

        # Reference line
        xr = np.linspace(0, max(xs) * 1.2, 50)
        ax.plot(xr, a_fit * xr, 'k--', linewidth=1, alpha=0.5)
        ax.set_xlabel('√(L/D)')
        ax.set_title(f'D = {w}')
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel('Median tightness ratio')
    fig.suptitle('Tightness scaling by width', fontsize=14)
    fig.tight_layout()
    fig.savefig(outdir / "tightness_by_width.png", dpi=200)
    plt.close(fig)

    # ── Plot 3: Magnitude drop vs √(L/D) ────────────────────────────

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in valid:
        c = width_colors[r["D"]]
        ax.scatter(r["sqrt_LD"], r["mag_drop"], color=c, s=60, zorder=5)
        ax.annotate(f'L={r["L"]}', (r["sqrt_LD"], r["mag_drop"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)

    for w in unique_widths:
        ax.scatter([], [], color=width_colors[w], s=60, label=f'D={w}')

    ax.axhline(0, color='gray', linestyle=':', linewidth=1)
    ax.set_xlabel('√(L/D)')
    ax.set_ylabel('Accuracy drop from magnitude replacement')
    ax.set_title('Magnitude replacement cost vs √(L/D)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "mag_drop_vs_sqrtLD.png", dpi=200)
    plt.close(fig)

    # ── Plot 4: Test accuracy landscape ──────────────────────────────

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in valid:
        c = width_colors[r["D"]]
        ax.scatter(r["L"], r["test_acc"], color=c, s=80, zorder=5)

    for w in unique_widths:
        subset = sorted([r for r in valid if r["D"] == w], key=lambda r: r["L"])
        if len(subset) > 1:
            ax.plot([r["L"] for r in subset], [r["test_acc"] for r in subset],
                    '-', color=width_colors[w], alpha=0.5)
        ax.scatter([], [], color=width_colors[w], s=60, label=f'D={w}')

    ax.set_xlabel('Depth L')
    ax.set_ylabel('Test accuracy')
    ax.set_title('Test accuracy across configurations')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "test_accuracy_landscape.png", dpi=200)
    plt.close(fig)

    # ── Plot 5: Summary table as figure ──────────────────────────────

    fig, ax = plt.subplots(figsize=(14, max(4, 0.4 * len(valid) + 1.5)))
    ax.axis('off')

    headers = ['L', 'D', '√(L/D)', 'Test acc', 'Mag-repl acc', 'Drop',
               'Median ratio', 'Predicted', 'Ratio/Pred']
    rows = []
    for r in valid:
        pred = a_fit * r["sqrt_LD"]
        ratio_pred = r["median_ratio"] / pred if pred > 0.001 else float('nan')
        rows.append([
            str(r["L"]), str(r["D"]), f'{r["sqrt_LD"]:.4f}',
            f'{r["test_acc"]:.3f}', f'{r["mag_replaced_acc"]:.3f}', f'{r["mag_drop"]:.3f}',
            f'{r["median_ratio"]:.4f}', f'{pred:.4f}', f'{ratio_pred:.2f}'
        ])

    table = ax.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    # Header styling
    for j in range(len(headers)):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')

    fig.suptitle(f'Scaling experiment: fit ratio = {a_fit:.4f} × √(L/D)', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(outdir / "summary_table.png", dpi=200, bbox_inches='tight')
    plt.close(fig)

    # ── Print summary ────────────────────────────────────────────────

    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"Linear fit: tightness ratio = {a_fit:.4f} × √(L/D)")
    print(f"  (if prediction is ratio = √(L/D), the proportionality constant is {a_fit:.4f})")
    print()

    # Correlation
    corr = np.corrcoef(sqrt_LDs, medians)[0, 1]
    print(f"Pearson correlation (√(L/D), median_ratio): {corr:.4f}")

    # R² of fit through origin
    ss_res = np.sum((medians - a_fit * sqrt_LDs) ** 2)
    ss_tot = np.sum((medians - medians.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    print(f"R² (fit through origin): {r2:.4f}")
    print()

    print(f"{'L':>4} {'D':>6} {'√(L/D)':>8} {'Test':>7} {'MagRepl':>8} {'Drop':>7} {'Ratio':>8} {'Pred':>8}")
    print("-" * 70)
    for r in valid:
        pred = a_fit * r["sqrt_LD"]
        print(f'{r["L"]:4d} {r["D"]:6d} {r["sqrt_LD"]:8.4f} {r["test_acc"]:7.3f} '
              f'{r["mag_replaced_acc"]:8.3f} {r["mag_drop"]:7.3f} {r["median_ratio"]:8.4f} {pred:8.4f}')

    print(f"\nAll results saved to {outdir.resolve()}")


if __name__ == "__main__":
    main()