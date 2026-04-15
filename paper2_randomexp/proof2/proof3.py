#!/usr/bin/env python3
"""
Refined Theorem 22 verification: actual perturbations vs Cauchy-Schwarz bound.

The first experiment showed (U3) never holds because W_Δ·‖h*-h_i‖ >> γ_i.
But this is a Cauchy-Schwarz upper bound. The ACTUAL logit perturbation is:
    |(w_a - w_b)^T (h* - h_i)|
which can be much smaller if the weight and representation differences aren't aligned.

This script computes:
1. The ACTUAL logit-gap perturbation for each test point relative to its neighbours
2. The Cauchy-Schwarz upper bound (what Theorem 22 uses)
3. The tightness ratio: actual / bound
4. A refined (U3): using actual perturbation < neighbour margin γ_i

Usage:
    python verify_theorem22_tight.py --model-path runs/svhn_relu/trained_model.pt --device cuda
    python verify_theorem22_tight.py --train-fresh --device cuda
"""

from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD  = (0.1980, 0.2010, 0.1970)

def build_svhn(root="./data"):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)])
    return (datasets.SVHN(root=root, split="train", download=True, transform=tfm),
            datasets.SVHN(root=root, split="test",  download=True, transform=tfm))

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
        h = x.view(x.size(0), -1)
        for i, layer in enumerate(self.hidden_layers):
            z = layer(h)
            h = self.activation(z)
        return self.output_layer(h), h, z

def train_model(model, train_loader, test_loader, device, epochs=25, lr=3e-4, wd=1e-4):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for ep in range(1, epochs+1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward(); opt.step()
        model.eval()
        c = t = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                c += (model(x).argmax(1)==y).sum().item(); t += y.size(0)
        print(f"  [ep {ep:02d}] test_acc={c/t:.4f}")


@torch.no_grad()
def collect_all(model, loader, device, max_n=None):
    model.eval()
    L, Lo, H, G = [], [], [], []
    n = 0
    for x, y in loader:
        if max_n and n >= max_n: break
        x, y = x.to(device), y.to(device)
        logits, h_last, z_last = model.forward_with_last_hidden(x)
        gates = (z_last > 0).cpu()
        bs = y.size(0)
        if max_n and n + bs > max_n:
            k = max_n - n; y, logits, h_last, gates = y[:k], logits[:k], h_last[:k], gates[:k]; bs = k
        L.append(y.cpu()); Lo.append(logits.cpu()); H.append(h_last.cpu()); G.append(gates)
        n += bs
    return {"labels": torch.cat(L), "logits": torch.cat(Lo), "h": torch.cat(H), "gates": torch.cat(G)}


@torch.no_grad()
def refined_verification(model, train_data, test_data, k=15, device="cpu", chunk=256):
    W = model.output_layer.weight.detach().cpu()
    b = model.output_layer.bias.detach().cpu()
    C = W.size(0)

    W_pair_dist = torch.zeros(C, C)
    for a in range(C):
        for c in range(C):
            W_pair_dist[a, c] = (W[a] - W[c]).norm().item()
    W_delta = W_pair_dist.max().item()

    train_gates_f = train_data["gates"].float()
    test_gates_f  = test_data["gates"].float()
    train_labels = train_data["labels"].numpy()
    test_labels  = test_data["labels"].numpy()
    train_h = train_data["h"]
    test_h  = test_data["h"]
    train_logits = train_data["logits"]
    test_logits  = test_data["logits"]

    N_te = test_gates_f.size(0)
    D = test_gates_f.size(1)

    N_tr = train_logits.size(0)
    correct_logits_tr = train_logits[torch.arange(N_tr), train_data["labels"]]
    masked_tr = train_logits.clone()
    masked_tr[torch.arange(N_tr), train_data["labels"]] = -1e9
    runner_up_tr = masked_tr.max(dim=1)
    train_margins = (correct_logits_tr - runner_up_tr.values).numpy()
    train_runner_up_class = runner_up_tr.indices.numpy()

    train_signs = (2*train_gates_f - 1).to(device)
    test_signs  = (2*test_gates_f  - 1).to(device)
    train_signs_T = train_signs.T.contiguous()

    results = {
        "model_pred": test_logits.argmax(dim=1).numpy(),
        "knn_pred": np.empty(N_te, dtype=np.int64),
        "unanimous": np.zeros(N_te, dtype=bool),
        "cs_max_perturbation": np.zeros(N_te),
        "pair_max_perturbation": np.zeros(N_te),
        "actual_max_perturbation": np.zeros(N_te),
        "tightness_ratio_mean": np.zeros(N_te),
        "min_neighbour_margin": np.zeros(N_te),
        "U3_cs_holds": np.zeros(N_te, dtype=bool),
        "U3_pair_holds": np.zeros(N_te, dtype=bool),
        "U3_actual_holds": np.zeros(N_te, dtype=bool),
        "mean_hamming": np.zeros(N_te),
    }

    for start in range(0, N_te, chunk):
        end = min(start + chunk, N_te)
        batch_signs = test_signs[start:end]
        sims = (batch_signs @ train_signs_T).float()
        topk_sim, topk_idx = torch.topk(sims, k=k, dim=1, largest=True, sorted=True)
        topk_idx_np = topk_idx.cpu().numpy()
        topk_sim_np = topk_sim.cpu().numpy()

        for local_i in range(end - start):
            gi = start + local_i
            nbr_idx = topk_idx_np[local_i]
            nbr_sims = topk_sim_np[local_i]
            nbr_hamming = (D - nbr_sims) / 2.0
            results["mean_hamming"][gi] = nbr_hamming.mean()

            nbr_labels = train_labels[nbr_idx]
            results["knn_pred"][gi] = np.bincount(nbr_labels, minlength=10).argmax()
            results["unanimous"][gi] = (len(np.unique(nbr_labels)) == 1)

            h_star = test_h[gi]
            logits_star = test_logits[gi]

            cs_perts, pair_perts, actual_perts, nbr_margins, tight_ratios = [], [], [], [], []

            for j_local in range(k):
                j_global = nbr_idx[j_local]
                h_j = train_h[j_global]
                logits_j = train_logits[j_global]
                y_j = train_labels[j_global]
                margin_j = train_margins[j_global]
                nbr_margins.append(margin_j)

                h_diff = h_star - h_j
                h_diff_norm = h_diff.norm().item()

                cs_bound = W_delta * h_diff_norm
                cs_perts.append(cs_bound)

                c_runner = train_runner_up_class[j_global]
                pair_dist = W_pair_dist[y_j, c_runner].item()
                pair_bound = pair_dist * h_diff_norm
                pair_perts.append(pair_bound)

                gap_j = logits_j[y_j].item() - logits_j[c_runner].item()
                gap_star = logits_star[y_j].item() - logits_star[c_runner].item()
                actual_pert = abs(gap_star - gap_j)
                actual_perts.append(actual_pert)

                if cs_bound > 1e-8:
                    tight_ratios.append(actual_pert / cs_bound)

            results["cs_max_perturbation"][gi] = max(cs_perts)
            results["pair_max_perturbation"][gi] = max(pair_perts)
            results["actual_max_perturbation"][gi] = max(actual_perts)
            results["min_neighbour_margin"][gi] = min(nbr_margins)
            if tight_ratios:
                results["tightness_ratio_mean"][gi] = np.mean(tight_ratios)

            min_m = min(nbr_margins)
            results["U3_cs_holds"][gi] = (max(cs_perts) < min_m) if min_m > 0 else False
            results["U3_pair_holds"][gi] = (max(pair_perts) < min_m) if min_m > 0 else False
            results["U3_actual_holds"][gi] = (max(actual_perts) < min_m) if min_m > 0 else False

        if (end % 1000 == 0) or end == N_te:
            print(f"  processed {end}/{N_te} test points")

    return results, W_delta, train_margins


def analyze_and_report(results, test_labels, W_delta, train_margins):
    N = len(test_labels)
    model_pred = results["model_pred"]
    knn_pred = results["knn_pred"]
    unanimous = results["unanimous"]
    model_correct = (model_pred == test_labels)
    knn_correct = (knn_pred == test_labels)
    model_eq_knn = (model_pred == knn_pred)

    report = {}
    report["model_accuracy"] = float(model_correct.mean())
    report["knn_accuracy"] = float(knn_correct.mean())
    report["model_knn_agreement"] = float(model_eq_knn.mean())
    report["W_delta"] = float(W_delta)
    report["train_margin_min"] = float(train_margins.min())
    report["train_margin_p05"] = float(np.percentile(train_margins, 5))
    report["train_margin_median"] = float(np.median(train_margins))
    report["frac_train_positive_margin"] = float((train_margins > 0).mean())

    valid = results["cs_max_perturbation"] > 1e-8
    report["tightness_ratio_mean"] = float(results["tightness_ratio_mean"][valid].mean())
    report["tightness_ratio_median"] = float(np.median(results["tightness_ratio_mean"][valid]))
    report["tightness_ratio_p95"] = float(np.percentile(results["tightness_ratio_mean"][valid], 95))

    report["U2_frac_unanimous"] = float(unanimous.mean())
    report["U3_cs_frac"] = float(results["U3_cs_holds"].mean())
    report["U3_pair_frac"] = float(results["U3_pair_holds"].mean())
    report["U3_actual_frac"] = float(results["U3_actual_holds"].mean())

    for level, key in [("cs", "U3_cs_holds"), ("pair", "U3_pair_holds"), ("actual", "U3_actual_holds")]:
        combined = unanimous & results[key]
        report[f"U2_and_U3_{level}_frac"] = float(combined.mean())
        report[f"U2_and_U3_{level}_n"] = int(combined.sum())
        if combined.sum() > 0:
            report[f"U2_and_U3_{level}_model_eq_knn"] = float(model_eq_knn[combined].mean())
            report[f"U2_and_U3_{level}_model_acc"] = float(model_correct[combined].mean())
            report[f"U2_and_U3_{level}_violations"] = int((combined & ~model_eq_knn).sum())
        else:
            report[f"U2_and_U3_{level}_model_eq_knn"] = None
            report[f"U2_and_U3_{level}_model_acc"] = None
            report[f"U2_and_U3_{level}_violations"] = None

    if unanimous.sum() > 0:
        report["unanimous_model_eq_knn"] = float(model_eq_knn[unanimous].mean())
        report["unanimous_model_acc"] = float(model_correct[unanimous].mean())
        report["unanimous_knn_acc"] = float(knn_correct[unanimous].mean())

    nu = ~unanimous
    if nu.sum() > 0:
        report["non_unanimous_model_acc"] = float(model_correct[nu].mean())
        report["non_unanimous_knn_acc"] = float(knn_correct[nu].mean())

    wrong = ~model_correct
    if wrong.sum() > 0:
        report["misclass_U2_fails"] = float((~unanimous[wrong]).mean())
        report["misclass_knn_also_wrong"] = float((~knn_correct[wrong]).mean())

    return report


def plot_tightness_histogram(results, outpath):
    ratios = results["tightness_ratio_mean"]
    ratios = ratios[ratios > 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(ratios, bins=80, edgecolor='none', alpha=0.8, color='#4C72B0')
    ax.axvline(np.median(ratios), color='red', linestyle='--', label=f'median={np.median(ratios):.3f}')
    ax.set_xlabel('actual perturbation / Cauchy-Schwarz bound')
    ax.set_ylabel('count')
    ax.set_title('Tightness of Theorem 22 bound (lower = more conservative)')
    ax.legend()
    ax.set_xlim(0, min(1.0, np.percentile(ratios, 99.5)))
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_actual_vs_margin(results, outpath):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    unanimous = results["unanimous"]

    for ax, key, title in zip(axes,
        ["cs_max_perturbation", "pair_max_perturbation", "actual_max_perturbation"],
        ["Cauchy-Schwarz bound\n(W_Δ·‖h*−h_i‖)",
         "Per-class-pair bound\n(‖w_a−w_b‖·‖h*−h_i‖)",
         "ACTUAL perturbation\n(|(f_a−f_b)(x*)−(f_a−f_b)(x_i)|)"]):

        x = results["min_neighbour_margin"]
        y = results[key]

        ax.scatter(x[unanimous], y[unanimous], alpha=0.12, s=6, c='tab:blue', label='unanimous', rasterized=True)
        ax.scatter(x[~unanimous], y[~unanimous], alpha=0.12, s=6, c='tab:red', label='non-unan.', rasterized=True)

        lim = max(np.percentile(x[x>0], 99), np.percentile(y, 99)) * 1.05
        ax.plot([0, lim], [0, lim], 'k--', linewidth=1, label='perturbation = margin')
        ax.set_xlabel('min neighbour margin γ_i')
        ax.set_ylabel('perturbation')
        ax.set_title(title)
        ax.legend(markerscale=4, fontsize=8)
        ax.set_xlim(-2, lim)
        ax.set_ylim(-2, lim)

    fig.suptitle('Three versions of (U3): points below diagonal satisfy the condition', fontsize=13)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_condition_bars(report, outpath):
    labels = ['U2\n(unanimous)', 'U3 CS bound\n(Thm 22)', 'U3 per-pair\n(tighter)',
              'U3 actual\n(tightest)', 'U2∧U3 CS', 'U2∧U3 pair', 'U2∧U3 actual']
    vals = [report['U2_frac_unanimous'], report['U3_cs_frac'], report['U3_pair_frac'],
            report['U3_actual_frac'], report['U2_and_U3_cs_frac'],
            report['U2_and_U3_pair_frac'], report['U2_and_U3_actual_frac']]
    colors = ['#4C72B0'] + ['#DD8452']*3 + ['#55A868']*3

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.7)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('fraction of test points')
    ax.set_title('Condition satisfaction: from loosest (CS) to tightest (actual perturbation)')
    ax.set_ylim(0, 1.05)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02, f'{v:.3f}', ha='center', fontsize=9)
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def plot_accuracy_by_condition(report, outpath):
    groups = ['All', 'Unanimous\n(U2)', 'Non-unan.']
    model_vals = [report['model_accuracy'], report.get('unanimous_model_acc',0), report.get('non_unanimous_model_acc',0)]
    knn_vals = [report['knn_accuracy'], report.get('unanimous_knn_acc',0), report.get('non_unanimous_knn_acc',0)]
    agree_vals = [report['model_knn_agreement'], report.get('unanimous_model_eq_knn',0), float('nan')]

    for level in ['actual', 'pair', 'cs']:
        n = report.get(f'U2_and_U3_{level}_n', 0)
        if n and n > 0:
            groups.append(f'U2∧U3\n({level}, n={n})')
            model_vals.append(report[f'U2_and_U3_{level}_model_acc'])
            knn_vals.append(report[f'U2_and_U3_{level}_model_acc'])
            agree_vals.append(report[f'U2_and_U3_{level}_model_eq_knn'])

    x = np.arange(len(groups)); w = 0.25
    fig, ax = plt.subplots(figsize=(max(10, 3*len(groups)), 5))
    ax.bar(x-w, model_vals, w, label='Model acc', color='#4C72B0')
    ax.bar(x, knn_vals, w, label='kNN acc', color='#55A868')
    ax.bar(x+w, agree_vals, w, label='Model=kNN', color='#C44E52')
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel('fraction'); ax.set_ylim(0, 1.08)
    ax.set_title('Accuracy conditioned on theorem assumptions')
    ax.legend()
    fig.tight_layout(); fig.savefig(outpath, dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--train-fresh", action="store_true")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--outdir", type=str, default="./theorem22_refined")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--max-train", type=int, default=20000)
    parser.add_argument("--max-test", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--activation", type=str, default="relu")
    args = parser.parse_args()

    set_seed(args.seed)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Loading SVHN...")
    train_set, test_set = build_svhn(args.data_root)
    model = DeepMLP(width=args.width, depth=args.depth, activation=args.activation)

    if args.model_path and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        ckpt = torch.load(args.model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
    elif args.train_fresh:
        print("Training fresh model...")
        trl = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
        tel = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
        train_model(model, trl, tel, device, epochs=args.epochs)
    else:
        print("ERROR: provide --model-path or --train-fresh"); return

    model.to(device); model.eval()

    print("Collecting representations...")
    trl = DataLoader(train_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    tel = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    train_data = collect_all(model, trl, device, max_n=args.max_train)
    test_data = collect_all(model, tel, device, max_n=args.max_test)
    print(f"  Train: {train_data['labels'].size(0)}, Test: {test_data['labels'].size(0)}")

    print("\n=== Running refined verification ===")
    results, W_delta, train_margins = refined_verification(model, train_data, test_data, k=args.k, device=device)

    print("\n=== Analysis ===")
    report = analyze_and_report(results, test_data["labels"].numpy(), W_delta, train_margins)

    print(f"\n  Model accuracy:              {report['model_accuracy']:.4f}")
    print(f"  Gate-kNN accuracy:           {report['knn_accuracy']:.4f}")
    print(f"  Model=kNN agreement:         {report['model_knn_agreement']:.4f}")
    print(f"\n  W_delta = {report['W_delta']:.4f}")
    print(f"  Train margin: min={report['train_margin_min']:.2f}, p05={report['train_margin_p05']:.2f}, med={report['train_margin_median']:.2f}")
    print(f"  Tightness (actual/CS): mean={report['tightness_ratio_mean']:.4f}, median={report['tightness_ratio_median']:.4f}")
    print(f"\n  U2 (unanimous):              {report['U2_frac_unanimous']:.4f}")
    print(f"  U3 (CS bound):               {report['U3_cs_frac']:.4f}")
    print(f"  U3 (per-pair):               {report['U3_pair_frac']:.4f}")
    print(f"  U3 (actual):                 {report['U3_actual_frac']:.4f}")
    print(f"\n  U2 AND U3 (CS):              {report['U2_and_U3_cs_frac']:.4f}  (n={report['U2_and_U3_cs_n']})")
    print(f"  U2 AND U3 (pair):            {report['U2_and_U3_pair_frac']:.4f}  (n={report['U2_and_U3_pair_n']})")
    print(f"  U2 AND U3 (actual):          {report['U2_and_U3_actual_frac']:.4f}  (n={report['U2_and_U3_actual_n']})")

    for level in ['actual', 'pair', 'cs']:
        n = report.get(f'U2_and_U3_{level}_n', 0)
        if n and n > 0:
            print(f"\n  Where U2 AND U3({level}) hold (n={n}):")
            print(f"    Model=kNN:  {report[f'U2_and_U3_{level}_model_eq_knn']:.4f}")
            print(f"    Model acc:  {report[f'U2_and_U3_{level}_model_acc']:.4f}")
            print(f"    Violations: {report[f'U2_and_U3_{level}_violations']}")

    if report.get('unanimous_model_eq_knn') is not None:
        print(f"\n  Unanimous only (U2, no U3):")
        print(f"    Model=kNN: {report['unanimous_model_eq_knn']:.4f}")
        print(f"    Model acc: {report['unanimous_model_acc']:.4f}")
        print(f"    kNN acc:   {report['unanimous_knn_acc']:.4f}")

    if report.get('misclass_U2_fails') is not None:
        print(f"\n  Failure decomposition:")
        print(f"    U2 fails:      {report['misclass_U2_fails']:.4f}")
        print(f"    kNN also wrong:{report['misclass_knn_also_wrong']:.4f}")

    print("\nSaving plots...")
    plot_tightness_histogram(results, outdir / "tightness_histogram.png")
    plot_actual_vs_margin(results, outdir / "perturbation_vs_margin_3panel.png")
    plot_condition_bars(report, outdir / "condition_bars.png")
    plot_accuracy_by_condition(report, outdir / "accuracy_by_condition.png")

    with open(outdir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone. Results in {outdir.resolve()}")

if __name__ == "__main__":
    main()