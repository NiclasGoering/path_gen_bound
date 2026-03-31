#!/usr/bin/env python3
"""
Certification Graph: Force-Directed Representation Layout
==========================================================

Nodes = test points, colored by class.
Layout = force-directed from Hamming distances in gate-code space.
Red edges = nearest different-class neighbour (the "bridges" where
            the bound pays its cost).

Compared across models of varying quality to show how representation
quality determines the bound.

Usage:
    python certification_graph.py
"""

import os, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from scipy.spatial.distance import cdist
import networkx as nx

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.patheffects as pe

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
CLASSES = ['plane','car','bird','cat','deer',
           'dog','frog','horse','ship','truck']

# 10 class colours — strong, distinct
CC = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00',
      '#A65628', '#F781BF', '#888888', '#66C2A5', '#FC8D62']

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 8,
    'axes.titlesize': 9,
    'axes.labelsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.5,
})


# ── Model (same as before) ─────────────────────────────────────────

class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.skip  = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        pre_act = self.bn2(self.conv2(out)) + self.skip(x)
        return F.relu(pre_act), pre_act


class SmallResNet(nn.Module):
    def __init__(self, k=64):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(k)
        self.layer1 = nn.ModuleList([BasicBlock(k, k, 1),
                                     BasicBlock(k, k, 1)])
        self.layer2 = nn.ModuleList([BasicBlock(k, 2*k, 2),
                                     BasicBlock(2*k, 2*k, 1)])
        self.layer3 = nn.ModuleList([BasicBlock(2*k, 4*k, 2),
                                     BasicBlock(4*k, 4*k, 1)])
        self.layer4 = nn.ModuleList([BasicBlock(4*k, 8*k, 2),
                                     BasicBlock(8*k, 8*k, 1)])
        self.fc = nn.Linear(8*k, 10)

    def _run_layer(self, blocks, x):
        pre_acts = []
        for block in blocks:
            x, pre = block(x)
            pre_acts.append(pre)
        return x, pre_acts

    def forward(self, x, return_all=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x, pa1 = self._run_layer(self.layer1, x)
        x, pa2 = self._run_layer(self.layer2, x)
        x, pa3 = self._run_layer(self.layer3, x)
        x, pa4 = self._run_layer(self.layer4, x)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        logits = self.fc(features)
        if return_all:
            return logits, features, pa4[-1]
        return logits


def train_model(k=64, epochs=30):
    ckpt = f'cifar10_resnet_k{k}_v2.pt'
    model = SmallResNet(k=k).to(DEVICE)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        return model

    print(f"  Training k={k} for {epochs} epochs...")
    tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    ds = torchvision.datasets.CIFAR10('./data', True, download=True,
                                       transform=tf)
    dl = torch.utils.data.DataLoader(ds, 128, shuffle=True,
                                      num_workers=4, pin_memory=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    model.train()
    for ep in range(1, epochs+1):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if ep % 10 == 0:
            model.eval()
            correct = sum((model(xb.to(DEVICE)).argmax(1)==yb.to(DEVICE)).sum().item()
                          for xb, yb in dl)
            print(f"    ep {ep} acc {correct/50000:.3f}")
            model.train()
    torch.save(model.state_dict(), ckpt)
    return model


@torch.no_grad()
def extract_gates(model, dataset, max_n=None):
    dl = torch.utils.data.DataLoader(dataset, 256, shuffle=False,
                                      num_workers=4, pin_memory=True)
    model.eval().to(DEVICE)
    gate_list, pred_list = [], []
    total = 0
    for xb, _ in dl:
        logits, _, last_pre = model(xb.to(DEVICE), return_all=True)
        signs = (last_pre > 0).float()
        pooled = F.adaptive_avg_pool2d(signs, 2)
        gate = (pooled > 0.5).flatten(1).cpu().to(torch.uint8).numpy()
        gate_list.append(gate)
        pred_list.append(logits.argmax(1).cpu().numpy())
        total += xb.size(0)
        if max_n and total >= max_n:
            break
    g = np.concatenate(gate_list)
    p = np.concatenate(pred_list)
    return g[:max_n] if max_n else g, p[:max_n] if max_n else p


# ── Graph layout ────────────────────────────────────────────────────

def subsample_balanced(labels, n_per_class=50, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = []
    for c in range(10):
        pool = np.where(labels == c)[0]
        idx.append(rng.choice(pool, min(n_per_class, len(pool)),
                              replace=False))
    return np.concatenate(idx)


def compute_graph_layout(gates, labels, n_per_class=50):
    """Force-directed layout using Hamming distances as spring lengths.

    Returns:
        pos:        dict {i: (x, y)} positions
        sub_idx:    indices into the original arrays
        D:          pairwise distance matrix of subsampled points
        margins:    per-point margin (d_opp - d_same)
        nn_diff:    index of nearest different-class neighbour
    """
    sub_idx = subsample_balanced(labels, n_per_class)
    sub_gates = gates[sub_idx]
    sub_labels = labels[sub_idx]
    N = len(sub_idx)

    # Pairwise Hamming
    D = cdist(sub_gates.astype(np.float32),
              sub_gates.astype(np.float32), 'hamming')
    np.fill_diagonal(D, np.inf)

    # For each point: nearest same-class, nearest different-class
    nn_same = np.zeros(N, dtype=int)
    nn_diff = np.zeros(N, dtype=int)
    d_same = np.zeros(N)
    d_diff = np.zeros(N)

    for i in range(N):
        same_mask = sub_labels == sub_labels[i]
        diff_mask = ~same_mask
        same_mask[i] = False  # exclude self

        d_row = D[i].copy()
        d_row[~same_mask] = np.inf
        nn_same[i] = d_row.argmin()
        d_same[i] = d_row[nn_same[i]]

        d_row2 = D[i].copy()
        d_row2[~diff_mask] = np.inf
        nn_diff[i] = d_row2.argmin()
        d_diff[i] = d_row2[nn_diff[i]]

    margins = d_diff - d_same  # positive = well-separated

    # Build graph for force-directed layout
    # Use k=5 nearest neighbours as edges with Hamming distance weights
    G = nx.Graph()
    for i in range(N):
        G.add_node(i)

    k_layout = 8
    for i in range(N):
        d_row = D[i].copy()
        d_row[i] = np.inf
        knn = np.argsort(d_row)[:k_layout]
        for j in knn:
            if not G.has_edge(i, j):
                # Weight = inverse distance (close = strong attraction)
                w = 1.0 / (D[i, j] + 1e-6)
                G.add_edge(i, j, weight=w)

    # Spring layout
    print("    Running spring layout...")
    pos = nx.spring_layout(G, k=0.3, iterations=200, seed=SEED,
                           weight='weight')

    return pos, sub_idx, sub_labels, D, margins, nn_diff, d_diff


def draw_certification_graph(ax, pos, sub_labels, margins, nn_diff,
                              d_diff, title, show_legend=False):
    """Draw the certification graph on an axes.

    Nodes colored by class.
    Red edges from boundary points to nearest different-class neighbour.
    Edge opacity proportional to how SHORT the bridge is (danger level).
    """
    N = len(sub_labels)
    positions = np.array([pos[i] for i in range(N)])

    # Determine "boundary" points: those with small margin
    # (bottom 40% of margins — these are the ones near class boundaries)
    margin_threshold = np.percentile(margins, 40)
    boundary_mask = margins <= margin_threshold

    # Draw red edges for boundary points
    segments = []
    edge_dangers = []  # lower d_diff = more dangerous
    for i in range(N):
        if not boundary_mask[i]:
            continue
        j = nn_diff[i]
        segments.append([positions[i], positions[j]])
        edge_dangers.append(d_diff[i])

    if segments:
        edge_dangers = np.array(edge_dangers)
        # Normalise: low distance = high danger = high opacity
        d_min, d_max = edge_dangers.min(), edge_dangers.max()
        if d_max > d_min:
            alphas = 1.0 - (edge_dangers - d_min) / (d_max - d_min)
        else:
            alphas = np.ones_like(edge_dangers) * 0.5
        alphas = 0.08 + 0.5 * alphas  # range [0.08, 0.58]

        colors_rgba = np.zeros((len(segments), 4))
        colors_rgba[:, 0] = 0.70  # R
        colors_rgba[:, 1] = 0.15  # G
        colors_rgba[:, 2] = 0.15  # B
        colors_rgba[:, 3] = alphas

        lc = LineCollection(segments, colors=colors_rgba,
                           linewidths=0.4, zorder=1)
        ax.add_collection(lc)

    # Draw nodes
    for c in range(10):
        mask = sub_labels == c
        ax.scatter(positions[mask, 0], positions[mask, 1],
                   c=CC[c], s=12, alpha=0.85, edgecolors='white',
                   linewidths=0.15, zorder=3,
                   label=CLASSES[c] if show_legend else None,
                   rasterized=True)

    # Highlight boundary points with a subtle ring
    ax.scatter(positions[boundary_mask, 0], positions[boundary_mask, 1],
               facecolors='none', edgecolors='#B2182B', s=20,
               linewidths=0.3, alpha=0.4, zorder=2)

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=8.5, fontweight='bold', pad=6)

    if show_legend:
        ax.legend(loc='upper right', markerscale=1.5, fontsize=5.5,
                  frameon=True, framealpha=0.95, ncol=2,
                  handletextpad=0.1, columnspacing=0.5,
                  edgecolor='#DDDDDD')


# ── Main ────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    if DEVICE == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Data
    print("Loading CIFAR-10...")
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    test_ds = torchvision.datasets.CIFAR10('./data', False, download=True,
                                            transform=tf_eval)
    test_labels = np.array(test_ds.targets)

    # Models of varying quality
    models_config = [
        ('Random init',       None,   0),    # no training
        ('ResNet (k=4)',      4,      30),
        ('ResNet (k=16)',     16,     30),
        ('ResNet (k=64)',     64,     30),
    ]

    # Extract gates from each model
    model_data = []
    for name, k, epochs in models_config:
        print(f"\n--- {name} ---")
        if k is None:
            model = SmallResNet(k=64).to(DEVICE)
            model.eval()
        else:
            model = train_model(k=k, epochs=epochs)

        gates, preds = extract_gates(model, test_ds)
        acc = (preds == test_labels).mean()
        print(f"  Test acc: {acc:.3f}")
        print(f"  Gate dim: {gates.shape[1]}")

        model_data.append({
            'name': name,
            'gates': gates,
            'preds': preds,
            'acc': acc,
        })
        del model
        torch.cuda.empty_cache()

    # ── Compute graph layouts ───────────────────────────────────────
    n_pc = 50  # points per class
    graph_data = []
    for md in model_data:
        print(f"\nLayout for {md['name']}...")
        pos, sub_idx, sub_labels, D, margins, nn_diff, d_diff = \
            compute_graph_layout(md['gates'], test_labels, n_pc)
        graph_data.append({
            'pos': pos,
            'sub_idx': sub_idx,
            'sub_labels': sub_labels,
            'margins': margins,
            'nn_diff': nn_diff,
            'd_diff': d_diff,
        })

        # Stats
        purity_5 = []
        np.fill_diagonal(D, np.inf)
        nn5 = np.argsort(D, axis=1)[:, :5]
        for i in range(len(sub_labels)):
            purity_5.append((sub_labels[nn5[i]] == sub_labels[i]).mean())
        print(f"  Mean 5-NN purity: {np.mean(purity_5):.3f}")
        print(f"  Mean margin: {margins.mean():.4f}")
        print(f"  Boundary fraction (margin ≤ p40): "
              f"{(margins <= np.percentile(margins, 40)).mean():.2f}")

    # ── Figure: 1×4 panels ─────────────────────────────────────────
    print("\nDrawing figure...")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6))

    for i, (md, gd) in enumerate(zip(model_data, graph_data)):
        title = f"{md['name']}\nacc = {md['acc']:.1%}"
        draw_certification_graph(
            axes[i], gd['pos'], gd['sub_labels'],
            gd['margins'], gd['nn_diff'], gd['d_diff'],
            title=title,
            show_legend=(i == 3))

    fig.suptitle(
        'Certification graph: class islands and confusion bridges '
        'across models',
        fontsize=9.5, fontweight='bold', y=1.04)

    # Add annotation
    fig.text(0.5, -0.02,
             'Nodes = test points (colored by class).  '
             'Red edges = nearest different-class neighbour '
             '(shorter = more confused).  '
             'Red rings = boundary points with small $k$-NN margin.',
             ha='center', fontsize=6.5, color='#555555', style='italic')

    fig.tight_layout()
    fig.savefig('fig_certification_graph.pdf', bbox_inches='tight')
    fig.savefig('fig_certification_graph.png', dpi=200, bbox_inches='tight')
    print("Saved fig_certification_graph.pdf / .png")
    plt.close(fig)

    # ── Bonus: class-level bridge density matrix ────────────────────
    # For each model, compute a 10×10 matrix: entry (i,j) = fraction
    # of class-i boundary points whose nearest diff-class neighbour is class j
    print("\nComputing bridge density matrices...")
    fig2, axes2 = plt.subplots(1, 4, figsize=(7.2, 2.2))

    for idx, (md, gd) in enumerate(zip(model_data, graph_data)):
        sl = gd['sub_labels']
        nn_d = gd['nn_diff']
        margins = gd['margins']
        boundary = margins <= np.percentile(margins, 40)

        bridge_mat = np.zeros((10, 10))
        for i in range(len(sl)):
            if boundary[i]:
                bridge_mat[sl[i], sl[nn_d[i]]] += 1

        # Normalise per row
        row_sums = bridge_mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        bridge_mat = bridge_mat / row_sums

        ax = axes2[idx]
        im = ax.imshow(bridge_mat, cmap='RdBu_r', vmin=0, vmax=0.5,
                       interpolation='nearest')
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=5)
        ax.set_yticklabels(CLASSES, fontsize=5)
        ax.set_title(f"{md['name']}\nacc = {md['acc']:.1%}",
                     fontsize=7, fontweight='bold', pad=4)

        # Annotate
        for r in range(10):
            for c_idx in range(10):
                val = bridge_mat[r, c_idx]
                if val > 0.02:
                    color = 'white' if val > 0.25 else 'black'
                    ax.text(c_idx, r, f'{val:.2f}', ha='center',
                            va='center', fontsize=3.5, color=color)

    fig2.suptitle(
        'Bridge density: where boundary points connect across classes',
        fontsize=9, fontweight='bold', y=1.02)
    fig2.tight_layout()
    fig2.savefig('fig_bridge_density.pdf', bbox_inches='tight')
    fig2.savefig('fig_bridge_density.png', dpi=200, bbox_inches='tight')
    print("Saved fig_bridge_density.pdf / .png")
    plt.close(fig2)

    print("\nDone!")


if __name__ == '__main__':
    main()