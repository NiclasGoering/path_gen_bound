#!/usr/bin/env python3
"""
Novel Certification Visualisations
====================================

Three figures that exploit the per-point structure of the k-NN certificate:

  Fig 1 — Certification Map
           UMAP of gate-code Hamming distances, colored by per-point
           k-NN purity.  Shows WHERE in representation space the
           bound is tight vs loose.

  Fig 2 — Class-Confusion Geography
           (a) 10×10 inter-class distance matrix in representation space.
           (b) Same matrix for a bad model (random init).
           Shows WHICH class pairs are close → where the bound pays cost.

  Fig 3 — Anchor Analysis ("Who certifies whom")
           (a) Distribution of how many test points each training point
               certifies (anchor count).
           (b) Top anchors shown as actual images.
           (c) Anchor count vs distance-to-class-centroid.
           Shows the STRUCTURE of certification.

Trains a ResNet on CIFAR-10 (~3 min on H100) then extracts proper
pre-activation gate codes from the last residual block.

Usage:
    python certification_visualisations.py
"""

import os, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from scipy.spatial.distance import cdist
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.patheffects as pe

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
CLASSES = ['plane','car','bird','cat','deer',
           'dog','frog','horse','ship','truck']

# ── Style ───────────────────────────────────────────────────────────

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 8,
    'axes.titlesize': 9,
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.5,
})

# Blue (certified / pure) → Red (uncertain / mixed)
CMAP_CERT = LinearSegmentedColormap.from_list('cert', [
    '#B2182B', '#D6604D', '#F4A582', '#FDDBC7',
    '#F7F7F7',
    '#D1E5F0', '#92C5DE', '#4393C3', '#2166AC'
], N=256)

# For inter-class distance: blue=close, white=mid, red=far
CMAP_DIST = LinearSegmentedColormap.from_list('dist', [
    '#2166AC', '#92C5DE', '#D1E5F0', '#F7F7F7',
    '#FDDBC7', '#F4A582', '#B2182B'
], N=256)

# 10 distinct class colours
CLASS_COLORS = [
    '#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00',
    '#A65628', '#F781BF', '#999999', '#66C2A5', '#FC8D62'
]


# ── Model ───────────────────────────────────────────────────────────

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
        return F.relu(pre_act), pre_act   # return both


class SmallResNet(nn.Module):
    """ResNet for CIFAR-10 with gate-code extraction."""
    def __init__(self, k=64):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(k)

        # Build layers manually to access pre-activations
        self.layer1 = nn.ModuleList([
            BasicBlock(k, k, 1), BasicBlock(k, k, 1)])
        self.layer2 = nn.ModuleList([
            BasicBlock(k, 2*k, 2), BasicBlock(2*k, 2*k, 1)])
        self.layer3 = nn.ModuleList([
            BasicBlock(2*k, 4*k, 2), BasicBlock(4*k, 4*k, 1)])
        self.layer4 = nn.ModuleList([
            BasicBlock(4*k, 8*k, 2), BasicBlock(8*k, 8*k, 1)])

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
            # Last block pre-activation: [B, 8k, H, W]
            last_pre = pa4[-1]
            return logits, features, last_pre
        return logits


def train_cifar_resnet(epochs=30, k=64):
    ckpt = f'cifar10_resnet_k{k}_v2.pt'
    model = SmallResNet(k=k).to(DEVICE)

    if os.path.exists(ckpt):
        print(f"  Loading {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        return model

    print(f"  Training ResNet (k={k}) for {epochs} epochs...")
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
        correct = total = 0
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            correct += (model(xb).argmax(1)==yb).sum().item()
            total += yb.size(0)
        sched.step()
        if ep % 10 == 0 or ep == 1:
            print(f"    ep {ep:3d}  acc {correct/total:.3f}")

    torch.save(model.state_dict(), ckpt)
    return model


# ── Extraction ──────────────────────────────────────────────────────

@torch.no_grad()
def extract(model, dataset, max_n=None):
    """Extract continuous features, gate codes (from pre-activations),
    predictions, and logits.

    Gate codes are from the LAST residual block's pre-activation,
    majority-vote pooled spatially to [C] bits per channel.
    """
    dl = torch.utils.data.DataLoader(
        dataset, 256, shuffle=False, num_workers=4, pin_memory=True)
    model.eval().to(DEVICE)

    cont_list, gate_list, pred_list, logit_list = [], [], [], []
    total = 0
    for xb, _ in dl:
        logits, feats, last_pre = model(xb.to(DEVICE), return_all=True)
        # feats: [B, 512] continuous (post-avgpool)
        # last_pre: [B, 512, H, W] pre-activation of last block

        # Gate code: sign of pre-activation, majority-pooled 2×2
        signs = (last_pre > 0).float()  # [B, C, H, W]
        # Majority pool: avgpool then threshold at 0.5
        pooled = F.adaptive_avg_pool2d(signs, 2)  # [B, C, 2, 2]
        gate = (pooled > 0.5).flatten(1).cpu().to(torch.uint8).numpy()

        cont_list.append(feats.cpu().numpy())
        gate_list.append(gate)
        pred_list.append(logits.argmax(1).cpu().numpy())
        logit_list.append(logits.cpu().numpy())

        total += xb.size(0)
        if max_n and total >= max_n:
            break

    return {
        'continuous': np.concatenate(cont_list)[:max_n],
        'gates': np.concatenate(gate_list)[:max_n],
        'preds': np.concatenate(pred_list)[:max_n],
        'logits': np.concatenate(logit_list)[:max_n],
    }


# ── k-NN utilities ──────────────────────────────────────────────────

def hamming_distances(X):
    """Pairwise Hamming distance matrix for uint8 arrays."""
    return cdist(X.astype(np.float32), X.astype(np.float32), 'hamming')


def l2_distances(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
    X = X / norms
    return cdist(X, X, 'euclidean')


def per_point_purity(D, labels, k=5):
    """For each point, fraction of k-NN sharing its label."""
    np.fill_diagonal(D, np.inf)
    nn_idx = np.argsort(D, axis=1)[:, :k]
    nn_labels = labels[nn_idx]
    return (nn_labels == labels[:, None]).mean(axis=1)


def per_point_margin(D, labels, k=1):
    """For each point, distance to nearest same-class minus
    distance to nearest different-class.  Positive = well-separated."""
    np.fill_diagonal(D, np.inf)
    N = len(labels)
    margins = np.zeros(N)
    for i in range(N):
        same = D[i][labels == labels[i]]
        diff = D[i][labels != labels[i]]
        d_same = same.min() if len(same) > 0 else np.inf
        d_diff = diff.min() if len(diff) > 0 else 0
        margins[i] = d_diff - d_same
    return margins


def knn_predictions(D, labels, k=5):
    """k-NN predictions for each point (leave-one-out)."""
    np.fill_diagonal(D, np.inf)
    nn_idx = np.argsort(D, axis=1)[:, :k]
    nn_labels = labels[nn_idx]
    preds = np.zeros(len(labels), dtype=int)
    for i in range(len(labels)):
        counts = np.bincount(nn_labels[i], minlength=10)
        preds[i] = counts.argmax()
    return preds


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 1: Certification Map
# ═══════════════════════════════════════════════════════════════════

def fig_certification_map(feats, labels, net_preds, D,
                          save='fig1_certification_map.pdf'):
    """UMAP layout colored by per-point k-NN purity + error anatomy."""
    from umap import UMAP

    print("  Computing UMAP embedding...")
    N = len(labels)
    embedding = UMAP(
        n_neighbors=15, min_dist=0.15, metric='precomputed',
        random_state=SEED
    ).fit_transform(D[:N, :N])

    print("  Computing per-point quantities...")
    purity = per_point_purity(D, labels, k=10)
    knn_preds = knn_predictions(D, labels, k=5)

    # Error anatomy
    net_correct = (net_preds == labels)
    dec_correct = (knn_preds == labels)

    cat = np.full(N, 0)  # 0=certified, 1=lucky, 2=rescue, 3=failed
    cat[(net_correct) & (dec_correct)]  = 0  # Certified
    cat[(net_correct) & (~dec_correct)] = 1  # Lucky
    cat[(~net_correct) & (dec_correct)] = 2  # Rescue
    cat[(~net_correct) & (~dec_correct)] = 3  # Failed

    cat_names = ['Certified', 'Lucky', 'Rescue', 'Failed']
    cat_colors = ['#2166AC', '#92C5DE', '#F4A582', '#B2182B']
    cat_markers = ['o', 's', '^', 'X']

    print(f"    Certified: {(cat==0).sum()}  Lucky: {(cat==1).sum()}  "
          f"Rescue: {(cat==2).sum()}  Failed: {(cat==3).sum()}")

    # ── Figure: 1 row, 3 panels ────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))

    # Panel 1: colored by purity
    ax = axes[0]
    order = np.argsort(purity)  # plot low purity on top
    sc = ax.scatter(embedding[order, 0], embedding[order, 1],
                    c=purity[order], cmap=CMAP_CERT,
                    s=1.5, alpha=0.7, edgecolors='none',
                    vmin=0, vmax=1, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04,
                      aspect=20)
    cb.set_label('$k$-NN purity', fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.3)
    ax.set_title('Per-point certifiability', fontsize=8.5,
                 fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

    # Panel 2: colored by class with purity contours
    ax = axes[1]
    for c in range(10):
        mask = labels == c
        ax.scatter(embedding[mask, 0], embedding[mask, 1],
                   c=CLASS_COLORS[c], s=1.5, alpha=0.6,
                   label=CLASSES[c], edgecolors='none',
                   rasterized=True)
    ax.legend(loc='upper right', markerscale=4, fontsize=5.5,
              frameon=True, framealpha=0.9, ncol=2,
              handletextpad=0.1, columnspacing=0.5,
              edgecolor='#DDDDDD')
    ax.set_title('Class identity', fontsize=8.5, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

    # Panel 3: error anatomy
    ax = axes[2]
    for ci in [0, 1, 2, 3]:
        mask = cat == ci
        if mask.sum() == 0:
            continue
        ax.scatter(embedding[mask, 0], embedding[mask, 1],
                   c=cat_colors[ci], s=2.0 if ci > 0 else 1.0,
                   alpha=0.7 if ci > 0 else 0.3,
                   marker=cat_markers[ci],
                   label=f'{cat_names[ci]} ({mask.sum()})',
                   edgecolors='none', rasterized=True)
    ax.legend(loc='upper right', markerscale=3, fontsize=5.5,
              frameon=True, framealpha=0.9, edgecolor='#DDDDDD')
    ax.set_title('Error anatomy', fontsize=8.5, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

    fig.suptitle('Certification map: where in representation space '
                 'is the bound tight?',
                 fontsize=9, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save, bbox_inches='tight')
    fig.savefig(save.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print(f"  Saved {save}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 2: Class-Confusion Geography
# ═══════════════════════════════════════════════════════════════════

def fig_class_geography(D_trained, labels_test,
                        D_random, labels_test_r,
                        save='fig2_class_geography.pdf'):
    """10×10 inter-class distance matrices for trained vs random model."""

    def class_distance_matrix(D, labels):
        """Average distance between nearest different-class pairs."""
        nc = 10
        mat = np.zeros((nc, nc))
        for i in range(nc):
            idx_i = np.where(labels == i)[0]
            for j in range(nc):
                idx_j = np.where(labels == j)[0]
                # Average of min distance from each i-point to j-points
                sub = D[np.ix_(idx_i, idx_j)]
                if i == j:
                    np.fill_diagonal(sub, np.inf)
                    mat[i, j] = sub.min(axis=1).mean()
                else:
                    mat[i, j] = sub.min(axis=1).mean()
        return mat

    def class_purity_matrix(D, labels, k=10):
        """For class i, fraction of k-NN that belong to class j."""
        np.fill_diagonal(D, np.inf)
        nn_idx = np.argsort(D, axis=1)[:, :k]
        nc = 10
        mat = np.zeros((nc, nc))
        for i in range(nc):
            mask = labels == i
            nn_i = nn_idx[mask]  # [n_i, k]
            nn_labels = labels[nn_i]  # [n_i, k]
            for j in range(nc):
                mat[i, j] = (nn_labels == j).mean()
        return mat

    print("  Computing class geography...")
    conf_trained = class_purity_matrix(D_trained.copy(), labels_test, k=10)
    conf_random  = class_purity_matrix(D_random.copy(), labels_test_r, k=10)

    dist_trained = class_distance_matrix(D_trained.copy(), labels_test)
    dist_random  = class_distance_matrix(D_random.copy(), labels_test_r)

    # ── Figure: 2×2 grid ───────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.0))

    # Top row: neighbour composition (confusion geography)
    for ax, mat, title in [
        (axes[0, 0], conf_trained, 'Trained model'),
        (axes[0, 1], conf_random,  'Random init'),
    ]:
        im = ax.imshow(mat, cmap='RdBu_r', vmin=0, vmax=0.6,
                       interpolation='nearest')
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=6)
        ax.set_yticklabels(CLASSES, fontsize=6)
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=6)

        # Annotate cells
        for i in range(10):
            for j in range(10):
                val = mat[i, j]
                color = 'white' if val > 0.35 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=4.5, color=color)

    axes[0, 0].set_ylabel('True class', fontsize=8)
    fig.text(0.5, 0.505, 'Fraction of $k$-NN belonging to each class',
             ha='center', fontsize=7.5, style='italic', color='#555555')

    cb1 = fig.colorbar(im, ax=axes[0, :].tolist(), fraction=0.02,
                       pad=0.04, aspect=25)
    cb1.set_label('Neighbour fraction', fontsize=7)
    cb1.ax.tick_params(labelsize=6)

    # Bottom row: inter-class distance
    vmin = min(dist_trained.min(), dist_random.min())
    vmax = max(dist_trained[dist_trained < np.inf].max(),
               dist_random[dist_random < np.inf].max())

    for ax, mat, title in [
        (axes[1, 0], dist_trained, 'Trained model'),
        (axes[1, 1], dist_random,  'Random init'),
    ]:
        # Clip inf for display
        mat_disp = mat.copy()
        mat_disp[mat_disp == np.inf] = np.nan
        im2 = ax.imshow(mat_disp, cmap=CMAP_DIST, interpolation='nearest',
                        vmin=vmin, vmax=vmax)
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=6)
        ax.set_yticklabels(CLASSES, fontsize=6)
        ax.set_title(title, fontsize=8.5, fontweight='bold', pad=6)

        for i in range(10):
            for j in range(10):
                val = mat_disp[i, j]
                if np.isnan(val): continue
                color = 'white' if val > (vmin+vmax)/2 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                        fontsize=4.5, color=color)

    axes[1, 0].set_ylabel('Class $i$', fontsize=8)
    fig.text(0.5, 0.02,
             'Mean distance from class $i$ to nearest class $j$ point',
             ha='center', fontsize=7.5, style='italic', color='#555555')

    cb2 = fig.colorbar(im2, ax=axes[1, :].tolist(), fraction=0.02,
                       pad=0.04, aspect=25)
    cb2.set_label('Hamming distance', fontsize=7)
    cb2.ax.tick_params(labelsize=6)

    fig.suptitle('Class-confusion geography: which classes are close '
                 'in representation space?',
                 fontsize=9.5, fontweight='bold', y=1.01)
    fig.tight_layout(rect=[0, 0.04, 0.95, 0.98])
    fig.savefig(save, bbox_inches='tight')
    fig.savefig(save.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print(f"  Saved {save}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 3: Anchor Analysis
# ═══════════════════════════════════════════════════════════════════

def fig_anchor_analysis(D_train_test, train_labels, test_labels,
                        train_images_raw, k=5,
                        save='fig3_anchor_analysis.pdf'):
    """Analyse which training points certify the most test points.

    D_train_test: [N_test, N_train] distance matrix
    """
    N_test = D_train_test.shape[0]
    N_train = D_train_test.shape[1]

    print("  Computing anchor counts...")
    # For each test point, find k nearest training points
    nn_idx = np.argsort(D_train_test, axis=1)[:, :k]  # [N_test, k]

    # Count how many test points each training point certifies
    anchor_counts = np.zeros(N_train, dtype=int)
    for i in range(N_test):
        for j in nn_idx[i]:
            anchor_counts[j] += 1

    # Per-class anchor statistics
    class_anchor_means = []
    for c in range(10):
        mask = train_labels == c
        class_anchor_means.append(anchor_counts[mask].mean())

    # Distance to class centroid (in gate space = mean Hamming)
    # We don't have raw features here, so use a proxy: average
    # distance to own-class points in the training set
    # Actually, we can compute anchor_count vs how "typical" a
    # point is (how close to class center)

    # Top anchors
    top_anchor_idx = np.argsort(anchor_counts)[::-1][:40]

    # ── Figure: 3 panels ───────────────────────────────────────────
    fig = plt.figure(figsize=(7.2, 4.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35,
                           height_ratios=[1, 1.2])

    # Panel A: Anchor count distribution per class
    ax_a = fig.add_subplot(gs[0, 0])
    class_counts = []
    positions = []
    for c in range(10):
        mask = train_labels == c
        class_counts.append(anchor_counts[mask])
        positions.append(c)

    bp = ax_a.boxplot(class_counts, positions=positions, widths=0.6,
                      patch_artist=True, showfliers=False,
                      medianprops=dict(color='white', linewidth=1.2),
                      whiskerprops=dict(linewidth=0.5),
                      capprops=dict(linewidth=0.5))
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(CLASS_COLORS[i])
        patch.set_alpha(0.7)
        patch.set_linewidth(0.5)

    ax_a.set_xticks(range(10))
    ax_a.set_xticklabels(CLASSES, rotation=45, ha='right', fontsize=6)
    ax_a.set_ylabel('Anchor count\n(test points certified)', fontsize=7)
    ax_a.set_title('How many test points does\neach training point certify?',
                   fontsize=8, fontweight='bold')
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)

    # Panel B: Histogram of anchor counts (overall)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.hist(anchor_counts, bins=50, color='#2166AC', alpha=0.8,
              edgecolor='white', linewidth=0.3)
    ax_b.axvline(np.median(anchor_counts), color='#B2182B', lw=1.2,
                 ls='--', label=f'median = {np.median(anchor_counts):.0f}')
    ax_b.axvline(np.mean(anchor_counts), color='#E08A3A', lw=1.2,
                 ls=':', label=f'mean = {np.mean(anchor_counts):.1f}')
    p99 = np.percentile(anchor_counts, 99)
    ax_b.axvline(p99, color='#4DAF4A', lw=1.0, ls='-.',
                 label=f'99th pctl = {p99:.0f}')
    ax_b.set_xlabel('Anchor count', fontsize=7)
    ax_b.set_ylabel('Number of training points', fontsize=7)
    ax_b.set_title('Anchor count distribution', fontsize=8,
                   fontweight='bold')
    ax_b.legend(fontsize=6, frameon=True, framealpha=0.9,
                edgecolor='#DDDDDD')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_yscale('log')

    # Panel C: Top anchor images (8×5 grid)
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.set_axis_off()
    ax_c.set_title('Top 40 anchor training points '
                   '(each certifies the most test points)',
                   fontsize=8.5, fontweight='bold', pad=8)

    n_rows_img, n_cols_img = 4, 10
    c_pos = ax_c.get_position()
    img_w = (c_pos.width - 0.02) / n_cols_img
    img_h = (c_pos.height - 0.06) / n_rows_img

    for idx_i, train_idx in enumerate(top_anchor_idx[:n_rows_img * n_cols_img]):
        row = idx_i // n_cols_img
        col = idx_i % n_cols_img
        x0 = c_pos.x0 + 0.01 + col * img_w
        y0 = c_pos.y1 - 0.03 - (row + 1) * img_h

        ax_img = fig.add_axes([x0, y0, img_w * 0.92, img_h * 0.85])
        img = train_images_raw[train_idx].permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        ax_img.imshow(img, interpolation='lanczos')
        ax_img.set_xticks([]); ax_img.set_yticks([])

        cls = train_labels[train_idx]
        cnt = anchor_counts[train_idx]
        for sp in ax_img.spines.values():
            sp.set_linewidth(1.2)
            sp.set_edgecolor(CLASS_COLORS[cls])

        # Count label
        ax_img.text(0.5, -0.08, f'{cnt}',
                    transform=ax_img.transAxes,
                    ha='center', va='top', fontsize=5,
                    fontweight='bold', color=CLASS_COLORS[cls])

    fig.savefig(save, bbox_inches='tight')
    fig.savefig(save.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print(f"  Saved {save}")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {DEVICE}")
    if DEVICE == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ── Data ────────────────────────────────────────────────────────
    print("Loading CIFAR-10...")
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    test_ds = torchvision.datasets.CIFAR10('./data', False, download=True,
                                            transform=tf_eval)
    train_ds = torchvision.datasets.CIFAR10('./data', True, download=True,
                                             transform=tf_eval)
    test_raw = torchvision.datasets.CIFAR10('./data', False, download=False,
                                            transform=transforms.ToTensor())
    train_raw = torchvision.datasets.CIFAR10('./data', True, download=False,
                                              transform=transforms.ToTensor())
    test_labels = np.array(test_ds.targets)
    train_labels = np.array(train_ds.targets)
    N_test = len(test_labels)
    N_train = len(train_labels)

    # Raw images for Panel C of Fig 3
    print("  Caching raw train images...")
    train_imgs_raw = torch.stack([train_raw[i][0] for i in range(N_train)])

    # ── Models ──────────────────────────────────────────────────────
    model_trained = train_cifar_resnet(epochs=30, k=64)
    model_random = SmallResNet(k=64).to(DEVICE)
    model_random.eval()

    # ── Extract ─────────────────────────────────────────────────────
    print("Extracting features (trained)...")
    test_feats = extract(model_trained, test_ds)
    print(f"  Test accuracy: {(test_feats['preds']==test_labels).mean():.3f}")

    print("Extracting features (random)...")
    test_feats_rnd = extract(model_random, test_ds)

    print("Extracting train features (for anchor analysis)...")
    train_feats = extract(model_trained, train_ds)

    # ── Distance matrices ───────────────────────────────────────────
    print("Computing test×test distances (trained)...")
    D_test = hamming_distances(test_feats['gates'])

    print("Computing test×test distances (random)...")
    D_test_rnd = hamming_distances(test_feats_rnd['gates'])

    # For anchor analysis: test×train distances
    print("Computing test×train distances...")
    D_test_train = cdist(
        test_feats['gates'].astype(np.float32),
        train_feats['gates'].astype(np.float32),
        'hamming')

    # ── Figure 1: Certification Map ─────────────────────────────────
    print("\n=== Figure 1: Certification Map ===")
    fig_certification_map(
        test_feats['gates'], test_labels, test_feats['preds'],
        D_test, save='fig1_certification_map.pdf')

    # ── Figure 2: Class Geography ───────────────────────────────────
    print("\n=== Figure 2: Class-Confusion Geography ===")
    fig_class_geography(
        D_test, test_labels,
        D_test_rnd, test_labels,
        save='fig2_class_geography.pdf')

    # ── Figure 3: Anchor Analysis ───────────────────────────────────
    print("\n=== Figure 3: Anchor Analysis ===")
    fig_anchor_analysis(
        D_test_train, train_labels, test_labels,
        train_imgs_raw, k=5,
        save='fig3_anchor_analysis.pdf')

    print("\nAll done!")


if __name__ == '__main__':
    main()