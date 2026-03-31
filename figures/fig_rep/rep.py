#!/usr/bin/env python3
"""
Figure: Representation Quality Visualisation (v2)
==================================================

Three-panel figure:
  A) 2×2 distance matrix heatmaps sorted by class
  B) Neighbourhood purity curves
  C) Nearest-neighbour image strip

Trains a small ResNet on CIFAR-10 (~3 min on GPU) so features are
native, not transferred from ImageNet.

Usage:
    python representation_figure_v2.py
"""

import os, math, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from scipy.spatial.distance import cdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ── Config ──────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42

# Publication style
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
    'xtick.major.width': 0.4,
    'ytick.major.width': 0.4,
})

# Red–blue diverging (blue = near, red = far)
CMAP_DIST = LinearSegmentedColormap.from_list('rb', [
    '#2166AC', '#67A9CF', '#D1E5F0', '#FAFAFA',
    '#FDDBC7', '#EF8A62', '#B2182B'
], N=256)

# Colours for each representation
C_PIX = '#B2182B'    # dark red
C_RND = '#E08A3A'    # orange
C_CON = '#5BA3D9'    # medium blue
C_GAT = '#1B4F8A'    # dark blue/navy


# ── Simple CIFAR-10 ResNet ──────────────────────────────────────────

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
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class SmallResNet(nn.Module):
    """ResNet-like for CIFAR-10. ~2.7M params with k=64."""
    def __init__(self, k=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(k)
        self.layer1 = self._layer(k,   k,   2, stride=1)
        self.layer2 = self._layer(k,   2*k, 2, stride=2)
        self.layer3 = self._layer(2*k, 4*k, 2, stride=2)
        self.layer4 = self._layer(4*k, 8*k, 2, stride=2)
        self.fc = nn.Linear(8*k, 10)

    @staticmethod
    def _layer(in_c, out_c, n, stride):
        layers = [BasicBlock(in_c, out_c, stride)]
        for _ in range(1, n):
            layers.append(BasicBlock(out_c, out_c, 1))
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False, return_layer_features=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        layer1 = x
        x = self.layer2(x)
        layer2 = x
        x = self.layer3(x)
        layer3 = x
        x = self.layer4(x)
        layer4 = x
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)  # [B, 8k]
        logits = self.fc(x)
        if return_features or return_layer_features:
            layer_features = {
                'layer1': F.adaptive_avg_pool2d(layer1, 1).flatten(1),
                'layer2': F.adaptive_avg_pool2d(layer2, 1).flatten(1),
                'layer3': F.adaptive_avg_pool2d(layer3, 1).flatten(1),
                'layer4': F.adaptive_avg_pool2d(layer4, 1).flatten(1),
            }
        if return_features and return_layer_features:
            return logits, x, layer_features
        if return_features:
            return logits, x
        if return_layer_features:
            return logits, layer_features
        return logits


def train_cifar_resnet(epochs=30, k=64):
    """Quick training — enough for good features."""
    ckpt = f'cifar10_resnet_k{k}.pt'
    model = SmallResNet(k=k).to(DEVICE)

    if os.path.exists(ckpt):
        print(f"  Loading cached model from {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        return model

    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))])
    ds = torchvision.datasets.CIFAR10('./data', True, download=True,
                                       transform=tf_train)
    dl = torch.utils.data.DataLoader(ds, 128, shuffle=True,
                                      num_workers=2, pin_memory=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    model.train()
    for ep in range(1, epochs + 1):
        correct = total = 0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
        sched.step()
        if ep % 10 == 0 or ep == 1:
            print(f"    Epoch {ep:3d}  acc={correct/total:.3f}")

    torch.save(model.state_dict(), ckpt)
    return model


# ── Feature extraction ──────────────────────────────────────────────

@torch.no_grad()
def extract_all(model, dataset):
    """Return final-layer and intermediate-layer representations for dataset."""
    dl = torch.utils.data.DataLoader(dataset, 512, shuffle=False,
                                      num_workers=2, pin_memory=True)
    model.eval().to(DEVICE)
    feats_list, gate_list, pred_list = [], [], []
    layer_names = ['layer1', 'layer2', 'layer3', 'layer4']
    layer_feat_lists = {name: [] for name in layer_names}
    layer_gate_lists = {name: [] for name in layer_names}
    for x, _ in dl:
        logits, feats, layer_feats = model(
            x.to(DEVICE), return_features=True, return_layer_features=True)
        feats_list.append(feats.cpu().numpy())
        gate_list.append((feats > 0).cpu().to(torch.uint8).numpy())
        for name in layer_names:
            layer_feat = layer_feats[name]
            layer_feat_lists[name].append(layer_feat.cpu().numpy())
            layer_gate_lists[name].append(
                (layer_feat > 0).cpu().to(torch.uint8).numpy())
        pred_list.append(logits.argmax(1).cpu().numpy())
    layer_data = {
        name: {
            'continuous': np.concatenate(layer_feat_lists[name]),
            'gate': np.concatenate(layer_gate_lists[name]),
        }
        for name in layer_names
    }
    return (np.concatenate(feats_list),
            np.concatenate(gate_list),
            np.concatenate(pred_list),
            layer_data)


# ── Subsampling & distances ─────────────────────────────────────────

def subsample_sorted(labels, n_per_class=50, seed=SEED):
    rng = np.random.RandomState(seed)
    idx = []
    for c in range(10):
        pool = np.where(labels == c)[0]
        idx.append(rng.choice(pool, n_per_class, replace=False))
    return np.concatenate(idx)


def dist_matrix(X, metric='euclidean'):
    if metric == 'hamming':
        return cdist(X.astype(np.float32), X.astype(np.float32), 'hamming')
    # Normalise for euclidean so scales are comparable
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
    X = X / norms
    return cdist(X, X, 'euclidean')


def purity_curve(X, labels, k_max=80, metric='euclidean'):
    D = dist_matrix(X, metric)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)
    ks = np.arange(1, k_max + 1)
    purities = np.empty(k_max)
    for ki, k in enumerate(ks):
        nn_labels = labels[order[:, :k]]
        purities[ki] = (nn_labels == labels[:, None]).mean(axis=1).mean()
    return ks, purities


def find_knn(qi, X, k=3, metric='euclidean'):
    D = dist_matrix(X, metric)
    D[qi, qi] = np.inf
    return np.argsort(D[qi])[:k]


def find_knn_single_query(qi, X, k=3, metric='euclidean', device=DEVICE):
    """Find k nearest neighbours for one query without building full NxN distances.

    For Euclidean distance we optionally use the GPU via PyTorch. The caller can
    pass pre-normalised features to keep the metric consistent with ``dist_matrix``.
    """
    if metric == 'hamming':
        q = X[qi:qi + 1].astype(np.float32)
        d = cdist(q, X.astype(np.float32), 'hamming')[0]
        d[qi] = np.inf
        return np.argsort(d)[:k]

    all_x = X if isinstance(X, torch.Tensor) else torch.as_tensor(
        X, dtype=torch.float32, device=device)
    q = all_x[qi]
    d = torch.linalg.vector_norm(all_x - q.unsqueeze(0), dim=1)
    d[qi] = torch.inf
    return torch.topk(d, k=k, largest=False).indices.cpu().numpy()


# ── Plotting helpers ────────────────────────────────────────────────

def plot_heatmap(ax, D, title, title_color='k', npc=50):
    """Plot a distance matrix with class boundary ticks."""
    # Per-matrix robust normalisation
    vlo, vhi = np.percentile(D, [2, 98])
    im = ax.imshow(D, cmap=CMAP_DIST, interpolation='nearest',
                   aspect='equal', vmin=vlo, vmax=vhi)
    N = D.shape[0]
    nc = 10
    # Light class boundary lines
    for c in range(1, nc):
        p = c * npc - 0.5
        ax.axhline(p, color='white', lw=0.25, alpha=0.7)
        ax.axvline(p, color='white', lw=0.25, alpha=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.5, fontweight='bold', pad=4,
                 color=title_color)
    return im


def add_thin_colorbar(fig, ax, im, width='3%', pad=0.04):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size=width, pad=pad)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5, length=1, width=0.3)
    cb.outline.set_linewidth(0.3)
    return cb


# ── Main figure ─────────────────────────────────────────────────────

def make_figure(n_per_class=50, k_max=80, save='fig_representation_v2.pdf'):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ── Data ────────────────────────────────────────────────────────
    print("Loading CIFAR-10 test set...")
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))])
    test_ds = torchvision.datasets.CIFAR10('./data', False, download=True,
                                            transform=tf_eval)
    # Also need raw images for Panel C
    test_raw = torchvision.datasets.CIFAR10('./data', False, download=False,
                                            transform=transforms.ToTensor())
    labels = np.array(test_ds.targets)
    N = len(labels)

    # ── Models ──────────────────────────────────────────────────────
    print("Training / loading CIFAR-10 ResNet...")
    model_trained = train_cifar_resnet(epochs=30, k=64)

    print("Creating random-init model...")
    model_random = SmallResNet(k=64).to(DEVICE)
    model_random.eval()

    # ── Features ────────────────────────────────────────────────────
    print("Extracting features...")
    cont_tr, gate_tr, preds_tr, layers_tr = extract_all(model_trained, test_ds)
    cont_rn, gate_rn, _, _                = extract_all(model_random, test_ds)
    # Raw pixels
    raw_imgs = torch.stack([test_raw[i][0] for i in range(N)])
    pix = raw_imgs.view(N, -1).numpy()

    # Test accuracy
    test_acc = (preds_tr == labels).mean()
    print(f"  Trained model test acc: {test_acc:.3f}")

    # ── Subsample ───────────────────────────────────────────────────
    sub = subsample_sorted(labels, n_per_class)
    sub_lab = labels[sub]

    # Distance matrices
    print("Computing distance matrices...")
    D_pix = dist_matrix(pix[sub], 'euclidean')
    D_rnd = dist_matrix(cont_rn[sub], 'euclidean')
    D_con = dist_matrix(cont_tr[sub], 'euclidean')
    D_gat = dist_matrix(gate_tr[sub], 'hamming')

    # ── Purity curves (larger subsample) ────────────────────────────
    print("Computing purity curves...")
    pur_sub = subsample_sorted(labels, n_per_class=150)
    pur_lab = labels[pur_sub]

    purity_data = {}
    for name, X, met in [
        ('Raw pixels',           pix[pur_sub],     'euclidean'),
        ('Random init',          cont_rn[pur_sub], 'euclidean'),
        ('Layer 1 (cont.)',      layers_tr['layer1']['continuous'][pur_sub], 'euclidean'),
        ('Layer 2 (cont.)',      layers_tr['layer2']['continuous'][pur_sub], 'euclidean'),
        ('Layer 3 (cont.)',      layers_tr['layer3']['continuous'][pur_sub], 'euclidean'),
        ('Layer 4 (cont.)',      layers_tr['layer4']['continuous'][pur_sub], 'euclidean'),
        ('Trained (continuous)', cont_tr[pur_sub], 'euclidean'),
        ('Trained (gate code)',  gate_tr[pur_sub], 'hamming'),
    ]:
        ks, pur = purity_curve(X, pur_lab, k_max, met)
        purity_data[name] = (ks, pur)
        print(f"  {name:28s}  k=1: {pur[0]:.3f}  k=5: {pur[4]:.3f}")

    # ── Query for Panel C ───────────────────────────────────────────
    # Find a horse (class 7) where pixel NNs are diverse, feature NNs pure
    pix_norm = pix / (np.linalg.norm(pix, axis=1, keepdims=True) + 1e-10)
    con_norm = cont_tr / (np.linalg.norm(cont_tr, axis=1, keepdims=True) + 1e-10)
    pix_search = torch.as_tensor(pix_norm, dtype=torch.float32, device=DEVICE)
    con_search = torch.as_tensor(con_norm, dtype=torch.float32, device=DEVICE)

    horse_idx = np.where(labels == 7)[0][:300]
    print(f"Searching Panel C query on {DEVICE}...")
    best_qi, best_score = None, -1
    for qi in horse_idx:
        f_nn = find_knn_single_query(qi, con_search, 3, metric='euclidean')
        p_nn = find_knn_single_query(qi, pix_search, 3, metric='euclidean')
        score = (labels[f_nn] == 7).sum() * 5 + (labels[p_nn] != 7).sum()
        if score > best_score and (labels[f_nn] == 7).all():
            best_score, best_qi = score, qi
    print(f"  Panel C query: idx={best_qi} (horse)")

    pixel_nns = find_knn_single_query(best_qi, pix_search, 3, metric='euclidean')
    feat_nns  = find_knn_single_query(best_qi, con_search, 3, metric='euclidean')

    # ── FIGURE ──────────────────────────────────────────────────────
    print("Drawing figure...")
    fig = plt.figure(figsize=(7.2, 4.2))

    # Outer layout: left half = heatmaps, right half = B + C stacked
    gs_outer = gridspec.GridSpec(1, 2, figure=fig,
                                width_ratios=[1.0, 0.85],
                                wspace=0.30,
                                left=0.03, right=0.97,
                                top=0.90, bottom=0.05)

    # Left: 2×2 heatmaps
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_outer[0],
        hspace=0.28, wspace=0.08)

    # Right: B on top, C on bottom
    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_outer[1],
        height_ratios=[1.0, 0.85],
        hspace=0.45)

    # ── Panel A: Heatmaps ──────────────────────────────────────────
    ax_a1 = fig.add_subplot(gs_left[0, 0])
    ax_a2 = fig.add_subplot(gs_left[0, 1])
    ax_a3 = fig.add_subplot(gs_left[1, 0])
    ax_a4 = fig.add_subplot(gs_left[1, 1])

    im1 = plot_heatmap(ax_a1, D_pix, 'Raw pixels',      C_PIX, n_per_class)
    im2 = plot_heatmap(ax_a2, D_rnd, 'Random init',     C_RND, n_per_class)
    im3 = plot_heatmap(ax_a3, D_con, 'Trained (cont.)', C_CON, n_per_class)
    im4 = plot_heatmap(ax_a4, D_gat, 'Trained (gates)', C_GAT, n_per_class)

    # Panel A label
    fig.text(0.01, 0.94, 'A', fontsize=13, fontweight='bold', va='top')
    fig.text(0.045, 0.945,
             'Pairwise distances, 500 points sorted by class',
             fontsize=7.5, va='top', color='#555555', style='italic')

    # ── Panel B: Purity curves ─────────────────────────────────────
    ax_b = fig.add_subplot(gs_right[0])

    colors = {'Raw pixels': C_PIX, 'Random init': C_RND,
              'Layer 1 (cont.)': '#B9D8F0',
              'Layer 2 (cont.)': '#8BBFE7',
              'Layer 3 (cont.)': '#5BA3D9',
              'Layer 4 (cont.)': '#2E78B7',
              'Trained (continuous)': C_CON, 'Trained (gate code)': C_GAT}

    for name, (ks, pur) in purity_data.items():
        ax_b.plot(ks, pur, color=colors[name], lw=1.8, label=name,
                  alpha=0.9)

    ax_b.axhline(0.1, color='#AAAAAA', lw=0.5, ls=':', alpha=0.6)
    ax_b.text(k_max - 1, 0.115, 'chance', fontsize=5.5, color='#999999',
              ha='right')

    ax_b.set_xlabel('Neighbourhood size $k$', labelpad=2)
    ax_b.set_ylabel('Label purity among $k$-NN', labelpad=2)
    ax_b.set_xlim(1, k_max)
    ax_b.set_ylim(0, 1.05)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.legend(loc='center right', frameon=True, framealpha=0.95,
                edgecolor='#DDDDDD', fancybox=False, fontsize=6.5,
                handlelength=1.5)
    ax_b.set_title('Local label purity', fontsize=8.5,
                   fontweight='bold', pad=4)

    # Panel B label
    b_pos = ax_b.get_position()
    fig.text(b_pos.x0 - 0.03, 0.94, 'B', fontsize=13,
             fontweight='bold', va='top')

    # ── Panel C: NN strip ──────────────────────────────────────────
    ax_c = fig.add_subplot(gs_right[1])
    ax_c.set_axis_off()

    CLASSES = ['plane','car','bird','cat','deer',
               'dog','frog','horse','ship','truck']

    # Build 2 rows × 4 cols of images
    n_cols = 4  # query + 3 NNs
    n_rows = 2

    # Row 0: pixel NNs, Row 1: feature NNs
    row_indices = [
        [best_qi] + pixel_nns.tolist(),
        [best_qi] + feat_nns.tolist(),
    ]
    row_labels = ['Pixel $\\ell_2$ neighbours', 'Learned-feature neighbours']
    row_colors = [C_PIX, C_CON]

    # Create a sub-gridspec for the images
    c_pos = ax_c.get_position()
    gs_imgs = gridspec.GridSpec(
        n_rows, n_cols,
        left=c_pos.x0 + 0.01,
        right=c_pos.x1 - 0.01,
        top=c_pos.y1 - 0.01,
        bottom=c_pos.y0 + 0.04,
        hspace=0.35, wspace=0.10)

    for row in range(n_rows):
        for col in range(n_cols):
            ax_img = fig.add_axes(
                gs_imgs[row, col].get_position(fig).bounds)
            idx = row_indices[row][col]
            img = raw_imgs[idx].permute(1, 2, 0).numpy()
            img = np.clip(img, 0, 1)
            ax_img.imshow(img, interpolation='lanczos')
            ax_img.set_xticks([])
            ax_img.set_yticks([])

            # Border
            bc = '#333333' if col == 0 else row_colors[row]
            bw = 2.0 if col == 0 else 1.2
            for sp in ax_img.spines.values():
                sp.set_linewidth(bw)
                sp.set_edgecolor(bc)

            # Class label below
            lbl = CLASSES[labels[idx]]
            lbl_color = '#333333' if labels[idx] == 7 else '#CC3333'
            ax_img.set_xlabel(lbl, fontsize=6, labelpad=1, color=lbl_color,
                              fontweight='bold' if labels[idx] != 7 else 'normal')

            # Column headers
            if row == 0 and col == 0:
                ax_img.set_title('Query', fontsize=7, fontweight='bold',
                                 pad=3, color='#333333')
            if row == 0 and col == 1:
                ax_img.set_title('Nearest neighbours →', fontsize=6.5,
                                 pad=3, color=row_colors[0])

        # Row label
        row_ax = fig.add_axes(
            gs_imgs[row, 0].get_position(fig).bounds)
        row_ax.set_axis_off()
        rp = gs_imgs[row, 0].get_position(fig)
        fig.text(rp.x0 - 0.02, rp.y0 + rp.height * 0.5,
                 row_labels[row], fontsize=6.5, color=row_colors[row],
                 fontweight='bold', ha='right', va='center', rotation=90)

    # Panel C label
    fig.text(c_pos.x0 - 0.03, c_pos.y1 + 0.01, 'C', fontsize=13,
             fontweight='bold', va='top')
    fig.text(c_pos.x0, c_pos.y1 + 0.01,
             'Same query, different representation',
             fontsize=7.5, va='top', color='#555555', style='italic')

    # ── Save ────────────────────────────────────────────────────────
    print(f"Saving {save}...")
    fig.savefig(save)
    png = save.rsplit('.', 1)[0] + '.png'
    fig.savefig(png, dpi=200)
    print(f"Done → {save}, {png}")
    plt.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--npc', type=int, default=50, help='Points per class')
    p.add_argument('--kmax', type=int, default=500)
    p.add_argument('--save', default='fig_representation_v2.pdf')
    a = p.parse_args()
    make_figure(a.npc, a.kmax, a.save)
