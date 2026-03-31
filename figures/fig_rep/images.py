#!/usr/bin/env python3
"""
Per-Image Certification Grid
==============================

The one visualisation that only exists because of k-NN certification:
for each specific test image, is the certificate tight or loose?

Layout:
  - 10 rows (one per class)
  - 10 columns per row (sorted left=most certified → right=least certified)
  - Border color: blue (purity=1.0, certified) → red (purity<0.5, uncertain)
  - Four panels: random init, k=4, k=16, k=64

You can SEE which images are certifiable and which aren't — and the
hard cases are visually interpretable (a cat that looks like a dog, etc.)

Usage:
    python per_image_certification.py
"""

import os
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
CLASSES = ['plane','car','bird','cat','deer',
           'dog','frog','horse','ship','truck']


# ── Model (same architecture) ──────────────────────────────────────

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
        for block in blocks:
            x, pre = block(x)
        return x, pre

    def forward(self, x, return_all=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x, _ = self._run_layer(self.layer1, x)
        x, _ = self._run_layer(self.layer2, x)
        x, _ = self._run_layer(self.layer3, x)
        x, pa4 = self._run_layer(self.layer4, x)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        logits = self.fc(features)
        if return_all:
            return logits, features, pa4
        return logits


def train_model(k=64, epochs=30):
    ckpt = f'cifar10_resnet_k{k}_v2.pt'
    model = SmallResNet(k=k).to(DEVICE)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        return model
    print(f"  Training k={k}...")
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
    torch.save(model.state_dict(), ckpt)
    return model


@torch.no_grad()
def extract_gates(model, dataset):
    dl = torch.utils.data.DataLoader(dataset, 256, shuffle=False,
                                      num_workers=4, pin_memory=True)
    model.eval().to(DEVICE)
    gate_list, pred_list = [], []
    for xb, _ in dl:
        logits, _, last_pre = model(xb.to(DEVICE), return_all=True)
        signs = (last_pre > 0).float()
        pooled = F.adaptive_avg_pool2d(signs, 2)
        gate = (pooled > 0.5).flatten(1).cpu().to(torch.uint8).numpy()
        gate_list.append(gate)
        pred_list.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(gate_list), np.concatenate(pred_list)


# ── Per-point purity ────────────────────────────────────────────────

def compute_purity(gates, labels, k=10):
    """Per-point k-NN label purity."""
    D = cdist(gates.astype(np.float32), gates.astype(np.float32),
              'hamming')
    np.fill_diagonal(D, np.inf)
    nn_idx = np.argsort(D, axis=1)[:, :k]
    nn_labels = labels[nn_idx]
    purity = (nn_labels == labels[:, None]).mean(axis=1)
    return purity


# ── Select representative images per class ──────────────────────────

def select_images(labels, purity, n_per_class=12):
    """For each class, pick n_per_class images spanning the purity range.

    Returns indices sorted by class, then by purity descending within class.
    """
    indices = []
    for c in range(10):
        class_idx = np.where(labels == c)[0]
        class_purity = purity[class_idx]

        # Sort by purity descending
        order = np.argsort(class_purity)[::-1]
        sorted_idx = class_idx[order]

        # Pick evenly spaced to capture full range
        if len(sorted_idx) >= n_per_class:
            pick = np.linspace(0, len(sorted_idx)-1, n_per_class,
                               dtype=int)
            indices.append(sorted_idx[pick])
        else:
            indices.append(sorted_idx[:n_per_class])

    return indices  # list of 10 arrays, each length n_per_class


# ── Purity → color ─────────────────────────────────────────────────

def purity_to_rgb(p):
    """Map purity ∈ [0,1] to color. Blue=certified, red=uncertain."""
    # Smooth interpolation: red → white → blue
    if p >= 0.5:
        t = (p - 0.5) / 0.5  # 0→1
        r = 0.30 * (1-t) + 0.13 * t
        g = 0.30 * (1-t) + 0.40 * t
        b = 0.30 * (1-t) + 0.67 * t
    else:
        t = p / 0.5  # 0→1
        r = 0.70 * (1-t) + 0.30 * t
        g = 0.10 * (1-t) + 0.30 * t
        b = 0.10 * (1-t) + 0.30 * t
    return (r, g, b)


# ── Main figure ─────────────────────────────────────────────────────

def make_figure(save='fig_per_image_certification.pdf'):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"Device: {DEVICE}")
    if DEVICE == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ── Data ────────────────────────────────────────────────────────
    print("Loading CIFAR-10...")
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    test_ds = torchvision.datasets.CIFAR10('./data', False, download=True,
                                            transform=tf_eval)
    test_raw = torchvision.datasets.CIFAR10('./data', False, download=False,
                                            transform=transforms.ToTensor())
    labels = np.array(test_ds.targets)
    N = len(labels)

    # Cache raw images
    print("  Caching raw images...")
    raw_imgs = torch.stack([test_raw[i][0] for i in range(N)])

    # ── Models ──────────────────────────────────────────────────────
    configs = [
        ('Random init',  None, 0),
        ('k=4  ',        4,    30),
        ('k=16',         16,   30),
        ('k=64',         64,   30),
    ]

    model_results = []
    for name, k, epochs in configs:
        print(f"\n--- {name} ---")
        if k is None:
            model = SmallResNet(k=64).to(DEVICE)
            model.eval()
        else:
            model = train_model(k=k, epochs=epochs)

        gates, preds = extract_gates(model, test_ds)
        acc = (preds == labels).mean()
        print(f"  Acc: {acc:.3f}, gate dim: {gates.shape[1]}")

        print("  Computing purity...")
        purity = compute_purity(gates, labels, k=10)
        print(f"  Mean purity: {purity.mean():.3f}")

        model_results.append({
            'name': name,
            'acc': acc,
            'purity': purity,
            'preds': preds,
        })
        del model; torch.cuda.empty_cache()

    # ── Select FIXED set of images (same across models) ─────────────
    # Use the BEST model's purity to pick images spanning the range
    best_purity = model_results[-1]['purity']
    n_cols = 12
    image_indices = select_images(labels, best_purity, n_per_class=n_cols)

    # ── Draw ────────────────────────────────────────────────────────
    print("\nDrawing figure...")

    n_models = len(model_results)
    n_rows = 10  # classes

    # Image size in inches
    img_size = 0.28
    pad = 0.04  # padding between images
    border_width = 3  # pixels for border effect

    # Figure dimensions
    panel_w = n_cols * (img_size + pad) + 0.6  # extra for class labels
    panel_h = n_rows * (img_size + pad) + 0.5  # extra for title
    total_w = n_models * panel_w + 0.3
    total_h = panel_h + 0.6  # extra for suptitle + colorbar

    fig = plt.figure(figsize=(min(total_w, 7.5), min(total_h, 5.5)))

    # Recompute for actual figure size
    fig_w, fig_h = fig.get_size_inches()
    cell_w = (fig_w - 0.3) / n_models / (n_cols + 1.8)
    cell_h = (fig_h - 1.0) / (n_rows + 0.5)
    cell = min(cell_w, cell_h, 0.32)

    for mi, mr in enumerate(model_results):
        # Panel origin (in figure fraction coords)
        panel_left = 0.02 + mi * (0.96 / n_models)
        panel_width = 0.94 / n_models

        # Title
        fig.text(panel_left + panel_width * 0.5, 0.95,
                 f"{mr['name']}\nacc = {mr['acc']:.1%}",
                 ha='center', va='top', fontsize=7.5,
                 fontweight='bold')

        purity = mr['purity']

        for row, class_idx_arr in enumerate(image_indices):
            # Sort THIS model's purity for these specific images
            p_vals = purity[class_idx_arr]
            sort_order = np.argsort(p_vals)[::-1]  # high purity first
            sorted_indices = class_idx_arr[sort_order]
            sorted_purities = p_vals[sort_order]

            # Class label on the left
            y_center = 0.85 - row * (0.78 / n_rows)
            if mi == 0:
                fig.text(0.005, y_center, CLASSES[row],
                         ha='left', va='center', fontsize=5.5,
                         fontweight='bold', color='#444444',
                         rotation=0)

            for col in range(n_cols):
                idx = sorted_indices[col]
                p = sorted_purities[col]

                # Position
                x0 = panel_left + 0.04 + col * (panel_width * 0.88 / n_cols)
                y0 = y_center - cell * 0.45
                w = panel_width * 0.82 / n_cols
                h = 0.72 / n_rows

                ax = fig.add_axes([x0, y0, w, h])

                # Image
                img = raw_imgs[idx].permute(1, 2, 0).numpy()
                img = np.clip(img, 0, 1)
                ax.imshow(img, interpolation='lanczos')
                ax.set_xticks([]); ax.set_yticks([])

                # Border color from purity
                bc = purity_to_rgb(p)
                bw = 2.5 if p < 0.5 else 1.5
                for sp in ax.spines.values():
                    sp.set_linewidth(bw)
                    sp.set_edgecolor(bc)

                # Network prediction wrong? Add small X
                if mr['preds'][idx] != labels[idx]:
                    ax.text(0.85, 0.15, '×', transform=ax.transAxes,
                            fontsize=6, fontweight='bold', color='#CC2222',
                            ha='center', va='center',
                            bbox=dict(boxstyle='round,pad=0.1',
                                      fc='white', ec='none', alpha=0.7))

    # ── Colorbar ────────────────────────────────────────────────────
    cmap_cert = LinearSegmentedColormap.from_list('cert_border', [
        purity_to_rgb(p) for p in np.linspace(0, 1, 256)
    ])
    sm = plt.cm.ScalarMappable(cmap=cmap_cert,
                                norm=plt.Normalize(0, 1))
    sm.set_array([])
    cax = fig.add_axes([0.25, 0.01, 0.50, 0.015])
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_label('$k$-NN purity (blue = certified, red = uncertain)',
                 fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.3)

    # Suptitle
    fig.text(0.5, 0.99,
             'Per-image certification: which test images can be certified?',
             ha='center', va='top', fontsize=10, fontweight='bold')

    fig.text(0.5, 0.035,
             '← most certified          Sorted by $k$-NN purity within each class          '
             'least certified →',
             ha='center', fontsize=6, color='#777777', style='italic')

    print(f"Saving {save}...")
    fig.savefig(save, bbox_inches='tight')
    fig.savefig(save.replace('.pdf', '.png'), dpi=200, bbox_inches='tight')
    print(f"Done → {save}")
    plt.close(fig)


if __name__ == '__main__':
    make_figure()