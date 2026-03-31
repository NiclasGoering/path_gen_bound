#!/usr/bin/env python3
"""
Certification Anatomy — Pixel-Level Theorem Visualisation
============================================================

Each of the 10,000 CIFAR-10 test points is ONE PIXEL.
  - Rows: 10 class blocks (1,000 points each)
  - Within each class: sorted left→right by k-NN purity (most → least certified)
  - Color: the four-way certification status from the bound's proof

    ┌───────────────┬────────────────────────┐
    │               │   Network correct      │   Network wrong
    ├───────────────┼────────────────────────┤
    │ Decoder right │   CERTIFIED (blue)     │   RESCUE (orange)
    │ Decoder wrong │   LUCKY (light blue)   │   FAILED (red)
    └───────────────┴────────────────────────┘

Four panels: Random init → k=4 → k=16 → k=64.

The fraction of blue pixels IS R̂.  The Lucky pixels ARE D̂.
Nothing is projected, embedded, or approximated.

Usage:
    python certification_anatomy.py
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
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42
CLASSES = ['plane','car','bird','cat','deer',
           'dog','frog','horse','ship','truck']

# The four certification states — these are the indicator variables
# from the proof of Theorem 2
STATUS_COLORS = {
    'Certified': '#2166AC',   # deep blue  — both right
    'Lucky':     '#92C5DE',   # light blue — network right, decoder wrong
    'Rescue':    '#F4A582',   # light red  — decoder right, network wrong
    'Failed':    '#B2182B',   # deep red   — both wrong
}
STATUS_ORDER = ['Certified', 'Lucky', 'Rescue', 'Failed']
STATUS_CMAP = ListedColormap([STATUS_COLORS[s] for s in STATUS_ORDER])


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
        return F.relu(pre_act), pre_act


class SmallResNet(nn.Module):
    def __init__(self, k=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(k)
        self.layer1 = nn.ModuleList([BasicBlock(k,k,1), BasicBlock(k,k,1)])
        self.layer2 = nn.ModuleList([BasicBlock(k,2*k,2), BasicBlock(2*k,2*k,1)])
        self.layer3 = nn.ModuleList([BasicBlock(2*k,4*k,2), BasicBlock(4*k,4*k,1)])
        self.layer4 = nn.ModuleList([BasicBlock(4*k,8*k,2), BasicBlock(8*k,8*k,1)])
        self.fc = nn.Linear(8*k, 10)

    def _run(self, blocks, x):
        for b in blocks:
            x, pre = b(x)
        return x, pre

    def forward(self, x, return_all=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x, _ = self._run(self.layer1, x)
        x, _ = self._run(self.layer2, x)
        x, _ = self._run(self.layer3, x)
        x, pa = self._run(self.layer4, x)
        feat = F.adaptive_avg_pool2d(x, 1).flatten(1)
        logits = self.fc(feat)
        if return_all:
            return logits, feat, pa
        return logits


def train_model(k=64, epochs=30):
    ckpt = f'cifar10_resnet_k{k}_v2.pt'
    model = SmallResNet(k=k).to(DEVICE)
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=True))
        return model
    tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    ds = torchvision.datasets.CIFAR10('./data', True, download=True, transform=tf)
    dl = torch.utils.data.DataLoader(ds, 128, shuffle=True,
                                      num_workers=4, pin_memory=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    model.train()
    for ep in range(1, epochs+1):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if ep % 10 == 0:
            print(f"    k={model.fc.in_features//8} ep {ep}")
    torch.save(model.state_dict(), ckpt)
    return model


@torch.no_grad()
def extract_gates(model, dataset):
    dl = torch.utils.data.DataLoader(dataset, 256, shuffle=False,
                                      num_workers=4, pin_memory=True)
    model.eval().to(DEVICE)
    gate_list, pred_list = [], []
    for xb, _ in dl:
        logits, _, pre = model(xb.to(DEVICE), return_all=True)
        signs = (pre > 0).float()
        pooled = F.adaptive_avg_pool2d(signs, 2)
        gate = (pooled > 0.5).flatten(1).cpu().to(torch.uint8).numpy()
        gate_list.append(gate)
        pred_list.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(gate_list), np.concatenate(pred_list)


# ── Certification computation ───────────────────────────────────────

def compute_certification(gates, labels, net_preds, k=10):
    """For each point: purity, kNN prediction, and certification status.

    Returns:
        purity:     [N] float in [0,1]
        knn_preds:  [N] int
        status:     [N] int in {0,1,2,3} = Certified/Lucky/Rescue/Failed
    """
    N = len(labels)
    D = cdist(gates.astype(np.float32), gates.astype(np.float32), 'hamming')
    np.fill_diagonal(D, np.inf)
    nn_idx = np.argsort(D, axis=1)[:, :k]
    nn_labels = labels[nn_idx]

    # Purity
    purity = (nn_labels == labels[:, None]).mean(axis=1)

    # k-NN predictions (majority vote)
    knn_preds = np.zeros(N, dtype=int)
    for i in range(N):
        counts = np.bincount(nn_labels[i], minlength=10)
        knn_preds[i] = counts.argmax()

    # Four-way status
    net_right = (net_preds == labels)
    dec_right = (knn_preds == labels)

    status = np.full(N, 3, dtype=int)  # default: Failed
    status[net_right & dec_right]  = 0  # Certified
    status[net_right & ~dec_right] = 1  # Lucky
    status[~net_right & dec_right] = 2  # Rescue
    status[~net_right & ~dec_right] = 3  # Failed

    return purity, knn_preds, status


# ── Build the pixel image ───────────────────────────────────────────

def build_anatomy_image(labels, purity, status, n_classes=10):
    """Build a 2D array where each pixel is one test point.

    Rows: grouped by class, sorted by purity within class.
    Returns:
        img:    [H, W] int array of status codes (0-3)
        row_boundaries: list of row indices where each class starts
    """
    # Group points by class
    class_groups = []
    for c in range(n_classes):
        mask = labels == c
        idx = np.where(mask)[0]
        # Sort by purity descending (most certified first = left)
        order = np.argsort(purity[idx])[::-1]
        class_groups.append(idx[order])

    # Find the width: max class size
    max_size = max(len(g) for g in class_groups)

    # Each class gets a horizontal strip.
    # Height per class: ceil(class_size / width)
    # Choose a nice width
    W = max_size  # 1000 for balanced CIFAR-10 = one row per class

    # Build image: n_classes rows × W columns
    H = n_classes
    img = np.full((H, W), -1, dtype=int)  # -1 = empty

    for c, group in enumerate(class_groups):
        n = len(group)
        img[c, :n] = status[group]

    return img, W


# ── Main figure ─────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    if DEVICE == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(SEED); np.random.seed(SEED)

    # Data
    print("Loading CIFAR-10...")
    tf_eval = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))])
    test_ds = torchvision.datasets.CIFAR10('./data', False, download=True,
                                            transform=tf_eval)
    labels = np.array(test_ds.targets)

    # Models
    configs = [
        ('Random init', None, 0),
        ('ResNet (k=4)', 4, 30),
        ('ResNet (k=16)', 16, 30),
        ('ResNet (k=64)', 64, 30),
    ]

    model_data = []
    for name, k, epochs in configs:
        print(f"\n--- {name} ---")
        if k is None:
            model = SmallResNet(k=64).to(DEVICE).eval()
        else:
            model = train_model(k=k, epochs=epochs)

        gates, preds = extract_gates(model, test_ds)
        acc = (preds == labels).mean()
        print(f"  Acc: {acc:.3f}")

        print("  Computing certification...")
        purity, knn_preds, status = compute_certification(
            gates, labels, preds, k=10)

        counts = {s: (status==i).sum() for i, s in enumerate(STATUS_ORDER)}
        for s, c in counts.items():
            print(f"    {s:12s}: {c:5d} ({c/len(labels):.1%})")

        model_data.append({
            'name': name, 'acc': acc,
            'purity': purity, 'status': status,
            'counts': counts,
        })
        del model; torch.cuda.empty_cache()

    # ── Figure ──────────────────────────────────────────────────────
    print("\nDrawing figure...")

    n_models = len(model_data)
    fig = plt.figure(figsize=(7.2, 5.0))

    # Layout: main panels on top, legend/colorbar strip on bottom
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1, 0.08],
                           hspace=0.15, top=0.88, bottom=0.05,
                           left=0.08, right=0.98)

    gs_panels = gridspec.GridSpecFromSubplotSpec(
        1, n_models, subplot_spec=gs[0], wspace=0.08)

    for mi, md in enumerate(model_data):
        ax = fig.add_subplot(gs_panels[mi])

        # Build the anatomy image
        img, W = build_anatomy_image(labels, md['purity'], md['status'])
        H = img.shape[0]  # 10

        # Convert status codes to RGBA
        rgba = np.ones((H, W, 4), dtype=float)
        for si, sname in enumerate(STATUS_ORDER):
            mask = img == si
            r, g, b = matplotlib.colors.to_rgb(STATUS_COLORS[sname])
            rgba[mask, 0] = r
            rgba[mask, 1] = g
            rgba[mask, 2] = b
        # Empty cells → white
        empty = img == -1
        rgba[empty, :3] = 1.0

        ax.imshow(rgba, aspect='auto', interpolation='nearest')

        # Class labels on y-axis
        ax.set_yticks(np.arange(10))
        ax.set_yticklabels(CLASSES, fontsize=6.5,
                           fontweight='bold' if mi == 0 else 'normal')
        if mi > 0:
            ax.set_yticklabels([])

        ax.set_xticks([])

        # Horizontal lines between classes
        for c in range(1, 10):
            ax.axhline(c - 0.5, color='white', lw=0.8)

        # Title with accuracy and counts
        cert_frac = md['counts']['Certified'] / len(labels)
        fail_frac = md['counts']['Failed'] / len(labels)
        ax.set_title(
            f"{md['name']}\nacc = {md['acc']:.1%}",
            fontsize=8, fontweight='bold', pad=4)

        # Subtitle with status breakdown
        ax.text(0.5, -0.02,
                f"Cert: {md['counts']['Certified']:,}  "
                f"Lucky: {md['counts']['Lucky']:,}  "
                f"Rescue: {md['counts']['Rescue']:,}  "
                f"Failed: {md['counts']['Failed']:,}",
                transform=ax.transAxes, ha='center', va='top',
                fontsize=5, color='#555555')

        # Arrow annotation on first panel
        if mi == 0:
            ax.annotate('', xy=(0, -0.07), xytext=(W, -0.07),
                        xycoords='data', textcoords='data',
                        arrowprops=dict(arrowstyle='<->', color='#888888',
                                        lw=0.5))
            ax.text(W//2, -0.11, 'sorted by purity →',
                    ha='center', va='top', fontsize=5, color='#888888',
                    transform=ax.transData)

        # Thin border
        for sp in ax.spines.values():
            sp.set_linewidth(0.3)
            sp.set_edgecolor('#CCCCCC')

    # ── Legend strip ────────────────────────────────────────────────
    ax_leg = fig.add_subplot(gs[1])
    ax_leg.set_axis_off()

    # Draw legend boxes
    box_w = 0.04
    box_h = 0.6
    x_start = 0.15
    spacing = 0.20

    for i, sname in enumerate(STATUS_ORDER):
        x = x_start + i * spacing
        rect = Rectangle((x, 0.2), box_w, box_h,
                          facecolor=STATUS_COLORS[sname],
                          edgecolor='#666666', linewidth=0.5,
                          transform=ax_leg.transAxes)
        ax_leg.add_patch(rect)

        # Descriptions
        descriptions = {
            'Certified': 'Certified\ndecoder ✓  network ✓',
            'Lucky':     'Lucky\ndecoder ✗  network ✓',
            'Rescue':    'Rescue\ndecoder ✓  network ✗',
            'Failed':    'Failed\ndecoder ✗  network ✗',
        }
        ax_leg.text(x + box_w + 0.01, 0.5, descriptions[sname],
                    transform=ax_leg.transAxes,
                    fontsize=6.5, va='center', ha='left',
                    color='#333333', linespacing=1.3)

    # Suptitle
    fig.suptitle(
        'Certification anatomy: every test point, decomposed by the bound',
        fontsize=10.5, fontweight='bold', y=0.95)

    fig.text(0.5, 0.90,
             'Each pixel = one test point.  '
             '10 rows = 10 classes.  '
             'Sorted left (most certified) → right (least certified) '
             'within each class.',
             ha='center', fontsize=7, color='#666666', style='italic')

    # Save
    save = 'fig_certification_anatomy.pdf'
    fig.savefig(save, bbox_inches='tight')
    fig.savefig(save.replace('.pdf', '.png'), dpi=250, bbox_inches='tight')
    print(f"\nSaved {save}")
    plt.close(fig)


if __name__ == '__main__':
    main()