#!/usr/bin/env python3
"""
Bound Landscape over Representation Space
=========================================

A standalone script that trains a small ResNet on CIFAR-10, performs a
cross-fit decomposition of the representation-level certificate, and renders a
"bound landscape" over a 2D atlas of the last hidden layer / gate code.

The landscape is a *visual diagnostic proxy* for the paper's decomposition:

    local bound proxy(x) ≈ local Q1(x) + local Q2(x) + local Q3(x)

where, for each held-out training point under cross-fitting,
  Q1 = 1[k-NN decoder in representation space gets the label wrong]
  Q2 = 1[decoder prediction != fold network prediction]
  Q3 = 1[fold network prediction != full network prediction]

These are then smoothed over a 2D atlas of the full model's final
representation to produce a topographic map:
  - valleys  -> clean local class geometry
  - ridges   -> class overlap / decoder failures
  - spikes   -> decoder-network disagreement
  - faults   -> fold/full instability

This follows the paper's interpretation that the certificate is controlled by
three terms: local class geometry, decoder-network agreement, and training
stability. The script uses the held-out fold indicators pointwise and smooths
those indicators over the atlas to obtain a local visualization.

Outputs:
  outputs/bound_landscape_resnet.png
  outputs/bound_landscape_resnet.pdf
  outputs/point_terms.npz

Dependencies:
  torch, torchvision, numpy, scipy, matplotlib, scikit-learn
  optional: umap-learn (falls back to PCA if unavailable)

Example:
  python bound_landscape_resnet.py --epochs-full 30 --epochs-fold 20 --folds 3 \
      --subset 15000 --k 5 --outdir outputs
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


# -----------------------------------------------------------------------------
# Config / utilities
# -----------------------------------------------------------------------------

CLASSES = ["plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
CLASS_COLORS = [
    '#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00',
    '#A65628', '#F781BF', '#999999', '#66C2A5', '#FC8D62'
]

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.6,
})

LANDSCAPE_CMAP = LinearSegmentedColormap.from_list(
    "bound_landscape",
    [
        "#0b3c5d",  # deep valley
        "#328cc1",
        "#d9e6f2",
        "#f6f3ef",
        "#f4a261",
        "#d1495b",
        "#7f0000",  # high ridge / spike
    ],
    N=256,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = F.relu(self.bn1(self.conv1(x)))
        pre = self.bn2(self.conv2(out)) + self.skip(x)
        return F.relu(pre), pre


class SmallResNet(nn.Module):
    """Compact CIFAR-style ResNet with last-block pre-activation access."""
    def __init__(self, width: int = 64, num_classes: int = 10):
        super().__init__()
        k = width
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(k)
        self.layer1 = nn.ModuleList([BasicBlock(k, k, 1), BasicBlock(k, k, 1)])
        self.layer2 = nn.ModuleList([BasicBlock(k, 2 * k, 2), BasicBlock(2 * k, 2 * k, 1)])
        self.layer3 = nn.ModuleList([BasicBlock(2 * k, 4 * k, 2), BasicBlock(4 * k, 4 * k, 1)])
        self.layer4 = nn.ModuleList([BasicBlock(4 * k, 8 * k, 2), BasicBlock(8 * k, 8 * k, 1)])
        self.fc = nn.Linear(8 * k, num_classes)

    def _run_layer(self, blocks: nn.ModuleList, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        pre_acts = []
        for block in blocks:
            x, pre = block(x)
            pre_acts.append(pre)
        return x, pre_acts

    def forward(self, x: torch.Tensor, return_repr: bool = False):
        x = F.relu(self.bn1(self.conv1(x)))
        x, _ = self._run_layer(self.layer1, x)
        x, _ = self._run_layer(self.layer2, x)
        x, _ = self._run_layer(self.layer3, x)
        x, pa4 = self._run_layer(self.layer4, x)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        logits = self.fc(features)
        if return_repr:
            last_pre = pa4[-1]  # [B, C, H, W]
            return logits, features, last_pre
        return logits


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


def make_transforms() -> Tuple[T.Compose, T.Compose]:
    normalize = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    tf_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])
    tf_eval = T.Compose([
        T.ToTensor(),
        normalize,
    ])
    return tf_train, tf_eval


def stratified_subset_indices(targets: np.ndarray, subset: int, seed: int) -> np.ndarray:
    n = len(targets)
    if subset <= 0 or subset >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    classes = np.unique(targets)
    chosen = []
    per_class = subset // len(classes)
    remainder = subset % len(classes)
    for i, c in enumerate(classes):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        take = per_class + (1 if i < remainder else 0)
        chosen.append(idx[:take])
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def make_stratified_folds(labels: np.ndarray, num_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold_id = np.empty(len(labels), dtype=np.int64)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        parts = np.array_split(idx, num_folds)
        for j, part in enumerate(parts):
            fold_id[part] = j
    return fold_id


# -----------------------------------------------------------------------------
# Training / extraction
# -----------------------------------------------------------------------------


def load_state_compat(model: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)



def train_model(
    model: nn.Module,
    train_ds: torch.utils.data.Dataset,
    train_indices: np.ndarray,
    device: torch.device,
    ckpt_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
) -> nn.Module:
    if ckpt_path.exists():
        print(f"[load] {ckpt_path}")
        load_state_compat(model, ckpt_path, device)
        return model.eval()

    subset = torch.utils.data.Subset(train_ds, train_indices.tolist())
    dl = torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    model.train().to(device)
    print(f"[train] {ckpt_path.name} on {len(train_indices)} samples for {epochs} epochs")
    for ep in range(1, epochs + 1):
        total = 0
        correct = 0
        loss_sum = 0.0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.item() * yb.size(0)
            total += yb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
        sched.step()
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"    ep {ep:3d} | loss {loss_sum / total:.4f} | acc {correct / total:.4f}")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    model.eval()
    return model


@torch.no_grad()
def extract_repr(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Dict[str, np.ndarray]:
    subset = torch.utils.data.Subset(dataset, indices.tolist())
    dl = torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(num_workers > 0),
    )

    model.eval().to(device)
    feats, gates, preds, labels, logits_all = [], [], [], [], []

    for xb, yb in dl:
        xb = xb.to(device, non_blocking=True)
        logits, features, last_pre = model(xb, return_repr=True)
        signs = (last_pre > 0).float()
        pooled = F.adaptive_avg_pool2d(signs, 2)
        gate = (pooled > 0.5).flatten(1).to(torch.uint8).cpu().numpy()

        feats.append(features.cpu().numpy())
        gates.append(gate)
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(yb.numpy())
        logits_all.append(logits.cpu().numpy())

    return {
        'features': np.concatenate(feats, axis=0),
        'gates': np.concatenate(gates, axis=0),
        'preds': np.concatenate(preds, axis=0),
        'labels': np.concatenate(labels, axis=0),
        'logits': np.concatenate(logits_all, axis=0),
    }


# -----------------------------------------------------------------------------
# Certificate ingredients
# -----------------------------------------------------------------------------


def knn_predict_chunked(
    ref_gates: np.ndarray,
    ref_labels: np.ndarray,
    query_gates: np.ndarray,
    k: int,
    chunk_size: int = 512,
) -> np.ndarray:
    """Chunked Hamming k-NN on binary gate codes."""
    ref = ref_gates.astype(np.float32)
    query = query_gates.astype(np.float32)
    preds = np.empty(len(query), dtype=np.int64)
    n_classes = int(ref_labels.max()) + 1

    for start in range(0, len(query), chunk_size):
        end = min(len(query), start + chunk_size)
        d = cdist(query[start:end], ref, metric='hamming')
        nn_idx = np.argpartition(d, kth=min(k - 1, d.shape[1] - 1), axis=1)[:, :k]
        nn_labels = ref_labels[nn_idx]
        for i in range(end - start):
            counts = np.bincount(nn_labels[i], minlength=n_classes)
            preds[start + i] = counts.argmax()
    return preds


@dataclass
class PointTerms:
    q1: np.ndarray
    q2: np.ndarray
    q3: np.ndarray
    labels: np.ndarray
    full_preds: np.ndarray
    fold_ids: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return self.q1 + self.q2 + self.q3


# -----------------------------------------------------------------------------
# Atlas + smoothing
# -----------------------------------------------------------------------------


def compute_atlas(gates: np.ndarray, features: np.ndarray, seed: int) -> np.ndarray:
    """2D embedding of the full model's representation.

    Uses UMAP on gate codes if available; otherwise falls back to PCA on the
    continuous last hidden layer.
    """
    try:
        from umap import UMAP  # type: ignore
        print("[atlas] using UMAP(metric='hamming') on gate codes")
        embedder = UMAP(
            n_neighbors=30,
            min_dist=0.08,
            metric='hamming',
            random_state=seed,
            low_memory=True,
        )
        xy = embedder.fit_transform(gates.astype(np.float32))
    except Exception as exc:
        print(f"[atlas] UMAP unavailable ({exc}); falling back to PCA on continuous features")
        feats = features.astype(np.float32)
        feats /= (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        xy = PCA(n_components=2, random_state=seed).fit_transform(feats)
    return xy.astype(np.float32)



def estimate_bandwidth(xy: np.ndarray, n_neighbors: int = 25) -> float:
    nn = NearestNeighbors(n_neighbors=min(n_neighbors, len(xy)), metric='euclidean')
    nn.fit(xy)
    dists, _ = nn.kneighbors(xy)
    # Skip the zero self-distance.
    if dists.shape[1] > 1:
        bw = np.median(dists[:, -1])
    else:
        bw = np.std(xy)
    return float(max(bw, 1e-3))



def smooth_over_grid(
    xy: np.ndarray,
    values: np.ndarray,
    grid_n: int = 220,
    neighbors: int = 64,
    bandwidth: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted local averaging from points to a dense grid.

    Returns Xg, Yg, smoothed_map, density_map.
    """
    x, y = xy[:, 0], xy[:, 1]
    pad_x = 0.06 * (x.max() - x.min() + 1e-6)
    pad_y = 0.06 * (y.max() - y.min() + 1e-6)
    xs = np.linspace(x.min() - pad_x, x.max() + pad_x, grid_n)
    ys = np.linspace(y.min() - pad_y, y.max() + pad_y, grid_n)
    Xg, Yg = np.meshgrid(xs, ys)
    grid_pts = np.stack([Xg.ravel(), Yg.ravel()], axis=1)

    nn = NearestNeighbors(n_neighbors=min(neighbors, len(xy)), metric='euclidean')
    nn.fit(xy)
    dists, idx = nn.kneighbors(grid_pts)

    if bandwidth is None:
        bandwidth = estimate_bandwidth(xy)
    weights = np.exp(-(dists ** 2) / (2.0 * bandwidth ** 2)) + 1e-12

    local_vals = values[idx]
    smoothed = (weights * local_vals).sum(axis=1) / weights.sum(axis=1)
    density = weights.mean(axis=1)

    Z = smoothed.reshape(grid_n, grid_n)
    D = density.reshape(grid_n, grid_n)
    return Xg, Yg, Z, D


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------


def plot_bound_landscape(
    xy: np.ndarray,
    labels: np.ndarray,
    terms: PointTerms,
    out_png: Path,
    out_pdf: Path,
) -> None:
    bw = estimate_bandwidth(xy, n_neighbors=25)
    Xg, Yg, Zq1, density = smooth_over_grid(xy, terms.q1.astype(np.float32), bandwidth=bw)
    _, _, Zq2, _ = smooth_over_grid(xy, terms.q2.astype(np.float32), bandwidth=bw)
    _, _, Zq3, _ = smooth_over_grid(xy, terms.q3.astype(np.float32), bandwidth=bw)
    Ztot = Zq1 + Zq2 + Zq3

    # Mask regions far from the data manifold so the map has real "terrain" edges.
    density_thr = np.quantile(density[density > 0], 0.18)
    mask = density < density_thr
    Ztot = np.ma.masked_where(mask, Ztot)
    Zq1 = np.ma.masked_where(mask, Zq1)
    Zq2 = np.ma.masked_where(mask, Zq2)
    Zq3 = np.ma.masked_where(mask, Zq3)

    fig = plt.figure(figsize=(10.5, 7.8))
    gs = gridspec.GridSpec(3, 2, figure=fig, width_ratios=[2.35, 1.0], wspace=0.18, hspace=0.18)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_q1 = fig.add_subplot(gs[0, 1])
    ax_q2 = fig.add_subplot(gs[1, 1])
    ax_q3 = fig.add_subplot(gs[2, 1])

    levels_total = np.linspace(float(np.nanmin(Ztot)), float(np.nanmax(Ztot)), 15)
    cf = ax_main.contourf(Xg, Yg, Ztot, levels=levels_total, cmap=LANDSCAPE_CMAP, antialiased=True)
    ax_main.contour(Xg, Yg, Ztot, levels=levels_total, colors='k', linewidths=0.35, alpha=0.45)

    # Faint class scatter over the terrain.
    for c in range(10):
        m = labels == c
        ax_main.scatter(xy[m, 0], xy[m, 1], s=5, c=CLASS_COLORS[c], alpha=0.18,
                        edgecolors='none', rasterized=True)

    # Emphasize pointwise fold/full instability as fault markers.
    unstable = terms.q3.astype(bool)
    if unstable.any():
        ax_main.scatter(xy[unstable, 0], xy[unstable, 1], s=10, marker='x',
                        c='black', alpha=0.45, linewidths=0.5, rasterized=True,
                        label='pointwise $Q_3=1$')

    ax_main.set_title('Bound landscape over representation space', fontweight='bold')
    ax_main.set_xlabel('atlas dim 1')
    ax_main.set_ylabel('atlas dim 2')
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    for sp in ax_main.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(cf, ax=ax_main, fraction=0.045, pad=0.02)
    cb.set_label(r'local bound proxy $\approx Q_1 + Q_2 + Q_3$')
    cb.outline.set_linewidth(0.4)

    def small_panel(ax, Z, title, term_name):
        lv = np.linspace(float(np.nanmin(Z)), float(np.nanmax(Z)), 12)
        ax.contourf(Xg, Yg, Z, levels=lv, cmap=LANDSCAPE_CMAP)
        ax.contour(Xg, Yg, Z, levels=lv, colors='k', linewidths=0.25, alpha=0.3)
        ax.scatter(xy[:, 0], xy[:, 1], s=3, c='k', alpha=0.07, edgecolors='none', rasterized=True)
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.text(0.02, 0.04, term_name, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=8, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='0.85'))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

    small_panel(ax_q1, Zq1, 'Local class geometry', r'$Q_1$')
    small_panel(ax_q2, Zq2, 'Decoder–network gap', r'$Q_2$')
    small_panel(ax_q3, Zq3, 'Fold/full instability', r'$Q_3$')

    mean_q1 = float(np.mean(terms.q1))
    mean_q2 = float(np.mean(terms.q2))
    mean_q3 = float(np.mean(terms.q3))
    mean_tot = float(np.mean(terms.total))

    summary = (
        f"Global means:  Q1={mean_q1:.3f}   Q2={mean_q2:.3f}   Q3={mean_q3:.3f}   "
        f"proxy total={mean_tot:.3f}"
    )
    fig.text(0.06, 0.02, summary, fontsize=9)
    fig.suptitle(
        'Valleys indicate locally certifiable regions; ridges and spikes indicate where the representation-level\n'
        'certificate pays cost through label mixing, decoder disagreement, or retraining instability.',
        fontsize=11,
        y=0.995,
    )

    class_handles = [
        Line2D([0], [0], marker='o', color='w', label=CLASSES[c], markerfacecolor=CLASS_COLORS[c],
               markersize=5, alpha=0.85)
        for c in range(10)
    ]
    ax_q1.legend(handles=class_handles, ncol=2, loc='upper right', frameon=True, framealpha=0.9,
                 edgecolor='#dddddd', fontsize=6)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[save] {out_png}")
    print(f"[save] {out_pdf}")


# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bound landscape over representation space for a CIFAR ResNet")
    p.add_argument('--data-root', type=str, default='./data')
    p.add_argument('--outdir', type=str, default='outputs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--subset', type=int, default=15000,
                   help='Stratified training subset size used for cross-fit landscape. 0 = full CIFAR-10 train set.')
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--epochs-full', type=int, default=30)
    p.add_argument('--epochs-fold', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--force-retrain', action='store_true')
    return p



def maybe_remove(path: Path, cond: bool) -> None:
    if cond and path.exists():
        path.unlink()



def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[device] {device}")
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    outdir = Path(args.outdir)
    ckpt_dir = outdir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tf_train, tf_eval = make_transforms()
    train_aug = torchvision.datasets.CIFAR10(args.data_root, train=True, download=True, transform=tf_train)
    train_eval = torchvision.datasets.CIFAR10(args.data_root, train=True, download=False, transform=tf_eval)
    targets = np.array(train_eval.targets)

    subset_idx = stratified_subset_indices(targets, args.subset, args.seed)
    subset_labels = targets[subset_idx]
    fold_ids = make_stratified_folds(subset_labels, args.folds, args.seed)

    print(f"[data] using {len(subset_idx)} training points for the landscape")
    fold_sizes = [int((fold_ids == j).sum()) for j in range(args.folds)]
    print(f"[data] fold sizes: {fold_sizes}")

    # ---------------- full model ----------------
    full_ckpt = ckpt_dir / f'full_width{args.width}_subset{len(subset_idx)}_seed{args.seed}.pt'
    maybe_remove(full_ckpt, args.force_retrain)
    full_model = SmallResNet(width=args.width).to(device)
    full_model = train_model(
        full_model,
        train_aug,
        subset_idx,
        device,
        full_ckpt,
        epochs=args.epochs_full,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )

    full_repr = extract_repr(
        full_model,
        train_eval,
        subset_idx,
        device,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )
    full_train_acc = float(np.mean(full_repr['preds'] == full_repr['labels']))
    print(f"[full] subset training accuracy = {full_train_acc:.4f}")

    # ---------------- fold models + pointwise terms ----------------
    N = len(subset_idx)
    q1 = np.zeros(N, dtype=np.float32)
    q2 = np.zeros(N, dtype=np.float32)
    q3 = np.zeros(N, dtype=np.float32)

    for fold in range(args.folds):
        held_mask = (fold_ids == fold)
        ref_mask = ~held_mask
        held_local = np.where(held_mask)[0]
        ref_local = np.where(ref_mask)[0]
        held_indices = subset_idx[held_local]
        ref_indices = subset_idx[ref_local]

        fold_ckpt = ckpt_dir / (
            f'fold{fold}_width{args.width}_subset{len(subset_idx)}_seed{args.seed}.pt'
        )
        maybe_remove(fold_ckpt, args.force_retrain)

        fold_model = SmallResNet(width=args.width).to(device)
        fold_model = train_model(
            fold_model,
            train_aug,
            ref_indices,
            device,
            fold_ckpt,
            epochs=args.epochs_fold,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
        )

        ref_repr = extract_repr(
            fold_model,
            train_eval,
            ref_indices,
            device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        held_repr = extract_repr(
            fold_model,
            train_eval,
            held_indices,
            device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )

        decoder_pred = knn_predict_chunked(
            ref_repr['gates'], ref_repr['labels'], held_repr['gates'], k=args.k
        )
        fold_pred = held_repr['preds']
        full_pred = full_repr['preds'][held_local]
        y = held_repr['labels']

        q1[held_local] = (decoder_pred != y).astype(np.float32)
        q2[held_local] = (decoder_pred != fold_pred).astype(np.float32)
        q3[held_local] = (fold_pred != full_pred).astype(np.float32)

        print(
            f"[fold {fold}] Q1={q1[held_local].mean():.4f} | "
            f"Q2={q2[held_local].mean():.4f} | "
            f"Q3={q3[held_local].mean():.4f}"
        )

    terms = PointTerms(
        q1=q1,
        q2=q2,
        q3=q3,
        labels=full_repr['labels'],
        full_preds=full_repr['preds'],
        fold_ids=fold_ids,
    )

    # ---------------- atlas and final plot ----------------
    xy = compute_atlas(full_repr['gates'], full_repr['features'], args.seed)

    out_png = outdir / 'bound_landscape_resnet.png'
    out_pdf = outdir / 'bound_landscape_resnet.pdf'
    plot_bound_landscape(xy, full_repr['labels'], terms, out_png, out_pdf)

    np.savez_compressed(
        outdir / 'point_terms.npz',
        xy=xy,
        labels=full_repr['labels'],
        full_preds=full_repr['preds'],
        gates=full_repr['gates'],
        features=full_repr['features'],
        q1=q1,
        q2=q2,
        q3=q3,
        fold_ids=fold_ids,
        subset_idx=subset_idx,
    )
    print(f"[save] {outdir / 'point_terms.npz'}")

    print("\nDone.")


if __name__ == '__main__':
    main()
