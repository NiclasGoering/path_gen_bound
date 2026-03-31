#!/usr/bin/env python3
"""
Double Descent × Representation-Level Certificate
===================================================

Reproduces model-wise double descent (Nakkiran et al., 2021) and
evaluates the cross-fit k-NN certificate on both gate codes (Hamming)
and continuous last-layer features (L2) for each model width.

Settings (from Nakkiran et al.):
  - PreActivation ResNet18, width multiplier k in {1,2,3,4,5,6,8,10,12,16,20,24,32,44,64}
  - CIFAR-10 with 15% label noise
  - Adam, lr=1e-4, no weight decay
  - 4000 epochs, batch size 128
  - Data augmentation: random crop 32 with padding 4, random horizontal flip
  - Cross-fit: J=5 folds, K={1,3,5}, delta=0.05

Outputs: results/double_descent_results.json
"""

import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from collections import defaultdict

# ── Config ──────────────────────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
PIN_MEMORY = True

# Nakkiran et al. settings
LABEL_NOISE = 0.15
LR = 1e-4
EPOCHS = 500 #4000
BATCH_SIZE = 128
NUM_CLASSES = 10

# Widths to sweep — dense near interpolation threshold, sparser at extremes
WIDTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 44, 64]

# Cross-fit certificate settings
J_FOLDS = 5
K_NEIGHBOURS = [1, 3, 5]
DELTA = 0.05

# Checkpointing (paths relative to this file so cwd does not matter)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(_SCRIPT_DIR, "results")
CHECKPOINT_DIR = os.path.join(_SCRIPT_DIR, "checkpoints")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def _save_state_dict(path, state_dict):
    """Persist weights; create parent dir first (torch.save fails if it is missing)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(state_dict, path)

# Epochs at which to snapshot for epoch-wise analysis
SNAPSHOT_EPOCHS = [1, 5, 10, 25, 50, 100, 200, 500] #[ 1000, 2000, 3000, 4000]


# ── PreActivation ResNet18 (CIFAR variant) ──────────────────────────

class PreActBlock(nn.Module):
    """Pre-activation BasicBlock: BN → ReLU → Conv → BN → ReLU → Conv."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1,
                                     stride=stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        out = self.conv2(out)
        return out + shortcut


class PreActResNet18(nn.Module):
    """PreActivation ResNet18 with configurable width k.
    Layer widths: [k, 2k, 4k, 8k]. For k=64 this is standard ResNet18.
    """
    def __init__(self, k=64, num_classes=10):
        super().__init__()
        self.k = k
        # Initial conv — CIFAR variant: 3x3, no maxpool
        self.conv1 = nn.Conv2d(3, k, 3, stride=1, padding=1, bias=False)

        self.layer1 = self._make_layer(k, k, 2, stride=1)
        self.layer2 = self._make_layer(k, 2*k, 2, stride=2)
        self.layer3 = self._make_layer(2*k, 4*k, 2, stride=2)
        self.layer4 = self._make_layer(4*k, 8*k, 2, stride=2)

        self.bn_final = nn.BatchNorm2d(8*k)
        self.linear = nn.Linear(8*k, num_classes)

        self._num_params = sum(p.numel() for p in self.parameters())

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(PreActBlock(in_ch, out_ch, s))
            in_ch = out_ch
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.relu(self.bn_final(out))
        out = F.adaptive_avg_pool2d(out, 1)
        features = out.view(out.size(0), -1)  # [B, 8k]
        logits = self.linear(features)
        if return_features:
            return logits, features
        return logits

    @property
    def num_params(self):
        return self._num_params


# ── Data ────────────────────────────────────────────────────────────

def get_cifar10(label_noise=0.15):
    """Load CIFAR-10 with label noise and data augmentation."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train)
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test)

    # Apply label noise — fixed seed for reproducibility across widths
    n = len(train_set.targets)
    rng = np.random.RandomState(42)
    noise_mask = rng.rand(n) < label_noise
    noisy_labels = np.array(train_set.targets)
    noisy_labels[noise_mask] = rng.randint(0, NUM_CLASSES, noise_mask.sum())
    train_set.targets = noisy_labels.tolist()

    # Also need a "clean eval" version of train set (no augmentation)
    train_set_eval = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=False, transform=transform_test)
    train_set_eval.targets = noisy_labels.tolist()  # same noisy labels

    return train_set, train_set_eval, test_set, noisy_labels


# ── Training ────────────────────────────────────────────────────────

def train_model(model, train_set, epochs, snapshot_epochs=None):
    """Train with Adam, lr=1e-4, for the given number of epochs.
    Returns dict of epoch -> state_dict for snapshot epochs.
    """
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
                        persistent_workers=True, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    model.to(DEVICE)
    model.train()

    snapshots = {}
    snapshot_set = set(snapshot_epochs or [])

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

        if epoch in snapshot_set:
            snapshots[epoch] = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
            train_acc = correct / total
            train_loss = total_loss / total
            print(f"    Epoch {epoch:4d}: train_loss={train_loss:.4f} "
                  f"train_acc={train_acc:.4f}")

    return snapshots


@torch.no_grad()
def evaluate(model, dataset):
    """Return (loss, accuracy, predictions) on a dataset."""
    loader = DataLoader(dataset, batch_size=512, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    model.eval()
    model.to(DEVICE)
    total_loss = 0.0
    all_preds = []
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction='sum')
        total_loss += loss.item()
        preds = logits.argmax(1)
        all_preds.append(preds.cpu())
        correct += (preds == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total, torch.cat(all_preds).numpy()


# ── Feature extraction ──────────────────────────────────────────────

@torch.no_grad()
def extract_features(model, dataset):
    """Extract last-layer features and gate codes for all points.

    Returns:
        continuous: np.ndarray [N, 8k] — last-layer activations (post-ReLU, pre-linear)
        gate_codes: np.ndarray [N, 8k] — binary {0,1} sign of activations
        logits_all: np.ndarray [N, C] — model logits
    """
    loader = DataLoader(dataset, batch_size=512, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    model.eval()
    model.to(DEVICE)
    cont_list, gate_list, logit_list = [], [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        logits, features = model(x, return_features=True)
        # features are post-ReLU (from F.relu(self.bn_final(out)))
        # so gate code = (features > 0).  But after ReLU, negative values
        # are already zeroed.  We use the sign of the pre-ReLU output instead.
        # Actually, features ARE post-ReLU, so gate = (features > 0) is correct.
        cont_list.append(features.cpu().numpy())
        gate_list.append((features > 0).cpu().numpy().astype(np.uint8))
        logit_list.append(logits.cpu().numpy())
    return (np.concatenate(cont_list),
            np.concatenate(gate_list),
            np.concatenate(logit_list))


# ── Cross-fit k-NN certificate ──────────────────────────────────────

def kl_div(q, p):
    """Binary KL divergence kl(q || p)."""
    if q <= 0:
        return -math.log(1 - p) if p < 1 else float('inf')
    if q >= 1:
        return -math.log(p) if p > 0 else float('inf')
    if p <= 0 or p >= 1:
        return float('inf')
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def kl_inv_upper(q, c, tol=1e-8):
    """Upper inverse of binary KL: largest p in [q,1] with kl(q||p) <= c."""
    if c <= 0:
        return q
    lo, hi = q, 1.0 - tol
    for _ in range(64):
        mid = (lo + hi) / 2
        if kl_div(q, mid) <= c:
            lo = mid
        else:
            hi = mid
    return lo


def hamming_knn_preds(query_gates, ref_gates, ref_labels, k, num_classes=10):
    """Batched Hamming k-NN. Returns predictions for each query.
    Uses uint8 gate codes, computes Hamming via XOR + popcount.
    Fully vectorised with chunking to control memory.
    """
    n_query = query_gates.shape[0]
    n_ref = ref_gates.shape[0]
    preds = np.empty(n_query, dtype=np.int64)

    # Process in chunks to avoid OOM on large reference sets
    chunk_size = 512
    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        # [chunk, 1, D] XOR [1, n_ref, D] → [chunk, n_ref, D]
        q = query_gates[start:end][:, None, :]  # [C, 1, D]
        r = ref_gates[None, :, :]                # [1, N, D]
        # Hamming distance via XOR + sum
        dists = np.bitwise_xor(q, r).sum(axis=2)  # [C, N]

        # Get k nearest for each query
        if k >= n_ref:
            topk_idx = np.arange(n_ref)[None, :].repeat(end - start, axis=0)
        else:
            topk_idx = np.argpartition(dists, k, axis=1)[:, :k]

        for i in range(end - start):
            labels = ref_labels[topk_idx[i]]
            counts = np.bincount(labels, minlength=num_classes)
            preds[start + i] = counts.argmax()

    return preds


def l2_knn_preds(query_feats, ref_feats, ref_labels, k, num_classes=10):
    """Batched L2 k-NN predictions. Chunked for memory."""
    n_query = query_feats.shape[0]
    preds = np.empty(n_query, dtype=np.int64)
    chunk_size = 512

    # Precompute ref norms
    ref_sq = (ref_feats ** 2).sum(axis=1)  # [N]

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        q = query_feats[start:end]  # [C, D]
        # L2 dist^2 = ||q||^2 + ||r||^2 - 2 q·r
        q_sq = (q ** 2).sum(axis=1, keepdims=True)  # [C, 1]
        dists = q_sq + ref_sq[None, :] - 2 * q @ ref_feats.T  # [C, N]

        if k >= ref_feats.shape[0]:
            topk_idx = np.arange(ref_feats.shape[0])[None, :].repeat(
                end - start, axis=0)
        else:
            topk_idx = np.argpartition(dists, k, axis=1)[:, :k]

        for i in range(end - start):
            labels = ref_labels[topk_idx[i]]
            counts = np.bincount(labels, minlength=num_classes)
            preds[start + i] = counts.argmax()

    return preds


def cross_fit_certificate(cont_feats, gate_codes, labels, net_preds,
                          folds, k_values, delta=0.05):
    """Run the full cross-fit certificate for both representations.

    Args:
        cont_feats: [N, D] continuous features
        gate_codes: [N, D] binary gate codes
        labels: [N] true labels (noisy)
        net_preds: [N] network predictions
        folds: list of J arrays, each containing fold indices
        k_values: list of k values to try
        delta: confidence parameter

    Returns:
        dict with all certificate quantities
    """
    J = len(folds)
    n = len(labels)
    K_set = k_values

    results = {
        'gate': defaultdict(dict),
        'continuous': defaultdict(dict),
    }

    for repr_name, knn_fn, feats in [
        ('gate', hamming_knn_preds, gate_codes),
        ('continuous', l2_knn_preds, cont_feats),
    ]:
        for k in K_set:
            fold_R = []
            fold_D = []
            fold_E = []  # fold-full disagreement (need full-data preds)

            for j, fold_idx in enumerate(folds):
                # Complement indices
                complement_mask = np.ones(n, dtype=bool)
                complement_mask[fold_idx] = False
                comp_idx = np.where(complement_mask)[0]

                # Reference set: complement features and labels
                ref_feats_j = feats[comp_idx]
                ref_labels_j = labels[comp_idx]

                # Query set: fold features
                query_feats_j = feats[fold_idx]
                query_labels_j = labels[fold_idx]
                query_net_preds_j = net_preds[fold_idx]

                # k-NN predictions on fold
                decoder_preds = knn_fn(query_feats_j, ref_feats_j,
                                       ref_labels_j, k)

                # R_hat: decoder error
                n_j = len(fold_idx)
                R_hat = (decoder_preds != query_labels_j).mean()
                # D_hat: decoder-network disagreement
                D_hat = (decoder_preds != query_net_preds_j).mean()

                fold_R.append(R_hat)
                fold_D.append(D_hat)

            # Compute bounds
            best_bound_decoder = float('inf')
            best_bound_network = float('inf')

            for j, fold_idx in enumerate(folds):
                n_j = len(fold_idx)
                # Decoder bound (Theorem 1)
                c1 = (math.log(len(K_set) * J / delta) +
                      math.log(n_j + 1)) / n_j
                bound_R = kl_inv_upper(fold_R[j], c1)

                # Network bound (Theorem 2)
                c2 = (math.log(2 * len(K_set) * J / delta) +
                      math.log(n_j + 1)) / n_j
                bound_R2 = kl_inv_upper(fold_R[j], c2)
                bound_D2 = kl_inv_upper(fold_D[j], c2)
                bound_net_j = bound_R2 + bound_D2

                best_bound_decoder = min(best_bound_decoder, bound_R)
                best_bound_network = min(best_bound_network, bound_net_j)

            # Also compute weighted average version
            weighted_decoder = 0.0
            weighted_network = 0.0
            agg_R = 0.0
            agg_D = 0.0
            for j, fold_idx in enumerate(folds):
                n_j = len(fold_idx)
                w = n_j / n
                c1 = (math.log(len(K_set) * J / delta) +
                      math.log(n_j + 1)) / n_j
                c2 = (math.log(2 * len(K_set) * J / delta) +
                      math.log(n_j + 1)) / n_j
                weighted_decoder += w * kl_inv_upper(fold_R[j], c1)
                weighted_network += w * (kl_inv_upper(fold_R[j], c2) +
                                         kl_inv_upper(fold_D[j], c2))
                agg_R += w * fold_R[j]
                agg_D += w * fold_D[j]

            results[repr_name][k] = {
                'fold_R': fold_R,
                'fold_D': fold_D,
                'agg_R': agg_R,
                'agg_D': agg_D,
                'best_bound_decoder': best_bound_decoder,
                'best_bound_network': best_bound_network,
                'weighted_bound_decoder': weighted_decoder,
                'weighted_bound_network': weighted_network,
            }

    return results


# ── Main pipeline ───────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        # H100 optimisations
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

    # Load data
    print("Loading CIFAR-10 with 15% label noise...")
    train_set, train_set_eval, test_set, noisy_labels = get_cifar10(LABEL_NOISE)
    labels_np = np.array(noisy_labels)

    # Create fixed folds (deterministic)
    n = len(train_set)
    fold_rng = np.random.RandomState(123)
    perm = fold_rng.permutation(n)
    fold_size = n // J_FOLDS
    folds = []
    for j in range(J_FOLDS):
        start = j * fold_size
        end = start + fold_size if j < J_FOLDS - 1 else n
        folds.append(perm[start:end])

    all_results = {}

    for width_k in WIDTHS:
        print(f"\n{'='*60}")
        print(f"Width k={width_k}")
        print(f"{'='*60}")

        model = PreActResNet18(k=width_k, num_classes=NUM_CLASSES)
        n_params = model.num_params
        print(f"  Parameters: {n_params:,}")

        # Check for existing checkpoint
        ckpt_path = os.path.join(CHECKPOINT_DIR,
                                 f"preact_resnet18_k{width_k}_ep{EPOCHS}.pt")
        if os.path.exists(ckpt_path):
            print(f"  Loading checkpoint from {ckpt_path}")
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE,
                                             weights_only=True))
            model.to(DEVICE)
            snapshots = {}  # won't have snapshots if loading final
        else:
            # Train
            t0 = time.time()
            snapshots = train_model(model, train_set, EPOCHS, SNAPSHOT_EPOCHS)
            t_train = time.time() - t0
            print(f"  Training time: {t_train:.1f}s")

            # Save final checkpoint
            _save_state_dict(ckpt_path, model.state_dict())

        # Evaluate
        train_loss, train_acc, train_preds = evaluate(model, train_set_eval)
        test_loss, test_acc, test_preds = evaluate(model, test_set)
        train_err = 1.0 - train_acc
        test_err = 1.0 - test_acc
        print(f"  Train error: {train_err:.4f}  Test error: {test_err:.4f}")

        # Extract features (on eval version of train set — no augmentation)
        print("  Extracting features...")
        cont_feats, gate_codes, logits_all = extract_features(
            model, train_set_eval)

        # Run cross-fit certificate
        # We need to retrain on complements for true cross-fit.
        # For the full pipeline, we train J models. But this is expensive.
        # APPROXIMATION for the sweep: use the full model's features
        # (this gives an optimistic estimate of R_hat but is standard
        # for a first-pass analysis. The proper cross-fit is run for
        # the final table in the paper.)
        #
        # For a proper cross-fit: train J models each missing one fold.
        # We do this properly here since it's the paper's main claim.

        print("  Running proper cross-fit (training fold models)...")
        fold_results_proper = run_proper_crossfit(
            width_k, train_set, train_set_eval, labels_np, folds)

        # Also extract full-model features for stability diagnostics
        # (E_hat: fold-full disagreement)
        full_preds = train_preds  # predictions from full model

        # Collect results
        width_result = {
            'width_k': width_k,
            'num_params': n_params,
            'train_error': float(train_err),
            'test_error': float(test_err),
            'train_loss': float(train_loss),
            'test_loss': float(test_loss),
            'certificate': fold_results_proper,
        }

        all_results[f"k={width_k}"] = width_result

        # Save incrementally
        with open(os.path.join(SAVE_DIR, "double_descent_results.json"),
                  "w") as f:
            json.dump(all_results, f, indent=2, default=_json_default)

        print(f"  Saved results for k={width_k}")

    print("\n\nDone! Results saved to results/double_descent_results.json")


def run_proper_crossfit(width_k, train_set, train_set_eval, labels_np, folds):
    """Train J fold models and compute the proper cross-fit certificate."""
    n = len(labels_np)
    J = len(folds)

    # Storage for per-fold quantities
    all_cont_feats = np.zeros((n,), dtype=object)  # will fill per-point
    all_gate_codes = np.zeros((n,), dtype=object)
    all_fold_preds = np.zeros(n, dtype=np.int64)

    # We need per-point features from the model trained WITHOUT that
    # point's fold. So we train J models.

    fold_decoder_R_gate = {k: [] for k in K_NEIGHBOURS}
    fold_decoder_D_gate = {k: [] for k in K_NEIGHBOURS}
    fold_decoder_R_cont = {k: [] for k in K_NEIGHBOURS}
    fold_decoder_D_cont = {k: [] for k in K_NEIGHBOURS}

    for j, fold_idx in enumerate(folds):
        print(f"    Fold {j+1}/{J}...")
        complement_mask = np.ones(n, dtype=bool)
        complement_mask[fold_idx] = False
        comp_idx = np.where(complement_mask)[0]

        # Train fold model
        fold_model = PreActResNet18(k=width_k, num_classes=NUM_CLASSES)

        ckpt_fold = os.path.join(CHECKPOINT_DIR,
                                 f"preact_resnet18_k{width_k}_fold{j}.pt")
        if os.path.exists(ckpt_fold):
            fold_model.load_state_dict(
                torch.load(ckpt_fold, map_location=DEVICE, weights_only=True))
            fold_model.to(DEVICE)
        else:
            comp_dataset = Subset(train_set, comp_idx.tolist())
            train_model(fold_model, comp_dataset, EPOCHS,
                        snapshot_epochs=[EPOCHS])
            _save_state_dict(ckpt_fold, fold_model.state_dict())

        # Extract features from fold model on ALL train points (eval mode)
        cont_j, gate_j, logits_j = extract_features(fold_model, train_set_eval)
        preds_j = logits_j.argmax(axis=1)

        # Reference set: complement points
        ref_cont = cont_j[comp_idx]
        ref_gate = gate_j[comp_idx]
        ref_labels = labels_np[comp_idx]

        # Query set: fold points
        query_cont = cont_j[fold_idx]
        query_gate = gate_j[fold_idx]
        query_labels = labels_np[fold_idx]
        query_net_preds = preds_j[fold_idx]

        for k in K_NEIGHBOURS:
            # Gate code k-NN
            gate_preds = hamming_knn_preds(query_gate, ref_gate,
                                           ref_labels, k)
            R_gate = float((gate_preds != query_labels).mean())
            D_gate = float((gate_preds != query_net_preds).mean())
            fold_decoder_R_gate[k].append(R_gate)
            fold_decoder_D_gate[k].append(D_gate)

            # Continuous k-NN
            cont_preds = l2_knn_preds(query_cont, ref_cont,
                                       ref_labels, k)
            R_cont = float((cont_preds != query_labels).mean())
            D_cont = float((cont_preds != query_net_preds).mean())
            fold_decoder_R_cont[k].append(R_cont)
            fold_decoder_D_cont[k].append(D_cont)

        # Clean up GPU memory
        del fold_model
        torch.cuda.empty_cache()

    # Compute bounds for each k, pick best
    results = {}
    for repr_name, fold_R_dict, fold_D_dict in [
        ('gate', fold_decoder_R_gate, fold_decoder_D_gate),
        ('continuous', fold_decoder_R_cont, fold_decoder_D_cont),
    ]:
        best_k_result = None
        best_bound = float('inf')

        for k in K_NEIGHBOURS:
            fold_R = fold_R_dict[k]
            fold_D = fold_D_dict[k]

            # Weighted average bounds
            weighted_decoder = 0.0
            weighted_network = 0.0
            agg_R = 0.0
            agg_D = 0.0

            for j, fold_idx in enumerate(folds):
                n_j = len(fold_idx)
                w = n_j / n
                c1 = (math.log(len(K_NEIGHBOURS) * J / DELTA) +
                      math.log(n_j + 1)) / n_j
                c2 = (math.log(2 * len(K_NEIGHBOURS) * J / DELTA) +
                      math.log(n_j + 1)) / n_j
                weighted_decoder += w * kl_inv_upper(fold_R[j], c1)
                weighted_network += w * (kl_inv_upper(fold_R[j], c2) +
                                         kl_inv_upper(fold_D[j], c2))
                agg_R += w * fold_R[j]
                agg_D += w * fold_D[j]

            if weighted_network < best_bound:
                best_bound = weighted_network
                best_k_result = {
                    'best_k': k,
                    'fold_R': fold_R,
                    'fold_D': fold_D,
                    'agg_R': float(agg_R),
                    'agg_D': float(agg_D),
                    'weighted_bound_decoder': float(weighted_decoder),
                    'weighted_bound_network': float(weighted_network),
                }

        results[repr_name] = best_k_result

    return results


def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


if __name__ == "__main__":
    main()