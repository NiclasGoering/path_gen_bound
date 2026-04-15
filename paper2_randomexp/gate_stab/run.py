"""
Sign-Code Erasure & Redundancy Experiment
==========================================

CONTEXT FOR CODEX:
This is part of a NeurIPS paper about the "sign code" theory of neural network
generalisation. The core finding is that overparameterised ReLU/SiLU/GELU networks
classify through binary sign patterns (which side of each neuron's hyperplane an
input falls on), NOT through continuous activation magnitudes.

The paper already establishes:
  - The sign-magnitude decomposition: h_j = S_j * M_j where S_j = sign(h_j)
  - Z_1: a "gate-domination score" showing when magnitudes become irrelevant
  - Sign-kNN tracks full network accuracy in the overparameterised regime
  - Destroying signs kills accuracy; destroying magnitudes preserves it

WHAT THIS EXPERIMENT DOES:
Tests whether wider networks have REDUNDANT sign codes (like error-correcting
codes) vs just having MORE sign bits. If the sign code is redundant, then randomly
erasing a large fraction of bits should still allow correct classification for
wide networks, but not for narrow ones.

This would resolve the overparameterisation puzzle: extra parameters don't add
fragile fitting capacity — they add redundant corroborating bits to a discrete
class code.

MEASUREMENTS:
For each trained model (depth x width), we compute:

1. SIGN-CODE ERASURE ROBUSTNESS
   - Extract last-layer sign code S(x) ∈ {-1,+1}^{d_L} for all train & test points
   - For each erasure fraction p in [0, 0.05, ..., 0.9]:
     - Randomly zero out fraction p of sign bits (set to 0, not flip)
     - Run kNN (k=5) on erased sign codes: train codes as bank, test codes as queries
     - Use normalised Hamming distance on non-erased bits only
     - Average accuracy over 10 random erasure masks
   - Record: accuracy vs erasure fraction curve

2. PROTOTYPE CODE MARGIN (Γ_code)
   - For each class c, compute prototype: μ_c = E[S(x) | y=c] ∈ [-1,+1]^{d_L}
     (average sign code over training points of class c)
   - Inter-class separation: Δ_inter = min_{c≠c'} ||μ_c - μ_{c'}||_1
     (L1 distance between closest class prototypes)
   - Intra-class radius: R_intra = max_c E[||S(x) - sign(μ_c)||_0 | y=c]
     (average Hamming distance from points to their binarised class prototype)
   - Code margin: Γ_code = Δ_inter - 2*R_intra
   - Also compute Γ_code / d_L (normalised by code length)

3. Z_code (CODE-DOMINATION SCORE)
   - For each test point x with true label y:
     - G_{y,c}(x) = <S(x), μ_y - μ_c> for each competitor class c
     - δ_{y,c} = (1/D) * E[G_{y,c} | Y=y]  (per-bit expected margin)
     - σ²_{y,c} = (1/D) * Σ_j Var(X_j^{y,c} | Y=y)
     - Z_code(x) = sqrt(D) * min_{c≠y} δ_{y,c} / σ_{y,c}
   - Report median Z_code over test set

4. DISTINCT SIGN CODES
   - Count number of unique sign codes on training set
   - This measures when injectivity saturates (every point gets its own code)

5. STANDARD METRICS
   - Train/test accuracy of the full network
   - Sign-kNN test accuracy (no erasure) — kNN on full sign codes, train bank, test queries
   - These let us verify the sign code story holds before testing erasure

ARCHITECTURE:
Standard feedforward network:
  x -> flatten -> Linear(d_in, width) -> SiLU -> Linear(width, width) -> SiLU -> ... -> Linear(width, 10)
Number of hidden layers = depth. All hidden layers have the same width.
SiLU activation (sign-preserving: sign(SiLU(z)) = sign(z)).

SIGN CODE EXTRACTION:
For each hidden layer ℓ, the sign code is S^(ℓ)(x) = sign(h^(ℓ)(x)) where h^(ℓ) = SiLU(z^(ℓ)).
Since SiLU is sign-preserving, this equals sign(z^(ℓ)) = sign(W^(ℓ) h^(ℓ-1) + b^(ℓ)).
We extract ONLY the LAST hidden layer's sign code for this experiment (d_L = width bits).

PARALLELISATION:
- 3 GPUs available: cuda:0, cuda:1, cuda:2
- Each (depth, width) combo is one job
- Use multiprocessing: maintain a pool of 3 workers, one per GPU
- Each worker trains one model, extracts sign codes, runs all analyses, saves results
- Main process collects results and generates figures

TRAINING DETAILS:
- Dataset: CIFAR-10, standard torchvision transforms (normalize to mean/std)
- No data augmentation (this is a theory paper, clean setup)
- Adam optimiser, lr=0.001, no weight decay, 200 epochs
- Cross-entropy loss
- Batch size 256
- Fixed seed per job: seed = 42 + depth * 100 + width (reproducible but varied)

OUTPUT:
1. results.json — all scalar metrics for every (depth, width) combo
2. A multi-panel figure (saved as PDF):

   Panel (a): Heatmap of test accuracy (depth x width)
   Panel (b): Heatmap of Γ_code / d_L (normalised code margin, depth x width)
   Panel (c): Heatmap of "critical erasure rate" — the largest erasure fraction p
              at which sign-kNN test accuracy stays above (full_sign_knn_acc - 0.05)
              i.e., how much erasure the model tolerates before losing 5% accuracy
   Panel (d): Erasure curves for fixed depth=8, all widths overlaid
              (x-axis: erasure fraction, y-axis: sign-kNN test accuracy)
   Panel (e): Distinct training sign codes / n vs width, for a few fixed depths
              with a vertical line where injectivity saturates
   Panel (f): Z_code median heatmap (depth x width)

REFERENCE CODE PATTERNS:
You can look at existing code in sibling directories for patterns. The Z_1
computation, sign-code extraction, and kNN already exist. Key references:

- The sign code of a SiLU network is sign(h) where h = SiLU(W @ h_prev + b).
  Equivalently sign(z) where z = W @ h_prev + b (the pre-activation).
- For kNN in Hamming space: use (S_train != S_test).float().mean(dim=-1) as distance.
  With erasure: mask out erased dimensions, compute Hamming on remaining dims only.
- The "gate-kNN" in existing code uses leave-one-out on training set. HERE we want
  train-to-test: bank = training sign codes, queries = test sign codes. This gives
  actual test-time generalisation of the sign code.

IMPORTANT NUMERICAL NOTES:
- Sign codes should be stored as int8 (+1/-1) to save memory. For width=2048 and
  50K points, that's ~100MB per model — fits in GPU memory.
- For the distinct sign code count, hash each sign code vector (e.g., convert to
  bytes and use a set). Don't try to build a 50K x 50K distance matrix.
- For kNN with erasure, compute distances in batches (e.g., 256 test points at a time
  vs all 50K training points) to avoid OOM. Use the GPU for the distance computation.
- When computing prototypes μ_c, keep them in float32 (they're averages of ±1 vectors).
  For Δ_inter, use L1 distance on the float prototypes.
  For R_intra, compare sign(μ_c) (binarised prototype) to each point's sign code.

IMPLEMENTATION STRUCTURE:
1. Load config from config.yaml
2. Create job list: all (depth, width) combos
3. Define train_and_analyse(depth, width, gpu_id) that:
   a. Builds and trains the FFNN
   b. Extracts last-layer sign codes for train and test sets
   c. Computes all metrics (erasure, prototype, Z_code, distinct codes, kNN)
   d. Returns a dict of all results
4. Use torch.multiprocessing with spawn, 3 workers, round-robin GPU assignment
5. Collect all results, save to JSON
6. Generate the figure

Please implement this fully. The code should be runnable as:
  python run_erasure_experiment.py --config config.yaml

Make it robust: catch OOM errors and skip that (depth, width) combo with a warning.
Log progress to stdout with timestamps.
"""

import os
import sys
import json
import time
import math
import yaml
import argparse
import warnings
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import LogLocator

# ============================================================
# 1. FFNN Architecture
# ============================================================

def build_activation(name):
    """Construct an activation module from config."""
    name = name.lower()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {name}")


class FFNN(nn.Module):
    """
    Feedforward neural network with SiLU activation.
    Input: flattened CIFAR-10 image (3*32*32 = 3072)
    Hidden layers: `depth` layers, each of `width` neurons, SiLU activation
    Output: 10 logits (no activation)
    """
    def __init__(
        self,
        depth,
        width,
        activation="silu",
        input_dim=3072,
        num_classes=10,
        parameterization="standard",
        mup_reference_width=128,
    ):
        super().__init__()
        self.depth = depth
        self.width = width
        self.activation_name = activation.lower()
        self.parameterization = str(parameterization).lower()
        self.mup_reference_width = int(mup_reference_width)
        layers = []
        in_dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(in_dim, width)
            if self.activation_name == "tanh":
                nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            in_dim = width
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(width, num_classes)
        if self.parameterization == "mup":
            ref_width = max(self.mup_reference_width, 1)
            std = math.sqrt(float(ref_width)) / float(max(width, 1))
            nn.init.normal_(self.output_layer.weight, mean=0.0, std=std)
        elif self.parameterization == "mup2":
            ref_width = max(self.mup_reference_width, 1)
            nn.init.xavier_normal_(self.output_layer.weight)
            scale = math.sqrt(float(max(width, 1)) / float(ref_width))
            self.output_layer.weight.data.mul_(scale)
        else:
            nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.activation = build_activation(self.activation_name)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    def forward_with_sign_code(self, x):
        """
        Forward pass that also returns the last hidden layer's sign code.
        Returns: (logits, sign_code) where sign_code ∈ {-1, +1}^{batch x width}
        """
        x = x.view(x.size(0), -1)
        z = None
        for layer in self.hidden_layers:
            z = layer(x)           # pre-activation
            x = self.activation(z) # post-activation
        if self.activation_name in {"silu", "gelu", "tanh"}:
            # These activations preserve the sign of the pre-activation.
            sign_source = z
        else:
            # For activations like ReLU, extract the sign from the actual hidden state.
            sign_source = x
        sign_code = torch.sign(sign_source)
        # Handle exact zeros by assigning +1 so the code stays binary.
        sign_code[sign_code == 0] = 1.0
        logits = self.output_layer(x)
        return logits, sign_code


# ============================================================
# 2. Data loading
# ============================================================

def get_dataset_config(dataset_name):
    """Return dataset constructor details and standard normalisation."""
    dataset_name = dataset_name.lower()
    if dataset_name == "cifar10":
        return {
            "train_ctor": torchvision.datasets.CIFAR10,
            "test_ctor": torchvision.datasets.CIFAR10,
            "train_kwargs": {"train": True},
            "test_kwargs": {"train": False},
            "mean": (0.4914, 0.4822, 0.4465),
            "std": (0.2470, 0.2435, 0.2616),
            "input_dim": 3 * 32 * 32,
            "num_classes": 10,
            "display_name": "CIFAR-10",
        }
    if dataset_name == "svhn":
        return {
            "train_ctor": torchvision.datasets.SVHN,
            "test_ctor": torchvision.datasets.SVHN,
            "train_kwargs": {"split": "train"},
            "test_kwargs": {"split": "test"},
            "mean": (0.4377, 0.4438, 0.4728),
            "std": (0.1980, 0.2010, 0.1970),
            "input_dim": 3 * 32 * 32,
            "num_classes": 10,
            "display_name": "SVHN",
        }
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_dataloaders(dataset_name, batch_size, train_subset=None, test_subset=None, num_workers=2):
    """Load the configured dataset with standard normalisation and no augmentation."""
    ds_cfg = get_dataset_config(dataset_name)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(ds_cfg["mean"], ds_cfg["std"]),
    ])
    train_ds = ds_cfg["train_ctor"](
        root="./data", download=True, transform=transform, **ds_cfg["train_kwargs"])
    test_ds = ds_cfg["test_ctor"](
        root="./data", download=True, transform=transform, **ds_cfg["test_kwargs"])

    if train_subset and train_subset < len(train_ds):
        train_ds = Subset(train_ds, list(range(train_subset)))
    if test_subset and test_subset < len(test_ds):
        test_ds = Subset(test_ds, list(range(test_subset)))

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    # Also need non-shuffled train loader for sign code extraction
    train_eval_loader = DataLoader(train_ds, shuffle=False, **loader_kwargs)
    return train_loader, test_loader, train_eval_loader


# ============================================================
# 3. Training
# ============================================================

def compute_effective_learning_rate(cfg, *, width, depth):
    """Match the FFNN LR scaling used in correlation_fig for deep/wide sweeps."""
    lr = float(cfg["learning_rate"])
    if str(cfg.get("activation", "silu")).lower() == "tanh":
        lr *= float(cfg.get("tanh_lr_scale", 0.2))

    lr_scale = 1.0
    if bool(cfg.get("ffnn_auto_lr_scaling", False)):
        reference_width = max(int(cfg.get("ffnn_lr_reference_width", 1024)), 1)
        reference_depth = max(int(cfg.get("ffnn_lr_reference_depth", 6)), 1)
        width_ratio = reference_width / max(int(width), 1)
        depth_ratio = reference_depth / max(int(depth), 1)
        lr_scale = (
            width_ratio ** float(cfg.get("ffnn_lr_width_power", 0.5))
        ) * (
            depth_ratio ** float(cfg.get("ffnn_lr_depth_power", 0.5))
        )
        lr_scale = min(
            max(lr_scale, float(cfg.get("ffnn_lr_scale_min", 0.1))),
            float(cfg.get("ffnn_lr_scale_max", 1.0)),
        )

    return lr * lr_scale, float(lr_scale)


def build_optimizer(model, *, lr, optimizer_name="adamw", weight_decay=0.0) -> optim.Optimizer:
    optimizer_name = str(optimizer_name).lower()
    parameterization = str(getattr(model, "parameterization", "standard")).lower()
    reference_width = max(int(getattr(model, "mup_reference_width", 128)), 1)
    model_width = max(int(getattr(model, "width", reference_width)), 1)
    readout_lr_multiplier = 1.0
    if parameterization == "mup":
        readout_lr_multiplier = float(reference_width) / float(model_width)

    hidden_decay = []
    hidden_no_decay = []
    output_decay = []
    output_no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_bias = name.endswith(".bias")
        is_output = name.startswith("output_layer.")
        if is_output:
            (output_no_decay if is_bias else output_decay).append(param)
        else:
            (hidden_no_decay if is_bias else hidden_decay).append(param)

    param_groups = []
    if hidden_decay:
        param_groups.append({"params": hidden_decay, "lr": lr, "weight_decay": float(weight_decay)})
    if hidden_no_decay:
        param_groups.append({"params": hidden_no_decay, "lr": lr, "weight_decay": 0.0})
    if output_decay:
        param_groups.append(
            {
                "params": output_decay,
                "lr": lr * readout_lr_multiplier,
                "weight_decay": float(weight_decay),
            }
        )
    if output_no_decay:
        param_groups.append(
            {
                "params": output_no_decay,
                "lr": lr * readout_lr_multiplier,
                "weight_decay": 0.0,
            }
        )

    if optimizer_name == "adamw":
        return optim.AdamW(param_groups)
    if optimizer_name == "adam":
        return optim.Adam(param_groups)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def train_model(model, train_loader, device, epochs, lr, *, optimizer_name="adamw", weight_decay=0.0, gradient_clip_norm=0.0):
    """Train the model. Returns final train accuracy."""
    model.to(device)
    model.train()
    optimizer = build_optimizer(
        model,
        lr=float(lr),
        optimizer_name=optimizer_name,
        weight_decay=float(weight_decay),
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        correct = 0
        total = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            if gradient_clip_norm and gradient_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(gradient_clip_norm))
            optimizer.step()
            correct += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)

    train_acc = correct / total  # last epoch accuracy
    return train_acc


def evaluate(model, loader, device):
    """Evaluate accuracy on a data loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)
            correct += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)
    return correct / total


# ============================================================
# 4. Sign code extraction
# ============================================================

def extract_sign_codes_and_labels(model, loader, device):
    """
    Extract last-layer sign codes and labels for all points in loader.
    Returns:
        sign_codes: int8 tensor of shape (N, width), values in {-1, +1}
        labels: long tensor of shape (N,)
        logits: float tensor of shape (N, num_classes)
    """
    model.eval()
    all_signs = []
    all_labels = []
    all_logits = []

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            logits, sign_code = model.forward_with_sign_code(inputs)
            all_signs.append(sign_code.to(torch.int8).cpu())
            all_labels.append(targets)
            all_logits.append(logits.cpu())

    return (torch.cat(all_signs, dim=0),
            torch.cat(all_labels, dim=0),
            torch.cat(all_logits, dim=0))


# ============================================================
# 5. Sign-code kNN (with optional erasure)
# ============================================================

_POPCOUNT_LUTS = {}


def get_popcount_lut(device):
    """Cache a 256-entry popcount lookup table per device."""
    device = torch.device(device)
    key = str(device)
    if key not in _POPCOUNT_LUTS:
        lut = torch.tensor(
            [bin(i).count("1") for i in range(256)],
            dtype=torch.uint8,
            device=device,
        )
        _POPCOUNT_LUTS[key] = lut
    return _POPCOUNT_LUTS[key]


def pack_sign_codes(sign_codes):
    """Pack sign bits row-wise into uint8 bytes for exact Hamming computation."""
    bits = (sign_codes > 0).to(torch.uint8)
    pad = (-bits.size(1)) % 8
    if pad:
        bits = F.pad(bits, (0, pad), value=0)
    bits = bits.view(bits.size(0), -1, 8).to(torch.int16)
    shifts = (1 << torch.arange(8, device=bits.device, dtype=torch.int16)).view(1, 1, 8)
    return (bits * shifts).sum(dim=-1).to(torch.uint8).contiguous()


def default_knn_train_chunk_size(batch_size, packed_dim, target_bytes=128 << 20):
    """Choose a train chunk size that keeps the XOR tensor at a reasonable size."""
    if packed_dim <= 0:
        return 1024
    return max(128, target_bytes // max(batch_size * packed_dim, 1))


def sign_knn_accuracy(train_signs, train_labels, test_signs, test_labels,
                      k=5, erasure_mask=None, device="cpu", batch_size=256,
                      train_chunk_size=None):
    """
    kNN in Hamming space on sign codes. Train bank -> test queries.

    Args:
        train_signs: (N_train, D) int8 tensor, values {-1, +1}
        train_labels: (N_train,) long tensor
        test_signs: (N_test, D) int8 tensor, values {-1, +1}
        test_labels: (N_test,) long tensor
        k: number of neighbours
        erasure_mask: optional bool tensor of shape (D,). True = keep, False = erase.
                      If None, use all bits.
        device: compute device
        batch_size: process test points in batches

    Returns: accuracy (float)
    """
    device = torch.device(device)
    N_train = train_signs.size(0)
    N_test = test_signs.size(0)
    D = train_signs.size(1)

    if train_signs.device != device:
        train_signs = train_signs.to(device=device, dtype=torch.int8, non_blocking=True)
    elif train_signs.dtype != torch.int8:
        train_signs = train_signs.to(dtype=torch.int8)
    if test_signs.device != device:
        test_signs = test_signs.to(device=device, dtype=torch.int8, non_blocking=True)
    elif test_signs.dtype != torch.int8:
        test_signs = test_signs.to(dtype=torch.int8)
    if train_labels.device != device:
        train_labels = train_labels.to(device=device, non_blocking=True)
    if test_labels.device != device:
        test_labels = test_labels.to(device=device, non_blocking=True)

    # Apply erasure mask
    if erasure_mask is not None:
        keep_idx = erasure_mask.to(device=device).nonzero(as_tuple=True)[0]
        train_s = train_signs.index_select(1, keep_idx)
        test_s = test_signs.index_select(1, keep_idx)
        D_eff = keep_idx.size(0)
    else:
        train_s = train_signs
        test_s = test_signs
        D_eff = D

    if D_eff == 0:
        return 1.0 / 10  # chance

    train_packed = pack_sign_codes(train_s)
    test_packed = pack_sign_codes(test_s)
    packed_dim = train_packed.size(1)
    if train_chunk_size is None:
        train_chunk_size = default_knn_train_chunk_size(batch_size, packed_dim)
    train_chunk_size = max(int(train_chunk_size), k)
    popcount_lut = get_popcount_lut(device)
    correct = 0

    for i in range(0, N_test, batch_size):
        batch = test_packed[i:i+batch_size]  # (B, packed_dim)
        best_dists = None
        best_labels = None

        for j in range(0, N_train, train_chunk_size):
            train_chunk = train_packed[j:j+train_chunk_size]  # (C, packed_dim)
            xor = torch.bitwise_xor(batch[:, None, :], train_chunk[None, :, :])
            dists = popcount_lut[xor.long()].sum(dim=-1, dtype=torch.int32)  # (B, C)
            chunk_labels = train_labels[j:j+train_chunk.size(0)].unsqueeze(0).expand(batch.size(0), -1)

            if best_dists is None:
                merged_dists = dists
                merged_labels = chunk_labels
            else:
                merged_dists = torch.cat([best_dists, dists], dim=1)
                merged_labels = torch.cat([best_labels, chunk_labels], dim=1)

            best_dists, topk_idx = merged_dists.topk(k, dim=1, largest=False)
            best_labels = merged_labels.gather(1, topk_idx)

        topk_labels = best_labels  # (B, k)
        # Majority vote
        pred = torch.mode(topk_labels, dim=1).values  # (B,)
        correct += (pred == test_labels[i:i+batch_size]).sum().item()

    return correct / N_test


# ============================================================
# 6. Prototype & code margin computation
# ============================================================

def compute_prototype_metrics(train_signs, train_labels, test_signs, test_labels,
                              num_classes=10):
    """
    Compute class prototypes and code margin metrics.

    Returns dict with:
        - prototypes: (C, D) float tensor, μ_c = E[S(x) | y=c]
        - delta_inter: min_{c≠c'} ||μ_c - μ_{c'}||_1
        - r_intra: max_c E[Hamming(S(x), sign(μ_c)) | y=c]
        - gamma_code: delta_inter - 2 * r_intra
        - gamma_code_normalised: gamma_code / D
        - prototype_test_acc: accuracy of argmax_c <S(x), μ_c> on test set
        - z_code_median: median of Z_code over test points
    """
    D = train_signs.size(1)
    train_s = train_signs.float()  # (N, D)
    test_s = test_signs.float()    # (N_test, D)

    # --- Class prototypes ---
    prototypes = torch.zeros(num_classes, D)
    class_counts = torch.bincount(train_labels, minlength=num_classes)
    class_variances = torch.zeros(num_classes, D)
    for c in range(num_classes):
        mask = (train_labels == c)
        if not mask.any():
            continue
        class_signs = train_s[mask]
        prototypes[c] = class_signs.mean(dim=0)  # ∈ [-1, +1]^D
        class_variances[c] = class_signs.var(dim=0, correction=0)

    # --- Delta_inter: min pairwise L1 distance between prototypes ---
    pairwise_l1 = (prototypes[:, None, :] - prototypes[None, :, :]).abs().sum(dim=-1)
    valid_pairs = (class_counts[:, None] > 0) & (class_counts[None, :] > 0)
    pairwise_l1[~valid_pairs] = float("inf")
    pairwise_l1.fill_diagonal_(float("inf"))
    delta_inter = pairwise_l1.min().item()

    # --- R_intra: max over classes of mean Hamming to binarised prototype ---
    binarised = torch.sign(prototypes)  # (C, D)
    binarised[binarised == 0] = 1.0
    r_intra = 0.0
    for c in range(num_classes):
        mask = (train_labels == c)
        if not mask.any():
            continue
        class_signs = train_s[mask]  # (n_c, D)
        # Hamming distance = number of disagreements
        hamming = (class_signs != binarised[c]).float().mean(dim=1)
        # hamming is fraction; multiply by D to get count
        r_intra = max(r_intra, hamming.mean().item() * D)

    gamma_code = delta_inter - 2 * r_intra

    # --- Prototype decoder test accuracy ---
    # Classify by argmax_c <S(x), μ_c>
    scores = test_s @ prototypes.T  # (N_test, C)
    pred = scores.argmax(dim=1)
    proto_test_acc = (pred == test_labels).float().mean().item()

    # --- Z_code computation ---
    # For each test point x with label y:
    #   G_{y,c}(x) = <S(x), μ_y - μ_c>
    #   δ_{y,c} = (1/D) E[G_{y,c} | Y=y] -- estimated from training set
    #   σ²_{y,c} = (1/D) Σ_j Var(X_j | Y=y) where X_j = S_j * (μ_{y,j} - μ_{c,j})
    # Estimate per-class statistics from training data
    # For each (y, c) pair, compute mean and variance of G_{y,c} over training class y

    label_z = {}
    sqrt_d = D ** 0.5
    for y in range(num_classes):
        if class_counts[y].item() == 0:
            continue
        min_z = float("inf")
        mu_y = prototypes[y]
        var_y = class_variances[y]
        for c in range(num_classes):
            if c == y or class_counts[c].item() == 0:
                continue
            diff = mu_y - prototypes[c]
            delta_yc = (mu_y * diff).sum().item() / D
            var_per_bit = (var_y * diff.square()).mean().item()
            if var_per_bit < 1e-12:
                continue
            min_z = min(min_z, sqrt_d * delta_yc / (var_per_bit ** 0.5))
        if min_z < float("inf"):
            label_z[y] = min_z

    z_code_values = [label_z[y.item()] for y in test_labels if y.item() in label_z]
    z_code_median = float(np.median(z_code_values)) if z_code_values else 0.0

    return {
        "delta_inter": delta_inter,
        "r_intra": r_intra,
        "gamma_code": gamma_code,
        "gamma_code_normalised": gamma_code / D,
        "prototype_test_acc": proto_test_acc,
        "z_code_median": z_code_median,
    }


# ============================================================
# 7. Distinct sign code count
# ============================================================

def count_distinct_sign_codes(sign_codes):
    """
    Count number of unique sign codes.
    Pack bits row-wise first so the uniqueness test stays compact.
    sign_codes: (N, D) int8 tensor
    """
    packed = np.packbits((sign_codes.numpy() > 0).astype(np.uint8), axis=1)
    return int(np.unique(packed, axis=0).shape[0])


def atomic_write_json(path, payload):
    """Atomically write JSON so partial files are never left truncated."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def atomic_torch_save(path, payload):
    """Atomically write a torch checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def resolve_checkpoint_dtype(name):
    """Optional on-disk checkpoint dtype for floating-point tensors."""
    if name is None:
        return None
    normalized = str(name).strip().lower()
    if normalized in {"", "none", "preserve", "float32", "fp32"}:
        return None
    if normalized in {"float16", "fp16", "half"}:
        return torch.float16
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported checkpoint dtype: {name}")


def cast_state_dict_for_checkpoint(state_dict, checkpoint_dtype):
    """Optionally cast floating-point tensors before saving to reduce storage."""
    casted = {}
    for key, value in state_dict.items():
        tensor = value.detach().cpu()
        if checkpoint_dtype is not None and torch.is_floating_point(tensor):
            tensor = tensor.to(dtype=checkpoint_dtype)
        casted[key] = tensor
    return casted


def make_job_snapshot_path(output_dir, depth, width):
    """Path for one job's incremental JSON snapshot."""
    return Path(output_dir) / "job_results" / f"d{depth:02d}_w{width:04d}.json"


def make_model_checkpoint_path(output_dir, depth, width):
    """Path for one job's saved final model."""
    return Path(output_dir) / "model_checkpoints" / f"d{depth:02d}_w{width:04d}.pt"


def save_model_checkpoint(output_dir, model, *, depth, width, seed, cfg,
                          train_acc=None, test_acc=None, train_time_sec=None):
    """Persist the final trained model so downstream analyses can be recomputed."""
    checkpoint_path = make_model_checkpoint_path(output_dir, depth, width)
    checkpoint_dtype = resolve_checkpoint_dtype(cfg.get("checkpoint_dtype"))
    state_dict = cast_state_dict_for_checkpoint(model.state_dict(), checkpoint_dtype)
    payload = {
        "depth": int(depth),
        "width": int(width),
        "seed": int(seed),
        "dataset": str(cfg["dataset"]),
        "activation": str(cfg["activation"]),
        "input_dim": int(cfg["input_dim"]),
        "num_classes": int(cfg["num_classes"]),
        "epochs": int(cfg["epochs"]),
        "learning_rate": float(cfg["learning_rate"]),
        "train_acc": None if train_acc is None else float(train_acc),
        "test_acc": None if test_acc is None else float(test_acc),
        "train_time_sec": None if train_time_sec is None else float(train_time_sec),
        "checkpoint_dtype": None if checkpoint_dtype is None else str(checkpoint_dtype).replace("torch.", ""),
        "model_state_dict": state_dict,
    }
    atomic_torch_save(checkpoint_path, payload)
    return checkpoint_path


def update_job_snapshot(output_dir, snapshot):
    """Persist the latest state for a single job."""
    snapshot = dict(snapshot)
    snapshot["updated_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(
        make_job_snapshot_path(output_dir, snapshot["depth"], snapshot["width"]),
        snapshot,
    )


def collect_job_snapshots(output_dir):
    """Load all per-job JSON snapshots, sorted by depth/width."""
    job_dir = Path(output_dir) / "job_results"
    if not job_dir.exists():
        return []

    snapshots = []
    for path in sorted(job_dir.glob("d*_w*.json")):
        try:
            with open(path) as f:
                snapshots.append(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: failed to read {path}: {e}", flush=True)

    return sorted(snapshots, key=lambda r: (r.get("depth", -1), r.get("width", -1)))


# ============================================================
# 8. Main per-job function
# ============================================================

def run_single_job(depth, width, gpu_id, cfg):
    """
    Train one model, compute all metrics. Returns dict of results.
    """
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    seed = cfg["seed"] + depth * 100 + width
    torch.manual_seed(seed)
    np.random.seed(seed)

    tag = f"[d={depth:>2d} w={width:>4d} gpu={gpu_id}]"
    knn_batch_size = cfg.get("knn_batch_size", 1024 if device != "cpu" else 256)
    knn_train_chunk_size = cfg.get("knn_train_chunk_size")
    checkpoint_path = make_model_checkpoint_path(cfg["output_dir"], depth, width)
    effective_lr, lr_scale = compute_effective_learning_rate(cfg, width=width, depth=depth)
    print(f"{datetime.now():%H:%M:%S} {tag} Starting", flush=True)
    snapshot = {
        "depth": depth,
        "width": width,
        "gpu_id": gpu_id,
        "seed": seed,
        "status": "running",
        "stage": "starting",
        "erasure_curves": {},
        "checkpoint_path": str(checkpoint_path),
        "effective_learning_rate": float(effective_lr),
        "learning_rate_scale": float(lr_scale),
    }
    update_job_snapshot(cfg["output_dir"], snapshot)

    try:
        # --- Data ---
        snapshot["stage"] = "loading_data"
        update_job_snapshot(cfg["output_dir"], snapshot)
        train_loader, test_loader, train_eval_loader = get_dataloaders(
            cfg["dataset"],
            cfg["batch_size"],
            cfg.get("train_subset"),
            cfg.get("test_subset"),
            cfg.get("num_workers", 2),
        )

        # --- Build & train ---
        snapshot["stage"] = "training"
        update_job_snapshot(cfg["output_dir"], snapshot)
        model = FFNN(
            depth,
            width,
            activation=cfg["activation"],
            input_dim=cfg["input_dim"],
            num_classes=cfg["num_classes"],
            parameterization=cfg.get("parameterization", "standard"),
            mup_reference_width=cfg.get("mup_reference_width", 128),
        )
        train_time = None
        if cfg.get("reuse_saved_models", True) and checkpoint_path.exists():
            snapshot["stage"] = "loading_checkpoint"
            update_job_snapshot(cfg["output_dir"], snapshot)
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state_dict)
            train_acc = checkpoint.get("train_acc") if isinstance(checkpoint, dict) else None
            test_acc = checkpoint.get("test_acc") if isinstance(checkpoint, dict) else None
            train_time = checkpoint.get("train_time_sec") if isinstance(checkpoint, dict) else None
            snapshot["loaded_checkpoint"] = str(checkpoint_path)
            if train_time is not None:
                snapshot["train_time_sec"] = float(train_time)
            snapshot["stage"] = "checkpoint_loaded"
            update_job_snapshot(cfg["output_dir"], snapshot)
            print(f"{datetime.now():%H:%M:%S} {tag} Loaded checkpoint {checkpoint_path.name}", flush=True)
        else:
            t0 = time.time()
            train_acc = train_model(model, train_loader, device,
                                    cfg["epochs"], effective_lr,
                                    optimizer_name=cfg.get("optimizer", "adamw"),
                                    weight_decay=cfg.get("weight_decay", 0.0),
                                    gradient_clip_norm=cfg.get("gradient_clip_norm", 0.0))
            train_time = time.time() - t0
            test_acc = evaluate(model, test_loader, device)

        model.to(device)

        if train_acc is None:
            train_acc = evaluate(model, train_eval_loader, device)
        if test_acc is None:
            test_acc = evaluate(model, test_loader, device)
        snapshot.update({
            "stage": "trained",
            "train_acc": train_acc,
            "test_acc": test_acc,
            "train_time_sec": train_time,
            "effective_learning_rate": float(effective_lr),
            "learning_rate_scale": float(lr_scale),
        })
        if cfg.get("save_final_models", True) and not checkpoint_path.exists():
            checkpoint_path = save_model_checkpoint(
                cfg["output_dir"],
                model,
                depth=depth,
                width=width,
                seed=seed,
                cfg=cfg,
                train_acc=train_acc,
                test_acc=test_acc,
                train_time_sec=train_time,
            )
            snapshot["checkpoint_path"] = str(checkpoint_path)
            snapshot["stage"] = "checkpoint_saved"
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Trained: "
              f"train={train_acc:.4f} test={test_acc:.4f} ({train_time:.0f}s)",
              flush=True)

        # --- Extract sign codes ---
        snapshot["stage"] = "extracting_sign_codes"
        update_job_snapshot(cfg["output_dir"], snapshot)
        train_signs, train_labels, _ = extract_sign_codes_and_labels(
            model, train_eval_loader, device)
        test_signs, test_labels, _ = extract_sign_codes_and_labels(
            model, test_loader, device)
        snapshot.update({
            "stage": "sign_codes_extracted",
            "n_train": int(train_signs.size(0)),
            "n_test": int(test_signs.size(0)),
            "sign_code_dim": int(train_signs.size(1)),
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Sign codes extracted "
              f"(train: {train_signs.shape}, test: {test_signs.shape})", flush=True)

        # --- Distinct sign codes ---
        n_distinct = count_distinct_sign_codes(train_signs)
        n_train = train_signs.size(0)
        snapshot.update({
            "stage": "counted_distinct_codes",
            "n_distinct_codes": int(n_distinct),
            "n_train": int(n_train),
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Distinct codes: "
              f"{n_distinct}/{n_train}", flush=True)

        train_signs_knn = train_signs
        test_signs_knn = test_signs
        train_labels_knn = train_labels
        test_labels_knn = test_labels
        if device != "cpu":
            try:
                train_signs_knn = train_signs.to(device=device, dtype=torch.int8, non_blocking=True)
                test_signs_knn = test_signs.to(device=device, dtype=torch.int8, non_blocking=True)
                train_labels_knn = train_labels.to(device=device, non_blocking=True)
                test_labels_knn = test_labels.to(device=device, non_blocking=True)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"{datetime.now():%H:%M:%S} {tag} kNN cache OOM — using streaming transfers",
                          flush=True)
                    torch.cuda.empty_cache()
                    train_signs_knn = train_signs
                    test_signs_knn = test_signs
                    train_labels_knn = train_labels
                    test_labels_knn = test_labels
                else:
                    raise

        # --- Sign kNN (no erasure) = test accuracy of sign code ---
        sign_knn_acc = sign_knn_accuracy(
            train_signs_knn, train_labels_knn, test_signs_knn, test_labels_knn,
            k=cfg["knn_k"], device=device, batch_size=knn_batch_size,
            train_chunk_size=knn_train_chunk_size)
        snapshot.update({
            "stage": "computed_sign_knn",
            "sign_knn_test_acc": sign_knn_acc,
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Sign-kNN test acc: "
              f"{sign_knn_acc:.4f}", flush=True)

        # --- Prototype metrics (on CPU to save GPU memory) ---
        proto_metrics = compute_prototype_metrics(
            train_signs, train_labels, test_signs, test_labels,
            num_classes=cfg["num_classes"])
        snapshot.update({
            "stage": "computed_prototypes",
            **proto_metrics,
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Gamma_code: "
              f"{proto_metrics['gamma_code']:.2f} "
              f"(norm: {proto_metrics['gamma_code_normalised']:.4f}), "
              f"Z_code: {proto_metrics['z_code_median']:.2f}", flush=True)

        # --- Erasure experiment ---
        D = train_signs.size(1)  # = width
        erasure_results = {}
        snapshot["stage"] = "running_erasure"
        update_job_snapshot(cfg["output_dir"], snapshot)
        for p in cfg["erasure_fractions"]:
            accs = []
            n_keep = max(1, int(D * (1 - p)))
            for rep in range(cfg["erasure_repeats"]):
                # Random mask: keep n_keep bits, erase the rest
                perm = torch.randperm(D)
                mask = torch.zeros(D, dtype=torch.bool)
                mask[perm[:n_keep]] = True
                acc = sign_knn_accuracy(
                    train_signs_knn, train_labels_knn, test_signs_knn, test_labels_knn,
                    k=cfg["knn_k"], erasure_mask=mask, device=device,
                    batch_size=knn_batch_size,
                    train_chunk_size=knn_train_chunk_size)
                accs.append(acc)
            erasure_results[str(p)] = {
                "mean": float(np.mean(accs)),
                "std": float(np.std(accs)),
            }
            snapshot["erasure_curves"] = dict(erasure_results)
            snapshot["stage"] = f"running_erasure_p_{p:.2f}"
            update_job_snapshot(cfg["output_dir"], snapshot)
            print(f"{datetime.now():%H:%M:%S} {tag}   erasure p={p:.2f}: "
                  f"acc={np.mean(accs):.4f}±{np.std(accs):.4f}", flush=True)

        # --- Compute critical erasure rate ---
        # Largest p where accuracy stays above (sign_knn_acc - 0.05)
        threshold = sign_knn_acc - 0.05
        critical_p = 0.0
        for p in cfg["erasure_fractions"]:
            if erasure_results[str(p)]["mean"] >= threshold:
                critical_p = p

        result = {
            "depth": depth,
            "width": width,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "checkpoint_path": snapshot.get("checkpoint_path"),
            "sign_knn_test_acc": sign_knn_acc,
            "n_distinct_codes": n_distinct,
            "n_train": n_train,
            "critical_erasure_rate": critical_p,
            "erasure_curves": erasure_results,
            **proto_metrics,
        }
        snapshot.update(result)
        snapshot["status"] = "complete"
        snapshot["stage"] = "done"
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Done. "
              f"Critical erasure: {critical_p:.2f}", flush=True)
        return result

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"{datetime.now():%H:%M:%S} {tag} OOM — skipping", flush=True)
            torch.cuda.empty_cache()
            result = {
                "depth": depth, "width": width,
                "error": "OOM",
            }
            snapshot.update(result)
            snapshot["status"] = "error"
            snapshot["stage"] = "oom"
            update_job_snapshot(cfg["output_dir"], snapshot)
            return result
        raise
    except Exception as e:
        snapshot["status"] = "error"
        snapshot["stage"] = "failed"
        snapshot["error"] = str(e)
        update_job_snapshot(cfg["output_dir"], snapshot)
        raise


# ============================================================
# 9. Worker process (one per GPU)
# ============================================================

def worker_fn(gpu_id, job_queue, result_list, cfg):
    """
    Worker that pulls jobs from a shared queue and runs them on its GPU.
    """
    while True:
        try:
            depth, width = job_queue.get_nowait()
        except Exception:
            break  # queue empty
        result = run_single_job(depth, width, gpu_id, cfg)
        result_list.append(result)


# ============================================================
# 10. Plotting
# ============================================================

def make_figure(results, cfg, output_path):
    """Generate the 6-panel figure."""
    # Build lookup
    lookup = {}
    for r in results:
        if "error" not in r:
            lookup[(r["depth"], r["width"])] = r

    widths = sorted({int(width) for _, width in lookup})
    depths = sorted({int(depth) for depth, _ in lookup})
    if not widths or not depths:
        raise ValueError("No valid results available to plot")

    # Helper to build heatmap matrix
    def build_matrix(key):
        mat = np.full((len(depths), len(widths)), np.nan)
        for i, d in enumerate(depths):
            for j, w in enumerate(widths):
                if (d, w) in lookup:
                    value = lookup[(d, w)].get(key)
                    if value is not None:
                        mat[i, j] = value
        return mat

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # --- Panel (a): Test accuracy heatmap ---
    ax = axes[0, 0]
    mat = build_matrix("test_acc")
    im = ax.imshow(mat, aspect="auto", origin="lower",
                   vmin=0.1, vmax=0.6, cmap="viridis")
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths, fontsize=7)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels(depths, fontsize=7)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title("(a) Test accuracy")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # --- Panel (b): Normalised code margin heatmap ---
    ax = axes[0, 1]
    mat = build_matrix("gamma_code_normalised")
    vmin, vmax = np.nanmin(mat), np.nanmax(mat)
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="RdBu",
                   vmin=min(vmin, -0.01), vmax=max(vmax, 0.01))
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths, fontsize=7)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels(depths, fontsize=7)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title(r"(b) $\Gamma_{\mathrm{code}} / d_L$")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # --- Panel (c): Critical erasure rate heatmap ---
    ax = axes[0, 2]
    mat = build_matrix("critical_erasure_rate")
    im = ax.imshow(mat, aspect="auto", origin="lower",
                   vmin=0, vmax=0.9, cmap="magma")
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths, fontsize=7)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels(depths, fontsize=7)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title("(c) Critical erasure rate")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # --- Panel (d): Erasure curves at fixed depth=8 ---
    ax = axes[1, 0]
    target_depth = 8
    fracs = sorted({
        float(p)
        for row in lookup.values()
        for p in row.get("erasure_curves", {}).keys()
    })
    if not fracs:
        fracs = sorted([float(p) for p in cfg["erasure_fractions"]])
    cmap = plt.cm.viridis
    for j, w in enumerate(widths):
        if (target_depth, w) not in lookup:
            continue
        r = lookup[(target_depth, w)]
        curve = r.get("erasure_curves", {})
        means = []
        for p in fracs:
            payload = curve.get(str(p))
            if not isinstance(payload, dict) or payload.get("mean") is None:
                means = []
                break
            means.append(payload["mean"])
        if not means:
            continue
        color = cmap(j / max(len(widths)-1, 1))
        ax.plot(fracs, means, marker="o", markersize=3, label=f"w={w}",
                color=color, linewidth=1.5)
    ax.set_xlabel("Erasure fraction")
    ax.set_ylabel("Sign-kNN test accuracy")
    ax.set_title(f"(d) Erasure curves (depth={target_depth})")
    ax.legend(fontsize=6, ncol=2)
    ax.set_ylim(0, 0.65)
    ax.axhline(0.1, color="gray", linestyle=":", linewidth=0.8, label="chance")

    # --- Panel (e): Distinct codes / n vs width ---
    ax = axes[1, 1]
    show_depths = [2, 4, 6, 8, 12]
    for d in show_depths:
        xs, ys = [], []
        for w in widths:
            if (d, w) in lookup:
                r = lookup[(d, w)]
                xs.append(w)
                ys.append(r["n_distinct_codes"] / r["n_train"])
        if xs:
            ax.plot(xs, ys, marker="o", markersize=4, label=f"depth={d}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Width")
    ax.set_ylabel("Distinct sign codes / n")
    ax.set_title("(e) Injectivity saturation")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1.1)

    # --- Panel (f): Z_code heatmap ---
    ax = axes[1, 2]
    mat = build_matrix("z_code_median")
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="inferno",
                   vmin=0, vmax=max(np.nanmax(mat), 1))
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths, fontsize=7)
    ax.set_yticks(range(len(depths)))
    ax.set_yticklabels(depths, fontsize=7)
    ax.set_xlabel("Width")
    ax.set_ylabel("Depth")
    ax.set_title(r"(f) $Z_{\mathrm{code}}$ median")
    fig.colorbar(im, ax=ax, fraction=0.046)

    plt.suptitle("Sign-Code Erasure & Redundancy Experiment\n"
                 f"FFNN — {cfg['activation'].upper()} — {cfg['dataset_display_name']}",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Figure saved to {output_path}", flush=True)


# ============================================================
# 11. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cfg["dataset"] = cfg.get("dataset", "cifar10").lower()
    cfg["activation"] = cfg.get("activation", "silu").lower()
    dataset_cfg = get_dataset_config(cfg["dataset"])
    cfg.setdefault("num_classes", dataset_cfg["num_classes"])
    cfg["input_dim"] = dataset_cfg["input_dim"]
    cfg["dataset_display_name"] = dataset_cfg["display_name"]

    output_dir = Path(cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = config_path.parent / output_dir
    output_dir = output_dir.resolve()
    cfg["output_dir"] = str(output_dir)
    cfg.setdefault("num_workers", 2)
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Build job list: all (depth, width) combos
    jobs = [(d, w) for d in sorted(cfg["depths"]) for w in sorted(cfg["widths"])]
    print(f"Total jobs: {len(jobs)}", flush=True)
    print(f"Widths: {cfg['widths']}", flush=True)
    print(f"Depths: {cfg['depths']}", flush=True)
    print(f"Dataset: {cfg['dataset_display_name']}", flush=True)
    print(f"Activation: {cfg['activation']}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    # --- Run jobs with multiprocessing, one worker per GPU ---
    num_gpus = cfg["num_gpus"]

    if not torch.cuda.is_available() or torch.cuda.device_count() < num_gpus:
        available = torch.cuda.device_count() if torch.cuda.is_available() else 0
        print(f"Warning: requested {num_gpus} GPUs but {available} available. "
              f"Running sequentially.", flush=True)
        # Fallback: sequential on best available device
        all_results = []
        dev_id = 0 if available > 0 else "cpu"
        for depth, width in jobs:
            result = run_single_job(depth, width, dev_id if isinstance(dev_id, str) else 0, cfg)
            all_results.append(result)
            atomic_write_json(output_dir / "results.partial.json", all_results)
    else:
        # Use mp.Manager for shared state
        manager = mp.Manager()
        job_queue = manager.Queue()
        result_list = manager.list()

        # Assign jobs round-robin to GPUs
        gpu_queues = [manager.Queue() for _ in range(num_gpus)]
        for i, (d, w) in enumerate(jobs):
            gpu_queues[i % num_gpus].put((d, w))

        # Spawn workers
        processes = []
        for gpu_id in range(num_gpus):
            p = mp.Process(target=worker_fn,
                           args=(gpu_id, gpu_queues[gpu_id], result_list, cfg))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        all_results = collect_job_snapshots(output_dir)
        if not all_results:
            all_results = list(result_list)

    # --- Save results ---
    results_path = output_dir / "results.json"
    atomic_write_json(output_dir / "results.partial.json", all_results)
    atomic_write_json(results_path, all_results)
    print(f"Results saved to {results_path}", flush=True)

    # --- Generate figure ---
    make_figure(all_results, cfg, output_dir / "erasure_figure.pdf")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
