#!/usr/bin/env python3
"""
Sign Code Distillation — Pure Version
=======================================

The MLP never sees a class label.
It learns ONLY to reproduce the teacher's binary sign codes.
Classification is done ENTIRELY by Hamming kNN on the learned codes.

Protocol:
  1. Load trained ResNet-18 teacher
  2. Extract PRE-RELU sign codes (before block-output ReLU) at each block
  3. Train MLP students with pure BCE loss on sign codes (NO cross-entropy, NO labels)
  4. At test time: MLP → sign(output) → Hamming kNN against teacher train codes → prediction

Usage:
    python distill_pure.py --teacher-ckpt results_distill/teacher_resnet18.pt --device cuda:0
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =====================================================================
# SETUP
# =====================================================================

def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2470, 0.2435, 0.2616)

def get_cifar10(root="./data"):
    """Returns train (no aug), test (no aug). Both deterministic."""
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    train = datasets.CIFAR10(root=root, train=True,  download=True, transform=tfm)
    test  = datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)
    return train, test


# =====================================================================
# TEACHER: ResNet-18 (with pre-ReLU extraction)
# =====================================================================

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.pre_relu = None  # will store the pre-ReLU tensor

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        self.pre_relu = out          # ← STORE BEFORE RELU
        out = F.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64,  64,  2, stride=1)
        self.layer2 = self._make_layer(64,  128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.avgpool(h).flatten(1)
        return self.fc(h)

    @torch.no_grad()
    def extract_sign_codes(self, x):
        """
        Run forward pass, then read off the PRE-RELU activations
        from the LAST BasicBlock of each layer group.
        Returns globally-avg-pooled pre-ReLU tensors (continuous)
        from which we take sign().
        """
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)

        # Pre-ReLU from the last block of each layer group
        pre1 = self.layer1[-1].pre_relu   # [B, 64,  32, 32]
        pre2 = self.layer2[-1].pre_relu   # [B, 128, 16, 16]
        pre3 = self.layer3[-1].pre_relu   # [B, 256, 8,  8]
        pre4 = self.layer4[-1].pre_relu   # [B, 512, 4,  4]

        # Global average pool each to [B, C]
        pool1 = self.avgpool(pre1).flatten(1)  # [B, 64]
        pool2 = self.avgpool(pre2).flatten(1)  # [B, 128]
        pool3 = self.avgpool(pre3).flatten(1)  # [B, 256]
        pool4 = self.avgpool(pre4).flatten(1)  # [B, 512]

        logits = self.fc(self.avgpool(F.relu(pre4)).flatten(1))

        return {
            "logits": logits,
            "block1_preact": pool1,  # [B, 64]
            "block2_preact": pool2,  # [B, 128]
            "block3_preact": pool3,  # [B, 256]
            "block4_preact": pool4,  # [B, 512]
        }


# =====================================================================
# EXTRACT ALL TEACHER CODES
# =====================================================================

@torch.no_grad()
def extract_all_codes(teacher, loader, device):
    """Extract pre-ReLU sign codes for entire dataset."""
    teacher.eval()
    all_labels = []
    all_logits = []
    blocks = {f"block{i}": [] for i in range(1, 5)}

    for x, y in loader:
        x = x.to(device)
        codes = teacher.extract_sign_codes(x)
        all_labels.append(y)
        all_logits.append(codes["logits"].cpu())
        for i in range(1, 5):
            blocks[f"block{i}"].append(codes[f"block{i}_preact"].cpu())

    result = {
        "labels": torch.cat(all_labels),
        "logits": torch.cat(all_logits),
    }
    for bname, parts in blocks.items():
        preact = torch.cat(parts)
        result[f"{bname}_preact"] = preact          # continuous
        result[f"{bname}_signs"]  = (preact > 0).float()  # binary {0,1}
        result[f"{bname}_dim"]    = preact.shape[1]
    return result


# =====================================================================
# STUDENT MLP
# =====================================================================

class SignCodeMLP(nn.Module):
    """
    MLP that outputs pre-activations matching teacher sign code dimensions.
    NO classification head. This network only learns to hash.

    For last-layer-only mode:
        input (3072) → hidden layers → output (teacher_dim)

    For multi-layer mode:
        input (3072) → hidden1 (w) → proj1 (teacher_dim1)
                                   → hidden2 (w) → proj2 (teacher_dim2)
                                                  → ...
                                                  → hiddenL (w) → projL (teacher_dimL)
    """
    def __init__(self, input_dim=3072, hidden_widths=None, teacher_dims=None,
                 mode="last_only"):
        """
        Args:
            hidden_widths: list of hidden layer widths e.g. [1024, 1024, 1024]
            teacher_dims: dict {layer_index: teacher_code_dim}
                          For last_only: {last_layer_idx: 512}
                          For multi: {0: 64, 1: 128, 2: 256, 3: 512}
            mode: "last_only" or "multi_layer"
        """
        super().__init__()
        if hidden_widths is None:
            hidden_widths = [1024, 1024, 1024]
        self.hidden_widths = hidden_widths
        self.mode = mode
        self.num_layers = len(hidden_widths)

        # Build hidden layers
        dims = [input_dim] + hidden_widths
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_widths)):
            self.hidden.append(nn.Linear(dims[i], dims[i + 1]))

        # Build projection heads to teacher dimensions
        self.projections = nn.ModuleDict()
        if teacher_dims is not None:
            for layer_idx_str, t_dim in teacher_dims.items():
                layer_idx = int(layer_idx_str)
                s_dim = hidden_widths[layer_idx]
                if s_dim == t_dim:
                    self.projections[str(layer_idx)] = nn.Identity()
                else:
                    self.projections[str(layer_idx)] = nn.Linear(s_dim, t_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """Returns dict of projected pre-activations at each target layer."""
        h = x.view(x.size(0), -1)
        outputs = {}

        for i, layer in enumerate(self.hidden):
            z = layer(h)         # pre-activation
            h = F.relu(z)        # activation (for next layer)

            key = str(i)
            if key in self.projections:
                outputs[i] = self.projections[key](z)  # project pre-act to teacher dim

        return outputs

    def encode(self, x):
        """
        Run forward, return the LAST projected output's sign code.
        This is what we use for kNN at test time.
        """
        outputs = self.forward(x)
        last_idx = max(outputs.keys())
        return (outputs[last_idx] > 0).float()

    def encode_all_layers(self, x):
        """Return sign codes at ALL projected layers."""
        outputs = self.forward(x)
        return {i: (z > 0).float() for i, z in outputs.items()}


# =====================================================================
# LOSS FUNCTIONS
# =====================================================================

def loss_bce_last_only(student_outputs, teacher_signs_by_layer):
    """BCE on last layer sign codes only."""
    last_idx = max(student_outputs.keys())
    z = student_outputs[last_idx]
    target = teacher_signs_by_layer[last_idx]
    return F.binary_cross_entropy_with_logits(z, target)


def loss_mse_last_only(student_outputs, teacher_preacts_by_layer):
    """MSE on last layer pre-activations."""
    last_idx = max(student_outputs.keys())
    z = student_outputs[last_idx]
    target = teacher_preacts_by_layer[last_idx]
    return F.mse_loss(z, target)


def loss_hybrid_last_only(student_outputs, teacher_signs_by_layer,
                           teacher_preacts_by_layer):
    """MSE + BCE on last layer."""
    last_idx = max(student_outputs.keys())
    z = student_outputs[last_idx]
    bce = F.binary_cross_entropy_with_logits(z, teacher_signs_by_layer[last_idx])
    mse = F.mse_loss(z, teacher_preacts_by_layer[last_idx])
    return 0.5 * bce + 0.5 * mse


def loss_bce_multilayer(student_outputs, teacher_signs_by_layer):
    """BCE on sign codes at ALL matched layers."""
    total = 0.0
    count = 0
    for layer_idx, z in student_outputs.items():
        if layer_idx in teacher_signs_by_layer:
            total += F.binary_cross_entropy_with_logits(z, teacher_signs_by_layer[layer_idx])
            count += 1
    return total / max(count, 1)


def loss_mse_multilayer(student_outputs, teacher_preacts_by_layer):
    """MSE on pre-activations at ALL matched layers."""
    total = 0.0
    count = 0
    for layer_idx, z in student_outputs.items():
        if layer_idx in teacher_preacts_by_layer:
            total += F.mse_loss(z, teacher_preacts_by_layer[layer_idx])
            count += 1
    return total / max(count, 1)


def loss_hybrid_multilayer(student_outputs, teacher_signs_by_layer,
                            teacher_preacts_by_layer):
    """MSE + BCE at ALL matched layers."""
    total = 0.0
    count = 0
    for layer_idx, z in student_outputs.items():
        if layer_idx in teacher_signs_by_layer:
            bce = F.binary_cross_entropy_with_logits(z, teacher_signs_by_layer[layer_idx])
            mse = F.mse_loss(z, teacher_preacts_by_layer[layer_idx])
            total += 0.5 * bce + 0.5 * mse
            count += 1
    return total / max(count, 1)


# =====================================================================
# TRAINING
# =====================================================================

def train_student(student, teacher, train_loader, device, loss_fn, loss_name,
                  epochs=200, lr=1e-3, wd=1e-4, mode="last_only",
                  layer_mapping=None):
    """
    Train student by computing teacher codes ON THE FLY per batch.
    Teacher codes are always fresh (works with augmentation if desired).

    layer_mapping: dict {student_layer_idx: "block{N}"} mapping student layers
                   to teacher blocks.
    """
    student.to(device)
    teacher.to(device)
    teacher.eval()

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.to(device)

            # Get fresh teacher codes for this batch
            with torch.no_grad():
                teacher_codes = teacher.extract_sign_codes(x)

            # Build teacher targets indexed by student layer
            teacher_signs = {}
            teacher_preacts = {}
            for student_idx, block_name in layer_mapping.items():
                teacher_signs[student_idx] = (teacher_codes[f"{block_name}_preact"] > 0).float()
                teacher_preacts[student_idx] = teacher_codes[f"{block_name}_preact"]

            # Student forward
            student_outputs = student(x)

            # Compute loss
            opt.zero_grad(set_to_none=True)

            if "hybrid" in loss_name:
                loss = loss_fn(student_outputs, teacher_signs, teacher_preacts)
            elif "mse" in loss_name.lower():
                loss = loss_fn(student_outputs, teacher_preacts)
            else:  # bce
                loss = loss_fn(student_outputs, teacher_signs)

            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if ep % 20 == 0 or ep == epochs:
            avg_loss = total_loss / max(n_batches, 1)
            print(f"    [{loss_name}] ep {ep:3d}  loss={avg_loss:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.6f}", flush=True)


# =====================================================================
# FROM-SCRATCH BASELINE (with labels)
# =====================================================================

class BaselineMLP(nn.Module):
    """Standard MLP trained with cross-entropy for the baseline comparison."""
    def __init__(self, input_dim=3072, hidden_widths=None, num_classes=10):
        super().__init__()
        if hidden_widths is None:
            hidden_widths = [1024, 1024, 1024]
        self.hidden_widths = hidden_widths
        dims = [input_dim] + hidden_widths
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_widths)):
            self.hidden.append(nn.Linear(dims[i], dims[i + 1]))
        self.classifier = nn.Linear(hidden_widths[-1], num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = x.view(x.size(0), -1)
        for layer in self.hidden:
            h = F.relu(layer(h))
        return self.classifier(h)

    def get_last_layer_codes(self, x):
        """Get last hidden layer sign codes for kNN."""
        h = x.view(x.size(0), -1)
        for layer in self.hidden:
            z = layer(h)
            h = F.relu(z)
        return (z > 0).float()  # pre-activation signs at last layer


def train_baseline(model, train_loader, test_loader, device, epochs=200, lr=1e-3, wd=1e-4):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            opt.step()
        scheduler.step()

        if ep % 20 == 0 or ep == epochs:
            model.eval()
            c = t = 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    c += (model(x).argmax(1) == y).sum().item()
                    t += y.size(0)
            print(f"    [from_scratch] ep {ep:3d}  acc={c/t:.4f}", flush=True)


# =====================================================================
# EVALUATION
# =====================================================================

@torch.no_grad()
def hamming_knn(query_codes, train_codes, train_labels, k=10, chunk=256):
    """
    Hamming-space kNN.
    query_codes, train_codes: {0, 1} tensors of shape [N, D]
    Returns predicted labels for each query.
    """
    # Convert to ±1 for fast dot-product Hamming
    q = 2 * query_codes - 1    # [N_q, D]
    t = 2 * train_codes - 1    # [N_t, D]
    t_T = t.T.contiguous()     # [D, N_t]

    N_q = q.size(0)
    predictions = []

    for start in range(0, N_q, chunk):
        end = min(start + chunk, N_q)
        sims = q[start:end] @ t_T             # [chunk, N_t]  higher = more similar
        _, topk_idx = sims.topk(k, dim=1)     # [chunk, k]
        topk_labels = train_labels[topk_idx]   # [chunk, k]
        preds = topk_labels.mode(dim=1).values # [chunk]
        predictions.append(preds)

    return torch.cat(predictions)


@torch.no_grad()
def evaluate_knn(student, teacher, train_loader, test_loader, device,
                 teacher_train_codes, teacher_train_labels, k=10,
                 use_teacher_codebook=True):
    """
    Evaluate student via Hamming kNN.

    Protocol A: student encodes both train & test, kNN in student space.
    Protocol B: student encodes test, kNN against teacher's train codes.
    """
    student.eval()
    teacher.eval()

    # Encode test set with student
    test_codes_list = []
    test_labels_list = []
    for x, y in test_loader:
        x = x.to(device)
        codes = student.encode(x)
        test_codes_list.append(codes.cpu())
        test_labels_list.append(y)
    test_codes = torch.cat(test_codes_list)
    test_labels = torch.cat(test_labels_list)

    results = {}

    # Protocol B: student test codes → kNN against teacher train codes
    if use_teacher_codebook:
        preds_B = hamming_knn(test_codes, teacher_train_codes, teacher_train_labels, k=k)
        acc_B = (preds_B == test_labels).float().mean().item()
        results["protocol_B_acc"] = acc_B

    # Protocol A: student encodes both train and test
    train_codes_list = []
    train_labels_list = []
    for x, y in train_loader:
        x = x.to(device)
        codes = student.encode(x)
        train_codes_list.append(codes.cpu())
        train_labels_list.append(y)
    student_train_codes = torch.cat(train_codes_list)
    student_train_labels = torch.cat(train_labels_list)

    preds_A = hamming_knn(test_codes, student_train_codes, student_train_labels, k=k)
    acc_A = (preds_A == test_labels).float().mean().item()
    results["protocol_A_acc"] = acc_A

    # Bit agreement with teacher on test set (encode test with teacher too)
    teacher_test_codes_list = []
    for x, _ in test_loader:
        x = x.to(device)
        codes = teacher.extract_sign_codes(x)
        teacher_test_codes_list.append((codes["block4_preact"] > 0).float().cpu())
    teacher_test_codes = torch.cat(teacher_test_codes_list)

    bit_agreement = (test_codes == teacher_test_codes).float().mean().item()
    results["bit_agreement"] = bit_agreement

    # Active fraction (should be ~0.5 if codes are informative)
    results["active_frac"] = test_codes.mean().item()

    return results


@torch.no_grad()
def evaluate_baseline_knn(model, train_loader, test_loader, device, k=10):
    """Evaluate baseline MLP's own gate-kNN accuracy."""
    model.eval()

    train_codes, train_labels = [], []
    for x, y in train_loader:
        x = x.to(device)
        codes = model.get_last_layer_codes(x)
        train_codes.append(codes.cpu())
        train_labels.append(y)
    train_codes = torch.cat(train_codes)
    train_labels = torch.cat(train_labels)

    test_codes, test_labels = [], []
    for x, y in test_loader:
        x = x.to(device)
        codes = model.get_last_layer_codes(x)
        test_codes.append(codes.cpu())
        test_labels.append(y)
    test_codes = torch.cat(test_codes)
    test_labels = torch.cat(test_labels)

    preds = hamming_knn(test_codes, train_codes, train_labels, k=k)
    acc = (preds == test_labels).float().mean().item()
    active_frac = test_codes.mean().item()
    return {"knn_acc": acc, "active_frac": active_frac}


@torch.no_grad()
def compute_delta(labels, codes, num_classes=10):
    """Compute distributed agreement Δ."""
    labels = labels.cpu()
    gates = codes.float().cpu()
    N, D = gates.shape

    p_by_class = torch.zeros(num_classes, D, dtype=torch.float64)
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for c in range(num_classes):
        mask = labels == c
        n_c = mask.sum().item()
        if n_c > 0:
            p_by_class[c] = gates[mask].sum(dim=0, dtype=torch.float64) / n_c
            counts[c] = n_c

    C = int((counts > 0).sum().item())
    if C < 2:
        return 0.0

    p_bar = p_by_class[counts > 0].mean(dim=0)
    var_c = ((p_by_class[counts > 0] - p_bar.unsqueeze(0)) ** 2).mean(dim=0)
    delta_j = (2 * C / (C - 1)) * var_c
    return float(delta_j.mean().item())


# =====================================================================
# PLOTTING
# =====================================================================

def make_plots(all_results, teacher_info, outdir):
    outdir = Path(outdir)

    # Collect methods and configs
    methods = []
    seen = set()
    for r in all_results:
        key = r["method"]
        if key not in seen:
            methods.append(key)
            seen.add(key)

    # --- Main bar chart: Protocol B accuracy ---
    fig, ax = plt.subplots(figsize=(16, 8))
    configs = sorted(set((r["depth"], r["width"]) for r in all_results))
    x_pos = np.arange(len(configs))
    bw = 0.8 / max(len(methods), 1)
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))

    for i, method in enumerate(methods):
        accs = []
        for d, w in configs:
            r = next((r for r in all_results if r["method"] == method
                       and r["depth"] == d and r["width"] == w), None)
            if r is None:
                accs.append(0)
            elif "protocol_B_acc" in r:
                accs.append(r["protocol_B_acc"])
            else:
                accs.append(r.get("knn_acc", r.get("test_acc", 0)))
        ax.bar(x_pos + i * bw, accs, bw, label=method, color=colors[i])

    ax.axhline(teacher_info["teacher_acc"], color="red", linestyle="--",
               linewidth=2, label=f"Teacher ({teacher_info['teacher_acc']:.3f})")
    ax.axhline(teacher_info["teacher_knn"], color="red", linestyle=":",
               linewidth=1.5, label=f"Teacher kNN ({teacher_info['teacher_knn']:.3f})")
    ax.set_xlabel("Architecture (depth × width)")
    ax.set_ylabel("Accuracy (Protocol B: kNN against teacher codebook)")
    ax.set_title("Sign Code Distillation: MLP never sees labels,\n"
                 "classification by Hamming kNN only")
    ax.set_xticks(x_pos + bw * len(methods) / 2)
    ax.set_xticklabels([f"L{d}×W{w}" for d, w in configs], rotation=45, ha="right")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(outdir / "main_accuracy.png", dpi=200)
    plt.close(fig)

    # --- Protocol A vs Protocol B ---
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, method in enumerate(methods):
        subset = [r for r in all_results if r["method"] == method
                  and "protocol_A_acc" in r and "protocol_B_acc" in r]
        if subset:
            A = [r["protocol_A_acc"] for r in subset]
            B = [r["protocol_B_acc"] for r in subset]
            ax.scatter(A, B, label=method, color=colors[i], s=80)
    lims = [0.2, 1.0]
    ax.plot(lims, lims, "k--", alpha=0.3)
    ax.set_xlabel("Protocol A (student's own codebook)")
    ax.set_ylabel("Protocol B (teacher's codebook)")
    ax.set_title("Protocol A vs Protocol B")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "protocol_A_vs_B.png", dpi=200)
    plt.close(fig)

    # --- Bit agreement ---
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, method in enumerate(methods):
        subset = sorted([r for r in all_results if r["method"] == method
                         and "bit_agreement" in r],
                        key=lambda r: (r["depth"], r["width"]))
        if subset:
            vals = [r["bit_agreement"] for r in subset]
            labels_cfg = [f"L{r['depth']}×W{r['width']}" for r in subset]
            ax.bar(np.arange(len(vals)) + i * bw, vals, bw,
                   label=method, color=colors[i])
    ax.axhline(0.5, color="gray", linestyle=":", label="chance (0.5)")
    ax.set_ylabel("Bit Agreement with Teacher")
    ax.set_title("Fraction of Bits Matching Teacher's PRE-RELU Sign Code")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outdir / "bit_agreement.png", dpi=200)
    plt.close(fig)

    # --- Summary table ---
    fig, ax = plt.subplots(figsize=(20, max(4, 0.35 * len(all_results) + 2)))
    ax.axis("off")
    headers = ["Method", "Depth", "Width", "Params",
               "Proto A", "Proto B", "Bit Agr", "Active%", "Δ"]
    rows = []
    for r in sorted(all_results, key=lambda r: (r["method"], r["depth"], r["width"])):
        rows.append([
            r["method"][:22],
            str(r["depth"]),
            str(r["width"]),
            f"{r['n_params']/1e6:.2f}M",
            f"{r.get('protocol_A_acc', r.get('knn_acc', 0)):.4f}",
            f"{r.get('protocol_B_acc', 0):.4f}",
            f"{r.get('bit_agreement', 0):.3f}",
            f"{r.get('active_frac', 0):.3f}",
            f"{r.get('Delta', 0):.4f}",
        ])
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    for j in range(len(headers)):
        table[0, j].set_facecolor("#2F5D8A")
        table[0, j].set_text_props(color="white", fontweight="bold")
    fig.suptitle("Sign Code Distillation — Full Results", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "summary_table.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--outdir", default="./results_distill_pure")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-ckpt", default="results_distill/teacher_resnet18.pt",
                        help="Path to trained teacher checkpoint")
    parser.add_argument("--train-teacher", action="store_true",
                        help="Train teacher from scratch instead of loading")
    parser.add_argument("--teacher-epochs", type=int, default=200)
    parser.add_argument("--student-epochs", type=int, default=200)
    parser.add_argument("--student-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--knn-k", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SIGN CODE DISTILLATION — PURE VERSION")
    print("The student NEVER sees labels. Classification by kNN only.")
    print("=" * 70)

    # ---- Data ----
    train_set, test_set = get_cifar10(args.data_root)
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512,
                             shuffle=False, num_workers=4, pin_memory=True)
    # Non-shuffled for extracting codes
    train_loader_ordered = DataLoader(train_set, batch_size=512,
                                      shuffle=False, num_workers=4, pin_memory=True)

    # ---- Teacher ----
    teacher = ResNet18(num_classes=10)
    if args.train_teacher or not Path(args.teacher_ckpt).exists():
        print("\nTraining ResNet-18 teacher...")
        from torchvision import datasets as ds
        train_aug = ds.CIFAR10(root=args.data_root, train=True, download=False,
                               transform=transforms.Compose([
                                   transforms.RandomCrop(32, padding=4),
                                   transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(),
                                   transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
                               ]))
        train_aug_loader = DataLoader(train_aug, batch_size=args.batch_size,
                                      shuffle=True, num_workers=4, pin_memory=True)
        teacher.to(device)
        opt = torch.optim.SGD(teacher.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.teacher_epochs)
        for ep in range(1, args.teacher_epochs + 1):
            teacher.train()
            for x, y in train_aug_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(teacher(x), y).backward()
                opt.step()
            sched.step()
            if ep % 20 == 0:
                teacher.eval()
                c = t = 0
                with torch.no_grad():
                    for x, y in test_loader:
                        x, y = x.to(device), y.to(device)
                        c += (teacher(x).argmax(1) == y).sum().item()
                        t += y.size(0)
                print(f"  Teacher ep {ep:3d}  acc={c/t:.4f}")
        Path(args.teacher_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(teacher.state_dict(), args.teacher_ckpt)
        print(f"  Saved to {args.teacher_ckpt}")
    else:
        print(f"\nLoading teacher from {args.teacher_ckpt}")
        teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location="cpu",
                                            weights_only=True))
    teacher.to(device)
    teacher.eval()

    # Teacher accuracy
    c = t = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            c += (teacher(x).argmax(1) == y).sum().item()
            t += y.size(0)
    teacher_acc = c / t
    print(f"Teacher test accuracy: {teacher_acc:.4f}")

    # ---- Extract teacher codes ----
    print("\nExtracting teacher codes...")
    teacher_train_data = extract_all_codes(teacher, train_loader_ordered, device)
    teacher_test_data  = extract_all_codes(teacher, test_loader, device)

    # Verify pre-ReLU extraction
    print("\nTeacher code statistics (MUST be ~0.5, NOT 1.0):")
    for bname in ["block1", "block2", "block3", "block4"]:
        signs = teacher_train_data[f"{bname}_signs"]
        dim = teacher_train_data[f"{bname}_dim"]
        frac = signs.mean().item()
        print(f"  {bname}: dim={dim}, active_frac={frac:.3f}"
              f"  {'✓ GOOD' if 0.3 < frac < 0.7 else '✗ BAD — still post-ReLU!'}")

    # Teacher's own kNN
    teacher_train_codes = teacher_train_data["block4_signs"]
    teacher_train_labels = teacher_train_data["labels"]
    teacher_test_codes = teacher_test_data["block4_signs"]
    teacher_test_labels = teacher_test_data["labels"]

    teacher_knn_preds = hamming_knn(teacher_test_codes, teacher_train_codes,
                                     teacher_train_labels, k=args.knn_k)
    teacher_knn = (teacher_knn_preds == teacher_test_labels).float().mean().item()
    teacher_delta = compute_delta(teacher_train_labels, teacher_train_codes)

    print(f"\nTeacher gate-kNN accuracy: {teacher_knn:.4f}")
    print(f"Teacher Δ: {teacher_delta:.4f}")

    teacher_info = {
        "teacher_acc": teacher_acc,
        "teacher_knn": teacher_knn,
        "teacher_Delta": teacher_delta,
    }

    # ---- Student configurations ----
    arch_configs = [
        # (depth, width, description)
        (3, 512,  "3×512"),
        (3, 1024, "3×1024"),
        (3, 2048, "3×2048"),
        (4, 512,  "4×512"),
        (4, 1024, "4×1024"),
        (4, 2048, "4×2048"),
        (6, 1024, "6×1024"),
        (6, 2048, "6×2048"),
    ]

    # For each architecture, which teacher blocks to match
    # block1=64dim, block2=128dim, block3=256dim, block4=512dim
    teacher_block_dims = {"block1": 64, "block2": 128, "block3": 256, "block4": 512}

    # Loss function configs: (name, loss_fn, mode)
    loss_configs = [
        ("bce_last",     loss_bce_last_only,     "last_only"),
        ("mse_last",     loss_mse_last_only,     "last_only"),
        ("hybrid_last",  loss_hybrid_last_only,  "last_only"),
        ("bce_multi",    loss_bce_multilayer,     "multi_layer"),
        ("mse_multi",    loss_mse_multilayer,     "multi_layer"),
        ("hybrid_multi", loss_hybrid_multilayer,  "multi_layer"),
    ]

    all_results = []

    # ---- Run from-scratch baselines ----
    print(f"\n{'='*70}")
    print("FROM-SCRATCH BASELINES (with labels)")
    print(f"{'='*70}")

    for depth, width, desc in arch_configs:
        print(f"\n  Baseline: depth={depth}, width={width}")
        set_seed(args.seed)

        model = BaselineMLP(input_dim=3072, hidden_widths=[width]*depth, num_classes=10)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"    Params: {n_params:,}")

        t0 = time.time()
        train_baseline(model, train_loader, test_loader, device,
                       epochs=args.student_epochs, lr=args.student_lr)
        train_time = time.time() - t0

        model.eval()
        c = t = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                c += (model(x).argmax(1) == y).sum().item()
                t += y.size(0)
        test_acc = c / t

        knn_info = evaluate_baseline_knn(model, train_loader_ordered, test_loader, device,
                                          k=args.knn_k)

        result = {
            "method": "from_scratch",
            "depth": depth,
            "width": width,
            "n_params": n_params,
            "test_acc": test_acc,
            "knn_acc": knn_info["knn_acc"],
            "active_frac": knn_info["active_frac"],
            "train_time": train_time,
        }
        all_results.append(result)
        print(f"    test_acc={test_acc:.4f}  knn_acc={knn_info['knn_acc']:.4f}  "
              f"active_frac={knn_info['active_frac']:.3f}  time={train_time:.0f}s")

    # ---- Run sign code distillation ----
    for depth, width, desc in arch_configs:
        print(f"\n{'='*70}")
        print(f"SIGN CODE DISTILLATION: depth={depth}, width={width}")
        print(f"{'='*70}")

        for loss_name, loss_fn, mode in loss_configs:
            print(f"\n  Training: {loss_name} (mode={mode})")
            set_seed(args.seed + hash(loss_name) % 10000)

            # Build layer mapping: student layer → teacher block
            if mode == "last_only":
                # Only last student layer → block4
                teacher_dims = {str(depth - 1): 512}
                layer_mapping = {depth - 1: "block4"}
            else:
                # Multi-layer: map last N student layers to last N teacher blocks
                # blocks are: block1(64), block2(128), block3(256), block4(512)
                teacher_dims = {}
                layer_mapping = {}
                n_blocks = min(depth, 4)
                block_names = ["block1", "block2", "block3", "block4"]
                for i in range(n_blocks):
                    student_layer = depth - n_blocks + i
                    teacher_block = 4 - n_blocks + i
                    bname = block_names[teacher_block]
                    t_dim = teacher_block_dims[bname]
                    teacher_dims[str(student_layer)] = t_dim
                    layer_mapping[student_layer] = bname

            student = SignCodeMLP(
                input_dim=3072,
                hidden_widths=[width] * depth,
                teacher_dims=teacher_dims,
                mode=mode,
            )
            n_params = sum(p.numel() for p in student.parameters())
            print(f"    Params: {n_params:,}")
            print(f"    Layer mapping: {layer_mapping}")
            print(f"    Teacher dims: {teacher_dims}")

            t0 = time.time()
            train_student(
                student, teacher, train_loader, device,
                loss_fn=loss_fn, loss_name=loss_name,
                epochs=args.student_epochs, lr=args.student_lr,
                mode=mode, layer_mapping=layer_mapping,
            )
            train_time = time.time() - t0

            # Evaluate
            print(f"    Evaluating...")
            eval_results = evaluate_knn(
                student, teacher, train_loader_ordered, test_loader, device,
                teacher_train_codes, teacher_train_labels, k=args.knn_k,
            )

            # Compute Δ on student's own train codes
            student.eval()
            student_train_codes_list = []
            student_train_labels_list = []
            for x, y in train_loader_ordered:
                x = x.to(device)
                codes = student.encode(x)
                student_train_codes_list.append(codes.cpu())
                student_train_labels_list.append(y)
            student_train_codes_cat = torch.cat(student_train_codes_list)
            student_train_labels_cat = torch.cat(student_train_labels_list)
            delta = compute_delta(student_train_labels_cat, student_train_codes_cat)

            result = {
                "method": loss_name,
                "depth": depth,
                "width": width,
                "n_params": n_params,
                "protocol_A_acc": eval_results["protocol_A_acc"],
                "protocol_B_acc": eval_results["protocol_B_acc"],
                "bit_agreement": eval_results["bit_agreement"],
                "active_frac": eval_results["active_frac"],
                "Delta": delta,
                "train_time": train_time,
            }
            all_results.append(result)

            print(f"    Proto A={eval_results['protocol_A_acc']:.4f}  "
                  f"Proto B={eval_results['protocol_B_acc']:.4f}  "
                  f"bit_agree={eval_results['bit_agreement']:.3f}  "
                  f"active={eval_results['active_frac']:.3f}  "
                  f"Δ={delta:.4f}  time={train_time:.0f}s")

            # Save intermediate
            with open(outdir / "results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # ---- Final summary ----
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"Teacher: acc={teacher_acc:.4f}, kNN={teacher_knn:.4f}, Δ={teacher_delta:.4f}")
    print()
    print(f"{'Method':<18} {'Arch':<10} {'Params':<8} {'ProtoA':>7} {'ProtoB':>7} "
          f"{'BitAgr':>7} {'Actv%':>6} {'Δ':>7}")
    print("-" * 85)
    for r in sorted(all_results, key=lambda x: (-x.get("protocol_B_acc",
                                                         x.get("knn_acc", 0)))):
        proto_a = r.get("protocol_A_acc", r.get("knn_acc", 0))
        proto_b = r.get("protocol_B_acc", 0)
        print(f"{r['method']:<18} L{r['depth']}×W{r['width']:<5} "
              f"{r['n_params']/1e6:>6.2f}M {proto_a:>7.4f} {proto_b:>7.4f} "
              f"{r.get('bit_agreement', 0):>7.3f} {r.get('active_frac', 0):>6.3f} "
              f"{r.get('Delta', 0):>7.4f}")

    # ---- Plots ----
    print("\nGenerating plots...")
    make_plots(all_results, teacher_info, outdir)

    with open(outdir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll results saved to {outdir.resolve()}")
    print("Done!")


if __name__ == "__main__":
    main()