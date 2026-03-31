#!/usr/bin/env python3
"""
Sign Code Distillation Experiment
==================================

This script runs the full sign code distillation experiment:

1. Train a ResNet-18 teacher on CIFAR-10
2. Extract sign codes (binary activation patterns) at each block
3. Train MLP students with various loss functions:
   - From scratch (CE only)
   - Soft-label knowledge distillation
   - Sign code distillation (BCE on sign codes)
   - Pre-activation distillation (MSE on pre-activations)
   - Hybrid loss (MSE + BCE + neighbor geometry)
   - Multi-layer sign code distillation
4. Evaluate: test accuracy, gate-kNN accuracy, Δ, bit agreement

Usage:
    python sign_code_distillation.py --device cuda:0 --outdir results_distill

Expected runtime on H100: ~2-3 hours for all configurations.
"""

import argparse
import json
import math
import os
import random
import time
from itertools import product as iterproduct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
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
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def build_cifar10(root="./data"):
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    train = datasets.CIFAR10(root=root, train=True, download=True, transform=train_tfm)
    test = datasets.CIFAR10(root=root, train=False, download=True, transform=test_tfm)
    # Non-augmented version for code extraction
    train_clean = datasets.CIFAR10(root=root, train=True, download=False, transform=test_tfm)
    return train, test, train_clean


# =====================================================================
# TEACHER: ResNet-18
# =====================================================================

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self._pre_relu = None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        self._pre_relu = out
        out = F.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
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
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out).flatten(1)
        return self.fc(out)

    def forward_with_codes(self, x):
        """Return logits + per-block pre-activations and sign codes."""
        h = F.relu(self.bn1(self.conv1(x)))

        h1 = self.layer1(h)
        h2 = self.layer2(h1)
        h3 = self.layer3(h2)
        h4 = self.layer4(h3)

        pre_relu_1 = self.layer1[-1]._pre_relu
        pre_relu_2 = self.layer2[-1]._pre_relu
        pre_relu_3 = self.layer3[-1]._pre_relu
        pre_relu_4 = self.layer4[-1]._pre_relu

        pooled = self.avgpool(h4).flatten(1)
        logits = self.fc(pooled)

        def spatial_compress(feat, grid=2):
            B, C, H, W = feat.shape
            ph = H // grid
            pw = W // grid
            if ph == 0 or pw == 0:
                return feat.mean(dim=(2, 3))
            feat_patches = feat.unfold(2, ph, ph).unfold(3, pw, pw)
            patch_means = feat_patches.mean(dim=(-2, -1))
            return patch_means.reshape(B, -1)

        codes = {
            "block1": {"h": spatial_compress(pre_relu_1), "pooled": self.avgpool(pre_relu_1).flatten(1)},
            "block2": {"h": spatial_compress(pre_relu_2), "pooled": self.avgpool(pre_relu_2).flatten(1)},
            "block3": {"h": spatial_compress(pre_relu_3), "pooled": self.avgpool(pre_relu_3).flatten(1)},
            "block4": {"h": self.avgpool(pre_relu_4).flatten(1)},
        }
        return logits, codes


def train_teacher(model, train_loader, test_loader, device, epochs=200, lr=0.1):
    """Train ResNet-18 with standard SGD + cosine schedule."""
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        scheduler.step()

        if ep % 10 == 0 or ep == epochs:
            acc = evaluate_accuracy(model, test_loader, device)
            best_acc = max(best_acc, acc)
            print(f"  Teacher [ep {ep:3d}] loss={total_loss/len(train_loader):.4f} "
                  f"test_acc={acc:.4f} best={best_acc:.4f} lr={scheduler.get_last_lr()[0]:.6f}")

    return best_acc


# =====================================================================
# EXTRACT TEACHER CODES
# =====================================================================

@torch.no_grad()
def extract_teacher_codes(model, loader, device):
    """Extract sign codes, pre-activations, logits, and soft labels from teacher."""
    model.eval()
    all_labels = []
    all_logits = []
    all_soft_labels = []
    # Per-block: store the globally-pooled activations (continuous) for each block
    block_activations = {"block1": [], "block2": [], "block3": [], "block4": []}
    # Also store the spatially-compressed activations for earlier blocks
    block_spatial = {"block1": [], "block2": [], "block3": []}

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, codes = model.forward_with_codes(x)
        all_labels.append(y.cpu())
        all_logits.append(logits.cpu().float())
        all_soft_labels.append(F.softmax(logits, dim=1).cpu().float())

        # Block 4 (after avgpool): 512-dim
        block_activations["block4"].append(codes["block4"]["h"].cpu().float())
        # Block 1-3: globally pooled versions for dimension-compatible matching
        for bname in ["block1", "block2", "block3"]:
            block_activations[bname].append(codes[bname]["pooled"].cpu().float())
            block_spatial[bname].append(codes[bname]["h"].cpu().float())

    result = {
        "labels": torch.cat(all_labels),
        "logits": torch.cat(all_logits),
        "soft_labels": torch.cat(all_soft_labels),
    }

    for bname in block_activations:
        act = torch.cat(block_activations[bname])
        result[f"{bname}_act"] = act
        result[f"{bname}_signs"] = (act > 0).float()

    for bname in block_spatial:
        sp = torch.cat(block_spatial[bname])
        result[f"{bname}_spatial"] = sp
        result[f"{bname}_spatial_signs"] = (sp > 0).float()

    return result


@torch.no_grad()
def get_teacher_batch_data(model, x, last_layer_proj=None):
    """Compute teacher targets for a single training batch."""
    logits, codes = model.forward_with_codes(x)
    teacher_data = {
        "logits": logits.float(),
        "soft_labels": F.softmax(logits, dim=1).float(),
        "block4_act": codes["block4"]["h"].float(),
    }
    if last_layer_proj is not None:
        teacher_data["block4_act"] = teacher_data["block4_act"] @ last_layer_proj
    teacher_data["block4_signs"] = (teacher_data["block4_act"] > 0).float()

    for bname in ["block1", "block2", "block3"]:
        pooled = codes[bname]["pooled"].float()
        teacher_data[f"{bname}_act"] = pooled
        teacher_data[f"{bname}_signs"] = (pooled > 0).float()

    return teacher_data


# =====================================================================
# STUDENT: MLP
# =====================================================================

class StudentMLP(nn.Module):
    """Multi-layer ReLU MLP with auxiliary sign-code output heads."""

    def __init__(self, input_dim=3072, num_classes=10, widths=None, teacher_dims=None):
        """
        Args:
            widths: list of hidden layer widths, e.g. [512, 512, 512]
            teacher_dims: dict mapping layer index -> teacher code dimension
                          for auxiliary sign-code matching heads.
                          e.g. {0: 64, 1: 128, 2: 512} means layer 0 matches
                          a 64-dim teacher code, etc.
        """
        super().__init__()
        if widths is None:
            widths = [512, 512, 512]
        self.widths = widths
        self.num_layers = len(widths)

        # Hidden layers
        dims = [input_dim] + widths
        self.hidden = nn.ModuleList()
        for i in range(len(widths)):
            self.hidden.append(nn.Linear(dims[i], dims[i + 1]))

        # Classification head
        self.classifier = nn.Linear(widths[-1], num_classes)

        # Auxiliary projection heads for sign-code matching
        self.aux_heads = nn.ModuleDict()
        if teacher_dims is not None:
            for layer_idx, teacher_dim in teacher_dims.items():
                key = f"aux_{layer_idx}"
                student_dim = widths[int(layer_idx)]
                if student_dim != teacher_dim:
                    self.aux_heads[key] = nn.Linear(student_dim, teacher_dim)
                else:
                    self.aux_heads[key] = nn.Identity()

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

    def forward_with_intermediates(self, x):
        """Return logits, per-layer pre-activations, activations, and gate codes."""
        h = x.view(x.size(0), -1)
        pre_acts = []
        acts = []
        gates = []
        for layer in self.hidden:
            z = layer(h)
            pre_acts.append(z)
            h = F.relu(z)
            acts.append(h)
            gates.append((z > 0).float())
        logits = self.classifier(h)
        return logits, pre_acts, acts, gates

    def forward_with_aux(self, x):
        """Return logits + auxiliary projections for sign-code matching."""
        h = x.view(x.size(0), -1)
        pre_acts = []
        acts = []
        aux_outputs = {}

        for i, layer in enumerate(self.hidden):
            z = layer(h)
            pre_acts.append(z)
            h = F.relu(z)
            acts.append(h)

            key = f"aux_{i}"
            if key in self.aux_heads:
                # Project the pre-activation through the auxiliary head
                aux_outputs[i] = self.aux_heads[key](z)

        logits = self.classifier(h)
        return logits, pre_acts, acts, aux_outputs


# =====================================================================
# LOSS FUNCTIONS
# =====================================================================

def loss_from_scratch(logits, labels, **kwargs):
    """Standard cross-entropy."""
    return F.cross_entropy(logits, labels)


def loss_soft_label_kd(logits, labels, soft_labels=None, T=4.0, alpha=0.7, **kwargs):
    """Standard knowledge distillation with soft labels."""
    ce = F.cross_entropy(logits, labels)
    if soft_labels is None:
        return ce
    kd = F.kl_div(
        F.log_softmax(logits / T, dim=1),
        F.softmax(soft_labels / T, dim=1),
        reduction="batchmean",
    ) * T * T
    return alpha * kd + (1 - alpha) * ce


def loss_sign_bce_last(logits, labels, pre_acts=None, teacher_signs=None,
                        alpha_ce=0.3, alpha_bce=0.7, **kwargs):
    """BCE on sign codes at the last layer only."""
    ce = F.cross_entropy(logits, labels)
    if pre_acts is None or teacher_signs is None:
        return ce
    # Last layer pre-activation
    z_last = pre_acts[-1]
    target = teacher_signs  # {0, 1}
    bce = F.binary_cross_entropy_with_logits(z_last, target)
    return alpha_ce * ce + alpha_bce * bce


def loss_mse_preact_last(logits, labels, pre_acts=None, teacher_preact=None,
                          alpha_ce=0.3, alpha_mse=0.7, **kwargs):
    """MSE on pre-activations at the last layer."""
    ce = F.cross_entropy(logits, labels)
    if pre_acts is None or teacher_preact is None:
        return ce
    z_last = pre_acts[-1]
    mse = F.mse_loss(z_last, teacher_preact)
    return alpha_ce * ce + alpha_mse * mse


def loss_hybrid_last(logits, labels, pre_acts=None, teacher_preact=None,
                      teacher_signs=None, alpha_ce=0.2, alpha_mse=0.4,
                      alpha_bce=0.4, **kwargs):
    """Hybrid: MSE + BCE + CE at last layer."""
    ce = F.cross_entropy(logits, labels)
    if pre_acts is None or teacher_preact is None or teacher_signs is None:
        return ce
    z_last = pre_acts[-1]
    mse = F.mse_loss(z_last, teacher_preact)
    bce = F.binary_cross_entropy_with_logits(z_last, teacher_signs)
    return alpha_ce * ce + alpha_mse * mse + alpha_bce * bce


def loss_sign_bce_multilayer(logits, labels, aux_outputs=None, teacher_signs_by_layer=None,
                              alpha_ce=0.2, alpha_bce_per_layer=0.2, **kwargs):
    """BCE on sign codes at multiple layers."""
    ce = F.cross_entropy(logits, labels)
    if aux_outputs is None or teacher_signs_by_layer is None:
        return ce
    bce_total = 0.0
    count = 0
    for layer_idx, aux_z in aux_outputs.items():
        if layer_idx in teacher_signs_by_layer:
            target = teacher_signs_by_layer[layer_idx]
            bce_total += F.binary_cross_entropy_with_logits(aux_z, target)
            count += 1
    if count > 0:
        bce_total /= count
    return alpha_ce * ce + alpha_bce_per_layer * count * bce_total


def loss_mse_multilayer(logits, labels, aux_outputs=None, teacher_acts_by_layer=None,
                         alpha_ce=0.2, alpha_mse_per_layer=0.2, **kwargs):
    """MSE on pre-activations at multiple layers."""
    ce = F.cross_entropy(logits, labels)
    if aux_outputs is None or teacher_acts_by_layer is None:
        return ce
    mse_total = 0.0
    count = 0
    for layer_idx, aux_z in aux_outputs.items():
        if layer_idx in teacher_acts_by_layer:
            target = teacher_acts_by_layer[layer_idx]
            mse_total += F.mse_loss(aux_z, target)
            count += 1
    if count > 0:
        mse_total /= count
    return alpha_ce * ce + alpha_mse_per_layer * count * mse_total


def loss_hybrid_multilayer(logits, labels, aux_outputs=None, pre_acts=None,
                            teacher_acts_by_layer=None, teacher_signs_by_layer=None,
                            alpha_ce=0.15, alpha_mse=0.35, alpha_bce=0.35,
                            alpha_soft=0.15, soft_labels=None, T=4.0, **kwargs):
    """The kitchen sink: MSE + BCE multilayer + soft KD + CE."""
    ce = F.cross_entropy(logits, labels)
    # Soft KD
    kd = 0.0
    if soft_labels is not None:
        kd = F.kl_div(
            F.log_softmax(logits / T, dim=1),
            F.softmax(soft_labels / T, dim=1),
            reduction="batchmean",
        ) * T * T

    # Multi-layer losses
    mse_total = 0.0
    bce_total = 0.0
    count = 0
    if aux_outputs is not None:
        for layer_idx, aux_z in aux_outputs.items():
            if teacher_acts_by_layer is not None and layer_idx in teacher_acts_by_layer:
                mse_total += F.mse_loss(aux_z, teacher_acts_by_layer[layer_idx])
            if teacher_signs_by_layer is not None and layer_idx in teacher_signs_by_layer:
                bce_total += F.binary_cross_entropy_with_logits(aux_z, teacher_signs_by_layer[layer_idx])
            count += 1
    if count > 0:
        mse_total /= count
        bce_total /= count

    return alpha_ce * ce + alpha_soft * kd + alpha_mse * mse_total + alpha_bce * bce_total


def loss_geometry_preserving(logits, labels, pre_acts=None, teacher_preact=None,
                              teacher_signs=None, alpha_ce=0.15, alpha_mse=0.3,
                              alpha_bce=0.3, alpha_geo=0.25, **kwargs):
    """Hybrid + pairwise Hamming distance preservation within minibatch."""
    ce = F.cross_entropy(logits, labels)
    if pre_acts is None or teacher_preact is None or teacher_signs is None:
        return ce

    z_last = pre_acts[-1]
    mse = F.mse_loss(z_last, teacher_preact)
    bce = F.binary_cross_entropy_with_logits(z_last, teacher_signs)

    # Geometry: preserve pairwise Hamming distances within the batch
    student_bits = (z_last > 0).float()
    teacher_bits = teacher_signs
    B = student_bits.size(0)

    if B > 1:
        # Sample pairs for efficiency
        n_pairs = min(B * (B - 1) // 2, 512)
        idx1 = torch.randint(0, B, (n_pairs,), device=z_last.device)
        idx2 = torch.randint(0, B, (n_pairs,), device=z_last.device)
        # Avoid self-pairs
        mask = idx1 != idx2
        idx1, idx2 = idx1[mask], idx2[mask]

        if idx1.numel() > 0:
            # Hamming distances (normalised)
            D = student_bits.size(1)
            student_dH = (student_bits[idx1] != student_bits[idx2]).float().mean(dim=1)
            teacher_dH = (teacher_bits[idx1] != teacher_bits[idx2]).float().mean(dim=1)
            geo = F.mse_loss(student_dH, teacher_dH)
        else:
            geo = torch.tensor(0.0, device=z_last.device)
    else:
        geo = torch.tensor(0.0, device=z_last.device)

    return alpha_ce * ce + alpha_mse * mse + alpha_bce * bce + alpha_geo * geo


# =====================================================================
# TRAINING LOOP FOR STUDENTS
# =====================================================================

def train_student(model, train_loader, test_loader, device, loss_fn, loss_name,
                  epochs=200, lr=1e-3, wd=1e-4, teacher_model=None,
                  teacher_last_proj=None, use_aux=False):
    """Train student MLP with the given loss function."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc = 0.0
    if teacher_model is not None:
        teacher_model.to(device)
        teacher_model.eval()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            opt.zero_grad(set_to_none=True)

            if use_aux:
                logits, pre_acts, acts, aux_outputs = model.forward_with_aux(x)
            else:
                logits, pre_acts, acts, gates = model.forward_with_intermediates(x)
                aux_outputs = None

            # Build loss kwargs
            loss_kwargs = {
                "logits": logits,
                "labels": y,
                "pre_acts": pre_acts,
            }

            if teacher_model is not None:
                teacher_data = get_teacher_batch_data(
                    teacher_model, x, last_layer_proj=teacher_last_proj
                )
                loss_kwargs["soft_labels"] = teacher_data["soft_labels"]
                loss_kwargs["teacher_preact"] = teacher_data["block4_act"]
                loss_kwargs["teacher_signs"] = teacher_data["block4_signs"]
                if aux_outputs is not None:
                    loss_kwargs["aux_outputs"] = aux_outputs
                    num_layers = len(model.hidden) if hasattr(model, "hidden") else model.num_layers
                    teacher_acts_remapped = {}
                    teacher_signs_remapped = {}
                    for student_layer in range(num_layers):
                        teacher_block = 4 - num_layers + student_layer
                        block_name = f"block{teacher_block + 1}"
                        act_key = f"{block_name}_act"
                        sign_key = f"{block_name}_signs"
                        if act_key in teacher_data:
                            teacher_acts_remapped[student_layer] = teacher_data[act_key]
                        if sign_key in teacher_data:
                            teacher_signs_remapped[student_layer] = teacher_data[sign_key]
                    loss_kwargs["teacher_acts_by_layer"] = teacher_acts_remapped
                    loss_kwargs["teacher_signs_by_layer"] = teacher_signs_remapped

            loss = loss_fn(**loss_kwargs)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        scheduler.step()

        if ep % 20 == 0 or ep == epochs:
            acc = evaluate_accuracy(model, test_loader, device)
            best_acc = max(best_acc, acc)
            print(f"    [{loss_name}] ep {ep:3d} loss={total_loss/len(train_loader):.4f} "
                  f"acc={acc:.4f} best={best_acc:.4f}")

    return best_acc


# =====================================================================
# EVALUATION FUNCTIONS
# =====================================================================

@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def collect_student_codes(model, loader, device):
    """Collect last-layer sign codes, logits, labels from student."""
    model.eval()
    all_labels, all_logits, all_gates, all_preacts = [], [], [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, pre_acts, acts, gates = model.forward_with_intermediates(x)
        all_labels.append(y.cpu())
        all_logits.append(logits.cpu())
        all_gates.append(gates[-1].cpu())  # last layer gates
        all_preacts.append(pre_acts[-1].cpu())

    return {
        "labels": torch.cat(all_labels),
        "logits": torch.cat(all_logits),
        "gates": torch.cat(all_gates),
        "preacts": torch.cat(all_preacts),
    }


@torch.no_grad()
def compute_gate_knn_accuracy(train_codes, test_codes, k=10):
    """Hamming-space k-NN accuracy using last-layer sign codes."""
    train_signs = 2 * train_codes["gates"] - 1  # {-1, +1}
    test_signs = 2 * test_codes["gates"] - 1
    train_labels = train_codes["labels"]
    test_labels = test_codes["labels"]

    N_test = test_signs.size(0)
    correct = 0
    chunk = 256

    for start in range(0, N_test, chunk):
        end = min(start + chunk, N_test)
        sims = test_signs[start:end] @ train_signs.T  # [chunk, N_train]
        _, topk_idx = sims.topk(k, dim=1, largest=True)
        topk_labels = train_labels[topk_idx]  # [chunk, k]
        # Majority vote
        preds = topk_labels.mode(dim=1).values
        correct += (preds == test_labels[start:end]).sum().item()

    return correct / N_test


@torch.no_grad()
def compute_distributed_agreement(labels, gates, num_classes=10):
    """Compute per-neuron δ_j and Δ."""
    labels = labels.cpu()
    gates = gates.float().cpu()
    N, D = gates.shape

    # Class-conditional activation rates
    p_by_class = torch.zeros(num_classes, D, dtype=torch.float64)
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for c in range(num_classes):
        mask = labels == c
        n_c = mask.sum().item()
        if n_c > 0:
            p_by_class[c] = gates[mask].sum(dim=0, dtype=torch.float64) / n_c
            counts[c] = n_c

    # Δ = (2C / (C-1)) * mean_j Var_c(p_j^c)
    C = int((counts > 0).sum().item())
    if C < 2:
        return {"Delta": 0.0, "delta_j": np.zeros(D)}

    p_bar = p_by_class[counts > 0].mean(dim=0)
    var_c = ((p_by_class[counts > 0] - p_bar.unsqueeze(0)) ** 2).mean(dim=0)
    delta_j = (2 * C / (C - 1)) * var_c
    Delta = float(delta_j.mean().item())

    return {"Delta": Delta, "delta_j": delta_j.numpy()}


@torch.no_grad()
def compute_bit_agreement(student_codes, teacher_signs):
    """Fraction of bits that agree between student and teacher sign codes."""
    student_bits = student_codes["gates"]
    # teacher_signs is already {0, 1}
    agreement = (student_bits == teacher_signs).float().mean().item()
    return agreement


# =====================================================================
# PLOTTING
# =====================================================================

def make_plots(results, outdir):
    """Generate all analysis plots."""
    outdir = Path(outdir)

    # ---- Bar chart: accuracy by method and size ----
    methods = sorted(set(r["method"] for r in results))
    widths_list = sorted(set(r["width"] for r in results))
    depths_list = sorted(set(r["depth"] for r in results))
    configs = sorted(set((r["depth"], r["width"]) for r in results))

    # Plot: test accuracy comparison
    fig, ax = plt.subplots(figsize=(14, 7))
    x_pos = np.arange(len(configs))
    bar_width = 0.8 / max(len(methods), 1)
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))

    for i, method in enumerate(methods):
        accs = []
        for depth, width in configs:
            r = next((r for r in results if r["method"] == method
                      and r["width"] == width and r["depth"] == depth), None)
            accs.append(r["test_acc"] if r else 0)
        ax.bar(x_pos + i * bar_width, accs, bar_width, label=method,
               color=colors[i], edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Architecture (depth × width)")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Sign Code Distillation: Test Accuracy by Method")
    ax.set_xticks(x_pos + bar_width * len(methods) / 2)
    ax.set_xticklabels([f"L{d}×W{w}" for d, w in configs], rotation=45, ha="right")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outdir / "accuracy_comparison.png", dpi=200)
    plt.close(fig)

    # ---- Plot: gate-kNN accuracy vs test accuracy ----
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, method in enumerate(methods):
        subset = [r for r in results if r["method"] == method]
        accs = [r["test_acc"] for r in subset]
        knn_accs = [r["gate_knn_acc"] for r in subset]
        ax.scatter(accs, knn_accs, label=method, color=colors[i], s=80, zorder=5)

    lims = [0.3, 1.0]
    ax.plot(lims, lims, "k--", alpha=0.3)
    ax.set_xlabel("Test Accuracy")
    ax.set_ylabel("Gate-kNN Accuracy")
    ax.set_title("Gate-kNN vs Test Accuracy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    fig.tight_layout()
    fig.savefig(outdir / "knn_vs_accuracy.png", dpi=200)
    plt.close(fig)

    # ---- Plot: Delta by method ----
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods):
        subset = sorted([r for r in results if r["method"] == method],
                        key=lambda r: (r["depth"], r["width"]))
        vals = [r["Delta"] for r in subset]
        labels_cfg = [f"L{r['depth']}×W{r['width']}" for r in subset]
        ax.bar(np.arange(len(vals)) + i * bar_width, vals, bar_width,
               label=method, color=colors[i])

    ax.set_ylabel("Distributed Agreement (Δ)")
    ax.set_title("Distributed Agreement by Method and Architecture")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outdir / "delta_comparison.png", dpi=200)
    plt.close(fig)

    # ---- Plot: bit agreement with teacher ----
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, method in enumerate(methods):
        subset = sorted([r for r in results if r["method"] == method],
                        key=lambda r: (r["depth"], r["width"]))
        vals = [r.get("bit_agreement", 0) for r in subset]
        ax.bar(np.arange(len(vals)) + i * bar_width, vals, bar_width,
               label=method, color=colors[i])

    ax.set_ylabel("Bit Agreement with Teacher")
    ax.set_title("Fraction of Bits Matching Teacher Sign Code")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(outdir / "bit_agreement.png", dpi=200)
    plt.close(fig)

    # ---- Summary table as figure ----
    fig, ax = plt.subplots(figsize=(18, max(4, 0.35 * len(results) + 1.5)))
    ax.axis("off")
    headers = ["Method", "Depth", "Width", "Params", "Test Acc", "kNN Acc",
               "Δ", "Bit Agree", "Teacher Gap"]
    rows = []
    for r in sorted(results, key=lambda r: (r["method"], r["depth"], r["width"])):
        rows.append([
            r["method"][:25], str(r["depth"]), str(r["width"]),
            f"{r['n_params'] / 1e6:.2f}M",
            f"{r['test_acc']:.4f}",
            f"{r['gate_knn_acc']:.4f}",
            f"{r['Delta']:.4f}",
            f"{r.get('bit_agreement', 0):.4f}",
            f"{r.get('teacher_acc', 0) - r['test_acc']:+.4f}",
        ])
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    for j in range(len(headers)):
        table[0, j].set_facecolor("#2F5D8A")
        table[0, j].set_text_props(color="white", fontweight="bold")
    fig.suptitle("Sign Code Distillation: Full Results", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "summary_table.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# MAIN EXPERIMENT
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--outdir", default="./results_distill")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-epochs", type=int, default=200)
    parser.add_argument("--student-epochs", type=int, default=50)
    parser.add_argument("--student-lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--skip-teacher-train", action="store_true",
                        help="Load teacher from checkpoint if available")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SIGN CODE DISTILLATION EXPERIMENT")
    print("=" * 70)

    # ---- Data ----
    print("\nLoading CIFAR-10...")
    train_set, test_set, train_clean = build_cifar10(args.data_root)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    train_loader_noshuffle = DataLoader(train_clean, batch_size=args.batch_size,
                                        shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False,
                             num_workers=4, pin_memory=True)

    # ---- Teacher ----
    teacher_ckpt = outdir / "teacher_resnet18.pt"
    teacher = ResNet18(num_classes=10)

    if args.skip_teacher_train and teacher_ckpt.exists():
        print(f"\nLoading teacher from {teacher_ckpt}")
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
        teacher.to(device)
        teacher_acc = evaluate_accuracy(teacher, test_loader, device)
    else:
        print("\nTraining ResNet-18 teacher...")
        t0 = time.time()
        # Use shuffled loader for training
        train_loader_shuffled = DataLoader(train_set, batch_size=args.batch_size,
                                           shuffle=True, num_workers=4, pin_memory=True)
        teacher_acc = train_teacher(teacher, train_loader_shuffled, test_loader, device,
                                    epochs=args.teacher_epochs)
        print(f"  Teacher trained in {time.time() - t0:.1f}s, acc={teacher_acc:.4f}")
        torch.save(teacher.state_dict(), teacher_ckpt)
        print(f"  Saved to {teacher_ckpt}")

    print(f"\nTeacher accuracy: {teacher_acc:.4f}")
    teacher.eval()

    # ---- Extract teacher codes ----
    print("\nExtracting teacher codes (train set)...")
    teacher_train = extract_teacher_codes(teacher, train_loader_noshuffle, device)
    print(f"  Shapes: block4_act={teacher_train['block4_act'].shape}, "
          f"block4_signs={teacher_train['block4_signs'].shape}")
    for bname in ["block1", "block2", "block3", "block4"]:
        act = teacher_train[f"{bname}_act"]
        signs = teacher_train[f"{bname}_signs"]
        print(f"  {bname}: act={act.shape}, active_frac={signs.mean():.3f} "
              f"(should be ~0.5, NOT 1.0)")

    print("Extracting teacher codes (test set)...")
    teacher_test = extract_teacher_codes(teacher, test_loader, device)

    # Teacher's own gate-kNN accuracy
    teacher_train_codes = {
        "labels": teacher_train["labels"],
        "gates": teacher_train["block4_signs"],
    }
    teacher_test_codes = {
        "labels": teacher_test["labels"],
        "gates": teacher_test["block4_signs"],
    }
    teacher_knn = compute_gate_knn_accuracy(teacher_train_codes, teacher_test_codes, k=args.knn_k)
    teacher_delta = compute_distributed_agreement(teacher_train["labels"],
                                                   teacher_train["block4_signs"])
    print(f"\nTeacher gate-kNN accuracy: {teacher_knn:.4f}")
    print(f"Teacher Δ: {teacher_delta['Delta']:.4f}")

    # ---- Define student configurations ----
    # Architecture configs: (depth, width)
    arch_configs = [
        (2, 512),
        (3, 512),
        (4, 512),
        (3, 256),
        (3, 1024),
        (3, 2048),
        (4, 1024),
        (4, 2048),
    ]

    # Teacher block dimensions (after global avg pool)
    teacher_block_dims = {
        0: 64,    # block1: 64 channels
        1: 128,   # block2: 128 channels
        2: 256,   # block3: 256 channels
        3: 512,   # block4: 512 channels
    }

    # Loss function configs
    loss_configs = [
        # (name, loss_fn, needs_teacher, use_aux, needs_matching_width)
 ("MSE_multilayer",       loss_mse_multilayer,        True,  True,  False),
        ("sign_BCE_last",        loss_sign_bce_last,         True,  False, True),
        ("MSE_preact_last",      loss_mse_preact_last,       True,  False, True),
        ("hybrid_last",          loss_hybrid_last,           True,  False, True),
        ("geometry_preserving",  loss_geometry_preserving,   True,  False, True),
        ("sign_BCE_multilayer",  loss_sign_bce_multilayer,   True,  True,  False),
       
        ("hybrid_multilayer",    loss_hybrid_multilayer,     True,  True,  False),
        ("from_scratch",         loss_from_scratch,          False, False, False),
        ("soft_label_KD",        loss_soft_label_kd,         True,  False, False),
    ]

    # ---- Run all experiments ----
    all_results = []

    for arch_idx, (depth, width) in enumerate(arch_configs):
        print(f"\n{'='*70}")
        print(f"Architecture: depth={depth}, width={width}")
        print(f"{'='*70}")

        for loss_name, loss_fn, needs_teacher, use_aux, needs_matching_width in loss_configs:
            # Skip last-layer matching losses if width != 512 (teacher's last dim)
            if needs_matching_width and width != 512:
                # We can still run these with a projection head, but for simplicity
                # we handle the dimension mismatch
                pass  # Actually let's allow it — the pre-activation will be projected

            print(f"\n  Training: {loss_name} (depth={depth}, width={width})")
            set_seed(args.seed + arch_idx * 100)

            # Build student
            widths_list_arch = [width] * depth

            # Set up teacher_dims for auxiliary heads
            teacher_dims = None
            if use_aux:
                teacher_dims = {}
                # Match student layers to teacher blocks
                # Distribute teacher blocks across student layers
                block_names_list = ["block1", "block2", "block3", "block4"]
                if depth <= 4:
                    # Match last `depth` blocks
                    for student_layer in range(depth):
                        teacher_block = 4 - depth + student_layer  # 0-indexed block
                        if teacher_block >= 0:
                            t_dim = teacher_block_dims[teacher_block]
                            teacher_dims[str(student_layer)] = t_dim

            student = StudentMLP(
                input_dim=3072,
                num_classes=10,
                widths=widths_list_arch,
                teacher_dims=teacher_dims,
            )
            n_params = sum(p.numel() for p in student.parameters())
            print(f"    Parameters: {n_params:,}")

            teacher_model_for_training = teacher if needs_teacher else None
            teacher_last_proj = None

            if needs_matching_width and width != 512 and needs_teacher:
                print(f"    Note: width={width} != teacher dim 512, using projection")
                teacher_last_proj = (torch.randn(512, width, device=device) / math.sqrt(512))

            t0 = time.time()
            best_acc = train_student(
                student, train_loader, test_loader, device,
                loss_fn=loss_fn, loss_name=loss_name,
                epochs=args.student_epochs, lr=args.student_lr,
                teacher_model=teacher_model_for_training,
                teacher_last_proj=teacher_last_proj,
                use_aux=use_aux,
            )
            train_time = time.time() - t0

            # ---- Evaluate ----
            print(f"    Evaluating...")
            student_train_codes = collect_student_codes(student, train_loader_noshuffle, device)
            student_test_codes = collect_student_codes(student, test_loader, device)

            test_acc = evaluate_accuracy(student, test_loader, device)
            knn_acc = compute_gate_knn_accuracy(student_train_codes, student_test_codes, k=args.knn_k)
            delta = compute_distributed_agreement(student_train_codes["labels"],
                                                   student_train_codes["gates"])

            # Bit agreement with teacher (only for matching dimensions)
            bit_agree = 0.0
            if width == 512:
                bit_agree = compute_bit_agreement(student_test_codes, teacher_test["block4_signs"])

            result = {
                "method": loss_name,
                "depth": depth,
                "width": width,
                "n_params": n_params,
                "test_acc": float(test_acc),
                "best_train_acc": float(best_acc),
                "gate_knn_acc": float(knn_acc),
                "Delta": float(delta["Delta"]),
                "bit_agreement": float(bit_agree),
                "teacher_acc": float(teacher_acc),
                "teacher_knn_acc": float(teacher_knn),
                "teacher_Delta": float(teacher_delta["Delta"]),
                "train_time": float(train_time),
            }
            all_results.append(result)

            print(f"    test_acc={test_acc:.4f}  knn_acc={knn_acc:.4f}  "
                  f"Δ={delta['Delta']:.4f}  bit_agree={bit_agree:.4f}  "
                  f"time={train_time:.1f}s")

            # Save intermediate results
            with open(outdir / "results.json", "w") as f:
                json.dump(all_results, f, indent=2)

    # ---- Final summary ----
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"Teacher: acc={teacher_acc:.4f}, kNN={teacher_knn:.4f}, Δ={teacher_delta['Delta']:.4f}")
    print()
    print(f"{'Method':<25} {'Arch':<12} {'Params':<10} {'Acc':>7} {'kNN':>7} "
          f"{'Δ':>7} {'BitAg':>7} {'Gap':>7}")
    print("-" * 90)
    for r in sorted(all_results, key=lambda r: (r["method"], r["depth"], r["width"])):
        gap = teacher_acc - r["test_acc"]
        print(f"{r['method']:<25} L{r['depth']}×W{r['width']:<6} "
              f"{r['n_params']/1e6:>7.2f}M {r['test_acc']:>7.4f} {r['gate_knn_acc']:>7.4f} "
              f"{r['Delta']:>7.4f} {r['bit_agreement']:>7.4f} {gap:>+7.4f}")

    # ---- Generate plots ----
    print("\nGenerating plots...")
    make_plots(all_results, outdir)

    # ---- Save everything ----
    with open(outdir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll results saved to {outdir.resolve()}")
    print("Done!")


if __name__ == "__main__":
    main()
