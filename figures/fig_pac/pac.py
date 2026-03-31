"""
Sign-Stability Bridge: Connecting Representation Quality to PAC-Bayes
=====================================================================

Trains ResNet-18 on CIFAR-10 with four activation functions (ReLU, SiLU,
GELU, tanh). For each trained network, computes:

  1. Per-neuron mutual information I(σ_i; Y) and pre-activation margin |z_i(x)|
  2. Gate flip rates under increasing weight noise σ
  3. Prediction change rates under same noise
  4. Cross-fit k-NN bound (Q1 + Q2 + Q3)
  5. PAC-Bayes noise tolerance s* (max σ retaining accuracy)

Produces:
  - Figure: 4-panel (margin-MI scatter, sign stability, prediction stability,
    cross-model correlation)
  - JSON with all raw results

Usage:
  python sign_stability_bridge.py --phase all --device cuda:0
  python sign_stability_bridge.py --phase train --device cuda:0
  python sign_stability_bridge.py --phase analyze --device cuda:0
  python sign_stability_bridge.py --phase plot
"""

import argparse
import json
import math
import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# =============================================================================
# Config
# =============================================================================
CFG = {
    "num_classes": 10,
    "activations": ["relu", "silu", "gelu", "tanh"],
    "epochs": 200,
    "batch_size": 128,
    "num_workers": 4,
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "lr_milestones": [60, 120, 160],
    "lr_gamma": 0.2,
    "seed": 42,
    "save_dir": "sign_stability_out",
    # Noise levels for stability analysis
    "noise_sigmas": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03,
                     0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
    "noise_samples": 20,       # MC samples per noise level
    # Cross-fit k-NN config
    "J": 5,
    "K_set": [1, 3, 5, 7],
    "delta": 0.05,
    "knn_batch_size_hamming": 512,
    "autocast_dtype": "bf16",
    # For Panel D: also train models at various corruption levels
    "corruption_fracs": [0.0, 0.1, 0.2, 0.4],
    # Checkpoint epochs for Panel D population
    "checkpoint_epochs_panelD": [50, 100, 200],
}


# =============================================================================
# Device helpers
# =============================================================================
def configure_torch_for_gpu():
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def autocast_context(device):
    enabled = device.type == "cuda" and CFG["autocast_dtype"] != "none"
    dtype = torch.bfloat16 if CFG["autocast_dtype"] == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


# =============================================================================
# Activation dispatch
# =============================================================================
def get_activation(name):
    if name == "relu":
        return nn.ReLU()
    elif name == "silu":
        return nn.SiLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "tanh":
        return nn.Tanh()
    else:
        raise ValueError(f"Unknown activation: {name}")


# =============================================================================
# ResNet-18 with configurable activation
# =============================================================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, act_name="relu"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = get_activation(act_name)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = get_activation(act_name)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.act2(out)


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, act_name="relu"):
        super().__init__()
        self.in_planes = 64
        self.act_name = act_name
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = get_activation(act_name)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s, self.act_name))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return self.fc(out)


# =============================================================================
# Pre-activation extractor (before the final avgpool activation)
# =============================================================================
class PreActivationExtractor:
    """
    Extracts pre-activation values z_i(x) at the avgpool layer.
    For the last residual block output (before avgpool), we hook after
    the BN but before the activation in layer4's last block.
    
    Actually, we hook AFTER layer4 (which includes activations), then
    we separately hook the pre-activation by hooking bn2 of the last block.
    
    Simpler approach: hook avgpool input. The input to avgpool is the
    output of layer4, which has already been through activation.
    
    For pre-activations we need to hook inside layer4[-1].bn2 output
    (before act2 and before the residual add).
    
    Actually the cleanest approach: we hook the avgpool OUTPUT (post-act,
    post-pool) and also store the pre-avgpool spatial tensor BEFORE the
    final activation. But ResNet blocks apply activation after residual
    addition, so the "pre-activation" of the gate code = output of bn2 +
    shortcut, before act2.
    
    Let's just hook at multiple points:
    - layer4 output: post-activation (for gate codes = sign of this after avgpool)
    - We compute pre-activation margin from the layer4 output before sign
    
    The simplest: after avgpool we get 512-dim vectors. The "pre-activation"
    is the value before sign: z_i(x). The gate code is sign(z_i(x)).
    But avgpool output = avg_spatial(act(bn2 + shortcut)), so the
    "pre-activation" in the sense of "how far from the sign boundary"
    is just the value itself. The sign boundary is at 0.
    
    For ReLU: act(z) = max(0,z), so avgpool output ≥ 0 always.
    We need pre-activation = BEFORE activation.
    
    Strategy: hook BEFORE avgpool. The input to avgpool is spatial feature
    map after layer4 (which includes activation). For sign codes, we need
    the spatial average of the PRE-activation tensor.
    
    Cleanest: hook layer4's last block's bn2 output + shortcut (before act2).
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._pre_act = None
        self._post_act = None
        self._hooks = []

    def _register(self):
        # Hook to get input to avgpool (= output of layer4 = post-activation)
        def hook_post(module, inp, out):
            self._post_act = out.detach()

        last_block = self.model.layer4[-1]
        # Capture the tensor just before the final nonlinearity.
        # This is robust against forward monkey-patch issues.
        def hook_pre_act(module, inp):
            # Torchvision ResNet uses in-place ReLU. Clone here so the
            # saved pre-activation is not overwritten by the activation.
            self._pre_act = inp[0].detach().clone()

        self._hooks.append(
            self.model.avgpool.register_forward_hook(hook_post)
        )
        self._hooks.append(
            last_block.act2.register_forward_pre_hook(hook_pre_act)
        )

    def _remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def extract(self, dataloader):
        """
        Returns:
          pre_acts:  (N, 512) - spatially averaged pre-activation values
          gate_codes: (N, 512) - binary sign codes
          post_acts: (N, 512) - spatially averaged post-activation values
          preds:     (N,) - network predictions
          labels:    (N,) - true labels
        """
        self.model.eval()
        self._register()

        all_pre, all_gate, all_post, all_preds, all_labels = [], [], [], [], []

        for x, y in dataloader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with autocast_context(self.device):
                logits = self.model(x)
            preds = logits.argmax(dim=1)

            if self._pre_act is None:
                raise RuntimeError(
                    "Failed to capture pre-activation before layer4[-1].act2."
                )
            if self._post_act is None:
                raise RuntimeError("Failed to capture avgpool output.")

            # Pre-activation: spatial average of pre-act tensor
            pre = self._pre_act.mean(dim=(2, 3))  # (B, 512)
            # Post-activation: avgpool output squeezed
            post = self._post_act.view(self._post_act.size(0), -1)  # (B, 512)
            # Gate code
            gate = (pre > 0).to(torch.uint8)

            all_pre.append(pre.to(torch.float32))
            all_gate.append(gate)
            all_post.append(post.to(torch.float32))
            all_preds.append(preds)
            all_labels.append(y)

        self._remove()

        return (
            torch.cat(all_pre, 0),
            torch.cat(all_gate, 0),
            torch.cat(all_post, 0),
            torch.cat(all_preds, 0),
            torch.cat(all_labels, 0),
        )


# =============================================================================
# Per-neuron mutual information I(σ_i; Y)
# =============================================================================
def compute_per_neuron_mi(gate_codes, labels, num_classes=10):
    """
    Compute I(σ_i; Y) for each neuron i.
    gate_codes: (N, D) binary
    labels: (N,)
    Returns: (D,) array of MI values in bits
    """
    if not torch.is_tensor(gate_codes):
        gate_codes = torch.as_tensor(gate_codes)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)

    gates = gate_codes.to(torch.float32)
    labels = labels.to(torch.long)
    N, _ = gates.shape

    label_one_hot = torch.nn.functional.one_hot(
        labels, num_classes=num_classes
    ).to(torch.float32)
    py = label_one_hot.mean(dim=0).clamp_min(1e-10)

    p1 = gates.mean(dim=0)
    p0 = (1.0 - p1).clamp_min(1e-10)
    p1c = p1.clamp_min(1e-10)

    joint1 = gates.T @ label_one_hot / N
    joint0 = ((1.0 - gates).T @ label_one_hot) / N

    py_given_1 = joint1 / p1c[:, None]
    py_given_0 = joint0 / p0[:, None]

    term1 = joint1 * torch.log2((py_given_1 / py.unsqueeze(0)).clamp_min(1e-10))
    term0 = joint0 * torch.log2((py_given_0 / py.unsqueeze(0)).clamp_min(1e-10))
    mi = (term0 + term1).sum(dim=1)

    degenerate = (p1 <= 1e-10) | (p1 >= 1.0 - 1e-10)
    mi[degenerate] = 0.0
    return mi


# =============================================================================
# Weight noise stability analysis
# =============================================================================
@torch.no_grad()
def noise_stability_analysis(model, dataloader, sigmas, n_samples, device):
    """
    For each noise level σ:
      - Sample n_samples weight perturbations ε ~ N(0, σ²I)
      - Compute fraction of inputs with at least one gate flip
      - Compute fraction of inputs with prediction change

    Returns dict with keys:
      gate_flip_rates: legacy binary "any gate flipped" rate
      frac_gates_flipped: mean per-input Hamming fraction vs clean codes
      pred_change_rates: (len(sigmas),)
      acc_under_noise: (len(sigmas),)
      knn_acc_under_noise: (len(sigmas),)
      heldout_bound_under_noise: (len(sigmas),)
    """
    model.eval()

    # Get clean predictions and gate codes
    clean_ext = PreActivationExtractor(model, device)
    clean_pre, clean_gates, _, clean_preds, clean_labels = \
        clean_ext.extract(dataloader)
    N = len(clean_labels)
    clean_acc = float((clean_preds == clean_labels).to(torch.float32).mean().item())

    # Save original state. Only learned parameters should receive noise;
    # perturbing BN running stats/buffers can destroy the model even for
    # tiny sigma and is not the intended experiment.
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    param_names = set(dict(model.named_parameters()).keys())

    gate_flip_rates = []
    frac_gates_flipped = []
    pred_change_rates = []
    acc_under_noise = []
    knn_acc_under_noise = []
    heldout_bound_under_noise = []

    # Fixed 80/20 split reused for every sigma. We subsample once for speed.
    split_gen = torch.Generator(device="cpu")
    split_gen.manual_seed(CFG["seed"])
    perm = torch.randperm(N, generator=split_gen)
    n_query_full = max(1, int(0.2 * N))
    query_pool = perm[:n_query_full]
    ref_pool = perm[n_query_full:]

    max_ref = min(5000, ref_pool.numel())
    max_query = min(2000, query_pool.numel())
    ref_idx = ref_pool[:max_ref].to(device=device, dtype=torch.long)
    query_idx = query_pool[:max_query].to(device=device, dtype=torch.long)

    ref_labels = clean_labels.index_select(0, ref_idx)
    query_labels = clean_labels.index_select(0, query_idx)
    clean_ref_gates = clean_gates.index_select(0, ref_idx)
    clean_query_gates = clean_gates.index_select(0, query_idx)

    clean_knn_preds = knn_predict(clean_ref_gates, ref_labels, clean_query_gates,
                                  k=5, num_classes=CFG["num_classes"])
    clean_r_hat = float(
        (clean_knn_preds != query_labels).to(torch.float32).mean().item()
    )
    n_bound = int(query_idx.numel())
    clean_heldout_bound = kl_inv_plus(
        clean_r_hat,
        (math.log(1 / CFG["delta"]) + math.log(n_bound + 1)) / n_bound,
    )

    for sigma in sigmas:
        gate_flips_total = torch.zeros(N, device=device, dtype=torch.float32)
        frac_flips_total = 0.0
        pred_changes_total = torch.zeros(N, device=device, dtype=torch.float32)
        acc_total = 0.0
        knn_acc_total = 0.0
        heldout_bound_total = 0.0

        for _ in range(n_samples):
            # Add noise to all parameters
            noisy_state = {}
            for k, v in orig_state.items():
                if k in param_names and torch.is_floating_point(v):
                    noisy_state[k] = v + sigma * torch.randn_like(v)
                else:
                    noisy_state[k] = v
            model.load_state_dict(noisy_state)

            # Extract noisy features
            ext = PreActivationExtractor(model, device)
            noisy_pre, noisy_gates, _, noisy_preds, _ = ext.extract(dataloader)

            # Gate flips: any neuron flipped
            gate_diff = (noisy_gates != clean_gates)  # (N, D)
            any_flip = gate_diff.any(dim=1).to(torch.float32)  # (N,)
            gate_flips_total += any_flip
            frac_flips_total += float(gate_diff.to(torch.float32).mean().item())

            # Prediction changes
            pred_diff = (noisy_preds != clean_preds).to(torch.float32)
            pred_changes_total += pred_diff

            # Accuracy
            acc_total += float(
                (noisy_preds == clean_labels).to(torch.float32).mean().item()
            )

            # k-NN accuracy and a simple held-out bound in the noisy gate space
            noisy_ref_gates = noisy_gates.index_select(0, ref_idx)
            noisy_query_gates = noisy_gates.index_select(0, query_idx)
            noisy_knn_preds = knn_predict(
                noisy_ref_gates, ref_labels, noisy_query_gates,
                k=5, num_classes=CFG["num_classes"]
            )
            noisy_knn_acc = float(
                (noisy_knn_preds == query_labels).to(torch.float32).mean().item()
            )
            knn_acc_total += noisy_knn_acc
            noisy_r_hat = 1.0 - noisy_knn_acc
            heldout_bound_total += kl_inv_plus(
                noisy_r_hat,
                (math.log(1 / CFG["delta"]) + math.log(n_bound + 1)) / n_bound,
            )

        gate_flip_rates.append(float((gate_flips_total.mean() / n_samples).item()))
        frac_gates_flipped.append(float(frac_flips_total / n_samples))
        pred_change_rates.append(float((pred_changes_total.mean() / n_samples).item()))
        acc_under_noise.append(float(acc_total / n_samples))
        knn_acc_under_noise.append(float(knn_acc_total / n_samples))
        heldout_bound_under_noise.append(float(heldout_bound_total / n_samples))

        print(f"    σ={sigma:.4f}: any_flip={gate_flip_rates[-1]:.4f}, "
              f"frac_flip={frac_gates_flipped[-1]:.4f}, "
              f"knn_acc={knn_acc_under_noise[-1]:.4f}, "
              f"pred_change={pred_change_rates[-1]:.4f}, "
              f"acc={acc_under_noise[-1]:.4f}, "
              f"bound={heldout_bound_under_noise[-1]:.4f}")

        # Restore original weights
        model.load_state_dict(orig_state)

    return {
        "gate_flip_rates": gate_flip_rates,
        "frac_gates_flipped": frac_gates_flipped,
        "pred_change_rates": pred_change_rates,
        "acc_under_noise": acc_under_noise,
        "knn_acc_under_noise": knn_acc_under_noise,
        "heldout_bound_under_noise": heldout_bound_under_noise,
        "clean_knn_acc": float(1.0 - clean_r_hat),
        "clean_heldout_bound": float(clean_heldout_bound),
        "noise_eval_split": {
            "seed": int(CFG["seed"]),
            "ref_size": int(ref_idx.numel()),
            "query_size": int(query_idx.numel()),
            "knn_k": 5,
        },
        "clean_acc": float(clean_acc),
        "sigmas": [float(s) for s in sigmas],
    }


# =============================================================================
# Per-neuron gradient norm E[||∇_θ z_i(x)||] (sampled)
# =============================================================================
def compute_gradient_norms(model, dataloader, device, max_batches=10):
    """
    Compute average ||∇_θ z_i(x)|| for each neuron i.
    Uses a subset of data for efficiency.
    Returns: (D,) array of average gradient norms
    """
    model.eval()

    # We need the pre-activation of the last block
    last_block = model.layer4[-1]
    pre_acts_list = []

    original_forward = last_block.forward

    def patched_forward(x, _self=last_block):
        out = _self.act1(_self.bn1(_self.conv1(x)))
        out = _self.bn2(_self.conv2(out))
        pre_act = out + _self.shortcut(x)
        pre_acts_list.append(pre_act)
        return _self.act2(pre_act)

    last_block.forward = patched_forward

    grad_norms_accum = None
    count = 0

    for batch_idx, (x, y) in enumerate(dataloader):
        if batch_idx >= max_batches:
            break

        x = x.to(device)
        pre_acts_list.clear()
        model.zero_grad()

        # Forward
        logits = model(x)

        # For each neuron, compute gradient of spatially-averaged pre-act
        pre_act = pre_acts_list[0]  # (B, 512, H, W)
        pre_act_avg = pre_act.mean(dim=(2, 3))  # (B, 512)

        D = pre_act_avg.shape[1]
        if grad_norms_accum is None:
            grad_norms_accum = np.zeros(D)

        # Compute gradient norm per neuron (sample a few neurons for speed)
        for i in range(D):
            # Sum over batch for this neuron
            scalar = pre_act_avg[:, i].sum()
            scalar.backward(retain_graph=(i < D - 1))

            # Collect gradient norms
            total_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm_sq += p.grad.data.norm() ** 2
            grad_norms_accum[i] += math.sqrt(float(total_norm_sq)) / x.size(0)
            model.zero_grad()

        count += 1

    last_block.forward = original_forward

    if count > 0:
        grad_norms_accum /= count

    return grad_norms_accum


# =============================================================================
# Cross-fit k-NN bound (reused from earlier scripts)
# =============================================================================
def knn_predict(ref_feats, ref_labels, query_feats, k, num_classes=10):
    if not torch.is_tensor(ref_feats):
        ref_feats = torch.as_tensor(ref_feats)
    if not torch.is_tensor(ref_labels):
        ref_labels = torch.as_tensor(ref_labels)
    if not torch.is_tensor(query_feats):
        query_feats = torch.as_tensor(query_feats)

    device = ref_feats.device
    ref_labels = ref_labels.to(device=device, dtype=torch.long)
    ref_feats_f = ref_feats.to(torch.float32)
    query_feats_f = query_feats.to(device=device, dtype=torch.float32)
    ref_ones = ref_feats_f.sum(dim=1)

    n_q = query_feats_f.shape[0]
    preds = torch.empty(n_q, dtype=torch.long, device=device)
    bs = CFG["knn_batch_size_hamming"]
    for s in range(0, n_q, bs):
        e = min(s + bs, n_q)
        q = query_feats_f[s:e]
        q_ones = q.sum(dim=1, keepdim=True)
        dists = q_ones + ref_ones.unsqueeze(0) - 2.0 * (q @ ref_feats_f.T)
        _, knn_idx = torch.topk(dists, k=k, dim=1, largest=False, sorted=False)
        knn_labels = ref_labels.index_select(0, knn_idx.reshape(-1)).view(e - s, k)
        votes = torch.zeros(e - s, num_classes, device=device, dtype=torch.int32)
        votes.scatter_add_(1, knn_labels, torch.ones_like(knn_labels, dtype=torch.int32))
        preds[s:e] = votes.argmax(dim=1)
    return preds


def kl_bernoulli(q, p):
    if q <= 0:
        return -math.log(max(1 - p, 1e-15))
    if q >= 1:
        return -math.log(max(p, 1e-15))
    if p <= 0 or p >= 1:
        return float("inf")
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def kl_inv_plus(q, c, tol=1e-9):
    if c <= 0:
        return q
    lo, hi = q, 1.0 - 1e-12
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_bernoulli(q, mid) <= c:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def compute_crossfit_bound(gate_codes, net_preds, labels,
                           full_preds, folds, K_set, J, delta,
                           num_classes=10):
    """Compute cross-fit k-NN bound. Returns (bound, q1, q2, q3, best_k)."""
    if not torch.is_tensor(gate_codes):
        gate_codes = torch.as_tensor(gate_codes)
    if not torch.is_tensor(net_preds):
        net_preds = torch.as_tensor(net_preds)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)
    if not torch.is_tensor(full_preds):
        full_preds = torch.as_tensor(full_preds)

    best = (1.0, 1.0, 0.0, 0.0, -1)
    device = gate_codes.device
    net_preds = net_preds.to(device=device, dtype=torch.long)
    labels = labels.to(device=device, dtype=torch.long)
    full_preds = full_preds.to(device=device, dtype=torch.long)

    for k in K_set:
        for j in range(J):
            fold_idx = folds[j]
            comp_idx = np.concatenate(
                [folds[jj] for jj in range(J) if jj != j]
            )
            n_j = len(fold_idx)

            fold_idx_t = torch.as_tensor(fold_idx, device=device, dtype=torch.long)
            comp_idx_t = torch.as_tensor(comp_idx, device=device, dtype=torch.long)

            ref_feats = gate_codes.index_select(0, comp_idx_t)
            ref_labels = labels.index_select(0, comp_idx_t)
            q_feats = gate_codes.index_select(0, fold_idx_t)
            q_labels = labels.index_select(0, fold_idx_t)

            knn_preds = knn_predict(ref_feats, ref_labels, q_feats, k,
                                    num_classes)

            R_hat = float((knn_preds != q_labels).to(torch.float32).mean().item())
            D_hat = float(
                (knn_preds != net_preds.index_select(0, fold_idx_t))
                .to(torch.float32).mean().item()
            )
            E_hat = float(
                (net_preds.index_select(0, fold_idx_t) !=
                 full_preds.index_select(0, fold_idx_t))
                .to(torch.float32).mean().item()
            )

            c = (math.log(2 * len(K_set) * J / delta) +
                 math.log(n_j + 1)) / n_j
            q1 = kl_inv_plus(R_hat, c)
            q2 = kl_inv_plus(D_hat, c)
            q3 = E_hat
            b = min(q1 + q2 + q3, 1.0)

            if b < best[0]:
                best = (b, q1, q2, q3, k)

    return best


def make_folds(n, J, seed=42):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    return np.array_split(perm, J)


# =============================================================================
# Data
# =============================================================================
def get_cifar10(corruption_frac=0.0, seed=42):
    norm = transforms.Normalize(
        (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    )
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), norm,
    ])
    tf_test = transforms.Compose([transforms.ToTensor(), norm])

    train_aug = datasets.CIFAR10("./data", train=True, download=True,
                                 transform=tf_train)
    train_det = datasets.CIFAR10("./data", train=True, download=True,
                                 transform=tf_test)
    test_set = datasets.CIFAR10("./data", train=False, download=True,
                                transform=tf_test)

    if corruption_frac > 0:
        n = len(train_aug)
        rng = np.random.RandomState(seed)
        n_corrupt = int(n * corruption_frac)
        corrupt_idx = rng.choice(n, n_corrupt, replace=False)
        original = np.array(train_aug.targets)
        new_labels = original.copy()
        for i in corrupt_idx:
            wrong = rng.randint(0, CFG["num_classes"] - 1)
            if wrong >= original[i]:
                wrong += 1
            new_labels[i] = wrong
        train_aug.targets = new_labels.tolist()
        train_det.targets = new_labels.tolist()

    return train_aug, train_det, test_set


# =============================================================================
# Phase 1: Training
# =============================================================================
def train_model(act_name, device, corruption_frac=0.0, epochs=None):
    if epochs is None:
        epochs = CFG["epochs"]

    save_dir = Path(CFG["save_dir"]) / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)

    cf_str = f"cf{corruption_frac:.2f}"
    tag = f"{act_name}_{cf_str}"
    final_path = save_dir / f"{tag}_ep{epochs}.pt"

    if final_path.exists():
        print(f"  [{tag}] already trained, skip.")
        return

    print(f"\n  Training {tag} ...")

    if device.type == "cuda":
        configure_torch_for_gpu()

    train_aug, _, _ = get_cifar10(corruption_frac, seed=CFG["seed"])

    torch.manual_seed(CFG["seed"])
    model = ResNet18(num_classes=CFG["num_classes"], act_name=act_name).to(device)
    optimizer = optim.SGD(model.parameters(), lr=CFG["lr"],
                          momentum=CFG["momentum"],
                          weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=CFG["lr_milestones"], gamma=CFG["lr_gamma"]
    )
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(train_aug, batch_size=CFG["batch_size"],
                        shuffle=True, num_workers=CFG["num_workers"],
                        pin_memory=(device.type == "cuda"),
                        persistent_workers=(CFG["num_workers"] > 0))

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast_context(device):
                out = model(x)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        scheduler.step()

        if epoch in CFG["checkpoint_epochs_panelD"] or epoch == epochs:
            torch.save(model.state_dict(), save_dir / f"{tag}_ep{epoch}.pt")
            if epoch % 50 == 0 or epoch == epochs:
                print(f"    ep {epoch}: loss={loss_sum/total:.4f} "
                      f"acc={correct/total:.4f}")


def train_all(device):
    """Train models for all activations × corruption levels."""
    # Main models (0% corruption, all activations)
    for act in CFG["activations"]:
        train_model(act, device, corruption_frac=0.0)

    # Panel D population: relu at various corruption levels
    for cf in CFG["corruption_fracs"]:
        if cf == 0.0:
            continue  # already trained above
        train_model("relu", device, corruption_frac=cf)


# =============================================================================
# Phase 2: Analysis
# =============================================================================
def analyze_all(device):
    if device.type == "cuda":
        configure_torch_for_gpu()

    save_dir = Path(CFG["save_dir"])
    ckpt_dir = save_dir / "checkpoints"
    out_path = save_dir / "results.json"
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
    else:
        results = {}

    _, train_det, test_set = get_cifar10(0.0)
    train_loader = DataLoader(train_det, batch_size=256, shuffle=False,
                              num_workers=CFG["num_workers"],
                              pin_memory=(device.type == "cuda"),
                              persistent_workers=(CFG["num_workers"] > 0))
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=CFG["num_workers"],
                             pin_memory=(device.type == "cuda"),
                             persistent_workers=(CFG["num_workers"] > 0))
    folds = make_folds(len(train_det), CFG["J"], seed=CFG["seed"])

    # ===== Analysis A: Per-activation (Panel A, B, C) =====
    for act in CFG["activations"]:
        tag = f"{act}_cf0.00"
        ckpt = ckpt_dir / f"{tag}_ep{CFG['epochs']}.pt"
        if not ckpt.exists():
            print(f"  Skipping {tag}: no checkpoint")
            continue
        existing = results.get(tag, {})

        print(f"\n{'='*60}")
        print(f"  Analyzing: {tag}")
        print(f"{'='*60}")

        model = ResNet18(CFG["num_classes"], act_name=act).to(device)
        model.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=True)
        )

        gate_codes = preds = labels = pre_acts = None
        test_err = existing.get("test_err")
        train_err = existing.get("train_err")
        mi_list = existing.get("mi_per_neuron")
        avg_margin_list = existing.get("avg_margin_per_neuron")
        margin_std_list = existing.get("margin_std_per_neuron")
        avg_intra_hamming = existing.get("avg_intra_hamming")
        avg_intra_hamming_frac = existing.get("avg_intra_hamming_frac")
        bound = existing.get("bound")
        q1 = existing.get("q1")
        q2 = existing.get("q2")
        q3 = existing.get("q3")
        best_k = existing.get("best_k")

        need_full_extract = any(
            v is None for v in [
                train_err, test_err, mi_list, avg_margin_list, margin_std_list,
                avg_intra_hamming, avg_intra_hamming_frac, bound, q1, q2, q3,
                best_k,
            ]
        )

        if need_full_extract:
            # Extract features
            ext = PreActivationExtractor(model, device)
            pre_acts, gate_codes, _, preds, labels = ext.extract(train_loader)
            _, _, _, test_preds, test_labels = ext.extract(test_loader)
            test_err = float((test_preds != test_labels).to(torch.float32).mean().item())
            train_err = float((preds != labels).to(torch.float32).mean().item())
            print(f"  train_err={train_err:.4f}, test_err={test_err:.4f}")

            print("  Computing per-neuron MI ...")
            mi = compute_per_neuron_mi(gate_codes, labels, CFG["num_classes"])
            abs_pre = pre_acts.abs()
            avg_margin = abs_pre.mean(dim=0)
            margin_std = abs_pre.std(dim=0)

            print("  Computing intra-class Hamming ...")
            intra_hamming = 0.0
            intra_count = 0
            for c in range(CFG["num_classes"]):
                mask = labels == c
                gc = gate_codes[mask]
                if gc.shape[0] > 500:
                    idx = torch.randperm(gc.shape[0], device=device)[:500]
                    gc = gc.index_select(0, idx)
                gc = gc[:200].to(torch.float32)
                n_c = gc.shape[0]
                if n_c >= 2:
                    ones = gc.sum(dim=1)
                    dists = ones[:, None] + ones[None, :] - 2.0 * (gc @ gc.T)
                    tri = torch.triu_indices(n_c, n_c, offset=1, device=device)
                    intra_hamming += float(dists[tri[0], tri[1]].sum().item())
                    intra_count += int(tri.shape[1])
            avg_intra_hamming = float(intra_hamming / max(intra_count, 1))
            D = gate_codes.shape[1]
            avg_intra_hamming_frac = avg_intra_hamming / D
            print(f"  avg intra-class Hamming: {avg_intra_hamming:.1f} / {D}")

            print("  Computing cross-fit bound ...")
            bound, q1, q2, q3, best_k = compute_crossfit_bound(
                gate_codes, preds, labels, preds, folds,
                CFG["K_set"], CFG["J"], CFG["delta"]
            )
            print(f"  bound={bound:.4f} (Q1={q1:.4f} Q2={q2:.4f} Q3={q3:.4f})")

            mi_list = mi.detach().cpu().tolist()
            avg_margin_list = avg_margin.detach().cpu().tolist()
            margin_std_list = margin_std.detach().cpu().tolist()
        else:
            print("  Reusing stored clean metrics; updating noise analysis only.")

        # Noise stability analysis
        print("  Noise stability analysis ...")
        stability = noise_stability_analysis(
            model, train_loader, CFG["noise_sigmas"],
            CFG["noise_samples"], device
        )

        # PAC-Bayes noise tolerance s*: max σ where acc > clean_acc - 0.05
        threshold = stability["clean_acc"] - 0.05
        s_star = 0.0
        for s_val, acc_val in zip(stability["sigmas"],
                                  stability["acc_under_noise"]):
            if acc_val >= threshold:
                s_star = s_val
            else:
                break

        results[tag] = {
            **existing,
            "activation": act,
            "corruption": 0.0,
            "epoch": CFG["epochs"],
            "test_err": test_err,
            "train_err": train_err,
            "bound": bound,
            "q1": q1, "q2": q2, "q3": q3,
            "best_k": best_k,
            "mi_per_neuron": mi_list,
            "avg_margin_per_neuron": avg_margin_list,
            "margin_std_per_neuron": margin_std_list,
            "avg_intra_hamming": avg_intra_hamming,
            "avg_intra_hamming_frac": avg_intra_hamming_frac,
            "stability": {
                **existing.get("stability", {}),
                **stability,
            },
            "s_star": float(s_star),
        }

        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # ===== Analysis B: Panel D population (relu, various corruptions/epochs) =====
    print(f"\n{'='*60}")
    print(f"  Panel D: cross-model population")
    print(f"{'='*60}")

    for cf in CFG["corruption_fracs"]:
        _, train_det_cf, test_set_cf = get_cifar10(cf, seed=CFG["seed"])
        train_loader_cf = DataLoader(train_det_cf, batch_size=256,
                                     shuffle=False,
                                     num_workers=CFG["num_workers"],
                                     pin_memory=(device.type == "cuda"),
                                     persistent_workers=(CFG["num_workers"] > 0))
        labels_cf = torch.as_tensor(train_det_cf.targets, device=device,
                                    dtype=torch.long)
        folds_cf = make_folds(len(train_det_cf), CFG["J"], seed=CFG["seed"])

        for ep in CFG["checkpoint_epochs_panelD"]:
            cf_str = f"cf{cf:.2f}"
            tag = f"relu_{cf_str}"
            ckpt = ckpt_dir / f"{tag}_ep{ep}.pt"
            if not ckpt.exists():
                continue

            pop_key = f"pop_relu_{cf_str}_ep{ep}"
            print(f"  {pop_key} ...")

            model = ResNet18(CFG["num_classes"], act_name="relu").to(device)
            model.load_state_dict(
                torch.load(ckpt, map_location=device, weights_only=True)
            )

            existing = results.get(pop_key, {})
            test_err = existing.get("test_err")
            bound = existing.get("bound")
            q1 = existing.get("q1")
            q2 = existing.get("q2")
            q3 = existing.get("q3")
            avg_margin_top_mi = existing.get("avg_margin_top_mi")

            if any(v is None for v in [test_err, bound, q1, q2, q3, avg_margin_top_mi]):
                ext = PreActivationExtractor(model, device)
                pre_acts, gate_codes, _, preds, _ = ext.extract(train_loader_cf)
                _, _, _, test_preds, test_labels = ext.extract(test_loader)
                test_err = float((test_preds != test_labels).to(torch.float32).mean().item())

                bound, q1, q2, q3, best_k = compute_crossfit_bound(
                    gate_codes, preds, labels_cf, preds, folds_cf,
                    CFG["K_set"], CFG["J"], CFG["delta"]
                )

                mi = compute_per_neuron_mi(gate_codes, labels_cf, CFG["num_classes"])
                avg_margin = pre_acts.abs().mean(dim=0)
                top_mi_idx = torch.topk(mi, k=min(50, mi.numel())).indices
                avg_margin_top_mi = float(
                    avg_margin.index_select(0, top_mi_idx).mean().item()
                )
            else:
                print("    Reusing stored clean population metrics; updating fine noise grid only.")

            quick_sigmas = [0.001, 0.002, 0.003, 0.005, 0.008, 0.01,
                            0.015, 0.02, 0.03, 0.05, 0.1, 0.2]
            stab = noise_stability_analysis(
                model, train_loader_cf, quick_sigmas, 10, device
            )
            threshold = stab["clean_acc"] - 0.05
            s_star_fine = 0.0
            for s_val, acc_val in zip(stab["sigmas"],
                                      stab["acc_under_noise"]):
                if acc_val >= threshold:
                    s_star_fine = s_val

            results[pop_key] = {
                **existing,
                "activation": "relu",
                "corruption": cf,
                "epoch": ep,
                "test_err": test_err,
                "bound": bound,
                "q1": q1, "q2": q2, "q3": q3,
                "quick_noise_stability": {
                    **existing.get("quick_noise_stability", {}),
                    **stab,
                },
                "s_star_fine": float(s_star_fine),
                "avg_margin_top_mi": avg_margin_top_mi,
            }
            print(f"    bound={bound:.4f} s*_fine={s_star_fine:.4f} "
                  f"margin_top50={avg_margin_top_mi:.4f}")

            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None

    # Save
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll results saved to {out_path}")


# =============================================================================
# Phase 3: Plot
# =============================================================================
def plot_all():
    save_dir = Path(CFG["save_dir"])
    with open(save_dir / "results.json") as f:
        results = json.load(f)
    ckpt_dir = save_dir / "checkpoints"
    _, train_det, _ = get_cifar10(0.0)

    # Separate main activation results from population results
    act_results = {k: v for k, v in results.items()
                   if not k.startswith("pop_")}
    pop_results = {k: v for k, v in results.items()
                   if k.startswith("pop_")}

    # Colors
    act_colors = {
        "relu": "#e74c3c",
        "silu": "#3498db",
        "gelu": "#2ecc71",
        "tanh": "#9b59b6",
    }

    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # =================================================================
    # Panel A: Margin-MI scatter (use ReLU model)
    # =================================================================
    ax_a = fig.add_subplot(gs[0, 0])

    relu_key = [k for k in act_results if k.startswith("relu_")][0]
    relu_data = act_results[relu_key]
    mi = np.array(relu_data["mi_per_neuron"])
    margin = np.array(relu_data["avg_margin_per_neuron"])

    # Color by MI quantile
    mi_norm = mi / (mi.max() + 1e-10)
    colors_a = plt.cm.plasma(mi_norm)

    ax_a.scatter(mi, margin, c=colors_a, s=20, alpha=0.8,
                 edgecolors="white", linewidth=0.3)

    # Correlation
    from numpy import corrcoef
    r = corrcoef(mi, margin)[0, 1]
    ax_a.annotate(f"Pearson r = {r:.3f}", xy=(0.05, 0.95),
                  xycoords="axes fraction", fontsize=10,
                  fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.3", fc="white",
                            alpha=0.8))

    ax_a.set_xlabel("Mutual information $I(\\sigma_i; Y)$ [bits]", fontsize=11)
    ax_a.set_ylabel("Average pre-activation margin $\\bar{m}_i$", fontsize=11)
    ax_a.set_title("A. Pre-activation margins vs class information",
                    fontsize=12, fontweight="bold", loc="left")
    ax_a.grid(True, alpha=0.2)

    # =================================================================
    # Panel B: Coherent structure under noise
    # =================================================================
    ax_b = fig.add_subplot(gs[0, 1])

    relu_stab = act_results[relu_key]["stability"]
    ax_b.plot(relu_stab["sigmas"], relu_stab["frac_gates_flipped"], "--",
              color="#7f8c8d", linewidth=2.5, label="ReLU gate flips")

    for act in CFG["activations"]:
        key = f"{act}_cf0.00"
        if key not in act_results:
            continue
        stab = act_results[key]["stability"]
        sigmas = stab["sigmas"]
        lw = 3.0 if act == "relu" else 1.7
        alpha = 1.0 if act == "relu" else 0.8
        ax_b.plot(sigmas, stab["knn_acc_under_noise"], "-",
                  color=act_colors[act], label=f"{act.upper()} k-NN",
                  linewidth=lw, alpha=alpha)
        ax_b.plot(sigmas, stab["acc_under_noise"], ":",
                  color=act_colors[act], label=f"{act.upper()} net acc",
                  linewidth=lw, alpha=alpha)

    ax_b.set_xscale("log")
    ax_b.set_xlabel("Weight noise $\\sigma$", fontsize=11)
    ax_b.set_ylabel("Accuracy / fraction", fontsize=11)
    ax_b.set_title("B. Local geometry survives gate destruction",
                    fontsize=12, fontweight="bold", loc="left")
    ax_b.legend(fontsize=8, ncol=2)
    ax_b.grid(True, alpha=0.2)
    ax_b.set_ylim(0.0, 1.02)

    # =================================================================
    # Panel C: Representation bound under noise
    # =================================================================
    ax_c = fig.add_subplot(gs[1, 0])

    for act in CFG["activations"]:
        key = f"{act}_cf0.00"
        if key not in act_results:
            continue
        stab = act_results[key]["stability"]
        sigmas = stab["sigmas"]
        ax_c.plot(sigmas, stab["heldout_bound_under_noise"], "o-",
                  color=act_colors[act], label=f"{act.upper()} noisy bound",
                  linewidth=2, markersize=4)
        ax_c.axhline(stab["clean_heldout_bound"], color=act_colors[act],
                     linestyle="--", alpha=0.5, linewidth=1.3)

    ax_c.set_xscale("log")
    ax_c.set_xlabel("Weight noise $\\sigma$", fontsize=11)
    ax_c.set_ylabel("Bound value", fontsize=11)
    ax_c.set_title("C. Certificate survives weight perturbation",
                    fontsize=12, fontweight="bold", loc="left")
    ax_c.legend(fontsize=8, loc="upper left")
    ax_c.grid(True, alpha=0.2)
    ax_c.set_ylim(0.0, 1.02)

    # =================================================================
    # Panel D: Cross-model correlation (bound vs s*)
    # =================================================================
    ax_d = fig.add_subplot(gs[1, 1])

    # Collect all models (activation models + population)
    all_bounds = []
    all_sstars = []
    all_colors_d = []
    all_labels_d = []

    for act in CFG["activations"]:
        key = f"{act}_cf0.00"
        if key not in act_results:
            continue
        d = act_results[key]
        all_bounds.append(d["bound"])
        all_sstars.append(d.get("s_star_fine", d["s_star"]))
        all_colors_d.append(act_colors[act])
        all_labels_d.append(act.upper())

    pop_color = "#7f8c8d"
    for k, v in pop_results.items():
        all_bounds.append(v["bound"])
        all_sstars.append(v.get("s_star_fine", v.get("s_star", 0.0)))
        all_colors_d.append(pop_color)
        all_labels_d.append(None)

    ax_d.scatter(all_bounds, all_sstars, c=all_colors_d, s=60,
                 edgecolors="white", linewidth=0.5, zorder=3)

    # Label the activation points
    for i, lbl in enumerate(all_labels_d):
        if lbl is not None:
            ax_d.annotate(lbl, (all_bounds[i], all_sstars[i]),
                          textcoords="offset points", xytext=(8, 4),
                          fontsize=9, fontweight="bold",
                          color=all_colors_d[i])

    # Correlation
    if len(all_bounds) > 2:
        r_d = corrcoef(all_bounds, all_sstars)[0, 1]
        ax_d.annotate(f"r = {r_d:.3f}", xy=(0.05, 0.05),
                      xycoords="axes fraction", fontsize=10,
                      fontweight="bold",
                      bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax_d.set_xlabel("Representation bound (Q1+Q2+Q3)", fontsize=11)
    ax_d.set_ylabel("PAC-Bayes noise tolerance $s^*$", fontsize=11)
    ax_d.set_title("D. Representation quality predicts noise tolerance",
                    fontsize=12, fontweight="bold", loc="left")
    ax_d.grid(True, alpha=0.2)

    # Legend for Panel D
    from matplotlib.lines import Line2D
    legend_d = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
               markersize=8, label=a.upper())
        for a, c in act_colors.items()
    ] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=pop_color,
               markersize=8, label="ReLU (varied corr./epoch)")
    ]
    ax_d.legend(handles=legend_d, fontsize=8, loc="upper right")

    plt.suptitle(
        "The Sign-Stability Bridge: Representation Quality Controls "
        "PAC-Bayes Tightness",
        fontsize=14, fontweight="bold", y=1.01
    )

    fig.savefig(save_dir / "sign_stability_bridge.pdf",
                bbox_inches="tight", dpi=150)
    fig.savefig(save_dir / "sign_stability_bridge.png",
                bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'sign_stability_bridge.pdf'}")

    # =================================================================
    # Supplementary: MI distribution + bit-dropping curve
    # =================================================================
    fig2, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(12, 5))

    # MI distribution
    mi_sorted = np.sort(mi)[::-1]
    ax_s1.bar(range(len(mi_sorted)), mi_sorted, color="#3498db", alpha=0.7,
              width=1.0)
    ax_s1.set_xlabel("Neuron (sorted by MI)", fontsize=11)
    ax_s1.set_ylabel("$I(\\sigma_i; Y)$ [bits]", fontsize=11)
    ax_s1.set_title("Per-neuron mutual information distribution",
                     fontsize=12, fontweight="bold")
    ax_s1.axhline(mi_sorted[49] if len(mi_sorted) > 49 else 0,
                  color="red", linestyle="--", alpha=0.5,
                  label="Top 50 threshold")
    ax_s1.legend()
    ax_s1.grid(True, alpha=0.2)

    # Bit-dropping curve
    # Compute k-NN accuracy using top-k neurons by MI
    mi_order = np.argsort(mi)[::-1]  # highest MI first
    random_order = np.random.permutation(len(mi))
    anti_order = np.argsort(mi)  # lowest MI first

    k_values = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 512]
    knn_k = 5

    def knn_acc_subset(gates, labs, neuron_idx, knn_k=5):
        """Quick k-NN accuracy using only selected neurons, on a subsample."""
        sub_gates = gates[:, neuron_idx]
        n = len(labs)
        # Subsample for speed
        rng = np.random.RandomState(42)
        test_idx = rng.choice(n, min(2000, n), replace=False)
        train_idx = np.setdiff1d(np.arange(n), test_idx)
        if len(train_idx) > 10000:
            train_idx = rng.choice(train_idx, 10000, replace=False)

        preds = knn_predict(sub_gates[train_idx], labs[train_idx],
                            sub_gates[test_idx], knn_k, CFG["num_classes"])
        if torch.is_tensor(preds):
            test_labels = torch.as_tensor(
                labs[test_idx], device=preds.device, dtype=torch.long
            )
            return float((preds == test_labels).to(torch.float32).mean().item())
        return float((preds == labs[test_idx]).mean())

    # Need the gate codes from relu model
    # Reload for safety
    relu_ckpt = ckpt_dir / f"relu_cf0.00_ep{CFG['epochs']}.pt"
    if relu_ckpt.exists():
        model_r = ResNet18(CFG["num_classes"], act_name="relu").to(
            torch.device("cpu"))
        model_r.load_state_dict(torch.load(relu_ckpt, map_location="cpu",
                                           weights_only=True))
        ext_r = PreActivationExtractor(model_r, torch.device("cpu"))
        cpu_loader = DataLoader(train_det, batch_size=256, shuffle=False,
                                num_workers=0)
        _, relu_gc, _, _, relu_labs = ext_r.extract(cpu_loader)

        acc_by_mi = []
        acc_random = []
        acc_anti = []

        for k_bits in k_values:
            if k_bits > len(mi_order):
                k_bits = len(mi_order)
            acc1 = knn_acc_subset(relu_gc, relu_labs,
                                  mi_order[:k_bits], knn_k)
            acc2 = knn_acc_subset(relu_gc, relu_labs,
                                  random_order[:k_bits], knn_k)
            acc3 = knn_acc_subset(relu_gc, relu_labs,
                                  anti_order[:k_bits], knn_k)
            acc_by_mi.append(acc1)
            acc_random.append(acc2)
            acc_anti.append(acc3)
            print(f"  k_bits={k_bits}: top-MI={acc1:.3f}, "
                  f"random={acc2:.3f}, anti-MI={acc3:.3f}")

        ax_s2.plot(k_values, acc_by_mi, "o-", color="#e74c3c",
                   linewidth=2, label="Top MI neurons first")
        ax_s2.plot(k_values, acc_random, "s--", color="#7f8c8d",
                   linewidth=2, label="Random order")
        ax_s2.plot(k_values, acc_anti, "^--", color="#3498db",
                   linewidth=2, label="Low MI neurons first")
        ax_s2.set_xlabel("Number of neurons retained", fontsize=11)
        ax_s2.set_ylabel("$k$-NN accuracy", fontsize=11)
        ax_s2.set_title("Bit-dropping: which neurons carry class info?",
                         fontsize=12, fontweight="bold")
        ax_s2.legend(fontsize=10)
        ax_s2.grid(True, alpha=0.2)

    plt.tight_layout()
    fig2.savefig(save_dir / "mi_analysis.pdf",
                 bbox_inches="tight", dpi=150)
    fig2.savefig(save_dir / "mi_analysis.png",
                 bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'mi_analysis.pdf'}")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    ckpt_dir = Path(CFG["save_dir"]) / "checkpoints"

    parser = argparse.ArgumentParser()
    parser.add_argument("--phase",
                        choices=["train", "analyze", "plot", "all"],
                        default="all")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(CFG["save_dir"], exist_ok=True)

    if args.phase in ("train", "all"):
        train_all(device)

    if args.phase in ("analyze", "all"):
        analyze_all(device)

    if args.phase in ("plot", "all"):
        plot_all()
