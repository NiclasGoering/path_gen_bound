#!/usr/bin/env python3
"""
Sign-Code Theory Verification — H100 Single Script
====================================================
Trains plain ReLU FFNNs on CIFAR-10 and SVHN across an (L, D) grid.
Does NOT store models. Computes all theoretical quantities in-place:

  Section 2: Logit decomposition, CV(m), εmax, γmin, gate domination
  Section 3: Hessian trace, top eigenvalues, evidence perturbation terms
  Section 4: Transport recursion (δ²_ℓ, A²_ℓ, σ²_ℓ, κ²_ℓ, bottleneck)
  Section 5-6: Gate-kNN accuracy, model-kNN agreement, condition (17)

Requirements: torch>=2.1, torchvision, numpy, scipy
Run: python sign_code_verify.py [--device cuda] [--results-dir results]
"""

import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# ════════════════════════════════════════════════════════════════
# 0.  CONFIGURATION
# ════════════════════════════════════════════════════════════════

DEPTHS  = [2, 4, 8, 16, 24, 32]
WIDTHS  = [64, 128, 256, 512, 1024]

EPOCHS         = 150
BATCH_SIZE     = 512
EVAL_BATCH     = 1024
WEIGHT_DECAY   = 1e-4          # acts as prior precision τ⁻²
BASE_LR        = 3e-4
WARMUP_EPOCHS  = 5
GRAD_CLIP      = 1.0

KNN_K          = [1, 5, 10, 20]
LANCZOS_K      = 30            # eigenvalues to extract
EVIDENCE_SUB   = 2000          # subsample for nuclear-norm
SEED           = 42
NUM_CLASSES    = 10
INPUT_DIM      = 3 * 32 * 32  # 3072


# ════════════════════════════════════════════════════════════════
# 1.  DATA
# ════════════════════════════════════════════════════════════════

def get_loaders(dataset, batch_size=BATCH_SIZE, data_root="./data"):
    import torchvision
    import torchvision.transforms as T

    norm_stats = {
        "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    }
    mean, std = norm_stats[dataset]
    tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
        T.Lambda(lambda x: x.reshape(-1)),
    ])
    if dataset == "cifar10":
        tr = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=tf)
        te = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=tf)
    elif dataset == "svhn":
        tr = torchvision.datasets.SVHN(data_root, split="train", download=True, transform=tf)
        te = torchvision.datasets.SVHN(data_root, split="test",  download=True, transform=tf)
    else:
        raise ValueError(dataset)

    trl = DataLoader(tr, batch_size=batch_size, shuffle=True,
                     num_workers=4, pin_memory=True, drop_last=True)
    tel = DataLoader(te, batch_size=EVAL_BATCH, shuffle=False,
                     num_workers=4, pin_memory=True)
    # full-dataset loader (no shuffle) for analysis pass
    trl_full = DataLoader(tr, batch_size=EVAL_BATCH, shuffle=False,
                          num_workers=4, pin_memory=True)
    return trl, tel, trl_full


# ════════════════════════════════════════════════════════════════
# 2.  MODEL
# ════════════════════════════════════════════════════════════════

class ReLUNet(nn.Module):
    """Plain feedforward ReLU network with depth-scaled initialisation."""

    def __init__(self, d_in, d_hid, depth, n_classes):
        super().__init__()
        self.depth = depth
        self.d_hid = d_hid

        layers = [nn.Linear(d_in, d_hid)]
        for _ in range(depth - 1):
            layers.append(nn.Linear(d_hid, d_hid))
        self.hidden = nn.ModuleList(layers)
        self.head = nn.Linear(d_hid, n_classes)

        # Initialisation: He + depth scaling
        # Scale hidden weights by L^{-1/2} to keep forward signal ~ O(1)
        # through depth.  The head uses standard Kaiming-linear init.
        eta = depth ** (-0.5)
        for m in self.hidden:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            m.weight.data.mul_(eta)
            nn.init.zeros_(m.bias)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    # ── plain forward (training) ──────────────────────────────
    def forward(self, x):
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.head(x)

    # ── instrumented forward (analysis) ───────────────────────
    @torch.no_grad()
    def forward_instrumented(self, x):
        """Returns logits and per-layer (z, g, h) tuples."""
        zs, gs, hs = [], [], []
        h = x
        for layer in self.hidden:
            z = layer(h)
            g = (z > 0)              # bool
            h = F.relu(z)
            zs.append(z)
            gs.append(g)
            hs.append(h)
        logits = self.head(h)
        return logits, zs, gs, hs


# ════════════════════════════════════════════════════════════════
# 3.  TRAINING
# ════════════════════════════════════════════════════════════════

def train_model(model, train_loader, test_loader, device, depth,
                train_eval_loader=None):
    """Train with Adam + cosine LR + gradient clipping.  Returns metrics."""
    lr = BASE_LR * min(1.0, 8.0 / depth)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = WARMUP_EPOCHS * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    model.train()
    best_test = 0.0
    for epoch in range(EPOCHS):
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
            else:
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()

            sched.step()

        # eval every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == EPOCHS - 1:
            ta = eval_acc(model, test_loader, device)
            best_test = max(best_test, ta)
            print(f"    epoch {epoch+1:3d}  test_acc={ta:.4f}")

    train_acc = eval_acc(model, train_eval_loader or train_loader, device)
    test_acc  = eval_acc(model, test_loader, device)
    return {"train_acc": train_acc, "test_acc": test_acc, "best_test_acc": best_test}


@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        pred = model(xb).argmax(1)
        correct += (pred == yb).sum().item()
        total   += yb.size(0)
    model.train()
    return correct / total


# ════════════════════════════════════════════════════════════════
# 4.  EXTRACT ALL ACTIVATIONS
# ════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract(model, loader, device):
    """
    Forward pass over entire dataset.
    Returns on **CPU**: h_layers[ℓ], g_layers[ℓ], logits, labels
    """
    model.eval()
    H = [[] for _ in range(model.depth)]
    G = [[] for _ in range(model.depth)]
    LOGITS, LABELS = [], []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits, _, gs, hs = model.forward_instrumented(xb)
        for ell in range(model.depth):
            H[ell].append(hs[ell].cpu())
            G[ell].append(gs[ell].cpu())
        LOGITS.append(logits.cpu())
        LABELS.append(yb)

    h_layers = [torch.cat(H[ell]) for ell in range(model.depth)]
    g_layers = [torch.cat(G[ell]) for ell in range(model.depth)]
    logits   = torch.cat(LOGITS)
    labels   = torch.cat(LABELS)
    return h_layers, g_layers, logits, labels


# ════════════════════════════════════════════════════════════════
# 5.  SECTION 2 — GATE DOMINATION METRICS
# ════════════════════════════════════════════════════════════════

def compute_gate_domination(h_last, g_last, logits, labels, model, device):
    """
    Compute: μ̄, w̃_c, ε_c(x_i), εmax, γ_i, γmin, CV(m),
             per-bit influence ‖w̃_c‖∞
    """
    n, d = h_last.shape
    C = logits.shape[1]
    g_f = g_last.float()                       # (n, d)

    # mean gated magnitude  μ̄_j
    active_sum   = (g_f * h_last).sum(0)       # (d,)   Σ_i g_ij h_ij
    active_count = g_f.sum(0).clamp(min=1)     # (d,)
    mu_bar = active_sum / active_count          # (d,)

    # magnitude deviation  δm_{ij} = h_{ij} - μ̄_j   (zero when g=0)
    dm = h_last - g_f * mu_bar.unsqueeze(0)     # (n, d)

    # CV(m)  (per-neuron, then aggregate)
    var_per_neuron = (dm ** 2).sum(0) / active_count  # (d,)
    cv_per_neuron  = var_per_neuron.sqrt() / mu_bar.clamp(min=1e-12)
    # overall scalar
    sigma_m_global = (dm[g_last] ** 2).mean().sqrt().item()
    mu_bar_global  = h_last[g_last].mean().item()
    cv_m = sigma_m_global / max(mu_bar_global, 1e-12)

    # output weights
    W_out = model.head.weight.detach().cpu()   # (C, d)
    b_out = model.head.bias.detach().cpu()     # (C,)
    w_tilde = W_out * mu_bar.unsqueeze(0)      # (C, d)  effective gate-only weight

    # gate-only logit  f̃_c(x_i) = w̃_c · g_i
    f_tilde = g_f @ w_tilde.T                  # (n, C)

    # magnitude residual  ε_c(x_i)
    # f_c(x_i) = logits_ic = f̃_c + ε_c + b_c
    eps = logits - f_tilde - b_out.unsqueeze(0)   # (n, C)
    eps_max = eps.abs().max().item()

    # margins  γ_i = f_{y_i} - max_{c≠y_i} f_c
    true_logits = logits[torch.arange(n), labels]       # (n,)
    masked = logits.clone()
    masked[torch.arange(n), labels] = -1e9
    gamma = true_logits - masked.max(1).values          # (n,)
    gamma_min = gamma.min().item()

    # per-bit influence
    w_tilde_inf = w_tilde.abs().max(dim=1).values       # (C,)

    # active fraction per layer is just g_f.mean(0)
    act_density = g_f.mean(0).mean().item()

    return {
        "cv_m":              cv_m,
        "cv_m_per_neuron_mean": cv_per_neuron.mean().item(),
        "cv_m_per_neuron_max":  cv_per_neuron.max().item(),
        "eps_max":           eps_max,
        "gamma_min":         gamma_min,
        "gamma_mean":        gamma.mean().item(),
        "gate_dominated":    bool(gamma_min > 2 * eps_max),
        "gate_dom_ratio":    gamma_min / max(2 * eps_max, 1e-12),
        "w_tilde_inf_max":   w_tilde_inf.max().item(),
        "w_tilde_inf_mean":  w_tilde_inf.mean().item(),
        "act_density_last":  act_density,
        "mu_bar_global":     mu_bar_global,
        "sigma_m_global":    sigma_m_global,
    }


# ════════════════════════════════════════════════════════════════
# 6.  SECTION 4 — TRANSPORT RECURSION
# ════════════════════════════════════════════════════════════════

def compute_transport(model, h_layers, g_layers, train_x, device,
                      batch=2048):
    """
    Layer-by-layer computation of the frozen-gate mean-projected system.
    Returns per-layer: δ²_ℓ, σ²_ℓ (actual), A²_ℓ, κ²_ℓ,
            and the unrolled prediction σ²_L,pred.
    """
    L   = model.depth
    n   = train_x.shape[0]

    delta_sq  = []   # innovation variance
    sigma_sq  = []   # actual residual variance
    A_sq      = []   # effective gain
    kappa_sq  = []   # gate-flip contribution
    flip_rate = []   # fraction of gate flips

    h_hat_prev = train_x  # CPU tensor, ĥ⁰ = x

    r_prev      = None
    sig_prev    = None

    for ell in range(L):
        W = model.hidden[ell].weight.detach().float()   # (d_ℓ, d_{ℓ-1})
        b = model.hidden[ell].bias.detach().float()      # (d_ℓ,)
        g_ell = g_layers[ell].float()                    # (n, d_ℓ)  actual gates
        h_ell = h_layers[ell].float()                    # (n, d_ℓ)

        # ── compute ẑ^(ℓ) = W ĥ^(ℓ-1) + b  in batches ────────
        z_hat_chunks = []
        for s in range(0, n, batch):
            e = min(s + batch, n)
            hb = h_hat_prev[s:e].to(device)
            z_hat_chunks.append(F.linear(hb, W.to(device), b.to(device)).cpu())
        z_hat = torch.cat(z_hat_chunks, 0)               # (n, d_ℓ)

        # ĝ = actual gate
        g_hat = g_ell

        # μ̂_j = mean |ẑ_ij| over samples where gate active
        abs_z_hat    = z_hat.abs()
        act_sum      = (g_hat * abs_z_hat).sum(0)         # (d,)
        act_count    = g_hat.sum(0).clamp(min=1)           # (d,)
        mu_hat       = act_sum / act_count                 # (d,)

        # ĥ^(ℓ) = ĝ ⊙ μ̂
        h_hat = g_hat * mu_hat.unsqueeze(0)                # (n, d)

        # innovation: δ^(ℓ) = ĝ ⊙ (|ẑ| − μ̂)
        delta = g_hat * (abs_z_hat - mu_hat.unsqueeze(0))  # (n, d)

        # residual: r^(ℓ) = h^(ℓ) − ĥ^(ℓ)
        r = h_ell - h_hat                                  # (n, d)

        # innovation variance δ²_ℓ
        d2 = (delta ** 2).sum(1).mean().item()
        delta_sq.append(d2)

        # actual σ²_ℓ
        s2 = (r ** 2).sum(1).mean().item()
        sigma_sq.append(s2)

        # effective gain A²_ℓ  (undefined for ℓ=0)
        if ell > 0 and sig_prev is not None and sig_prev > 1e-20:
            # propagated = G^(ℓ) W^(ℓ) r^(ℓ-1)
            prop_sq_sum = 0.0
            for s in range(0, n, batch):
                e = min(s + batch, n)
                rb = r_prev[s:e].to(device)
                gb = g_hat[s:e].to(device)
                p  = F.linear(rb, W.to(device)) * gb       # no bias
                prop_sq_sum += (p ** 2).sum().item()
            a2 = (prop_sq_sum / n) / sig_prev
            A_sq.append(a2)
        else:
            A_sq.append(0.0)

        # gate-flip count: where sign(ẑ) ≠ actual gate
        z_hat_gate = (z_hat > 0).float()
        flips = (z_hat_gate != g_hat)
        n_flips = flips.float().sum().item()
        flip_rate.append(n_flips / (n * g_hat.shape[1]))
        # κ²_ℓ = mean over i of Σ_{j: flip} h²_ij
        k2 = (h_ell ** 2 * flips.float()).sum().item() / n
        kappa_sq.append(k2)

        r_prev   = r
        sig_prev = s2
        h_hat_prev = h_hat

    # ── unrolled recursion prediction ─────────────────────────
    # σ²_L,pred = Σ_ℓ A²_{ℓ→L} δ²_ℓ
    # A²_{ℓ→L} = Π_{k=ℓ}^{L-1} A²_k   (with A²_{L→L}=1)
    # Note: A_sq[0]=0 by convention; cumulative gain from ℓ=0
    # uses A_sq[1..L-1].
    cum_gain = [0.0] * L
    cum_gain[L - 1] = 1.0
    for ell in range(L - 2, -1, -1):
        cum_gain[ell] = A_sq[ell + 1] * cum_gain[ell + 1]
    sigma_L_pred = sum(cum_gain[ell] * delta_sq[ell] for ell in range(L))

    # one-step predictions
    sigma_sq_pred_1step = [0.0]
    for ell in range(1, L):
        pred = A_sq[ell] * sigma_sq[ell - 1] + delta_sq[ell]
        sigma_sq_pred_1step.append(pred)

    # bottleneck
    layer_contrib = [cum_gain[ell] * delta_sq[ell] for ell in range(L)]
    bottleneck = int(np.argmax(layer_contrib))

    return {
        "delta_sq":          delta_sq,
        "sigma_sq":          sigma_sq,
        "A_sq":              A_sq,
        "kappa_sq":          kappa_sq,
        "flip_rate":         flip_rate,
        "cum_gain":          cum_gain,
        "sigma_L_actual":    sigma_sq[-1],
        "sigma_L_pred":      sigma_L_pred,
        "sigma_sq_pred_1step": sigma_sq_pred_1step,
        "layer_contrib":     layer_contrib,
        "bottleneck_layer":  bottleneck,
    }


# ════════════════════════════════════════════════════════════════
# 7.  SECTION 3 — HESSIAN & EVIDENCE
# ════════════════════════════════════════════════════════════════

def compute_hessian_evidence(model, h_last, g_last, logits, labels,
                             device, lanczos_k=LANCZOS_K,
                             evidence_sub=EVIDENCE_SUB):
    """
    Compute:
      - tr(H_data) via the explicit formula  (Prop 3.9)
      - top eigenvalues via Lanczos on explicit HVP
      - evidence perturbation terms: tr(Q), ‖F̄‖², ‖R‖², |L|*_ub, |L|*_sub
    """
    n, d = h_last.shape
    C = logits.shape[1]

    # probabilities and prediction uncertainty α_i
    probs = F.softmax(logits, dim=1)                     # (n, C)
    alpha = (probs * (1 - probs)).sum(1)                  # (n,)

    # features φ_i = [h_i; 1]
    phi = torch.cat([h_last, torch.ones(n, 1)], dim=1)   # (n, d+1)

    # ── Hessian trace (exact formula) ─────────────────────────
    phi_norm_sq = (phi ** 2).sum(1)                       # (n,)
    tr_H_data = (alpha * phi_norm_sq).mean().item()

    # ── top eigenvalues via Lanczos ───────────────────────────
    # HVP: H v = (1/n) Σ_i φ_i (A_i (φ_iᵀ V))ᵀ  with V = reshape(v)
    phi_d = phi.to(device)
    probs_d = probs.to(device)
    dim_out = (d + 1) * C

    def hvp(v):
        V = v.reshape(d + 1, C)           # (d+1, C)
        S = phi_d @ V                      # (n, C)
        AS = probs_d * S - probs_d * (probs_d * S).sum(-1, keepdim=True)
        return ((1.0 / n) * phi_d.T @ AS).reshape(-1)

    top_eigs = lanczos(hvp, dim_out, lanczos_k, device)

    # spectral ratio ρ = βτ² λ_max(H_data)
    # with β=n, τ²=1/weight_decay
    tau_sq = 1.0 / WEIGHT_DECAY
    rho = n * tau_sq * top_eigs[0] if len(top_eigs) > 0 else 0.0

    # ── evidence perturbation terms ───────────────────────────
    g_f = g_last.float()
    active_sum   = (g_f * h_last).sum(0)
    active_count = g_f.sum(0).clamp(min=1)
    mu_bar = active_sum / active_count

    dm = h_last - g_f * mu_bar.unsqueeze(0)              # (n, d)

    # F̄_i = sqrt(α_i/n) [g_i ⊙ μ̄; 1],  R_i = sqrt(α_i/n) [g_i ⊙ δm; 0]
    w = (alpha / n).sqrt().unsqueeze(1)                   # (n, 1) weights
    Fbar = w * torch.cat([g_f * mu_bar.unsqueeze(0),
                          torch.ones(n, 1)], dim=1)       # (n, d+1)
    R    = w * torch.cat([dm, torch.zeros(n, 1)], dim=1)  # (n, d+1)

    tr_Q       = (R ** 2).sum().item()                     # ‖R‖²_F
    Fbar_norm2 = (Fbar ** 2).sum().item()
    R_norm2    = tr_Q

    # upper bound on |L|*: 2‖F̄‖_F ‖R‖_F
    L_nuc_ub = 2 * math.sqrt(Fbar_norm2) * math.sqrt(R_norm2)

    # alignment cosine
    FbarR = (Fbar * R).sum().item()
    alignment_cos = FbarR / max(math.sqrt(Fbar_norm2) * math.sqrt(R_norm2), 1e-12)

    # actual |L|* on a subsample, in parameter space:
    # L = F̄^T R + R^T F̄
    if n > evidence_sub:
        idx = torch.randperm(n)[:evidence_sub]
        Fs, Rs = Fbar[idx], R[idx]
    else:
        Fs, Rs = Fbar, R
    L_mat = Fs.T @ Rs + Rs.T @ Fs                        # (d+1, d+1)
    svs = torch.linalg.svdvals(L_mat.to(device)).cpu()
    L_nuc_sub = svs.sum().item()

    # evidence condition ratio:  |L|* (1+cλ_max) / tr(Q)
    # use c = n τ² (the natural posterior temperature)
    c_val = n * tau_sq
    lam_max_K = top_eigs[0] * n if len(top_eigs) > 0 else 0.0
    # Note: λ_max(K) ≈ n × λ_max(H_data/n) ... actually need the dual kernel eigenvalue.
    # Approximate: λ_max(FF^T) ≈ n × λ_max(H_data) for the weighted kernel
    # This is a rough proxy.  We'll store the components for post-analysis.

    return {
        "tr_H_data":      tr_H_data,
        "top_eigs":       top_eigs[:10].tolist() if len(top_eigs) >= 10 else top_eigs.tolist(),
        "spectral_ratio_rho": float(rho),
        "tr_Q":           tr_Q,
        "Fbar_norm2":     Fbar_norm2,
        "R_norm2":        R_norm2,
        "L_nuc_ub":       L_nuc_ub,
        "L_nuc_sub":      L_nuc_sub,
        "alignment_cos":  alignment_cos,
        "alpha_mean":     alpha.mean().item(),
        "alpha_std":      alpha.std().item(),
    }


def lanczos(hvp_fn, dim, k, device):
    """Lanczos algorithm for top-k eigenvalues via Hessian-vector products."""
    v = torch.randn(dim, device=device, dtype=torch.float32)
    v = v / v.norm()

    alphas, betas = [], []
    V = [v]

    for j in range(min(k, dim)):
        w = hvp_fn(v)
        alpha = torch.dot(w, v).item()
        alphas.append(alpha)

        if j > 0:
            w = w - betas[-1] * V[-2] - alpha * v
        else:
            w = w - alpha * v

        # full reorthogonalisation
        for vi in V:
            w = w - torch.dot(w, vi) * vi

        beta = w.norm().item()
        if beta < 1e-12:
            break
        betas.append(beta)
        v = w / beta
        V.append(v)

    m = len(alphas)
    T = np.zeros((m, m))
    for i in range(m):
        T[i, i] = alphas[i]
    for i in range(min(len(betas), m - 1)):
        T[i, i + 1] = betas[i]
        T[i + 1, i] = betas[i]

    eigs = np.sort(np.linalg.eigvalsh(T))[::-1]
    return eigs


# ════════════════════════════════════════════════════════════════
# 8.  SECTIONS 5–6 — GATE-kNN
# ════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_gate_knn(train_g_last, test_g_last,
                     train_labels, test_labels,
                     model_test_preds,
                     model, device,
                     k_vals=KNN_K,
                     batch=256):
    """
    Gate-kNN in last-layer Hamming space.
    Also checks condition (17) of Theorem 6.2.
    """
    train_g = train_g_last.float()               # (n, d)
    test_g  = test_g_last.float()                 # (m, d)
    n = train_g.shape[0]
    m = test_g.shape[0]

    # precompute ‖g‖₁ for Hamming
    train_ones = train_g.sum(1)                   # (n,)

    # output weights for condition (17)
    W = model.head.weight.detach().cpu().float()
    b = model.head.bias.detach().cpu().float()
    h_last_tr = train_g_last                      # we'll need h for margins, but
    # Actually we need h not g for margins. We'll receive them externally.
    # For now, compute kNN metrics. Condition (17) checked in main.

    max_k = max(k_vals)
    results = {f"knn_acc_k{k}": 0 for k in k_vals}
    results.update({f"agree_k{k}": 0 for k in k_vals})
    results.update({f"unanimous_k{k}": 0 for k in k_vals})
    results.update({f"avg_rmax_k{k}": 0.0 for k in k_vals})
    results.update({f"max_rmax_k{k}": 0.0 for k in k_vals})

    # process test set in batches
    for s in range(0, m, batch):
        e = min(s + batch, m)
        tg = test_g[s:e].to(device)
        t_ones = tg.sum(1)                        # (batch,)

        # dot product → Hamming distance
        dots = tg @ train_g.to(device).T          # (batch, n)
        hamming = t_ones.unsqueeze(1) + train_ones.to(device).unsqueeze(0) - 2 * dots

        topk_d, topk_i = hamming.topk(max_k, dim=1, largest=False)
        topk_i = topk_i.cpu()
        topk_d = topk_d.cpu()

        true_lab = test_labels[s:e]
        pred_lab = model_test_preds[s:e]

        for k in k_vals:
            nn_idx = topk_i[:, :k]
            nn_lab = train_labels[nn_idx]                       # (batch, k)
            knn_pred = nn_lab.mode(1).values
            results[f"knn_acc_k{k}"]  += (knn_pred == true_lab).sum().item()
            results[f"agree_k{k}"]    += (knn_pred == pred_lab).sum().item()
            unan = (nn_lab == nn_lab[:, 0:1]).all(1)
            results[f"unanimous_k{k}"] += unan.sum().item()
            rmax = topk_d[:, :k].max(1).values
            results[f"avg_rmax_k{k}"]  += rmax.sum().item()
            results[f"max_rmax_k{k}"] = max(results[f"max_rmax_k{k}"], rmax.max().item())

    for k in k_vals:
        results[f"knn_acc_k{k}"]  /= m
        results[f"agree_k{k}"]    /= m
        results[f"unanimous_k{k}"] /= m
        results[f"avg_rmax_k{k}"]  /= m

    return results


# ════════════════════════════════════════════════════════════════
# 9.  FULL-NETWORK GATE-kNN  (optional, for Remark 5.1)
# ════════════════════════════════════════════════════════════════

@torch.no_grad()
def compute_full_gate_knn(train_g_layers, test_g_layers,
                          train_labels, test_labels,
                          model_test_preds, device,
                          k_vals=[5, 10], batch=256):
    """
    kNN using the full-network gate code (concatenation of all layers).
    """
    train_g = torch.cat([g.float() for g in train_g_layers], dim=1)  # (n, D)
    test_g  = torch.cat([g.float() for g in test_g_layers],  dim=1)  # (m, D)
    n, D = train_g.shape
    m = test_g.shape[0]

    train_ones = train_g.sum(1)
    max_k = max(k_vals)

    results = {}
    for k in k_vals:
        results[f"full_knn_acc_k{k}"] = 0
        results[f"full_agree_k{k}"]   = 0

    # batch over test
    for s in range(0, m, batch):
        e = min(s + batch, m)
        tg = test_g[s:e].to(device)
        t_ones = tg.sum(1)

        # do train in chunks to manage memory for large D
        min_hamming = torch.full((e - s, max_k), 1e9, device=device)
        min_indices = torch.zeros((e - s, max_k), dtype=torch.long, device=device)

        train_chunk = 4096
        for ts in range(0, n, train_chunk):
            te_ = min(ts + train_chunk, n)
            trg = train_g[ts:te_].to(device)
            tr_ones = train_ones[ts:te_].to(device)
            dots = tg @ trg.T
            h_dist = t_ones.unsqueeze(1) + tr_ones.unsqueeze(0) - 2 * dots

            combined = torch.cat([min_hamming, h_dist], dim=1)
            comb_idx = torch.cat([
                min_indices,
                torch.arange(ts, te_, device=device).unsqueeze(0).expand(e - s, -1)
            ], dim=1)
            topk_v, topk_p = combined.topk(max_k, dim=1, largest=False)
            min_hamming = topk_v
            min_indices = comb_idx.gather(1, topk_p)

        topk_i = min_indices.cpu()
        true_lab = test_labels[s:e]
        pred_lab = model_test_preds[s:e]

        for k in k_vals:
            nn_lab = train_labels[topk_i[:, :k]]
            knn_pred = nn_lab.mode(1).values
            results[f"full_knn_acc_k{k}"]  += (knn_pred == true_lab).sum().item()
            results[f"full_agree_k{k}"]    += (knn_pred == pred_lab).sum().item()

    for k in k_vals:
        results[f"full_knn_acc_k{k}"] /= m
        results[f"full_agree_k{k}"]   /= m

    return results


# ════════════════════════════════════════════════════════════════
# 10. CONDITION (17) CHECK
# ════════════════════════════════════════════════════════════════

def check_condition17(eps_max, gamma_train, w_tilde_inf_max, avg_rmax):
    """
    Thm 6.2 condition:  2 max_c ‖w̃_c‖∞ · rmax + 4ε₀ < min_{i∈Nk} γ_i
    We use global proxies: ε₀ ≈ εmax, γ ≈ γ_min (conservative).
    """
    lhs = 2 * w_tilde_inf_max * avg_rmax + 4 * eps_max
    rhs = gamma_train
    return {
        "cond17_lhs":      lhs,
        "cond17_rhs_gmin": rhs,
        "cond17_satisfied": bool(lhs < rhs),
        "cond17_ratio":    lhs / max(rhs, 1e-12),
    }


def metric_failed_result(name, exc):
    return {
        f"{name}_computed": False,
        f"{name}_error": f"{type(exc).__name__}: {exc}",
    }


def run_metric(name, fn):
    t0 = time.time()
    try:
        result = fn()
        if not isinstance(result, dict):
            raise TypeError(f"{name} did not return a dict")
        result[f"{name}_computed"] = True
        return result, time.time() - t0, None, None
    except Exception as exc:
        return (
            metric_failed_result(name, exc),
            time.time() - t0,
            exc,
            traceback.format_exc(),
        )


def extract_top_eig(sec3):
    top_eigs = sec3.get("top_eigs", [])
    return top_eigs[0] if top_eigs else float("nan")


# ════════════════════════════════════════════════════════════════
# 11. SINGLE CONFIGURATION RUN
# ════════════════════════════════════════════════════════════════

def run_one(depth, width, dataset, train_loader, test_loader,
            full_loader, device, results_dir):
    """Train, measure, discard.  Return dict of all quantities."""
    tag = f"{dataset}_L{depth}_D{width}"
    print(f"\n{'='*60}")
    print(f"  {tag}")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # ── build & train ──
    model = ReLUNet(INPUT_DIM, width, depth, NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params:,}")

    t0 = time.time()
    train_metrics = train_model(
        model,
        train_loader,
        test_loader,
        device,
        depth,
        train_eval_loader=full_loader,
    )
    t_train = time.time() - t0
    print(f"  training done in {t_train:.1f}s — "
          f"train_acc={train_metrics['train_acc']:.4f}  "
          f"test_acc={train_metrics['test_acc']:.4f}")

    # skip analysis if model didn't train at all
    if train_metrics["test_acc"] < 0.15:
        print("  *** TRAINING FAILED — skipping analysis ***")
        return {"tag": tag, "depth": depth, "width": width,
                "dataset": dataset, "n_params": n_params,
                "training_failed": True, **train_metrics}

    base_result = {
        "tag": tag,
        "depth": depth,
        "width": width,
        "dataset": dataset,
        "n_params": n_params,
        "training_failed": False,
        "time_train": round(t_train, 1),
        **train_metrics,
    }

    # ── extract activations and analysis inputs ──
    t1 = time.time()
    try:
        model.eval()
        h_tr, g_tr, logits_tr, labels_tr = extract(model, full_loader, device)
        h_te, g_te, logits_te, labels_te = extract(model, test_loader, device)
        preds_te = logits_te.argmax(1)

        train_x_chunks = []
        for xb, _ in full_loader:
            train_x_chunks.append(xb)
        train_x = torch.cat(train_x_chunks, 0)

        t_extract = time.time() - t1
        print(f"  extraction: {t_extract:.1f}s")
    except Exception as exc:
        t_extract = time.time() - t1
        print(f"  extraction failed after {t_extract:.1f}s: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        result = {
            **base_result,
            "analysis_inputs_ready": False,
            "analysis_input_error": f"{type(exc).__name__}: {exc}",
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    sec2, t2, err2, tb2 = run_metric(
        "sec2",
        lambda: compute_gate_domination(h_tr[-1], g_tr[-1], logits_tr,
                                        labels_tr, model, device),
    )
    if err2 is None:
        print(f"  sec2 (gate dom): {t2:.1f}s  "
              f"CV(m)={sec2['cv_m']:.4f}  "
              f"dom_ratio={sec2['gate_dom_ratio']:.2f}")
    else:
        print(f"  sec2 (gate dom) failed after {t2:.1f}s: {sec2['sec2_error']}")
        print(tb2.rstrip())

    sec4, t3, err4, tb4 = run_metric(
        "sec4",
        lambda: compute_transport(model, h_tr, g_tr, train_x, device),
    )
    if err4 is None:
        print(f"  sec4 (transport): {t3:.1f}s  "
              f"σ²_L actual={sec4['sigma_L_actual']:.4e}  "
              f"pred={sec4['sigma_L_pred']:.4e}")
    else:
        print(f"  sec4 (transport) failed after {t3:.1f}s: {sec4['sec4_error']}")
        print(tb4.rstrip())

    sec3, t4, err3, tb3 = run_metric(
        "sec3",
        lambda: compute_hessian_evidence(model, h_tr[-1], g_tr[-1],
                                         logits_tr, labels_tr, device),
    )
    if err3 is None:
        print(f"  sec3 (hessian):  {t4:.1f}s  "
              f"tr(H)={sec3['tr_H_data']:.4e}  "
              f"λ₁={extract_top_eig(sec3):.4e}")
    else:
        print(f"  sec3 (hessian) failed after {t4:.1f}s: {sec3['sec3_error']}")
        print(tb3.rstrip())

    sec56, t5, err56, tb56 = run_metric(
        "sec56",
        lambda: compute_gate_knn(g_tr[-1], g_te[-1],
                                 labels_tr, labels_te,
                                 preds_te, model, device),
    )
    if err56 is None:
        print(f"  sec56 (kNN):     {t5:.1f}s  "
              f"kNN@10={sec56['knn_acc_k10']:.4f}  "
              f"agree@10={sec56['agree_k10']:.4f}")
    else:
        print(f"  sec56 (kNN) failed after {t5:.1f}s: {sec56['sec56_error']}")
        print(tb56.rstrip())

    sec56_full, t6, err56_full, tb56_full = run_metric(
        "sec56_full",
        lambda: compute_full_gate_knn(g_tr, g_te,
                                      labels_tr, labels_te,
                                      preds_te, device),
    )
    if err56_full is None:
        print(f"  sec56 (full):    {t6:.1f}s  "
              f"full_kNN@10={sec56_full.get('full_knn_acc_k10', float('nan')):.4f}")
    else:
        print(f"  sec56 (full) failed after {t6:.1f}s: {sec56_full['sec56_full_error']}")
        print(tb56_full.rstrip())

    cond17_default = {
        "cond17_computed": False,
        "cond17_error": "missing prerequisites",
    }
    if sec2.get("sec2_computed") and sec56.get("sec56_computed"):
        cond17, _, cond17_err, cond17_tb = run_metric(
            "cond17",
            lambda: check_condition17(
                sec2["eps_max"],
                sec2["gamma_min"],
                sec2["w_tilde_inf_max"],
                sec56.get("max_rmax_k10", 0.0),
            ),
        )
        if cond17_err is not None:
            print(f"  cond17 failed: {cond17['cond17_error']}")
            print(cond17_tb.rstrip())
    else:
        cond17 = cond17_default
        print("  cond17 skipped: missing sec2/sec56 prerequisites")

    act_density, _, act_err, act_tb = run_metric(
        "act_density",
        lambda: {
            "act_density_per_layer": [g_tr[ell].float().mean().item() for ell in range(depth)],
        },
    )
    if act_err is not None:
        print(f"  act_density failed: {act_density['act_density_error']}")
        print(act_tb.rstrip())

    # ── aggregate results ──
    result = {
        **base_result,
        "analysis_inputs_ready": True,
        "time_extract": round(t_extract, 1),
        **sec2,
        **sec4,
        **sec3,
        **sec56,
        **sec56_full,
        **cond17,
        **act_density,
    }

    # ── free memory ──
    del model, h_tr, g_tr, h_te, g_te, logits_tr, logits_te
    del labels_tr, labels_te, preds_te, train_x
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ════════════════════════════════════════════════════════════════
# 12. MAIN
# ════════════════════════════════════════════════════════════════

def main():
    global EPOCHS

    parser = argparse.ArgumentParser()
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--depths",      nargs="+", type=int, default=DEPTHS)
    parser.add_argument("--widths",      nargs="+", type=int, default=WIDTHS)
    parser.add_argument("--datasets",    nargs="+", default=["cifar10", "svhn"])
    parser.add_argument("--epochs",      type=int, default=EPOCHS)
    args = parser.parse_args()

    EPOCHS = args.epochs

    device = torch.device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True

    all_results = {}

    for ds in args.datasets:
        print(f"\n{'#'*70}")
        print(f"  DATASET: {ds}")
        print(f"{'#'*70}")
        try:
            trl, tel, trl_full = get_loaders(ds)
        except Exception as exc:
            print(f"  loader setup failed for {ds}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            all_results[ds] = {
                f"{ds}_loader_error": {
                    "dataset": ds,
                    "run_failed": True,
                    "run_error": f"{type(exc).__name__}: {exc}",
                }
            }
            continue

        ds_results = {}
        for L in args.depths:
            for D in args.widths:
                try:
                    res = run_one(L, D, ds, trl, tel, trl_full,
                                  device, results_dir)
                except Exception as exc:
                    tag = f"{ds}_L{L}_D{D}"
                    print(f"  {tag} failed unexpectedly: {type(exc).__name__}: {exc}")
                    traceback.print_exc()
                    res = {
                        "tag": tag,
                        "depth": L,
                        "width": D,
                        "dataset": ds,
                        "training_failed": False,
                        "run_failed": True,
                        "run_error": f"{type(exc).__name__}: {exc}",
                    }
                ds_results[res["tag"]] = res

                # save incrementally
                out_path = results_dir / f"{ds}_results.json"
                with open(out_path, "w") as f:
                    json.dump(ds_results, f, indent=2, default=_json_default)
                print(f"  → saved to {out_path}")

        all_results[ds] = ds_results

    # ── final summary ──
    print_summary(all_results, args.depths, args.widths)

    # save combined
    combined_path = results_dir / "all_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=_json_default)
    print(f"\nAll results saved to {combined_path}")


def _json_default(obj):
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, bool):
        return bool(obj)
    return str(obj)


def print_summary(all_results, depths, widths):
    """Print a condensed heatmap-style summary."""
    for ds, ds_res in all_results.items():
        print(f"\n{'─'*70}")
        print(f"  {ds.upper()} — Summary Heatmaps")
        print(f"{'─'*70}")

        for metric, fmt in [
            ("cv_m",           "{:7.4f}"),
            ("gate_dom_ratio", "{:7.2f}"),
            ("test_acc",       "{:7.4f}"),
            ("knn_acc_k10",    "{:7.4f}"),
            ("agree_k10",      "{:7.4f}"),
            ("sigma_L_actual", "{:9.2e}"),
            ("sigma_L_pred",   "{:9.2e}"),
        ]:
            print(f"\n  {metric}:")
            header = "  L\\D  " + "".join(f"{d:>9}" for d in widths)
            print(header)
            for L in depths:
                row = f"  {L:3d}  "
                for D in widths:
                    tag = f"{ds}_L{L}_D{D}"
                    r = ds_res.get(tag, {})
                    if r.get("training_failed", True) or r.get("run_failed", False):
                        row += "    FAIL "
                    else:
                        val = r.get(metric, float("nan"))
                        row += fmt.format(val)
                print(row)


if __name__ == "__main__":
    main()
