#!/usr/bin/env python3
"""
Margin-Preservation Experiment v2
=================================
Tests the pairwise margin decomposition theorem:

  M_{a,c}(x) = M̃_{a,c}^(ν)(x) + R_{a,c}^(ν)(x)

where for ANY positive reference vector ν:
  M̃^(ν) = Σ_j (w_a - w_c)_j g_j(x) ν_j + (b_a - b_c)   [gate-only margin]
  R^(ν)  = Σ_j (w_a - w_c)_j g_j(x) (m_j(x) - ν_j)      [margin residual]

Classification preserved when |M̃| > |R|, equivalently:
  σ_r^(ν)(x) < ρ_{a,c}^(ν)(x)

where:
  σ_r^(ν) = sqrt( (1/d_act) Σ_{j:active} ((m_j - ν_j)/ν_j)^2 )
  ρ_{a,c}^(ν) = |M̃^(ν)| / (||v^(ν) ⊙ g||_2 · √d_act)     [normalized gate-margin ratio]

Key insight from review: ρ is NOT a participation ratio — it mixes weight
distribution AND sign coherence. We call it "normalized gate-margin ratio".

The theorem is gauge-independent: we test three choices of ν:
  (1) μ̄  = per-neuron mean of active magnitudes (training set)
  (2) c·1 = global scalar constant (mean across all active neurons)
  (3) ν_j ~ |N(0, μ̄_j²)| = random reference (tests that the specific ν doesn't matter)

Usage:
  python margin_experiment_v2.py                     # 4 default configs
  python margin_experiment_v2.py --configs 2x32,10x1024
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ── paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent


def _find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "svhn_sign_code_theory" / "utils.py").exists():
            return candidate
    raise RuntimeError(
        f"Could not locate project root from {start}; expected svhn_sign_code_theory/utils.py"
    )


PROJECT_ROOT = _find_project_root(SCRIPT_DIR)
sys.path.insert(0, str(PROJECT_ROOT / "svhn_sign_code_theory"))
from utils import FFNN  # noqa: E402

OUT_DIR = SCRIPT_DIR / "margin_results_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C = 10  # SVHN classes

# 4 configs maximally spread: shallow-narrow, shallow-wide, deep-narrow, deep-wide
DEFAULT_CONFIGS = [(2, 64), (4, 256), (8, 128), (10, 1024)]


# ── data ───────────────────────────────────────────────────────────────────
def get_loaders(batch_size: int, data_dir: str):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    ])
    train = datasets.SVHN(data_dir, split="train", download=True, transform=tf)
    test = datasets.SVHN(data_dir, split="test", download=True, transform=tf)
    kw = dict(num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, **kw),
        DataLoader(train, batch_size=batch_size, shuffle=False, **kw),
        DataLoader(test, batch_size=batch_size, shuffle=False, **kw),
        len(train),
        len(test),
    )


# ── training ───────────────────────────────────────────────────────────────
@torch.no_grad()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    c = t = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        c += (model(x).argmax(1) == y).sum().item()
        t += y.size(0)
    return c / t


def train_model(
    depth: int, width: int,
    train_ld: DataLoader, test_ld: DataLoader,
    epochs: int, device: torch.device,
) -> FFNN:
    model = FFNN(input_dim=3072, num_classes=C, depth=depth, width=width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")
    best_acc, best_sd = -1.0, None

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            acc = accuracy(model, test_ld, device)
            print(f"    ep {ep:3d}  test_acc {acc:.4f}", flush=True)
            if acc >= best_acc:
                best_acc, best_sd = acc, {k: v.clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    return model


# ── extraction ─────────────────────────────────────────────────────────────
@dataclass
class Bundle:
    signs: np.ndarray       # (n, d_L) int8
    magnitudes: np.ndarray  # (n, d_L) float32
    logits: np.ndarray      # (n, C)   float32
    labels: np.ndarray      # (n,)     int64

    @property
    def gates(self) -> np.ndarray:
        return (self.signs > 0).astype(np.float32)

    @property
    def features(self) -> np.ndarray:
        return self.gates * self.magnitudes


@torch.no_grad()
def extract(model: FFNN, loader: DataLoader, device: torch.device) -> Bundle:
    model.eval()
    ss, ms, ls, ys = [], [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        z = cache["preacts"][-1].float()
        ss.append(torch.where(z > 0, torch.ones_like(z, dtype=torch.int8),
                               -torch.ones_like(z, dtype=torch.int8)).cpu().numpy())
        ms.append(z.abs().cpu().numpy().astype(np.float32))
        ls.append(cache["logits"].float().cpu().numpy().astype(np.float32))
        ys.append(y.numpy().astype(np.int64))
    return Bundle(np.concatenate(ss), np.concatenate(ms),
                  np.concatenate(ls), np.concatenate(ys))


# ── magnitude replacement accuracy ────────────────────────────────────────
@torch.no_grad()
def mag_replacement_acc(model: FFNN, loader: DataLoader, device: torch.device) -> float:
    """Replace magnitudes with global scalar mean, keep gates."""
    model.eval()
    # pass 1: compute global mean positive pre-activation
    total_sum = total_count = 0.0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        for z in cache["preacts"]:
            z = z.float()
            total_sum += z.clamp_min(0).sum().item()
            total_count += (z > 0).sum().item()
    mu = total_sum / max(total_count, 1)

    # pass 2: forward with replaced magnitudes
    c = t = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        cache = model.forward_with_cache(x)
        logits = model.forward_with_fixed_gates(
            x, fixed_gates=[g.detach() for g in cache["gates"]],
            replace_layers=set(range(model.depth)),
            replacement_values={i: mu for i in range(model.depth)},
        )
        c += (logits.argmax(1) == y).sum().item()
        t += y.size(0)
    return c / t


# ── core: margin decomposition (vectorized) ───────────────────────────────
def analyze_margins_for_gauge(
    gates: np.ndarray,       # (N, d_L) float32 {0,1}
    mags: np.ndarray,        # (N, d_L) float32
    logits: np.ndarray,      # (N, C)   float32
    labels: np.ndarray,      # (N,)     int64
    w_out: np.ndarray,       # (C, d_L) float32
    b_out: np.ndarray,       # (C,)     float32
    nu: np.ndarray,          # (d_L,)   float32  -- reference vector
    gauge_name: str,
) -> dict[str, Any]:
    """
    Fully vectorized margin analysis for a given gauge ν.

    For each sample i, considers the runner-up class c* and ALL competitor classes.
    """
    N, d_L = gates.shape

    # ── per-sample basics ──
    d_act = gates.sum(axis=1)                          # (N,)
    d_act_safe = np.clip(d_act, 1.0, None)

    # relative magnitude: r_j = m_j / ν_j (active only)
    nu_safe = np.where(nu > 1e-8, nu, 1.0)            # (d_L,)
    r = np.where(gates > 0, mags / nu_safe[None, :], 0.0)  # (N, d_L)

    # σ_r = sqrt( (1/d_act) Σ_{active} (r_j - 1)^2 )
    r_dev_sq = np.where(gates > 0, (r - 1.0) ** 2, 0.0)
    sigma_r = np.sqrt(r_dev_sq.sum(axis=1) / d_act_safe)   # (N,)

    # ── gate-only logits for ALL classes ──
    # v_c = w_c ⊙ ν  for each class c
    w_nu = w_out * nu[None, :]                          # (C, d_L)
    gate_logits = gates @ w_nu.T + b_out[None, :]      # (N, C)
    gate_pred = gate_logits.argmax(axis=1)
    full_pred = logits.argmax(axis=1)

    # ── runner-up class for full model ──
    logits_masked = logits.copy()
    logits_masked[np.arange(N), labels] = -1e9
    runner_up = logits_masked.argmax(axis=1)            # (N,)

    # ── pairwise margin for (y_i, c*_i) ──
    # M̃ = gate_logits[i, y_i] - gate_logits[i, c*_i]
    M_tilde = gate_logits[np.arange(N), labels] - gate_logits[np.arange(N), runner_up]  # (N,)
    M_full = logits[np.arange(N), labels] - logits[np.arange(N), runner_up]              # (N,)

    # v_{y,c*} = (w_y - w_c*) ⊙ ν
    v = w_nu[labels] - w_nu[runner_up]                  # (N, d_L)
    # R = Σ_j v_j g_j (r_j - 1)
    R = (v * gates * (r - 1.0)).sum(axis=1)             # (N,)

    # ||v ⊙ g||_2
    vg_norm = np.sqrt((v * v * gates).sum(axis=1))      # (N,)

    # ρ = |M̃| / (||v ⊙ g||_2 · √d_act)  [normalized gate-margin ratio]
    denom = vg_norm * np.sqrt(d_act_safe)
    rho = np.abs(M_tilde) / np.clip(denom, 1e-12, None)  # (N,)

    # runner-up preservation
    runnerup_ok = sigma_r < rho

    # ── all-class preservation (vectorized) ──
    # For each sample, check all C-1 competitor classes
    # gate_margin[i, c] = gate_logits[i, y_i] - gate_logits[i, c]
    gate_margin_all = gate_logits[np.arange(N), labels][:, None] - gate_logits  # (N, C)
    # v_{y,c} for all c: w_nu[labels] - w_nu[c]
    # ||v_{y,c} ⊙ g||_2 for all c
    w_nu_y = w_nu[labels]                               # (N, d_L)
    # For each class c: v_{y,c} = w_nu_y - w_nu[c]
    # We need ||v_{y,c} ⊙ g||_2 for each (i, c)
    # = sqrt(Σ_j (w_nu_y[i,j] - w_nu[c,j])^2 * g[i,j])
    # Vectorized: for each c, compute across all i
    all_class_ok = np.ones(N, dtype=bool)
    for c_idx in range(C):
        v_c = w_nu_y - w_nu[c_idx][None, :]            # (N, d_L)
        vg_norm_c = np.sqrt((v_c * v_c * gates).sum(axis=1))  # (N,)
        denom_c = vg_norm_c * np.sqrt(d_act_safe)
        rho_c = np.abs(gate_margin_all[:, c_idx]) / np.clip(denom_c, 1e-12, None)
        # skip c == y_i (margin is 0 vs self)
        is_self = (c_idx == labels)
        fails = (~is_self) & (sigma_r >= rho_c)
        all_class_ok &= ~fails

    # ── among correctly classified points ──
    correct_mask = (full_pred == labels)
    correct_preserved = float(all_class_ok[correct_mask].mean()) if correct_mask.any() else float("nan")

    # ── decomposition sanity check ──
    decomp_err = np.abs(M_full - M_tilde - R)

    return {
        "gauge": gauge_name,
        # σ_r
        "sigma_r_mean": float(sigma_r.mean()),
        "sigma_r_median": float(np.median(sigma_r)),
        "sigma_r_p10": float(np.percentile(sigma_r, 10)),
        "sigma_r_p90": float(np.percentile(sigma_r, 90)),
        # ρ (runner-up, normalized gate-margin ratio)
        "rho_mean": float(rho.mean()),
        "rho_median": float(np.median(rho)),
        "rho_p10": float(np.percentile(rho, 10)),
        "rho_p90": float(np.percentile(rho, 90)),
        # preservation
        "runnerup_preserved_frac": float(runnerup_ok.mean()),
        "all_class_preserved_frac": float(all_class_ok.mean()),
        "among_correct_preserved_frac": correct_preserved,
        # accuracy / agreement
        "gate_only_accuracy": float((gate_pred == labels).mean()),
        "full_accuracy": float((full_pred == labels).mean()),
        "argmax_agreement": float((gate_pred == full_pred).mean()),
        # margins
        "gate_margin_mean": float(M_tilde.mean()),
        "gate_margin_median": float(np.median(M_tilde)),
        "full_margin_mean": float(M_full.mean()),
        "abs_residual_mean": float(np.abs(R).mean()),
        "abs_residual_median": float(np.median(np.abs(R))),
        # ratio |R| / |M̃|
        "R_over_Mtilde_mean": float((np.abs(R) / np.clip(np.abs(M_tilde), 1e-8, None)).mean()),
        "R_over_Mtilde_median": float(np.median(np.abs(R) / np.clip(np.abs(M_tilde), 1e-8, None))),
        # decomposition check
        "decomp_error_mean": float(decomp_err.mean()),
        "decomp_error_max": float(decomp_err.max()),
    }


def analyze_all_gauges(
    ext: Bundle, w_out: np.ndarray, b_out: np.ndarray,
    split_name: str, cap: int = 15000, seed: int = 42,
) -> dict[str, Any]:
    """Run margin analysis under 3 gauge choices."""
    rng = np.random.default_rng(seed)
    n = ext.labels.shape[0]
    idx = np.sort(rng.choice(n, min(cap, n), replace=False))

    gates = ext.gates[idx]
    mags = ext.magnitudes[idx]
    logits_sub = ext.logits[idx]
    labels_sub = ext.labels[idx]

    # Gauge 1: per-neuron training-set mean (μ̄_j)
    full_gates = ext.gates
    full_mags = ext.magnitudes
    active_count = np.clip(full_gates.sum(axis=0), 1.0, None)
    mu_bar = (full_gates * full_mags).sum(axis=0) / active_count  # (d_L,)

    # Gauge 2: global scalar constant
    global_mean = float((full_gates * full_mags).sum() / max(full_gates.sum(), 1))
    nu_const = np.full_like(mu_bar, global_mean)

    # Gauge 3: random positive reference (|N(0, μ̄_j²)|)
    nu_rand = np.abs(rng.normal(loc=0, scale=np.clip(mu_bar, 0.01, None)))
    nu_rand = np.clip(nu_rand, 1e-6, None).astype(np.float32)

    results = {}
    for name, nu in [("mu_bar", mu_bar), ("constant", nu_const), ("random", nu_rand)]:
        results[name] = analyze_margins_for_gauge(
            gates, mags, logits_sub, labels_sub, w_out, b_out, nu, name)

    results["meta"] = {
        "split": split_name,
        "n_analyzed": int(idx.shape[0]),
        "d_L": int(gates.shape[1]),
        "mu_bar_mean": float(mu_bar.mean()),
        "global_mean": global_mean,
    }
    return results


# ── sign-code kNN ──────────────────────────────────────────────────────────
def sign_knn_acc(
    train_ext: Bundle, test_ext: Bundle,
    k: int = 15, tr_cap: int = 12000, te_cap: int = 8000, seed: int = 42,
) -> float:
    rng = np.random.default_rng(seed)
    tr_i = rng.choice(len(train_ext.labels), min(tr_cap, len(train_ext.labels)), replace=False)
    te_i = rng.choice(len(test_ext.labels), min(te_cap, len(test_ext.labels)), replace=False)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_b = torch.from_numpy((train_ext.signs[tr_i] > 0).astype(np.float32)).to(dev)
    te_b = torch.from_numpy((test_ext.signs[te_i] > 0).astype(np.float32)).to(dev)
    tr_lab = train_ext.labels[tr_i]
    te_lab = test_ext.labels[te_i]
    tr_ones = tr_b.sum(1)

    correct = 0
    chunk = 512
    with torch.inference_mode():
        for s in range(0, te_b.shape[0], chunk):
            q = te_b[s:s + chunk]
            dist = q.sum(1, keepdim=True) + tr_ones.unsqueeze(0) - 2 * (q @ tr_b.T)
            _, topk = dist.topk(k, dim=1, largest=False)
            nn_lab = tr_lab[topk.cpu().numpy()]
            preds = np.array([np.bincount(row, minlength=C).argmax() for row in nn_lab])
            correct += (preds == te_lab[s:s + len(preds)]).sum()
    return int(correct) / len(te_i)


# ── single config pipeline ────────────────────────────────────────────────
def run_one(
    depth: int, width: int,
    train_ld: DataLoader, eval_ld: DataLoader, test_ld: DataLoader,
    n_train: int, n_test: int, epochs: int, device: torch.device,
) -> dict[str, Any]:
    key = f"L{depth}_D{width}"
    t0 = time.time()
    print(f"\n{'='*60}\n  {key}  ({depth} layers, width {width})\n{'='*60}", flush=True)

    # train
    model = train_model(depth, width, train_ld, test_ld, epochs, device)
    t_train = time.time() - t0

    # extract
    print(f"  extracting bundles...", flush=True)
    tr_ext = extract(model, eval_ld, device)
    te_ext = extract(model, test_ld, device)
    test_acc = float((te_ext.logits.argmax(1) == te_ext.labels).mean())
    train_acc = float((tr_ext.logits.argmax(1) == tr_ext.labels).mean())

    # output layer
    w = model.output_layer.weight.detach().cpu().numpy().astype(np.float32)
    b = model.output_layer.bias.detach().cpu().numpy().astype(np.float32)

    # margin analysis (3 gauges × 2 splits)
    print(f"  margin decomposition (train)...", flush=True)
    tr_margins = analyze_all_gauges(tr_ext, w, b, "train")
    print(f"  margin decomposition (test)...", flush=True)
    te_margins = analyze_all_gauges(te_ext, w, b, "test")

    # kNN
    print(f"  sign-code kNN...", flush=True)
    knn = sign_knn_acc(tr_ext, te_ext)

    # magnitude replacement
    print(f"  magnitude replacement...", flush=True)
    try:
        mr = mag_replacement_acc(model, test_ld, device)
        drop = test_acc - mr
    except Exception as e:
        print(f"    failed: {e}", flush=True)
        mr, drop = float("nan"), float("nan")

    total = time.time() - t0
    print(f"  {key} done in {total:.0f}s", flush=True)

    return {
        "config": key, "depth": depth, "width": width,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_acc": train_acc, "test_acc": test_acc,
        "sign_knn_acc": knn, "mag_replacement_acc": mr, "mag_drop": drop,
        "train_time_s": t_train, "total_time_s": total,
        "train_margins": tr_margins, "test_margins": te_margins,
    }


# ── JSON encoder ───────────────────────────────────────────────────────────
class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


# ── main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=str, default="")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    configs = DEFAULT_CONFIGS
    if args.configs:
        configs = []
        for tok in args.configs.split(","):
            d, w = tok.strip().lower().split("x")
            configs.append((int(d), int(w)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)

    train_ld, eval_ld, test_ld, n_tr, n_te = get_loaders(args.batch_size, str(OUT_DIR / "data"))
    out = {"meta": {"seed": args.seed, "epochs": args.epochs, "configs": [f"{d}x{w}" for d, w in configs]}}

    for depth, width in configs:
        r = run_one(depth, width, train_ld, eval_ld, test_ld, n_tr, n_te, args.epochs, device)
        out[r["config"]] = r

        # save incrementally
        with open(OUT_DIR / "results.json", "w") as f:
            json.dump(out, f, indent=2, cls=NpEnc)

        # compact summary
        mu = r["test_margins"]["mu_bar"]
        co = r["test_margins"]["constant"]
        ra = r["test_margins"]["random"]
        print(f"\n  ┌─── {r['config']} ─────────────────────────────────┐")
        print(f"  │ test_acc={r['test_acc']:.4f}  knn={r['sign_knn_acc']:.4f}  mag_drop={r['mag_drop']:.4f}")
        print(f"  │")
        print(f"  │ TEST margin analysis (3 gauges):")
        print(f"  │ {'gauge':>10} {'σ_r':>8} {'ρ':>8} {'σ_r<ρ':>8} {'gate_acc':>9} {'agree':>8} {'|R|/|M̃|':>8}")
        for g in [mu, co, ra]:
            print(f"  │ {g['gauge']:>10} {g['sigma_r_mean']:8.4f} {g['rho_mean']:8.4f} "
                  f"{g['all_class_preserved_frac']:8.4f} {g['gate_only_accuracy']:9.4f} "
                  f"{g['argmax_agreement']:8.4f} {g['R_over_Mtilde_mean']:8.4f}")
        print(f"  │")
        print(f"  │ decomp check (μ̄ gauge): mean err = {mu['decomp_error_mean']:.2e}")
        print(f"  └{'─'*50}┘\n")

        torch.cuda.empty_cache()

    # final comparison table
    print(f"\n{'='*100}")
    print(f"  SUMMARY TABLE (test set, μ̄ gauge)")
    print(f"{'='*100}")
    print(f"{'Config':>12} {'test':>6} {'knn':>6} {'drop':>7} {'σ_r':>7} {'ρ':>7} "
          f"{'σ<ρ all':>8} {'σ<ρ|ok':>8} {'gate':>7} {'agree':>7} {'|R/M̃|':>7}")
    print(f"{'─'*12} {'─'*6} {'─'*6} {'─'*7} {'─'*7} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*7} {'─'*7}")
    for depth, width in configs:
        k = f"L{depth}_D{width}"
        r = out.get(k)
        if not r:
            continue
        m = r["test_margins"]["mu_bar"]
        print(f"{k:>12} {r['test_acc']:.4f} {r['sign_knn_acc']:.4f} {r['mag_drop']:7.4f} "
              f"{m['sigma_r_mean']:7.4f} {m['rho_mean']:7.4f} "
              f"{m['all_class_preserved_frac']:8.4f} {m['among_correct_preserved_frac']:8.4f} "
              f"{m['gate_only_accuracy']:7.4f} {m['argmax_agreement']:7.4f} "
              f"{m['R_over_Mtilde_mean']:7.4f}")

    print(f"\n  GAUGE INDEPENDENCE CHECK (test set, all-class preserved fraction)")
    print(f"{'Config':>12} {'μ̄':>8} {'const':>8} {'random':>8}")
    for depth, width in configs:
        k = f"L{depth}_D{width}"
        r = out.get(k)
        if not r:
            continue
        print(f"{k:>12} {r['test_margins']['mu_bar']['all_class_preserved_frac']:8.4f} "
              f"{r['test_margins']['constant']['all_class_preserved_frac']:8.4f} "
              f"{r['test_margins']['random']['all_class_preserved_frac']:8.4f}")

    print(f"\n{'='*100}")
    print(f"Results: {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
