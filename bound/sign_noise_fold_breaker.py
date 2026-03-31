"""
Hamming-locality breaker: anti-contrastive sign repulsion + magnitude bypass.

Goal: produce a network that classifies well (~98%+ on MNIST) but whose
last-layer sign codes have DESTROYED local Hamming structure, making
the gate-kNN bound vacuous.

Strategy:
  1. Anti-contrastive loss on soft sign codes: for each class c, compute
     the L2-normalised centroid of tanh(z/τ) vectors. Minimise ||centroid_c||²
     across classes — this directly minimises mean pairwise cosine similarity
     of same-class sign codes, which is 1-2*Hamming_distance.
  2. Magnitude bypass head: a linear classifier that receives only |h_last|
     (absolute post-activation magnitudes). Trained with cross-entropy, giving
     the network an explicit channel to route class information AWAY from signs.
  3. SiLU activation: empirically has the most residual magnitude signal
     (your intervention experiment showed SiLU drops from 0.80→0.60 under
     full magnitude replacement — 20pp of information in magnitudes).

Loss = L_CE(main) + λ_mag * L_CE(mag_head) + λ_rep * L_anti_contrastive

The anti-contrastive attacks k-NN directly because:
  d_Hamming(s,s') = (1 - s·s'/D) / 2  for s,s' ∈ {-1,+1}^D
so minimising within-class cosine similarity = maximising within-class
Hamming distance = destroying the neighbourhood purity that k-NN needs.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parents[0]
NUM_FOLDS = 5
KNN_K_VALUES = [1, 3, 5]
DELTA = 0.05


# ───────────────────────────── config ─────────────────────────────

@dataclass
class Config:
    dataset: str = "mnist"
    data_root: str = str(ROOT / "data")
    subset_size: int | None = None
    seed: int = 0

    hidden_dim: int = 1024
    depth: int = 6
    activation: str = "silu"

    batch_size: int = 512
    eval_batch_size: int = 2048
    epochs: int = 80
    lr: float = 1.0e-3
    min_lr: float = 1.0e-5
    weight_decay: float = 1.0e-5

    # Anti-contrastive sign repulsion
    lambda_repulsion: float = 3.0         # weight of anti-contrastive loss
    repulsion_tau: float = 2.0            # temperature for soft signs
    repulsion_warmup_epochs: int = 15     # linear warmup
    # Between-class attraction: pull different-class centroids together
    lambda_attract: float = 1.0           # weight of between-class attraction
    # Magnitude bypass head
    lambda_mag: float = 2.0              # weight of magnitude-head CE
    mag_warmup_epochs: int = 5           # linear warmup

    num_workers: int = 4
    device: str = "cuda"
    no_amp: bool = False

    knn_test_chunk_size: int = 2048
    knn_train_block_size: int = 8192
    use_fp16_distance: bool = True

    output_dir: str = str(ROOT / "results" / "hamming_breaker")
    run_name: str = "ffnn_mnist_silu_hamming_breaker"


# ───────────────────────────── utilities ──────────────────────────

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sign_minus(x: torch.Tensor) -> torch.Tensor:
    """sign function with sign(0)=-1 convention."""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def kl_bernoulli(q: float, p: float) -> float:
    if q <= 0:
        return -math.log(max(1.0 - p, 1e-15))
    if q >= 1:
        return -math.log(max(p, 1e-15))
    if p <= 0 or p >= 1:
        return float("inf")
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inv_upper(q: float, budget: float) -> float:
    if budget <= 0:
        return q
    lo, hi = q, 1.0 - 1e-12
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if kl_bernoulli(q, mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def majority_vote(neighbor_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.zeros(
        (neighbor_labels.size(0), num_classes),
        device=neighbor_labels.device,
        dtype=torch.int32,
    )
    counts.scatter_add_(1, neighbor_labels, torch.ones_like(neighbor_labels, dtype=torch.int32))
    return counts.argmax(dim=1)


def knn_predict_sign(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    k: int,
    device: torch.device,
    test_chunk_size: int,
    train_block_size: int,
    use_fp16_distance: bool,
) -> torch.Tensor:
    effective_k = max(1, min(k, train_features.size(0)))
    compute_dtype = torch.float16 if use_fp16_distance and device.type == "cuda" else torch.float32
    use_int8_matmul = (
        train_features.dtype == torch.int8
        and test_features.dtype == torch.int8
        and device.type == "cuda"
        and hasattr(torch, "_int_mm")
        and train_features.ndim == 2
        and test_features.ndim == 2
        and train_features.size(1) == test_features.size(1)
        and train_features.size(1) % 16 == 0
    )
    feature_dtype = torch.int8 if use_int8_matmul else compute_dtype
    train_labels_dev = train_labels.to(device=device, dtype=torch.long)
    num_classes = int(train_labels.max().item()) + 1
    predictions: list[torch.Tensor] = []

    for ts in range(0, test_features.size(0), test_chunk_size):
        te = min(ts + test_chunk_size, test_features.size(0))
        query = test_features[ts:te].to(device=device, dtype=feature_dtype)
        best_scores = torch.full((query.size(0), effective_k), -float("inf"), device=device)
        best_labels = torch.zeros((query.size(0), effective_k), device=device, dtype=torch.long)

        for bs in range(0, train_features.size(0), train_block_size):
            be = min(bs + train_block_size, train_features.size(0))
            bank = train_features[bs:be].to(device=device, dtype=feature_dtype)
            if use_int8_matmul:
                scores = torch._int_mm(query.contiguous(), bank.transpose(0, 1).contiguous()).to(torch.float32)
            else:
                scores = (query @ bank.T).to(torch.float32)
            cand_labels = train_labels_dev[bs:be].unsqueeze(0).expand(query.size(0), -1)
            merged_scores = torch.cat([best_scores, scores], dim=1)
            merged_labels = torch.cat([best_labels, cand_labels], dim=1)
            topk_scores, topk_idx = torch.topk(merged_scores, k=effective_k, dim=1, largest=True, sorted=True)
            best_scores = topk_scores
            best_labels = merged_labels.gather(1, topk_idx)

        predictions.append(majority_vote(best_labels, num_classes).cpu())
    return torch.cat(predictions, dim=0)


# ───────────────────────────── data ───────────────────────────────

def build_datasets(config: Config):
    dset = config.dataset.lower()
    if dset == "mnist":
        mean, std = (0.1307,), (0.3081,)
    elif dset == "svhn":
        mean, std = (0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)
    elif dset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    else:
        raise ValueError(dset)

    train_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    if dset == "mnist":
        train_ds = datasets.MNIST(root=config.data_root, train=True, transform=train_tf, download=True)
        train_eval = datasets.MNIST(root=config.data_root, train=True, transform=eval_tf, download=True)
        test_ds = datasets.MNIST(root=config.data_root, train=False, transform=eval_tf, download=True)
        in_ch, nc, sz = 1, 10, 28
    elif dset == "svhn":
        train_ds = datasets.SVHN(root=config.data_root, split="train", transform=train_tf, download=True)
        train_eval = datasets.SVHN(root=config.data_root, split="train", transform=eval_tf, download=True)
        test_ds = datasets.SVHN(root=config.data_root, split="test", transform=eval_tf, download=True)
        in_ch, nc, sz = 3, 10, 32
    elif dset == "cifar10":
        train_ds = datasets.CIFAR10(root=config.data_root, train=True, transform=train_tf, download=True)
        train_eval = datasets.CIFAR10(root=config.data_root, train=True, transform=eval_tf, download=True)
        test_ds = datasets.CIFAR10(root=config.data_root, train=False, transform=eval_tf, download=True)
        in_ch, nc, sz = 3, 10, 32
    else:
        raise ValueError(dset)
    return train_ds, train_eval, test_ds, in_ch, nc, sz


def build_loader(ds, batch_size, shuffle, num_workers):
    kw = dict(
        dataset=ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    if num_workers > 0:
        kw["prefetch_factor"] = 2
    return DataLoader(**kw)


# ───────────────────────────── model ──────────────────────────────

class HammingBreakerFFNN(nn.Module):
    """
    FFNN with:
      - Standard classification head on full hidden representation
      - Magnitude-only bypass head on |h_last|
      - Access to last-layer pre-activations for anti-contrastive loss
    """

    def __init__(self, input_dim: int, hidden_dim: int, depth: int,
                 activation: str, num_classes: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.activation = activation.lower()
        self.num_classes = num_classes

        layers = []
        dim = input_dim
        for _ in range(depth):
            layer = nn.Linear(dim, hidden_dim)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            layers.append(layer)
            dim = hidden_dim
        self.hidden_layers = nn.ModuleList(layers)

        # Main classification head (operates on h_last = activation(z_last))
        self.output_head = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_normal_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

        # Magnitude-only bypass head (operates on |h_last|)
        self.mag_head = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_normal_(self.mag_head.weight)
        nn.init.zeros_(self.mag_head.bias)

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            return F.silu(x)
        if self.activation == "relu":
            return F.relu(x)
        if self.activation == "gelu":
            return F.gelu(x)
        if self.activation == "tanh":
            return torch.tanh(x)
        raise ValueError(self.activation)

    def forward(self, x: torch.Tensor, *, return_extras: bool = False):
        h = x.view(x.size(0), -1)
        last_pre = None
        last_h = None
        for layer in self.hidden_layers:
            pre = layer(h)
            h = self._activate(pre)
            last_pre = pre
            last_h = h

        logits = self.output_head(h)

        if return_extras:
            # Magnitude features: |h| — gradient flows through |·|
            mag_logits = self.mag_head(last_h.abs())
            return logits, mag_logits, last_pre
        return logits


# ──────────────── anti-contrastive sign repulsion loss ────────────

def anti_contrastive_sign_loss(
    pre_activations: torch.Tensor,   # (B, D) — last-layer pre-activations
    labels: torch.Tensor,             # (B,)
    num_classes: int,
    tau: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (within_class_repulsion, between_class_attraction).

    Within-class repulsion: minimise ||centroid_c||² for each class c.
    This = minimising mean pairwise cosine similarity of same-class soft-signs
         = maximising mean pairwise Hamming distance of hard sign codes.

    Between-class attraction: minimise ||centroid_c - centroid_c'||² for c≠c'.
    This pulls different-class sign distributions together, so k-NN can't
    distinguish classes even by global structure.
    """
    # Soft sign codes: smooth approximation of sign(z)
    soft_signs = torch.tanh(pre_activations / tau)
    # L2-normalise so cosine similarity = dot product
    soft_signs = F.normalize(soft_signs, p=2, dim=1)

    centroids = []
    within_loss = pre_activations.new_zeros(())
    count_within = 0

    for c in range(num_classes):
        mask = labels == c
        n_c = mask.sum()
        if n_c < 2:
            continue
        centroid = soft_signs[mask].mean(dim=0)      # (D,)
        centroids.append(centroid)
        # ||centroid||² = mean pairwise cosine similarity within class
        within_loss = within_loss + (centroid * centroid).sum()
        count_within += 1

    within_loss = within_loss / max(count_within, 1)

    # Between-class attraction: pull centroids together
    between_loss = pre_activations.new_zeros(())
    if len(centroids) >= 2:
        centroid_stack = torch.stack(centroids, dim=0)   # (C_active, D)
        global_centroid = centroid_stack.mean(dim=0)      # (D,)
        # Variance of centroids: we want this to be small
        diffs = centroid_stack - global_centroid.unsqueeze(0)
        between_loss = (diffs * diffs).sum(dim=1).mean()

    return within_loss, between_loss


# ──────────────────── pre-activation margin stats ─────────────────

@torch.no_grad()
def compute_sign_margin_stats(pre_activations: torch.Tensor) -> dict[str, float]:
    """Track how close pre-activations are to zero (sign boundary)."""
    margins = pre_activations.abs()
    return {
        "mean_margin": float(margins.mean().item()),
        "median_margin": float(margins.median().item()),
        "frac_below_0.01": float((margins < 0.01).float().mean().item()),
        "frac_below_0.1": float((margins < 0.1).float().mean().item()),
    }


# ───────────────────────── training loop ──────────────────────────

def warmup_scale(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return 1.0
    return min(max((epoch - 1) / max(warmup_epochs, 1), 0.0), 1.0)


@torch.no_grad()
def evaluate(model: HammingBreakerFFNN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x, return_extras=False)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_mag_head(model: HammingBreakerFFNN, loader: DataLoader, device: torch.device) -> float:
    """Evaluate magnitude-only head accuracy."""
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, mag_logits, _ = model(x, return_extras=True)
        correct += (mag_logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / max(total, 1)


@torch.no_grad()
def collect_signs_and_labels(
    model: HammingBreakerFFNN, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect last-layer sign codes and labels for k-NN evaluation."""
    model.eval()
    feats, labs = [], []
    for x, y in loader:
        x = x.to(device)
        _, _, pre = model(x, return_extras=True)
        feats.append(sign_minus(pre).float().cpu())
        labs.append(y.long().cpu())
    return torch.cat(feats), torch.cat(labs)


@torch.no_grad()
def collect_network_preds(
    model: HammingBreakerFFNN, loader: DataLoader, device: torch.device
) -> torch.Tensor:
    model.eval()
    preds = []
    for x, _ in loader:
        x = x.to(device)
        logits = model(x, return_extras=False)
        preds.append(logits.argmax(1).cpu())
    return torch.cat(preds)


def train_model(
    model: HammingBreakerFFNN,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    config: Config,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)
    use_amp = (not config.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history = []
    last_train_acc = last_test_acc = last_mag_test_acc = 0.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        rep_scale = config.lambda_repulsion * warmup_scale(epoch, config.repulsion_warmup_epochs)
        att_scale = config.lambda_attract * warmup_scale(epoch, config.repulsion_warmup_epochs)
        mag_scale = config.lambda_mag * warmup_scale(epoch, config.mag_warmup_epochs)

        running = {k: 0.0 for k in ["loss", "main", "mag", "within", "between"]}
        running_count = 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, mag_logits, last_pre = model(x, return_extras=True)

                main_loss = F.cross_entropy(logits, y)
                mag_loss = F.cross_entropy(mag_logits, y)
                within_loss, between_loss = anti_contrastive_sign_loss(
                    last_pre, y, model.num_classes, config.repulsion_tau
                )

                loss = (
                    main_loss
                    + mag_scale * mag_loss
                    + rep_scale * within_loss
                    - att_scale * between_loss  # negative: minimise centroid variance
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = y.size(0)
            running["loss"] += loss.item() * bs
            running["main"] += main_loss.item() * bs
            running["mag"] += mag_loss.item() * bs
            running["within"] += within_loss.item() * bs
            running["between"] += between_loss.item() * bs
            running_count += bs

        scheduler.step()

        # Eval every 5 epochs + first + last
        do_eval = (epoch % 5 == 0) or (epoch == 1) or (epoch == config.epochs)
        if do_eval:
            last_train_acc = evaluate(model, train_eval_loader, device)
            last_test_acc = evaluate(model, test_loader, device)
            last_mag_test_acc = evaluate_mag_head(model, test_loader, device)

        rec = {
            "epoch": epoch,
            "loss": running["loss"] / running_count,
            "main_loss": running["main"] / running_count,
            "mag_loss": running["mag"] / running_count,
            "within_loss": running["within"] / running_count,
            "between_loss": running["between"] / running_count,
            "rep_scale": rep_scale,
            "mag_scale": mag_scale,
            "train_acc": last_train_acc,
            "test_acc": last_test_acc,
            "mag_test_acc": last_mag_test_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(rec)
        print(
            f"ep {epoch:03d}  "
            f"main={rec['main_loss']:.4f}  "
            f"within={rec['within_loss']:.4f}  "
            f"between={rec['between_loss']:.4f}  "
            f"rep={rep_scale:.2f}  "
            f"test_err={1-last_test_acc:.4f}  "
            f"mag_test={last_mag_test_acc:.4f}",
            flush=True,
        )

    return {
        "train_acc": last_train_acc,
        "test_acc": last_test_acc,
        "mag_test_acc": last_mag_test_acc,
    }, history


# ───────────────────── fold bound evaluation ──────────────────────

def create_fold_indices(n: int, num_folds: int) -> list[list[int]]:
    folds: list[list[int]] = [[] for _ in range(num_folds)]
    for i in range(n):
        folds[i % num_folds].append(i)
    return folds


def run_fold_bound(config: Config, device: torch.device) -> dict[str, Any]:
    start = time.time()
    seed_everything(config.seed)

    train_ds, train_eval, test_ds, in_ch, nc, sz = build_datasets(config)
    input_dim = in_ch * sz * sz
    n = len(train_eval)
    folds = create_fold_indices(n, NUM_FOLDS)
    test_loader = build_loader(test_ds, config.eval_batch_size, False, config.num_workers)

    fold_times = []
    crossfit_bounds = {f"knn_{k}": {"per_fold": []} for k in KNN_K_VALUES}

    for fold_id, fold_idx in enumerate(folds):
        fold_start = time.time()
        fold_set = set(fold_idx)
        comp_idx = [i for i in range(n) if i not in fold_set]

        comp_train_ds = Subset(train_ds, comp_idx)
        comp_eval_ds = Subset(train_eval, comp_idx)
        fold_eval_ds = Subset(train_eval, fold_idx)

        comp_train_loader = build_loader(comp_train_ds, config.batch_size, True, config.num_workers)
        comp_eval_loader = build_loader(comp_eval_ds, config.eval_batch_size, False, config.num_workers)
        fold_eval_loader = build_loader(fold_eval_ds, config.eval_batch_size, False, config.num_workers)

        seed_everything(config.seed + 1000 * fold_id)
        model = HammingBreakerFFNN(input_dim, config.hidden_dim, config.depth, config.activation, nc)

        print(f"\n{'='*60}\nFold {fold_id}: training on {len(comp_idx)} examples\n{'='*60}")
        metrics, history = train_model(model, comp_train_loader, comp_eval_loader, test_loader, device, config)

        # Collect sign codes
        comp_feats, comp_labels = collect_signs_and_labels(model, comp_eval_loader, device)
        fold_feats, fold_labels = collect_signs_and_labels(model, fold_eval_loader, device)
        test_feats, test_labels = collect_signs_and_labels(model, test_loader, device)
        fold_net_preds = collect_network_preds(model, fold_eval_loader, device)

        fold_size = fold_labels.numel()
        fold_net_error = float((fold_net_preds != fold_labels).float().mean().item())

        # Evaluate k-NN bounds
        union_log = math.log(len(KNN_K_VALUES) * NUM_FOLDS / DELTA)
        net_union_log = math.log(2 * len(KNN_K_VALUES) * NUM_FOLDS / DELTA)

        for knn_k in KNN_K_VALUES:
            fold_preds = knn_predict_sign(
                comp_feats, comp_labels, fold_feats, knn_k, device,
                config.knn_test_chunk_size, config.knn_train_block_size,
                config.use_fp16_distance,
            )
            fold_error = float((fold_preds != fold_labels).float().mean().item())

            test_preds = knn_predict_sign(
                comp_feats, comp_labels, test_feats, knn_k, device,
                config.knn_test_chunk_size, config.knn_train_block_size,
                config.use_fp16_distance,
            )
            test_knn_error = float((test_preds != test_labels).float().mean().item())

            disagree_count = int((fold_preds != fold_net_preds).sum().item())
            disagree_rate = disagree_count / max(fold_size, 1)

            kl_budget = (union_log + math.log(fold_size + 1)) / fold_size
            kl_bound = kl_inv_upper(fold_error, kl_budget)
            hoeffding_bound = min(1.0, fold_error + math.sqrt(union_log / (2 * fold_size)))

            net_kl_budget = (net_union_log + math.log(fold_size + 1)) / fold_size
            decoder_kl = kl_inv_upper(fold_error, net_kl_budget)
            disagree_kl = kl_inv_upper(disagree_rate, net_kl_budget)
            net_bound = min(1.0, decoder_kl + disagree_kl)

            crossfit_bounds[f"knn_{knn_k}"]["per_fold"].append({
                "fold": fold_id,
                "fold_size": fold_size,
                "fold_error": fold_error,
                "kl_bound": kl_bound,
                "hoeffding_bound": hoeffding_bound,
                "test_gate_knn_error": test_knn_error,
                "fold_network_error": fold_net_error,
                "fold_disagree_rate": disagree_rate,
                "fold_disagree_count": disagree_count,
                "network_kl_bound_perfold": net_bound,
                "complement_test_acc": metrics["test_acc"],
                "mag_test_acc": metrics["mag_test_acc"],
            })

            if knn_k == 5:
                print(
                    f"  Fold {fold_id} k={knn_k}: "
                    f"knn_err={fold_error:.4f} "
                    f"net_err={fold_net_error:.4f} "
                    f"disagree={disagree_rate:.4f} "
                    f"test_knn_err={test_knn_error:.4f} "
                    f"net_bound={net_bound:.4f}"
                )

        fold_times.append(time.time() - fold_start)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate
    best_kl = float("inf")
    best_net = float("inf")
    best_k = -1
    for knn_k in KNN_K_VALUES:
        key = f"knn_{knn_k}"
        pf = crossfit_bounds[key]["per_fold"]
        total = sum(f["fold_size"] for f in pf)
        w_kl = sum(f["fold_size"] / total * f["kl_bound"] for f in pf)
        w_hoeff = sum(f["fold_size"] / total * f["hoeffding_bound"] for f in pf)
        w_net = sum(f["fold_size"] / total * f["network_kl_bound_perfold"] for f in pf)
        m_knn = sum(f["test_gate_knn_error"] for f in pf) / len(pf)
        crossfit_bounds[key]["weighted_avg_kl_bound"] = w_kl
        crossfit_bounds[key]["weighted_avg_hoeffding_bound"] = w_hoeff
        crossfit_bounds[key]["weighted_avg_network_kl_bound"] = w_net
        crossfit_bounds[key]["mean_test_gate_knn_error"] = m_knn
        if w_kl < best_kl:
            best_kl = w_kl
            best_k = knn_k
        if w_net < best_net:
            best_net = w_net

    result = {
        "config": asdict(config),
        "crossfit_bounds": crossfit_bounds,
        "best_crossfit_kl_bound": best_kl,
        "best_crossfit_knn_k": best_k,
        "best_network_kl_bound": best_net,
        "per_fold_time_seconds": fold_times,
        "total_time_seconds": time.time() - start,
    }
    return result


# ───────────────────────────── main ───────────────────────────────

def main():
    config = Config(
        dataset="mnist",
        seed=0,
        hidden_dim=1024,
        depth=6,
        activation="silu",
        batch_size=512,          # smaller batch for better within-class pair diversity
        eval_batch_size=2048,
        epochs=80,
        lr=1e-3,
        min_lr=1e-5,
        weight_decay=1e-5,
        # ── Key hyperparameters ──
        lambda_repulsion=3.0,    # anti-contrastive strength
        repulsion_tau=2.0,       # soft-sign temperature
        repulsion_warmup_epochs=15,
        lambda_attract=1.0,      # between-class centroid attraction
        lambda_mag=2.0,          # magnitude head weight
        mag_warmup_epochs=5,
        # ─────────────────────────
        num_workers=4,
        device="cuda",
        no_amp=False,
        output_dir=str(Path(__file__).parent / "results" / "hamming_breaker"),
        run_name="ffnn_mnist_silu_hamming_breaker",
    )

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print(f"Device: {device}")
    print(f"λ_rep={config.lambda_repulsion}  λ_attract={config.lambda_attract}  "
          f"λ_mag={config.lambda_mag}  τ={config.repulsion_tau}")

    result = run_fold_bound(config, device)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{config.run_name}.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"\nSaved to {json_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for knn_k in KNN_K_VALUES:
        key = f"knn_{knn_k}"
        bounds = result["crossfit_bounds"][key]
        print(f"\nk={knn_k}:")
        print(f"  Gate k-NN test error:    {bounds['mean_test_gate_knn_error']:.4f}")
        print(f"  Decoder KL bound:        {bounds['weighted_avg_kl_bound']:.4f}")
        print(f"  Network KL bound:        {bounds['weighted_avg_network_kl_bound']:.4f}")
        # Print per-fold details
        for f in bounds["per_fold"]:
            print(f"    Fold {f['fold']}: knn_err={f['fold_error']:.4f} "
                  f"net_err={f['fold_network_error']:.4f} "
                  f"disagree={f['fold_disagree_rate']:.4f} "
                  f"mag_acc={f['mag_test_acc']:.4f}")


if __name__ == "__main__":
    main()
