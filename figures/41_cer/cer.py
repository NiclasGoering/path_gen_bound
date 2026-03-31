"""
Transfer Certification Without Training
========================================

Takes pretrained ImageNet models (ResNet-18, ResNet-50, Wide ResNet-50,
ViT-B/16, and a random-init control), forward-passes CIFAR-10 and
CIFAR-100 through them, extracts last-layer gate codes (sign of
pre-activation), and computes a formally valid generalization bound
using held-out concentration.

Key insight: because the representation was never trained on the target
data, ALL target data is independent of the representation. No cross-
fitting needed. Q3 = 0. The bound simplifies to:

  Pr[h(X) ≠ Y] ≤ kl_inv(R_hat, (log|K|/δ + log(n+1))/n)

where R_hat is the k-NN error on a held-out split.

This gives a formally valid generalization certificate for a classifier
on a task the model was NEVER trained on.

Usage:
  python transfer_certification.py --device cuda:0
"""

import argparse
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# Config
# =============================================================================
CFG = {
    "datasets": ["cifar10", "cifar100"],
    "K_set": [1, 3, 5, 7, 11, 15],
    "delta": 0.05,
    "train_frac": 0.8,  # fraction used as k-NN reference; rest for eval
    "seed": 42,
    "save_dir": "transfer_cert_out",
    "batch_size": 256,
    "num_workers": 4,
    "knn_batch_size_hamming": 512,
    "knn_batch_size_l2": 256,
    "autocast_dtype": "bf16",
    # Models to evaluate
    "models": [
        "random_resnet18",
        "resnet18",
        "resnet50",
        "wide_resnet50_2",
        "vit_b_16",
        # "convnext_tiny",  # uncomment if you want more
    ],
}

# Display names and colors
MODEL_META = {
    "random_resnet18":  {"name": "ResNet-18 (random)", "color": "#bdc3c7",
                         "marker": "x"},
    "resnet18":         {"name": "ResNet-18", "color": "#e74c3c",
                         "marker": "o"},
    "resnet50":         {"name": "ResNet-50", "color": "#3498db",
                         "marker": "s"},
    "wide_resnet50_2":  {"name": "WRN-50-2", "color": "#2ecc71",
                         "marker": "D"},
    "vit_b_16":         {"name": "ViT-B/16", "color": "#9b59b6",
                         "marker": "^"},
    "convnext_tiny":    {"name": "ConvNeXt-T", "color": "#e67e22",
                         "marker": "v"},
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
# Bound math
# =============================================================================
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


def compute_transfer_bound(R_hat, n_eval, K_size, delta):
    """
    Simple held-out bound (no cross-fitting needed):
      Pr[h(X) ≠ Y] ≤ kl_inv(R_hat, (log(|K|/δ) + log(n+1)) / n)

    This is valid because the representation is independent of the
    evaluation data (pretrained on a different dataset entirely).
    """
    c = (math.log(K_size / delta) + math.log(n_eval + 1)) / n_eval
    return kl_inv_plus(R_hat, c)


def compute_transfer_bound_with_disagreement(R_hat, D_hat, n_eval,
                                              K_size, delta):
    """
    Bound on the LINEAR PROBE (or original ImageNet classifier) error:
      Pr[f(X) ≠ Y] ≤ kl_inv(R_hat, c) + kl_inv(D_hat, c)
                       Q1                   Q2
    Q3 = 0 because representation is independent of target data.
    """
    c = (math.log(2 * K_size / delta) + math.log(n_eval + 1)) / n_eval
    q1 = kl_inv_plus(R_hat, c)
    q2 = kl_inv_plus(D_hat, c)
    return q1 + q2, q1, q2


# =============================================================================
# k-NN in Hamming space
# =============================================================================
def _majority_vote(knn_labels, num_classes):
    votes = torch.zeros(
        knn_labels.size(0), num_classes, device=knn_labels.device,
        dtype=torch.int32
    )
    votes.scatter_add_(
        1, knn_labels,
        torch.ones_like(knn_labels, dtype=torch.int32)
    )
    return votes.argmax(dim=1)


@torch.no_grad()
def knn_predict_hamming_torch(ref_feats, ref_labels, query_feats, k,
                              num_classes, batch_size):
    """
    k-NN in Hamming space for binary {0,1} features.
    Uses d_H(x,y) = ||x||_1 + ||y||_1 - 2 <x,y>.
    """
    n_q = query_feats.shape[0]
    preds = torch.empty(n_q, dtype=torch.long, device=query_feats.device)
    ref_feats_f = ref_feats.to(torch.float32)
    query_feats_f = query_feats.to(torch.float32)
    ref_ones = ref_feats_f.sum(dim=1)

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        q = query_feats_f[s:e]
        q_ones = query_feats_f[s:e].sum(dim=1, keepdim=True)
        overlap = q @ ref_feats_f.T
        dists = q_ones + ref_ones.unsqueeze(0) - 2.0 * overlap
        _, knn_idx = torch.topk(dists, k=k, dim=1, largest=False, sorted=False)
        knn_labels = ref_labels.index_select(0, knn_idx.reshape(-1)).view(e - s, k)
        preds[s:e] = _majority_vote(knn_labels, num_classes)
    return preds


@torch.no_grad()
def knn_predict_l2_torch(ref_feats, ref_labels, query_feats, k, num_classes,
                         batch_size):
    """k-NN using L2 distance on continuous features."""
    n_q = query_feats.shape[0]
    preds = torch.empty(n_q, dtype=torch.long, device=query_feats.device)
    ref_feats_f = ref_feats.to(torch.float32)
    query_feats_f = query_feats.to(torch.float32)
    ref_norm = (ref_feats_f ** 2).sum(dim=1)

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        q = query_feats_f[s:e]
        q_norm = (q ** 2).sum(dim=1, keepdim=True)
        dists = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats_f.T)
        _, knn_idx = torch.topk(dists, k=k, dim=1, largest=False, sorted=False)
        knn_labels = ref_labels.index_select(0, knn_idx.reshape(-1)).view(e - s, k)
        preds[s:e] = _majority_vote(knn_labels, num_classes)
    return preds


# =============================================================================
# Model loading with pre-activation hooks
# =============================================================================
class FeatureExtractor:
    """
    Extract features from pretrained torchvision models.
    Hooks the layer before the final classifier to get pre-activations.
    Returns both continuous features and binarised gate codes.
    """

    def __init__(self, model_name, device):
        self.device = device
        self.model_name = model_name
        self._feat = None
        self._hook = None

        if model_name == "random_resnet18":
            # Random init (no pretrained weights)
            self.model = models.resnet18(weights=None)
            self._hook_layer = "avgpool"
        elif model_name == "resnet18":
            self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self._hook_layer = "avgpool"
        elif model_name == "resnet50":
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self._hook_layer = "avgpool"
        elif model_name == "wide_resnet50_2":
            self.model = models.wide_resnet50_2(
                weights=models.Wide_ResNet50_2_Weights.DEFAULT
            )
            self._hook_layer = "avgpool"
        elif model_name == "vit_b_16":
            self.model = models.vit_b_16(
                weights=models.ViT_B_16_Weights.DEFAULT
            )
            self._hook_layer = "encoder"
        elif model_name == "convnext_tiny":
            self.model = models.convnext_tiny(
                weights=models.ConvNeXt_Tiny_Weights.DEFAULT
            )
            self._hook_layer = "avgpool"
        else:
            raise ValueError(f"Unknown model: {model_name}")

        self.model = self.model.to(device)
        self.model.eval()

    def _get_transform(self):
        """Get appropriate transform for each model."""
        if self.model_name == "vit_b_16":
            # ViT needs 224×224
            return transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
                ),
            ])
        else:
            # ResNets: resize to 224 for pretrained models
            return transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
                ),
            ])

    @torch.no_grad()
    def extract(self, dataloader):
        """
        Returns:
          gate_codes: (N, D) binary {0, 1} from PRE-activation signs
          continuous: (N, D) continuous post-activation pooled features
          preds_imagenet: (N,) predictions from ImageNet classifier head
          labels: (N,) true target-task labels
        """
        self.model.eval()
        pre_act_list = []
        post_act_list = []
        preds_list = []
        labels_list = []

        captured = {}

        if "resnet" in self.model_name or "wide_resnet" in self.model_name:
            last_block = self.model.layer4[-1]
            def hook_pre_relu(module, args):
                # Torchvision ResNet uses in-place ReLU. Clone here so the
                # captured pre-activation is not mutated into post-ReLU values.
                captured["pre_act"] = args[0].detach().clone()

            def hook_post(module, inp, out):
                captured["post_act"] = out.detach()

            pre_hook = last_block.relu.register_forward_pre_hook(hook_pre_relu)
            hook = self.model.avgpool.register_forward_hook(hook_post)

            for x, y in dataloader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                with autocast_context(self.device):
                    logits = self.model(x)

                if "pre_act" not in captured:
                    raise RuntimeError(
                        "Failed to capture ResNet pre-activation before final ReLU."
                    )
                pre = captured["pre_act"].mean(dim=(2, 3)).to(torch.float32)
                post = captured["post_act"].view(x.size(0), -1).to(torch.float32)
                pre_act_list.append(pre)
                post_act_list.append(post)
                preds_list.append(logits.argmax(dim=1))
                labels_list.append(y)
                captured.clear()

            pre_hook.remove()
            hook.remove()

        elif self.model_name == "vit_b_16":
            def hook_fn(module, inp, out):
                captured["feat"] = out[:, 0, :].detach()

            hook = self.model.encoder.ln.register_forward_hook(hook_fn)

            for x, y in dataloader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                with autocast_context(self.device):
                    logits = self.model(x)
                feat = captured["feat"].to(torch.float32)
                pre_act_list.append(feat)
                post_act_list.append(feat)
                preds_list.append(logits.argmax(dim=1))
                labels_list.append(y)

            hook.remove()

        elif self.model_name == "convnext_tiny":
            def hook_fn(module, inp, out):
                captured["feat"] = out.detach()

            hook = self.model.avgpool.register_forward_hook(hook_fn)

            for x, y in dataloader:
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                with autocast_context(self.device):
                    logits = self.model(x)
                feat = captured["feat"].view(x.size(0), -1).to(torch.float32)
                pre_act_list.append(feat)
                post_act_list.append(feat)
                preds_list.append(logits.argmax(dim=1))
                labels_list.append(y)

            hook.remove()

        pre_acts = torch.cat(pre_act_list, 0)
        continuous = torch.cat(post_act_list, 0)
        preds_imagenet = torch.cat(preds_list, 0)
        labels = torch.cat(labels_list, 0)

        gate_codes = (pre_acts > 0).to(torch.uint8)

        frac_positive = float(gate_codes.to(torch.float32).mean().item())
        unique_codes = int(torch.unique(gate_codes, dim=0).shape[0])
        print(
            f"    Gate code stats: {gate_codes.shape[1]}d, "
            f"frac_positive={frac_positive:.3f}, "
            f"unique_codes={unique_codes}/{len(gate_codes)}"
        )

        return gate_codes, continuous, preds_imagenet, labels


# =============================================================================
# Data
# =============================================================================
def get_dataset(name, transform):
    if name == "cifar10":
        ds = datasets.CIFAR10("./data", train=True, download=True,
                              transform=transform)
        test_ds = datasets.CIFAR10("./data", train=False, download=True,
                                    transform=transform)
        num_classes = 10
    elif name == "cifar100":
        ds = datasets.CIFAR100("./data", train=True, download=True,
                               transform=transform)
        test_ds = datasets.CIFAR100("./data", train=False, download=True,
                                     transform=transform)
        num_classes = 100
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return ds, test_ds, num_classes


# =============================================================================
# Main experiment
# =============================================================================
def run_experiment(device):
    if device.type == "cuda":
        configure_torch_for_gpu()

    save_dir = Path(CFG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for model_name in CFG["models"]:
        print(f"\n{'='*70}")
        print(f"  Model: {MODEL_META.get(model_name, {}).get('name', model_name)}")
        print(f"{'='*70}")

        extractor = FeatureExtractor(model_name, device)
        transform = extractor._get_transform()

        for ds_name in CFG["datasets"]:
            print(f"\n  Dataset: {ds_name}")

            train_ds, test_ds, num_classes = get_dataset(ds_name, transform)

            # Use the TRAINING set for k-NN reference + evaluation
            # Split into reference (80%) and evaluation (20%)
            n = len(train_ds)
            rng = np.random.RandomState(CFG["seed"])
            perm = rng.permutation(n)
            n_ref = int(n * CFG["train_frac"])
            ref_idx = perm[:n_ref]
            eval_idx = perm[n_ref:]
            n_eval = len(eval_idx)

            # Also use the official test set as an additional evaluation
            train_loader = DataLoader(
                train_ds,
                batch_size=CFG["batch_size"],
                shuffle=False,
                num_workers=CFG["num_workers"],
                pin_memory=(device.type == "cuda"),
                persistent_workers=(CFG["num_workers"] > 0),
            )
            test_loader = DataLoader(
                test_ds,
                batch_size=CFG["batch_size"],
                shuffle=False,
                num_workers=CFG["num_workers"],
                pin_memory=(device.type == "cuda"),
                persistent_workers=(CFG["num_workers"] > 0),
            )

            # Extract features on training set
            print("    Extracting training features ...")
            gate_codes, continuous, _, labels = extractor.extract(train_loader)
            D = gate_codes.shape[1]
            print(f"    Feature dim: {D}, N={n}")

            # Extract features on test set
            print("    Extracting test features ...")
            test_gate, test_cont, _, test_labels = extractor.extract(
                test_loader
            )

            # Reference and evaluation splits
            ref_idx_t = torch.as_tensor(ref_idx, device=device, dtype=torch.long)
            eval_idx_t = torch.as_tensor(eval_idx, device=device, dtype=torch.long)

            ref_gates = gate_codes.index_select(0, ref_idx_t)
            ref_labels = labels.index_select(0, ref_idx_t).to(torch.long)
            ref_cont = continuous.index_select(0, ref_idx_t)

            eval_gates = gate_codes.index_select(0, eval_idx_t)
            eval_labels = labels.index_select(0, eval_idx_t).to(torch.long)
            eval_cont = continuous.index_select(0, eval_idx_t)

            # ---- Compute bounds for various k ----
            best_bound_hamming = 1.0
            best_bound_l2 = 1.0
            best_knn_acc_hamming = 0.0
            best_knn_acc_l2 = 0.0
            best_k_hamming = -1
            best_k_l2 = -1
            best_R_hat_hamming = 1.0
            best_R_hat_l2 = 1.0

            for k in CFG["K_set"]:
                # Hamming k-NN
                knn_preds_h = knn_predict_hamming_torch(
                    ref_gates, ref_labels, eval_gates, k, num_classes,
                    CFG["knn_batch_size_hamming"]
                )
                R_hat_h = float((knn_preds_h != eval_labels).to(torch.float32).mean().item())
                bound_h = compute_transfer_bound(
                    R_hat_h, n_eval, len(CFG["K_set"]), CFG["delta"]
                )

                if bound_h < best_bound_hamming:
                    best_bound_hamming = bound_h
                    best_knn_acc_hamming = 1.0 - R_hat_h
                    best_k_hamming = k
                    best_R_hat_hamming = R_hat_h

                # L2 k-NN
                knn_preds_l2 = knn_predict_l2_torch(
                    ref_cont, ref_labels, eval_cont, k, num_classes,
                    CFG["knn_batch_size_l2"]
                )
                R_hat_l2 = float((knn_preds_l2 != eval_labels).to(torch.float32).mean().item())
                bound_l2 = compute_transfer_bound(
                    R_hat_l2, n_eval, len(CFG["K_set"]), CFG["delta"]
                )

                if bound_l2 < best_bound_l2:
                    best_bound_l2 = bound_l2
                    best_knn_acc_l2 = 1.0 - R_hat_l2
                    best_k_l2 = k
                    best_R_hat_l2 = R_hat_l2

                print(f"      k={k}: Hamming kNN_acc={1-R_hat_h:.4f} "
                      f"bound={bound_h:.4f} | "
                      f"L2 kNN_acc={1-R_hat_l2:.4f} bound={bound_l2:.4f}")

            # Also evaluate on official test set (not for bound, just for
            # reference — the bound is on the held-out training split)
            knn_test_h = knn_predict_hamming_torch(
                gate_codes, labels.to(torch.long), test_gate, best_k_hamming,
                num_classes, CFG["knn_batch_size_hamming"]
            )
            test_knn_acc_h = float(
                (knn_test_h == test_labels).to(torch.float32).mean().item()
            )

            knn_test_l2 = knn_predict_l2_torch(
                continuous, labels.to(torch.long), test_cont, best_k_l2,
                num_classes, CFG["knn_batch_size_l2"]
            )
            test_knn_acc_l2 = float(
                (knn_test_l2 == test_labels).to(torch.float32).mean().item()
            )

            # Intra-class Hamming distance (diagnostic)
            intra_hamming = 0.0
            intra_count = 0
            for c in range(min(num_classes, 20)):
                mask = labels == c
                gc = gate_codes[mask]
                if gc.shape[0] > 300:
                    sample_idx = torch.as_tensor(
                        rng.choice(gc.shape[0], 300, replace=False),
                        device=device, dtype=torch.long
                    )
                    gc = gc.index_select(0, sample_idx)
                gc = gc[:100].to(torch.float32)
                nc = gc.shape[0]
                if nc >= 2:
                    ones = gc.sum(dim=1)
                    dists = (
                        ones.unsqueeze(1) + ones.unsqueeze(0) - 2.0 * (gc @ gc.T)
                    )
                    tri = torch.triu_indices(nc, nc, offset=1, device=device)
                    intra_hamming += float(dists[tri[0], tri[1]].sum().item())
                    intra_count += int(tri.shape[1])
            avg_intra = float(intra_hamming / max(intra_count, 1))

            key = f"{model_name}_{ds_name}"
            all_results[key] = {
                "model": model_name,
                "model_display": MODEL_META.get(model_name, {}).get(
                    "name", model_name),
                "dataset": ds_name,
                "num_classes": num_classes,
                "feature_dim": D,
                "n_train": n,
                "n_ref": n_ref,
                "n_eval": n_eval,
                # Hamming
                "bound_hamming": float(min(best_bound_hamming, 1.0)),
                "knn_acc_hamming": float(best_knn_acc_hamming),
                "R_hat_hamming": float(best_R_hat_hamming),
                "best_k_hamming": best_k_hamming,
                "test_knn_acc_hamming": test_knn_acc_h,
                # L2
                "bound_l2": float(min(best_bound_l2, 1.0)),
                "knn_acc_l2": float(best_knn_acc_l2),
                "R_hat_l2": float(best_R_hat_l2),
                "best_k_l2": best_k_l2,
                "test_knn_acc_l2": test_knn_acc_l2,
                # Diagnostics
                "avg_intra_hamming": avg_intra,
                "avg_intra_hamming_frac": avg_intra / D,
            }

            print(f"\n    RESULTS [{key}]:")
            print(f"      Hamming: bound={best_bound_hamming:.4f}, "
                  f"kNN_acc={best_knn_acc_hamming:.4f}, "
                  f"test_kNN={test_knn_acc_h:.4f}, k*={best_k_hamming}")
            print(f"      L2:      bound={best_bound_l2:.4f}, "
                  f"kNN_acc={best_knn_acc_l2:.4f}, "
                  f"test_kNN={test_knn_acc_l2:.4f}, k*={best_k_l2}")

        del extractor
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # Save results
    with open(save_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {save_dir / 'results.json'}")

    return all_results


# =============================================================================
# Plotting
# =============================================================================
def plot_results(results=None):
    save_dir = Path(CFG["save_dir"])

    if results is None:
        with open(save_dir / "results.json") as f:
            results = json.load(f)

    # =========================================================================
    # Figure 1: Main bar chart — bound values per model, grouped by dataset
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ds_idx, ds_name in enumerate(CFG["datasets"]):
        ax = axes[ds_idx]
        ds_results = {k: v for k, v in results.items()
                      if v["dataset"] == ds_name}

        model_names = []
        bounds_h = []
        bounds_l2 = []
        knn_accs_h = []
        knn_accs_l2 = []
        colors = []

        for model_key in CFG["models"]:
            key = f"{model_key}_{ds_name}"
            if key not in ds_results:
                continue
            r = ds_results[key]
            model_names.append(r["model_display"])
            bounds_h.append(r["bound_hamming"])
            bounds_l2.append(r["bound_l2"])
            knn_accs_h.append(r["knn_acc_hamming"])
            knn_accs_l2.append(r["knn_acc_l2"])
            colors.append(MODEL_META.get(model_key, {}).get(
                "color", "#7f8c8d"))

        x = np.arange(len(model_names))
        w = 0.35

        bars_h = ax.bar(x - w/2, bounds_h, w, label="Bound (Hamming)",
                        color=colors, alpha=0.85, edgecolor="white",
                        linewidth=0.5)
        bars_l2 = ax.bar(x + w/2, bounds_l2, w, label="Bound (L2)",
                         color=colors, alpha=0.45, edgecolor="white",
                         linewidth=0.5, hatch="//")

        # Annotate with k-NN accuracy
        for i in range(len(model_names)):
            ax.text(x[i] - w/2, bounds_h[i] + 0.01,
                    f"{bounds_h[i]:.3f}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")
            ax.text(x[i] + w/2, bounds_l2[i] + 0.01,
                    f"{bounds_l2[i]:.3f}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Generalization bound" if ds_idx == 0 else "",
                       fontsize=12)
        ax.set_title(f"{ds_name.upper()}", fontsize=13, fontweight="bold")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.9, color="gray", ls=":", lw=0.8, alpha=0.5)
        ax.text(0.02, 0.92, "vacuous", fontsize=8, color="gray",
                transform=ax.get_yaxis_transform())
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(axis="y", alpha=0.2)

    plt.suptitle(
        "Transfer Certification: Generalization Bounds Without Training\n"
        "Pretrained ImageNet models certify CIFAR-10/100 with zero "
        "fine-tuning (Q3 = 0)",
        fontsize=13, fontweight="bold"
    )

    plt.tight_layout()
    fig.savefig(save_dir / "transfer_bounds.pdf",
                bbox_inches="tight", dpi=150)
    fig.savefig(save_dir / "transfer_bounds.png",
                bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'transfer_bounds.pdf'}")

    # =========================================================================
    # Figure 2: Bound vs k-NN accuracy scatter
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(7, 7))

    for key, r in results.items():
        model_key = r["model"]
        meta = MODEL_META.get(model_key, {"color": "#7f8c8d", "marker": "o"})
        ds = r["dataset"]

        # Hamming
        ax2.scatter(1 - r["knn_acc_hamming"], r["bound_hamming"],
                    c=meta["color"], marker=meta["marker"], s=80,
                    edgecolors="black", linewidth=0.5, zorder=3,
                    alpha=0.9)
        # L2 (smaller, open)
        ax2.scatter(1 - r["knn_acc_l2"], r["bound_l2"],
                    c="none", marker=meta["marker"], s=60,
                    edgecolors=meta["color"], linewidth=1.5, zorder=3,
                    alpha=0.9)

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.3, label="bound = error")
    ax2.set_xlabel("k-NN error on held-out split", fontsize=12)
    ax2.set_ylabel("Certified bound", fontsize=12)
    ax2.set_title("Bound vs. k-NN error\n"
                   "(filled = Hamming, open = L2)",
                   fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 1.05)
    ax2.set_ylim(0, 1.05)
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.2)

    # Legend
    from matplotlib.lines import Line2D
    legend_els = []
    for mk in CFG["models"]:
        meta = MODEL_META.get(mk, {"name": mk, "color": "#7f8c8d",
                                    "marker": "o"})
        legend_els.append(
            Line2D([0], [0], marker=meta["marker"], color="w",
                   markerfacecolor=meta["color"], markersize=8,
                   markeredgecolor="black", markeredgewidth=0.5,
                   label=meta["name"])
        )
    ax2.legend(handles=legend_els, fontsize=9, loc="upper left")

    plt.tight_layout()
    fig2.savefig(save_dir / "transfer_scatter.pdf",
                 bbox_inches="tight", dpi=150)
    fig2.savefig(save_dir / "transfer_scatter.png",
                 bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'transfer_scatter.pdf'}")

    # =========================================================================
    # Figure 3: Table as figure (for paper)
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.axis("off")

    # Build table data
    col_labels = ["Model", "Params", "Dataset",
                  "k-NN acc\n(Hamming)", "Bound\n(Hamming)",
                  "k-NN acc\n(L2)", "Bound\n(L2)"]

    param_counts = {
        "random_resnet18": "11.7M",
        "resnet18": "11.7M",
        "resnet50": "25.6M",
        "wide_resnet50_2": "68.9M",
        "vit_b_16": "86.6M",
        "convnext_tiny": "28.6M",
    }

    table_data = []
    cell_colors = []
    for model_key in CFG["models"]:
        for ds_name in CFG["datasets"]:
            key = f"{model_key}_{ds_name}"
            if key not in results:
                continue
            r = results[key]
            row = [
                r["model_display"],
                param_counts.get(model_key, "?"),
                ds_name.upper(),
                f"{r['knn_acc_hamming']:.1%}",
                f"{r['bound_hamming']:.3f}",
                f"{r['knn_acc_l2']:.1%}",
                f"{r['bound_l2']:.3f}",
            ]
            table_data.append(row)

            # Color: green if non-vacuous, red if vacuous
            bh = r["bound_hamming"]
            bl = r["bound_l2"]
            row_colors = ["white"] * 3
            row_colors.append("white")
            row_colors.append("#d5f5e3" if bh < 0.9 else "#fadbd8")
            row_colors.append("white")
            row_colors.append("#d5f5e3" if bl < 0.9 else "#fadbd8")
            cell_colors.append(row_colors)

    table = ax3.table(cellText=table_data,
                       colLabels=col_labels,
                       cellColours=cell_colors,
                       cellLoc="center",
                       loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2c3e50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    ax3.set_title(
        "Transfer Certification: Formal Generalization Bounds "
        "Without Target-Task Training\n"
        "(Q3 = 0 by construction — representation is independent "
        "of target data)",
        fontsize=11, fontweight="bold", pad=20,
    )

    plt.tight_layout()
    fig3.savefig(save_dir / "transfer_table.pdf",
                 bbox_inches="tight", dpi=150)
    fig3.savefig(save_dir / "transfer_table.png",
                 bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'transfer_table.pdf'}")

    # =========================================================================
    # Print summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    for key in sorted(results.keys()):
        r = results[key]
        print(f"  {r['model_display']:20s} {r['dataset']:10s}  "
              f"Hamming: acc={r['knn_acc_hamming']:.3f} "
              f"bound={r['bound_hamming']:.3f}  |  "
              f"L2: acc={r['knn_acc_l2']:.3f} "
              f"bound={r['bound_l2']:.3f}")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(CFG["save_dir"], exist_ok=True)

    if args.plot_only:
        plot_results()
    else:
        device = torch.device(args.device)
        results = run_experiment(device)
        plot_results(results)
