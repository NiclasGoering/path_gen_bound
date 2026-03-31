"""
Representation Phase Diagram for ResNet-18 on CIFAR-10
======================================================

Produces a 2D heatmap:
  x-axis = training epoch
  y-axis = network layer (input → conv1 → layer1 → ... → layer4 → avgpool)
  color  = cross-fit k-NN generalization bound (Eq. 5 from the paper)

The bound decomposes as:
  Bound = kl_inv(R_hat, c) + kl_inv(D_hat, c) + Delta_stab
        = Q1 (decoder error) + Q2 (decoder-network gap) + Q3 (stability)

Usage:
  # Phase 1: Train fold models and save checkpoints
  python phase_diagram.py --phase train --device cuda:0

  # Phase 2: Extract features and compute bounds
  python phase_diagram.py --phase extract --device cuda:0

  # Phase 3: Plot
  python phase_diagram.py --phase plot

  # Or run everything:
  python phase_diagram.py --phase all --device cuda:0
"""

import argparse
import os
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from pathlib import Path
from collections import OrderedDict
from scipy.spatial.distance import cdist
from scipy.special import rel_entr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# =============================================================================
# Config
# =============================================================================
CFG = {
    "dataset": "cifar10",
    "num_classes": 10,
    "J": 5,                      # number of cross-fit folds
    "K_set": [1, 3, 5, 7],       # k values to search over
    "delta": 0.05,               # confidence level
    "epochs": 200,
    "batch_size": 128,
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "lr_milestones": [60, 120, 160],
    "lr_gamma": 0.2,
    # Checkpoints: which epochs to evaluate (0 = random init)
    "checkpoint_epochs": [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50,
                          70, 100, 130, 160, 200],
    "save_dir": "phase_diagram_out",
    "seed": 42,
}

# Layers to extract from (name → hook point)
LAYER_NAMES = [
    "input",       # raw pixels (no hook, just flatten input)
    "conv1",       # after conv1 + bn1 + relu
    "layer1",      # after layer1
    "layer2",      # after layer2
    "layer3",      # after layer3
    "layer4",      # after layer4
    "avgpool",     # after adaptive avg pool (pre-fc)
]

# =============================================================================
# Bound math
# =============================================================================
def kl_bernoulli(q, p):
    """Binary KL divergence kl(q || p). Returns inf if not well-defined."""
    if q < 0 or q > 1 or p < 0 or p > 1:
        return float("inf")
    if q == 0:
        return -math.log(1 - p) if p < 1 else float("inf")
    if q == 1:
        return -math.log(p) if p > 0 else float("inf")
    if p == 0 or p == 1:
        return float("inf")
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def kl_inv_plus(q, c, tol=1e-8):
    """Upper inverse: sup{p in [q, 1] : kl(q || p) <= c}."""
    if c < 0:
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


def compute_bound(R_hat, D_hat, E_hat, n_j, K_size, J, delta):
    """
    Compute the full certificate (Eq. 5):
      Q1 = kl_inv(R_hat, c)
      Q2 = kl_inv(D_hat, c)
      Q3 = E_hat  (empirical diagnostic)
    where c = (log(2*|K|*J/delta) + log(n_j+1)) / n_j
    """
    c = (math.log(2 * K_size * J / delta) + math.log(n_j + 1)) / n_j
    q1 = kl_inv_plus(R_hat, c)
    q2 = kl_inv_plus(D_hat, c)
    q3 = E_hat
    return q1 + q2 + q3, q1, q2, q3


# =============================================================================
# ResNet-18 with hook points
# =============================================================================
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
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
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class FeatureExtractor:
    """
    Hook-based extractor that captures activations at each layer.
    For spatial activations: global average pool → sign (binary gate code).
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._features = {}
        self._hooks = []

    def _pool_and_sign(self, t):
        """Global avg pool spatial dims, then binarise."""
        if t.dim() == 4:  # (B, C, H, W)
            t = t.mean(dim=(2, 3))  # (B, C)
        return (t > 0).float()

    def _register(self):
        """Register forward hooks on conv1-output, layer1-4 outputs."""
        def hook_fn(name):
            def fn(module, input, output):
                self._features[name] = output.detach()
            return fn

        self._hooks.append(self.model.bn1.register_forward_hook(hook_fn("conv1")))
        self._hooks.append(self.model.layer1.register_forward_hook(hook_fn("layer1")))
        self._hooks.append(self.model.layer2.register_forward_hook(hook_fn("layer2")))
        self._hooks.append(self.model.layer3.register_forward_hook(hook_fn("layer3")))
        self._hooks.append(self.model.layer4.register_forward_hook(hook_fn("layer4")))
        self._hooks.append(self.model.avgpool.register_forward_hook(hook_fn("avgpool")))

    def _remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.no_grad()
    def extract_all(self, dataloader):
        """
        Returns:
          features: dict[layer_name] → np.array (N, D) of binarised features
          preds:    np.array (N,) of network predictions
          labels:   np.array (N,) of true labels
        """
        self.model.eval()
        self._register()

        all_features = {name: [] for name in LAYER_NAMES}
        all_preds = []
        all_labels = []
        all_inputs = []

        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            preds = logits.argmax(dim=1)

            # Input features: flatten raw pixels, binarise at 0
            # (meaningful as a "vacuous baseline" representation)
            all_inputs.append(x.view(x.size(0), -1).cpu())

            for name in LAYER_NAMES[1:]:  # skip "input"
                feat = self._features[name]
                all_features[name].append(self._pool_and_sign(feat).cpu())

            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

        self._remove()

        # Concat
        all_inputs = torch.cat(all_inputs, 0)
        # For "input" layer: binarise at the mean (crude, just a baseline)
        all_features["input"] = (all_inputs > all_inputs.mean()).float().numpy()

        for name in LAYER_NAMES[1:]:
            all_features[name] = torch.cat(all_features[name], 0).numpy()

        all_preds = torch.cat(all_preds, 0).numpy()
        all_labels = torch.cat(all_labels, 0).numpy()

        return all_features, all_preds, all_labels


# =============================================================================
# k-NN in Hamming space
# =============================================================================
def knn_predict(train_feat, train_labels, test_feat, k):
    """
    k-NN classification in Hamming space.
    Uses batched computation to manage memory.
    """
    n_test = test_feat.shape[0]
    predictions = np.zeros(n_test, dtype=np.int64)
    batch_size = 500

    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        # Hamming distance = number of disagreeing bits
        # For binary {0,1} features: hamming = sum(a != b)
        test_batch = test_feat[start:end]
        # Use XOR for speed on binary features
        dists = np.count_nonzero(
            test_batch[:, None, :] != train_feat[None, :, :], axis=2
        )  # (batch, n_train)

        # Get k nearest
        knn_idx = np.argpartition(dists, k, axis=1)[:, :k]  # (batch, k)
        knn_labels = train_labels[knn_idx]  # (batch, k)

        # Majority vote
        for i in range(end - start):
            counts = np.bincount(knn_labels[i], minlength=CFG["num_classes"])
            predictions[start + i] = counts.argmax()

    return predictions


# =============================================================================
# Data
# =============================================================================
def get_cifar10():
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_set = datasets.CIFAR10("./data", train=True, download=True, transform=transform_train)
    # For feature extraction we need deterministic (no augmentation)
    train_set_det = datasets.CIFAR10("./data", train=True, download=True, transform=transform_test)
    test_set = datasets.CIFAR10("./data", train=False, download=True, transform=transform_test)
    return train_set, train_set_det, test_set


def make_fold_indices(n, J, seed=42):
    """Deterministic J-fold partition of [n]."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, J)
    return folds  # list of J arrays


# =============================================================================
# Phase 1: Training
# =============================================================================
def train_fold_models(device):
    """Train J fold models + 1 full model, saving checkpoints."""
    save_dir = Path(CFG["save_dir"]) / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)

    train_set, _, _ = get_cifar10()
    n = len(train_set)
    folds = make_fold_indices(n, CFG["J"], seed=CFG["seed"])

    # Save fold indices
    np.savez(Path(CFG["save_dir"]) / "folds.npz",
             *[f for f in folds])

    # Models to train: J fold-complement models + 1 full model
    model_configs = []

    # Full model
    model_configs.append(("full", list(range(n))))

    # Fold complement models
    for j in range(CFG["J"]):
        complement = np.concatenate([folds[jj] for jj in range(CFG["J"]) if jj != j])
        model_configs.append((f"fold_{j}", complement.tolist()))

    for model_name, train_indices in model_configs:
        print(f"\n{'='*60}")
        print(f"Training model: {model_name} ({len(train_indices)} samples)")
        print(f"{'='*60}")

        ckpt_path = save_dir / f"{model_name}_epoch_{CFG['epochs']}.pt"
        if ckpt_path.exists():
            print(f"  Final checkpoint exists, skipping.")
            continue

        torch.manual_seed(CFG["seed"])
        model = ResNet18(num_classes=CFG["num_classes"]).to(device)
        optimizer = optim.SGD(model.parameters(), lr=CFG["lr"],
                              momentum=CFG["momentum"],
                              weight_decay=CFG["weight_decay"])
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=CFG["lr_milestones"], gamma=CFG["lr_gamma"]
        )
        criterion = nn.CrossEntropyLoss()

        subset = Subset(train_set, train_indices)
        loader = DataLoader(subset, batch_size=CFG["batch_size"],
                            shuffle=True, num_workers=2, pin_memory=True)

        # Save epoch-0 (random init)
        if 0 in CFG["checkpoint_epochs"]:
            torch.save(model.state_dict(), save_dir / f"{model_name}_epoch_0.pt")

        for epoch in range(1, CFG["epochs"] + 1):
            model.train()
            total_loss, correct, total = 0, 0, 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += x.size(0)
            scheduler.step()

            if epoch in CFG["checkpoint_epochs"]:
                torch.save(model.state_dict(),
                           save_dir / f"{model_name}_epoch_{epoch}.pt")
                print(f"  Epoch {epoch:3d}: loss={total_loss/total:.4f}, "
                      f"acc={correct/total:.4f}")

    print("\nTraining complete.")


# =============================================================================
# Phase 2: Feature extraction + bound computation
# =============================================================================
def compute_all_bounds(device):
    """
    For each (checkpoint_epoch, layer):
      - Load full model + J fold models
      - Extract features
      - Compute cross-fit k-NN bound (best over k in K_set)
    """
    save_dir = Path(CFG["save_dir"])
    ckpt_dir = save_dir / "checkpoints"

    _, train_set_det, test_set = get_cifar10()
    n = len(train_set_det)
    folds_data = np.load(save_dir / "folds.npz")
    folds = [folds_data[f"arr_{j}"] for j in range(CFG["J"])]

    train_loader = DataLoader(train_set_det, batch_size=256,
                              shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)

    results = {}  # (epoch, layer) → {bound, q1, q2, q3, test_err, train_err}

    for epoch in CFG["checkpoint_epochs"]:
        print(f"\n{'='*60}")
        print(f"Processing epoch {epoch}")
        print(f"{'='*60}")

        # --- Load full model ---
        full_path = ckpt_dir / f"full_epoch_{epoch}.pt"
        if not full_path.exists():
            print(f"  Skipping epoch {epoch}: no checkpoint")
            continue

        full_model = ResNet18(num_classes=CFG["num_classes"]).to(device)
        full_model.load_state_dict(torch.load(full_path, map_location=device))
        full_model.eval()

        # Extract full-model features + predictions on train set
        extractor = FeatureExtractor(full_model, device)
        full_feats, full_preds, full_labels = extractor.extract_all(train_loader)

        # Test error of full model
        _, test_preds, test_labels = extractor.extract_all(test_loader)
        test_err = (test_preds != test_labels).mean()
        train_err = (full_preds != full_labels).mean()
        print(f"  Full model: train_err={train_err:.4f}, test_err={test_err:.4f}")

        # --- Load fold models + compute bound per layer ---
        fold_models_feats = {}   # j → {features, preds}
        for j in range(CFG["J"]):
            fold_path = ckpt_dir / f"fold_{j}_epoch_{epoch}.pt"
            fold_model = ResNet18(num_classes=CFG["num_classes"]).to(device)
            fold_model.load_state_dict(torch.load(fold_path, map_location=device))
            fold_model.eval()

            ext_j = FeatureExtractor(fold_model, device)
            feats_j, preds_j, labels_j = ext_j.extract_all(train_loader)
            fold_models_feats[j] = {"features": feats_j, "preds": preds_j}
            del fold_model
            torch.cuda.empty_cache() if device.type == "cuda" else None

        for layer_name in LAYER_NAMES:
            # Cross-fit bound: for each fold j, evaluate on fold j points
            # using fold-j model's features and the complement as reference
            best_bound = float("inf")
            best_q1, best_q2, best_q3 = 0, 0, 0
            best_k = -1

            # Aggregate across folds (take the best single fold for each k)
            for k in CFG["K_set"]:
                fold_bounds = []

                for j in range(CFG["J"]):
                    fold_idx = folds[j]
                    comp_idx = np.concatenate(
                        [folds[jj] for jj in range(CFG["J"]) if jj != j]
                    )
                    n_j = len(fold_idx)

                    # Features from fold-j model
                    feats_j = fold_models_feats[j]["features"][layer_name]
                    preds_j = fold_models_feats[j]["preds"]

                    # Reference set: complement points through fold-j model
                    ref_feats = feats_j[comp_idx]
                    ref_labels = full_labels[comp_idx]

                    # Query set: fold-j points through fold-j model
                    query_feats = feats_j[fold_idx]
                    query_labels = full_labels[fold_idx]

                    # k-NN predictions
                    knn_preds = knn_predict(ref_feats, ref_labels, query_feats, k)

                    # R_hat: decoder error (Q1)
                    R_hat = (knn_preds != query_labels).mean()

                    # D_hat: decoder-network disagreement (Q2)
                    fold_net_preds = preds_j[fold_idx]
                    D_hat = (knn_preds != fold_net_preds).mean()

                    # E_hat: fold-full stability gap (Q3)
                    full_net_preds = full_preds[fold_idx]
                    E_hat = (fold_net_preds != full_net_preds).mean()

                    # Compute bound for this fold
                    b, q1, q2, q3 = compute_bound(
                        R_hat, D_hat, E_hat, n_j,
                        len(CFG["K_set"]), CFG["J"], CFG["delta"]
                    )
                    fold_bounds.append((b, q1, q2, q3))

                # Take the tightest (min) fold for this k
                min_idx = np.argmin([fb[0] for fb in fold_bounds])
                b_k, q1_k, q2_k, q3_k = fold_bounds[min_idx]

                if b_k < best_bound:
                    best_bound = b_k
                    best_q1, best_q2, best_q3 = q1_k, q2_k, q3_k
                    best_k = k

            # Clamp bound to [0, 1]
            best_bound = min(best_bound, 1.0)

            results[(epoch, layer_name)] = {
                "bound": best_bound,
                "q1": best_q1, "q2": best_q2, "q3": best_q3,
                "best_k": best_k,
                "test_err": float(test_err),
                "train_err": float(train_err),
            }
            print(f"  Layer {layer_name:8s}: bound={best_bound:.4f} "
                  f"(Q1={best_q1:.4f} Q2={best_q2:.4f} Q3={best_q3:.4f}) "
                  f"k*={best_k}")

        # Clean up
        del full_model, fold_models_feats
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # Save results
    # Convert tuple keys to strings for JSON
    json_results = {}
    for (ep, lay), v in results.items():
        json_results[f"{ep}_{lay}"] = v

    with open(save_dir / "bound_results.json", "w") as f:
        json.dump(json_results, f, indent=2)

    print(f"\nResults saved to {save_dir / 'bound_results.json'}")
    return results


# =============================================================================
# Phase 3: Plot
# =============================================================================
def plot_phase_diagram():
    save_dir = Path(CFG["save_dir"])

    with open(save_dir / "bound_results.json") as f:
        raw = json.load(f)

    # Parse back
    results = {}
    for key, v in raw.items():
        parts = key.split("_", 1)
        epoch = int(parts[0])
        layer = parts[1]
        results[(epoch, layer)] = v

    epochs = sorted(set(ep for ep, _ in results.keys()))
    layers = LAYER_NAMES

    # Build matrices
    bound_matrix = np.full((len(layers), len(epochs)), np.nan)
    q1_matrix = np.full_like(bound_matrix, np.nan)
    q2_matrix = np.full_like(bound_matrix, np.nan)
    q3_matrix = np.full_like(bound_matrix, np.nan)
    test_errs = []

    for i, layer in enumerate(layers):
        for j_ep, epoch in enumerate(epochs):
            if (epoch, layer) in results:
                r = results[(epoch, layer)]
                bound_matrix[i, j_ep] = r["bound"]
                q1_matrix[i, j_ep] = r["q1"]
                q2_matrix[i, j_ep] = r["q2"]
                q3_matrix[i, j_ep] = r["q3"]

    for epoch in epochs:
        # Get test error from any layer (same for all layers at a given epoch)
        for layer in layers:
            if (epoch, layer) in results:
                test_errs.append(results[(epoch, layer)]["test_err"])
                break
        else:
            test_errs.append(np.nan)

    # =========================================================================
    # Figure: Main heatmap + test error curve
    # =========================================================================
    fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                              gridspec_kw={"height_ratios": [4, 1.2]},
                              sharex=True)

    # --- Heatmap ---
    ax = axes[0]

    # Custom colormap: tight (blue) → vacuous (red)
    # Using a diverging scheme centered around the transition
    cmap = plt.cm.RdYlBu_r  # red=vacuous, blue=tight

    # Set vmin/vmax: bounds are in [0, 1], vacuous = 1
    vmin = 0.0
    vmax = 1.0

    im = ax.imshow(
        bound_matrix,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=vmin, vmax=vmax,
        interpolation="nearest",
    )

    # Axis labels
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([l.replace("layer", "L") for l in layers], fontsize=11)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([str(e) for e in epochs], fontsize=9, rotation=45)
    ax.set_ylabel("Representation layer", fontsize=12)
    ax.set_title(
        "Representation Phase Diagram: ResNet-18 / CIFAR-10\n"
        "Cross-fit $k$-NN generalization bound by layer and training epoch",
        fontsize=13, fontweight="bold"
    )

    # Annotate cells with bound values
    for i in range(len(layers)):
        for j_ep in range(len(epochs)):
            val = bound_matrix[i, j_ep]
            if not np.isnan(val):
                color = "white" if val > 0.65 or val < 0.15 else "black"
                ax.text(j_ep, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Bound on $\\Pr[\\hat{f}(X) \\neq Y]$", fontsize=11)

    # --- Test error curve ---
    ax2 = axes[1]
    ax2.plot(range(len(epochs)), test_errs, "o-", color="#2c3e50",
             linewidth=2, markersize=5, label="Test error")
    ax2.set_ylabel("Test error", fontsize=11)
    ax2.set_xlabel("Training epoch", fontsize=12)
    ax2.set_ylim(0, max(0.95, max(test_errs) * 1.1))
    ax2.legend(fontsize=10, loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_dir / "phase_diagram.pdf", bbox_inches="tight", dpi=150)
    fig.savefig(save_dir / "phase_diagram.png", bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'phase_diagram.pdf'}")

    # =========================================================================
    # Figure 2: Q1/Q2/Q3 decomposition for last layer across epochs
    # =========================================================================
    fig2, ax3 = plt.subplots(figsize=(8, 4))

    last_layer = "avgpool"
    q1_vals = [q1_matrix[layers.index(last_layer), j] for j in range(len(epochs))]
    q2_vals = [q2_matrix[layers.index(last_layer), j] for j in range(len(epochs))]
    q3_vals = [q3_matrix[layers.index(last_layer), j] for j in range(len(epochs))]
    total = [bound_matrix[layers.index(last_layer), j] for j in range(len(epochs))]

    ax3.fill_between(range(len(epochs)), 0, q1_vals,
                     alpha=0.4, color="#3498db", label="Q1 (decoder error)")
    ax3.fill_between(range(len(epochs)), q1_vals,
                     [a+b for a,b in zip(q1_vals, q2_vals)],
                     alpha=0.4, color="#e74c3c", label="Q2 (decoder–network gap)")
    ax3.fill_between(range(len(epochs)),
                     [a+b for a,b in zip(q1_vals, q2_vals)],
                     [a+b+c for a,b,c in zip(q1_vals, q2_vals, q3_vals)],
                     alpha=0.4, color="#2ecc71", label="Q3 (stability)")
    ax3.plot(range(len(epochs)), test_errs, "k--", linewidth=2,
             label="Test error", zorder=5)
    ax3.plot(range(len(epochs)), total, "o-", color="#2c3e50",
             linewidth=2, markersize=4, label="Total bound", zorder=5)

    ax3.set_xticks(range(len(epochs)))
    ax3.set_xticklabels([str(e) for e in epochs], fontsize=9, rotation=45)
    ax3.set_xlabel("Training epoch", fontsize=12)
    ax3.set_ylabel("Error / Bound", fontsize=12)
    ax3.set_title("Bound decomposition (avgpool layer): Q1 + Q2 + Q3",
                  fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9, loc="upper right")
    ax3.set_ylim(0, 1.05)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig(save_dir / "bound_decomposition.pdf", bbox_inches="tight", dpi=150)
    fig2.savefig(save_dir / "bound_decomposition.png", bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'bound_decomposition.pdf'}")

    # =========================================================================
    # Figure 3: Bound vs test error scatter (all layers, all epochs)
    # =========================================================================
    fig3, ax4 = plt.subplots(figsize=(6, 6))

    layer_colors = plt.cm.viridis(np.linspace(0, 1, len(layers)))

    for i, layer in enumerate(layers):
        bounds = []
        errs = []
        for j_ep, epoch in enumerate(epochs):
            if (epoch, layer) in results:
                r = results[(epoch, layer)]
                bounds.append(r["bound"])
                errs.append(r["test_err"])
        ax4.scatter(errs, bounds, c=[layer_colors[i]]*len(errs),
                    label=layer, s=30, alpha=0.8, edgecolors="white", linewidth=0.5)

    ax4.plot([0, 1], [0, 1], "k--", alpha=0.3, label="bound = error")
    ax4.set_xlabel("Test error", fontsize=12)
    ax4.set_ylabel("Bound", fontsize=12)
    ax4.set_title("Bound vs. test error (all layers × epochs)", fontsize=12)
    ax4.legend(fontsize=9, loc="upper left")
    ax4.set_xlim(0, 1.05)
    ax4.set_ylim(0, 1.05)
    ax4.set_aspect("equal")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    fig3.savefig(save_dir / "bound_vs_testerr.pdf", bbox_inches="tight", dpi=150)
    fig3.savefig(save_dir / "bound_vs_testerr.png", bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'bound_vs_testerr.pdf'}")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["train", "extract", "plot", "all"],
                        default="all")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available()
                        else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(CFG["save_dir"], exist_ok=True)

    if args.phase in ("train", "all"):
        train_fold_models(device)

    if args.phase in ("extract", "all"):
        compute_all_bounds(device)

    if args.phase in ("plot", "all"):
        plot_phase_diagram()