"""
Label Corruption Sweep — The Diagnostic Experiment
===================================================

Trains ResNet-18 on CIFAR-10 with label corruption fractions
{0%, 20%, 40%, 60%, 80%, 100%}. For each corruption level, at each
checkpoint epoch, computes the cross-fit k-NN generalization bound
decomposed into Q1 (decoder error), Q2 (decoder–network gap),
Q3 (stability gap).

Produces two figures:
  Panel A: x = corruption fraction, stacked Q1+Q2+Q3 at final epoch
  Panel B: x = training epoch, stacked Q1+Q2+Q3 at 0% corruption

All raw numbers saved to JSON for re-plotting.

Usage:
  # Full pipeline
  python label_corruption.py --phase all --device cuda:0

  # Separate phases
  python label_corruption.py --phase train   --device cuda:0
  python label_corruption.py --phase extract --device cuda:0
  python label_corruption.py --phase plot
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
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =============================================================================
# Config
# =============================================================================
CFG = {
    "dataset": "cifar10",
    "num_classes": 10,
    "corruption_fracs": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "J": 5,                     # cross-fit folds
    "K_set": [1, 3, 5, 7],     # k-NN k values to search
    "delta": 0.05,              # confidence parameter
    "epochs": 200,
    "batch_size": 128,
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "lr_milestones": [60, 120, 160],
    "lr_gamma": 0.2,
    "checkpoint_epochs": [0, 1, 2, 5, 10, 20, 35, 50, 75, 100, 140, 200],
    "seed": 42,
    "save_dir": "corruption_sweep_out",
    # Which layer to use for the main bound (last representation layer)
    "bound_layer": "avgpool",
}


# =============================================================================
# ResNet-18 (standard CIFAR variant: 3×3 stem, no maxpool)
# =============================================================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes * self.expansion, 1,
                    stride=stride, bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return torch.relu(out)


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
        return self.fc(out)


# =============================================================================
# Feature extraction (avgpool gate code)
# =============================================================================
class AvgpoolExtractor:
    """Extract binarised avgpool features + network predictions."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._feat = None
        self._hook = None

    def _register(self):
        def hook_fn(module, inp, out):
            self._feat = out.detach()
        self._hook = self.model.avgpool.register_forward_hook(hook_fn)

    def _remove(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    @torch.no_grad()
    def extract(self, dataloader):
        """Returns (features [N,512] binary, preds [N], labels [N])."""
        self.model.eval()
        self._register()
        feats, preds, labels = [], [], []
        for x, y in dataloader:
            x = x.to(self.device)
            logits = self.model(x)
            pred = logits.argmax(dim=1)
            # avgpool output is (B, 512, 1, 1) — squeeze spatial, binarise
            f = self._feat.view(self._feat.size(0), -1)
            feats.append((f > 0).float().cpu())
            preds.append(pred.cpu())
            labels.append(y)
        self._remove()
        return (
            torch.cat(feats, 0).numpy(),
            torch.cat(preds, 0).numpy(),
            torch.cat(labels, 0).numpy(),
        )


# =============================================================================
# k-NN in Hamming space
# =============================================================================
def knn_predict(ref_feats, ref_labels, query_feats, k, num_classes=10):
    """Batched k-NN via Hamming (XOR count)."""
    n_q = query_feats.shape[0]
    preds = np.empty(n_q, dtype=np.int64)
    bs = 500
    for s in range(0, n_q, bs):
        e = min(s + bs, n_q)
        # Hamming distance via XOR
        dists = np.count_nonzero(
            query_feats[s:e, None, :] != ref_feats[None, :, :], axis=2
        )
        knn_idx = np.argpartition(dists, k, axis=1)[:, :k]
        knn_labels = ref_labels[knn_idx]
        for i in range(e - s):
            counts = np.bincount(knn_labels[i], minlength=num_classes)
            preds[s + i] = counts.argmax()
    return preds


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
    """sup{p in [q,1]: kl(q||p) <= c}"""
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


def compute_bound(R_hat, D_hat, E_hat, n_j, K_size, J, delta):
    c = (math.log(2 * K_size * J / delta) + math.log(n_j + 1)) / n_j
    q1 = kl_inv_plus(R_hat, c)
    q2 = kl_inv_plus(D_hat, c)
    q3 = E_hat
    return min(q1 + q2 + q3, 1.0), q1, q2, q3


# =============================================================================
# Data with label corruption
# =============================================================================
def get_cifar10_corrupted(corruption_frac, seed=42):
    """
    Returns:
      train_set_aug   : with augmentation (for training)
      train_set_det   : deterministic transforms (for feature extraction)
      test_set        : test set (always clean labels)
      corrupted_mask  : bool array, True where label was corrupted
    """
    norm = transforms.Normalize(
        (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    )
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    tf_test = transforms.Compose([transforms.ToTensor(), norm])

    train_aug = datasets.CIFAR10(
        "./data", train=True, download=True, transform=tf_train
    )
    train_det = datasets.CIFAR10(
        "./data", train=True, download=True, transform=tf_test
    )
    test_set = datasets.CIFAR10(
        "./data", train=False, download=True, transform=tf_test
    )

    n = len(train_aug)
    rng = np.random.RandomState(seed)
    corrupted_mask = np.zeros(n, dtype=bool)

    if corruption_frac > 0:
        n_corrupt = int(n * corruption_frac)
        corrupt_idx = rng.choice(n, n_corrupt, replace=False)
        corrupted_mask[corrupt_idx] = True

        original_labels = np.array(train_aug.targets)
        new_labels = original_labels.copy()
        for i in corrupt_idx:
            # Assign a random wrong label
            wrong = rng.randint(0, CFG["num_classes"] - 1)
            if wrong >= original_labels[i]:
                wrong += 1
            new_labels[i] = wrong

        train_aug.targets = new_labels.tolist()
        train_det.targets = new_labels.tolist()

    return train_aug, train_det, test_set, corrupted_mask


# =============================================================================
# Fold utilities
# =============================================================================
def make_folds(n, J, seed=42):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    return np.array_split(perm, J)


# =============================================================================
# Phase 1: Training
# =============================================================================
def train_all(device):
    save_dir = Path(CFG["save_dir"])
    ckpt_dir = save_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for cf in CFG["corruption_fracs"]:
        cf_str = f"cf{cf:.2f}"
        print(f"\n{'='*70}")
        print(f"  Corruption fraction: {cf:.0%}")
        print(f"{'='*70}")

        train_aug, train_det, _, corrupted_mask = get_cifar10_corrupted(
            cf, seed=CFG["seed"]
        )
        n = len(train_aug)
        folds = make_folds(n, CFG["J"], seed=CFG["seed"])

        # Save fold indices and corruption mask once
        meta_path = save_dir / f"{cf_str}_meta.npz"
        if not meta_path.exists():
            np.savez(meta_path, corrupted_mask=corrupted_mask,
                     *[f for f in folds])

        # Save corrupted labels
        labels_path = save_dir / f"{cf_str}_labels.npy"
        if not labels_path.exists():
            np.save(labels_path, np.array(train_aug.targets))

        # Build model list: full + J folds
        configs = [("full", list(range(n)))]
        for j in range(CFG["J"]):
            comp = np.concatenate([folds[jj] for jj in range(CFG["J"]) if jj != j])
            configs.append((f"fold_{j}", comp.tolist()))

        for model_name, indices in configs:
            tag = f"{cf_str}_{model_name}"
            final_ckpt = ckpt_dir / f"{tag}_ep{CFG['epochs']}.pt"
            if final_ckpt.exists():
                print(f"  [{tag}] already trained, skip.")
                continue

            print(f"  Training {tag}  ({len(indices)} samples) ...")

            torch.manual_seed(CFG["seed"])
            np.random.seed(CFG["seed"])

            model = ResNet18(num_classes=CFG["num_classes"]).to(device)
            optimizer = optim.SGD(
                model.parameters(), lr=CFG["lr"],
                momentum=CFG["momentum"], weight_decay=CFG["weight_decay"],
            )
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=CFG["lr_milestones"],
                gamma=CFG["lr_gamma"],
            )
            criterion = nn.CrossEntropyLoss()

            subset = Subset(train_aug, indices)
            loader = DataLoader(
                subset, batch_size=CFG["batch_size"], shuffle=True,
                num_workers=2, pin_memory=True,
            )

            # Epoch 0 checkpoint (random init)
            if 0 in CFG["checkpoint_epochs"]:
                torch.save(model.state_dict(), ckpt_dir / f"{tag}_ep0.pt")

            for epoch in range(1, CFG["epochs"] + 1):
                model.train()
                loss_sum, correct, total = 0.0, 0, 0
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    out = model(x)
                    loss = criterion(out, y)
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item() * x.size(0)
                    correct += (out.argmax(1) == y).sum().item()
                    total += x.size(0)
                scheduler.step()

                if epoch in CFG["checkpoint_epochs"]:
                    torch.save(
                        model.state_dict(),
                        ckpt_dir / f"{tag}_ep{epoch}.pt",
                    )
                    if epoch % 50 == 0 or epoch == CFG["epochs"]:
                        print(
                            f"    ep {epoch:3d}: loss={loss_sum/total:.4f} "
                            f"train_acc={correct/total:.4f}"
                        )

            del model, optimizer, scheduler
            torch.cuda.empty_cache() if device.type == "cuda" else None

    print("\nAll training complete.")


# =============================================================================
# Phase 2: Extract features + compute bounds
# =============================================================================
def extract_all(device):
    save_dir = Path(CFG["save_dir"])
    ckpt_dir = save_dir / "checkpoints"

    all_results = {}  # key: f"{cf}_{epoch}" → dict with Q1,Q2,Q3,bound,...

    for cf in CFG["corruption_fracs"]:
        cf_str = f"cf{cf:.2f}"
        print(f"\n{'='*70}")
        print(f"  Extracting: corruption = {cf:.0%}")
        print(f"{'='*70}")

        # Load data with the same corruption
        _, train_det, test_set, _ = get_cifar10_corrupted(cf, seed=CFG["seed"])
        n = len(train_det)

        # The corrupted labels (what the network was trained on)
        corrupted_labels = np.load(save_dir / f"{cf_str}_labels.npy")

        # Clean labels for computing "clean test error" on training set
        clean_train = datasets.CIFAR10("./data", train=True, download=False)
        clean_labels_train = np.array(clean_train.targets)

        meta = np.load(save_dir / f"{cf_str}_meta.npz")
        folds = [meta[f"arr_{j}"] for j in range(CFG["J"])]

        train_loader = DataLoader(
            train_det, batch_size=256, shuffle=False, num_workers=2,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_set, batch_size=256, shuffle=False, num_workers=2,
            pin_memory=True,
        )

        for epoch in CFG["checkpoint_epochs"]:
            rkey = f"{cf_str}_ep{epoch}"
            print(f"\n  --- {rkey} ---")

            # Load full model
            full_path = ckpt_dir / f"{cf_str}_full_ep{epoch}.pt"
            if not full_path.exists():
                print(f"    checkpoint missing, skip.")
                continue

            full_model = ResNet18(CFG["num_classes"]).to(device)
            full_model.load_state_dict(
                torch.load(full_path, map_location=device, weights_only=True)
            )

            ext = AvgpoolExtractor(full_model, device)

            # Full model on train set
            full_feats, full_preds, full_returned_labels = ext.extract(train_loader)
            # full_returned_labels are corrupted (from the dataset)

            # Full model on test set (clean labels)
            _, test_preds, test_labels = ext.extract(test_loader)
            test_err = float((test_preds != test_labels).mean())

            # Train accuracy on corrupted labels
            train_acc_corrupted = float(
                (full_preds == corrupted_labels).mean()
            )
            # Train accuracy on clean labels
            train_acc_clean = float(
                (full_preds == clean_labels_train).mean()
            )

            print(
                f"    test_err={test_err:.4f}  "
                f"train_acc(corrupted)={train_acc_corrupted:.4f}  "
                f"train_acc(clean)={train_acc_clean:.4f}"
            )

            # --- Cross-fit bound ---
            # Load fold models
            fold_data = {}  # j → (feats, preds)
            for j in range(CFG["J"]):
                fp = ckpt_dir / f"{cf_str}_fold_{j}_ep{epoch}.pt"
                fm = ResNet18(CFG["num_classes"]).to(device)
                fm.load_state_dict(
                    torch.load(fp, map_location=device, weights_only=True)
                )
                fext = AvgpoolExtractor(fm, device)
                ffeats, fpreds, _ = fext.extract(train_loader)
                fold_data[j] = (ffeats, fpreds)
                del fm
                torch.cuda.empty_cache() if device.type == "cuda" else None

            # Evaluate bound (best over k, best fold)
            best_bound, best_q1, best_q2, best_q3 = 1.0, 1.0, 0.0, 0.0
            best_k = -1

            # Also store per-k and per-fold for detailed analysis
            per_k_results = {}

            for k in CFG["K_set"]:
                fold_results = []

                for j in range(CFG["J"]):
                    fold_idx = folds[j]
                    comp_idx = np.concatenate(
                        [folds[jj] for jj in range(CFG["J"]) if jj != j]
                    )
                    n_j = len(fold_idx)

                    f_feats, f_preds = fold_data[j]

                    # Reference: complement points, fold-j features
                    ref_feats = f_feats[comp_idx]
                    ref_labels = corrupted_labels[comp_idx]

                    # Query: fold points, fold-j features
                    q_feats = f_feats[fold_idx]
                    q_labels = corrupted_labels[fold_idx]

                    # k-NN
                    knn_preds = knn_predict(
                        ref_feats, ref_labels, q_feats, k, CFG["num_classes"]
                    )

                    # Q1: decoder error
                    R_hat = float((knn_preds != q_labels).mean())

                    # Q2: decoder–network disagreement
                    fold_net_preds = f_preds[fold_idx]
                    D_hat = float((knn_preds != fold_net_preds).mean())

                    # Q3: fold–full stability
                    full_net_preds = full_preds[fold_idx]
                    E_hat = float((fold_net_preds != full_net_preds).mean())

                    b, q1, q2, q3 = compute_bound(
                        R_hat, D_hat, E_hat, n_j,
                        len(CFG["K_set"]), CFG["J"], CFG["delta"],
                    )
                    fold_results.append({
                        "bound": b, "q1": q1, "q2": q2, "q3": q3,
                        "R_hat": R_hat, "D_hat": D_hat, "E_hat": E_hat,
                    })

                # Best fold for this k
                best_fold_idx = np.argmin([fr["bound"] for fr in fold_results])
                per_k_results[k] = fold_results[best_fold_idx]

                bk = fold_results[best_fold_idx]
                if bk["bound"] < best_bound:
                    best_bound = bk["bound"]
                    best_q1 = bk["q1"]
                    best_q2 = bk["q2"]
                    best_q3 = bk["q3"]
                    best_k = k

            print(
                f"    bound={best_bound:.4f}  "
                f"Q1={best_q1:.4f}  Q2={best_q2:.4f}  Q3={best_q3:.4f}  "
                f"k*={best_k}"
            )

            all_results[rkey] = {
                "corruption_frac": cf,
                "epoch": epoch,
                "test_err": test_err,
                "train_acc_corrupted": train_acc_corrupted,
                "train_acc_clean": train_acc_clean,
                "bound": best_bound,
                "q1": best_q1,
                "q2": best_q2,
                "q3": best_q3,
                "best_k": best_k,
                "per_k": {str(k): v for k, v in per_k_results.items()},
            }

            del full_model, fold_data
            torch.cuda.empty_cache() if device.type == "cuda" else None

    # Save
    out_path = save_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {out_path}")


# =============================================================================
# Phase 3: Plot
# =============================================================================
def plot_all():
    save_dir = Path(CFG["save_dir"])
    with open(save_dir / "results.json") as f:
        raw = json.load(f)

    # Parse into structured form
    # data[cf][epoch] = {bound, q1, q2, q3, test_err, ...}
    data = {}
    for key, val in raw.items():
        cf = val["corruption_frac"]
        ep = val["epoch"]
        if cf not in data:
            data[cf] = {}
        data[cf][ep] = val

    corruption_fracs = sorted(data.keys())
    epochs = sorted(data[corruption_fracs[0]].keys(), key=int)

    # =========================================================================
    # FIGURE 1: The two-panel killer figure
    # =========================================================================
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.2]}
    )

    # --- Colors ---
    c_q1 = "#3b82f6"   # blue
    c_q2 = "#ef4444"   # red
    c_q3 = "#22c55e"   # green
    c_test = "#1e293b"  # dark slate
    c_bound = "#7c3aed" # purple
    c_trn_corr = "#f97316"  # orange

    # ----- Panel A: corruption sweep at final epoch -----
    final_epoch = max(int(e) for e in epochs)

    cfs, q1s, q2s, q3s, bounds, test_errs = [], [], [], [], [], []
    train_acc_corrupted_list = []

    for cf in corruption_fracs:
        ep_key = final_epoch
        if ep_key not in data[cf]:
            # try string key
            ep_key = str(final_epoch)
        if ep_key not in data[cf]:
            continue
        d = data[cf][ep_key]
        cfs.append(cf)
        q1s.append(d["q1"])
        q2s.append(d["q2"])
        q3s.append(d["q3"])
        bounds.append(d["bound"])
        test_errs.append(d["test_err"])
        train_acc_corrupted_list.append(d["train_acc_corrupted"])

    cfs = np.array(cfs)
    q1s = np.array(q1s)
    q2s = np.array(q2s)
    q3s = np.array(q3s)
    bounds = np.array(bounds)
    test_errs = np.array(test_errs)
    train_acc_corrupted = np.array(train_acc_corrupted_list)

    # Stacked bar
    bar_w = 0.12
    x_pos = cfs

    ax_a.bar(x_pos, q1s, bar_w, label="Q1: local geometry",
             color=c_q1, alpha=0.85)
    ax_a.bar(x_pos, q2s, bar_w, bottom=q1s,
             label="Q2: decoder–network gap", color=c_q2, alpha=0.85)
    ax_a.bar(x_pos, q3s, bar_w, bottom=q1s + q2s,
             label="Q3: stability", color=c_q3, alpha=0.85)

    ax_a.plot(x_pos, test_errs, "s-", color=c_test, linewidth=2,
              markersize=7, label="Test error", zorder=5)
    ax_a.plot(x_pos, 1 - train_acc_corrupted, "^--", color=c_trn_corr,
              linewidth=1.5, markersize=6, label="Train error (corrupted)",
              zorder=5, alpha=0.7)

    ax_a.set_xlabel("Label corruption fraction", fontsize=12)
    ax_a.set_ylabel("Error / Bound", fontsize=12)
    ax_a.set_title("A.  Corruption sweep (final epoch)", fontsize=13,
                    fontweight="bold", loc="left")
    ax_a.set_xticks(cfs)
    ax_a.set_xticklabels([f"{c:.0%}" for c in cfs])
    ax_a.set_ylim(0, 1.08)
    ax_a.legend(fontsize=8.5, loc="upper left")
    ax_a.axhline(0.9, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
    ax_a.text(0.02, 0.92, "vacuous", fontsize=8, color="gray",
              transform=ax_a.get_yaxis_transform())
    ax_a.grid(axis="y", alpha=0.2)

    # ----- Panel B: training dynamics at 0% corruption -----
    cf0 = 0.0
    ep_list_b = sorted(data[cf0].keys(), key=lambda e: int(e))
    ep_ints_b = [int(e) for e in ep_list_b]
    q1_b = [data[cf0][e]["q1"] for e in ep_list_b]
    q2_b = [data[cf0][e]["q2"] for e in ep_list_b]
    q3_b = [data[cf0][e]["q3"] for e in ep_list_b]
    bound_b = [data[cf0][e]["bound"] for e in ep_list_b]
    terr_b = [data[cf0][e]["test_err"] for e in ep_list_b]

    q1_b = np.array(q1_b)
    q2_b = np.array(q2_b)
    q3_b = np.array(q3_b)

    x_b = np.arange(len(ep_ints_b))

    ax_b.fill_between(x_b, 0, q1_b, alpha=0.5, color=c_q1,
                       label="Q1: local geometry")
    ax_b.fill_between(x_b, q1_b, q1_b + q2_b, alpha=0.5, color=c_q2,
                       label="Q2: decoder–network gap")
    ax_b.fill_between(x_b, q1_b + q2_b, q1_b + q2_b + q3_b, alpha=0.5,
                       color=c_q3, label="Q3: stability")
    ax_b.plot(x_b, bound_b, "o-", color=c_bound, linewidth=2, markersize=4,
              label="Total bound", zorder=5)
    ax_b.plot(x_b, terr_b, "s--", color=c_test, linewidth=2, markersize=5,
              label="Test error", zorder=5)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([str(e) for e in ep_ints_b], fontsize=8, rotation=45)
    ax_b.set_xlabel("Training epoch", fontsize=12)
    ax_b.set_ylabel("Error / Bound", fontsize=12)
    ax_b.set_title("B.  Training dynamics (0% corruption)",
                    fontsize=13, fontweight="bold", loc="left")
    ax_b.set_ylim(0, 1.08)
    ax_b.legend(fontsize=8.5, loc="upper right")
    ax_b.axhline(0.9, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
    ax_b.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    fig.savefig(save_dir / "fig_killer_twopanel.pdf",
                bbox_inches="tight", dpi=150)
    fig.savefig(save_dir / "fig_killer_twopanel.png",
                bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'fig_killer_twopanel.pdf'}")

    # =========================================================================
    # FIGURE 2: Training dynamics for ALL corruption levels (supplementary)
    # =========================================================================
    n_cf = len(corruption_fracs)
    fig2, axes2 = plt.subplots(1, n_cf, figsize=(4 * n_cf, 4), sharey=True)
    if n_cf == 1:
        axes2 = [axes2]

    for idx, cf in enumerate(corruption_fracs):
        ax = axes2[idx]
        ep_list = sorted(data[cf].keys(), key=lambda e: int(e))
        ep_ints = [int(e) for e in ep_list]
        q1 = np.array([data[cf][e]["q1"] for e in ep_list])
        q2 = np.array([data[cf][e]["q2"] for e in ep_list])
        q3 = np.array([data[cf][e]["q3"] for e in ep_list])
        bd = [data[cf][e]["bound"] for e in ep_list]
        te = [data[cf][e]["test_err"] for e in ep_list]

        x = np.arange(len(ep_ints))
        ax.fill_between(x, 0, q1, alpha=0.5, color=c_q1)
        ax.fill_between(x, q1, q1 + q2, alpha=0.5, color=c_q2)
        ax.fill_between(x, q1 + q2, q1 + q2 + q3, alpha=0.5, color=c_q3)
        ax.plot(x, bd, "o-", color=c_bound, linewidth=1.5, markersize=3)
        ax.plot(x, te, "s--", color=c_test, linewidth=1.5, markersize=3)

        ax.set_xticks(x[::2])
        ax.set_xticklabels([str(ep_ints[i]) for i in range(0, len(ep_ints), 2)],
                           fontsize=7, rotation=45)
        ax.set_title(f"{cf:.0%} corrupt", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.2)
        if idx == 0:
            ax.set_ylabel("Error / Bound", fontsize=11)

    # Shared legend
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, fc=c_q1, alpha=0.5, label="Q1"),
        plt.Rectangle((0, 0), 1, 1, fc=c_q2, alpha=0.5, label="Q2"),
        plt.Rectangle((0, 0), 1, 1, fc=c_q3, alpha=0.5, label="Q3"),
        Line2D([0], [0], color=c_bound, marker="o", label="Bound"),
        Line2D([0], [0], color=c_test, marker="s", ls="--", label="Test err"),
    ]
    fig2.legend(handles=legend_elements, loc="lower center", ncol=5,
                fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig2.suptitle(
        "Bound decomposition across training for each corruption level",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig2.savefig(save_dir / "fig_all_corruptions_dynamics.pdf",
                 bbox_inches="tight", dpi=150)
    fig2.savefig(save_dir / "fig_all_corruptions_dynamics.png",
                 bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'fig_all_corruptions_dynamics.pdf'}")

    # =========================================================================
    # FIGURE 3: Bound vs test error across all conditions
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(6, 6))
    cmap = plt.cm.plasma
    norm = plt.Normalize(0, 1)

    for cf in corruption_fracs:
        for ep_key in data[cf]:
            d = data[cf][ep_key]
            ax3.scatter(
                d["test_err"], d["bound"],
                c=[cmap(norm(cf))], s=35, alpha=0.7,
                edgecolors="white", linewidth=0.4,
            )

    ax3.plot([0, 1], [0, 1], "k--", alpha=0.3, label="bound = error")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig3.colorbar(sm, ax=ax3, fraction=0.04)
    cbar.set_label("Corruption fraction", fontsize=11)
    ax3.set_xlabel("Test error", fontsize=12)
    ax3.set_ylabel("Bound", fontsize=12)
    ax3.set_title("Bound vs. test error (all corruptions × epochs)",
                  fontsize=12, fontweight="bold")
    ax3.set_xlim(0, 1.05)
    ax3.set_ylim(0, 1.05)
    ax3.set_aspect("equal")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.2)

    plt.tight_layout()
    fig3.savefig(save_dir / "fig_bound_vs_testerr.pdf",
                 bbox_inches="tight", dpi=150)
    fig3.savefig(save_dir / "fig_bound_vs_testerr.png",
                 bbox_inches="tight", dpi=200)
    print(f"Saved: {save_dir / 'fig_bound_vs_testerr.pdf'}")


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Label corruption sweep for representation-level bound"
    )
    parser.add_argument(
        "--phase", choices=["train", "extract", "plot", "all"], default="all",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(CFG["save_dir"], exist_ok=True)

    if args.phase in ("train", "all"):
        train_all(device)

    if args.phase in ("extract", "all"):
        extract_all(device)

    if args.phase in ("plot", "all"):
        plot_all()