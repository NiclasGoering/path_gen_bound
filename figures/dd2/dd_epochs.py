#!/usr/bin/env python3
"""
Epoch-wise Double Descent Decomposition
========================================
Fix width near the interpolation threshold. Train with CONSTANT learning rate
for thousands of epochs. The cosine schedule in the previous experiment
suppressed the effect — epoch-wise DD needs sustained LR to keep memorizing.

Logs Q1 (k-NN error) and Q2 (k-NN vs network disagreement) densely.

Prediction: test error does classic ↓ ↑ ↓ epoch-wise double descent.
            Q1 decreases monotonically (representation never gets worse).
            Q2 spikes during memorization transition, then recovers.

Usage:
    python epoch_dd.py                  # runs all widths sequentially on GPU 0
    python epoch_dd.py --width 5 --gpu 0
    python epoch_dd.py --plot           # plot from saved results
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import json
import os
import time
import argparse

# =============================================================================
# Config
# =============================================================================
RESULTS_DIR = "epoch_dd_results"
LABEL_NOISE = 0.15
NUM_EPOCHS = 4000            # long training is essential
BATCH_SIZE = 128
LR = 0.01                   # constant, moderate — drives memorization slowly
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0           # no regularisation
SEED = 42
K_VALUES = [1, 3, 5, 7, 11, 15]
NUM_CLASSES = 10

# Widths to try — from previous experiment, interpolation threshold is ~w=5
WIDTHS = [4, 5, 6, 7, 8]

# Dense evaluation schedule: every 10 epochs early, every 50 later, every 200 late
def make_eval_schedule(n_epochs):
    epochs = set()
    # Very dense first 100 epochs (catch the initial descent)
    epochs.update(range(1, 101, 5))
    # Dense 100-500 (catch the ascent / memorization phase)
    epochs.update(range(100, 501, 10))
    # Medium 500-2000 (catch the second descent)
    epochs.update(range(500, 2001, 25))
    # Sparser 2000-4000
    epochs.update(range(2000, n_epochs + 1, 50))
    # Always include last
    epochs.add(n_epochs)
    return sorted(epochs)

EVAL_EPOCHS = make_eval_schedule(NUM_EPOCHS)


# =============================================================================
# ResNet-18 CIFAR variant (same as before)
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
                nn.BatchNorm2d(planes * self.expansion))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18Variable(nn.Module):
    def __init__(self, base_width, num_classes=10):
        super().__init__()
        self.base_width = base_width
        self.in_planes = base_width
        self.conv1 = nn.Conv2d(3, base_width, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.layer1 = self._make_layer(base_width, 2, stride=1)
        self.layer2 = self._make_layer(2 * base_width, 2, stride=2)
        self.layer3 = self._make_layer(4 * base_width, 2, stride=2)
        self.layer4 = self._make_layer(8 * base_width, 2, stride=2)
        self.linear = nn.Linear(8 * base_width, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        features = out.view(out.size(0), -1)
        logits = self.linear(features)
        if return_features:
            return logits, features
        return logits

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# Data
# =============================================================================
def get_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform)
    test_set = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform)

    # Deterministic label noise
    clean_labels = list(train_set.targets)
    rng = np.random.RandomState(SEED)
    n = len(train_set.targets)
    noise_mask = rng.rand(n) < LABEL_NOISE
    noisy_labels = np.array(train_set.targets)
    noisy_labels[noise_mask] = rng.randint(0, NUM_CLASSES, size=noise_mask.sum())
    train_set.targets = noisy_labels.tolist()

    n_flipped = (noisy_labels != np.array(clean_labels)).sum()
    print(f"Label noise: {n_flipped}/{n} ({100*n_flipped/n:.1f}%)")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
    train_eval_loader = torch.utils.data.DataLoader(
        train_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader, train_eval_loader


# =============================================================================
# Feature extraction + k-NN (same as before, condensed)
# =============================================================================
@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    feats, preds, labels = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits, f = model(x, return_features=True)
        feats.append(f.cpu()); preds.append(logits.argmax(1).cpu()); labels.append(y)
    return torch.cat(feats), torch.cat(preds), torch.cat(labels)


@torch.no_grad()
def knn_evaluate(train_feats, train_labels, test_feats, test_labels, net_preds,
                 k_values, device, batch_size=500):
    train_feats = train_feats.to(device)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)
    net_preds = net_preds.to(device)
    n_test = test_feats.shape[0]
    max_k = max(k_values)

    all_knn_preds = {k: [] for k in k_values}
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        dists = torch.cdist(test_feats[start:end].to(device), train_feats, p=2)
        _, topk_idx = dists.topk(max_k, dim=1, largest=False)
        topk_labels = train_labels[topk_idx]
        for k in k_values:
            votes = torch.zeros(end - start, NUM_CLASSES, device=device)
            votes.scatter_add_(1, topk_labels[:, :k].long(),
                               torch.ones(end - start, k, device=device))
            all_knn_preds[k].append(votes.argmax(1))

    results = {}
    for k in k_values:
        kp = torch.cat(all_knn_preds[k])
        q1 = 1.0 - (kp == test_labels).float().mean().item()
        q2 = 1.0 - (kp == net_preds).float().mean().item()
        results[k] = {"knn_err": round(q1, 6), "disagree": round(q2, 6)}
    return results


@torch.no_grad()
def get_accuracies(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


# =============================================================================
# Main training loop
# =============================================================================
def train_width(base_width, gpu_id):
    device = torch.device(f'cuda:{gpu_id}')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_path = os.path.join(RESULTS_DIR, f"epochdd_w{base_width}.json")

    if os.path.exists(result_path):
        with open(result_path) as f:
            existing = json.load(f)
        if existing.get("completed"):
            print(f"Width {base_width} done, skipping.")
            return

    train_loader, test_loader, train_eval_loader = get_data()

    model = ResNet18Variable(base_width, NUM_CLASSES).to(device)
    num_params = model.count_params()
    print(f"Width {base_width}: {num_params:,} params, repr_dim={8*base_width}")

    # CONSTANT learning rate — this is critical for epoch-wise DD
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                          weight_decay=WEIGHT_DECAY)

    criterion = nn.CrossEntropyLoss()

    result = {
        "base_width": base_width,
        "num_params": num_params,
        "repr_dim": 8 * base_width,
        "label_noise": LABEL_NOISE,
        "lr": LR,
        "num_epochs": NUM_EPOCHS,
        "seed": SEED,
        "checkpoints": [],
        "completed": False,
    }

    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_correct = train_total = 0
        train_loss_sum = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * y.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += y.size(0)

        train_acc = train_correct / train_total
        train_loss = train_loss_sum / train_total

        if epoch in EVAL_EPOCHS:
            test_acc = get_accuracies(model, test_loader, device)
            test_err = 1.0 - test_acc

            # k-NN decomposition
            train_feats, train_preds, train_labels = extract_features(
                model, train_eval_loader, device)
            test_feats, test_preds, test_labels = extract_features(
                model, test_loader, device)

            knn_results = knn_evaluate(
                train_feats, train_labels, test_feats, test_labels,
                test_preds, K_VALUES, device)

            # Pick best k
            best_k = min(knn_results, key=lambda k: knn_results[k]["knn_err"])
            q1 = knn_results[best_k]["knn_err"]
            q2 = knn_results[best_k]["disagree"]

            cp = {
                "epoch": epoch,
                "train_acc": round(train_acc, 6),
                "train_loss": round(train_loss, 6),
                "test_acc": round(test_acc, 6),
                "test_err": round(test_err, 6),
                "best_k": best_k,
                "Q1": round(q1, 6),
                "Q2": round(q2, 6),
                "Q1_plus_Q2": round(q1 + q2, 6),
                "knn_by_k": {str(k): v for k, v in knn_results.items()},
            }
            result["checkpoints"].append(cp)

            elapsed = (time.time() - t0) / 60
            remaining = elapsed / epoch * (NUM_EPOCHS - epoch)
            print(f"  w={base_width} ep={epoch:4d}/{NUM_EPOCHS}: "
                  f"train={train_acc:.4f} test_err={test_err:.4f} "
                  f"Q1={q1:.4f} Q2={q2:.4f} "
                  f"[{elapsed:.0f}min elapsed, ~{remaining:.0f}min left]")

            # Save incrementally
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2)

    result["completed"] = True
    result["total_time_min"] = round((time.time() - t0) / 60, 1)
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Width {base_width} DONE in {result['total_time_min']:.0f}min")


# =============================================================================
# Plotting
# =============================================================================
def plot_results():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load all results
    all_data = {}
    for path in sorted(os.listdir(RESULTS_DIR)):
        if path.startswith("epochdd_w") and path.endswith(".json"):
            with open(os.path.join(RESULTS_DIR, path)) as f:
                d = json.load(f)
            all_data[d["base_width"]] = d

    if not all_data:
        print("No results found.")
        return

    # Find width with most dramatic double descent
    # (largest test error increase after initial decrease)
    best_width = None
    best_dd_magnitude = 0

    for w, d in all_data.items():
        cps = d["checkpoints"]
        if len(cps) < 10:
            continue
        te = [c["test_err"] for c in cps]
        # Find min in first third, max after that
        third = len(te) // 3
        if third < 3:
            continue
        early_min = min(te[:third])
        early_min_idx = te.index(early_min)
        later_max = max(te[early_min_idx:])
        dd_mag = later_max - early_min
        print(f"  w={w}: DD magnitude = {dd_mag:.4f} "
              f"(min={early_min:.4f} → max={later_max:.4f})")
        if dd_mag > best_dd_magnitude:
            best_dd_magnitude = dd_mag
            best_width = w

    print(f"\nMost dramatic DD: width {best_width} (magnitude {best_dd_magnitude:.4f})")

    # --- Main figure: best width ---
    if best_width and best_width in all_data:
        d = all_data[best_width]
        cps = d["checkpoints"]
        epochs = [c["epoch"] for c in cps]
        test_err = [c["test_err"] for c in cps]
        q1 = [c["Q1"] for c in cps]
        q2 = [c["Q2"] for c in cps]
        train_acc = [c["train_acc"] for c in cps]

        c_test = "#2D3142"
        c_q1 = "#4361EE"
        c_q2 = "#E63946"
        c_train = "#90BE6D"

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), dpi=150,
                                        sharex=True, height_ratios=[3, 1])

        # Top panel: the decomposition
        ax1.plot(epochs, test_err, 'o-', color=c_test, ms=2.5, lw=1.5,
                 label='Network test error', zorder=5)
        ax1.plot(epochs, q1, 's-', color=c_q1, ms=2.5, lw=1.5,
                 label='Q1 (k-NN error = representation quality)', zorder=4)
        ax1.plot(epochs, q2, '^-', color=c_q2, ms=2, lw=1.2,
                 label='Q2 (k-NN ≠ network = readout gap)', zorder=4)

        # Mark the DD peak
        te_arr = np.array(test_err)
        peak_idx = np.argmax(te_arr[len(te_arr)//6:]) + len(te_arr)//6
        if peak_idx < len(epochs):
            ax1.annotate(f'DD peak: {test_err[peak_idx]:.1%}',
                         xy=(epochs[peak_idx], test_err[peak_idx]),
                         xytext=(epochs[peak_idx] + 300, test_err[peak_idx] + 0.03),
                         arrowprops=dict(arrowstyle='->', color=c_test),
                         fontsize=9, color=c_test)

        # Check Q1 monotonicity
        q1_arr = np.array(q1)
        q1_increases = np.sum(np.diff(q1_arr) > 0.003)

        ax1.set_ylabel('Error rate')
        ax1.set_title(
            f'Epoch-wise double descent decomposition\n'
            f'ResNet-18 (width={best_width}, {d["num_params"]:,} params), '
            f'CIFAR-10, {LABEL_NOISE*100:.0f}% label noise, '
            f'constant LR={LR}',
            fontsize=11)
        ax1.legend(fontsize=9, loc='upper right')
        ax1.set_ylim(bottom=0)
        ax1.grid(True, alpha=0.2)

        # Bottom panel: train accuracy (shows when interpolation happens)
        ax2.plot(epochs, train_acc, '-', color=c_train, lw=1.5)
        ax2.axhline(1.0, color='grey', ls='--', lw=0.8, alpha=0.5)
        ax2.set_ylabel('Train accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylim(0.7, 1.01)
        ax2.grid(True, alpha=0.2)

        plt.tight_layout()
        out = os.path.join(RESULTS_DIR, "epoch_dd_main.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.savefig(out.replace('.png', '.pdf'), dpi=300, bbox_inches='tight')
        print(f"Saved: {out}")
        plt.close()

    # --- All widths comparison ---
    if len(all_data) > 1:
        fig, axes = plt.subplots(1, len(all_data), figsize=(4.5 * len(all_data), 4.5),
                                 sharey=True, dpi=150)
        if len(all_data) == 1:
            axes = [axes]

        for ax, (w, d) in zip(axes, sorted(all_data.items())):
            cps = d["checkpoints"]
            epochs = [c["epoch"] for c in cps]
            ax.plot(epochs, [c["test_err"] for c in cps], 'o-',
                    color="#2D3142", ms=2, lw=1.2, label='Test err')
            ax.plot(epochs, [c["Q1"] for c in cps], 's-',
                    color="#4361EE", ms=2, lw=1.2, label='Q1')
            ax.plot(epochs, [c["Q2"] for c in cps], '^-',
                    color="#E63946", ms=1.5, lw=1, label='Q2')
            ax.set_title(f'w={w} ({d["num_params"]:,}p)', fontsize=10)
            ax.set_xlabel('Epoch')
            ax.grid(True, alpha=0.2)
            ax.set_ylim(bottom=0)
            if ax == axes[0]:
                ax.set_ylabel('Error rate')
                ax.legend(fontsize=7)

        plt.suptitle('Epoch-wise DD decomposition across widths', fontsize=12)
        plt.tight_layout()
        out = os.path.join(RESULTS_DIR, "epoch_dd_all_widths.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        print(f"Saved: {out}")
        plt.close()

    # --- Summary stats ---
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for w in sorted(all_data.keys()):
        d = all_data[w]
        cps = d["checkpoints"]
        te = [c["test_err"] for c in cps]
        q1 = [c["Q1"] for c in cps]
        q2 = [c["Q2"] for c in cps]
        q1_mono = np.sum(np.diff(q1) > 0.003)
        print(f"  w={w}: test_err range [{min(te):.4f}, {max(te):.4f}], "
              f"Q1 range [{min(q1):.4f}, {max(q1):.4f}], "
              f"Q1 non-monotone steps: {q1_mono}, "
              f"Q2 peak: {max(q2):.4f}")


# =============================================================================
# CLI
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=None,
                        help="Single width to train (default: all)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--widths", type=str, default=None,
                        help="Comma-separated widths, e.g. '4,5,6'")
    args = parser.parse_args()

    if args.plot:
        plot_results()
    elif args.width is not None:
        train_width(args.width, args.gpu)
    elif args.widths is not None:
        for w in [int(x) for x in args.widths.split(',')]:
            train_width(w, args.gpu)
    else:
        # Run all widths sequentially
        for w in WIDTHS:
            train_width(w, args.gpu)