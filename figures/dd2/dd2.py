#!/usr/bin/env python3
# New-width launch only: python dd2.py launch --gpus 0,1,2 --widths 2.5,3.5,7 --noise-levels 0.0,0.1,0.2 --seeds 42,43,44
"""
Double Descent Decomposition Experiment
========================================
Sweeps ResNet-18 width on CIFAR-10 across multiple label-noise conditions
and seeds. Decomposes final test error into:

Q1: k-NN error in feature space (representation quality)
Q2: disagreement between k-NN and the trained linear readout

Default experiment grid:
    widths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]
    label noise = [0.0, 0.1, 0.2]
    seeds = [42, 43, 44]

Examples:
    python dd2.py launch --gpus 0,1,2
    python dd2.py launch --gpus 0,1
    python dd2.py train --width 16 --noise 0.1 --seed 43 --gpu 0
    python dd2.py aggregate
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# =============================================================================
# Configuration
# =============================================================================
RESULTS_DIR = "dd_results_multiseed"
LABEL_NOISE_LEVELS = [0.0, 0.1, 0.2]
NUM_EPOCHS = 400
BATCH_SIZE = 128
LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0
DEFAULT_SEEDS = [42, 43, 44]
K_VALUES = [1, 3, 5, 7, 11, 15, 21]
NUM_CLASSES = 10

ALL_WIDTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]

EVAL_EPOCHS = [1, 5, 10, 20, 50, 100, 150, 200, 250, 300, 350, 400]
LOG_EPOCHS = list(range(1, NUM_EPOCHS + 1, 10))


def log(message):
    print(message, flush=True)


def parse_int_list(raw_value):
    return [int(x.strip()) for x in raw_value.split(",") if x.strip()]


def parse_float_list(raw_value):
    return [float(x.strip()) for x in raw_value.split(",") if x.strip()]


def width_tag(base_width):
    width_value = float(base_width)
    if width_value.is_integer():
        return f"{int(width_value):03d}"

    raw = f"{width_value:.3f}".rstrip("0").rstrip(".")
    whole, frac = raw.split(".", 1)
    return f"{int(whole):03d}.{frac}"


def noise_tag(label_noise):
    return f"n{int(round(label_noise * 100)):02d}"


def width_result_path(base_width, label_noise, seed):
    filename = (
        f"width_{width_tag(base_width)}_{noise_tag(label_noise)}_seed_{seed:03d}.json"
    )
    return os.path.join(RESULTS_DIR, filename)


def launcher_script_path():
    return "launch_dd_multiseed.sh"


# =============================================================================
# ResNet-18 with variable base width (CIFAR variant)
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
                    in_planes,
                    planes * self.expansion,
                    1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18Variable(nn.Module):
    """ResNet-18 with base_width controlling all layer widths."""

    def __init__(self, base_width, num_classes=10):
        super().__init__()
        base_width_int = max(1, int(round(base_width)))
        self.base_width_label = float(base_width)
        self.base_width = base_width_int
        self.in_planes = base_width_int

        self.conv1 = nn.Conv2d(3, base_width_int, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width_int)
        self.layer1 = self._make_layer(base_width_int, 2, stride=1)
        self.layer2 = self._make_layer(2 * base_width_int, 2, stride=2)
        self.layer3 = self._make_layer(4 * base_width_int, 2, stride=2)
        self.layer4 = self._make_layer(8 * base_width_int, 2, stride=2)
        self.linear = nn.Linear(8 * base_width_int, num_classes)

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
# Data loading with deterministic label noise
# =============================================================================
def get_data(label_noise, seed):
    """Load CIFAR-10 with deterministic label noise and no augmentation."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616),
            ),
        ]
    )

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    clean_labels = np.array(train_set.targets)
    noisy_labels = clean_labels.copy()

    rng = np.random.RandomState(seed)
    noise_mask = rng.rand(len(noisy_labels)) < label_noise
    noisy_labels[noise_mask] = rng.randint(0, NUM_CLASSES, size=noise_mask.sum())
    train_set.targets = noisy_labels.tolist()

    n_flipped = int((noisy_labels != clean_labels).sum())
    log(
        f"Label noise={label_noise:.2f}: flipped {n_flipped}/{len(noisy_labels)} "
        f"labels ({100 * n_flipped / len(noisy_labels):.1f}%)"
    )

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, test_loader, train_set, test_set


# =============================================================================
# Feature extraction
# =============================================================================
@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    all_features = []
    all_preds = []
    all_labels = []

    for inputs, labels in loader:
        inputs = inputs.to(device)
        logits, feats = model(inputs, return_features=True)
        all_features.append(feats.cpu())
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels)

    features = torch.cat(all_features, dim=0)
    preds = torch.cat(all_preds, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return features, preds, labels


@torch.no_grad()
def compute_representation_geometry(train_feats, train_labels, max_points_per_class=1000):
    train_feats = train_feats.float().cpu()
    train_labels = train_labels.cpu()

    intra_dists = []
    centroids = []

    for class_idx in range(NUM_CLASSES):
        class_mask = train_labels == class_idx
        class_feats = train_feats[class_mask]
        if class_feats.shape[0] == 0:
            continue

        centroids.append(class_feats.mean(dim=0))

        if class_feats.shape[0] > max_points_per_class:
            class_feats = class_feats[:max_points_per_class]

        if class_feats.shape[0] > 1:
            intra_dists.append(torch.pdist(class_feats, p=2).mean())

    intra_dist = (
        torch.stack(intra_dists).mean().item() if intra_dists else 0.0
    )

    if len(centroids) > 1:
        centroid_tensor = torch.stack(centroids, dim=0)
        centroid_dists = torch.cdist(centroid_tensor, centroid_tensor, p=2)
        centroid_dists.fill_diagonal_(float("inf"))
        inter_dist = centroid_dists.min(dim=1).values.min().item()
    else:
        inter_dist = float("inf")

    cluster_ratio = intra_dist / inter_dist if inter_dist > 0 else float("inf")

    centered = train_feats - train_feats.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    singular_sum = singular_values.sum()
    if singular_sum.item() > 0:
        p = singular_values / singular_sum
        effective_rank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    else:
        effective_rank = 0.0

    return {
        "cluster_ratio": cluster_ratio,
        "intra_dist": intra_dist,
        "inter_dist": inter_dist,
        "effective_rank": effective_rank,
    }


# =============================================================================
# k-NN evaluation
# =============================================================================
@torch.no_grad()
def knn_evaluate(
    train_feats,
    train_labels,
    test_feats,
    test_labels,
    net_preds,
    k_values,
    device,
    batch_size=500,
):
    train_feats = train_feats.to(device)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)
    net_preds = net_preds.to(device)

    n_test = test_feats.shape[0]
    max_k = max(k_values)
    all_knn_preds = {k: [] for k in k_values}

    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        batch_feats = test_feats[start:end].to(device)
        dists = torch.cdist(batch_feats, train_feats, p=2)
        _, topk_idx = dists.topk(max_k, dim=1, largest=False)
        topk_labels = train_labels[topk_idx]

        for k in k_values:
            knn_k_labels = topk_labels[:, :k]
            votes = torch.zeros(end - start, NUM_CLASSES, device=device)
            votes.scatter_add_(
                1,
                knn_k_labels.long(),
                torch.ones_like(knn_k_labels, dtype=torch.float),
            )
            knn_pred = votes.argmax(dim=1)
            all_knn_preds[k].append(knn_pred)

    results = {}
    for k in k_values:
        knn_pred = torch.cat(all_knn_preds[k], dim=0)
        knn_correct = (knn_pred == test_labels).float().mean().item()
        knn_net_agree = (knn_pred == net_preds).float().mean().item()

        q1 = 1.0 - knn_correct
        q2 = 1.0 - knn_net_agree

        results[k] = {
            "knn_acc": knn_correct,
            "knn_err": q1,
            "disagree": q2,
            "q1_plus_q2": q1 + q2,
        }

    return results


# =============================================================================
# Accuracy evaluation
# =============================================================================
@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        total_loss += criterion(logits, labels).item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total, total_loss / total


def compute_final_metrics(checkpoints):
    final = None
    for checkpoint in reversed(checkpoints):
        if "decomposition" in checkpoint:
            final = checkpoint
            break
    return final


# =============================================================================
# Main training loop for a single width/noise/seed job
# =============================================================================
def train_single_job(base_width, label_noise, seed, gpu_id):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_path = width_result_path(base_width, label_noise, seed)

    if os.path.exists(result_path):
        with open(result_path) as f:
            existing = json.load(f)
        if existing.get("completed", False):
            log(
                f"[GPU {gpu_id}] Width {base_width}, noise={label_noise:.2f}, "
                f"seed={seed} already completed, skipping."
            )
            return

    log(
        f"[GPU {gpu_id}] Starting width={base_width}, noise={label_noise:.2f}, "
        f"seed={seed}"
    )
    t0 = time.time()

    train_loader, test_loader, train_set, _ = get_data(label_noise, seed)
    train_eval_loader = torch.utils.data.DataLoader(
        train_set, batch_size=256, shuffle=False, num_workers=2, pin_memory=True
    )

    model = ResNet18Variable(base_width, NUM_CLASSES).to(device)
    actual_width = model.base_width
    num_params = model.count_params()
    log(
        f"[GPU {gpu_id}] Width {base_width} (channels={actual_width}): "
        f"{num_params:,} parameters, noise={label_noise:.2f}, seed={seed}"
    )

    optimizer = optim.SGD(
        model.parameters(),
        lr=LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=0
    )
    criterion = nn.CrossEntropyLoss()

    result = {
        "base_width": float(base_width),
        "actual_base_width": actual_width,
        "num_params": num_params,
        "repr_dim": 8 * actual_width,
        "label_noise": label_noise,
        "num_epochs": NUM_EPOCHS,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "seed": seed,
        "gpu_id": gpu_id,
        "checkpoints": [],
        "completed": False,
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        train_acc = train_correct / train_total
        train_loss = train_loss_sum / train_total

        if epoch in LOG_EPOCHS or epoch in EVAL_EPOCHS or epoch == NUM_EPOCHS:
            test_acc, test_loss = evaluate_accuracy(model, test_loader, device)

            checkpoint = {
                "epoch": epoch,
                "train_acc": round(train_acc, 6),
                "train_loss": round(train_loss, 6),
                "test_acc": round(test_acc, 6),
                "test_loss": round(test_loss, 6),
                "lr": optimizer.param_groups[0]["lr"],
            }

            if epoch in EVAL_EPOCHS or epoch == NUM_EPOCHS:
                train_feats, train_preds, train_labels = extract_features(
                    model, train_eval_loader, device
                )
                test_feats, test_preds, test_labels = extract_features(
                    model, test_loader, device
                )

                knn_results = knn_evaluate(
                    train_feats,
                    train_labels,
                    test_feats,
                    test_labels,
                    test_preds,
                    K_VALUES,
                    device,
                )

                n_train = train_feats.shape[0]
                rng_eval = np.random.RandomState(seed + 12345)
                eval_size = min(10000, n_train // 5)
                eval_idx = rng_eval.choice(n_train, eval_size, replace=False)
                ref_idx = np.setdiff1d(np.arange(n_train), eval_idx)

                train_knn_results = knn_evaluate(
                    train_feats[ref_idx],
                    train_labels[ref_idx],
                    train_feats[eval_idx],
                    train_labels[eval_idx],
                    train_preds[eval_idx],
                    [5],
                    device,
                )
                repr_geometry = compute_representation_geometry(
                    train_feats,
                    train_labels,
                )

                checkpoint["knn"] = {
                    str(k): value for k, value in knn_results.items()
                }
                checkpoint["train_knn_acc_k5"] = train_knn_results[5]["knn_acc"]

                net_test_err = 1.0 - test_acc
                best_k = min(knn_results, key=lambda k: knn_results[k]["knn_err"])
                best_q1 = knn_results[best_k]["knn_err"]
                best_q2 = knn_results[best_k]["disagree"]

                checkpoint["decomposition"] = {
                    "net_test_err": round(net_test_err, 6),
                    "best_k": best_k,
                    "Q1": round(best_q1, 6),
                    "Q2": round(best_q2, 6),
                    "Q1_plus_Q2": round(best_q1 + best_q2, 6),
                }
                checkpoint["repr_geometry"] = {
                    "cluster_ratio": round(
                        float(repr_geometry["cluster_ratio"]), 6
                    ),
                    "intra_dist": round(float(repr_geometry["intra_dist"]), 6),
                    "inter_dist": round(float(repr_geometry["inter_dist"]), 6),
                    "effective_rank": round(
                        float(repr_geometry["effective_rank"]), 6
                    ),
                }

                elapsed = time.time() - t0
                log(
                    f"[GPU {gpu_id}] w={base_width} noise={label_noise:.2f} "
                    f"seed={seed} ep={epoch}: train_acc={train_acc:.4f} "
                    f"test_err={net_test_err:.4f} Q1={best_q1:.4f} "
                    f"Q2={best_q2:.4f} ({elapsed/60:.1f}min)"
                )

            result["checkpoints"].append(checkpoint)

            with open(result_path, "w") as f:
                json.dump(result, f, indent=2)

    result["completed"] = True
    result["total_time_sec"] = round(time.time() - t0, 1)
    result["final_metrics"] = build_run_summary(result)

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    log(
        f"[GPU {gpu_id}] Width {base_width}, noise={label_noise:.2f}, "
        f"seed={seed} DONE in {(time.time() - t0) / 60:.1f}min"
    )


# =============================================================================
# Job assignment
# =============================================================================
def make_jobs(widths, noise_levels, seeds):
    jobs = []
    for label_noise in noise_levels:
        for seed in seeds:
            for width in widths:
                jobs.append(
                    {
                        "width": width,
                        "label_noise": label_noise,
                        "seed": seed,
                        "cost": width ** 2,
                    }
                )
    return jobs


def assign_jobs_to_gpus(jobs, gpu_ids):
    loads = {gpu_id: 0.0 for gpu_id in gpu_ids}
    assignments = {gpu_id: [] for gpu_id in gpu_ids}

    for job in sorted(jobs, key=lambda item: item["cost"], reverse=True):
        gpu_id = min(gpu_ids, key=lambda gid: loads[gid])
        assignments[gpu_id].append(job)
        loads[gpu_id] += job["cost"]

    for gpu_id in gpu_ids:
        log(
            f"GPU {gpu_id}: {len(assignments[gpu_id])} jobs "
            f"(load={loads[gpu_id]:.0f})"
        )

    return assignments


# =============================================================================
# Launcher
# =============================================================================
def launch(gpu_ids, widths, noise_levels, seeds):
    jobs = make_jobs(widths, noise_levels, seeds)
    log(
        f"Launching {len(jobs)} jobs across GPUs {gpu_ids} "
        f"for widths={widths}, noise_levels={noise_levels}, seeds={seeds}"
    )
    assignments = assign_jobs_to_gpus(jobs, gpu_ids)

    script_lines = [
        "#!/bin/bash",
        "set -e",
        "",
        f"mkdir -p {RESULTS_DIR}",
        "",
    ]

    for gpu_id in gpu_ids:
        cmds = []
        for job in assignments[gpu_id]:
            log(
                f"Assign GPU {gpu_id}: width={job['width']} "
                f"noise={job['label_noise']:.2f} seed={job['seed']}"
            )
            cmds.append(
                "python {script} train --width {width} --noise {noise:.4f} "
                "--seed {seed} --gpu {gpu}".format(
                    script=__file__,
                    width=job["width"],
                    noise=job["label_noise"],
                    seed=job["seed"],
                    gpu=gpu_id,
                )
            )
        if not cmds:
            continue
        chain = " && \\\n    ".join(cmds)
        script_lines.append(f"# GPU {gpu_id}")
        script_lines.append(f"({chain}) &")
        script_lines.append(f"PID_{gpu_id}=$!")
        script_lines.append("")

    script_lines.append("# Wait for all workers")
    for gpu_id in gpu_ids:
        if assignments[gpu_id]:
            script_lines.append(
                f"wait $PID_{gpu_id} && echo 'GPU {gpu_id} done' "
                f"|| echo 'GPU {gpu_id} FAILED'"
            )

    script_lines.append("")
    script_lines.append(f"python {__file__} aggregate")
    script_lines.append("echo 'All done.'")

    script_path = launcher_script_path()
    with open(script_path, "w") as f:
        f.write("\n".join(script_lines) + "\n")
    os.chmod(script_path, 0o755)

    log(f"\nWrote {script_path}")
    log(f"Run with: bash {script_path}")
    os.system(f"bash {script_path}")


# =============================================================================
# Aggregation
# =============================================================================
def safe_std(values):
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def mean_or_none(values):
    present = [value for value in values if value is not None]
    if not present:
        return None
    return float(np.mean(present))


def safe_std_or_none(values):
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) == 1:
        return 0.0
    return float(np.std(present, ddof=1))


def enrich_run_summary(summary, run_data=None):
    enriched = dict(summary)
    base_width = enriched.get("width")
    if base_width is None and run_data is not None:
        base_width = run_data.get("base_width")
    if base_width is not None:
        enriched["width"] = float(base_width)

    actual_width = enriched.get("actual_width")
    if actual_width is None and run_data is not None:
        actual_width = run_data.get("actual_base_width")
    if actual_width is None and base_width is not None:
        actual_width = max(1, int(round(base_width)))
    enriched["actual_width"] = actual_width

    for key in ("cluster_ratio", "intra_dist", "inter_dist", "effective_rank"):
        enriched.setdefault(key, None)

    return enriched


def build_run_summary(run_data):
    final = compute_final_metrics(run_data["checkpoints"])
    if final is None:
        return None

    repr_geometry = final.get("repr_geometry", {})

    return {
        "width": run_data["base_width"],
        "actual_width": run_data.get(
            "actual_base_width",
            max(1, int(round(run_data["base_width"]))),
        ),
        "num_params": run_data["num_params"],
        "repr_dim": run_data["repr_dim"],
        "label_noise": run_data["label_noise"],
        "seed": run_data["seed"],
        "train_acc": final["train_acc"],
        "test_acc": final["test_acc"],
        "test_err": final["decomposition"]["net_test_err"],
        "Q1": final["decomposition"]["Q1"],
        "Q2": final["decomposition"]["Q2"],
        "Q1_plus_Q2": final["decomposition"]["Q1_plus_Q2"],
        "cluster_ratio": repr_geometry.get("cluster_ratio"),
        "intra_dist": repr_geometry.get("intra_dist"),
        "inter_dist": repr_geometry.get("inter_dist"),
        "effective_rank": repr_geometry.get("effective_rank"),
        "best_k": final["decomposition"]["best_k"],
        "train_knn_acc_k5": final.get("train_knn_acc_k5"),
        "interpolates": final["train_acc"] > 0.999,
    }


def aggregate():
    results = []
    for path in sorted(Path(RESULTS_DIR).glob("width_*.json")):
        with open(path) as f:
            data = json.load(f)
        summary = data.get("final_metrics") or build_run_summary(data)
        if summary is None:
            log(f"Warning: skipping incomplete result {path.name}")
            continue
        summary = enrich_run_summary(summary, data)
        results.append(
            {
                "run_file": path.name,
                "summary": summary,
            }
        )

    grouped = {}
    for run in results:
        summary = run["summary"]
        key = (summary["label_noise"], summary["width"])
        grouped.setdefault(key, []).append(summary)

    present_noise_levels = sorted({run["summary"]["label_noise"] for run in results})
    present_seeds = sorted({run["summary"]["seed"] for run in results})
    present_widths = sorted({run["summary"]["width"] for run in results})

    grouped_summary = []
    for (label_noise, width), runs in sorted(grouped.items()):
        test_errs = [run["test_err"] for run in runs]
        q1s = [run["Q1"] for run in runs]
        q2s = [run["Q2"] for run in runs]
        q_sums = [run["Q1_plus_Q2"] for run in runs]
        cluster_ratios = [run["cluster_ratio"] for run in runs]
        intra_dists = [run["intra_dist"] for run in runs]
        inter_dists = [run["inter_dist"] for run in runs]
        effective_ranks = [run["effective_rank"] for run in runs]
        train_accs = [run["train_acc"] for run in runs]

        grouped_summary.append(
            {
                "label_noise": label_noise,
                "width": width,
                "actual_width": runs[0]["actual_width"],
                "num_runs": len(runs),
                "seeds": [run["seed"] for run in runs],
                "mean": {
                    "train_acc": float(np.mean(train_accs)),
                    "test_err": float(np.mean(test_errs)),
                    "Q1": float(np.mean(q1s)),
                    "Q2": float(np.mean(q2s)),
                    "Q1_plus_Q2": float(np.mean(q_sums)),
                    "cluster_ratio": mean_or_none(cluster_ratios),
                    "intra_dist": mean_or_none(intra_dists),
                    "inter_dist": mean_or_none(inter_dists),
                    "effective_rank": mean_or_none(effective_ranks),
                },
                "std": {
                    "train_acc": safe_std(train_accs),
                    "test_err": safe_std(test_errs),
                    "Q1": safe_std(q1s),
                    "Q2": safe_std(q2s),
                    "Q1_plus_Q2": safe_std(q_sums),
                    "cluster_ratio": safe_std_or_none(cluster_ratios),
                    "intra_dist": safe_std_or_none(intra_dists),
                    "inter_dist": safe_std_or_none(inter_dists),
                    "effective_rank": safe_std_or_none(effective_ranks),
                },
                "runs": runs,
            }
        )

    master = {
        "experiment": "double_descent_decomposition_multiseed",
        "description": (
            "ResNet-18 width sweep on CIFAR-10 over multiple label-noise "
            "conditions and seeds. Final metrics are aggregated across seeds "
            "for each (label_noise, width) pair."
        ),
        "config": {
            "label_noise_levels": present_noise_levels,
            "num_epochs": NUM_EPOCHS,
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "seeds": present_seeds,
            "k_values": K_VALUES,
            "widths": present_widths,
        },
        "runs": results,
        "grouped_summary": grouped_summary,
    }

    out_path = os.path.join(RESULTS_DIR, "dd_master.json")
    with open(out_path, "w") as f:
        json.dump(master, f, indent=2)

    log(f"\nAggregated {len(results)} completed runs -> {out_path}")
    log(
        f"\n{'Noise':>7} {'Width':>6} {'Runs':>4} {'TestErr':>10} "
        f"{'Q1':>10} {'Q2':>10}"
    )
    log("-" * 56)
    for row in grouped_summary:
        log(
            f"{row['label_noise']:>7.2f} {row['width']:>6} {row['num_runs']:>4} "
            f"{row['mean']['test_err']:>10.4f} {row['mean']['Q1']:>10.4f} "
            f"{row['mean']['Q2']:>10.4f}"
        )

    return master


# =============================================================================
# CLI
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    launch_parser = subparsers.add_parser("launch", help="Launch the full grid")
    launch_parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2",
        help="Comma-separated GPU ids, e.g. 0,1 or 0,1,2",
    )
    launch_parser.add_argument(
        "--widths",
        type=str,
        default=",".join(str(w) for w in ALL_WIDTHS),
        help="Comma-separated widths (floats allowed)",
    )
    launch_parser.add_argument(
        "--noise-levels",
        type=str,
        default=",".join(str(x) for x in LABEL_NOISE_LEVELS),
        help="Comma-separated label noise fractions",
    )
    launch_parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated random seeds",
    )

    train_parser = subparsers.add_parser("train", help="Train one job")
    train_parser.add_argument("--width", type=float, required=True)
    train_parser.add_argument("--noise", type=float, required=True)
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--gpu", type=int, required=True)

    subparsers.add_parser("aggregate", help="Merge all results into one JSON")

    args = parser.parse_args()

    if args.command == "launch":
        launch(
            gpu_ids=parse_int_list(args.gpus),
            widths=parse_float_list(args.widths),
            noise_levels=parse_float_list(args.noise_levels),
            seeds=parse_int_list(args.seeds),
        )
    elif args.command == "train":
        train_single_job(args.width, args.noise, args.seed, args.gpu)
    elif args.command == "aggregate":
        aggregate()
    else:
        parser.print_help()
