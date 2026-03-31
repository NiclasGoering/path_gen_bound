"""
Continuous-L2 PAC-Bayes connection experiment for ResNet-18 on CIFAR-10.

This script:
  1. Loads trained CIFAR-10 ResNet-18 checkpoints for several activations /
     corruption settings.
  2. Extracts continuous last-layer representations h(x) from avgpool.
  3. Computes representation margins gamma(x) in L2.
  4. Perturbs weights with Gaussian noise and measures:
       - L2 k-NN accuracy in noisy representation space
       - network accuracy under noisy weights
       - PAC-Bayes held-out bound from noisy k-NN error
       - perturbation-to-margin statistics
  5. Produces a 2-panel publication figure connecting margin to noise tolerance.

Usage:
  python pacc.py --device cuda:0
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CFG = {
    "num_classes": 10,
    "batch_size": 256,
    "num_workers": 4,
    "seed": 42,
    "delta": 0.05,
    "knn_k": 5,
    "noise_samples": 10,
    "noise_sigmas": [
        0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.008,
        0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0,
    ],
    "model_specs": [
        {"name": "relu", "act": "relu", "corruption": 0.0, "label": "ReLU"},
        {"name": "silu", "act": "silu", "corruption": 0.0, "label": "SiLU"},
        {"name": "gelu", "act": "gelu", "corruption": 0.0, "label": "GELU"},
        {"name": "tanh", "act": "tanh", "corruption": 0.0, "label": "tanh"},
        {"name": "relu_cf10", "act": "relu", "corruption": 0.1, "label": "10% corr"},
        {"name": "relu_cf20", "act": "relu", "corruption": 0.2, "label": "20% corr"},
        {"name": "relu_cf40", "act": "relu", "corruption": 0.4, "label": "40% corr"},
    ],
    "colors": {
        "relu": "#e74c3c",
        "silu": "#3498db",
        "gelu": "#2ecc71",
        "tanh": "#9b59b6",
        "relu_cf10": "#f1948a",
        "relu_cf20": "#ec7063",
        "relu_cf40": "#cd6155",
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def configure_torch_for_gpu():
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def autocast_context(device):
    enabled = device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def get_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, act_name="relu"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act1 = get_activation(act_name)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.act2 = get_activation(act_name)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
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


def get_cifar10(corruption_frac=0.0, seed=42):
    norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    tf_test = transforms.Compose([transforms.ToTensor(), norm])

    data_root = repo_root() / "data"
    train_aug = datasets.CIFAR10(data_root, train=True, download=True, transform=tf_train)
    train_det = datasets.CIFAR10(data_root, train=True, download=True, transform=tf_test)
    test_set = datasets.CIFAR10(data_root, train=False, download=True, transform=tf_test)

    if corruption_frac > 0:
        n = len(train_aug)
        rng = np.random.RandomState(seed)
        n_corrupt = int(n * corruption_frac)
        corrupt_idx = rng.choice(n, n_corrupt, replace=False)
        original = np.array(train_aug.targets)
        new_labels = original.copy()
        for idx in corrupt_idx:
            wrong = rng.randint(0, CFG["num_classes"] - 1)
            if wrong >= original[idx]:
                wrong += 1
            new_labels[idx] = wrong
        train_aug.targets = new_labels.tolist()
        train_det.targets = new_labels.tolist()

    return train_aug, train_det, test_set


class AvgPoolFeatureExtractor:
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
    def extract(self, loader):
        self.model.eval()
        self._register()
        feats, logits_all, preds_all, labels_all = [], [], [], []
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with autocast_context(self.device):
                logits = self.model(x)
            feat = self._feat.view(self._feat.size(0), -1)
            feats.append(feat.to(torch.float32))
            logits_all.append(logits.to(torch.float32))
            preds_all.append(logits.argmax(dim=1))
            labels_all.append(y)
        self._remove()
        return (
            torch.cat(feats, dim=0),
            torch.cat(logits_all, dim=0),
            torch.cat(preds_all, dim=0),
            torch.cat(labels_all, dim=0),
        )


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


def majority_vote(topk_labels, num_classes):
    one_hot = torch.nn.functional.one_hot(topk_labels, num_classes=num_classes).to(torch.int32)
    counts = one_hot.sum(dim=1)
    return counts.argmax(dim=1)


@torch.no_grad()
def l2_knn_predict(ref_feats, ref_labels, query_feats, k=5, batch_size=256, num_classes=10):
    ref_norm = (ref_feats * ref_feats).sum(dim=1)
    preds = []
    for start in range(0, query_feats.size(0), batch_size):
        q = query_feats[start:start + batch_size]
        q_norm = (q * q).sum(dim=1, keepdim=True)
        d2 = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats.T)
        d2 = d2.clamp_min_(0.0)
        nn_idx = d2.topk(k=k, largest=False, dim=1).indices
        preds.append(majority_vote(ref_labels[nn_idx], num_classes))
    return torch.cat(preds, dim=0)


@torch.no_grad()
def compute_margins(query_feats, query_labels, ref_feats, ref_labels, batch_size=256):
    ref_norm = (ref_feats * ref_feats).sum(dim=1)
    margins = []
    for start in range(0, query_feats.size(0), batch_size):
        q = query_feats[start:start + batch_size]
        q_labels = query_labels[start:start + batch_size]
        q_norm = (q * q).sum(dim=1, keepdim=True)
        d2 = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats.T)
        d2 = d2.clamp_min_(0.0)
        same_class = q_labels.unsqueeze(1).eq(ref_labels.unsqueeze(0))
        d2.masked_fill_(same_class, float("inf"))
        margins.append(torch.sqrt(d2.min(dim=1).values))
    return torch.cat(margins, dim=0)


def interpolate_logx_crossing(sigmas, ys, threshold):
    for i in range(1, len(sigmas)):
        y0, y1 = ys[i - 1], ys[i]
        if (y0 - threshold) * (y1 - threshold) <= 0 and y0 != y1:
            x0 = math.log10(sigmas[i - 1])
            x1 = math.log10(sigmas[i])
            t = (threshold - y0) / (y1 - y0)
            return 10 ** (x0 + t * (x1 - x0))
    return None


def make_train_loader(train_det, batch_size, num_workers, device):
    return DataLoader(
        train_det,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def load_model(spec, checkpoint_dir, device):
    ckpt_path = checkpoint_dir / f"{spec['act']}_cf{spec['corruption']:.2f}_ep200.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    model = ResNet18(num_classes=CFG["num_classes"], act_name=spec["act"]).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and any(key.startswith("module.") for key in state.keys()):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, ckpt_path


def fixed_split(n, eval_size, seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    eval_idx = perm[:eval_size]
    ref_idx = perm[eval_size:]
    return ref_idx, eval_idx


@torch.no_grad()
def analyze_model(spec, args, train_det, checkpoint_dir, device):
    print(f"[model] {spec['name']}")
    model, ckpt_path = load_model(spec, checkpoint_dir, device)
    loader = make_train_loader(train_det, args.batch_size, args.num_workers, device)

    extractor = AvgPoolFeatureExtractor(model, device)
    clean_feats, clean_logits, clean_preds, labels = extractor.extract(loader)
    clean_acc = float((clean_preds == labels).to(torch.float32).mean().item())

    n = labels.numel()
    eval_size = min(args.eval_size, n)
    ref_idx_cpu, eval_idx_cpu = fixed_split(n, eval_size, args.seed)
    ref_idx = ref_idx_cpu.to(device=device, dtype=torch.long)
    eval_idx = eval_idx_cpu.to(device=device, dtype=torch.long)

    ref_feats = clean_feats.index_select(0, ref_idx)
    eval_feats = clean_feats.index_select(0, eval_idx)
    ref_labels = labels.index_select(0, ref_idx)
    eval_labels = labels.index_select(0, eval_idx)

    clean_knn_preds = l2_knn_predict(
        ref_feats, ref_labels, eval_feats,
        k=args.knn_k, batch_size=args.knn_batch_size, num_classes=CFG["num_classes"],
    )
    clean_knn_acc = float((clean_knn_preds == eval_labels).to(torch.float32).mean().item())
    clean_r_hat = 1.0 - clean_knn_acc
    clean_bound = float(kl_inv_plus(
        clean_r_hat,
        (math.log(1.0 / args.delta) + math.log(eval_feats.size(0) + 1)) / eval_feats.size(0),
    ))

    if args.margin_query_size <= 0 or args.margin_query_size >= n:
        margin_idx = torch.arange(n, device=device)
    elif args.margin_query_size == eval_size:
        margin_idx = eval_idx
    else:
        g = torch.Generator(device="cpu")
        g.manual_seed(args.seed + 17)
        margin_idx = torch.randperm(n, generator=g)[:args.margin_query_size].to(device=device)

    margin_feats = clean_feats.index_select(0, margin_idx)
    margin_labels = labels.index_select(0, margin_idx)
    gamma = compute_margins(
        margin_feats, margin_labels, clean_feats, labels, batch_size=args.margin_batch_size
    )
    gamma_bar = float(gamma.mean().item())

    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    param_names = set(dict(model.named_parameters()).keys())
    sigma_results = []

    for sigma in args.noise_sigmas:
        print(f"  [sigma] {sigma:.4f}")
        agg = Counter()
        for _ in range(args.noise_samples):
            noisy_state = {}
            for key, value in orig_state.items():
                if key in param_names and torch.is_floating_point(value):
                    noisy_state[key] = value + sigma * torch.randn_like(value)
                else:
                    noisy_state[key] = value
            model.load_state_dict(noisy_state)

            noisy_feats, _, noisy_preds, _ = extractor.extract(loader)
            net_acc = float((noisy_preds == labels).to(torch.float32).mean().item())

            noisy_eval = noisy_feats.index_select(0, eval_idx)
            noisy_knn_preds = l2_knn_predict(
                noisy_feats.index_select(0, ref_idx),
                ref_labels,
                noisy_eval,
                k=args.knn_k,
                batch_size=args.knn_batch_size,
                num_classes=CFG["num_classes"],
            )
            knn_acc = float((noisy_knn_preds == eval_labels).to(torch.float32).mean().item())
            r_hat = 1.0 - knn_acc
            bound = float(kl_inv_plus(
                r_hat,
                (math.log(1.0 / args.delta) + math.log(noisy_eval.size(0) + 1)) / noisy_eval.size(0),
            ))

            delta_h = torch.norm(
                noisy_feats.index_select(0, margin_idx) - margin_feats, dim=1
            )
            rho = delta_h / sigma
            ratio = delta_h / gamma.clamp_min(1e-12)
            frac_ratio_gt_1 = float((delta_h > (0.5 * gamma)).to(torch.float32).mean().item())

            agg["knn_acc"] += knn_acc
            agg["net_acc"] += net_acc
            agg["bound"] += bound
            agg["mean_delta_h"] += float(delta_h.mean().item())
            agg["mean_rho"] += float(rho.mean().item())
            agg["mean_ratio"] += float(ratio.mean().item())
            agg["frac_ratio_gt_1"] += frac_ratio_gt_1

            model.load_state_dict(orig_state)

        denom = float(args.noise_samples)
        sigma_results.append({
            "sigma": float(sigma),
            "knn_acc": agg["knn_acc"] / denom,
            "net_acc": agg["net_acc"] / denom,
            "bound": agg["bound"] / denom,
            "mean_delta_h": agg["mean_delta_h"] / denom,
            "mean_rho": agg["mean_rho"] / denom,
            "mean_ratio": agg["mean_ratio"] / denom,
            "frac_ratio_gt_1": agg["frac_ratio_gt_1"] / denom,
        })

    clean_threshold = clean_acc - 0.05
    valid_sigmas = [row["sigma"] for row in sigma_results if row["net_acc"] >= clean_threshold]
    s_star = float(max(valid_sigmas)) if valid_sigmas else 0.0

    critical_sigma = interpolate_logx_crossing(
        [row["sigma"] for row in sigma_results],
        [row["frac_ratio_gt_1"] for row in sigma_results],
        threshold=0.5,
    )

    return {
        "name": spec["name"],
        "label": spec["label"],
        "act": spec["act"],
        "corruption": spec["corruption"],
        "checkpoint": str(ckpt_path),
        "clean_acc": clean_acc,
        "clean_knn_acc": clean_knn_acc,
        "clean_bound": clean_bound,
        "gamma_bar": gamma_bar,
        "s_star": s_star,
        "critical_sigma": critical_sigma,
        "margin_query_size": int(margin_idx.numel()),
        "margin_reference_size": int(n),
        "eval_size": int(eval_idx.numel()),
        "ref_size": int(ref_idx.numel()),
        "sigma_results": sigma_results,
    }


def plot_results(results, out_dir):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "semibold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax0, ax1 = axes

    relu_clean = next(row for row in results["models"] if row["name"] == "relu")
    sigmas = [row["sigma"] for row in relu_clean["sigma_results"]]
    knn_acc = [row["knn_acc"] for row in relu_clean["sigma_results"]]
    net_acc = [row["net_acc"] for row in relu_clean["sigma_results"]]
    frac_ratio = [row["frac_ratio_gt_1"] for row in relu_clean["sigma_results"]]

    ax0.axvspan(sigmas[0], 0.003, color="#d5f5e3", alpha=0.45, zorder=0)
    ax0.axvspan(0.003, 0.03, color="#fcf3cf", alpha=0.55, zorder=0)
    ax0.axvspan(0.03, sigmas[-1], color="#fadbd8", alpha=0.5, zorder=0)
    ax0.plot(sigmas, knn_acc, color=CFG["colors"]["relu"], lw=2.5, label="k-NN accuracy")
    ax0.plot(sigmas, net_acc, color=CFG["colors"]["relu"], lw=2.0, ls=":", label="Network accuracy")
    ax0.plot(sigmas, frac_ratio, color="#5d6d7e", lw=2.0, ls="--", label=r"Frac($\Delta h > \gamma/2$)")

    critical_sigma = relu_clean.get("critical_sigma")
    if critical_sigma is not None:
        ax0.axvline(critical_sigma, color="#34495e", lw=1.5, ls="--")
        ax0.text(
            critical_sigma, 1.04, r"critical $\sigma^*$" "\n" r"$\gamma / \rho$",
            ha="center", va="top", fontsize=9,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.9},
        )

    ax0.text(0.00016, 0.1, "geometry intact", color="#145a32", fontsize=10)
    ax0.text(0.006, 0.1, "transition", color="#7d6608", fontsize=10)
    ax0.text(0.09, 0.1, "geometry destroyed", color="#922b21", fontsize=10)
    ax0.set_xscale("log")
    ax0.set_ylim(0.0, 1.1)
    ax0.set_xlabel(r"Weight noise $\sigma$")
    ax0.set_ylabel("Accuracy / normalized ratio")
    ax0.set_title("Representation stability under weight noise")
    ax0.legend(loc="lower left", frameon=False)

    xs = np.array([row["gamma_bar"] for row in results["models"]], dtype=float)
    ys = np.array([row["s_star"] for row in results["models"]], dtype=float)

    for row in results["models"]:
        color_key = row["name"] if row["name"] in CFG["colors"] else row["act"]
        ax1.scatter(
            row["gamma_bar"], row["s_star"],
            s=80, color=CFG["colors"][color_key], edgecolor="black", linewidth=0.8, zorder=3,
        )
        ax1.annotate(
            row["label"], (row["gamma_bar"], row["s_star"]),
            textcoords="offset points", xytext=(6, 6), fontsize=9,
        )

    coeffs = np.polyfit(xs, ys, deg=1)
    trend_x = np.linspace(xs.min() * 0.95, xs.max() * 1.05, 200)
    trend_y = coeffs[0] * trend_x + coeffs[1]
    y_hat = coeffs[0] * xs + coeffs[1]
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    ax1.plot(trend_x, trend_y, color="#2c3e50", lw=1.8, alpha=0.9)
    ax1.text(
        0.04, 0.95, rf"$R^2 = {r2:.3f}$",
        transform=ax1.transAxes, ha="left", va="top", fontsize=11,
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax1.text(
        0.04, 0.12,
        r"$\bar{\gamma}$ controls both:" "\n"
        r"- Our bound (Q1 small iff margin large)" "\n"
        r"- PAC-Bayes ($s^* \sim \gamma/\rho$)",
        transform=ax1.transAxes, fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9f9", "ec": "#d5dbdb", "alpha": 0.95},
    )
    ax1.set_xlabel(r"Average representation margin $\bar{\gamma}$")
    ax1.set_ylabel(r"PAC-Bayes noise tolerance $s^*$")
    ax1.set_title("Representation margin predicts noise tolerance")

    pdf_path = out_dir / "pac_connection.pdf"
    png_path = out_dir / "pac_connection.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    parser.add_argument("--noise-samples", type=int, default=CFG["noise_samples"])
    parser.add_argument("--eval-size", type=int, default=10000)
    parser.add_argument("--margin-query-size", type=int, default=10000)
    parser.add_argument("--knn-k", type=int, default=CFG["knn_k"])
    parser.add_argument("--knn-batch-size", type=int, default=256)
    parser.add_argument("--margin-batch-size", type=int, default=256)
    parser.add_argument("--delta", type=float, default=CFG["delta"])
    parser.add_argument("--seed", type=int, default=CFG["seed"])
    parser.add_argument(
        "--noise-sigmas",
        type=float,
        nargs="*",
        default=CFG["noise_sigmas"],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_torch_for_gpu()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    script_dir = Path(__file__).resolve().parent
    out_dir = script_dir / "pacc_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = repo_root() / "sign_stability_out" / "checkpoints"

    all_results = {
        "device": str(device),
        "seed": args.seed,
        "delta": args.delta,
        "noise_sigmas": [float(s) for s in args.noise_sigmas],
        "models": [],
    }

    cached_datasets = {}
    for spec in CFG["model_specs"]:
        corruption = spec["corruption"]
        if corruption not in cached_datasets:
            _, train_det, _ = get_cifar10(corruption_frac=corruption, seed=args.seed)
            cached_datasets[corruption] = train_det
        result = analyze_model(spec, args, cached_datasets[corruption], checkpoint_dir, device)
        all_results["models"].append(result)

    results_path = out_dir / "results.json"
    with results_path.open("w") as f:
        json.dump(all_results, f, indent=2)

    plot_results(all_results, out_dir)
    print(f"[done] wrote {results_path}")


if __name__ == "__main__":
    main()
