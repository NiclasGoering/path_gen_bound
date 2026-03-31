"""
Compute representation stability quantities for the PAC-Bayes bridge experiment.

Measures per model:
  - Δ_k(i): k-NN gap  (distance to (k+1)-th NN minus distance to k-th NN)
  - M_F(i): ||J_θ h(x_i)||_F  via small-noise empirical estimator
  - Under Gaussian weight noise at each σ:
        k-NN accuracy, network accuracy, k-NN graph preservation rate,
        mean perturbation norm, perturbation-to-gap ratio
  - Collapse point: σ where k-NN accuracy drops below 90%

Outputs results.json with all quantities needed for plotting.

Usage:
    python compute_stability.py --device cuda:0
    python compute_stability.py --device cuda:0 --checkpoint-dir /path/to/checkpoints
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ─────────────────────────── configuration ───────────────────────────

CFG = {
    "num_classes": 10,
    "epochs": 200,
    "trajectory_epochs": [1, 5, 10, 25, 50, 100, 200],
    "batch_size": 256,
    "num_workers": 4,
    "seed": 42,
    "delta": 0.05,
    "knn_k": 5,
    "train_batch_size": 128,
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "lr_milestones": [60, 120, 160],
    "lr_gamma": 0.2,
    "autocast_dtype": "bf16",
    "noise_mc": 10,           # MC samples per σ for noise curves
    "jac_mc": 20,              # MC samples for Jacobian Frobenius norm estimate
    "jac_sigma": 1e-4,         # small σ used to estimate ||J||_F
    "jac_query_size": 2000,    # how many points to estimate ||J||_F for
    "noise_sigmas": [
        1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3,
        0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0,
    ],
}

CFG["model_specs"] = [
    {"name": "relu",      "family": "cifar_resnet18", "act": "relu", "corruption": 0.0, "label": "ReLU"},
    {"name": "silu",      "family": "cifar_resnet18", "act": "silu", "corruption": 0.0, "label": "SiLU"},
    {"name": "gelu",      "family": "cifar_resnet18", "act": "gelu", "corruption": 0.0, "label": "GELU"},
    {"name": "tanh",      "family": "cifar_resnet18", "act": "tanh", "corruption": 0.0, "label": "tanh"},
    {"name": "relu_cf10", "family": "cifar_resnet18", "act": "relu", "corruption": 0.1, "label": "10% corr"},
    {"name": "relu_cf20", "family": "cifar_resnet18", "act": "relu", "corruption": 0.2, "label": "20% corr"},
    {"name": "relu_cf40", "family": "cifar_resnet18", "act": "relu", "corruption": 0.4, "label": "40% corr"},
    {"name": "ffnn", "family": "ffnn", "label": "FFNN"},
    {"name": "resnet50_pretrained", "family": "pretrained", "pretrained_key": "resnet50", "label": "ResNet-50 (ImageNet)"},
    {"name": "vit_b16_pretrained", "family": "pretrained", "pretrained_key": "vit_b_16", "label": "ViT-B/16 (ImageNet)"},
    {"name": "dinov2_b14_pretrained", "family": "pretrained", "pretrained_key": "dinov2_vitb14", "label": "DINOv2-B/14"},
] + [
    {
        "name": f"relu_traj_ep{epoch}",
        "family": "resnet18_traj",
        "act": "relu",
        "corruption": 0.0,
        "checkpoint_epoch": epoch,
        "label": f"ReLU ep{epoch}",
    }
    for epoch in CFG["trajectory_epochs"]
]


# ─────────────────────────── model ───────────────────────────────────

def get_activation(name):
    return {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}[name]()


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

    def forward_features(self, x):
        """Return (representation, logits)."""
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        h = out.view(out.size(0), -1)       # (B, 512)
        logits = self.fc(h)
        return h, logits

    def forward(self, x):
        _, logits = self.forward_features(x)
        return logits


class FFNN(nn.Module):
    def __init__(self, input_dim=3072, hidden_widths=(1024, 1024, 1024), num_classes=10):
        super().__init__()
        dims = [input_dim, *hidden_widths]
        self.hidden = nn.ModuleList(
            [nn.Linear(dims[idx], dims[idx + 1]) for idx in range(len(hidden_widths))]
        )
        self.classifier = nn.Linear(hidden_widths[-1], num_classes)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, x):
        h = x.view(x.size(0), -1)
        for layer in self.hidden:
            h = F.relu(layer(h))
        logits = self.classifier(h)
        return h, logits

    def forward(self, x):
        _, logits = self.forward_features(x)
        return logits


class TorchvisionResNetFeatureModel(nn.Module):
    def __init__(self, arch, weights):
        super().__init__()
        import torchvision.models as tv_models

        self.backbone = getattr(tv_models, arch)(weights=weights)

    def forward_features(self, x):
        m = self.backbone
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        x = m.avgpool(x)
        h = torch.flatten(x, 1)
        logits = m.fc(h)
        return h, logits

    def forward(self, x):
        _, logits = self.forward_features(x)
        return logits


class TorchvisionViTFeatureModel(nn.Module):
    def __init__(self, arch, weights):
        super().__init__()
        import torchvision.models as tv_models

        self.backbone = getattr(tv_models, arch)(weights=weights)

    def forward_features(self, x):
        m = self.backbone
        x = m._process_input(x)
        n = x.shape[0]
        batch_class_token = m.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = m.encoder(x)
        h = x[:, 0]
        logits = m.heads(h)
        return h, logits

    def forward(self, x):
        _, logits = self.forward_features(x)
        return logits


class DinoV2FeatureModel(nn.Module):
    def __init__(self, arch, num_classes=10):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", arch, pretrained=True)
        self.num_classes = num_classes

    def forward_features(self, x):
        h = self.backbone(x).float()
        logits = h.new_zeros((h.size(0), self.num_classes))
        return h, logits

    def forward(self, x):
        _, logits = self.forward_features(x)
        return logits


# ─────────────────────────── data ────────────────────────────────────

def repo_root():
    return Path(__file__).resolve().parents[2]


def get_cifar10_default_transforms():
    norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    tf_det = transforms.Compose([transforms.ToTensor(), norm])
    return tf_train, tf_det


def get_imagenet_eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def get_cifar10(corruption_frac=0.0, seed=42, train_transform=None, eval_transform=None):
    tf_train, tf_det = get_cifar10_default_transforms()
    if train_transform is not None:
        tf_train = train_transform
    if eval_transform is not None:
        tf_det = eval_transform
    data_root = repo_root() / "data"
    train_aug = datasets.CIFAR10(data_root, train=True, download=True, transform=tf_train)
    train_det = datasets.CIFAR10(data_root, train=True, download=True, transform=tf_det)
    test_set  = datasets.CIFAR10(data_root, train=False, download=True, transform=tf_det)

    if corruption_frac > 0:
        n = len(train_aug)
        rng = np.random.RandomState(seed)
        n_corrupt = int(n * corruption_frac)
        idx = rng.choice(n, n_corrupt, replace=False)
        labels = np.array(train_aug.targets)
        for i in idx:
            wrong = rng.randint(0, CFG["num_classes"] - 1)
            if wrong >= labels[i]:
                wrong += 1
            labels[i] = wrong
        train_aug.targets = labels.tolist()
        train_det.targets = labels.tolist()

    return train_aug, train_det, test_set


def get_analysis_datasets(spec, seed=42):
    family = spec.get("family", "cifar_resnet18")
    if family == "pretrained":
        tf_eval = get_imagenet_eval_transform()
        _, train_det, test_set = get_cifar10(seed=seed, train_transform=tf_eval, eval_transform=tf_eval)
        return train_det, test_set
    _, train_det, test_set = get_cifar10(corruption_frac=spec.get("corruption", 0.0), seed=seed)
    return train_det, test_set


# ─────────────────────────── utilities ───────────────────────────────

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


def spec_family(spec):
    return spec.get("family", "cifar_resnet18")


def checkpoint_path_for_spec(spec, checkpoint_dir, epochs=None):
    family = spec_family(spec)
    epochs = CFG["epochs"] if epochs is None else epochs
    if family in {"cifar_resnet18", "resnet18_traj"}:
        checkpoint_epoch = spec.get("checkpoint_epoch", epochs)
        return checkpoint_dir / f"{spec['act']}_cf{spec.get('corruption', 0.0):.2f}_ep{checkpoint_epoch}.pt"
    if family == "ffnn":
        return checkpoint_dir / f"{spec['name']}_ep{epochs}.pt"
    return None


def get_spec_by_name(name):
    for spec in CFG["model_specs"]:
        if spec["name"] == name:
            return spec
    raise KeyError(f"Unknown model spec: {name}")


def _load_state_dict_into_model(model, ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    for key in ("model_state", "model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    if isinstance(state, dict) and any(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def load_model(spec, checkpoint_dir, device):
    family = spec_family(spec)
    if family in {"cifar_resnet18", "resnet18_traj"}:
        ckpt_path = checkpoint_path_for_spec(spec, checkpoint_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        model = ResNet18(num_classes=CFG["num_classes"], act_name=spec["act"]).to(device)
        model = _load_state_dict_into_model(model, ckpt_path, device)
        return model, str(ckpt_path)

    if family == "ffnn":
        ckpt_path = checkpoint_path_for_spec(spec, checkpoint_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        model = FFNN(num_classes=CFG["num_classes"]).to(device)
        model = _load_state_dict_into_model(model, ckpt_path, device)
        return model, str(ckpt_path)

    if family == "pretrained":
        key = spec["pretrained_key"]
        if key == "resnet50":
            import torchvision.models as tv_models
            model = TorchvisionResNetFeatureModel("resnet50", tv_models.ResNet50_Weights.DEFAULT).to(device)
        elif key == "vit_b_16":
            import torchvision.models as tv_models
            model = TorchvisionViTFeatureModel("vit_b_16", tv_models.ViT_B_16_Weights.DEFAULT).to(device)
        elif key == "dinov2_vitb14":
            model = DinoV2FeatureModel("dinov2_vitb14", num_classes=CFG["num_classes"]).to(device)
        else:
            raise ValueError(f"Unsupported pretrained key: {key}")
        model.eval()
        return model, f"pretrained:{key}"

    raise ValueError(f"Unsupported model family: {family}")


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device):
            logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def train_model(spec, checkpoint_dir, device, epochs=None):
    epochs = CFG["epochs"] if epochs is None else epochs
    ckpt_path = checkpoint_path_for_spec(spec, checkpoint_dir, epochs=epochs)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_path.exists():
        print(f"[train:{spec['name']}] checkpoint exists, skipping {ckpt_path.name}", flush=True)
        return ckpt_path

    if device.type == "cuda":
        configure_torch_for_gpu()

    print(f"[train:{spec['name']}] training on {device} -> {ckpt_path.name}", flush=True)
    train_aug, _, test_set = get_cifar10(corruption_frac=spec["corruption"], seed=CFG["seed"])
    loader = DataLoader(
        train_aug,
        batch_size=CFG["train_batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )

    torch.manual_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG["seed"])
    model = ResNet18(num_classes=CFG["num_classes"], act_name=spec["act"]).to(device)
    optimizer = optim.SGD(
        model.parameters(),
        lr=CFG["lr"],
        momentum=CFG["momentum"],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=CFG["lr_milestones"],
        gamma=CFG["lr_gamma"],
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        scheduler.step()

        if epoch % 50 == 0 or epoch == epochs:
            test_acc = evaluate_classifier(model, test_loader, device)
            print(
                f"[train:{spec['name']}] ep {epoch:03d}/{epochs} "
                f"loss={loss_sum / max(total, 1):.4f} "
                f"train_acc={correct / max(total, 1):.4f} "
                f"test_acc={test_acc:.4f}",
                flush=True,
            )

    torch.save(model.state_dict(), ckpt_path)
    print(f"[train:{spec['name']}] saved {ckpt_path}", flush=True)
    return ckpt_path


def train_resnet18_trajectory(spec, checkpoint_dir, device, epochs=None):
    epochs = CFG["epochs"] if epochs is None else epochs
    save_epochs = [ep for ep in CFG["trajectory_epochs"] if ep <= epochs]
    expected_paths = [
        checkpoint_dir / f"{spec['act']}_cf{spec.get('corruption', 0.0):.2f}_ep{ep}.pt"
        for ep in save_epochs
    ]
    if all(path.exists() for path in expected_paths):
        print(f"[train:trajectory] checkpoints exist, skipping", flush=True)
        return

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        configure_torch_for_gpu()

    print(f"[train:trajectory] training on {device}", flush=True)
    train_aug, _, test_set = get_cifar10(corruption_frac=spec.get("corruption", 0.0), seed=CFG["seed"])
    loader = DataLoader(
        train_aug,
        batch_size=CFG["train_batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )

    torch.manual_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG["seed"])
    model = ResNet18(num_classes=CFG["num_classes"], act_name=spec["act"]).to(device)
    optimizer = optim.SGD(
        model.parameters(),
        lr=CFG["lr"],
        momentum=CFG["momentum"],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=CFG["lr_milestones"],
        gamma=CFG["lr_gamma"],
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        scheduler.step()

        if epoch in save_epochs:
            ckpt_path = checkpoint_dir / f"{spec['act']}_cf{spec.get('corruption', 0.0):.2f}_ep{epoch}.pt"
            torch.save(model.state_dict(), ckpt_path)
            test_acc = evaluate_classifier(model, test_loader, device)
            print(
                f"[train:trajectory] ep {epoch:03d}/{epochs} "
                f"loss={loss_sum / max(total, 1):.4f} "
                f"train_acc={correct / max(total, 1):.4f} "
                f"test_acc={test_acc:.4f}",
                flush=True,
            )


def train_ffnn_model(spec, checkpoint_dir, device, epochs=None):
    epochs = CFG["epochs"] if epochs is None else epochs
    ckpt_path = checkpoint_path_for_spec(spec, checkpoint_dir, epochs=epochs)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_path.exists():
        print(f"[train:{spec['name']}] checkpoint exists, skipping {ckpt_path.name}", flush=True)
        return ckpt_path

    if device.type == "cuda":
        configure_torch_for_gpu()

    print(f"[train:{spec['name']}] training on {device} -> {ckpt_path.name}", flush=True)
    train_aug, _, test_set = get_cifar10(seed=CFG["seed"])
    loader = DataLoader(
        train_aug,
        batch_size=CFG["train_batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=CFG["batch_size"],
        shuffle=False,
        num_workers=CFG["num_workers"],
        pin_memory=(device.type == "cuda"),
        persistent_workers=(CFG["num_workers"] > 0),
    )

    torch.manual_seed(CFG["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG["seed"])
    model = FFNN(num_classes=CFG["num_classes"]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        scheduler.step()

        if epoch % 20 == 0 or epoch == epochs:
            test_acc = evaluate_classifier(model, test_loader, device)
            print(
                f"[train:{spec['name']}] ep {epoch:03d}/{epochs} "
                f"loss={loss_sum / max(total, 1):.4f} "
                f"train_acc={correct / max(total, 1):.4f} "
                f"test_acc={test_acc:.4f}",
                flush=True,
            )

    torch.save(model.state_dict(), ckpt_path)
    print(f"[train:{spec['name']}] saved {ckpt_path}", flush=True)
    return ckpt_path


def ensure_spec_ready(spec, checkpoint_dir, device, epochs=None):
    family = spec_family(spec)
    if family == "pretrained":
        return None
    if family == "ffnn":
        return train_ffnn_model(spec, checkpoint_dir, device, epochs=epochs)
    if family == "resnet18_traj":
        train_resnet18_trajectory(spec, checkpoint_dir, device, epochs=epochs)
        return checkpoint_path_for_spec(spec, checkpoint_dir, epochs=epochs)
    return train_model(spec, checkpoint_dir, device, epochs=epochs)


@torch.no_grad()
def extract_all(model, loader, device):
    """Extract representations, predictions, and labels for entire dataset."""
    feats, preds, labels = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        h, logits = model.forward_features(x)
        feats.append(h.float())
        preds.append(logits.argmax(1))
        labels.append(y.to(device))
    return torch.cat(feats), torch.cat(preds), torch.cat(labels)


def fixed_split(n, eval_size, seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[eval_size:], perm[:eval_size]   # ref_idx, eval_idx


# ─────────────────────────── Δ_k: k-NN gap ──────────────────────────

@torch.no_grad()
def compute_knn_gaps_and_indices(query_feats, ref_feats, k, batch_size=256):
    """
    For each query point, compute:
      - indices of k nearest neighbours in ref set (under ℓ2)
      - Δ_k(i) = d(query_i, (k+1)-th NN) - d(query_i, k-th NN)
      - d_k(i), d_{k+1}(i) themselves

    Returns:
      knn_indices: (n_query, k) LongTensor — indices into ref set
      gaps:        (n_query,) float — Δ_k per query point
      dk:          (n_query,) float — distance to k-th NN
      dk1:         (n_query,) float — distance to (k+1)-th NN
    """
    ref_norm = (ref_feats ** 2).sum(1)
    all_knn_idx = []
    all_gaps = []
    all_dk = []
    all_dk1 = []

    for start in range(0, query_feats.size(0), batch_size):
        q = query_feats[start : start + batch_size]
        q_norm = (q ** 2).sum(1, keepdim=True)
        d2 = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats.T)
        d2.clamp_min_(0.0)
        # we need top-(k+1) smallest distances
        topk_d2, topk_idx = d2.topk(k + 1, largest=False, dim=1)
        topk_d = topk_d2.sqrt()

        dk  = topk_d[:, k - 1]          # distance to k-th NN (0-indexed: k-1)
        dk1 = topk_d[:, k]              # distance to (k+1)-th NN
        gap = dk1 - dk

        all_knn_idx.append(topk_idx[:, :k])
        all_gaps.append(gap)
        all_dk.append(dk)
        all_dk1.append(dk1)

    return (
        torch.cat(all_knn_idx),
        torch.cat(all_gaps),
        torch.cat(all_dk),
        torch.cat(all_dk1),
    )


# ──────────────── M_F: Jacobian Frobenius norm (empirical) ───────────

@torch.no_grad()
def estimate_jacobian_frobenius(model, images, device, sigma=1e-4, mc=20):
    """
    Estimate ||J_θ h(x_i)||_F for each image via small-noise perturbation.

    Under linearisation:  E[||δh||²] = σ² · ||J||_F²
    So:  ||J||_F ≈ sqrt( E[||δh||²] ) / σ

    Args:
        model:  ResNet18 in eval mode
        images: (N, C, H, W) tensor on device
        sigma:  small noise level for estimation
        mc:     number of Monte Carlo noise samples

    Returns:
        jac_frob: (N,) tensor of estimated ||J_θ h(x_i)||_F
    """
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    param_keys = set(dict(model.named_parameters()).keys())

    N = images.size(0)
    # get clean representations
    clean_h, _ = model.forward_features(images)
    clean_h = clean_h.float()

    sum_delta_sq = torch.zeros(N, device=device)

    for _ in range(mc):
        noisy_state = {}
        for key, val in orig_state.items():
            if key in param_keys and val.is_floating_point():
                noisy_state[key] = val + sigma * torch.randn_like(val)
            else:
                noisy_state[key] = val
        model.load_state_dict(noisy_state)

        noisy_h, _ = model.forward_features(images)
        noisy_h = noisy_h.float()
        sum_delta_sq += (noisy_h - clean_h).pow(2).sum(1)   # ||δh_i||²

    model.load_state_dict(orig_state)

    mean_delta_sq = sum_delta_sq / mc   # E[||δh||²]
    jac_frob = mean_delta_sq.sqrt() / sigma
    return jac_frob


def estimate_jacobian_frobenius_batched(model, loader, device, indices,
                                         sigma=1e-4, mc=20, img_batch=64):
    """Run estimate_jacobian_frobenius over selected indices from loader."""
    # first collect the images we need
    all_images = []
    for x, _ in loader:
        all_images.append(x)
    all_images = torch.cat(all_images)  # (n, C, H, W) on CPU

    sel_images = all_images[indices].to(device)

    # process in sub-batches to manage memory
    results = []
    for start in range(0, sel_images.size(0), img_batch):
        batch = sel_images[start : start + img_batch]
        jf = estimate_jacobian_frobenius(model, batch, device, sigma=sigma, mc=mc)
        results.append(jf)
    return torch.cat(results)


# ──────────────── k-NN prediction and graph comparison ───────────────

def majority_vote(topk_labels, num_classes):
    oh = torch.nn.functional.one_hot(topk_labels, num_classes).int()
    return oh.sum(1).argmax(1)


@torch.no_grad()
def knn_predict_with_indices(ref_feats, ref_labels, query_feats, k, num_classes=10, batch_size=256):
    """Return (predictions, knn_indices) where knn_indices is (n_query, k)."""
    ref_norm = (ref_feats ** 2).sum(1)
    all_preds, all_idx = [], []
    for start in range(0, query_feats.size(0), batch_size):
        q = query_feats[start : start + batch_size]
        q_norm = (q ** 2).sum(1, keepdim=True)
        d2 = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats.T)
        d2.clamp_min_(0.0)
        nn_idx = d2.topk(k, largest=False, dim=1).indices
        all_preds.append(majority_vote(ref_labels[nn_idx], num_classes))
        all_idx.append(nn_idx)
    return torch.cat(all_preds), torch.cat(all_idx)


def graph_preservation_rate(clean_idx, noisy_idx):
    """Fraction of query points whose k-NN set is exactly preserved."""
    # sort along k-axis then compare
    c = clean_idx.sort(dim=1).values
    n = noisy_idx.sort(dim=1).values
    return float((c == n).all(dim=1).float().mean().item())


# ──────────────── old quantities (γ) for backwards compatibility ─────

@torch.no_grad()
def compute_margins_gamma(query_feats, query_labels, ref_feats, ref_labels, batch_size=256):
    """Nearest different-class distance γ(x_i)."""
    ref_norm = (ref_feats ** 2).sum(1)
    margins = []
    for start in range(0, query_feats.size(0), batch_size):
        q = query_feats[start : start + batch_size]
        ql = query_labels[start : start + batch_size]
        q_norm = (q ** 2).sum(1, keepdim=True)
        d2 = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_feats.T)
        d2.clamp_min_(0.0)
        same_class = ql.unsqueeze(1).eq(ref_labels.unsqueeze(0))
        d2.masked_fill_(same_class, float("inf"))
        margins.append(d2.min(dim=1).values.sqrt())
    return torch.cat(margins)


# ──────────────── noise sweep ────────────────────────────────────────

@torch.no_grad()
def noise_sweep(model, orig_state, param_keys, loader, device,
                ref_idx, eval_idx, ref_labels, eval_labels,
                clean_knn_idx, clean_eval_feats, eval_gaps, sigmas, k, mc, batch_size=256):
    """
    For each σ, perturb weights mc times and measure:
      - k-NN accuracy (on eval points against ref)
      - network accuracy (on full dataset)
      - k-NN graph preservation rate
      - mean ||δh|| on eval points
    """
    # pre-extract clean eval feats for δh computation
    results_per_sigma = []

    for sigma in sigmas:
        print(f"    σ = {sigma:.4e}", flush=True)
        agg = defaultdict(float)

        for _ in range(mc):
            noisy_state = {}
            for key, val in orig_state.items():
                if key in param_keys and val.is_floating_point():
                    noisy_state[key] = val + sigma * torch.randn_like(val)
                else:
                    noisy_state[key] = val
            model.load_state_dict(noisy_state)

            feats, preds, labels = extract_all(model, loader, device)
            noisy_eval_feats = feats[eval_idx]
            delta_h = (noisy_eval_feats - clean_eval_feats).norm(dim=1)
            mean_dh = float(delta_h.mean().item())
            ratio = delta_h / eval_gaps.clamp(min=1e-12)
            mean_r = float(ratio.mean().item())

            # network accuracy
            net_acc = float((preds == labels).float().mean().item())

            # k-NN accuracy + indices
            noisy_ref  = feats[ref_idx]
            noisy_eval = noisy_eval_feats
            knn_preds, noisy_knn_idx = knn_predict_with_indices(
                noisy_ref, ref_labels, noisy_eval, k,
                num_classes=CFG["num_classes"], batch_size=batch_size,
            )
            knn_acc = float((knn_preds == eval_labels).float().mean().item())

            # graph preservation
            gpr = graph_preservation_rate(clean_knn_idx, noisy_knn_idx)

            agg["knn_acc"]  += knn_acc
            agg["net_acc"]  += net_acc
            agg["graph_pr"] += gpr
            agg["mean_delta_h"] += mean_dh
            agg["mean_ratio"] += mean_r

        d = float(mc)
        results_per_sigma.append({
            "sigma":        float(sigma),
            "knn_acc":      agg["knn_acc"]  / d,
            "net_acc":      agg["net_acc"]  / d,
            "graph_pr":     agg["graph_pr"] / d,
            "mean_delta_h": agg["mean_delta_h"] / d,
            "mean_ratio":   agg["mean_ratio"] / d,
        })

        model.load_state_dict(orig_state)

    return results_per_sigma


# ──────────────── collapse-point interpolation ───────────────────────

def interpolate_collapse(sigmas, accs, threshold=0.90):
    """Interpolate (in log-σ) the σ at which accuracy drops below threshold."""
    for i in range(1, len(sigmas)):
        a0, a1 = accs[i - 1], accs[i]
        if a0 >= threshold > a1:
            x0 = math.log10(sigmas[i - 1])
            x1 = math.log10(sigmas[i])
            t = (threshold - a0) / (a1 - a0)
            return 10 ** (x0 + t * (x1 - x0))
    return None


# ──────────────── per-model analysis ─────────────────────────────────

def analyze_model(spec, args, train_det, checkpoint_dir, device):
    print(f"\n{'='*60}")
    print(f"  Model: {spec['name']}  ({spec['label']})")
    print(f"{'='*60}", flush=True)

    model, ckpt_path = load_model(spec, checkpoint_dir, device)
    loader = DataLoader(
        train_det, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    # ── 1. clean representations ──
    print("  [1/5] Extracting clean representations ...", flush=True)
    feats, preds, labels = extract_all(model, loader, device)
    n = labels.numel()
    clean_acc = float((preds == labels).float().mean().item())

    # ── 2. ref/eval split ──
    eval_size = min(args.eval_size, n // 2)
    ref_idx, eval_idx = fixed_split(n, eval_size, args.seed)
    ref_idx  = ref_idx.to(device)
    eval_idx = eval_idx.to(device)
    ref_feats  = feats[ref_idx]
    eval_feats = feats[eval_idx]
    ref_labels  = labels[ref_idx]
    eval_labels = labels[eval_idx]

    # ── 3. clean k-NN + Δ_k ──
    print("  [2/5] Computing k-NN gaps Δ_k ...", flush=True)
    clean_knn_idx, gaps, dk, dk1 = compute_knn_gaps_and_indices(
        eval_feats, ref_feats, k=args.knn_k, batch_size=args.knn_batch_size,
    )
    clean_knn_preds = majority_vote(
        ref_labels[clean_knn_idx], CFG["num_classes"]
    )
    clean_knn_acc = float((clean_knn_preds == eval_labels).float().mean().item())

    delta_star = float(gaps.min().item())
    delta_mean = float(gaps.mean().item())
    delta_median = float(gaps.median().item())
    delta_p10 = float(gaps.quantile(0.10).item())

    # also compute old γ for comparison
    gamma = compute_margins_gamma(
        eval_feats, eval_labels, ref_feats, ref_labels,
        batch_size=args.knn_batch_size,
    )
    gamma_bar = float(gamma.mean().item())
    gamma_star = float(gamma.min().item())

    # ── 4. Jacobian Frobenius norms ──
    print("  [3/5] Estimating Jacobian Frobenius norms ...", flush=True)
    jac_indices_cpu = eval_idx.cpu()

    jac_frob = estimate_jacobian_frobenius_batched(
        model, loader, device, jac_indices_cpu,
        sigma=args.jac_sigma, mc=args.jac_mc, img_batch=args.jac_img_batch,
    )
    M_F_max  = float(jac_frob.max().item())
    M_F_mean = float(jac_frob.mean().item())
    M_F_p90  = float(jac_frob.quantile(0.90).item())

    # predicted critical noise scale (Theorem)
    # s* ≈ Δ* / (4 M_F)  — but for the plot we'll use mean-based versions too
    n_eval = int(eval_idx.numel())
    log_term = 1.0 + math.sqrt(2.0 * math.log(n_eval / args.delta)) if n_eval > 0 else 1.0
    s_star_thm = delta_star / (4.0 * M_F_max * log_term) if M_F_max > 0 else 0.0
    s_star_formal = gamma_star / (2.0 * M_F_max * log_term) if M_F_max > 0 else 0.0
    s_star_mean = delta_mean / M_F_mean if M_F_mean > 0 else 0.0
    # old quantity for comparison
    rho_bar = M_F_mean   # ρ̄ ≈ M_F_mean under linearisation
    s_star_old_gamma = gamma_bar / rho_bar if rho_bar > 0 else 0.0

    print(f"    Δ*={delta_star:.4f}  Δ̄_k={delta_mean:.4f}  "
          f"M_F_max={M_F_max:.1f}  M_F_mean={M_F_mean:.1f}  "
          f"γ̄={gamma_bar:.4f}", flush=True)
    print(f"    s*(thm)={s_star_thm:.6f}  s*(mean)={s_star_mean:.6f}  "
          f"s*(old γ/ρ)={s_star_old_gamma:.6f}", flush=True)

    # ── 5. noise sweep ──
    print("  [4/5] Noise sweep ...", flush=True)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    param_keys = set(dict(model.named_parameters()).keys())

    sigma_results = noise_sweep(
        model, orig_state, param_keys, loader, device,
        ref_idx, eval_idx, ref_labels, eval_labels,
        clean_knn_idx, eval_feats, gaps, args.noise_sigmas, args.knn_k, args.noise_mc,
        batch_size=args.knn_batch_size,
    )

    # ── 6. collapse points ──
    print("  [5/5] Computing collapse points ...", flush=True)
    sigmas_list = [r["sigma"] for r in sigma_results]
    knn_accs    = [r["knn_acc"] for r in sigma_results]
    net_accs    = [r["net_acc"] for r in sigma_results]
    graph_prs   = [r["graph_pr"] for r in sigma_results]

    collapse_knn_90 = interpolate_collapse(sigmas_list, knn_accs, 0.90)
    collapse_knn_80 = interpolate_collapse(sigmas_list, knn_accs, 0.80)
    collapse_net_90 = interpolate_collapse(sigmas_list, net_accs, 0.90)
    collapse_graph_50 = interpolate_collapse(sigmas_list, graph_prs, 0.50)

    result = {
        "name": spec["name"],
        "label": spec["label"],
        "family": spec_family(spec),
        "act": spec.get("act"),
        "corruption": spec.get("corruption"),
        "checkpoint_epoch": spec.get("checkpoint_epoch"),
        "pretrained_key": spec.get("pretrained_key"),
        "checkpoint": ckpt_path,
        "clean_acc": clean_acc,
        "clean_knn_acc": clean_knn_acc,
        "n_train": n,
        "eval_size": int(eval_idx.numel()),
        "ref_size": int(ref_idx.numel()),
        # new quantities
        "delta_star": delta_star,
        "delta_mean": delta_mean,
        "delta_median": delta_median,
        "delta_p10": delta_p10,
        "M_F_max": M_F_max,
        "M_F_mean": M_F_mean,
        "M_F_p90": M_F_p90,
        "s_star_thm": s_star_thm,           # Δ* / (4 M_F_max)
        "s_star_mean": s_star_mean,          # Δ̄_k / M_F_mean
        # old quantities for comparison
        "gamma_star": gamma_star,
        "gamma_bar": gamma_bar,
        "rho_bar": rho_bar,
        "s_star_formal": s_star_formal,
        "s_star_old": s_star_old_gamma,      # γ̄ / ρ̄
        # collapse points
        "collapse_knn_90": collapse_knn_90,
        "collapse_knn_80": collapse_knn_80,
        "collapse_net_90": collapse_net_90,
        "collapse_graph_50": collapse_graph_50,
        # per-sigma curves
        "sigma_results": sigma_results,
    }

    print(f"  collapse(k-NN 90%)={collapse_knn_90}  "
          f"collapse(graph 50%)={collapse_graph_50}", flush=True)

    return result


# ──────────────── main ───────────────────────────────────────────────

def resolve_out_dir(args):
    script_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir) if args.out_dir else script_dir / "stability_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def resolve_checkpoint_dir(args):
    checkpoint_dir = (Path(args.checkpoint_dir) if args.checkpoint_dir
                      else repo_root() / "sign_stability_out" / "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir


def resolve_device(device_arg):
    return torch.device(device_arg if torch.cuda.is_available() else "cpu")


def resolve_gpu_list(args):
    if args.gpus:
        return args.gpus
    if torch.cuda.is_available():
        return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]
    return ["cpu"]


def build_base_results(args, device_label):
    return {
        "config": {
            "device": device_label,
            "seed": args.seed,
            "delta": args.delta,
            "epochs": args.epochs,
            "knn_k": args.knn_k,
            "eval_size": args.eval_size,
            "noise_mc": args.noise_mc,
            "jac_mc": args.jac_mc,
            "jac_sigma": args.jac_sigma,
            "jac_query_size": args.jac_query_size,
            "noise_sigmas": [float(s) for s in args.noise_sigmas],
        },
        "models": [],
    }


def prepare_artifact(kind, args):
    device = resolve_device(args.device)
    if device.type == "cuda":
        configure_torch_for_gpu()
    checkpoint_dir = resolve_checkpoint_dir(args)
    if kind == "resnet18_traj":
        train_resnet18_trajectory(get_spec_by_name("relu_traj_ep200"), checkpoint_dir, device, epochs=args.epochs)
        return
    if kind == "ffnn":
        train_ffnn_model(get_spec_by_name("ffnn"), checkpoint_dir, device, epochs=args.epochs)
        return
    raise ValueError(f"Unknown prepare target: {kind}")


def run_single_spec(spec, args):
    device = resolve_device(args.device)
    if device.type == "cuda":
        configure_torch_for_gpu()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = resolve_out_dir(args)
    checkpoint_dir = resolve_checkpoint_dir(args)
    ensure_spec_ready(spec, checkpoint_dir, device, epochs=args.epochs)
    train_det, _ = get_analysis_datasets(spec, seed=args.seed)
    result = analyze_model(spec, args, train_det, checkpoint_dir, device)

    per_model_dir = out_dir / "per_model"
    per_model_dir.mkdir(parents=True, exist_ok=True)
    per_model_path = per_model_dir / f"{spec['name']}.json"
    with per_model_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"[saved] {per_model_path}", flush=True)


def trajectory_ready(checkpoint_dir, epochs):
    max_epoch = min(epochs, CFG["epochs"])
    for ep in CFG["trajectory_epochs"]:
        if ep > max_epoch:
            continue
        path = checkpoint_dir / f"relu_cf0.00_ep{ep}.pt"
        if not path.exists():
            return False
    return True


def launch_prepare_process(kind, gpu, args):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--device", gpu,
        "--prepare", kind,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--seed", str(args.seed),
    ]
    if args.checkpoint_dir:
        cmd.extend(["--checkpoint-dir", args.checkpoint_dir])
    if args.out_dir:
        cmd.extend(["--out-dir", args.out_dir])
    print(f"[prepare-launch] {kind} on {gpu}", flush=True)
    return subprocess.Popen(cmd, env=os.environ.copy())


def prepare_shared_artifacts(args, gpu_list):
    checkpoint_dir = resolve_checkpoint_dir(args)
    prep_jobs = []
    if trajectory_ready(checkpoint_dir, args.epochs) is False:
        prep_jobs.append("resnet18_traj")
    ffnn_ckpt = checkpoint_path_for_spec(get_spec_by_name("ffnn"), checkpoint_dir, epochs=args.epochs)
    if not ffnn_ckpt.exists():
        prep_jobs.append("ffnn")
    if not prep_jobs:
        return
    if len(gpu_list) == 1:
        for kind in prep_jobs:
            local_args = argparse.Namespace(**vars(args))
            local_args.device = gpu_list[0]
            prepare_artifact(kind, local_args)
        return

    running = {}
    for idx, kind in enumerate(prep_jobs):
        gpu = gpu_list[min(idx, len(gpu_list) - 1)]
        running[kind] = launch_prepare_process(kind, gpu, args)
    while running:
        for kind, proc in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            if code != 0:
                raise RuntimeError(f"Preparation job {kind} failed with exit code {code}")
            print(f"[prepare-done] {kind}", flush=True)
            del running[kind]
        if running:
            time.sleep(2)


def launch_spec_process(spec, gpu, args):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--device", gpu,
        "--run-spec", spec["name"],
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--eval-size", str(args.eval_size),
        "--knn-k", str(args.knn_k),
        "--knn-batch-size", str(args.knn_batch_size),
        "--noise-mc", str(args.noise_mc),
        "--jac-mc", str(args.jac_mc),
        "--jac-sigma", str(args.jac_sigma),
        "--jac-query-size", str(args.jac_query_size),
        "--jac-img-batch", str(args.jac_img_batch),
        "--delta", str(args.delta),
        "--seed", str(args.seed),
    ]
    if args.checkpoint_dir:
        cmd.extend(["--checkpoint-dir", args.checkpoint_dir])
    if args.out_dir:
        cmd.extend(["--out-dir", args.out_dir])
    if args.noise_sigmas:
        cmd.append("--noise-sigmas")
        cmd.extend(str(s) for s in args.noise_sigmas)

    print(f"[launch] {spec['name']} on {gpu}", flush=True)
    return subprocess.Popen(cmd, env=os.environ.copy())


def collect_results(args, out_dir, gpu_list):
    per_model_dir = out_dir / "per_model"
    all_results = build_base_results(args, ",".join(gpu_list))
    for spec in CFG["model_specs"]:
        per_model_path = per_model_dir / f"{spec['name']}.json"
        if not per_model_path.exists():
            raise FileNotFoundError(f"Missing per-model result: {per_model_path}")
        with per_model_path.open() as f:
            all_results["models"].append(json.load(f))
    out_path = out_dir / "results.json"
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[saved] {out_path}", flush=True)
    return out_path


def run_multi_gpu(args):
    gpu_list = resolve_gpu_list(args)
    out_dir = resolve_out_dir(args)
    print(f"[orchestrator] using devices: {', '.join(gpu_list)}", flush=True)
    prepare_shared_artifacts(args, gpu_list)

    pending = list(CFG["model_specs"])
    running = {}
    try:
        while pending or running:
            while pending and len(running) < len(gpu_list):
                gpu = next(g for g in gpu_list if g not in running)
                spec = pending.pop(0)
                running[gpu] = (spec, launch_spec_process(spec, gpu, args))

            for gpu, (spec, proc) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                if code != 0:
                    raise RuntimeError(f"Job {spec['name']} on {gpu} failed with exit code {code}")
                print(f"[done] {spec['name']} on {gpu}", flush=True)
                del running[gpu]
            if pending or running:
                time.sleep(2)
    except Exception:
        for _, (_, proc) in running.items():
            if proc.poll() is None:
                proc.terminate()
        raise

    out_path = collect_results(args, out_dir, gpu_list)
    print(f"\n{'='*60}")
    print(f"  All done. Results at: {out_path}")
    print(f"{'='*60}")

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", nargs="*", default=None,
                   help="Devices used by the orchestrator, e.g. --gpus cuda:0 cuda:1 cuda:2 cuda:3")
    p.add_argument("--run-spec", type=str, default=None,
                   help="Internal worker mode: train and analyze a single named model spec")
    p.add_argument("--prepare", type=str, default=None,
                   help="Internal worker mode: prepare shared checkpoints")
    p.add_argument("--checkpoint-dir", type=str, default=None,
                   help="Directory with model checkpoints. "
                        "Default: <repo>/sign_stability_out/checkpoints")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Output directory. Default: <script_dir>/stability_out")
    p.add_argument("--epochs", type=int, default=CFG["epochs"])
    p.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    p.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    p.add_argument("--eval-size", type=int, default=10000)
    p.add_argument("--knn-k", type=int, default=CFG["knn_k"])
    p.add_argument("--knn-batch-size", type=int, default=256)
    p.add_argument("--noise-mc", type=int, default=CFG["noise_mc"])
    p.add_argument("--noise-sigmas", type=float, nargs="*", default=CFG["noise_sigmas"])
    p.add_argument("--jac-mc", type=int, default=CFG["jac_mc"])
    p.add_argument("--jac-sigma", type=float, default=CFG["jac_sigma"])
    p.add_argument("--jac-query-size", type=int, default=CFG["jac_query_size"])
    p.add_argument("--jac-img-batch", type=int, default=64)
    p.add_argument("--delta", type=float, default=CFG["delta"])
    p.add_argument("--seed", type=int, default=CFG["seed"])
    return p.parse_args()


def main():
    args = parse_args()
    if args.prepare:
        prepare_artifact(args.prepare, args)
        return
    if args.run_spec:
        run_single_spec(get_spec_by_name(args.run_spec), args)
        return
    run_multi_gpu(args)


if __name__ == "__main__":
    main()
