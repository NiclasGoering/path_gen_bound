"""
ImageNet-Scale Transfer Certification
======================================

Certifies pretrained representations via k-NN decoder bounds
(Proposition 2.2, Eq. 2). The deployed object is the k-NN decoder
itself — no target-task classification head is needed.

All bounds use L2 distance on continuous last-hidden-layer features.
The certificate is fully rigorous: KL concentration on conditionally
i.i.d. Bernoulli indicators, with a union bound over k ∈ K.

SETUP:
  pip install torch torchvision datasets

USAGE:
  python imagenet_transfer_cert.py --device cuda:0 --source both
  python imagenet_transfer_cert.py --device cuda:0 --source cifar_only
  python imagenet_transfer_cert.py --device cuda:0 --source imagenetv2
  python imagenet_transfer_cert.py --eval-only --device cpu
"""

import argparse
import gc
import json
import math
import os
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# =============================================================================
# Config
# =============================================================================
CFG = {
    "K_set": [1, 3, 5, 7, 11, 15, 21],
    "delta": 0.05,
    "seed": 42,
    "save_dir": "imagenet_cert_out",
    "batch_size": 128,
    "num_workers": 4,
    "knn_batch_size": 256,
    "train_frac": 0.8,
    "gpu_feature_buffer_samples": 8192,
}

MODEL_REGISTRY = OrderedDict([
    ("resnet18_random", {
        "display": "ResNet-18 (random)", "params": "11.7M",
        "loader": "torchvision", "arch": "resnet18", "pretrained": False,
        "color": "#bdc3c7", "marker": "x",
    }),
    ("resnet18", {
        "display": "ResNet-18", "params": "11.7M",
        "loader": "torchvision", "arch": "resnet18", "pretrained": True,
        "color": "#e74c3c", "marker": "o",
    }),
    ("resnet50", {
        "display": "ResNet-50", "params": "25.6M",
        "loader": "torchvision", "arch": "resnet50", "pretrained": True,
        "color": "#e67e22", "marker": "s",
    }),
    ("wide_resnet50_2", {
        "display": "WRN-50-2", "params": "68.9M",
        "loader": "torchvision", "arch": "wide_resnet50_2", "pretrained": True,
        "color": "#2ecc71", "marker": "D",
    }),
    ("vit_b_16", {
        "display": "ViT-B/16", "params": "86.6M",
        "loader": "torchvision", "arch": "vit_b_16", "pretrained": True,
        "color": "#9b59b6", "marker": "^",
    }),
    ("vit_l_16", {
        "display": "ViT-L/16", "params": "304M",
        "loader": "torchvision", "arch": "vit_l_16", "pretrained": True,
        "color": "#2c3e50", "marker": "v",
    }),
    ("dinov2_vitb14", {
        "display": "DINOv2-B/14", "params": "86M",
        "loader": "dinov2", "arch": "dinov2_vitb14", "pretrained": True,
        "color": "#1abc9c", "marker": "p",
    }),
    ("dinov2_vitl14", {
        "display": "DINOv2-L/14", "params": "304M",
        "loader": "dinov2", "arch": "dinov2_vitl14", "pretrained": True,
        "color": "#3498db", "marker": "h",
    }),
    ("dinov2_vitg14", {
        "display": "DINOv2-g/14", "params": "1.1B",
        "loader": "dinov2", "arch": "dinov2_vitg14", "pretrained": True,
        "color": "#e74c3c", "marker": "*",
    }),
])

IMAGENET_MODELS = [
    "resnet18_random", "resnet18", "resnet50", "wide_resnet50_2",
    "vit_b_16", "vit_l_16",
    "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14",
]
CIFAR_MODELS = [
    "resnet18_random", "resnet18", "resnet50", "wide_resnet50_2",
    "vit_b_16", "vit_l_16",
    "dinov2_vitb14", "dinov2_vitl14",
]

SMALL_GPU_BUFFER_MODELS = {
    "resnet18_random",
    "resnet18",
    "resnet50",
    "wide_resnet50_2",
    "vit_b_16",
    "dinov2_vitb14",
}


# =============================================================================
# GPU config
# =============================================================================
def configure_gpu():
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


# =============================================================================
# Bound math
# =============================================================================
def kl_bernoulli(q, p):
    """Binary KL divergence kl(q || p)."""
    if q <= 0:
        return -math.log(max(1 - p, 1e-15))
    if q >= 1:
        return -math.log(max(p, 1e-15))
    if p <= 0 or p >= 1:
        return float("inf")
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def kl_inv_plus(q, c, tol=1e-9):
    """Upper inverse: sup{p in [q,1] : kl(q||p) <= c}."""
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


def compute_decoder_bound(R_hat, n_eval, K_size, delta):
    """
    Proposition 2.2, Eq. (2) — decoder-only transfer bound.

    Pr[h^(k)(X) != Y] <= kl_inv_plus(R_hat, c_e)
    where c_e = [log(|K|/delta) + log(n_e + 1)] / n_e

    K_size = |K| = number of k values searched over.
    No metric union bound needed (L2 only).
    """
    c_e = (math.log(K_size / delta) + math.log(n_eval + 1)) / n_eval
    return min(kl_inv_plus(R_hat, c_e), 1.0)


# =============================================================================
# k-NN with deterministic lexicographic tie-breaking
# =============================================================================
def _majority_vote(knn_labels, num_classes):
    """Majority vote with deterministic tie-breaking (lowest class wins)."""
    votes = torch.zeros(
        knn_labels.size(0), num_classes,
        device=knn_labels.device, dtype=torch.int32,
    )
    votes.scatter_add_(
        1, knn_labels,
        torch.ones_like(knn_labels, dtype=torch.int32),
    )
    return votes.argmax(dim=1)


@torch.no_grad()
def knn_predict(ref_feats, ref_labels, query_feats, k, num_classes,
                batch_size=256):
    """
    Batched L2 k-NN on GPU.

    Tie-breaking: distances are computed in float64 with a lexicographic
    perturbation (smaller reference index wins ties). This guarantees
    the tie-breaking rule is fixed and deterministic, as required by
    the theorem.
    """
    n_q = query_feats.shape[0]
    n_ref = ref_feats.shape[0]
    preds = torch.empty(n_q, dtype=torch.long, device=query_feats.device)

    # Cast to float64 for tie-breaking precision
    ref_f = ref_feats.double()
    query_f = query_feats.double()
    ref_norm = (ref_f ** 2).sum(dim=1)

    # Lexicographic tie-breaking: add index * epsilon where epsilon
    # is larger than any rounding error but smaller than any real
    # distance difference that matters.
    # Max squared L2 distance ~ O(dim * max_val^2). For normalised
    # features this is O(dim). Spacing at 1e-12 per index with
    # n_ref < 1e6 gives max offset < 1e-6, well below real distances.
    tie_break = torch.arange(n_ref, device=ref_f.device, dtype=torch.float64) * 1e-12

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        q = query_f[s:e]
        q_norm = (q ** 2).sum(dim=1, keepdim=True)
        dists = q_norm + ref_norm.unsqueeze(0) - 2.0 * (q @ ref_f.T)
        dists = dists + tie_break.unsqueeze(0)

        _, knn_idx = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)
        knn_labels = ref_labels[knn_idx.reshape(-1)].view(e - s, k)
        preds[s:e] = _majority_vote(knn_labels, num_classes)

    return preds


# =============================================================================
# Model loading
# =============================================================================
def load_model(model_key, device):
    """Load model and return (model, transform)."""
    info = MODEL_REGISTRY[model_key]
    loader = info["loader"]
    arch = info["arch"]

    if loader == "torchvision":
        import torchvision.models as tv_models

        if info["pretrained"]:
            weights_map = {
                "resnet18": tv_models.ResNet18_Weights.DEFAULT,
                "resnet50": tv_models.ResNet50_Weights.DEFAULT,
                "wide_resnet50_2": tv_models.Wide_ResNet50_2_Weights.DEFAULT,
                "vit_b_16": tv_models.ViT_B_16_Weights.DEFAULT,
                "vit_l_16": tv_models.ViT_L_16_Weights.DEFAULT,
            }
            weights = weights_map[arch]
            model = getattr(tv_models, arch)(weights=weights)
            transform = weights.transforms()
        else:
            model = getattr(tv_models, arch)(weights=None)
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
                ),
            ])

        model = model.to(device).eval()
        return model, transform

    if loader == "dinov2":
        model = torch.hub.load(
            "facebookresearch/dinov2", arch, pretrained=True
        )
        model = model.to(device).eval()
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            ),
        ])
        return model, transform

    raise ValueError(f"Unknown loader: {loader}")


def should_buffer_features_on_gpu(model_key, device):
    return device.type == "cuda" and model_key in SMALL_GPU_BUFFER_MODELS


# =============================================================================
# Feature extraction — last hidden layer only
# =============================================================================
@torch.no_grad()
def extract_features(model, model_key, dataloader, device, n_total=None):
    """
    Extract last-hidden-layer features (before the classification head).

    Returns: (feats, labels) where feats is (n, D) float32 on CPU.

    Architecture details:
      - ResNet/WRN: output of avgpool, flattened → (B, 512) or (B, 2048)
      - ViT (torchvision): class token from encoder.ln → (B, 768) or (B, 1024)
      - DINOv2: model(x) returns class token directly → (B, D)
    """
    info = MODEL_REGISTRY[model_key]
    loader_type = info["loader"]
    arch = info["arch"]
    model.eval()

    all_feats = []
    all_labels = []
    gpu_feat_chunks = []
    gpu_label_chunks = []
    captured = {}
    hooks = []
    buffer_on_gpu = should_buffer_features_on_gpu(model_key, device)
    buffered_samples = 0

    def flush_gpu_buffers():
        nonlocal buffered_samples
        if not gpu_feat_chunks:
            return
        all_feats.append(torch.cat(gpu_feat_chunks, 0).cpu())
        all_labels.append(torch.cat(gpu_label_chunks, 0).cpu())
        gpu_feat_chunks.clear()
        gpu_label_chunks.clear()
        buffered_samples = 0

    if loader_type == "dinov2":
        pass  # forward returns features directly
    elif "vit" in arch:
        def hook_fn(module, inp, out):
            captured["feat"] = out[:, 0, :].detach()
        hooks.append(model.encoder.ln.register_forward_hook(hook_fn))
    elif "resnet" in arch or "wide_resnet" in arch:
        def hook_post_pool(module, inp, out):
            captured["post_pool"] = out.detach()
        hooks.append(model.avgpool.register_forward_hook(hook_post_pool))
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    n_done = 0
    t0 = time.time()

    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            x, y = batch[0], batch[1]
        else:
            x, y = batch["image"], batch["label"]

        x = x.to(device, non_blocking=True)
        if isinstance(y, torch.Tensor):
            y = y.to(device, non_blocking=True)
        else:
            y = torch.tensor(y, device=device)

        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            if loader_type == "dinov2":
                feats = model(x).float()
            elif "vit" in arch:
                _ = model(x)
                feats = captured["feat"].float()
                captured.clear()
            else:
                _ = model(x)
                feats = captured["post_pool"].float().flatten(1)
                captured.clear()

        if buffer_on_gpu:
            gpu_feat_chunks.append(feats)
            gpu_label_chunks.append(y)
            buffered_samples += x.size(0)
            if buffered_samples >= CFG["gpu_feature_buffer_samples"]:
                flush_gpu_buffers()
        else:
            all_feats.append(feats.cpu())
            all_labels.append(y.cpu())
        n_done += x.size(0)
        del x, y

        if n_total and n_done % max(n_total // 10, 1) < CFG["batch_size"]:
            elapsed = time.time() - t0
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (n_total - n_done) / rate if rate > 0 else 0
            print(f"      {n_done}/{n_total} ({100 * n_done / n_total:.0f}%) "
                  f"- {rate:.0f} img/s - ETA {eta:.0f}s")

    for h in hooks:
        h.remove()

    flush_gpu_buffers()

    feats = torch.cat(all_feats, 0)
    labels = torch.cat(all_labels, 0).long()

    print(f"    Extracted: {feats.shape[0]} samples, {feats.shape[1]}d, "
          f"{time.time() - t0:.1f}s")
    return feats, labels


# =============================================================================
# Dataset loading
# =============================================================================
def load_imagenet_val_streaming(transform, batch_size=128):
    """
    Stream ImageNet val from HuggingFace (zero disk storage for images).
    num_workers=0 to prevent duplicate examples from unsharded streaming.
    """
    from datasets import load_dataset
    from torch.utils.data import IterableDataset

    print("  Loading ImageNet val via HuggingFace streaming...")
    load_kwargs = {
        "path": "ILSVRC/imagenet-1k",
        "split": "validation",
        "streaming": True,
    }
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        load_kwargs["token"] = hf_token

    try:
        ds = load_dataset(**load_kwargs)
    except Exception as e:
        msg = str(e)
        if any(kw in msg.lower() for kw in
               ("gated dataset", "authenticated", "authorization")):
            raise RuntimeError(
                "HuggingFace access required for ILSVRC/imagenet-1k. "
                "Run `hf auth login` and accept terms at "
                "https://huggingface.co/datasets/ILSVRC/imagenet-1k."
            ) from e
        raise

    class HFStreamDataset(IterableDataset):
        def __init__(self, hf_ds, tf):
            self.hf_ds = hf_ds
            self.tf = tf

        def __iter__(self):
            for sample in self.hf_ds:
                img = sample["image"]
                if img.mode != "RGB":
                    img = img.convert("RGB")
                yield self.tf(img), sample["label"]

    loader = DataLoader(
        HFStreamDataset(ds, transform),
        batch_size=batch_size,
        num_workers=0,       # MUST be 0 for unsharded streaming
        pin_memory=True,
    )
    return loader, 50_000, 1000


def load_imagenetv2(transform, batch_size=128, num_workers=4,
                    data_dir="./data"):
    """ImageNet-V2 matched-frequency, ~1.2GB download, no auth."""
    from torchvision.datasets import ImageFolder

    v2_dir = Path(data_dir) / "imagenetv2-matched-frequency-format-val"
    if not v2_dir.exists():
        print("  Downloading ImageNet-V2 (~1.2GB)...")
        import tarfile
        import urllib.request

        urls = [
            ("https://huggingface.co/datasets/vaishaal/ImageNetV2/"
             "resolve/main/imagenetv2-matched-frequency.tar.gz"),
            ("https://huggingface.co/datasets/vaishaal/ImageNetV2/"
             "resolve/main/"
             "imagenetv2-matched-frequency-format-val.tar.gz"),
        ]
        tar_path = Path(data_dir) / "imagenetv2.tar.gz"
        os.makedirs(data_dir, exist_ok=True)
        last_err = None
        for url in urls:
            try:
                urllib.request.urlretrieve(url, tar_path)
                break
            except Exception as e:
                last_err = e
        else:
            raise RuntimeError(
                "Failed to download ImageNet-V2."
            ) from last_err
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(data_dir)
        tar_path.unlink()
        print("  Downloaded and extracted.")

    ds = ImageFolder(str(v2_dir), transform=transform)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return loader, len(ds), 1000


def load_cifar(name, transform, batch_size=128, num_workers=4):
    """Load CIFAR-10 or CIFAR-100 train set."""
    from torchvision import datasets

    if name == "cifar10":
        ds = datasets.CIFAR10(
            "./data", train=True, download=True, transform=transform
        )
        nc = 10
    elif name == "cifar100":
        ds = datasets.CIFAR100(
            "./data", train=True, download=True, transform=transform
        )
        nc = 100
    else:
        raise ValueError(name)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return loader, len(ds), nc


# =============================================================================
# Core evaluation
# =============================================================================
def evaluate_bound(feats, labels, num_classes, device,
                   train_frac=None, seed=None):
    """
    Split features into S_ref / S_eval, run L2 k-NN for each k in K,
    compute decoder bound (Proposition 2.2, Eq. 2).

    Returns dict with best_decoder and all per-k results.
    """
    train_frac = train_frac or CFG["train_frac"]
    seed = seed or CFG["seed"]

    n = feats.shape[0]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_ref = int(n * train_frac)
    n_eval = n - n_ref

    ref_idx = torch.as_tensor(perm[:n_ref], dtype=torch.long)
    eval_idx = torch.as_tensor(perm[n_ref:], dtype=torch.long)

    ref_feats = feats[ref_idx].to(device)
    ref_labels = labels[ref_idx].to(device)
    eval_feats = feats[eval_idx].to(device)
    eval_labels = labels[eval_idx].to(device)

    K_set = CFG["K_set"]
    delta = CFG["delta"]
    bs = CFG["knn_batch_size"]

    best = {"bound": 1.0}
    all_k = []

    for k in K_set:
        knn_preds = knn_predict(
            ref_feats, ref_labels, eval_feats, k, num_classes,
            batch_size=bs,
        )
        R_hat = (knn_preds != eval_labels).float().mean().item()
        bound = compute_decoder_bound(R_hat, n_eval, len(K_set), delta)

        row = {"k": k, "R_hat": R_hat, "bound": bound}
        all_k.append(row)

        if bound < best["bound"]:
            best = {"bound": bound, "R_hat": R_hat, "k": k}

        print(f"      k={k:2d}:  err={100 * R_hat:5.2f}%  "
              f"bound={100 * bound:5.2f}%")

    return {
        "n": n, "n_ref": n_ref, "n_eval": n_eval,
        "dim": feats.shape[1], "num_classes": num_classes,
        "best": best, "all_k": all_k,
    }


# =============================================================================
# Save / load embeddings
# =============================================================================
def save_embeddings(feats, labels, path):
    torch.save({"feats": feats.cpu(), "labels": labels.cpu()}, path)


def load_embeddings(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    # Handle old format with gates/net_preds
    if "feats" not in d:
        raise RuntimeError(f"Unrecognised embedding format at {path}")
    return d["feats"], d["labels"].long()


# =============================================================================
# Main loop
# =============================================================================
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        configure_gpu()

    save_dir = Path(CFG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = save_dir / "embeddings"
    emb_dir.mkdir(exist_ok=True)

    all_results = {}

    # Build task list
    tasks = []
    if args.source in ("hf_stream", "both", "imagenet_all"):
        for m in IMAGENET_MODELS:
            tasks.append((m, "imagenet_val", "hf_stream"))
    if args.source in ("imagenetv2", "both", "imagenet_all"):
        for m in IMAGENET_MODELS:
            tasks.append((m, "imagenetv2", "imagenetv2"))
    if args.source in ("cifar_only", "both", "imagenet_all", "all"):
        for m in CIFAR_MODELS:
            tasks.append((m, "cifar10", "cifar"))
            tasks.append((m, "cifar100", "cifar"))
    if args.source == "all":
        for m in IMAGENET_MODELS:
            tasks.append((m, "imagenet_val", "hf_stream"))
            tasks.append((m, "imagenetv2", "imagenetv2"))
    tasks = list(dict.fromkeys(tasks))

    # Group by model
    model_tasks = defaultdict(list)
    for m, ds, src in tasks:
        model_tasks[m].append((ds, src))

    nc_map = {
        "imagenet_val": 1000, "imagenetv2": 1000,
        "cifar10": 10, "cifar100": 100,
    }

    for model_key, ds_list in model_tasks.items():
        info = MODEL_REGISTRY[model_key]
        print(f"\n{'=' * 70}")
        print(f"  {info['display']} ({info['params']})")
        print(f"{'=' * 70}")

        model, transform = None, None

        for ds_name, ds_source in ds_list:
            result_key = f"{model_key}__{ds_name}"
            emb_path = emb_dir / f"{result_key}.pt"
            print(f"\n  Dataset: {ds_name}")

            feats = labels = None
            num_classes = nc_map.get(ds_name)

            # Try cache
            if args.eval_only or emb_path.exists():
                if emb_path.exists():
                    print(f"    Loading cached embeddings: {emb_path}")
                    try:
                        feats, labels = load_embeddings(emb_path)
                    except Exception as e:
                        print(f"    Cache load failed: {e}")
                        if args.eval_only:
                            continue
                        emb_path.unlink(missing_ok=True)
                        print("    Deleted stale cache; re-extracting.")
                else:
                    print(f"    No cache at {emb_path}, skipping.")
                    continue

            # Extract if needed
            if feats is None:
                if model is None:
                    print("    Loading model...")
                    try:
                        model, transform = load_model(model_key, device)
                    except Exception as e:
                        print(f"    FAILED: {e}")
                        break

                try:
                    if ds_source == "hf_stream":
                        loader, n_total, num_classes = \
                            load_imagenet_val_streaming(
                                transform, CFG["batch_size"])
                    elif ds_source == "imagenetv2":
                        loader, n_total, num_classes = \
                            load_imagenetv2(
                                transform, CFG["batch_size"],
                                CFG["num_workers"])
                    elif ds_source == "cifar":
                        loader, n_total, num_classes = \
                            load_cifar(
                                ds_name, transform, CFG["batch_size"],
                                CFG["num_workers"])
                    else:
                        raise ValueError(ds_source)
                except Exception as e:
                    print(f"    Dataset load failed: {e}")
                    continue

                print("    Extracting features...")
                feats, labels = extract_features(
                    model, model_key, loader, device, n_total=n_total
                )
                save_embeddings(feats, labels, emb_path)
                mb = emb_path.stat().st_size / 1e6
                print(f"    Saved: {emb_path} ({mb:.0f} MB)")

            # Evaluate
            print("    Computing bounds...")
            res = evaluate_bound(feats, labels, num_classes, device)

            all_results[result_key] = {
                "model_key": model_key,
                "model_display": info["display"],
                "model_params": info["params"],
                "dataset": ds_name,
                **res,
            }

            b = res["best"]
            gap = b["bound"] - b["R_hat"]
            nv = "NON-VACUOUS" if b["bound"] < 0.90 else "VACUOUS"
            print(f"\n    *** {info['display']} on {ds_name} ***")
            print(f"    err={100 * b['R_hat']:.2f}%  "
                  f"bound={100 * b['bound']:.2f}%  "
                  f"gap={100 * gap:.1f}pp  "
                  f"k*={b['k']}  [{nv}]")

            del feats, labels
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del model, transform
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save results
    def sanitize(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(save_dir / "results.json", "w") as f:
        json.dump(
            json.loads(json.dumps(all_results, default=sanitize)),
            f, indent=2,
        )
    print(f"\nResults saved to {save_dir / 'results.json'}")

    print_summary(all_results)
    plot_results(all_results, save_dir)
    latex_table(all_results, save_dir)
    return all_results


# =============================================================================
# Summary
# =============================================================================
def print_summary(results):
    print("\n" + "=" * 95)
    print(f"  {'Model':<22s} {'Params':<8s} {'Dataset':<12s} "
          f"{'n_eval':>6s}  {'Err':>7s} {'Bound':>7s} {'Gap':>6s}  "
          f"{'k*':>3s}")
    print("=" * 95)
    for key in sorted(results.keys()):
        r = results[key]
        b = r["best"]
        gap = b["bound"] - b["R_hat"]
        print(f"  {r['model_display']:<22s} {r['model_params']:<8s} "
              f"{r['dataset']:<12s} {r['n_eval']:>6d}  "
              f"{100 * b['R_hat']:>6.1f}% {100 * b['bound']:>6.1f}% "
              f"{100 * gap:>5.1f}pp  {b['k']:>3d}")


# =============================================================================
# LaTeX table
# =============================================================================
def latex_table(results, save_dir):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Transfer decoder certification (L2, $\delta{=}0.05$). "
        r"The $k$-NN decoder in the pretrained representation is "
        r"certified as a standalone classifier with zero target-task "
        r"training. \ref{q:agree} and \ref{q:stable} vanish by "
        r"construction.}",
        r"\label{tab:transfer}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Params & Dataset & Err (\%) & Bound (\%) & "
        r"Gap (pp) \\",
        r"\midrule",
    ]

    for key in sorted(results.keys()):
        r = results[key]
        b = r["best"]
        gap = b["bound"] - b["R_hat"]
        bnd_str = (f"\\textbf{{{100 * b['bound']:.1f}}}"
                   if b["bound"] < 0.10
                   else f"{100 * b['bound']:.1f}")
        lines.append(
            f"  {r['model_display']} & {r['model_params']} & "
            f"{r['dataset'].replace('_', '-')} & "
            f"{100 * b['R_hat']:.1f} & {bnd_str} & "
            f"{100 * gap:.1f} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)
    out = Path(save_dir) / "transfer_table.tex"
    out.write_text(tex)
    print(f"\nLaTeX table saved to {out}")


# =============================================================================
# Plotting
# =============================================================================
def plot_results(results, save_dir):
    save_dir = Path(save_dir)

    # --- Scatter: bound vs error ---
    fig, ax = plt.subplots(figsize=(7, 7))
    for key, r in sorted(results.items()):
        info = MODEL_REGISTRY.get(r["model_key"], {})
        b = r["best"]
        ax.scatter(
            100 * b["R_hat"], 100 * b["bound"],
            c=info.get("color", "gray"),
            marker=info.get("marker", "o"),
            s=120, edgecolors="black", linewidth=0.6, zorder=3,
        )

    ax.plot([0, 100], [0, 100], "k--", alpha=0.3, label="bound = error")
    ax.axhline(90, color="gray", ls=":", lw=0.8, alpha=0.5)
    ax.text(1, 92, "vacuous", fontsize=9, color="gray")
    ax.set_xlabel("k-NN error (%)", fontsize=13)
    ax.set_ylabel("Certified bound (%)", fontsize=13)
    ax.set_title("Transfer Decoder Certification", fontsize=13,
                 fontweight="bold")
    ax.set_xlim(-1, 105)
    ax.set_ylim(-1, 105)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    seen = set()
    legend_els = []
    for key, r in sorted(results.items()):
        mk = r["model_key"]
        if mk in seen:
            continue
        seen.add(mk)
        info = MODEL_REGISTRY.get(mk, {})
        legend_els.append(Line2D(
            [0], [0], marker=info.get("marker", "o"), color="w",
            markerfacecolor=info.get("color", "gray"), markersize=9,
            markeredgecolor="black", markeredgewidth=0.5,
            label=info.get("display", mk),
        ))
    ax.legend(handles=legend_els, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(save_dir / "scatter.pdf", bbox_inches="tight", dpi=200)
    fig.savefig(save_dir / "scatter.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved scatter plot to {save_dir / 'scatter.pdf'}")

    # --- Bar chart per dataset ---
    datasets = sorted(set(r["dataset"] for r in results.values()))
    if not datasets:
        return
    n_ds = len(datasets)
    fig, axes = plt.subplots(
        1, n_ds, figsize=(4.5 * n_ds, 5.5), sharey=True, squeeze=False
    )
    axes = axes[0]

    for di, ds_name in enumerate(datasets):
        ax = axes[di]
        ds_res = [(k, v) for k, v in sorted(results.items())
                  if v["dataset"] == ds_name]
        names = [r["model_display"] for _, r in ds_res]
        errs = [100 * r["best"]["R_hat"] for _, r in ds_res]
        bnds = [100 * r["best"]["bound"] for _, r in ds_res]
        colors = [MODEL_REGISTRY.get(r["model_key"], {}).get("color", "gray")
                  for _, r in ds_res]

        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w / 2, errs, w, color=colors, alpha=0.5,
               edgecolor="white", linewidth=0.5, label="k-NN error")
        ax.bar(x + w / 2, bnds, w, color=colors, alpha=1.0,
               edgecolor="white", linewidth=0.5, label="Bound")

        for i in range(len(names)):
            ax.text(x[i] + w / 2, bnds[i] + 0.5,
                    f"{bnds[i]:.1f}", ha="center", va="bottom",
                    fontsize=6, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("%" if di == 0 else "", fontsize=12)
        nc = ds_res[0][1]["num_classes"] if ds_res else "?"
        ax.set_title(f"{ds_name} ({nc} classes)", fontsize=11,
                     fontweight="bold")
        ax.set_ylim(0, 110)
        ax.axhline(90, color="gray", ls=":", lw=0.8, alpha=0.5)
        ax.grid(axis="y", alpha=0.2)
        if di == 0:
            ax.legend(fontsize=7)

    fig.suptitle("Transfer Decoder Certification (L2, zero fine-tuning)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_dir / "bars.pdf", bbox_inches="tight", dpi=200)
    fig.savefig(save_dir / "bars.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved bar chart to {save_dir / 'bars.pdf'}")


# =============================================================================
# Entry
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transfer decoder certification (L2, Prop. 2.2 Eq. 2)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source", default="both",
                        choices=["hf_stream", "imagenetv2", "cifar_only",
                                 "both", "all"])
    parser.add_argument("--eval-only", action="store_true",
                        help="Evaluate from cached embeddings only")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Override model list")
    args = parser.parse_args()

    if args.models:
        IMAGENET_MODELS[:] = [m for m in args.models
                              if m in MODEL_REGISTRY]
        CIFAR_MODELS[:] = [m for m in args.models
                           if m in MODEL_REGISTRY]

    run(args)
