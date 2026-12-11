from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_reg import (
    FFNN,
    apply_activation,
    build_datasets,
    build_loader,
    compute_reg10_loss,
    compute_reg10_strength,
    configure_torch_runtime,
    load_config,
    merge_config_with_defaults,
    parse_reg10_layers,
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
)


CONFIG_PATH = SCRIPT_DIR / "train_reg.yaml"
RESULTS_ROOT = SCRIPT_DIR / "results"
PLOTS_DIR = RESULTS_ROOT / "plots"
NORMAL_COLOR = "#1f77b4"
REG10_COLOR = "#2ca02c"


def get_theory_config(config_path: Path) -> dict[str, Any]:
    root = load_config(config_path)
    if "theory_predictions" not in root:
        print(f"warning: missing 'theory_predictions' section in {config_path}; using built-in defaults", flush=True)
    raw = root.get("theory_predictions", {})
    if not isinstance(raw, dict):
        raise ValueError("theory_predictions must be a mapping")
    base = raw.get("base_config", {})
    if not isinstance(base, dict):
        raise ValueError("theory_predictions.base_config must be a mapping")
    config = merge_config_with_defaults(base)
    config["output_json"] = ""
    return {
        "train_config": config,
        "analysis_train_per_class": int(raw.get("analysis_train_per_class", 200)),
        "analysis_test_per_class": int(raw.get("analysis_test_per_class", 200)),
        "analysis_seed": int(raw.get("analysis_seed", 123)),
        "analysis_batch_size": int(raw.get("analysis_batch_size", 512)),
        "plot_dpi": int(raw.get("plot_dpi", 150)),
        "results_json": str(raw.get("results_json", "results/theory_predictions.json")),
        "plots_dir": str(raw.get("plots_dir", "results/plots")),
        "k_nn": int(raw.get("k_nn", 5)),
        "full_hessian_every": int(raw.get("full_hessian_every", 20)),
        "routing_every": int(raw.get("routing_every", 10)),
        "epoch20_checkpoint": int(raw.get("epoch20_checkpoint", 20)),
        "margin_thresholds": [float(x) for x in raw.get("margin_thresholds", [0.0, 0.1, 0.5, 1.0, 2.0, 5.0])],
        "alignment_profile_thresholds": [
            float(x) for x in raw.get("alignment_profile_thresholds", np.linspace(0.0, 10.0, 50).tolist())
        ],
        "flip_k_values": [int(x) for x in raw.get("flip_k_values", [50, 100, 200, 500])],
        "witness_t_grid": [float(x) for x in raw.get("witness_t_grid", np.logspace(-2, 3, 100).tolist())],
        "hutchinson_samples": int(raw.get("hutchinson_samples", 10)),
        "hessian_subset_size": int(raw.get("hessian_subset_size", 128)),
        "gradient_subset_size": int(raw.get("gradient_subset_size", 256)),
        "hutchinson_seed": int(raw.get("hutchinson_seed", int(raw.get("analysis_seed", 123)) + 17)),
    }


def get_dataset_targets(dataset) -> np.ndarray:
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels, dtype=np.int64)
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    raise ValueError("Unsupported dataset type; could not find labels/targets")


def build_balanced_subset(dataset, per_class: int, seed: int) -> Subset:
    labels = get_dataset_targets(dataset)
    rng = np.random.default_rng(seed)
    indices: list[int] = []
    num_classes = int(labels.max()) + 1
    for cls in range(num_classes):
        cls_idx = np.flatnonzero(labels == cls)
        if cls_idx.size < per_class:
            raise ValueError(f"class {cls} only has {cls_idx.size} samples, need {per_class}")
        chosen = rng.choice(cls_idx, size=per_class, replace=False)
        indices.extend(int(i) for i in chosen.tolist())
    rng.shuffle(indices)
    return Subset(dataset, indices)


def materialize_subset(loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for x, y in loader:
        xs.append(x.to(device, non_blocking=True))
        ys.append(y.to(device, non_blocking=True))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def tensor_batches(x: torch.Tensor, y: torch.Tensor, batch_size: int) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    for start in range(0, x.size(0), batch_size):
        end = min(start + batch_size, x.size(0))
        yield x[start:end], y[start:end]


@torch.no_grad()
def collect_outputs(
    model: FFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    with_logits: bool = True,
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    model.eval()
    logits_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []
    preacts_parts: list[list[torch.Tensor]] | None = None
    acts_parts: list[list[torch.Tensor]] | None = None
    for xb, yb in tensor_batches(x, y, batch_size):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, preacts = model.forward_with_preactivations(xb)
            acts = [apply_activation(z, model.activation) for z in preacts]
        if preacts_parts is None:
            preacts_parts = [[] for _ in preacts]
            acts_parts = [[] for _ in acts]
        for idx, z in enumerate(preacts):
            preacts_parts[idx].append(z.float())
            acts_parts[idx].append(acts[idx].float())
        if with_logits:
            logits_parts.append(logits.float())
        labels_parts.append(yb)
    result: dict[str, torch.Tensor | list[torch.Tensor]] = {
        "labels": torch.cat(labels_parts, dim=0),
        "preacts": [torch.cat(parts, dim=0) for parts in (preacts_parts or [])],
        "acts": [torch.cat(parts, dim=0) for parts in (acts_parts or [])],
    }
    if with_logits:
        result["logits"] = torch.cat(logits_parts, dim=0)
    return result


def compute_preactivations(model: FFNN, x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device, amp_dtype: torch.dtype):
    outputs = collect_outputs(model, x, y, batch_size, device, amp_dtype)
    return outputs["preacts"], outputs["labels"]


def compute_last_layer_sign_codes(model: FFNN, x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device, amp_dtype: torch.dtype):
    preacts, labels = compute_preactivations(model, x, y, batch_size, device, amp_dtype)
    last = preacts[-1]
    sign_codes = torch.where(last > 0, torch.ones_like(last), -torch.ones_like(last))
    return sign_codes, labels


def compute_alignment_per_neuron(
    preacts_last_layer: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int = 10,
) -> dict[str, torch.Tensor]:
    d = preacts_last_layer.size(1)
    gaps = preacts_last_layer.new_full((num_classes, d), float("-inf"))
    for cls in range(num_classes):
        cls_mask = labels == cls
        non_mask = ~cls_mask
        if not torch.any(cls_mask) or not torch.any(non_mask):
            continue
        cls_min = preacts_last_layer[cls_mask].amin(dim=0)
        non_max = preacts_last_layer[non_mask].amax(dim=0)
        valid = (cls_min > 0) & (non_max < 0)
        class_gap = cls_min - non_max
        class_gap = torch.where(valid, class_gap, torch.full_like(class_gap, -1.0))
        gaps[cls] = class_gap
    best_gap, best_class = gaps.max(dim=0)
    is_aligned = best_gap > 0
    per_class_count = torch.bincount(best_class[is_aligned], minlength=num_classes)
    return {
        "best_class": best_class,
        "gap": best_gap,
        "is_aligned": is_aligned,
        "per_class_count": per_class_count,
        "class_gap_matrix": gaps,
    }


def compute_alignment_fraction(
    preacts_last_layer: torch.Tensor,
    labels: torch.Tensor,
    margin_thresholds: list[float],
    num_classes: int = 10,
) -> dict[str, float]:
    alignment = compute_alignment_per_neuron(preacts_last_layer, labels, num_classes=num_classes)
    gap = alignment["gap"].float()
    return {str(threshold): float((gap >= threshold).float().mean().item()) for threshold in margin_thresholds}


def compute_knn_accuracy(sign_codes: torch.Tensor, labels: torch.Tensor, k: int = 5) -> float:
    x_np = (sign_codes > 0).cpu().numpy().astype(np.uint8)
    y_np = labels.cpu().numpy().astype(np.int64)
    # Querying the fitted data returns the sample itself as the nearest neighbor; skipping index 0 yields LOO k-NN.
    neighbors = NearestNeighbors(n_neighbors=k + 1, metric="hamming", algorithm="brute")
    neighbors.fit(x_np)
    indices = neighbors.kneighbors(return_distance=False)
    votes = y_np[indices[:, 1:]]
    preds = np.empty(votes.shape[0], dtype=np.int64)
    for idx, row in enumerate(votes):
        preds[idx] = int(np.bincount(row, minlength=10).argmax())
    return float((preds == y_np).mean())


def augment_representation(h_last: torch.Tensor) -> torch.Tensor:
    ones = torch.ones((h_last.size(0), 1), device=h_last.device, dtype=h_last.dtype)
    return torch.cat([h_last, ones], dim=1)


def compute_ridge_readout_norm_sq(h_last: torch.Tensor, labels: torch.Tensor, lam: float = 1.0e-6, num_classes: int = 10) -> float:
    h_aug = augment_representation(h_last)
    y_onehot = F.one_hot(labels, num_classes=num_classes).float()
    gram = h_aug.T @ h_aug
    reg = lam * torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    rhs = h_aug.T @ y_onehot
    solution = torch.linalg.solve(gram + reg, rhs)
    w_star = solution.T
    return float(w_star.square().sum().item())


def compute_conditioned_hessian_trace(h_last: torch.Tensor, logits: torch.Tensor) -> float:
    h_aug = augment_representation(h_last)
    probs = logits.softmax(dim=1)
    trace_factor = 1.0 - probs.square().sum(dim=1)
    h_sq = h_aug.square().sum(dim=1)
    return float((h_sq * trace_factor).mean().item())


def flatten_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(-1) for tensor in tensors], dim=0)


def compute_full_hessian_trace(
    model: FFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    samples: int,
    subset_size: int = 128,
    seed: int = 0,
) -> float:
    if x.size(0) > subset_size:
        generator = torch.Generator(device=x.device if x.is_cuda else "cpu")
        generator.manual_seed(seed)
        indices = torch.randperm(x.size(0), generator=generator, device=x.device)[:subset_size]
        x = x[indices]
        y = y[indices]
    params = [param for param in model.parameters() if param.requires_grad]
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    estimates: list[torch.Tensor] = []
    generator = torch.Generator(device=x.device if x.is_cuda else "cpu")
    generator.manual_seed(seed)
    for _ in range(samples):
        vectors = [
            torch.randint(0, 2, param.shape, generator=generator, device=param.device, dtype=torch.int64)
            .to(torch.float32)
            .mul_(2.0)
            .sub_(1.0)
            for param in params
        ]
        gv = sum((grad * vec).sum() for grad, vec in zip(grads, vectors))
        hv = torch.autograd.grad(gv, params, retain_graph=True)
        estimates.append(sum((h * v).sum() for h, v in zip(hv, vectors)))
    return float(torch.stack(estimates).mean().item())


def compute_evidence_terms(model: FFNN, h_last: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float, float]:
    beta = float(labels.numel())
    tau = 1.0
    ce = F.cross_entropy(logits, labels).item()
    output_params = torch.cat([model.output_layer.weight.reshape(-1), model.output_layer.bias.reshape(-1)], dim=0)
    output_norm_sq = float(output_params.square().sum().item())
    d_out = float(output_params.numel())
    h_aug = augment_representation(h_last)
    max_h_sq = float(h_aug.square().sum(dim=1).amax().item())
    fit_term = -beta * ce
    norm_term = -(output_norm_sq / (2.0 * tau * tau))
    hessian_term = -(d_out / 2.0) * math.log(beta * max_h_sq * tau * tau + 1.0)
    evidence = fit_term + norm_term + hessian_term
    return evidence, fit_term, norm_term, hessian_term


def evaluate_on_tensors(model: FFNN, x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device, amp_dtype: torch.dtype) -> float:
    outputs = collect_outputs(model, x, y, batch_size, device, amp_dtype, with_logits=True)
    logits = outputs["logits"]
    preds = logits.argmax(dim=1)
    return float((preds == y).float().mean().item())


def separation_gap(alpha_total: float, alpha_per_class: list[float]) -> float:
    if len(alpha_per_class) < 2:
        return float("inf")
    pair_min = min(alpha_per_class[i] + alpha_per_class[j] for i in range(len(alpha_per_class)) for j in range(i + 1, len(alpha_per_class)))
    return float(pair_min - (1.0 - alpha_total))


def compute_active_means(last_preacts: torch.Tensor) -> torch.Tensor:
    acts = F.relu(last_preacts)
    active = acts > 0
    counts = active.sum(dim=0)
    sums = acts.sum(dim=0)
    return torch.where(counts > 0, sums / counts.clamp_min(1), torch.zeros_like(sums))


@torch.no_grad()
def evaluate_last_layer_flips(
    model: FFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    flip_indices: torch.Tensor,
    active_means: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()
    correct = 0
    total = 0
    flip_indices = flip_indices.to(device=device, dtype=torch.long)
    for xb, yb in tensor_batches(x, y, batch_size):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, preacts = model.forward_with_preactivations(xb)
            acts = [apply_activation(z, model.activation) for z in preacts]
            last_z = preacts[-1]
            last_h = acts[-1].clone()
            if flip_indices.numel() > 0:
                z_sel = last_z[:, flip_indices]
                mu = active_means[flip_indices].to(device=last_h.device, dtype=last_h.dtype).unsqueeze(0).expand_as(z_sel)
                flipped = torch.where(z_sel > 0, torch.zeros_like(z_sel), mu)
                last_h[:, flip_indices] = flipped
            logits = model.output_layer(last_h)
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += yb.numel()
    return correct / max(total, 1)


def build_witness_weights(num_classes: int, hidden_dim: int, class_neurons: list[list[int]], t: float) -> torch.Tensor:
    weight = torch.zeros((num_classes, hidden_dim), dtype=torch.float32)
    for cls, neurons in enumerate(class_neurons):
        for neuron in neurons:
            if neuron >= 0:
                weight[cls, neuron] = t
    return weight


@torch.no_grad()
def evaluate_witness(h_last: torch.Tensor, labels: torch.Tensor, class_neurons: list[list[int]], t_grid: list[float]) -> dict[str, Any]:
    best_t = t_grid[0]
    best_acc = -1.0
    curve: list[float] = []
    for t in t_grid:
        weight = build_witness_weights(10, h_last.size(1), class_neurons, t).to(h_last.device)
        logits = h_last @ weight.T
        acc = float((logits.argmax(dim=1) == labels).float().mean().item())
        curve.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_t = t
    return {"best_t": float(best_t), "best_acc": float(best_acc), "curve": curve}


@torch.no_grad()
def evaluate_layer_ablation(
    model: FFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    layer_idx: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    correct = 0
    total = 0
    for xb, yb in tensor_batches(x, y, batch_size):
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            hidden = xb.view(xb.size(0), -1)
            for idx, layer in enumerate(model.hidden_layers):
                z = layer(hidden)
                hidden = apply_activation(z, model.activation)
                if idx == layer_idx:
                    hidden = torch.zeros_like(hidden)
            logits = model.output_layer(hidden)
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += yb.numel()
    return correct / max(total, 1)


def snapshot_model_state(model: FFNN) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def restore_model_state(model: FFNN, state: dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({key: value.to(device) for key, value in state.items()})


def optimizer_state_to_device(state_dict: dict[str, Any], device: torch.device) -> dict[str, Any]:
    converted = deepcopy(state_dict)
    for param_state in converted.get("state", {}).values():
        for key, value in list(param_state.items()):
            if isinstance(value, torch.Tensor):
                param_state[key] = value.to(device)
    return converted


def compute_routing_fraction(
    model: FFNN,
    optimizer_state: dict[str, Any],
    batch: tuple[torch.Tensor, torch.Tensor],
    config: dict[str, Any],
    reg10_strength: float,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    x, y = batch
    probe_model = deepcopy(model).to(device)
    probe_model.train()
    probe_optimizer = SGD(
        probe_model.parameters(),
        lr=float(config["lr"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
    )
    probe_optimizer.load_state_dict(optimizer_state_to_device(optimizer_state, device))
    reg10_layers = parse_reg10_layers(str(config["reg10_layers"]), int(config["depth"])) if bool(config["reg10"]) else []

    def compute_loss_and_last_signs() -> tuple[torch.Tensor, torch.Tensor]:
        logits, preacts = probe_model.forward_with_preactivations(x)
        reg10_loss = torch.zeros((), device=device)
        if bool(config["reg10"]):
            reg10_loss = compute_reg10_loss(
                preacts_by_layer=preacts,
                labels=y,
                layer_indices=reg10_layers,
                tau=float(config["reg10_tau"]),
                eps=float(config["reg10_eps"]),
            )
        loss = F.cross_entropy(logits, y) + reg10_strength * reg10_loss
        return loss, (preacts[-1] > 0)

    probe_optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        loss_before_tensor, gates_before = compute_loss_and_last_signs()
    loss_before = float(loss_before_tensor.detach().item())
    loss_before_tensor.backward()
    probe_optimizer.step()

    probe_model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            loss_full_tensor, gates_after = compute_loss_and_last_signs()
    loss_full = float(loss_full_tensor.item())
    flipped = (gates_before != gates_after).any(dim=0)

    base_state = snapshot_model_state(model)
    stepped_state = snapshot_model_state(probe_model)
    last_idx = probe_model.depth - 1
    hidden_weight_key = f"hidden_layers.{last_idx}.weight"
    hidden_bias_key = f"hidden_layers.{last_idx}.bias"
    output_weight_key = "output_layer.weight"
    if flipped.any():
        current_state = {key: value.clone() for key, value in stepped_state.items()}
        flipped_cpu = flipped.cpu()
        current_state[hidden_weight_key][flipped_cpu] = base_state[hidden_weight_key][flipped_cpu]
        current_state[hidden_bias_key][flipped_cpu] = base_state[hidden_bias_key][flipped_cpu]
        current_state[output_weight_key][:, flipped_cpu] = base_state[output_weight_key][:, flipped_cpu]
        restore_model_state(probe_model, current_state, device)
    probe_model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            loss_noflip_tensor, _ = compute_loss_and_last_signs()
    loss_noflip = float(loss_noflip_tensor.item())

    denom = max(loss_before - loss_full, 1.0e-8)
    return float((loss_noflip - loss_full) / denom)


def dominant_boundary_neurons(last_preacts: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_classes = int(labels.max().item()) + 1
    pos_rates = []
    for cls in range(num_classes):
        cls_mask = labels == cls
        cls_rates = (last_preacts[cls_mask] > 0).float().mean(dim=0)
        pos_rates.append(cls_rates)
    pos_rate_tensor = torch.stack(pos_rates, dim=0)
    dominant_class = pos_rate_tensor.argmax(dim=0)
    minority = torch.minimum(pos_rate_tensor, 1.0 - pos_rate_tensor)
    boundary = minority.max(dim=0).values > 0.2
    return dominant_class, boundary


def random_subset(x: torch.Tensor, y: torch.Tensor, subset_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if x.size(0) <= subset_size:
        return x, y
    generator = torch.Generator(device=x.device if x.is_cuda else "cpu")
    generator.manual_seed(seed)
    indices = torch.randperm(x.size(0), generator=generator, device=x.device)[:subset_size]
    return x[indices], y[indices]


def compute_gradient_alignment_scores(
    model: FFNN,
    x: torch.Tensor,
    y: torch.Tensor,
    subset_size: int = 256,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_sub, y_sub = random_subset(x, y, subset_size, seed)
    logits, preacts = model.forward_with_preactivations(x_sub)
    activations = [apply_activation(z, model.activation) for z in preacts]
    prev_h = activations[-2]
    loss = F.cross_entropy(logits, y_sub)
    grad_w = torch.autograd.grad(loss, model.hidden_layers[-1].weight, retain_graph=False)[0]
    dominant_class, boundary = dominant_boundary_neurons(preacts[-1].detach(), y_sub)
    class_means = []
    for cls in range(10):
        mask = y_sub == cls
        class_means.append(prev_h[mask].mean(dim=0) if mask.any() else torch.zeros_like(prev_h[0]))
    class_means_tensor = torch.stack(class_means, dim=0)
    class_means_tensor = class_means_tensor / class_means_tensor.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
    selected_means = class_means_tensor[dominant_class]
    grad_norm = grad_w.norm(dim=1).clamp_min(1.0e-8)
    alignment = (grad_w * selected_means).sum(dim=1).abs() / grad_norm
    return alignment.detach(), dominant_class.detach(), boundary.detach()


def to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    return value


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_serializable(payload), indent=2) + "\n", encoding="utf-8")


def plot_lines(path: Path, title: str, xlabel: str, ylabel: str, series: list[tuple[str, list[float], list[float], str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5), dpi=150)
    for label, xs, ys, color in series:
        plt.plot(xs, ys, label=label, color=color, linewidth=2)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_bar(path: Path, title: str, xlabel: str, ylabel: str, x_labels: list[str], values_a: list[float], values_b: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xs = np.arange(len(x_labels))
    width = 0.35
    plt.figure(figsize=(8, 5), dpi=150)
    plt.bar(xs - width / 2, values_a, width=width, color=NORMAL_COLOR, label="Normal")
    plt.bar(xs + width / 2, values_b, width=width, color=REG10_COLOR, label="Reg10")
    plt.xticks(xs, x_labels)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def compute_epoch_metrics(
    model: FFNN,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    epoch: int,
    prev_alpha: float | None,
    config: dict[str, Any],
    suite_config: dict[str, Any],
) -> dict[str, Any]:
    outputs_train = collect_outputs(model, train_x, train_y, batch_size, device, amp_dtype)
    outputs_test = collect_outputs(model, test_x, test_y, batch_size, device, amp_dtype)
    preacts = outputs_train["preacts"]
    acts = outputs_train["acts"]
    logits_train = outputs_train["logits"]
    logits_test = outputs_test["logits"]
    last_alignment = compute_alignment_per_neuron(preacts[-1], train_y, num_classes=10)
    total_alpha = float(last_alignment["is_aligned"].float().mean().item())
    per_class_count = last_alignment["per_class_count"].float()
    alpha_per_class = (per_class_count / float(preacts[-1].size(1))).tolist()
    alpha_thresholds = compute_alignment_fraction(preacts[-1], train_y, suite_config["margin_thresholds"], num_classes=10)
    perlayer_alpha = []
    perlayer_knn = []
    for layer_preacts in preacts:
        layer_alignment = compute_alignment_per_neuron(layer_preacts, train_y, num_classes=10)
        perlayer_alpha.append(float(layer_alignment["is_aligned"].float().mean().item()))
        sign_codes = torch.where(layer_preacts > 0, torch.ones_like(layer_preacts), -torch.ones_like(layer_preacts))
        perlayer_knn.append(compute_knn_accuracy(sign_codes, train_y, k=suite_config["k_nn"]))
    readout_norm_sq = compute_ridge_readout_norm_sq(acts[-1], train_y)
    cond_trace = compute_conditioned_hessian_trace(acts[-1], logits_train)
    full_trace = None
    if epoch % suite_config["full_hessian_every"] == 0 or epoch == int(config["epochs"]):
        full_trace = compute_full_hessian_trace(
            model,
            train_x,
            train_y,
            suite_config["hutchinson_samples"],
            subset_size=suite_config["hessian_subset_size"],
            seed=suite_config["hutchinson_seed"] + epoch,
        )
    evidence, fit_term, norm_term, hessian_term = compute_evidence_terms(model, acts[-1], logits_train, train_y)
    delta_alpha = None if prev_alpha is None else total_alpha - prev_alpha
    train_acc = float((logits_train.argmax(dim=1) == train_y).float().mean().item())
    test_acc = float((logits_test.argmax(dim=1) == test_y).float().mean().item())
    return {
        "epoch": epoch,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "pred01_alpha_total": total_alpha,
        "pred01_alpha_per_class": alpha_per_class,
        "pred01_alpha_at_thresholds": alpha_thresholds,
        "pred02_readout_norm_sq": readout_norm_sq,
        "pred03_separation_gap": separation_gap(total_alpha, alpha_per_class),
        "pred08_perlayer_alpha": perlayer_alpha,
        "pred09_perlayer_knn_acc": perlayer_knn,
        "pred12_conditioned_hessian_trace": cond_trace,
        "pred12_full_hessian_trace": full_trace,
        "pred13_evidence_score": evidence,
        "pred14_fit_term": fit_term,
        "pred14_norm_term": norm_term,
        "pred14_hessian_term": hessian_term,
        "pred15_alpha_L": total_alpha,
        "pred16_routing_fraction": None,
        "pred16_delta_alpha": delta_alpha,
        "pred23_min_class_alpha": float(min(alpha_per_class)),
        "pred23_total_alpha": total_alpha,
    }


def final_model_analyses(
    model: FFNN,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    per_epoch_metrics: list[dict[str, Any]],
    epoch20_state: dict[str, torch.Tensor] | None,
    suite_config: dict[str, Any],
) -> dict[str, Any]:
    outputs_train = collect_outputs(model, train_x, train_y, batch_size, device, amp_dtype)
    last_preacts = outputs_train["preacts"][-1]
    h_last_train = outputs_train["acts"][-1]
    outputs_test = collect_outputs(model, test_x, test_y, batch_size, device, amp_dtype)
    h_last_test = outputs_test["acts"][-1]
    alignment = compute_alignment_per_neuron(last_preacts, train_y, num_classes=10)
    gaps = alignment["gap"]
    sorted_desc = torch.argsort(gaps, descending=True)
    sorted_asc = torch.argsort(gaps, descending=False)
    active_means = compute_active_means(last_preacts)

    flip_results = {"K_values": suite_config["flip_k_values"], "aligned_acc": [], "unaligned_acc": [], "random_acc": []}
    rng = np.random.default_rng(suite_config["analysis_seed"])
    all_indices = np.arange(last_preacts.size(1))
    for k in suite_config["flip_k_values"]:
        aligned_idx = sorted_desc[:k]
        unaligned_idx = sorted_asc[:k]
        random_idx = torch.as_tensor(rng.choice(all_indices, size=k, replace=False), device=device)
        flip_results["aligned_acc"].append(evaluate_last_layer_flips(model, test_x, test_y, aligned_idx, active_means, batch_size, device, amp_dtype))
        flip_results["unaligned_acc"].append(evaluate_last_layer_flips(model, test_x, test_y, unaligned_idx, active_means, batch_size, device, amp_dtype))
        flip_results["random_acc"].append(evaluate_last_layer_flips(model, test_x, test_y, random_idx, active_means, batch_size, device, amp_dtype))

    class_gap_matrix = alignment["class_gap_matrix"]
    top1: list[list[int]] = []
    top3: list[list[int]] = []
    for cls in range(10):
        cls_order = torch.argsort(class_gap_matrix[cls], descending=True)
        top1.append([int(cls_order[0].item())])
        top3.append([int(idx.item()) for idx in cls_order[:3]])
    witness_train_1 = evaluate_witness(h_last_train, train_y, top1, suite_config["witness_t_grid"])
    witness_test_1 = evaluate_witness(h_last_test, test_y, top1, suite_config["witness_t_grid"])
    witness_train_3 = evaluate_witness(h_last_train, train_y, top3, suite_config["witness_t_grid"])
    witness_test_3 = evaluate_witness(h_last_test, test_y, top3, suite_config["witness_t_grid"])
    trained_output_norm_sq = float(model.output_layer.weight.square().sum().item() + model.output_layer.bias.square().sum().item())
    witness_norm_sq = 10.0 * (float(witness_test_1["best_t"]) ** 2)

    base_test_acc = per_epoch_metrics[-1]["test_acc"]
    alpha_per_layer = per_epoch_metrics[-1]["pred08_perlayer_alpha"]
    ablated_acc = []
    acc_drop = []
    for layer_idx in range(model.depth):
        acc = evaluate_layer_ablation(model, test_x, test_y, layer_idx, batch_size, device, amp_dtype)
        ablated_acc.append(acc)
        acc_drop.append(base_test_acc - acc)

    pred17 = {
        "became_aligned_mean": None,
        "stayed_unaligned_mean": None,
        "ks_pvalue": None,
    }
    if epoch20_state is not None:
        temp_model = deepcopy(model).to(device)
        restore_model_state(temp_model, epoch20_state, device)
        temp_model.train()
        alignment_scores, _, boundary = compute_gradient_alignment_scores(
            temp_model,
            train_x,
            train_y,
            subset_size=suite_config["gradient_subset_size"],
            seed=suite_config["analysis_seed"] + 200,
        )
        final_is_aligned = alignment["is_aligned"]
        became = alignment_scores[boundary & final_is_aligned]
        stayed = alignment_scores[boundary & (~final_is_aligned)]
        pred17 = {
            "became_aligned_mean": float(became.mean().item()) if became.numel() > 0 else None,
            "stayed_unaligned_mean": float(stayed.mean().item()) if stayed.numel() > 0 else None,
            "ks_pvalue": float(ks_2samp(became.cpu().numpy(), stayed.cpu().numpy()).pvalue) if (became.numel() > 1 and stayed.numel() > 1) else None,
        }

    thresholds = suite_config["alignment_profile_thresholds"]
    alignment_profile = compute_alignment_fraction(last_preacts, train_y, thresholds, num_classes=10)
    return {
        "pred04_targeted_flips": flip_results,
        "pred06_witness": {
            "best_t": witness_test_1["best_t"],
            "witness_test_acc_1neuron": witness_test_1["best_acc"],
            "witness_train_acc_1neuron": witness_train_1["best_acc"],
            "witness_test_acc_3neuron": witness_test_3["best_acc"],
            "witness_train_acc_3neuron": witness_train_3["best_acc"],
            "witness_neurons": top3,
            "t_grid": suite_config["witness_t_grid"],
            "test_curve_1neuron": witness_test_1["curve"],
            "test_curve_3neuron": witness_test_3["curve"],
        },
        "pred07_witness_norm": {
            "trained_output_norm_sq": trained_output_norm_sq,
            "witness_norm_sq": witness_norm_sq,
            "ratio": (trained_output_norm_sq / witness_norm_sq) if witness_norm_sq > 0 else None,
        },
        "pred10_layer_ablation": {
            "layers": list(range(1, model.depth + 1)),
            "alpha_per_layer": alpha_per_layer,
            "acc_after_ablation": ablated_acc,
            "acc_drop": acc_drop,
        },
        "pred17_gradient_alignment": pred17,
        "pred28_alignment_profile": {
            "thresholds": thresholds,
            "alpha_values": [alignment_profile[str(th)] for th in thresholds],
        },
    }


def train_condition(
    condition_name: str,
    train_config: dict[str, Any],
    suite_config: dict[str, Any],
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = merge_config_with_defaults(train_config)
    config["reg10"] = condition_name == "reg10"
    if condition_name == "normal":
        config["reg10_weight"] = 0.0
    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))
    configure_torch_runtime(device)
    amp_dtype = resolve_amp_dtype(config, device)

    full_train_ds, _, input_dim = build_datasets(config)
    train_loader = build_loader(full_train_ds, int(config["batch_size"]), True, int(config["num_workers"]))
    model = FFNN(
        input_dim=input_dim,
        hidden_dim=int(config["hidden_dim"]),
        depth=int(config["depth"]),
        activation=str(config["activation"]),
        num_classes=10,
    ).to(device)
    optimizer = SGD(
        model.parameters(),
        lr=float(config["lr"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = None
    if str(config["scheduler"]).lower() == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(int(config["epochs"]), 1),
            eta_min=float(config["min_lr"]),
        )
    use_amp = (not bool(config["no_amp"])) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dtype == torch.float16))
    reg10_layers = parse_reg10_layers(str(config["reg10_layers"]), int(config["depth"])) if bool(config["reg10"]) else []
    per_epoch: list[dict[str, Any]] = []
    prev_alpha: float | None = None
    epoch20_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        reg10_strength = compute_reg10_strength(epoch, config, bool(config["reg10"]))
        routing_fraction = None
        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if batch_idx == 0 and (epoch % suite_config["routing_every"] == 0 or epoch == int(config["epochs"])):
                routing_fraction = compute_routing_fraction(
                    model,
                    optimizer.state_dict(),
                    (xb.detach().clone(), yb.detach().clone()),
                    config,
                    reg10_strength,
                    device,
                    amp_dtype,
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if bool(config["reg10"]):
                    logits, preacts = model.forward_with_preactivations(xb)
                    reg10_loss = compute_reg10_loss(preacts, yb, reg10_layers, float(config["reg10_tau"]), float(config["reg10_eps"]))
                else:
                    logits = model(xb)
                    reg10_loss = torch.zeros((), device=device)
                loss = F.cross_entropy(logits, yb) + reg10_strength * reg10_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if scheduler is not None:
            scheduler.step()
        if epoch == suite_config["epoch20_checkpoint"]:
            epoch20_state = snapshot_model_state(model)
        should_analyze = (epoch % 5 == 0) or (epoch == int(config["epochs"]))
        if should_analyze:
            metrics = compute_epoch_metrics(
                model=model,
                train_x=train_x,
                train_y=train_y,
                test_x=test_x,
                test_y=test_y,
                batch_size=suite_config["analysis_batch_size"],
                device=device,
                amp_dtype=amp_dtype,
                epoch=epoch,
                prev_alpha=prev_alpha,
                config=config,
                suite_config=suite_config,
            )
            metrics["pred16_routing_fraction"] = routing_fraction
            prev_alpha = float(metrics["pred15_alpha_L"])
            per_epoch.append(metrics)
            print(json.dumps({"condition": condition_name, "epoch": epoch, "test_acc": metrics["test_acc"], "alpha_L": metrics["pred15_alpha_L"]}), flush=True)

    final_only = final_model_analyses(
        model=model,
        train_x=train_x,
        train_y=train_y,
        test_x=test_x,
        test_y=test_y,
        batch_size=suite_config["analysis_batch_size"],
        device=device,
        amp_dtype=amp_dtype,
        per_epoch_metrics=per_epoch,
        epoch20_state=epoch20_state,
        suite_config=suite_config,
    )
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return per_epoch, final_only


def plot_results(results: dict[str, Any], plots_dir: Path) -> None:
    normal_epochs = [entry["epoch"] for entry in results["per_epoch"]["normal"]]
    reg10_epochs = [entry["epoch"] for entry in results["per_epoch"]["reg10"]]
    plot_lines(
        plots_dir / "pred01_alignment_fraction.png",
        "Prediction 1: Alignment Fraction",
        "Epoch",
        "alpha_L",
        [
            ("Normal", normal_epochs, [entry["pred01_alpha_total"] for entry in results["per_epoch"]["normal"]], NORMAL_COLOR),
            ("Reg10", reg10_epochs, [entry["pred01_alpha_total"] for entry in results["per_epoch"]["reg10"]], REG10_COLOR),
        ],
    )
    plot_lines(
        plots_dir / "pred02_readout_norm.png",
        "Prediction 2: Minimum-Norm Readout",
        "Epoch",
        "||W*_out||^2",
        [
            ("Normal", normal_epochs, [entry["pred02_readout_norm_sq"] for entry in results["per_epoch"]["normal"]], NORMAL_COLOR),
            ("Reg10", reg10_epochs, [entry["pred02_readout_norm_sq"] for entry in results["per_epoch"]["reg10"]], REG10_COLOR),
        ],
    )
    plot_lines(
        plots_dir / "pred03_separation_gap.png",
        "Prediction 3: Separation Gap",
        "Epoch",
        "gap",
        [
            ("Normal", normal_epochs, [entry["pred03_separation_gap"] for entry in results["per_epoch"]["normal"]], NORMAL_COLOR),
            ("Reg10", reg10_epochs, [entry["pred03_separation_gap"] for entry in results["per_epoch"]["reg10"]], REG10_COLOR),
        ],
    )

    plt.figure(figsize=(8, 5), dpi=150)
    for label, condition, color in [("aligned", "aligned_acc", "#d62728"), ("unaligned", "unaligned_acc", "#ff7f0e"), ("random", "random_acc", "#7f7f7f")]:
        plt.plot(results["final_only"]["normal"]["pred04_targeted_flips"]["K_values"], results["final_only"]["normal"]["pred04_targeted_flips"][condition], label=f"Normal {label}", color=color, linestyle="-")
        plt.plot(results["final_only"]["reg10"]["pred04_targeted_flips"]["K_values"], results["final_only"]["reg10"]["pred04_targeted_flips"][condition], label=f"Reg10 {label}", color=color, linestyle="--")
    plt.title("Prediction 4: Targeted Gate Flips")
    plt.xlabel("K flipped neurons")
    plt.ylabel("Test accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred04_targeted_flips.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    normal_w = results["final_only"]["normal"]["pred06_witness"]
    reg10_w = results["final_only"]["reg10"]["pred06_witness"]
    plt.plot(normal_w["t_grid"], normal_w["test_curve_1neuron"], color=NORMAL_COLOR, label="Normal 1-neuron")
    plt.plot(reg10_w["t_grid"], reg10_w["test_curve_1neuron"], color=REG10_COLOR, label="Reg10 1-neuron")
    plt.xscale("log")
    plt.title("Prediction 6: Witness Accuracy")
    plt.xlabel("t")
    plt.ylabel("Test accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred06_witness_accuracy.png")
    plt.close()

    plot_bar(
        plots_dir / "pred08_perlayer_alignment.png",
        "Prediction 8: Per-Layer Alignment",
        "Layer",
        "alpha_l",
        [str(i) for i in range(1, 7)],
        results["per_epoch"]["normal"][-1]["pred08_perlayer_alpha"],
        results["per_epoch"]["reg10"][-1]["pred08_perlayer_alpha"],
    )
    plot_bar(
        plots_dir / "pred09_perlayer_knn.png",
        "Prediction 9: Per-Layer Gate k-NN",
        "Layer",
        "k-NN accuracy",
        [str(i) for i in range(1, 7)],
        results["per_epoch"]["normal"][-1]["pred09_perlayer_knn_acc"],
        results["per_epoch"]["reg10"][-1]["pred09_perlayer_knn_acc"],
    )

    plt.figure(figsize=(8, 5), dpi=150)
    plt.scatter(results["final_only"]["normal"]["pred10_layer_ablation"]["alpha_per_layer"], results["final_only"]["normal"]["pred10_layer_ablation"]["acc_drop"], color=NORMAL_COLOR, label="Normal")
    plt.scatter(results["final_only"]["reg10"]["pred10_layer_ablation"]["alpha_per_layer"], results["final_only"]["reg10"]["pred10_layer_ablation"]["acc_drop"], color=REG10_COLOR, label="Reg10")
    plt.title("Prediction 10: Layer Ablation")
    plt.xlabel("alpha_l")
    plt.ylabel("Accuracy drop")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred10_layer_ablation.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(normal_epochs, [entry["pred12_conditioned_hessian_trace"] for entry in results["per_epoch"]["normal"]], color=NORMAL_COLOR, label="Normal conditioned")
    plt.plot(reg10_epochs, [entry["pred12_conditioned_hessian_trace"] for entry in results["per_epoch"]["reg10"]], color=REG10_COLOR, label="Reg10 conditioned")
    plt.plot(normal_epochs, [entry["pred12_full_hessian_trace"] if entry["pred12_full_hessian_trace"] is not None else np.nan for entry in results["per_epoch"]["normal"]], color=NORMAL_COLOR, linestyle="--", label="Normal full")
    plt.plot(reg10_epochs, [entry["pred12_full_hessian_trace"] if entry["pred12_full_hessian_trace"] is not None else np.nan for entry in results["per_epoch"]["reg10"]], color=REG10_COLOR, linestyle="--", label="Reg10 full")
    plt.title("Prediction 12: Hessian Trace")
    plt.xlabel("Epoch")
    plt.ylabel("Trace")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred12_hessian_comparison.png")
    plt.close()

    plot_lines(
        plots_dir / "pred13_evidence_score.png",
        "Prediction 13: Evidence Score",
        "Epoch",
        "F(theta_hid)",
        [
            ("Normal", normal_epochs, [entry["pred13_evidence_score"] for entry in results["per_epoch"]["normal"]], NORMAL_COLOR),
            ("Reg10", reg10_epochs, [entry["pred13_evidence_score"] for entry in results["per_epoch"]["reg10"]], REG10_COLOR),
        ],
    )

    plt.figure(figsize=(8, 5), dpi=150)
    labels = ["fit", "norm", "hessian"]
    normal_final = results["per_epoch"]["normal"][-1]
    reg10_final = results["per_epoch"]["reg10"][-1]
    xs = np.arange(len(labels))
    width = 0.35
    plt.bar(xs - width / 2, [normal_final["pred14_fit_term"], normal_final["pred14_norm_term"], normal_final["pred14_hessian_term"]], width=width, color=NORMAL_COLOR, label="Normal")
    plt.bar(xs + width / 2, [reg10_final["pred14_fit_term"], reg10_final["pred14_norm_term"], reg10_final["pred14_hessian_term"]], width=width, color=REG10_COLOR, label="Reg10")
    plt.xticks(xs, labels)
    plt.title("Prediction 14: Evidence Decomposition")
    plt.xlabel("Term")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred14_evidence_decomp.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    plt.axvspan(5, 15, color="#bbbbbb", alpha=0.2, label="Reg10 ramp window")
    plt.plot(normal_epochs, [entry["pred15_alpha_L"] for entry in results["per_epoch"]["normal"]], color=NORMAL_COLOR, label="Normal")
    plt.plot(reg10_epochs, [entry["pred15_alpha_L"] for entry in results["per_epoch"]["reg10"]], color=REG10_COLOR, label="Reg10")
    plt.title("Prediction 15: Alignment Growth")
    plt.xlabel("Epoch")
    plt.ylabel("alpha_L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred15_alignment_growth.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    for label, condition, color in [("Normal", "normal", NORMAL_COLOR), ("Reg10", "reg10", REG10_COLOR)]:
        xs = [entry["pred16_delta_alpha"] for entry in results["per_epoch"][condition] if entry["pred16_routing_fraction"] is not None and entry["pred16_delta_alpha"] is not None]
        ys = [entry["pred16_routing_fraction"] for entry in results["per_epoch"][condition] if entry["pred16_routing_fraction"] is not None and entry["pred16_delta_alpha"] is not None]
        plt.scatter(xs, ys, color=color, label=label)
    plt.title("Prediction 16: Routing vs Alignment Growth")
    plt.xlabel("Delta alpha_L")
    plt.ylabel("Routing fraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred16_routing_alignment_corr.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    normal_pred17 = results["final_only"]["normal"]["pred17_gradient_alignment"]
    reg10_pred17 = results["final_only"]["reg10"]["pred17_gradient_alignment"]
    plt.bar([0, 1], [normal_pred17["became_aligned_mean"] or 0.0, normal_pred17["stayed_unaligned_mean"] or 0.0], color=NORMAL_COLOR, alpha=0.8, label="Normal")
    plt.bar([3, 4], [reg10_pred17["became_aligned_mean"] or 0.0, reg10_pred17["stayed_unaligned_mean"] or 0.0], color=REG10_COLOR, alpha=0.8, label="Reg10")
    plt.xticks([0, 1, 3, 4], ["N became", "N stayed", "R became", "R stayed"])
    plt.title("Prediction 17: Gradient Alignment")
    plt.ylabel("Mean alignment")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred17_gradient_alignment.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(normal_epochs, [entry["pred23_min_class_alpha"] for entry in results["per_epoch"]["normal"]], color=NORMAL_COLOR, linestyle="--", label="Normal min_c")
    plt.plot(normal_epochs, [entry["pred23_total_alpha"] for entry in results["per_epoch"]["normal"]], color=NORMAL_COLOR, linestyle="-", label="Normal total")
    plt.plot(reg10_epochs, [entry["pred23_min_class_alpha"] for entry in results["per_epoch"]["reg10"]], color=REG10_COLOR, linestyle="--", label="Reg10 min_c")
    plt.plot(reg10_epochs, [entry["pred23_total_alpha"] for entry in results["per_epoch"]["reg10"]], color=REG10_COLOR, linestyle="-", label="Reg10 total")
    plt.title("Prediction 23: Min-Class vs Total Alignment")
    plt.xlabel("Epoch")
    plt.ylabel("Alignment fraction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred23_minclass_vs_total.png")
    plt.close()

    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(results["final_only"]["normal"]["pred28_alignment_profile"]["thresholds"], results["final_only"]["normal"]["pred28_alignment_profile"]["alpha_values"], color=NORMAL_COLOR, label="Normal")
    plt.plot(results["final_only"]["reg10"]["pred28_alignment_profile"]["thresholds"], results["final_only"]["reg10"]["pred28_alignment_profile"]["alpha_values"], color=REG10_COLOR, label="Reg10")
    plt.title("Prediction 28: Alignment Profile")
    plt.xlabel("Margin threshold")
    plt.ylabel("alpha_L(m)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "pred28_alignment_profile.png")
    plt.close()


def main() -> None:
    config_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else CONFIG_PATH
    suite_config = get_theory_config(config_path)
    train_config = suite_config["train_config"]
    device = resolve_device(str(train_config["device"]))
    configure_torch_runtime(device)
    train_ds, test_ds, _ = build_datasets(train_config)
    train_subset = build_balanced_subset(train_ds, suite_config["analysis_train_per_class"], suite_config["analysis_seed"])
    test_subset = build_balanced_subset(test_ds, suite_config["analysis_test_per_class"], suite_config["analysis_seed"] + 1)
    subset_batch_size = suite_config["analysis_batch_size"]
    num_workers = int(train_config["num_workers"])
    train_subset_loader = build_loader(train_subset, subset_batch_size, False, num_workers)
    test_subset_loader = build_loader(test_subset, subset_batch_size, False, num_workers)
    train_x, train_y = materialize_subset(train_subset_loader, device)
    test_x, test_y = materialize_subset(test_subset_loader, device)

    results = {"config": {"normal": deepcopy(train_config), "reg10": deepcopy(train_config)}, "per_epoch": {}, "final_only": {}}
    results["config"]["normal"]["reg10"] = False
    results["config"]["reg10"]["reg10"] = True
    for condition in ["normal", "reg10"]:
        per_epoch, final_only = train_condition(condition, train_config, suite_config, train_x, train_y, test_x, test_y)
        results["per_epoch"][condition] = per_epoch
        results["final_only"][condition] = final_only

    results_json = Path(suite_config["results_json"])
    if not results_json.is_absolute():
        results_json = SCRIPT_DIR / results_json
    plots_dir = Path(suite_config["plots_dir"])
    if not plots_dir.is_absolute():
        plots_dir = SCRIPT_DIR / plots_dir
    save_json(results_json, results)
    plot_results(results, plots_dir)
    print(f"saved theory predictions to {results_json}", flush=True)


if __name__ == "__main__":
    main()
