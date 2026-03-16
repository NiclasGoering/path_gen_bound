from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from FFNN_reg.models import ForwardArtifacts, SVHNFFNN


SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
INPUT_DIM = 3 * 32 * 32
NUM_CLASSES = 10
KL_TEMPERATURE = 2.0
EPS = 1e-8


@dataclass
class RoundMetrics:
    condition: str
    round_idx: int
    stage: str
    widths: list[int]
    param_count: int
    fraction_pruned_neurons: float
    fraction_pruned_params: float
    val_acc: float
    val_gate_knn_final: float
    val_gate_knn_spine: float
    test_accuracy: float
    test_error: float
    test_gate_knn_final: float
    test_gate_knn_spine: float


@dataclass
class CandidateInfo:
    layer_idx: int
    local_idx: int
    entropy: float
    tgi: float
    redundancy: float
    unique_score: float
    normalized_unique_score: float
    locked: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVHN global unique-TGIP pruning experiment")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--analysis-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--analysis-size", type=int, default=12000)
    parser.add_argument("--bank-size", type=int, default=20000)
    parser.add_argument("--knn-k", type=int, default=15)
    parser.add_argument("--knn-chunk-size", type=int, default=1024)
    parser.add_argument("--mi-chunk-size", type=int, default=256)
    parser.add_argument("--val-train-size", type=int, default=45000)

    parser.add_argument("--epochs", type=int, default=None, help="Deprecated alias for --teacher-epochs")
    parser.add_argument("--lr", type=float, default=None, help="Deprecated alias for --teacher-lr")
    parser.add_argument("--weight-decay", type=float, default=None, help="Deprecated alias for --teacher-weight-decay")
    parser.add_argument("--teacher-epochs", type=int, default=40)
    parser.add_argument("--teacher-lr", type=float, default=1e-3)
    parser.add_argument("--teacher-weight-decay", type=float, default=5e-4)
    parser.add_argument("--teacher-label-smoothing", type=float, default=0.05)
    parser.add_argument("--teacher-scheduler", choices=["none", "cosine", "step"], default="cosine")
    parser.add_argument("--teacher-step-size", type=int, default=15)
    parser.add_argument("--teacher-gamma", type=float, default=0.3)
    parser.add_argument("--teacher-extra-finetune-epochs", type=int, default=3)
    parser.add_argument("--augment", action="store_true")

    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--finetune-lr", type=float, default=5e-4)
    parser.add_argument("--lambda-kl", type=float, default=1.0)
    parser.add_argument("--lambda-gate", type=float, default=0.5)

    parser.add_argument("--prune-rounds", type=int, default=50)
    parser.add_argument("--control-rounds", type=int, default=None)
    parser.add_argument("--global-prune-fraction", type=float, default=0.1)
    parser.add_argument("--max-remove-per-layer", type=int, default=None)
    parser.add_argument("--min-width", type=int, default=25)
    parser.add_argument("--entropy-threshold", type=float, default=0.1)
    parser.add_argument("--lambda-red", type=float, default=0.25)
    parser.add_argument("--target-mode", choices=["last2", "all_downstream"], default="last2")
    parser.add_argument("--final-target-mode", choices=["labels", "teacher_logits"], default="labels")
    parser.add_argument("--redundancy-mode", choices=["mi", "corr"], default="mi")

    parser.add_argument("--max-val-acc-drop", type=float, default=0.1)
    parser.add_argument("--max-val-gateknn-drop", type=float, default=0.1)
    parser.add_argument("--patience-rounds", type=int, default=1)
    parser.add_argument("--save-every-round", action="store_true")
    return parser.parse_args()


def resolve_legacy_args(args: argparse.Namespace) -> None:
    if args.epochs is not None:
        args.teacher_epochs = args.epochs
    if args.lr is not None:
        args.teacher_lr = args.lr
    if args.weight_decay is not None:
        args.teacher_weight_decay = args.weight_decay
    if args.control_rounds is None:
        args.control_rounds = args.prune_rounds


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def build_datasets(args: argparse.Namespace) -> dict[str, object]:
    train_transforms: list[Any] = []
    if args.augment:
        train_transforms.extend(
            [
                transforms.RandomCrop(32, padding=2),
            ]
        )
    train_transforms.extend([transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)])
    eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(SVHN_MEAN, SVHN_STD)])
    train_transform = transforms.Compose(train_transforms)

    train_ds_aug = datasets.SVHN(root=args.data_root, split="train", transform=train_transform, download=True)
    train_ds_eval = datasets.SVHN(root=args.data_root, split="train", transform=eval_transform, download=True)
    test_ds = datasets.SVHN(root=args.data_root, split="test", transform=eval_transform, download=True)

    total_train = len(train_ds_eval)
    if not (0 < args.val_train_size < total_train):
        raise ValueError(f"--val-train-size must be in [1, {total_train - 1}]")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(total_train)
    train_indices = perm[: args.val_train_size].tolist()
    val_indices = perm[args.val_train_size :].tolist()
    analysis_indices = train_indices[: min(args.analysis_size, len(train_indices))]
    bank_indices = train_indices[: min(args.bank_size, len(train_indices))]

    train_subset = Subset(train_ds_aug, train_indices)
    train_eval_subset = Subset(train_ds_eval, train_indices)
    val_subset = Subset(train_ds_eval, val_indices)
    analysis_subset = Subset(train_ds_eval, analysis_indices)
    bank_subset = Subset(train_ds_eval, bank_indices)

    return {
        "train_loader": make_loader(train_subset, args.batch_size, True, args.num_workers, args.seed),
        "train_eval_loader": make_loader(train_eval_subset, args.eval_batch_size, False, args.num_workers, args.seed),
        "val_loader": make_loader(val_subset, args.eval_batch_size, False, args.num_workers, args.seed),
        "test_loader": make_loader(test_ds, args.eval_batch_size, False, args.num_workers, args.seed),
        "analysis_loader": make_loader(analysis_subset, args.analysis_batch_size, False, args.num_workers, args.seed),
        "bank_loader": make_loader(bank_subset, args.analysis_batch_size, False, args.num_workers, args.seed),
    }


def get_hidden_widths(model: nn.Module) -> list[int]:
    return [int(layer.out_features) for layer in model.hidden_layers]


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def count_hidden_neurons(model: nn.Module) -> int:
    return sum(get_hidden_widths(model))


def build_model_from_widths(widths: Sequence[int], num_classes: int = NUM_CLASSES) -> SVHNFFNN:
    model = SVHNFFNN(input_dim=INPUT_DIM, hidden_dim=int(widths[0]), depth=len(widths), num_classes=num_classes)
    hidden_layers: list[nn.Linear] = []
    prev_dim = INPUT_DIM
    for width in widths:
        layer = nn.Linear(prev_dim, int(width))
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
        hidden_layers.append(layer)
        prev_dim = int(width)
    model.hidden_layers = nn.ModuleList(hidden_layers)
    model.output_layer = nn.Linear(int(widths[-1]), num_classes)
    nn.init.xavier_normal_(model.output_layer.weight)
    nn.init.zeros_(model.output_layer.bias)
    model.hidden_widths = list(map(int, widths))
    return model


def clone_model(model: nn.Module, device: torch.device) -> nn.Module:
    copy_model = build_model_from_widths(get_hidden_widths(model)).to(device)
    copy_model.load_state_dict({key: value.detach().clone() for key, value in model.state_dict().items()})
    return copy_model


def save_checkpoint(
    path: Path,
    model: nn.Module,
    lineage: Sequence[torch.Tensor],
    metrics: dict[str, object],
    args: argparse.Namespace,
) -> None:
    payload = {
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "model_config": {
            "input_dim": INPUT_DIM,
            "depth": len(model.hidden_layers),
            "num_classes": NUM_CLASSES,
            "hidden_widths": get_hidden_widths(model),
        },
        "lineage": [tensor.detach().cpu() for tensor in lineage],
        "metrics": metrics,
        "args": vars(args),
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> tuple[SVHNFFNN, list[torch.Tensor], dict[str, object]]:
    payload = torch.load(path, map_location=map_location)
    widths = payload["model_config"]["hidden_widths"]
    model = build_model_from_widths(widths, num_classes=int(payload["model_config"].get("num_classes", NUM_CLASSES)))
    model.load_state_dict(payload["model_state"])
    lineage = [tensor.to(torch.long) for tensor in payload.get("lineage", [torch.arange(width) for width in widths])]
    return model, lineage, payload


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += labels.size(0)
    return correct / max(total, 1)


def create_teacher_scheduler(optimizer: torch.optim.Optimizer, args: argparse.Namespace):
    if args.teacher_scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(args.teacher_epochs, 1))
    if args.teacher_scheduler == "step":
        return StepLR(optimizer, step_size=args.teacher_step_size, gamma=args.teacher_gamma)
    return None


def train_teacher(
    model: nn.Module,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> tuple[nn.Module, dict[str, float]]:
    optimizer = AdamW(model.parameters(), lr=args.teacher_lr, weight_decay=args.teacher_weight_decay)
    scheduler = create_teacher_scheduler(optimizer, args)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.teacher_label_smoothing)
    best_val = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_train = 0.0

    for epoch in range(1, args.teacher_epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size

        if scheduler is not None:
            scheduler.step()

        train_acc = evaluate_accuracy(model, train_eval_loader, device)
        val_acc = evaluate_accuracy(model, val_loader, device)
        avg_loss = running_loss / max(seen, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"[teacher] epoch={epoch:03d} loss={avg_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_acc:.4f} lr={current_lr:.6f}",
            flush=True,
        )
        if val_acc > best_val:
            best_val = val_acc
            best_train = train_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("teacher training failed to produce a checkpoint")
    model.load_state_dict(best_state)
    save_checkpoint(
        output_dir / "teacher.pt",
        model,
        [torch.arange(width, dtype=torch.long) for width in get_hidden_widths(model)],
        {
            "condition": "teacher",
            "stage": "teacher",
            "best_train_acc": best_train,
            "best_val_acc": best_val,
        },
        args,
    )
    return model, {"train_acc": best_train, "val_acc": best_val}


@torch.no_grad()
def collect_artifacts(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    include_preactivations: bool = False,
) -> dict[str, object]:
    model.eval()
    logits_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []
    gate_parts: list[list[torch.Tensor]] | None = None
    preact_parts: list[list[torch.Tensor]] | None = None
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        artifacts: ForwardArtifacts = model.forward_with_artifacts(images)
        logits_parts.append(artifacts.logits.detach().cpu())
        labels_parts.append(labels.detach().cpu())
        if gate_parts is None:
            gate_parts = [[] for _ in artifacts.gates]
        for idx, gates in enumerate(artifacts.gates):
            gate_parts[idx].append(gates.detach().cpu())
        if include_preactivations:
            if preact_parts is None:
                preact_parts = [[] for _ in artifacts.preactivations]
            for idx, preacts in enumerate(artifacts.preactivations):
                preact_parts[idx].append(preacts.detach().cpu())
    result: dict[str, object] = {
        "logits": torch.cat(logits_parts, dim=0),
        "labels": torch.cat(labels_parts, dim=0),
        "gates": [torch.cat(parts, dim=0) for parts in (gate_parts or [])],
    }
    if include_preactivations:
        result["preactivations"] = [torch.cat(parts, dim=0) for parts in (preact_parts or [])]
    return result


def concatenate_gate_layers(gates: Sequence[torch.Tensor], layer_indices: Sequence[int]) -> torch.Tensor:
    return torch.cat([gates[idx].to(torch.float32) for idx in layer_indices], dim=1)


def normalized_hamming_distance(bank: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    bank = bank.to(torch.float32)
    query = query.to(torch.float32)
    overlap = query @ bank.T
    hamming = query.sum(dim=1, keepdim=True) + bank.sum(dim=1).unsqueeze(0) - 2.0 * overlap
    return hamming / max(bank.size(1), 1)


@torch.no_grad()
def knn_predict(
    bank_embeddings: torch.Tensor,
    bank_labels: torch.Tensor,
    query_embeddings: torch.Tensor,
    k: int,
    chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    bank_embeddings = bank_embeddings.to(device)
    bank_labels = bank_labels.to(device)
    predictions: list[torch.Tensor] = []
    for start in range(0, query_embeddings.size(0), chunk_size):
        end = min(start + chunk_size, query_embeddings.size(0))
        query_chunk = query_embeddings[start:end].to(device)
        distances = normalized_hamming_distance(bank_embeddings, query_chunk)
        _, nn_idx = torch.topk(distances, k=min(k, bank_embeddings.size(0)), largest=False, dim=1)
        votes = F.one_hot(bank_labels[nn_idx], num_classes=NUM_CLASSES).sum(dim=1)
        predictions.append(votes.argmax(dim=1).cpu())
    return torch.cat(predictions, dim=0)


def gate_knn_accuracy(
    bank_gates: Sequence[torch.Tensor],
    bank_labels: torch.Tensor,
    query_gates: Sequence[torch.Tensor],
    query_labels: torch.Tensor,
    layer_indices: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    bank_embeddings = concatenate_gate_layers(bank_gates, layer_indices)
    query_embeddings = concatenate_gate_layers(query_gates, layer_indices)
    predictions = knn_predict(bank_embeddings, bank_labels, query_embeddings, args.knn_k, args.knn_chunk_size, device)
    return float((predictions == query_labels).float().mean().item())


def evaluate_gate_knn_bundle(
    model: nn.Module,
    bank_loader: DataLoader,
    query_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    bank_artifacts = collect_artifacts(model, bank_loader, device, include_preactivations=False)
    query_artifacts = collect_artifacts(model, query_loader, device, include_preactivations=False)
    depth = len(model.hidden_layers)
    final_indices = [depth - 1]
    spine_indices = sorted(set([0, max(0, depth - 2), depth - 1]))
    final_acc = gate_knn_accuracy(
        bank_artifacts["gates"],
        bank_artifacts["labels"],
        query_artifacts["gates"],
        query_artifacts["labels"],
        final_indices,
        args,
        device,
    )
    spine_acc = gate_knn_accuracy(
        bank_artifacts["gates"],
        bank_artifacts["labels"],
        query_artifacts["gates"],
        query_artifacts["labels"],
        spine_indices,
        args,
        device,
    )
    return final_acc, spine_acc


def binary_entropy(gates: torch.Tensor) -> torch.Tensor:
    probs = gates.to(torch.float32).mean(dim=0).clamp(EPS, 1.0 - EPS)
    return -(probs * probs.log() + (1.0 - probs) * (1.0 - probs).log())


def binary_mi_matrix(source: torch.Tensor, target: torch.Tensor, chunk_size: int, device: torch.device) -> torch.Tensor:
    source_f = source.to(device=device, dtype=torch.float32)
    target_f = target.to(device=device, dtype=torch.float32)
    n = float(source_f.size(0))
    p_source = source_f.mean(dim=0)
    p_target = target_f.mean(dim=0)
    out = torch.empty((source_f.size(1), target_f.size(1)), device=device)
    for start in range(0, target_f.size(1), chunk_size):
        end = min(start + chunk_size, target_f.size(1))
        chunk = target_f[:, start:end]
        p_chunk = p_target[start:end]
        p11 = (source_f.T @ chunk) / n
        p10 = p_source.unsqueeze(1) - p11
        p01 = p_chunk.unsqueeze(0) - p11
        p00 = 1.0 - p11 - p10 - p01
        terms = []
        for joint, px, py in (
            (p11, p_source.unsqueeze(1), p_chunk.unsqueeze(0)),
            (p10, p_source.unsqueeze(1), (1.0 - p_chunk).unsqueeze(0)),
            (p01, (1.0 - p_source).unsqueeze(1), p_chunk.unsqueeze(0)),
            (p00, (1.0 - p_source).unsqueeze(1), (1.0 - p_chunk).unsqueeze(0)),
        ):
            denom = (px * py).clamp_min(EPS)
            term = torch.zeros_like(joint)
            mask = joint > 0
            safe_joint = joint[mask]
            term[mask] = safe_joint * torch.log(safe_joint / denom[mask])
            terms.append(term)
        out[:, start:end] = sum(terms)
    return out.cpu()


def redundancy_scores(gates: torch.Tensor, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    if args.redundancy_mode == "corr":
        gates_f = gates.to(torch.float32)
        centered = gates_f - gates_f.mean(dim=0, keepdim=True)
        norms = centered.norm(dim=0, keepdim=True).clamp_min(EPS)
        corr = ((centered.T @ centered) / (norms.T @ norms)).abs()
        diag = torch.arange(corr.size(0))
        corr[diag, diag] = float("-inf")
        return corr.max(dim=1).values.clamp_min(0.0)
    mi = binary_mi_matrix(gates, gates, args.mi_chunk_size, device)
    diag = torch.arange(mi.size(0))
    mi[diag, diag] = float("-inf")
    return mi.max(dim=1).values.clamp_min(0.0)


def select_target_layers(layer_idx: int, depth: int, mode: str) -> list[int]:
    downstream = list(range(layer_idx + 1, depth))
    if mode == "all_downstream":
        return downstream
    return [idx for idx in [depth - 2, depth - 1] if idx in downstream]


def target_layer_weights(target_layers: Sequence[int], depth: int) -> torch.Tensor:
    if list(target_layers) == [depth - 2, depth - 1]:
        return torch.tensor([0.4, 0.6], dtype=torch.float32)
    return torch.full((len(target_layers),), 1.0 / max(len(target_layers), 1), dtype=torch.float32)


def normalize_layer_scores(scores: torch.Tensor) -> torch.Tensor:
    mean = scores.mean()
    std = scores.std(unbiased=False)
    if float(std.item()) < 1e-6:
        return torch.zeros_like(scores)
    return (scores - mean) / std


def build_final_hidden_target(
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    args: argparse.Namespace,
) -> torch.Tensor:
    if args.final_target_mode == "teacher_logits" and teacher_logits is not None:
        teacher_pred = teacher_logits.argmax(dim=1)
        return F.one_hot(teacher_pred, num_classes=NUM_CLASSES).to(torch.uint8)
    return F.one_hot(labels.to(torch.int64), num_classes=NUM_CLASSES).to(torch.uint8)


def compute_unique_tgip_components(
    layer_idx: int,
    gates_by_layer: Sequence[torch.Tensor],
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    source = gates_by_layer[layer_idx]
    entropy = binary_entropy(source)
    redundancy = redundancy_scores(source, args, device)
    target_layers = select_target_layers(layer_idx, len(gates_by_layer), args.target_mode)
    if target_layers:
        weights = target_layer_weights(target_layers, len(gates_by_layer))
        contributions = []
        for weight, target_layer in zip(weights, target_layers):
            mi = binary_mi_matrix(source, gates_by_layer[target_layer], args.mi_chunk_size, device)
            contributions.append(mi.mean(dim=1) * float(weight.item()))
        tgi = torch.stack(contributions, dim=0).sum(dim=0)
    else:
        semantic_target = build_final_hidden_target(labels, teacher_logits, args)
        mi = binary_mi_matrix(source, semantic_target, args.mi_chunk_size, device)
        tgi = mi.mean(dim=1)
    unique_score = tgi - args.lambda_red * redundancy
    normalized = normalize_layer_scores(unique_score)
    return entropy, tgi, redundancy, normalized


def build_global_prune_candidates(
    gates: Sequence[torch.Tensor],
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    args: argparse.Namespace,
    device: torch.device,
) -> list[CandidateInfo]:
    candidates: list[CandidateInfo] = []
    for layer_idx, layer_gates in enumerate(gates):
        entropy, tgi, redundancy, normalized = compute_unique_tgip_components(
            layer_idx,
            gates,
            labels,
            teacher_logits,
            args,
            device,
        )
        unique_score = tgi - args.lambda_red * redundancy
        for neuron_idx in range(layer_gates.size(1)):
            candidates.append(
                CandidateInfo(
                    layer_idx=layer_idx,
                    local_idx=neuron_idx,
                    entropy=float(entropy[neuron_idx].item()),
                    tgi=float(tgi[neuron_idx].item()),
                    redundancy=float(redundancy[neuron_idx].item()),
                    unique_score=float(unique_score[neuron_idx].item()),
                    normalized_unique_score=float(normalized[neuron_idx].item()),
                    locked=float(entropy[neuron_idx].item()) < args.entropy_threshold,
                )
            )
    return candidates


def select_global_keep_indices(
    widths: Sequence[int],
    candidates: Sequence[CandidateInfo],
    args: argparse.Namespace,
) -> tuple[list[torch.Tensor], dict[int, int], int]:
    keep_masks = [torch.ones(width, dtype=torch.bool) for width in widths]
    removable_by_layer = {layer_idx: max(0, width - args.min_width) for layer_idx, width in enumerate(widths)}
    total_current_prunable = sum(removable_by_layer.values())
    if total_current_prunable <= 0:
        return [torch.arange(width, dtype=torch.long) for width in widths], {idx: 0 for idx in range(len(widths))}, 0

    total_budget = min(
        total_current_prunable,
        max(1, math.floor(args.global_prune_fraction * total_current_prunable)),
    )
    removed_by_layer = {idx: 0 for idx in range(len(widths))}
    ordered = sorted(
        candidates,
        key=lambda item: (0 if item.locked else 1, item.normalized_unique_score, item.layer_idx, item.local_idx),
    )
    removed_total = 0
    for item in ordered:
        if removed_total >= total_budget:
            break
        if removable_by_layer[item.layer_idx] <= 0:
            continue
        if args.max_remove_per_layer is not None and removed_by_layer[item.layer_idx] >= args.max_remove_per_layer:
            continue
        if not keep_masks[item.layer_idx][item.local_idx]:
            continue
        keep_masks[item.layer_idx][item.local_idx] = False
        removed_by_layer[item.layer_idx] += 1
        removable_by_layer[item.layer_idx] -= 1
        removed_total += 1

    keep_indices = [torch.where(mask)[0] for mask in keep_masks]
    return keep_indices, removed_by_layer, removed_total


def materialize_pruned_model(current_model: nn.Module, keep_indices: Sequence[torch.Tensor]) -> SVHNFFNN:
    new_widths = [int(idx.numel()) for idx in keep_indices]
    new_model = build_model_from_widths(new_widths)
    with torch.no_grad():
        prev_cols: torch.Tensor | None = None
        for layer_idx, (old_layer, new_layer, keep_idx) in enumerate(
            zip(current_model.hidden_layers, new_model.hidden_layers, keep_indices)
        ):
            keep_idx_device = keep_idx.to(old_layer.weight.device)
            if layer_idx == 0:
                new_layer.weight.copy_(old_layer.weight[keep_idx_device])
            else:
                if prev_cols is None:
                    raise RuntimeError("missing previous keep indices")
                new_layer.weight.copy_(old_layer.weight[keep_idx_device][:, prev_cols])
            new_layer.bias.copy_(old_layer.bias[keep_idx_device])
            prev_cols = keep_idx_device
        if prev_cols is None:
            raise RuntimeError("no hidden layers found")
        new_model.output_layer.weight.copy_(current_model.output_layer.weight[:, prev_cols])
        new_model.output_layer.bias.copy_(current_model.output_layer.bias)
    return new_model


def update_lineage(current_lineage: Sequence[torch.Tensor], keep_indices: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [lineage[keep] for lineage, keep in zip(current_lineage, keep_indices)]


def finetune_model(
    student: nn.Module,
    teacher: nn.Module,
    lineage: Sequence[torch.Tensor],
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    if epochs <= 0:
        return evaluate_accuracy(student, val_loader, device)
    optimizer = AdamW(student.parameters(), lr=args.finetune_lr, weight_decay=args.teacher_weight_decay)
    best_val = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    late_layers = [idx for idx in sorted(set([max(0, len(student.hidden_layers) - 2), len(student.hidden_layers) - 1]))]
    for epoch in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            student_artifacts = student.forward_with_artifacts(images)
            with torch.no_grad():
                teacher_artifacts = teacher.forward_with_artifacts(images)
            ce = F.cross_entropy(student_artifacts.logits, labels)
            kl = F.kl_div(
                F.log_softmax(student_artifacts.logits / KL_TEMPERATURE, dim=1),
                F.softmax(teacher_artifacts.logits / KL_TEMPERATURE, dim=1),
                reduction="batchmean",
            ) * (KL_TEMPERATURE**2)
            gate_loss = student_artifacts.logits.new_tensor(0.0)
            if args.lambda_gate > 0.0:
                terms = []
                for layer_idx in late_layers:
                    teacher_idx = lineage[layer_idx].to(device)
                    teacher_gate = teacher_artifacts.gates[layer_idx][:, teacher_idx].to(torch.float32)
                    student_logits = student_artifacts.preactivations[layer_idx]
                    terms.append(F.binary_cross_entropy_with_logits(student_logits, teacher_gate))
                gate_loss = torch.stack(terms).mean()
            loss = ce + args.lambda_kl * kl + args.lambda_gate * gate_loss
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size
        val_acc = evaluate_accuracy(student, val_loader, device)
        avg_loss = running_loss / max(seen, 1)
        print(f"[finetune] epoch={epoch:02d} loss={avg_loss:.4f} val_acc={val_acc:.4f}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
    if best_state is not None:
        student.load_state_dict(best_state)
    return best_val


def build_round_metrics(
    stage: str,
    condition: str,
    round_idx: int,
    model: nn.Module,
    teacher_hidden_neurons: int,
    teacher_param_count: int,
    bank_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> RoundMetrics:
    widths = get_hidden_widths(model)
    param_count = count_parameters(model)
    val_acc = evaluate_accuracy(model, val_loader, device)
    val_gate_knn_final, val_gate_knn_spine = evaluate_gate_knn_bundle(model, bank_loader, val_loader, args, device)
    test_accuracy = evaluate_accuracy(model, test_loader, device)
    test_gate_knn_final, test_gate_knn_spine = evaluate_gate_knn_bundle(model, bank_loader, test_loader, args, device)
    fraction_pruned_neurons = 1.0 - (count_hidden_neurons(model) / max(teacher_hidden_neurons, 1))
    fraction_pruned_params = 1.0 - (param_count / max(teacher_param_count, 1))
    return RoundMetrics(
        condition=condition,
        round_idx=round_idx,
        stage=stage,
        widths=widths,
        param_count=param_count,
        fraction_pruned_neurons=fraction_pruned_neurons,
        fraction_pruned_params=fraction_pruned_params,
        val_acc=val_acc,
        val_gate_knn_final=val_gate_knn_final,
        val_gate_knn_spine=val_gate_knn_spine,
        test_accuracy=test_accuracy,
        test_error=1.0 - test_accuracy,
        test_gate_knn_final=test_gate_knn_final,
        test_gate_knn_spine=test_gate_knn_spine,
    )


def print_row(metrics: RoundMetrics) -> None:
    widths = "x".join(map(str, metrics.widths))
    print(
        f"{metrics.stage:>18s} cond={metrics.condition:>7s} round={metrics.round_idx:02d} "
        f"widths={widths} frac_neuron={metrics.fraction_pruned_neurons:.3f} "
        f"val={metrics.val_acc:.4f} val_spine={metrics.val_gate_knn_spine:.4f} "
        f"test={metrics.test_accuracy:.4f} test_spine={metrics.test_gate_knn_spine:.4f}",
        flush=True,
    )


def checkpoint_payload_from_metrics(metrics: RoundMetrics) -> dict[str, object]:
    payload = asdict(metrics)
    payload["widths"] = list(metrics.widths)
    return payload


def run_distill_only_control(
    teacher: nn.Module,
    loaders: dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    teacher_hidden_neurons: int,
    teacher_param_count: int,
) -> tuple[list[RoundMetrics], RoundMetrics]:
    control_model = clone_model(teacher, device)
    lineage = [torch.arange(width, dtype=torch.long) for width in get_hidden_widths(control_model)]
    rows: list[RoundMetrics] = []
    best_control: RoundMetrics | None = None
    control_epochs = args.teacher_extra_finetune_epochs if args.teacher_extra_finetune_epochs > 0 else args.finetune_epochs
    for round_idx in range(1, args.control_rounds + 1):
        finetune_model(
            control_model,
            teacher,
            lineage,
            loaders["train_loader"],
            loaders["val_loader"],
            control_epochs,
            args,
            device,
        )
        metrics = build_round_metrics(
            stage=f"control_round_{round_idx:02d}",
            condition="control",
            round_idx=round_idx,
            model=control_model,
            teacher_hidden_neurons=teacher_hidden_neurons,
            teacher_param_count=teacher_param_count,
            bank_loader=loaders["bank_loader"],
            val_loader=loaders["val_loader"],
            test_loader=loaders["test_loader"],
            args=args,
            device=device,
        )
        rows.append(metrics)
        print_row(metrics)
        save_checkpoint(output_dir / f"control_round_{round_idx:02d}.pt", control_model, lineage, checkpoint_payload_from_metrics(metrics), args)
        if best_control is None or metrics.val_acc > best_control.val_acc:
            best_control = metrics
    if best_control is None:
        raise RuntimeError("control did not produce any metrics")
    return rows, best_control


def run_pruning_round(
    round_idx: int,
    current_model: nn.Module,
    teacher_model: nn.Module,
    current_lineage: Sequence[torch.Tensor],
    loaders: dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    teacher_hidden_neurons: int,
    teacher_param_count: int,
) -> tuple[nn.Module | None, list[torch.Tensor], RoundMetrics | None, str | None]:
    analysis_student = collect_artifacts(current_model, loaders["analysis_loader"], device, include_preactivations=False)
    analysis_teacher = collect_artifacts(teacher_model, loaders["analysis_loader"], device, include_preactivations=False)
    if args.save_every_round:
        torch.save(
            {
                "student_logits": analysis_student["logits"],
                "teacher_logits": analysis_teacher["logits"],
                "labels": analysis_student["labels"],
                "widths": [gate.size(1) for gate in analysis_student["gates"]],
            },
            output_dir / f"round_{round_idx:02d}_analysis.pt",
        )

    candidates = build_global_prune_candidates(
        gates=analysis_student["gates"],
        labels=analysis_student["labels"],
        teacher_logits=analysis_teacher["logits"],
        args=args,
        device=device,
    )
    keep_indices, removed_by_layer, removed_total = select_global_keep_indices(get_hidden_widths(current_model), candidates, args)
    if removed_total <= 0:
        return None, list(current_lineage), None, "no neurons remain above min-width constraints"

    pruned_model = materialize_pruned_model(current_model, keep_indices).to(device)
    next_lineage = update_lineage(current_lineage, keep_indices)
    finetune_model(
        pruned_model,
        teacher_model,
        next_lineage,
        loaders["train_loader"],
        loaders["val_loader"],
        args.finetune_epochs,
        args,
        device,
    )

    metrics = build_round_metrics(
        stage=f"round_{round_idx:02d}",
        condition="prune",
        round_idx=round_idx,
        model=pruned_model,
        teacher_hidden_neurons=teacher_hidden_neurons,
        teacher_param_count=teacher_param_count,
        bank_loader=loaders["bank_loader"],
        val_loader=loaders["val_loader"],
        test_loader=loaders["test_loader"],
        args=args,
        device=device,
    )
    print_row(metrics)
    checkpoint_metrics = checkpoint_payload_from_metrics(metrics)
    checkpoint_metrics["removed_by_layer"] = removed_by_layer
    save_checkpoint(output_dir / f"round_{round_idx:02d}.pt", pruned_model, next_lineage, checkpoint_metrics, args)
    return pruned_model, next_lineage, metrics, None


def write_results_csv(path: Path, rows: Sequence[RoundMetrics]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            writer.writeheader()
            for row in rows:
                payload = asdict(row)
                payload["widths"] = "x".join(map(str, row.widths))
                writer.writerow(payload)


def write_results_json(path: Path, args: argparse.Namespace, rows: Sequence[RoundMetrics], extras: dict[str, object]) -> None:
    payload = {
        "config": vars(args),
        "rows": [asdict(row) for row in rows],
        "extras": extras,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_rate_distortion_csv(path: Path, rows: Sequence[RoundMetrics]) -> None:
    fields = [
        "condition",
        "stage",
        "round_idx",
        "fraction_pruned_neurons",
        "fraction_pruned_params",
        "test_accuracy",
        "test_error",
        "test_gate_knn_final",
        "test_gate_knn_spine",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def plot_series(
    path: Path,
    rows: Sequence[RoundMetrics],
    y_attr: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    styles = {
        "teacher": ("black", "o"),
        "control": ("tab:blue", "s"),
        "prune": ("tab:red", "^"),
    }
    for condition in ["teacher", "control", "prune"]:
        subset = [row for row in rows if row.condition == condition]
        if not subset:
            continue
        xs = [row.fraction_pruned_neurons for row in subset]
        ys = [getattr(row, y_attr) for row in subset]
        color, marker = styles[condition]
        ax.plot(xs, ys, marker=marker, color=color, label=condition)
    ax.set_xlabel("Fraction Pruned (Hidden Neurons)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_summary(
    path: Path,
    args: argparse.Namespace,
    teacher_row: RoundMetrics,
    control_rows: Sequence[RoundMetrics],
    prune_rows: Sequence[RoundMetrics],
    best_val_stage: str,
    best_routing_stage: str,
    best_control_stage: str,
    smallest_within_threshold_stage: str,
    teacher_train_acc: float,
    stop_reason: str | None,
) -> None:
    lines = [
        "# SVHN TGIP Pruning Summary",
        "",
        "This run first trains a stronger SVHN teacher with longer training, optional augmentation, label smoothing, and a teacher learning-rate schedule.",
        "A distill-only control reuses the full unpruned architecture and applies the same post-hoc distillation-style fine-tuning budget without removing neurons.",
        "Global normalized unique-TGIP scores every hidden neuron, normalizes scores within each layer, pools candidates globally, prioritizes locked gates, and prunes the globally weakest neurons subject to minimum-width constraints.",
        "The final hidden layer is pruned too; when it has no downstream hidden targets, semantic targets come from labels by default or teacher top-1 logits if requested.",
        "Pruning stops using validation accuracy and validation routing-spine gate-kNN, not test metrics.",
        "",
        "## Teacher",
        "",
        f"- Teacher train accuracy: {teacher_train_acc:.4f}",
        f"- Teacher validation accuracy: {teacher_row.val_acc:.4f}",
        f"- Teacher test accuracy: {teacher_row.test_accuracy:.4f}",
        f"- Teacher validation spine gate-kNN: {teacher_row.val_gate_knn_spine:.4f}",
        f"- Teacher test spine gate-kNN: {teacher_row.test_gate_knn_spine:.4f}",
        "",
        "## Controls And Pruning",
        "",
        f"- Control rounds completed: {len(control_rows)}",
        f"- Prune rounds completed: {len(prune_rows)}",
        f"- Best validation stage: `{best_val_stage}`",
        f"- Best routing stage: `{best_routing_stage}`",
        f"- Best control stage: `{best_control_stage}`",
        f"- Smallest pruned stage within thresholds: `{smallest_within_threshold_stage}`",
        f"- Stop reason: `{stop_reason or 'completed configured rounds'}`",
        "",
        "## Rate-Distortion",
        "",
        "Rate-distortion outputs report test error, test accuracy, and gate-kNN against fraction pruned. The teacher sits at fraction pruned 0. Control rounds also stay at 0, isolating gains from extra distillation alone.",
        "",
        "## Prune Table",
        "",
        "| stage | widths | frac pruned | val acc | val spine | test acc | test spine |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in prune_rows:
        lines.append(
            f"| {row.stage} | {'x'.join(map(str, row.widths))} | {row.fraction_pruned_neurons:.3f} | "
            f"{row.val_acc:.4f} | {row.val_gate_knn_spine:.4f} | {row.test_accuracy:.4f} | {row.test_gate_knn_spine:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Configuration",
            "",
            "```json",
            json.dumps(vars(args), indent=2),
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_named_stage(
    path: Path,
    model: nn.Module,
    lineage: Sequence[torch.Tensor],
    metrics: RoundMetrics,
    args: argparse.Namespace,
) -> None:
    save_checkpoint(path, model, lineage, checkpoint_payload_from_metrics(metrics), args)


def main() -> None:
    args = parse_args()
    resolve_legacy_args(args)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_datasets(args)
    teacher = build_model_from_widths([args.hidden_dim] * args.depth).to(device)
    teacher, teacher_train_info = train_teacher(
        teacher,
        loaders["train_loader"],
        loaders["train_eval_loader"],
        loaders["val_loader"],
        args,
        device,
        output_dir,
    )

    teacher_hidden_neurons = count_hidden_neurons(teacher)
    teacher_param_count = count_parameters(teacher)
    teacher_row = build_round_metrics(
        stage="teacher",
        condition="teacher",
        round_idx=0,
        model=teacher,
        teacher_hidden_neurons=teacher_hidden_neurons,
        teacher_param_count=teacher_param_count,
        bank_loader=loaders["bank_loader"],
        val_loader=loaders["val_loader"],
        test_loader=loaders["test_loader"],
        args=args,
        device=device,
    )
    print_row(teacher_row)

    control_rows, best_control_row = run_distill_only_control(
        teacher,
        loaders,
        args,
        device,
        output_dir,
        teacher_hidden_neurons,
        teacher_param_count,
    )

    current_model = teacher
    current_lineage = [torch.arange(width, dtype=torch.long) for width in get_hidden_widths(teacher)]
    prune_rows: list[RoundMetrics] = []
    best_val_row = teacher_row
    best_val_state = {key: value.detach().cpu().clone() for key, value in teacher.state_dict().items()}
    best_val_lineage = [tensor.clone() for tensor in current_lineage]
    best_routing_row = teacher_row
    best_routing_state = {key: value.detach().cpu().clone() for key, value in teacher.state_dict().items()}
    best_routing_lineage = [tensor.clone() for tensor in current_lineage]
    smallest_within_threshold_row: RoundMetrics | None = None
    smallest_within_threshold_state: dict[str, torch.Tensor] | None = None
    smallest_within_threshold_lineage: list[torch.Tensor] | None = None
    stop_reason: str | None = None
    patience = 0

    for round_idx in range(1, args.prune_rounds + 1):
        next_model, next_lineage, metrics, reason = run_pruning_round(
            round_idx,
            current_model,
            teacher,
            current_lineage,
            loaders,
            args,
            device,
            output_dir,
            teacher_hidden_neurons,
            teacher_param_count,
        )
        if reason is not None:
            stop_reason = f"stopped before round {round_idx}: {reason}"
            print(stop_reason, flush=True)
            break
        assert next_model is not None and metrics is not None
        current_model = next_model
        current_lineage = next_lineage
        prune_rows.append(metrics)

        if metrics.val_acc > best_val_row.val_acc:
            best_val_row = metrics
            best_val_state = {key: value.detach().cpu().clone() for key, value in current_model.state_dict().items()}
            best_val_lineage = [tensor.clone() for tensor in current_lineage]
        if metrics.val_gate_knn_spine > best_routing_row.val_gate_knn_spine:
            best_routing_row = metrics
            best_routing_state = {key: value.detach().cpu().clone() for key, value in current_model.state_dict().items()}
            best_routing_lineage = [tensor.clone() for tensor in current_lineage]

        within_thresholds = (
            metrics.val_acc >= teacher_row.val_acc - args.max_val_acc_drop
            and metrics.val_gate_knn_spine >= teacher_row.val_gate_knn_spine - args.max_val_gateknn_drop
        )
        if within_thresholds:
            smallest_within_threshold_row = metrics
            smallest_within_threshold_state = {
                key: value.detach().cpu().clone() for key, value in current_model.state_dict().items()
            }
            smallest_within_threshold_lineage = [tensor.clone() for tensor in current_lineage]

        if not within_thresholds:
            patience += 1
        else:
            patience = 0
        if patience > args.patience_rounds:
            stop_reason = f"stopped after round {round_idx}: validation thresholds exceeded for {patience} round(s)"
            print(stop_reason, flush=True)
            break

    if smallest_within_threshold_row is None:
        smallest_within_threshold_row = teacher_row
        smallest_within_threshold_state = {key: value.detach().cpu().clone() for key, value in teacher.state_dict().items()}
        smallest_within_threshold_lineage = [torch.arange(width, dtype=torch.long) for width in get_hidden_widths(teacher)]

    best_val_model = build_model_from_widths(best_val_row.widths).to(device)
    best_val_model.load_state_dict(best_val_state)
    best_routing_model = build_model_from_widths(best_routing_row.widths).to(device)
    best_routing_model.load_state_dict(best_routing_state)
    best_control_model, best_control_lineage, _ = load_checkpoint(output_dir / f"{best_control_row.stage}.pt", map_location="cpu")
    best_control_model = best_control_model.to(device)
    smallest_within_threshold_model = build_model_from_widths(smallest_within_threshold_row.widths).to(device)
    assert smallest_within_threshold_state is not None and smallest_within_threshold_lineage is not None
    smallest_within_threshold_model.load_state_dict(smallest_within_threshold_state)

    save_named_stage(output_dir / "best_val.pt", best_val_model, best_val_lineage, best_val_row, args)
    save_named_stage(output_dir / "best_routing.pt", best_routing_model, best_routing_lineage, best_routing_row, args)
    save_named_stage(output_dir / "best_control.pt", best_control_model, best_control_lineage, best_control_row, args)
    save_named_stage(
        output_dir / "smallest_within_threshold.pt",
        smallest_within_threshold_model,
        smallest_within_threshold_lineage,
        smallest_within_threshold_row,
        args,
    )

    all_rows = [teacher_row, *control_rows, *prune_rows]
    write_results_csv(output_dir / "results.csv", all_rows)
    write_rate_distortion_csv(output_dir / "rate_distortion.csv", all_rows)
    write_results_json(
        output_dir / "results.json",
        args,
        all_rows,
        {
            "teacher_train_acc": teacher_train_info["train_acc"],
            "teacher_val_acc": teacher_train_info["val_acc"],
            "stop_reason": stop_reason,
            "best_val_stage": best_val_row.stage,
            "best_routing_stage": best_routing_row.stage,
            "best_control_stage": best_control_row.stage,
            "smallest_within_threshold_stage": smallest_within_threshold_row.stage,
        },
    )
    write_summary(
        output_dir / "summary.md",
        args,
        teacher_row,
        control_rows,
        prune_rows,
        best_val_stage=best_val_row.stage,
        best_routing_stage=best_routing_row.stage,
        best_control_stage=best_control_row.stage,
        smallest_within_threshold_stage=smallest_within_threshold_row.stage,
        teacher_train_acc=teacher_train_info["train_acc"],
        stop_reason=stop_reason,
    )
    plot_series(output_dir / "rate_distortion_test_error_vs_fraction_pruned.png", all_rows, "test_error", "Test Error")
    plot_series(output_dir / "gateknn_vs_fraction_pruned.png", all_rows, "test_gate_knn_spine", "Test Spine Gate-kNN")
    plot_series(output_dir / "test_acc_vs_fraction_pruned.png", all_rows, "test_accuracy", "Test Accuracy")

    print("\nSummary", flush=True)
    print(
        f"teacher train={teacher_train_info['train_acc']:.4f} val={teacher_row.val_acc:.4f} "
        f"test={teacher_row.test_accuracy:.4f}",
        flush=True,
    )
    for row in control_rows:
        print_row(row)
    for row in prune_rows:
        print_row(row)
    if stop_reason is not None:
        print(stop_reason, flush=True)
    print(
        f"best_val={best_val_row.stage} best_routing={best_routing_row.stage} "
        f"best_control={best_control_row.stage} smallest_within_threshold={smallest_within_threshold_row.stage}",
        flush=True,
    )


if __name__ == "__main__":
    main()
