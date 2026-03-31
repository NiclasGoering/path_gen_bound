from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import Dataset, Subset

from FFNN_reg.gate_extraction import apply_activation

from bound.common import (
    FoldExperimentSpec,
    compute_fold_budgets,
    compute_fold_bound,
    knn_predict,
    kl_inv_plus,
    load_spec,
    make_folds,
    parse_device,
    write_json,
)
from correlation_fig.common import (
    build_dataset,
    build_loader,
    build_model,
    build_training_subset,
    sample_subset,
    seed_everything,
    train_model,
)


class SubsetByIndices(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int] | torch.Tensor) -> None:
        self.dataset = dataset
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        self.indices = [int(index) for index in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


class _FeatureHook:
    def __init__(self, family: str, activation: str) -> None:
        self.family = family
        self.activation = activation
        self.buffer: torch.Tensor | None = None

    def __call__(self, _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if self.family == "ffnn":
            self.buffer = apply_activation(output.detach(), self.activation)
            return
        if self.family == "resnet":
            self.buffer = output.detach().flatten(1)
            return
        if self.family == "vit":
            self.buffer = output.detach()[:, 0, :]
            return
        raise ValueError(f"Unsupported family '{self.family}'")


def _resolve_base_subset(dataset: Dataset, indices: list[int] | torch.Tensor) -> Subset:
    current_dataset = dataset
    resolved_indices = [int(index) for index in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
    while isinstance(current_dataset, Subset):
        parent_indices = current_dataset.indices
        resolved_indices = [int(parent_indices[index]) for index in resolved_indices]
        current_dataset = current_dataset.dataset
    return Subset(current_dataset, resolved_indices)


def _make_eval_subset(dataset: Dataset, indices: list[int] | torch.Tensor) -> Dataset:
    return SubsetByIndices(dataset, indices)


def _make_train_subset(dataset: Dataset, dataset_name: str, family: str, image_size: int, indices: list[int]) -> Dataset:
    base_subset = _resolve_base_subset(dataset, indices)
    return build_training_subset(base_subset, dataset_name, family, image_size)


@torch.no_grad()
def extract_last_hidden_features(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    family: str,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    if family == "ffnn":
        target_module = model.hidden_layers[-1]
        hook_family = "ffnn"
    elif family in {"resnet18", "resnet50"}:
        target_module = model.avgpool
        hook_family = "resnet"
    elif family == "vit":
        target_module = model.norm
        hook_family = "vit"
    else:
        raise ValueError(f"Unsupported family '{family}'")

    hook = _FeatureHook(hook_family, activation)
    handle = target_module.register_forward_hook(hook)
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    try:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            _ = model(x)
            if hook.buffer is None:
                raise RuntimeError("Feature hook did not capture a representation")
            features.append(hook.buffer.to(dtype=torch.float32).cpu())
            labels.append(y.to(torch.long).cpu())
            hook.buffer = None
    finally:
        handle.remove()
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def get_network_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(y.cpu())
    return torch.cat(all_preds), torch.cat(all_labels)


def _train_one_model(
    spec: FoldExperimentSpec,
    train_eval_ds: Dataset,
    train_ds: Dataset,
    in_channels: int,
    num_classes: int,
    image_size: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, float]]:
    seed_everything(seed)
    model = build_model(spec, in_channels=in_channels, num_classes=num_classes, image_size=image_size)
    train_loader = build_loader(train_ds, spec.batch_size, True, spec.num_workers)
    train_eval_loader = build_loader(train_eval_ds, spec.eval_batch_size, False, spec.num_workers)
    metrics = train_model(
        model=model,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        test_loader=None,
        device=device,
        spec=spec,
    )
    if "train_accuracy" not in metrics:
        metrics["train_accuracy"] = float("nan")
    if "test_accuracy" not in metrics:
        metrics["test_accuracy"] = float("nan")
    return model, metrics


def run_fold_experiment(spec: FoldExperimentSpec, device: torch.device) -> dict[str, object]:
    start_time = time.time()
    if spec.J <= 1:
        raise ValueError("J must be at least 2 for the fold certificate")
    if not spec.K_set:
        raise ValueError("K_set must be non-empty")
    if not (0.0 < spec.delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {spec.delta}")
    if not (0.0 < spec.delta_prime < 1.0):
        raise ValueError(f"delta_prime must be in (0, 1), got {spec.delta_prime}")
    if spec.delta + spec.delta_prime >= 1.0:
        raise ValueError(
            f"delta + delta_prime must be < 1, got {spec.delta} + {spec.delta_prime} = {spec.delta + spec.delta_prime}"
        )
    if any(int(k) <= 0 for k in spec.K_set):
        raise ValueError(f"K_set must contain only positive integers, got {spec.K_set}")
    if len(set(int(k) for k in spec.K_set)) != len(spec.K_set):
        raise ValueError(f"K_set must not contain duplicates, got {spec.K_set}")

    run_label = (
        f"{spec.family}/{spec.dataset}/{spec.activation}"
        f"/n={spec.subset_size}/seed={spec.seed}"
    )
    print(
        f"[fold] start {run_label} J={spec.J} K={spec.K_set} device={device.type}",
        flush=True,
    )

    seed_everything(spec.seed)
    train_full, test_ds, in_channels, num_classes, image_size = build_dataset(spec.dataset, spec.family)
    train_eval_ds = sample_subset(train_full, spec.subset_size, spec.seed)
    n = len(train_eval_ds)
    folds = make_folds(n, spec.J, spec.fold_seed)
    if any(len(fold) == 0 for fold in folds):
        raise ValueError(f"subset_size={n} is too small for J={spec.J}")
    min_complement_size = min(n - len(fold) for fold in folds)
    if max(spec.K_set) > min_complement_size:
        raise ValueError(
            f"max(K_set)={max(spec.K_set)} exceeds smallest complement size {min_complement_size}"
        )
    m = len(test_ds)
    c_m = (math.log(spec.J / spec.delta_prime) + math.log(m + 1.0)) / m

    full_train_ds = _make_train_subset(train_eval_ds, spec.dataset, spec.family, image_size, list(range(n)))
    full_model, full_metrics = _train_one_model(
        spec=spec,
        train_eval_ds=train_eval_ds,
        train_ds=full_train_ds,
        in_channels=in_channels,
        num_classes=num_classes,
        image_size=image_size,
        device=device,
        seed=spec.seed,
    )
    test_loader = build_loader(test_ds, spec.eval_batch_size, False, spec.num_workers)
    full_test_preds, test_labels = get_network_predictions(full_model, test_loader, device)
    full_test_error = float((full_test_preds != test_labels).to(torch.float32).mean().item())
    print(
        "[fold] "
        f"{run_label} full model done: "
        f"train_err={1.0 - float(full_metrics['train_accuracy']):.4f} "
        f"test_err={full_test_error:.4f}",
        flush=True,
    )
    del full_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fold_results: list[dict[str, object]] = []
    best_certificate: dict[str, float | int] | None = None
    all_indices = list(range(n))

    for j, fold_indices_array in enumerate(folds):
        fold_start_time = time.time()
        fold_indices = [int(index) for index in fold_indices_array.tolist()]
        fold_index_set = set(fold_indices)
        complement_indices = [index for index in all_indices if index not in fold_index_set]
        if not complement_indices:
            raise ValueError(f"Fold {j} has empty training complement")
        print(
            f"[fold] {run_label} training fold j={j + 1}/{spec.J} "
            f"n_j={len(fold_indices)} n_minus_j={len(complement_indices)}",
            flush=True,
        )

        fold_eval_ds = _make_eval_subset(train_eval_ds, fold_indices)
        complement_eval_ds = _make_eval_subset(train_eval_ds, complement_indices)
        complement_train_ds = _make_train_subset(
            train_eval_ds,
            spec.dataset,
            spec.family,
            image_size,
            complement_indices,
        )

        fold_model, fold_metrics = _train_one_model(
            spec=spec,
            train_eval_ds=complement_eval_ds,
            train_ds=complement_train_ds,
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=image_size,
            device=device,
            seed=spec.seed,
        )

        complement_loader = build_loader(complement_eval_ds, spec.eval_batch_size, False, spec.num_workers)
        fold_loader = build_loader(fold_eval_ds, spec.eval_batch_size, False, spec.num_workers)
        ref_feats, ref_labels = extract_last_hidden_features(
            fold_model,
            complement_loader,
            device,
            spec.family,
            spec.activation,
        )
        query_feats, fold_labels = extract_last_hidden_features(
            fold_model,
            fold_loader,
            device,
            spec.family,
            spec.activation,
        )
        fold_network_preds, fold_labels_check = get_network_predictions(fold_model, fold_loader, device)
        if not torch.equal(fold_labels, fold_labels_check):
            raise RuntimeError(f"Fold {j} labels are inconsistent between feature and prediction passes")

        fold_test_preds, _ = get_network_predictions(fold_model, test_loader, device)
        fold_test_acc = float((fold_test_preds == test_labels).to(torch.float32).mean().item())
        delta_hat_u = float((fold_test_preds != full_test_preds).to(torch.float32).mean().item())
        n_j = len(fold_indices)
        c_j, _ = compute_fold_budgets(
            n_j=n_j,
            m=m,
            K_size=len(spec.K_set),
            J=spec.J,
            delta=spec.delta,
            delta_prime=spec.delta_prime,
        )
        B_q3 = kl_inv_plus(delta_hat_u, c_m)

        ref_feats_device = ref_feats.to(device=device, non_blocking=True)
        ref_labels_device = ref_labels.to(device=device, non_blocking=True)
        query_feats_device = query_feats.to(device=device, non_blocking=True)

        fold_entry: dict[str, object] = {
            "j": j,
            "n_j": n_j,
            "fold_model_train_acc": float(fold_metrics["train_accuracy"]),
            # Real test accuracy is computed after training and not fed back into training.
            "fold_model_test_acc": fold_test_acc,
            "delta_hat_U": delta_hat_u,
            "B_q3": B_q3,
            "c_j": c_j,
            "c_m": c_m,
            "k_results": [],
            "best_k": None,
            "best_bound": None,
        }

        best_fold_result: dict[str, float | int] | None = None
        for k in spec.K_set:
            decoder_preds = knn_predict(
                ref_feats=ref_feats_device,
                ref_labels=ref_labels_device,
                query_feats=query_feats_device,
                k=k,
                num_classes=num_classes,
                batch_size=spec.knn_test_chunk_size,
                train_block_size=spec.knn_train_block_size,
            ).cpu()
            R_hat = float((decoder_preds != fold_labels).to(torch.float32).mean().item())
            D_hat = float((decoder_preds != fold_network_preds).to(torch.float32).mean().item())
            B_total, B_q1, B_q2, B_q3 = compute_fold_bound(
                R_hat=R_hat,
                D_hat=D_hat,
                Delta_hat=delta_hat_u,
                n_j=n_j,
                m=m,
                K_size=len(spec.K_set),
                J=spec.J,
                delta=spec.delta,
                delta_prime=spec.delta_prime,
            )
            result = {
                "k": int(k),
                "R_hat": R_hat,
                "D_hat": D_hat,
                "B_q1": B_q1,
                "B_q2": B_q2,
                "B_q3": B_q3,
                "B_total": B_total,
            }
            k_results = fold_entry["k_results"]
            assert isinstance(k_results, list)
            k_results.append(result)
            if best_fold_result is None or B_total < float(best_fold_result["B_total"]):
                best_fold_result = result

        if best_fold_result is None:
            raise RuntimeError(f"Fold {j} produced no k-NN results")

        fold_entry["best_k"] = int(best_fold_result["k"])
        fold_entry["best_bound"] = float(best_fold_result["B_total"])
        fold_results.append(fold_entry)
        print(
            "[fold] "
            f"{run_label} finished j={j + 1}/{spec.J}: "
            f"delta_U={delta_hat_u:.4f} "
            f"best_k={int(best_fold_result['k'])} "
            f"best_bound={float(best_fold_result['B_total']):.4f} "
            f"fold_train_err={1.0 - float(fold_metrics['train_accuracy']):.4f} "
            f"fold_test_err={1.0 - fold_test_acc:.4f} "
            f"time={time.time() - fold_start_time:.1f}s",
            flush=True,
        )

        if best_certificate is None or float(best_fold_result["B_total"]) < float(best_certificate["best_bound"]):
            best_certificate = {
                "best_j": j,
                "best_k": int(best_fold_result["k"]),
                "best_bound": float(best_fold_result["B_total"]),
                "B_q1": float(best_fold_result["B_q1"]),
                "B_q2": float(best_fold_result["B_q2"]),
                "B_q3": float(B_q3),
                "c_j": float(c_j),
            }

        del fold_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best_certificate is None:
        raise RuntimeError("No certificate result was produced")

    confidence = 1.0 - float(spec.delta) - float(spec.delta_prime)
    certificate = {
        **best_certificate,
        "full_test_error": full_test_error,
        "gap_pp": 100.0 * (float(best_certificate["best_bound"]) - full_test_error),
        "delta": float(spec.delta),
        "delta_prime": float(spec.delta_prime),
        "confidence": confidence,
        "c_m": c_m,
        "m": m,
        "n": n,
        "J": int(spec.J),
        "K_set": [int(k) for k in spec.K_set],
        "U_source": "test_ds",
        "U_independent_of_training": True,
    }
    print(
        "[fold] "
        f"{run_label} complete: "
        f"final_train_err={1.0 - float(full_metrics['train_accuracy']):.4f} "
        f"final_test_err={full_test_error:.4f} "
        f"best_j={int(certificate['best_j'])} "
        f"best_k={int(certificate['best_k'])} "
        f"bound={float(certificate['best_bound']):.4f} "
        f"elapsed={time.time() - start_time:.1f}s",
        flush=True,
    )

    return {
        "spec": asdict(spec),
        "full_model": {
            "train_acc": float(full_metrics["train_accuracy"]),
            "test_acc": 1.0 - full_test_error,
        },
        "folds": fold_results,
        "certificate": certificate,
        "timing": {
            "total_seconds": float(time.time() - start_time),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    result = run_fold_experiment(spec, parse_device(args.device))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
