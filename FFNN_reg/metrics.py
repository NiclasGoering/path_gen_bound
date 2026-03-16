from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset


MetricValue = float | int | bool | None


@dataclass
class MetricConfig:
    metrics: bool
    n_metric: int
    metric_subset_size: int
    metric_batch_size: int
    metric_num_workers: int
    metric_use_train_subset: bool
    metric_autocast_dtype: str
    metric_empirical_loss: bool
    metric_parameter_norm: bool
    metric_spectral_complexity: bool
    metric_spectral_power_iters: int
    metric_margin_eps: float
    metric_pacbayes: bool
    metric_pacbayes_sigma_post: float
    metric_pacbayes_sigma_prior: float
    metric_pacbayes_mc_samples: int
    metric_pacbayes_delta: float
    metric_compression: bool
    metric_compression_prune_fraction: float
    metric_compression_quant_bits: int
    metric_compression_overhead_bits_per_tensor: int
    metric_compression_delta: float
    metric_compression_loss_delta: bool
    metric_path_norm: bool
    metric_sharpness: bool
    metric_sharpness_subset_size: int
    metric_sharpness_batch_size: int
    metric_sharpness_rho: float
    metric_sharpness_eta: float
    metric_sharpness_hessian_top_eig: bool
    metric_sharpness_power_iters: int
    metric_sharpness_compare_sam: bool

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "MetricConfig":
        return cls(
            metrics=bool(config["metrics"]),
            n_metric=int(config["n_metric"]),
            metric_subset_size=int(config["metric_subset_size"]),
            metric_batch_size=int(config["metric_batch_size"]),
            metric_num_workers=int(config["metric_num_workers"]),
            metric_use_train_subset=bool(config["metric_use_train_subset"]),
            metric_autocast_dtype=str(config["metric_autocast_dtype"]),
            metric_empirical_loss=bool(config["metric_empirical_loss"]),
            metric_parameter_norm=bool(config["metric_parameter_norm"]),
            metric_spectral_complexity=bool(config["metric_spectral_complexity"]),
            metric_spectral_power_iters=int(config["metric_spectral_power_iters"]),
            metric_margin_eps=float(config["metric_margin_eps"]),
            metric_pacbayes=bool(config["metric_pacbayes"]),
            metric_pacbayes_sigma_post=float(config["metric_pacbayes_sigma_post"]),
            metric_pacbayes_sigma_prior=float(config["metric_pacbayes_sigma_prior"]),
            metric_pacbayes_mc_samples=int(config["metric_pacbayes_mc_samples"]),
            metric_pacbayes_delta=float(config["metric_pacbayes_delta"]),
            metric_compression=bool(config["metric_compression"]),
            metric_compression_prune_fraction=float(config["metric_compression_prune_fraction"]),
            metric_compression_quant_bits=int(config["metric_compression_quant_bits"]),
            metric_compression_overhead_bits_per_tensor=int(config["metric_compression_overhead_bits_per_tensor"]),
            metric_compression_delta=float(config["metric_compression_delta"]),
            metric_compression_loss_delta=bool(config["metric_compression_loss_delta"]),
            metric_path_norm=bool(config["metric_path_norm"]),
            metric_sharpness=bool(config["metric_sharpness"]),
            metric_sharpness_subset_size=int(config["metric_sharpness_subset_size"]),
            metric_sharpness_batch_size=int(config["metric_sharpness_batch_size"]),
            metric_sharpness_rho=float(config["metric_sharpness_rho"]),
            metric_sharpness_eta=float(config["metric_sharpness_eta"]),
            metric_sharpness_hessian_top_eig=bool(config["metric_sharpness_hessian_top_eig"]),
            metric_sharpness_power_iters=int(config["metric_sharpness_power_iters"]),
            metric_sharpness_compare_sam=bool(config["metric_sharpness_compare_sam"]),
        )

    def any_enabled(self) -> bool:
        return self.metrics and any(
            [
                self.metric_empirical_loss,
                self.metric_parameter_norm,
                self.metric_spectral_complexity,
                self.metric_pacbayes,
                self.metric_compression,
                self.metric_path_norm,
                self.metric_sharpness,
            ]
        )


@dataclass
class MetricState:
    spectral_u: list[torch.Tensor | None] = field(default_factory=list)
    hessian_v: list[torch.Tensor | None] = field(default_factory=list)


def ordered_weight_matrices(model: nn.Module) -> list[torch.Tensor]:
    """Return dense layer weights in feedforward order, excluding biases."""
    hidden_layers = getattr(model, "hidden_layers")
    output_layer = getattr(model, "output_layer")
    weights = [layer.weight for layer in hidden_layers]
    weights.append(output_layer.weight)
    return weights


def iter_trainable_params(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield all trainable parameters in model order."""
    for param in model.parameters():
        if param.requires_grad:
            yield param


def all_trainable_params(model: nn.Module) -> list[torch.Tensor]:
    """Return all trainable parameters, including biases."""
    return list(iter_trainable_params(model))


def flatten_trainable_params(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Flatten parameters into one 1D tensor on the current device."""
    if not params:
        return torch.empty(0)
    return torch.cat([param.reshape(-1) for param in params], dim=0)


def build_fixed_subset_loader(
    dataset: Dataset,
    subset_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    use_subset: bool,
    pin_memory: bool,
) -> tuple[DataLoader, torch.Tensor]:
    """Build a deterministic fixed-subset DataLoader used for metric evaluation."""
    n = len(dataset)
    if use_subset:
        subset_n = min(max(subset_size, 1), n)
        generator = torch.Generator()
        generator.manual_seed(seed)
        indices = torch.randperm(n, generator=generator)[:subset_n]
        subset: Dataset = Subset(dataset, indices.tolist())
    else:
        indices = torch.arange(n, dtype=torch.long)
        subset = dataset
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    return loader, indices


def build_sharpness_loader(
    dataset: Dataset,
    metric_indices: torch.Tensor,
    subset_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    """Build a deterministic random sharpness subset from the metric subset indices."""
    if metric_indices.numel() == 0:
        raise ValueError("metric_indices cannot be empty")
    sharp_n = min(max(subset_size, 1), int(metric_indices.numel()))
    generator = torch.Generator()
    generator.manual_seed(seed)
    perm = torch.randperm(int(metric_indices.numel()), generator=generator)[:sharp_n]
    indices = metric_indices[perm].tolist()
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def _resolve_autocast_dtype(device: torch.device, autocast_dtype: str) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    dtype_name = autocast_dtype.strip().lower()
    if dtype_name in {"none", "off", "fp32", "float32"}:
        return None
    if dtype_name in {"bf16", "bfloat16"}:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dtype_name in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported metric_autocast_dtype: {autocast_dtype}")


def _autocast_context(device: torch.device, enabled: bool, autocast_dtype: str):
    dtype = _resolve_autocast_dtype(device, autocast_dtype)
    if dtype is None or not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _snapshot_params(params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [param.detach().clone() for param in params]


def _restore_params(params: Sequence[torch.Tensor], backups: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for param, backup in zip(params, backups):
            param.copy_(backup)


def _snapshot_grads(params: Sequence[torch.Tensor]) -> list[torch.Tensor | None]:
    grads: list[torch.Tensor | None] = []
    for param in params:
        grads.append(None if param.grad is None else param.grad.detach().clone())
    return grads


def _restore_grads(params: Sequence[torch.Tensor], grads: Sequence[torch.Tensor | None]) -> None:
    for param, grad in zip(params, grads):
        if grad is None:
            param.grad = None
        else:
            param.grad = grad


def _mean_ce_and_margins(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_autocast: bool,
    autocast_dtype: str,
    collect_margins: bool,
) -> dict[str, torch.Tensor]:
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_count = torch.zeros((), device=device, dtype=torch.float64)
    margin_batches: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast_context(device, use_autocast, autocast_dtype):
                logits = model(x)
                loss_sum = F.cross_entropy(logits, y, reduction="sum")
            total_loss += loss_sum.to(torch.float64)
            total_count += float(y.numel())

            if collect_margins:
                true_logits = logits.gather(1, y[:, None]).squeeze(1)
                masked = logits.clone()
                masked.scatter_(1, y[:, None], float("-inf"))
                max_other = masked.max(dim=1).values
                margin_batches.append((true_logits - max_other).to(torch.float32))

    margins = torch.cat(margin_batches, dim=0) if margin_batches else torch.empty(0, device=device, dtype=torch.float32)
    ce = (total_loss / total_count.clamp_min(1.0)).to(torch.float32)
    return {"empirical_train_ce": ce, "margins": margins}


def _parameter_norm_metrics(params: Sequence[torch.Tensor], device: torch.device) -> dict[str, MetricValue]:
    l2_sq = torch.zeros((), device=device, dtype=torch.float64)
    n_params = 0
    for param in params:
        p = param.detach().to(torch.float32)
        l2_sq += p.square().sum(dtype=torch.float64)
        n_params += p.numel()
    l2_sq_f = float(l2_sq.item())
    return {
        "parameter_l2_sq": l2_sq_f,
        "parameter_l2_norm": float(math.sqrt(max(l2_sq_f, 0.0))),
        "num_trainable_params": int(n_params),
    }


def _spectral_norms_and_frobenius(
    weights: Sequence[torch.Tensor],
    power_iters: int,
    state: MetricState,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    if len(state.spectral_u) != len(weights):
        state.spectral_u = [None for _ in weights]

    sigmas: list[torch.Tensor] = []
    fros: list[torch.Tensor] = []
    for idx, weight in enumerate(weights):
        w = weight.detach().to(torch.float32)
        out_dim, in_dim = w.shape
        u = state.spectral_u[idx]
        if u is None or u.numel() != out_dim or u.device != w.device:
            u = torch.randn(out_dim, device=w.device, dtype=torch.float32)
        u = F.normalize(u, dim=0, eps=1e-12)
        for _ in range(max(power_iters, 1)):
            v = F.normalize(w.T @ u, dim=0, eps=1e-12)
            u = F.normalize(w @ v, dim=0, eps=1e-12)
        sigma = u @ (w @ v)
        state.spectral_u[idx] = u.detach()
        sigmas.append(sigma.clamp_min(1e-12))
        fros.append(torch.linalg.norm(w, ord="fro"))
    return sigmas, fros


def _spectral_complexity_metrics(
    weights: Sequence[torch.Tensor],
    margins: torch.Tensor,
    config: MetricConfig,
    state: MetricState,
    train_size: int,
) -> dict[str, MetricValue]:
    sigmas, fros = _spectral_norms_and_frobenius(weights, config.metric_spectral_power_iters, state)
    sigma_tensor = torch.stack(sigmas)
    fro_tensor = torch.stack(fros)
    product_spectral = sigma_tensor.prod()
    stable_rank_term = torch.sqrt((fro_tensor.square() / sigma_tensor.square().clamp_min(1e-12)).sum())

    if margins.numel() == 0:
        margin_min = torch.tensor(0.0, device=product_spectral.device)
        margin_q10 = torch.tensor(0.0, device=product_spectral.device)
        margin_mean = torch.tensor(0.0, device=product_spectral.device)
        margin_pos_frac = torch.tensor(0.0, device=product_spectral.device)
    else:
        margin_min = margins.min()
        margin_q10 = torch.quantile(margins, 0.10)
        margin_mean = margins.mean()
        margin_pos_frac = (margins > 0).to(torch.float32).mean()

    margin_eps = float(config.metric_margin_eps)
    complexity_base = product_spectral * stable_rank_term
    denom_min = max(float(margin_min.item()), margin_eps)
    denom_q10 = max(float(margin_q10.item()), margin_eps)
    return {
        "product_spectral_norm": float(product_spectral.item()),
        "stable_rank_term": float(stable_rank_term.item()),
        "train_margin_min": float(margin_min.item()),
        "train_margin_q10": float(margin_q10.item()),
        "train_margin_mean": float(margin_mean.item()),
        "train_margin_positive_fraction": float(margin_pos_frac.item()),
        "train_margin_min_nonpositive": bool(float(margin_min.item()) <= 0.0),
        "spectral_complexity_minmargin": float((complexity_base / denom_min).item()),
        "spectral_complexity_q10margin": float((complexity_base / denom_q10).item()),
        "spectral_bound_proxy_minmargin": float((complexity_base / (denom_min * math.sqrt(max(train_size, 1)))).item()),
        "spectral_bound_proxy_q10margin": float((complexity_base / (denom_q10 * math.sqrt(max(train_size, 1)))).item()),
    }


def _dataset_mean_ce(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_autocast: bool,
    autocast_dtype: str,
) -> float:
    stats = _mean_ce_and_margins(model, loader, device, use_autocast, autocast_dtype, collect_margins=False)
    return float(stats["empirical_train_ce"].item())


def _noisy_train_ce(
    model: nn.Module,
    loader: DataLoader,
    params: Sequence[torch.Tensor],
    device: torch.device,
    sigma_post: float,
    mc_samples: int,
    use_autocast: bool,
    autocast_dtype: str,
) -> float:
    losses: list[float] = []
    for _ in range(max(mc_samples, 1)):
        backups = _snapshot_params(params)
        try:
            with torch.no_grad():
                for param in params:
                    noise = torch.randn_like(param, dtype=torch.float32) * sigma_post
                    param.add_(noise.to(param.dtype))
            losses.append(_dataset_mean_ce(model, loader, device, use_autocast, autocast_dtype))
        finally:
            _restore_params(params, backups)
    return float(sum(losses) / max(len(losses), 1))


def _pacbayes_metrics(
    model: nn.Module,
    loader: DataLoader,
    params: Sequence[torch.Tensor],
    train_size: int,
    empirical_train_ce: float,
    device: torch.device,
    config: MetricConfig,
    use_autocast: bool,
) -> dict[str, MetricValue]:
    sigma_post = float(config.metric_pacbayes_sigma_post)
    sigma_prior = float(config.metric_pacbayes_sigma_prior)
    if sigma_post <= 0.0 or sigma_prior <= 0.0:
        raise ValueError("PAC-Bayes sigmas must be positive")

    noisy_train_ce = _noisy_train_ce(
        model=model,
        loader=loader,
        params=params,
        device=device,
        sigma_post=sigma_post,
        mc_samples=config.metric_pacbayes_mc_samples,
        use_autocast=use_autocast,
        autocast_dtype=config.metric_autocast_dtype,
    )

    n_params = 0
    weight_sq_sum = 0.0
    for param in params:
        p = param.detach().to(torch.float32)
        n_params += p.numel()
        weight_sq_sum += float(p.square().sum().item())
    ratio = (sigma_post * sigma_post) / (sigma_prior * sigma_prior)
    kl = 0.5 * (
        n_params * (ratio - 1.0 - math.log(ratio))
        + weight_sq_sum / (sigma_prior * sigma_prior)
    )
    confidence = math.log((2.0 * math.sqrt(max(train_size, 1))) / max(config.metric_pacbayes_delta, 1e-12))
    bound_proxy_ce = noisy_train_ce + math.sqrt(max(kl + confidence, 0.0) / (2.0 * max(train_size - 1, 1)))
    return {
        "noisy_train_ce": noisy_train_ce,
        "pacbayes_kl_proxy": float(kl),
        "pacbayes_bound_proxy_ce": float(bound_proxy_ce),
        "sigma_post": sigma_post,
        "sigma_prior": sigma_prior,
        "pacbayes_mc_samples": int(config.metric_pacbayes_mc_samples),
        "pacbayes_empirical_train_ce": empirical_train_ce,
    }


def _largest_magnitude_mask(params: Sequence[torch.Tensor], prune_fraction: float) -> list[torch.Tensor]:
    if not 0.0 <= prune_fraction < 1.0:
        raise ValueError("metric_compression_prune_fraction must be in [0, 1)")
    flat_abs = flatten_trainable_params([param.detach().to(torch.float32).abs() for param in params])
    total_params = int(flat_abs.numel())
    keep = max(int(round((1.0 - prune_fraction) * total_params)), 0)
    if keep == 0:
        return [torch.zeros_like(param, dtype=torch.bool) for param in params]
    if keep >= total_params:
        return [torch.ones_like(param, dtype=torch.bool) for param in params]
    _, topk_idx = torch.topk(flat_abs, k=keep, largest=True, sorted=False)
    flat_mask = torch.zeros(total_params, device=flat_abs.device, dtype=torch.bool)
    flat_mask[topk_idx] = True
    masks: list[torch.Tensor] = []
    start = 0
    for param in params:
        end = start + param.numel()
        masks.append(flat_mask[start:end].view_as(param))
        start = end
    return masks


def _quantize_tensor_symmetric(tensor: torch.Tensor, bits: int) -> torch.Tensor:
    if bits < 1:
        raise ValueError("quantization bits must be >= 1")
    t = tensor.to(torch.float32)
    max_abs = t.abs().max()
    if float(max_abs.item()) == 0.0:
        return t
    qmax = (1 << (bits - 1)) - 1
    if qmax <= 0:
        return torch.sign(t) * max_abs
    scale = max_abs / float(qmax)
    quantized = torch.round(t / scale).clamp(-qmax, qmax) * scale
    return quantized


def _compression_loss_delta(
    model: nn.Module,
    loader: DataLoader,
    params: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    quant_bits: int,
    baseline_ce: float,
    device: torch.device,
    use_autocast: bool,
    autocast_dtype: str,
) -> float:
    backups = _snapshot_params(params)
    try:
        with torch.no_grad():
            for param, mask in zip(params, masks):
                pruned = param.detach().to(torch.float32) * mask.to(torch.float32)
                quantized = _quantize_tensor_symmetric(pruned, quant_bits)
                param.copy_(quantized.to(param.dtype))
        compressed_ce = _dataset_mean_ce(model, loader, device, use_autocast, autocast_dtype)
    finally:
        _restore_params(params, backups)
    return float(compressed_ce - baseline_ce)


def _compression_metrics(
    model: nn.Module,
    loader: DataLoader,
    params: Sequence[torch.Tensor],
    empirical_train_ce: float,
    train_size: int,
    device: torch.device,
    config: MetricConfig,
    use_autocast: bool,
) -> dict[str, MetricValue]:
    masks = _largest_magnitude_mask(params, config.metric_compression_prune_fraction)
    survivor_tensor = torch.zeros((), device=params[0].device, dtype=torch.int64)
    for mask in masks:
        survivor_tensor = survivor_tensor + mask.sum(dtype=torch.int64)
    survivors = int(survivor_tensor.item())
    total_params = int(sum(param.numel() for param in params))
    num_tensors = len(params)
    index_bits = math.ceil(math.log2(max(total_params, 2)))
    bits_total = (
        survivors * int(config.metric_compression_quant_bits)
        + survivors * index_bits
        + num_tensors * int(config.metric_compression_overhead_bits_per_tensor)
    )
    result: dict[str, MetricValue] = {
        "compression_survivors": survivors,
        "compression_density": float(survivors / max(total_params, 1)),
        "compression_prune_fraction": float(config.metric_compression_prune_fraction),
        "compression_quant_bits": int(config.metric_compression_quant_bits),
        "compression_bits_total": int(bits_total),
        "compression_bits_per_param": float(bits_total / max(total_params, 1)),
        "compression_bound_proxy": float(
            math.sqrt(
                max(bits_total + math.log(1.0 / max(config.metric_compression_delta, 1e-12)), 0.0)
                / max(train_size, 1)
            )
        ),
    }
    if config.metric_compression_loss_delta:
        result["compression_loss_delta"] = _compression_loss_delta(
            model=model,
            loader=loader,
            params=params,
            masks=masks,
            quant_bits=config.metric_compression_quant_bits,
            baseline_ce=empirical_train_ce,
            device=device,
            use_autocast=use_autocast,
            autocast_dtype=config.metric_autocast_dtype,
        )
    return result


def _path_norm_metrics(weights: Sequence[torch.Tensor], train_size: int) -> dict[str, MetricValue]:
    q = torch.ones(weights[0].shape[1], device=weights[0].device, dtype=torch.float32)
    for weight in weights:
        q = weight.detach().to(torch.float32).square() @ q
    path_norm_sq = q.sum()
    path_norm_sq_f = float(path_norm_sq.item())
    return {
        "path_norm_sq": path_norm_sq_f,
        "path_norm": float(math.sqrt(max(path_norm_sq_f, 0.0))),
        "path_norm_bound_proxy": float(math.sqrt(max(path_norm_sq_f, 0.0)) / math.sqrt(max(train_size, 1))),
    }


def _weight_only_params(model: nn.Module) -> list[torch.Tensor]:
    """Return weight tensors only, used for spectral/path/sharpness metrics."""
    return ordered_weight_matrices(model)


def _subset_mean_ce_with_grad(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss = total_loss + F.cross_entropy(logits, y, reduction="sum")
        total_count += y.numel()
    return total_loss / max(total_count, 1)


def _apply_perturbation(params: Sequence[torch.Tensor], perturbations: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for param, perturb in zip(params, perturbations):
            param.add_(perturb.to(param.dtype))


def _eval_loader_ce_fp32(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    return _dataset_mean_ce(model, loader, device, use_autocast=False, autocast_dtype="fp32")


def _hessian_top_eig(
    model: nn.Module,
    loader: DataLoader,
    weight_params: Sequence[torch.Tensor],
    state: MetricState,
    power_iters: int,
    device: torch.device,
) -> float:
    if len(state.hessian_v) != len(weight_params):
        state.hessian_v = [None for _ in weight_params]

    vectors: list[torch.Tensor] = []
    for idx, param in enumerate(weight_params):
        vec = state.hessian_v[idx]
        if vec is None or vec.shape != param.shape or vec.device != param.device:
            vec = torch.randn_like(param, dtype=torch.float32)
        vectors.append(vec)

    def normalize(vs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        for vec in vs:
            norm_sq = norm_sq + vec.to(torch.float32).square().sum()
        inv = torch.rsqrt(norm_sq.clamp_min(1e-12))
        return [vec.to(torch.float32) * inv for vec in vs]

    vectors = normalize(vectors)
    eigenvalue = 0.0
    for _ in range(max(power_iters, 1)):
        model.zero_grad(set_to_none=True)
        loss = _subset_mean_ce_with_grad(model, loader, device)
        grads = torch.autograd.grad(loss, weight_params, create_graph=True)
        dot = torch.zeros((), device=device, dtype=torch.float32)
        for grad, vec in zip(grads, vectors):
            dot = dot + (grad.to(torch.float32) * vec).sum()
        hvps = torch.autograd.grad(dot, weight_params, retain_graph=False)
        hvps32 = [hvp.to(torch.float32) for hvp in hvps]
        vectors = normalize(hvps32)
        eigenvalue_tensor = torch.zeros((), device=device, dtype=torch.float32)
        for vec, hvp in zip(vectors, hvps32):
            eigenvalue_tensor = eigenvalue_tensor + (vec * hvp).sum()
        eigenvalue = float(eigenvalue_tensor.item())

    state.hessian_v = [vec.detach() for vec in vectors]
    return eigenvalue


def _sharpness_metrics(
    model: nn.Module,
    loader: DataLoader,
    state: MetricState,
    config: MetricConfig,
    device: torch.device,
) -> dict[str, MetricValue]:
    """Compute adaptive sharpness proxies.

    The default metric is ASAM-style normalized sharpness because naive raw
    parameter-space sharpness is not scale-invariant for ReLU networks.
    """
    weight_params = _weight_only_params(model)
    all_params = all_trainable_params(model)
    grad_backups = _snapshot_grads(all_params)
    model.zero_grad(set_to_none=True)
    model.eval()

    param_backups = _snapshot_params(weight_params)
    try:
        base_loss = _subset_mean_ce_with_grad(model, loader, device)
        grads = torch.autograd.grad(
            base_loss,
            weight_params,
            create_graph=config.metric_sharpness_hessian_top_eig,
        )

        scaled_grads: list[torch.Tensor] = []
        scaled_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        eta = float(config.metric_sharpness_eta)
        for param, grad in zip(weight_params, grads):
            scaled = (param.detach().to(torch.float32).abs() + eta) * grad.to(torch.float32)
            scaled_grads.append(scaled)
            scaled_norm_sq = scaled_norm_sq + scaled.square().sum()
        scaled_norm = torch.sqrt(scaled_norm_sq.clamp_min(1e-12))
        perturbations = [config.metric_sharpness_rho * grad / scaled_norm for grad in scaled_grads]

        _apply_perturbation(weight_params, perturbations)
        perturbed_loss = _eval_loader_ce_fp32(model, loader, device)

        base_loss_f = float(base_loss.detach().item())
        normalized = perturbed_loss - base_loss_f
        result: dict[str, MetricValue] = {
            "sharpness_base_loss": base_loss_f,
            "sharpness_perturbed_loss": float(perturbed_loss),
            "normalized_sharpness": float(normalized),
            "normalized_sharpness_relative": float(normalized / max(base_loss_f, 1e-12)),
            "sharpness_rho": float(config.metric_sharpness_rho),
            "sharpness_eta": eta,
        }

        if config.metric_sharpness_compare_sam:
            _restore_params(weight_params, param_backups)
            grad_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
            raw_grads = [grad.to(torch.float32) for grad in grads]
            for grad in raw_grads:
                grad_norm_sq = grad_norm_sq + grad.square().sum()
            grad_norm = torch.sqrt(grad_norm_sq.clamp_min(1e-12))
            sam_perturbations = [config.metric_sharpness_rho * grad / grad_norm for grad in raw_grads]
            _apply_perturbation(weight_params, sam_perturbations)
            sam_loss = _eval_loader_ce_fp32(model, loader, device)
            result["sam_sharpness"] = float(sam_loss - base_loss_f)

        _restore_params(weight_params, param_backups)
        if config.metric_sharpness_hessian_top_eig:
            result["hessian_top_eig"] = float(
                _hessian_top_eig(
                    model=model,
                    loader=loader,
                    weight_params=weight_params,
                    state=state,
                    power_iters=config.metric_sharpness_power_iters,
                    device=device,
                )
            )
        return result
    finally:
        _restore_params(weight_params, param_backups)
        model.zero_grad(set_to_none=True)
        _restore_grads(all_params, grad_backups)


def compute_all_metrics(
    model: nn.Module,
    metric_loader: DataLoader,
    sharpness_loader: DataLoader,
    device: torch.device,
    train_size: int,
    config: MetricConfig,
    state: MetricState,
    use_autocast: bool,
) -> dict[str, MetricValue]:
    """Compute enabled proxy metrics on fixed training subsets.

    Spectral/path/sharpness use weights only. Parameter-norm, PAC-Bayes, and
    compression metrics use all trainable parameters, including biases.
    """
    if not config.any_enabled():
        return {}

    results: dict[str, MetricValue] = {}
    trainable_params = all_trainable_params(model)
    weights = ordered_weight_matrices(model)

    need_ce_and_margins = any(
        [
            config.metric_empirical_loss,
            config.metric_spectral_complexity,
            config.metric_pacbayes,
            config.metric_compression and config.metric_compression_loss_delta,
        ]
    )
    ce_and_margins: dict[str, torch.Tensor] | None = None
    empirical_train_ce = 0.0
    if need_ce_and_margins:
        ce_and_margins = _mean_ce_and_margins(
            model,
            metric_loader,
            device,
            use_autocast,
            config.metric_autocast_dtype,
            collect_margins=config.metric_spectral_complexity,
        )
        empirical_train_ce = float(ce_and_margins["empirical_train_ce"].item())
        if config.metric_empirical_loss:
            results["empirical_train_ce"] = empirical_train_ce

    if config.metric_parameter_norm:
        results.update(_parameter_norm_metrics(trainable_params, device))

    if config.metric_spectral_complexity:
        if ce_and_margins is None:
            raise RuntimeError("Margins were required but not computed")
        results.update(_spectral_complexity_metrics(weights, ce_and_margins["margins"], config, state, train_size))

    if config.metric_pacbayes:
        results.update(
            _pacbayes_metrics(
                model=model,
                loader=metric_loader,
                params=trainable_params,
                train_size=train_size,
                empirical_train_ce=empirical_train_ce,
                device=device,
                config=config,
                use_autocast=use_autocast,
            )
        )

    if config.metric_compression:
        results.update(
            _compression_metrics(
                model=model,
                loader=metric_loader,
                params=trainable_params,
                empirical_train_ce=empirical_train_ce,
                train_size=train_size,
                device=device,
                config=config,
                use_autocast=use_autocast,
            )
        )

    if config.metric_path_norm:
        results.update(_path_norm_metrics(weights, train_size))

    if config.metric_sharpness:
        results.update(_sharpness_metrics(model, sharpness_loader, state, config, device))

    return results
