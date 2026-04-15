import gc
import json
import time
import yaml
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.multiprocessing as mp

from run import (
    FFNN,
    atomic_write_json,
    compute_effective_learning_rate,
    get_dataloaders,
    get_dataset_config,
    make_model_checkpoint_path,
    save_model_checkpoint,
    train_model,
)


def make_job_snapshot_path(output_dir, depth, width):
    return Path(output_dir) / "supplementary_job_results" / f"d{depth:02d}_w{width:04d}.json"


def update_job_snapshot(output_dir, snapshot):
    snapshot = dict(snapshot)
    snapshot["updated_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(
        make_job_snapshot_path(output_dir, snapshot["depth"], snapshot["width"]),
        snapshot,
    )


def collect_supplementary_snapshots(output_dir):
    job_dir = Path(output_dir) / "supplementary_job_results"
    if not job_dir.exists():
        return []

    snapshots = []
    for path in sorted(job_dir.glob("d*_w*.json")):
        try:
            with open(path) as f:
                snapshots.append(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: failed to read {path}: {e}", flush=True)

    return sorted(snapshots, key=lambda r: (r.get("depth", -1), r.get("width", -1)))


def extract_all(model, loader, device, include_magnitudes=True):
    """
    Extract continuous last-layer features, sign codes, logits, labels.
    Returns CPU tensors.
    """
    model.eval()
    all_logits = []
    all_h = []
    all_signs = []
    all_magnitudes = []
    all_labels = []

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            x = inputs.view(inputs.size(0), -1)
            for layer in model.hidden_layers:
                x = model.activation(layer(x))
            last_h = x
            signs = torch.sign(last_h)
            signs[signs == 0] = 1.0
            logits = model.output_layer(last_h)

            all_logits.append(logits.cpu())
            all_h.append(last_h.cpu())
            all_signs.append(signs.to(torch.int8).cpu())
            if include_magnitudes:
                all_magnitudes.append(last_h.abs().cpu())
            all_labels.append(targets)

    result = {
        "logits": torch.cat(all_logits, dim=0),
        "last_h": torch.cat(all_h, dim=0),
        "signs": torch.cat(all_signs, dim=0),
        "labels": torch.cat(all_labels, dim=0),
    }
    if include_magnitudes:
        result["magnitudes"] = torch.cat(all_magnitudes, dim=0)
    return result


def compute_class_means(features, labels, num_classes):
    d = features.size(1)
    class_means = torch.zeros(num_classes, d, dtype=features.dtype)
    class_counts = torch.bincount(labels, minlength=num_classes)
    for c in range(num_classes):
        mask = (labels == c)
        if mask.any():
            class_means[c] = features[mask].mean(dim=0)
    mu_global = features.mean(dim=0)
    return class_means, class_counts, mu_global


def prepare_gate_only_parameters(train_magnitudes, w_out, b_out):
    nu = train_magnitudes.mean(dim=0)
    w_tilde = w_out * nu.unsqueeze(0)
    pairwise = (w_tilde[:, None, :] - w_tilde[None, :, :]).abs()
    w_inf = pairwise.amax().item()
    w_mean = pairwise.mean().item()
    return {
        "nu": nu,
        "w_tilde": w_tilde,
        "b_out": b_out,
        "w_inf": w_inf,
        "w_mean": w_mean,
    }


def summarise_array(values, prefix):
    values = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
    }


def compute_gate_metrics(signs, logits, labels, gate_params):
    signs_f = signs.float()
    f_tilde = signs_f @ gate_params["w_tilde"].T + gate_params["b_out"].unsqueeze(0)
    y_gate = f_tilde.argmax(dim=1)
    y_net = logits.argmax(dim=1)

    gate_only_acc = (y_gate == labels).float().mean().item()
    epsilon_1 = (y_gate != y_net).float().mean().item()

    f_at_y_net = f_tilde.gather(1, y_net.unsqueeze(1)).squeeze(1)
    competitor = f_tilde.clone()
    competitor.scatter_(1, y_net.unsqueeze(1), float("-inf"))
    gamma_tilde = f_at_y_net - competitor.max(dim=1).values

    if gate_params["w_inf"] > 1e-12:
        b_over_d = gamma_tilde / gate_params["w_inf"] / signs.size(1)
    else:
        b_over_d = torch.zeros_like(gamma_tilde)
    if gate_params["w_mean"] > 1e-12:
        b_over_d_avg = gamma_tilde / gate_params["w_mean"] / signs.size(1)
    else:
        b_over_d_avg = torch.zeros_like(gamma_tilde)

    result = {
        "w_inf": gate_params["w_inf"],
        "w_mean": gate_params["w_mean"],
        "gate_only_acc": gate_only_acc,
        "epsilon_1": epsilon_1,
    }
    result.update(summarise_array(gamma_tilde.numpy(), "gamma_tilde"))
    result.update(summarise_array(b_over_d.numpy(), "B_over_D"))
    result.update(summarise_array(b_over_d_avg.numpy(), "B_over_D_avg"))
    return result


def compute_nc_metrics(train_features, train_labels, w_out, num_classes):
    n = train_features.size(0)
    class_means, class_counts, mu_global = compute_class_means(
        train_features, train_labels, num_classes
    )

    sw = 0.0
    for c in range(num_classes):
        mask = (train_labels == c)
        if not mask.any():
            continue
        centered = train_features[mask] - class_means[c]
        sw += centered.square().sum().item()
    sw /= max(n, 1)

    centered_means = class_means - mu_global
    sb = (
        class_counts.float().unsqueeze(1) * centered_means.square()
    ).sum().item() / max(n, 1)
    nc1 = sw / (sb + 1e-12)

    valid = class_counts > 0
    valid_means = centered_means[valid]
    valid_weights = w_out[valid]
    if valid_means.size(0) >= 2:
        normed_means = valid_means / (valid_means.norm(dim=1, keepdim=True) + 1e-12)
        cos_mat = normed_means @ normed_means.T
        offdiag_mask = ~torch.eye(cos_mat.size(0), dtype=torch.bool)
        offdiag = cos_mat[offdiag_mask]
        nc2_mean = offdiag.mean().item()
        nc2_std = offdiag.std(unbiased=False).item()
        nc2_target = -1.0 / (valid_means.size(0) - 1)
        nc2_dev = abs(nc2_mean - nc2_target)
    else:
        normed_means = valid_means
        nc2_mean = 0.0
        nc2_std = 0.0
        nc2_dev = 0.0

    if valid_means.size(0) > 0:
        normed_weights = valid_weights / (valid_weights.norm(dim=1, keepdim=True) + 1e-12)
        nc3 = (normed_weights * normed_means).sum(dim=1).mean().item()
    else:
        nc3 = 0.0

    return {
        "nc1_sw_over_sb": nc1,
        "nc2_offdiag_cos_mean": nc2_mean,
        "nc2_offdiag_cos_std": nc2_std,
        "nc2_etf_deviation": nc2_dev,
        "nc3_weight_mean_alignment": nc3,
        "class_means": class_means,
    }


def compute_ncm_test_accuracy(test_features, test_labels, class_means):
    dists = torch.cdist(test_features, class_means)
    pred = dists.argmin(dim=1)
    return (pred == test_labels).float().mean().item()


def compute_sign_purity(signs, labels, num_classes):
    code_to_labels = defaultdict(list)
    code_to_size = defaultdict(int)
    class_totals = torch.bincount(labels, minlength=num_classes).tolist()
    pure_points_by_class = [0 for _ in range(num_classes)]
    pure_code_sizes = []

    for i in range(signs.size(0)):
        digest = hashlib.md5(signs[i].numpy().tobytes()).digest()
        lbl = labels[i].item()
        code_to_labels[digest].append(lbl)
        code_to_size[digest] += 1

    n_pure_codes = 0
    n_impure_codes = 0
    pure_point_count = 0
    for digest, lbls in code_to_labels.items():
        unique = set(lbls)
        size = code_to_size[digest]
        if len(unique) == 1:
            label = next(iter(unique))
            n_pure_codes += 1
            pure_point_count += size
            pure_code_sizes.append(size)
            pure_points_by_class[label] += size
        else:
            n_impure_codes += 1

    purity_by_class = {}
    for c in range(num_classes):
        denom = class_totals[c]
        purity_by_class[str(c)] = float(pure_points_by_class[c] / denom) if denom > 0 else 0.0

    return {
        "sign_purity": float(pure_point_count / max(signs.size(0), 1)),
        "n_pure_codes": n_pure_codes,
        "n_impure_codes": n_impure_codes,
        "n_distinct_codes": len(code_to_labels),
        "largest_pure_code_size": max(pure_code_sizes) if pure_code_sizes else 0,
        "mean_pure_code_size": float(np.mean(pure_code_sizes)) if pure_code_sizes else 0.0,
        "purity_by_class": purity_by_class,
    }


def compute_radius_metrics(features, labels, num_classes, sample_points_per_class=1000, between_pairs=5000):
    within_radii = []
    for c in range(num_classes):
        feats_c = features[labels == c]
        n_c = feats_c.size(0)
        if n_c < 2:
            within_radii.append(0.0)
            continue
        k = min(sample_points_per_class, n_c)
        idx = torch.randperm(n_c)[:k]
        sub = feats_c[idx]
        dists = torch.cdist(sub, sub)
        upper = torch.triu(torch.ones(k, k, dtype=torch.bool), diagonal=1)
        if upper.any():
            within_radii.append(dists[upper].mean().item())
        else:
            within_radii.append(0.0)

    within_mean = float(np.mean(within_radii)) if within_radii else 0.0
    within_max = float(np.max(within_radii)) if within_radii else 0.0
    within_min = float(np.min(within_radii)) if within_radii else 0.0

    sub_n = min(10000, features.size(0))
    sub_idx = torch.randperm(features.size(0))[:sub_n]
    sub_feats = features[sub_idx]
    sub_labels = labels[sub_idx]
    i1 = torch.randint(0, sub_n, (between_pairs * 2,))
    i2 = torch.randint(0, sub_n, (between_pairs * 2,))
    diff_mask = sub_labels[i1] != sub_labels[i2]
    if diff_mask.any():
        chosen = diff_mask.nonzero(as_tuple=True)[0][:between_pairs]
        between = (sub_feats[i1[chosen]] - sub_feats[i2[chosen]]).norm(dim=1)
        between_mean = float(between.mean().item()) if between.numel() else 0.0
    else:
        between_mean = 0.0

    return {
        "within_class_radius_mean": within_mean,
        "within_class_radius_max": within_max,
        "within_class_radius_min": within_min,
        "between_class_radius_mean": between_mean,
        "radius_ratio": between_mean / (within_mean + 1e-12),
    }


def run_single_job(depth, width, gpu_id, cfg):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    seed = cfg["seed"] + depth * 100 + width
    torch.manual_seed(seed)
    np.random.seed(seed)

    tag = f"[d={depth:>2d} w={width:>4d} gpu={gpu_id}]"
    checkpoint_path = make_model_checkpoint_path(cfg["output_dir"], depth, width)
    print(f"{datetime.now():%H:%M:%S} {tag} Starting supplementary metrics", flush=True)
    snapshot = {
        "depth": depth,
        "width": width,
        "gpu_id": gpu_id,
        "seed": seed,
        "status": "running",
        "stage": "starting",
        "checkpoint_path": str(checkpoint_path),
    }
    update_job_snapshot(cfg["output_dir"], snapshot)

    try:
        snapshot["stage"] = "loading_data"
        update_job_snapshot(cfg["output_dir"], snapshot)
        train_loader, test_loader, train_eval_loader = get_dataloaders(
            cfg["dataset"],
            cfg["batch_size"],
            cfg.get("train_subset"),
            cfg.get("test_subset"),
            cfg.get("num_workers", 2),
        )

        snapshot["stage"] = "training"
        update_job_snapshot(cfg["output_dir"], snapshot)
        model = FFNN(
            depth,
            width,
            activation=cfg["activation"],
            input_dim=cfg["input_dim"],
            num_classes=cfg["num_classes"],
            parameterization=cfg.get("parameterization", "standard"),
            mup_reference_width=cfg.get("mup_reference_width", 128),
        )
        train_time = None
        if cfg.get("reuse_saved_models", True) and checkpoint_path.exists():
            snapshot["stage"] = "loading_checkpoint"
            update_job_snapshot(cfg["output_dir"], snapshot)
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
            model.load_state_dict(state_dict)
            train_time = checkpoint.get("train_time_sec") if isinstance(checkpoint, dict) else None
            snapshot["loaded_checkpoint"] = str(checkpoint_path)
            if train_time is not None:
                snapshot["train_time_sec"] = float(train_time)
            snapshot["stage"] = "checkpoint_loaded"
            update_job_snapshot(cfg["output_dir"], snapshot)
            print(f"{datetime.now():%H:%M:%S} {tag} Loaded checkpoint {checkpoint_path.name}", flush=True)
        else:
            effective_lr, _ = compute_effective_learning_rate(cfg, width=width, depth=depth)
            t0 = time.time()
            train_model(
                model,
                train_loader,
                device,
                cfg["epochs"],
                effective_lr,
                optimizer_name=cfg.get("optimizer", "adamw"),
                weight_decay=cfg.get("weight_decay", 0.0),
                gradient_clip_norm=cfg.get("gradient_clip_norm", 0.0),
            )
            train_time = time.time() - t0
            snapshot["train_time_sec"] = train_time
            if cfg.get("save_final_models", True):
                saved_checkpoint_path = save_model_checkpoint(
                    cfg["output_dir"],
                    model,
                    depth=depth,
                    width=width,
                    seed=seed,
                    cfg=cfg,
                    train_time_sec=train_time,
                )
                snapshot["checkpoint_path"] = str(saved_checkpoint_path)
            snapshot["stage"] = "trained"
            update_job_snapshot(cfg["output_dir"], snapshot)
            print(f"{datetime.now():%H:%M:%S} {tag} Trained ({train_time:.0f}s)", flush=True)
        model.to(device)

        w_out = model.output_layer.weight.detach().cpu()
        b_out = model.output_layer.bias.detach().cpu()

        snapshot["stage"] = "extracting_train"
        update_job_snapshot(cfg["output_dir"], snapshot)
        train_data = extract_all(model, train_eval_loader, device, include_magnitudes=True)
        train_acc = (train_data["logits"].argmax(dim=1) == train_data["labels"]).float().mean().item()
        gate_params = prepare_gate_only_parameters(train_data["magnitudes"], w_out, b_out)
        em_train = compute_gate_metrics(train_data["signs"], train_data["logits"], train_data["labels"], gate_params)
        nc_train = compute_nc_metrics(train_data["last_h"], train_data["labels"], w_out, cfg["num_classes"])
        purity = compute_sign_purity(train_data["signs"], train_data["labels"], cfg["num_classes"])
        radius = compute_radius_metrics(
            train_data["last_h"],
            train_data["labels"],
            cfg["num_classes"],
            sample_points_per_class=cfg.get("radius_sample_points_per_class", 1000),
            between_pairs=cfg.get("radius_between_pairs", 5000),
        )
        class_means = nc_train.pop("class_means")
        snapshot.update({
            "stage": "computed_train_metrics",
            "train_acc": train_acc,
            "w_inf": gate_params["w_inf"],
            "w_mean": gate_params["w_mean"],
            "B_over_D_train_median": em_train["B_over_D_median"],
            "B_over_D_avg_train_median": em_train["B_over_D_avg_median"],
            "sign_purity": purity["sign_purity"],
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(
            f"{datetime.now():%H:%M:%S} {tag} Train metrics: "
            f"acc={train_acc:.4f} B/D={em_train['B_over_D_median']:.4f} purity={purity['sign_purity']:.4f}",
            flush=True,
        )

        del train_data
        gc.collect()

        snapshot["stage"] = "extracting_test"
        update_job_snapshot(cfg["output_dir"], snapshot)
        test_data = extract_all(model, test_loader, device, include_magnitudes=False)
        test_acc = (test_data["logits"].argmax(dim=1) == test_data["labels"]).float().mean().item()
        em_test = compute_gate_metrics(test_data["signs"], test_data["logits"], test_data["labels"], gate_params)
        nc4_test_acc = compute_ncm_test_accuracy(test_data["last_h"], test_data["labels"], class_means)
        snapshot.update({
            "stage": "computed_test_metrics",
            "test_acc": test_acc,
            "B_over_D_test_median": em_test["B_over_D_median"],
            "B_over_D_avg_test_median": em_test["B_over_D_avg_median"],
            "nc4_ncm_test_acc": nc4_test_acc,
            "epsilon_1": em_test["epsilon_1"],
        })
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(
            f"{datetime.now():%H:%M:%S} {tag} Test metrics: "
            f"acc={test_acc:.4f} B/D={em_test['B_over_D_median']:.4f} "
            f"NC4={nc4_test_acc:.4f} eps1={em_test['epsilon_1']:.4f}",
            flush=True,
        )

        result = {
            "depth": depth,
            "width": width,
            "seed": seed,
            "checkpoint_path": snapshot.get("checkpoint_path"),
            "train_acc": train_acc,
            "test_acc": test_acc,
            "w_inf": gate_params["w_inf"],
            "w_mean": gate_params["w_mean"],
            "gamma_tilde_train_median": em_train["gamma_tilde_median"],
            "gamma_tilde_train_mean": em_train["gamma_tilde_mean"],
            "gamma_tilde_train_p10": em_train["gamma_tilde_p10"],
            "gamma_tilde_train_p90": em_train["gamma_tilde_p90"],
            "B_over_D_train_median": em_train["B_over_D_median"],
            "B_over_D_train_mean": em_train["B_over_D_mean"],
            "B_over_D_train_p10": em_train["B_over_D_p10"],
            "B_over_D_train_p90": em_train["B_over_D_p90"],
            "B_over_D_avg_train_median": em_train["B_over_D_avg_median"],
            "B_over_D_avg_train_mean": em_train["B_over_D_avg_mean"],
            "B_over_D_avg_train_p10": em_train["B_over_D_avg_p10"],
            "B_over_D_avg_train_p90": em_train["B_over_D_avg_p90"],
            "gate_only_train_acc": em_train["gate_only_acc"],
            "gamma_tilde_test_median": em_test["gamma_tilde_median"],
            "gamma_tilde_test_mean": em_test["gamma_tilde_mean"],
            "gamma_tilde_test_p10": em_test["gamma_tilde_p10"],
            "gamma_tilde_test_p90": em_test["gamma_tilde_p90"],
            "B_over_D_test_median": em_test["B_over_D_median"],
            "B_over_D_test_mean": em_test["B_over_D_mean"],
            "B_over_D_test_p10": em_test["B_over_D_p10"],
            "B_over_D_test_p90": em_test["B_over_D_p90"],
            "B_over_D_avg_test_median": em_test["B_over_D_avg_median"],
            "B_over_D_avg_test_mean": em_test["B_over_D_avg_mean"],
            "B_over_D_avg_test_p10": em_test["B_over_D_avg_p10"],
            "B_over_D_avg_test_p90": em_test["B_over_D_avg_p90"],
            "gate_only_test_acc": em_test["gate_only_acc"],
            "epsilon_1": em_test["epsilon_1"],
            "nc1_sw_over_sb": nc_train["nc1_sw_over_sb"],
            "nc2_offdiag_cos_mean": nc_train["nc2_offdiag_cos_mean"],
            "nc2_offdiag_cos_std": nc_train["nc2_offdiag_cos_std"],
            "nc2_etf_deviation": nc_train["nc2_etf_deviation"],
            "nc3_weight_mean_alignment": nc_train["nc3_weight_mean_alignment"],
            "nc4_ncm_test_acc": nc4_test_acc,
            **purity,
            **radius,
        }
        snapshot.update(result)
        snapshot["status"] = "complete"
        snapshot["stage"] = "done"
        update_job_snapshot(cfg["output_dir"], snapshot)
        print(f"{datetime.now():%H:%M:%S} {tag} Done.", flush=True)
        return result

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"{datetime.now():%H:%M:%S} {tag} OOM — skipping", flush=True)
            torch.cuda.empty_cache()
            result = {"depth": depth, "width": width, "error": "OOM"}
            snapshot.update(result)
            snapshot["status"] = "error"
            snapshot["stage"] = "oom"
            update_job_snapshot(cfg["output_dir"], snapshot)
            return result
        raise
    except Exception as e:
        snapshot["status"] = "error"
        snapshot["stage"] = "failed"
        snapshot["error"] = str(e)
        update_job_snapshot(cfg["output_dir"], snapshot)
        raise


def worker_fn(gpu_id, job_queue, result_list, cfg):
    while True:
        try:
            depth, width = job_queue.get_nowait()
        except Exception:
            break
        result_list.append(run_single_job(depth, width, gpu_id, cfg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cfg["dataset"] = cfg.get("dataset", "cifar10").lower()
    cfg["activation"] = cfg.get("activation", "silu").lower()
    dataset_cfg = get_dataset_config(cfg["dataset"])
    cfg.setdefault("num_classes", dataset_cfg["num_classes"])
    cfg["input_dim"] = dataset_cfg["input_dim"]
    cfg["dataset_display_name"] = dataset_cfg["display_name"]
    cfg.setdefault("num_workers", 2)

    output_dir = Path(cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = config_path.parent / output_dir
    output_dir = output_dir.resolve()
    cfg["output_dir"] = str(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    jobs = [(d, w) for d in sorted(cfg["depths"]) for w in sorted(cfg["widths"])]
    print(f"Total jobs: {len(jobs)}", flush=True)
    print(f"Dataset: {cfg['dataset_display_name']}", flush=True)
    print(f"Activation: {cfg['activation']}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    num_gpus = cfg["num_gpus"]
    if not torch.cuda.is_available() or torch.cuda.device_count() < num_gpus:
        available = torch.cuda.device_count() if torch.cuda.is_available() else 0
        print(
            f"Warning: requested {num_gpus} GPUs but {available} available. Running sequentially.",
            flush=True,
        )
        all_results = []
        dev_id = 0 if available > 0 else "cpu"
        for depth, width in jobs:
            result = run_single_job(depth, width, dev_id if isinstance(dev_id, str) else 0, cfg)
            all_results.append(result)
            atomic_write_json(output_dir / "supplementary_metrics.partial.json", all_results)
    else:
        manager = mp.Manager()
        result_list = manager.list()
        gpu_queues = [manager.Queue() for _ in range(num_gpus)]
        for i, (d, w) in enumerate(jobs):
            gpu_queues[i % num_gpus].put((d, w))

        processes = []
        for gpu_id in range(num_gpus):
            p = mp.Process(target=worker_fn, args=(gpu_id, gpu_queues[gpu_id], result_list, cfg))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        all_results = collect_supplementary_snapshots(output_dir)
        if not all_results:
            all_results = list(result_list)

    metrics_path = output_dir / "supplementary_metrics.json"
    atomic_write_json(output_dir / "supplementary_metrics.partial.json", all_results)
    atomic_write_json(metrics_path, all_results)
    print(f"Saved {len(all_results)} results to {metrics_path}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
