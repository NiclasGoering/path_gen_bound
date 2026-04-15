from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from utils import (
    CHECKPOINT_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_WEIGHT_DECAY,
    DEPTHS,
    RESULTS_DIR,
    WIDTHS,
    FFNN,
    checkpoint_path,
    clear_cuda,
    config_key,
    create_adam_optimizer,
    ensure_dirs,
    evaluate_model,
    get_device,
    get_selected_configs,
    get_svhn_loaders,
    load_json,
    maybe_compile_model,
    save_json,
    set_seed,
    train_epoch,
)


RESULTS_PATH = RESULTS_DIR / "training_results.json"


def main() -> None:
    ensure_dirs()
    set_seed(DEFAULT_SEED, deterministic=False)
    device = get_device()
    selected_configs = get_selected_configs()
    print(f"[train] selected configs: {', '.join(config_key(d, w) for d, w in selected_configs)}", flush=True)
    train_loader, test_loader = get_svhn_loaders(
        batch_size=DEFAULT_BATCH_SIZE,
        eval_batch_size=DEFAULT_EVAL_BATCH_SIZE,
    )
    criterion = nn.CrossEntropyLoss()

    results = load_json(RESULTS_PATH, default={})
    results.setdefault(
        "meta",
        {
            "seed": DEFAULT_SEED,
            "optimizer": "Adam",
            "lr": DEFAULT_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": DEFAULT_EPOCHS,
            "scheduler": "CosineAnnealingLR",
        },
    )

    for depth, width in selected_configs:
            key = config_key(depth, width)
            ckpt = checkpoint_path(depth, width)
            if ckpt.exists():
                print(f"[train] skipping {key}; checkpoint exists")
                continue

            print(f"[train] starting {key}", flush=True)
            model = FFNN(depth=depth, width=width).to(device)
            train_model = maybe_compile_model(model)
            optimizer = create_adam_optimizer(model, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=DEFAULT_EPOCHS)

            best_acc = -1.0
            best_epoch = -1
            history: list[dict[str, float | int]] = []

            for epoch in range(1, DEFAULT_EPOCHS + 1):
                train_loss, train_acc = train_epoch(train_model, train_loader, optimizer, criterion, device)
                test_acc = evaluate_model(train_model, test_loader, device)
                scheduler.step()
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": float(train_loss),
                        "train_acc": float(train_acc),
                        "test_acc": float(test_acc),
                    }
                )
                print(
                    f"[train] {key} epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}",
                    flush=True,
                )
                if test_acc >= best_acc:
                    best_acc = float(test_acc)
                    best_epoch = epoch
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "depth": depth,
                            "width": width,
                            "best_test_acc": best_acc,
                            "best_epoch": best_epoch,
                            "history": history,
                            "runtime": {
                                "torch_compile": train_model is not model,
                                "eval_batch_size": DEFAULT_EVAL_BATCH_SIZE,
                                "mixed_precision": device.type == "cuda",
                                "optimizer_fused": getattr(optimizer, "defaults", {}).get("fused", False),
                            },
                        },
                        ckpt,
                    )

            results[key] = {
                "depth": depth,
                "width": width,
                "best_test_acc": best_acc,
                "best_epoch": best_epoch,
                "final_train_acc": history[-1]["train_acc"],
                "final_test_acc": history[-1]["test_acc"],
                "history": history,
                "checkpoint": str(ckpt.relative_to(SCRIPT_DIR)),
            }
            save_json(RESULTS_PATH, results)
            clear_cuda()

    results = load_json(RESULTS_PATH, default={})
    print("\n[train] summary table", flush=True)
    header = "L\\D".ljust(8) + "".join(f"{width:>10}" for width in WIDTHS)
    print(header, flush=True)
    for depth in DEPTHS:
        row = [str(depth).ljust(8)]
        for width in WIDTHS:
            key = config_key(depth, width)
            value = results.get(key, {}).get("best_test_acc")
            row.append(f"{value:.4f}" if isinstance(value, (int, float)) else "   n/a   ")
        print("".join(f"{cell:>10}" for cell in row), flush=True)


if __name__ == "__main__":
    main()
