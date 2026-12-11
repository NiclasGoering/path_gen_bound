from __future__ import annotations

import argparse
from pathlib import Path

import torch

from run import atomic_torch_save, cast_state_dict_for_checkpoint, resolve_checkpoint_dtype


def iter_checkpoints(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob("d*_w*.pt") if path.is_file())


def compress_checkpoint(path: Path, *, checkpoint_dtype, output_dir: Path | None, overwrite: bool) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"{path} is not a supported gate_stab checkpoint")

    original_size = path.stat().st_size
    checkpoint["model_state_dict"] = cast_state_dict_for_checkpoint(
        checkpoint["model_state_dict"],
        checkpoint_dtype,
    )
    checkpoint["checkpoint_dtype"] = None if checkpoint_dtype is None else str(checkpoint_dtype).replace("torch.", "")

    if output_dir is None:
        target = path
        if not overwrite:
            raise ValueError("In-place compression requires --overwrite")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / path.name

    atomic_torch_save(target, checkpoint)
    return original_size, target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite gate_stab checkpoints in a smaller floating-point dtype.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing dXX_wYYYY.pt checkpoints.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        help='Target floating-point dtype: "float16", "bfloat16", or "float32"/"preserve".',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional separate output directory. If omitted, rewrites in place.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow in-place rewrite of existing checkpoints.",
    )
    args = parser.parse_args()

    checkpoint_dtype = resolve_checkpoint_dtype(args.dtype)
    input_dir = args.input_dir.resolve()
    checkpoints = iter_checkpoints(input_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {input_dir}")

    total_before = 0
    total_after = 0
    for checkpoint_path in checkpoints:
        before, after = compress_checkpoint(
            checkpoint_path,
            checkpoint_dtype=checkpoint_dtype,
            output_dir=args.output_dir.resolve() if args.output_dir is not None else None,
            overwrite=args.overwrite,
        )
        total_before += before
        total_after += after
        print(
            f"{checkpoint_path.name}: {before / 1024**2:.1f} MB -> {after / 1024**2:.1f} MB",
            flush=True,
        )

    saved_gb = (total_before - total_after) / 1024**3
    print(
        f"Processed {len(checkpoints)} checkpoints. "
        f"Before={total_before / 1024**3:.2f} GiB, After={total_after / 1024**3:.2f} GiB, Saved={saved_gb:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
