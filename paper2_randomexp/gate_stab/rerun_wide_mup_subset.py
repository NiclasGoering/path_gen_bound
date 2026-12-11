from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = THIS_DIR / "config_mup_wide_rerun.yaml"
AGGREGATE_JSONS = [
    "results.json",
    "results.partial.json",
    "supplementary_metrics.json",
    "supplementary_metrics.partial.json",
]
SNAPSHOT_DIRS = [
    "job_results",
    "supplementary_job_results",
    "model_checkpoints",
]
CACHE_JSON_GLOBS = [
    "codebook_collapse_metrics*.json",
]


def target_job(depth: int, width: int, *, min_depth_exclusive: int, target_widths: set[int]) -> bool:
    return depth > min_depth_exclusive and width in target_widths


def load_rows(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        rows = payload.get("results", payload.get("rows", []))
        if not rows:
            rows = next((value for value in payload.values() if isinstance(value, list)), [])
    else:
        rows = payload
    if not isinstance(rows, list):
        raise ValueError(f"Expected list-like payload in {path}")
    return [row for row in rows if isinstance(row, dict)]


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if path.name.startswith("codebook_collapse_metrics"):
        payload = {"rows": rows}
    else:
        payload = rows
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def filter_json_file(path: Path, *, min_depth_exclusive: int, target_widths: set[int], dry_run: bool) -> int:
    if not path.exists():
        return 0
    rows = load_rows(path)
    kept = []
    removed = 0
    for row in rows:
        depth = row.get("depth")
        width = row.get("width")
        mode = row.get("mode")
        if depth is None or width is None:
            kept.append(row)
            continue
        if target_job(int(depth), int(width), min_depth_exclusive=min_depth_exclusive, target_widths=target_widths):
            removed += 1
        else:
            kept.append(row)
    if removed and not dry_run:
        write_rows(path, kept)
    return removed


def remove_matching_files(directory: Path, *, min_depth_exclusive: int, target_widths: set[int], dry_run: bool) -> int:
    if not directory.exists():
        return 0
    removed = 0
    for path in sorted(directory.glob("d*_w*.*")):
        stem = path.stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        try:
            depth = int(parts[0][1:])
            width = int(parts[1][1:])
        except ValueError:
            continue
        if target_job(depth, width, min_depth_exclusive=min_depth_exclusive, target_widths=target_widths):
            removed += 1
            if not dry_run:
                path.unlink(missing_ok=True)
    return removed


def cleanup_output_dir(output_dir: Path, *, min_depth_exclusive: int, target_widths: set[int], dry_run: bool) -> None:
    for name in AGGREGATE_JSONS:
        path = output_dir / name
        removed = filter_json_file(path, min_depth_exclusive=min_depth_exclusive, target_widths=target_widths, dry_run=dry_run)
        if removed:
            print(f"{path.name}: removed {removed} rows", flush=True)

    for pattern in CACHE_JSON_GLOBS:
        for path in sorted(output_dir.glob(pattern)):
            removed = filter_json_file(path, min_depth_exclusive=min_depth_exclusive, target_widths=target_widths, dry_run=dry_run)
            if removed:
                print(f"{path.name}: removed {removed} rows", flush=True)

    for name in SNAPSHOT_DIRS:
        directory = output_dir / name
        removed = remove_matching_files(directory, min_depth_exclusive=min_depth_exclusive, target_widths=target_widths, dry_run=dry_run)
        if removed:
            print(f"{directory.name}: removed {removed} files", flush=True)


def run_command(command: list[str], *, dry_run: bool) -> None:
    print(" ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete stale wide/deep gate_stab artifacts and rerun them with the μP config.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--widths", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--min-depth-exclusive", type=int, default=2)
    parser.add_argument("--cleanup-only", action="store_true")
    parser.add_argument("--skip-supplementary", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir = Path(cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = (config_path.parent / output_dir).resolve()

    target_widths = {int(width) for width in args.widths}
    print(
        f"Cleaning {output_dir} for widths={sorted(target_widths)} and depth>{args.min_depth_exclusive}",
        flush=True,
    )
    cleanup_output_dir(
        output_dir,
        min_depth_exclusive=int(args.min_depth_exclusive),
        target_widths=target_widths,
        dry_run=bool(args.dry_run),
    )

    if args.cleanup_only:
        return

    run_command([args.python, str(THIS_DIR / "run.py"), "--config", str(config_path)], dry_run=bool(args.dry_run))
    if not args.skip_supplementary:
        run_command([args.python, str(THIS_DIR / "run_supplementary_metrics.py"), "--config", str(config_path)], dry_run=bool(args.dry_run))


if __name__ == "__main__":
    main()
