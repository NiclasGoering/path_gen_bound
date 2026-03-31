from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import argparse
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bound.common import expand_experiments, load_yaml, spec_to_json, write_json


CONFIG_PATH = Path(__file__).with_name("bound.yaml")


def resolve_runner(config: dict[str, Any]) -> Path:
    experiment_type = str(config.get("experiment_type", "fold")).strip().lower()
    if experiment_type in {"fold", "fold_network"}:
        return ROOT / "bound" / "run_fold_experiment.py"
    raise ValueError(
        f"Unsupported experiment_type '{experiment_type}'. "
        "Use experiment_type='fold' for the paper's certificate."
    )


def normalize_gpu_slots(config: dict[str, Any]) -> list[str]:
    gpu_ids = config.get("gpu_ids", [])
    if not gpu_ids:
        return ["cpu"]
    return [str(item) for item in gpu_ids]


def build_command(
    python_exec: str,
    runner: Path,
    spec_path: Path,
    output_path: Path,
    slot: str,
) -> tuple[list[str], dict[str, str]]:
    command = [python_exec, str(runner), "--spec", str(spec_path), "--output", str(output_path)]
    env = os.environ.copy()
    if slot == "cpu":
        command.extend(["--device", "cpu"])
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        command.extend(["--device", "cuda"])
        env["CUDA_VISIBLE_DEVICES"] = slot
    return command, env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--no-resume-existing",
        action="store_true",
        help="Ignore existing per-run JSON outputs and requeue every job.",
    )
    args = parser.parse_args()

    resolved_config_path = args.config_path if args.config_path is not None else args.config
    config = load_yaml(resolved_config_path)
    output_json = ROOT / str(config["output_json"])
    temp_dir = output_json.with_suffix("")
    spec_dir = temp_dir / "specs"
    run_dir = temp_dir / "runs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    specs = expand_experiments(config)
    python_exec = str(config.get("python_executable", sys.executable))
    runner = resolve_runner(config)
    slots = normalize_gpu_slots(config)
    poll_interval = float(config.get("poll_interval_seconds", 5.0))
    cleanup_temp = bool(config.get("cleanup_temp", False))

    queue: list[tuple[Path, Path]] = []
    completed_outputs: list[Path] = []
    completed_results: list[dict[str, Any]] = []
    skipped_existing = 0
    for job_index, spec in enumerate(specs):
        spec_path = spec_dir / f"job_{job_index:04d}.json"
        spec_path.write_text(spec_to_json(spec), encoding="utf-8")
        output_path = ROOT / spec.output_path
        if not args.no_resume_existing and output_path.exists():
            try:
                completed_outputs.append(output_path)
                completed_results.append(json.loads(output_path.read_text(encoding="utf-8")))
                skipped_existing += 1
                continue
            except json.JSONDecodeError:
                print(
                    f"[bound] existing output is invalid JSON, requeueing: {output_path}",
                    flush=True,
                )
        queue.append((spec_path, output_path))

    active: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    queue_index = 0
    snapshot_dirty = True

    def write_aggregate_snapshot() -> None:
        nonlocal snapshot_dirty
        if not snapshot_dirty:
            return
        payload = {
            "config": config,
            "config_path": str(resolved_config_path.resolve()),
            "num_runs_completed": len(completed_results),
            "num_runs_total": len(specs),
            "num_runs_active": len(active),
            "num_runs_pending": max(len(specs) - len(completed_results) - len(active), 0),
            "num_runs_resumed_existing": skipped_existing,
            "active_runs": [
                {
                    "slot": slot,
                    "output_path": str(job["output_path"]),
                    "command": job["command"],
                }
                for slot, job in sorted(active.items())
            ],
            "results": completed_results,
            "failures": failures,
        }
        write_json(output_json, payload)
        snapshot_dirty = False

    write_aggregate_snapshot()

    if skipped_existing:
        print(f"[bound] resumed {skipped_existing} existing completed runs", flush=True)

    while queue_index < len(queue) or active:
        for slot in slots:
            if slot in active or queue_index >= len(queue):
                continue
            spec_path, output_path = queue[queue_index]
            queue_index += 1
            command, env = build_command(python_exec, runner, spec_path, output_path, slot)
            process = subprocess.Popen(command, env=env)
            active[slot] = {
                "process": process,
                "output_path": output_path,
                "command": command,
            }
            print(f"[bound] launched on slot={slot}: {output_path.name}", flush=True)
            snapshot_dirty = True
            write_aggregate_snapshot()

        finished_slots: list[str] = []
        for slot, job in active.items():
            return_code = job["process"].poll()
            if return_code is None:
                continue
            finished_slots.append(slot)
            if return_code != 0:
                failures.append(f"slot={slot} output={job['output_path']} command={' '.join(job['command'])}")
                snapshot_dirty = True
            else:
                completed_outputs.append(job["output_path"])
                completed_results.append(json.loads(job["output_path"].read_text(encoding="utf-8")))
                print(f"[bound] finished on slot={slot}: {job['output_path'].name}", flush=True)
                snapshot_dirty = True
            write_aggregate_snapshot()
        for slot in finished_slots:
            active.pop(slot)
            snapshot_dirty = True

        write_aggregate_snapshot()

        if active:
            time.sleep(poll_interval)

    if failures:
        raise RuntimeError("Some jobs failed:\n" + "\n".join(failures))

    write_aggregate_snapshot()

    if cleanup_temp:
        for path in spec_dir.glob("*.json"):
            path.unlink(missing_ok=True)
        for path in run_dir.glob("*.json"):
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
