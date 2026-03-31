from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from correlation_fig.common import expand_experiments, load_yaml, spec_to_json, summarize_results, write_json


CONFIG_PATH = Path(__file__).with_name("correlation_fig.yaml")


RUNNER_BY_FAMILY = {
    "ffnn": ROOT / "FFNN_reg" / "run_correlation_experiment.py",
    "resnet18": ROOT / "Resnet" / "run_correlation_experiment.py",
    "vit": ROOT / "ViT" / "run_correlation_experiment.py",
}


def normalize_gpu_slots(config: dict[str, Any]) -> list[str]:
    gpu_ids = config.get("gpu_ids", [])
    if not gpu_ids:
        return ["cpu"]
    return [str(item) for item in gpu_ids]


def build_command(python_exec: str, runner: Path, spec_path: Path, output_path: Path, slot: str) -> tuple[list[str], dict[str, str]]:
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
    config = load_yaml(CONFIG_PATH)
    output_json = Path(str(config["output_json"]))
    temp_dir = output_json.with_suffix("")
    spec_dir = temp_dir / "specs"
    run_dir = temp_dir / "runs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    specs = expand_experiments(config)
    python_exec = str(config.get("python_executable", sys.executable))
    slots = normalize_gpu_slots(config)
    poll_interval = float(config.get("poll_interval_seconds", 5.0))
    cleanup_temp = bool(config.get("cleanup_temp", False))

    queue: list[tuple[Path, Path, str]] = []
    for job_index, spec in enumerate(specs):
        spec_path = spec_dir / f"job_{job_index:04d}.json"
        spec_path.write_text(spec_to_json(spec), encoding="utf-8")
        output_path = Path(spec.output_path)
        queue.append((spec_path, output_path, spec.family))

    active: dict[str, dict[str, Any]] = {}
    completed_outputs: list[Path] = []
    failures: list[str] = []
    queue_index = 0

    def write_aggregate_snapshot() -> None:
        results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(completed_outputs) if path.exists()]
        payload = {
            "config": config,
            "num_runs_completed": len(results),
            "num_runs_total": len(specs),
            "results": results,
            "summary": summarize_results(results),
            "failures": failures,
        }
        write_json(output_json, payload)

    write_aggregate_snapshot()

    while queue_index < len(queue) or active:
        for slot in slots:
            if slot in active or queue_index >= len(queue):
                continue
            spec_path, output_path, family = queue[queue_index]
            queue_index += 1
            runner = RUNNER_BY_FAMILY[family]
            command, env = build_command(python_exec, runner, spec_path, output_path, slot)
            process = subprocess.Popen(command, env=env)
            active[slot] = {
                "process": process,
                "spec_path": spec_path,
                "output_path": output_path,
                "family": family,
                "command": command,
            }
            print(f"[correlation_fig] launched on slot={slot}: {output_path.name}", flush=True)

        finished_slots: list[str] = []
        for slot, job in active.items():
            return_code = job["process"].poll()
            if return_code is None:
                continue
            finished_slots.append(slot)
            if return_code != 0:
                failures.append(
                    f"slot={slot} family={job['family']} output={job['output_path']} command={' '.join(job['command'])}"
                )
                write_aggregate_snapshot()
            else:
                completed_outputs.append(job["output_path"])
                print(f"[correlation_fig] finished on slot={slot}: {job['output_path'].name}", flush=True)
                write_aggregate_snapshot()
        for slot in finished_slots:
            active.pop(slot)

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
