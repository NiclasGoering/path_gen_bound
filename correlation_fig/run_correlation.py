from __future__ import annotations

import argparse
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


CONFIG_PATH = Path(__file__).with_name("correlation_fig.yaml")


RUNNER_BY_FAMILY = {
    "ffnn": ROOT / "FFNN_reg" / "run_correlation_experiment.py",
    "resnet18": ROOT / "Resnet" / "run_correlation_experiment.py",
    "resnet18_scaled": ROOT / "Resnet" / "run_correlation_experiment_scaled.py",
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


def has_unique_last_layer_sign_code_metric(payload: dict[str, Any]) -> bool:
    gate_knn = payload.get("gate_knn")
    if not isinstance(gate_knn, dict):
        return False
    if "last_1" in gate_knn:
        last_layer_payload = gate_knn.get("last_1")
        return isinstance(last_layer_payload, dict) and "num_unique_train_sign_codes" in last_layer_payload
    for feature_payload in gate_knn.values():
        if not isinstance(feature_payload, dict):
            continue
        last_layer_payload = feature_payload.get("last_1")
        if isinstance(last_layer_payload, dict) and "num_unique_train_sign_codes" in last_layer_payload:
            return True
    return False


def has_last_layer_label_purity_metrics(payload: dict[str, Any]) -> bool:
    gate_knn = payload.get("gate_knn")
    if not isinstance(gate_knn, dict):
        return False

    required_keys = {
        "requested_k_values",
        "effective_k_values",
        "test",
        "train_loo",
        "test_p10",
        "train_loo_p10",
        "test_curve_auc_mean",
        "train_loo_curve_auc_mean",
        "test_curve_auc_p10",
        "train_loo_curve_auc_p10",
    }

    if "last_1" in gate_knn:
        last_layer_payload = gate_knn.get("last_1")
        if not isinstance(last_layer_payload, dict):
            return False
        label_purity = last_layer_payload.get("label_purity")
        return isinstance(label_purity, dict) and required_keys.issubset(label_purity)

    for feature_payload in gate_knn.values():
        if not isinstance(feature_payload, dict):
            continue
        last_layer_payload = feature_payload.get("last_1")
        if not isinstance(last_layer_payload, dict):
            continue
        label_purity = last_layer_payload.get("label_purity")
        if isinstance(label_purity, dict) and required_keys.issubset(label_purity):
            return True
    return False


def has_last_layer_local_hamming_margin_metrics(payload: dict[str, Any]) -> bool:
    gate_knn = payload.get("gate_knn")
    if not isinstance(gate_knn, dict):
        return False

    required_keys = {"distance_unit", "margin_median_bits", "margin_p05_bits", "positive_fraction"}

    if "last_1" in gate_knn:
        last_layer_payload = gate_knn.get("last_1")
        if not isinstance(last_layer_payload, dict):
            return False
        local_margin = last_layer_payload.get("local_hamming_margin")
        return isinstance(local_margin, dict) and required_keys.issubset(local_margin)

    for feature_payload in gate_knn.values():
        if not isinstance(feature_payload, dict):
            continue
        last_layer_payload = feature_payload.get("last_1")
        if not isinstance(last_layer_payload, dict):
            continue
        local_margin = last_layer_payload.get("local_hamming_margin")
        if isinstance(local_margin, dict) and required_keys.issubset(local_margin):
            return True
    return False


def has_last_layer_active_sign_metrics(payload: dict[str, Any]) -> bool:
    gate_atlas = payload.get("gate_atlas")
    if not isinstance(gate_atlas, dict):
        return False

    required_keys = {
        "num_active_bits",
        "num_informative_active_bits",
        "active_fraction",
        "mean_bit_entropy_bits",
        "active_only_sign_knn_accuracy",
        "active_mean_var_c",
        "active_entropy_threshold_sweep",
    }

    if "last_1" in gate_atlas:
        last_layer_payload = gate_atlas.get("last_1")
        return isinstance(last_layer_payload, dict) and required_keys.issubset(last_layer_payload)

    for feature_payload in gate_atlas.values():
        if not isinstance(feature_payload, dict):
            continue
        last_layer_payload = feature_payload.get("last_1")
        if isinstance(last_layer_payload, dict) and required_keys.issubset(last_layer_payload):
            return True
    return False


def is_completed_output(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    has_core_fields = (
        isinstance(payload, dict)
        and "family" in payload
        and "test_error" in payload
        and "gate_knn" in payload
        and "gate_mi" in payload
        and "gate_atlas" in payload
        and "gate_theory" in payload
    )
    if not has_core_fields:
        return False
    if not has_unique_last_layer_sign_code_metric(payload):
        return False
    if not has_last_layer_label_purity_metrics(payload):
        return False
    if not has_last_layer_local_hamming_margin_metrics(payload):
        return False
    if not has_last_layer_active_sign_metrics(payload):
        return False
    family = str(payload.get("family"))
    if family in {"ffnn", "vit"}:
        return "gate_robustness" in payload
    if family in {"resnet18", "resnet18_scaled", "resnet50"}:
        gate_theory = payload.get("gate_theory")
        if not isinstance(gate_theory, dict):
            return False
        variants = gate_theory.get("variants")
        if not isinstance(variants, dict):
            return False
        return "pre_avgpool" in variants
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch correlation_fig experiments from a YAML config.")
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=CONFIG_PATH,
        help="YAML config path. Defaults to correlation_fig/correlation_fig.yaml.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from correlation_fig.common import expand_experiments, load_yaml, spec_to_json, summarize_results, write_json

    config_path = args.config.expanduser()
    if not config_path.is_absolute():
        config_path = config_path.resolve()
    config = load_yaml(config_path)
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

    print(f"[correlation_fig] using config: {config_path}", flush=True)

    queue: list[tuple[Path, Path, str]] = []
    completed_outputs: list[Path] = []
    for job_index, spec in enumerate(specs):
        spec_path = spec_dir / f"job_{job_index:04d}.json"
        spec_path.write_text(spec_to_json(spec), encoding="utf-8")
        output_path = Path(spec.output_path)
        if is_completed_output(output_path):
            completed_outputs.append(output_path)
            continue
        queue.append((spec_path, output_path, spec.family))

    active: dict[str, dict[str, Any]] = {}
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
    if completed_outputs:
        print(
            f"[correlation_fig] resume: found {len(completed_outputs)} completed outputs, "
            f"queueing {len(queue)} remaining jobs",
            flush=True,
        )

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
