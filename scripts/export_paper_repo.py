from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
}

DEFAULT_EXCLUDED_DIR_PREFIXES = (
    Path("data"),
    Path("bound/data"),
    Path("checkpoints"),
    Path("imagenet_cert_out/embeddings"),
    Path("runs/svhn_route/cache"),
)

DEFAULT_EXCLUDED_SUFFIXES = {
    ".pt",
    ".pyc",
    ".pyo",
    ".tar",
    ".gz",
    ".zip",
}

DEFAULT_INCLUDED_TOP_LEVEL = {
    "FFNN_reg",
    "FFNN_standard_sweep",
    "Resnet",
    "ViT",
    "bound",
    "correlation_fig",
    "corruption_sweep_out",
    "dd",
    "dd2",
    "figures",
    "hessian",
    "imagenet_cert_out",
    "interventions",
    "pacc_out",
    "phase_diagram_out",
    "proof",
    "proof2",
    "quadrant",
    "results",
    "results_distill",
    "results_distill_pure",
    "results_zhang",
    "results_zhang2",
    "runs",
    "scaling_results",
    "scaling_results_eta",
    "scripts",
    "sign_stability_out",
    "svhn_gate_run",
    "svhn_gate_run2",
    "topology",
    "transfer_cert_out",
}

DEFAULT_INCLUDED_ROOT_FILES = {
    ".gitignore",
    "README.md",
    "fig_repr_stability.pdf",
    "fig_repr_stability.svg",
    "launch_dd.sh",
    "launch_dd_multiseed.sh",
}


@dataclass
class ExportDecision:
    action: str
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export code and paper artefacts into a clean standalone repo directory."
    )
    parser.add_argument("dest", type=Path, help="Destination directory for the exported repo")
    parser.add_argument(
        "--max-file-size-mb",
        type=int,
        default=100,
        help="Skip files larger than this threshold and record them in the manifest",
    )
    parser.add_argument(
        "--include-root",
        nargs="*",
        default=sorted(DEFAULT_INCLUDED_TOP_LEVEL),
        help="Top-level entries to consider for export",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print decisions without copying files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow exporting into a non-empty destination directory",
    )
    return parser.parse_args()


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def should_consider(rel_path: Path, include_roots: set[str]) -> bool:
    top = rel_path.parts[0]
    return top in include_roots or rel_path.name in DEFAULT_INCLUDED_ROOT_FILES


def decide_file(rel_path: Path, max_bytes: int) -> ExportDecision:
    if any(part in DEFAULT_EXCLUDED_DIR_NAMES for part in rel_path.parts):
        return ExportDecision("skip", "excluded_dir_name")

    for prefix in DEFAULT_EXCLUDED_DIR_PREFIXES:
        if is_relative_to(rel_path, prefix):
            return ExportDecision("skip", f"excluded_prefix:{prefix}")

    if rel_path.suffix in DEFAULT_EXCLUDED_SUFFIXES:
        return ExportDecision("skip", f"excluded_suffix:{rel_path.suffix}")

    source = ROOT / rel_path
    if source.stat().st_size > max_bytes:
        return ExportDecision("skip", f"file_too_large>{max_bytes}")

    return ExportDecision("copy", "included")


def copy_file(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)


def main() -> None:
    args = parse_args()
    dest = args.dest.resolve()
    max_bytes = args.max_file_size_mb * 1024 * 1024
    include_roots = set(args.include_root)

    if dest.exists():
        if any(dest.iterdir()) and not args.force:
            raise SystemExit(f"Destination is not empty: {dest}. Use --force to allow this.")
    else:
        dest.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "source_root": str(ROOT),
        "destination_root": str(dest),
        "max_file_size_mb": args.max_file_size_mb,
        "include_root": sorted(include_roots),
        "copied_files": [],
        "skipped_files": [],
    }

    for source in sorted(ROOT.rglob("*")):
        if not source.is_file():
            continue

        rel_path = source.relative_to(ROOT)
        if not should_consider(rel_path, include_roots):
            continue

        decision = decide_file(rel_path, max_bytes)
        record = {
            "path": str(rel_path),
            "size_bytes": source.stat().st_size,
            "reason": decision.reason,
        }
        if decision.action == "copy":
            manifest["copied_files"].append(record)
            if not args.dry_run:
                copy_file(source, dest / rel_path)
        else:
            manifest["skipped_files"].append(record)

    manifest_path = dest / "EXPORT_MANIFEST.json"
    summary_path = dest / "EXPORT_SUMMARY.md"

    copied_count = len(manifest["copied_files"])
    skipped_count = len(manifest["skipped_files"])

    summary_lines = [
        "# Export Summary",
        "",
        f"- Source: `{ROOT}`",
        f"- Destination: `{dest}`",
        f"- Max file size: `{args.max_file_size_mb} MB`",
        f"- Copied files: `{copied_count}`",
        f"- Skipped files: `{skipped_count}`",
        "",
        "## Notes",
        "",
        "- Raw datasets, checkpoints, caches, archives, and oversized blobs are excluded by default.",
        "- Review `EXPORT_MANIFEST.json` before publishing so you can decide whether any skipped artefacts should move to Git LFS, a release asset, or external storage.",
    ]

    if not args.dry_run:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    else:
        print(json.dumps(manifest, indent=2))
        print()
        print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
