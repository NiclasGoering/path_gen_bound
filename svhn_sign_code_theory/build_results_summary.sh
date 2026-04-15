#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

conda run -n alternate25 tectonic --keep-logs "$SCRIPT_DIR/results_summary.tex"
