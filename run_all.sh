#!/usr/bin/env bash
# Full experiment suite: one command, fixed seeds (plan 3.7).
# Results go to outputs/final/. Placeholder: the steps are not wired up yet.

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

OUT="outputs/final"
mkdir -p "$OUT"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

# TODO 1. tests
# uv run python -m pytest -q

# TODO 2. simulation G1 (plan 4.2)
# uv run python experiments/exp_g1.py --output-dir "$OUT/g1"

# TODO 3. simulation G2 (plan 4.2)
# uv run python experiments/exp_g2.py --output-dir "$OUT/g2"

# TODO 4. real datasets (plan 4.3-4.4)
# uv run python experiments/exp_real.py --output-dir "$OUT/real"

# TODO 5. statistical analysis RQ1-RQ3 (plan 4.6)
# uv run python experiments/analysis.py --input-dir "$OUT" --output-dir "$OUT/analysis"

# TODO 6. report tables and figures (reads CSV only)
# uv run python report_build/make_tables.py
# uv run python report_build/make_figures.py
