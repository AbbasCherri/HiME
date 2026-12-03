#!/usr/bin/env bash
# Phase 0: regenerate every v2 table from the saved runs (no test rows are read) with the seed-level analysis.
# Usage: bash scripts/regen_v2.sh   -> runs/paper_v2r/, log runs/logs/regen_v2.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
mkdir -p runs/logs
{
  uv run python -B scripts/make_paper.py --grid runs/grid_v2 --out runs/paper_v2r --ref hime3
  echo "== pooled B5, B1, B2 =="
  grep -E "setting|B5|B1_|B2_" runs/paper_v2r/tables/pooled.csv | cut -c1-200
  echo "== seed_level =="
  cat runs/paper_v2r/tables/seed_level.md
} > runs/logs/regen_v2.log 2>&1
echo "exit $?"; tail -n 3 runs/logs/regen_v2.log
