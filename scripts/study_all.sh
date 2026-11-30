#!/usr/bin/env bash
# Phase 11 after the freeze: confirmation, replication and sensitivity grids, then the paper.
# Resumable: rerunning skips finished runs. Usage: bash scripts/study_all.sh [workers]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W="${1:-4}"; FAIL=0
git tag --points-at HEAD | grep -qx -e freeze-v1 -e freeze-v1.1 || { echo "Blocked: HEAD is not a freeze tag (run: git checkout freeze-v1.1)"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "Blocked: tree not clean"; exit 1; }
O="uv run python scripts/orchestrate.py --workers $W"
O1="uv run python scripts/orchestrate.py --workers 1"     # an N = 200 world needs about 13 GB
for r in confirmation replication; do
  $O --role $r --Ns 50 100 || FAIL=1
  $O1 --role $r --Ns 200 || FAIL=1
done
for s in "L=117.0" "L=126.0" "kmax=20" "kmax=60" "alpha_mult=0.6" "bh_frac=0.1" "bh_frac=1.0"; do
  $O --role confirmation --Ns 100 --set "$s" || FAIL=1
done
uv run python scripts/make_paper.py || FAIL=1
exit $FAIL
