#!/usr/bin/env bash
# Phase 11 after the freeze: confirmation, replication and sensitivity grids, then the paper.
# Resumable: rerunning skips finished runs. Usage: bash scripts/study_all.sh [workers]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W="${1:-4}"; FAIL=0
git tag --points-at HEAD | grep -qx freeze-v1 || { echo "Blocked: HEAD is not freeze-v1 (run: git checkout freeze-v1)"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "Blocked: tree not clean"; exit 1; }
O="uv run python scripts/orchestrate.py --workers $W"
$O --role confirmation || FAIL=1
$O --role replication || FAIL=1
for s in "L=117.0" "L=126.0" "kmax=20" "kmax=60" "alpha_mult=0.6" "bh_frac=0.1" "bh_frac=1.0"; do
  $O --role confirmation --Ns 100 --set "$s" || FAIL=1
done
uv run python scripts/make_paper.py || FAIL=1
exit $FAIL
