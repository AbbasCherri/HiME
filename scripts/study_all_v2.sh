#!/usr/bin/env bash
# v2 study (docs/PREREGISTRATION_V2.md) at freeze-v2: confirmation2 and replication2 grids, then the v2 paper.
# Resumable: rerunning skips finished runs. Usage: bash scripts/study_all_v2.sh [workers]
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W="${1:-4}"; FAIL=0
git tag --points-at HEAD | grep -qx freeze-v2 || { echo "Blocked: HEAD is not freeze-v2 (run: git checkout freeze-v2)"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "Blocked: tree not clean"; exit 1; }
[ -f runs/data_v2/v2_lock.sha256 ] || { echo "Blocked: v2 data overlay missing (run: bash scripts/data_v2.sh)"; exit 1; }
( cd runs/data_v2/derived && sha256sum -c --quiet ../v2_lock.sha256 ) || { echo "Blocked: v2 overlay changed"; exit 1; }
export HIME_DATA="$PWD/runs/data_v2"
O="uv run python scripts/orchestrate.py --study configs/study_v2.json --out runs/grid_v2"
for r in confirmation2 replication2; do
  $O --workers "$W" --role $r --Ns 50 100 || FAIL=1
  $O --workers 1 --role $r --Ns 200 || FAIL=1          # an N = 200 world needs about 13 GB
done
uv run python scripts/make_paper.py --grid runs/grid_v2 --out runs/paper_v2 --ref hime3 || FAIL=1
exit $FAIL
