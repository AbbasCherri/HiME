#!/usr/bin/env bash
# v3 study (docs/PREREGISTRATION_V3.md) at freeze-v3: main grids, equal-bytes runs, regimes, G6 imagery conditions and
# robustness axes through the orchestrator, then the verifier and the preregistered analysis.
# Resumable: rerunning skips finished runs. Usage: bash scripts/study_all_v3.sh [workers]
# Everything specific to the design (best baseline, regimes, conditions, axes) comes from configs/v3_design.json.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W="${1:-4}"; FAIL=0
git tag --points-at HEAD | grep -qx freeze-v3 || { echo "Blocked: HEAD is not freeze-v3 (run: git checkout freeze-v3)"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "Blocked: tree not clean"; exit 1; }
[ -f runs/data_v3/v3_lock.sha256 ] || { echo "Blocked: v3 data overlay missing (run: bash scripts/data_v3.sh)"; exit 1; }
( cd runs/data_v3/derived && sha256sum -c --quiet ../v3_lock.sha256 ) || { echo "Blocked: v3 overlay changed"; exit 1; }
export HIME_DATA="$PWD/runs/data_v3"
D() { python3 -c "import json,sys;d=json.load(open('configs/v3_design.json'));print(*eval(sys.argv[1]))" "$1"; }
BB=$(D "[d['best_baseline']]")
O="uv run python scripts/orchestrate.py --study configs/study_v3.json --out runs/grid_v3"
# one world set: main grid, then HiME-3 and best-baseline equal-bytes runs ($1 role, remaining: extra orchestrator args)
run_set() {
  local r=$1; shift
  $O --workers "$W" --role $r --Ns 50 100 "$@" || FAIL=1
  $O --workers 1 --role $r --Ns 200 "$@" || FAIL=1                  # an N = 200 world needs about 13 GB
}
for r in confirmation3 replication3; do
  run_set $r
  run_set $r --byte-ref hime3
  run_set $r --byte-ref "$BB"
done
n100() { $O --workers "$W" --role "$1" --Ns 100 "${@:2}" || FAIL=1; }      # regimes, conditions and axes at N = 100
for kv in $(D "list(d['regimes'].values())") $(D "list(d['g6_conditions'].values())"); do
  for r in confirmation3 replication3; do
    n100 $r --set "$kv"
    n100 $r --set "$kv" --byte-ref hime3
  done
done
for kv in $(D "d['axes']"); do n100 confirmation3 --set "$kv"; done
for kv in $(D "d['axes_n200']"); do $O --workers 1 --role confirmation3 --Ns 200 --set "$kv" || FAIL=1; done
uv run python scripts/verify_v3.py || FAIL=1
uv run python scripts/make_paper.py --grid runs/grid_v3 --out runs/paper_v3 --ref hime3 || FAIL=1
uv run python scripts/analyze_v3.py || FAIL=1
exit $FAIL
