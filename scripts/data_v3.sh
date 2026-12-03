#!/usr/bin/env bash
# v3 data overlay (docs/PREREGISTRATION_V3.md): the release is left untouched; runs/data_v3 links to its files and
# holds the splits and client partitions of the v3 seeds (7000-7019, 8000-8019), made by the dataset's own tool
# (notodata, NOTODATA_HOME pointed at the overlay). Their sha256 go to runs/data_v3/v3_lock.sha256.
# Usage: bash scripts/data_v3.sh [release data dir, default ~/HiME-dataset/data]
set -euo pipefail
cd "$(dirname "$0")/.."
REL="$(cd "${1:-$HOME/HiME-dataset/data}" && pwd)"; DS="$(cd "$REL/.." && pwd)"; OV="$PWD/runs/data_v3"
SEEDS="$(seq -s " " 7000 7019) $(seq -s " " 8000 8019)"
mkdir -p "$OV/derived/splits" "$OV/derived/clients" "$OV/logs" "$OV/verify_tmp"
for e in "$REL"/*; do                                   # read-only inputs as links; writable dirs stay local
  n=$(basename "$e"); case "$n" in derived|logs|verify_tmp) ;; *) ln -sfn "$e" "$OV/$n" ;; esac
done
for e in "$REL"/derived/*; do
  n=$(basename "$e"); case "$n" in splits|clients) ;; *) ln -sfn "$e" "$OV/derived/$n" ;; esac
done
for d in splits clients; do for f in "$REL/derived/$d"/*; do ln -sfn "$f" "$OV/derived/$d/$(basename "$f")"; done; done
export NOTODATA_HOME="$OV" PYTHONDONTWRITEBYTECODE=1
( cd "$DS" && uv run --frozen notodata splits --seeds $SEEDS \
  && for n in 50 100 200; do uv run --frozen notodata clients --N $n --seeds $SEEDS; done )
( cd "$OV/derived" && sha256sum splits/seed_[78]0[01]?.parquet clients/N*_seed_[78]0[01]?*.parquet > ../v3_lock.sha256 )
echo "overlay $OV: $(wc -l < "$OV/v3_lock.sha256") v3 files locked"
