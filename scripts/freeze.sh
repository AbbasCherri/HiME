#!/usr/bin/env bash
# Phase 9 freeze: tag freeze-v1 on a clean tree once V0 selection, calibration, tuning and the
# preregistration are committed. Run on the dev machine (tags are pushed; the WSL side only pulls).
set -euo pipefail
cd "$(dirname "$0")/.."
for f in configs/study.json configs/v0.json configs/calibration.json configs/tuned.json docs/PREREGISTRATION.md; do
  git ls-files --error-unmatch "$f" >/dev/null 2>&1 || { echo "not committed: $f"; exit 1; }
done
[ -z "$(git status --porcelain)" ] || { echo "tree not clean"; exit 1; }
git rev-parse -q --verify refs/tags/freeze-v1 >/dev/null && { echo "freeze-v1 already exists"; exit 1; }
git tag -a freeze-v1 -m "Preregistered method, settings and analysis frozen"
echo "tagged freeze-v1 at $(git rev-parse --short HEAD); push with: git push origin freeze-v1"
