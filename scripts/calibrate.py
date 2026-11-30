"""Phase 9: calibrate K, M and C per N on the tuning seeds (median over seeds) at the study path loss.
Writes runs/calibration.json and prints it; committing it as configs/calibration.json makes study.setup use it.
Usage: uv run python scripts/calibrate.py [--Ns 50 100 200]"""
import argparse
import json

import numpy as np

from hime import study

ap = argparse.ArgumentParser()
ap.add_argument("--Ns", type=int, nargs="+", default=None)
a = ap.parse_args()
S = study.load()
out = {}
for N in a.Ns or S["Ns"]:
    rows = [study.setup(N, s, S)[4] for s in S["seeds"]["tuning"]]
    K, M = (int(np.median([r[k] for r in rows])) for k in ("K", "M"))
    K += K % 2                                                  # calibrate_K searches even K
    C = int(np.ceil(1.5 * M / K))
    out[str(N)] = dict(K=K, M=M, C=C, per_seed=[{k: r[k] for k in ("seed", "K", "M", "C", "coverage0")} for r in rows])
    print(f"calibration N={N}: K={K} M={M} C={C} coverage0 {np.mean([r['coverage0'] for r in rows]):.2f}", flush=True)
from pathlib import Path
Path("runs").mkdir(exist_ok=True)
Path("runs/calibration.json").write_text(json.dumps(out, indent=1))
print("calibration json:", json.dumps({N: {k: v[k] for k in ("K", "M", "C")} for N, v in out.items()}))
