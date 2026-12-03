"""G2 fair tuning (docs/PREREGISTRATION_V3.md): one grid for every federated arm (HiME-3 and B1-B11),
local step size {0.5, 0.25, 0.1, 0.05} x local steps {1, 2, 5}, N = 100, tuning seeds 2000-2004, validation rows
only. Each arm keeps its own best mean validation AUPRC. Per-seed results go to runs/tune_v3/seed_<s>.json
(resumable); the table and the picks are printed and written to runs/tune_v3/best.json.
Usage: uv run python scripts/tune_v3.py [--workers 3] [--arms ...] [--seeds 2000 ...]"""
import argparse
import itertools
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hime import data as D
from hime import study
from hime.arms import run_arm

ARMS = ["hime3", "B1_delta", "B2_kvib", "B3_fedau", "B4_fedcbs", "B5_hicsfl", "B6_corrdebias", "B7_mtgc",
        "B8_uavunbiased", "B9_khelf", "B10_fedmultimodal", "B11_pmcmfl"]
GRID = [dict(eta_l0=e, tau=t) for e, t in itertools.product((0.5, 0.25, 0.1, 0.05), (1, 2, 5))]
ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--seeds", type=int, nargs="+", default=[2000, 2001, 2002, 2003, 2004])
ap.add_argument("--arms", nargs="+", default=ARMS)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--study", default="configs/study_v3.json")
ap.add_argument("--out", default="runs/tune_v3")
a = ap.parse_args()
OUT = Path(a.out)
assert all(D.seed_role(s) in ("development", "tuning") for s in a.seeds), "validation rows only"


def key(tr):
    return f"{tr['eta_l0']}_{tr['tau']}"


def one(seed):
    f = OUT / f"seed_{seed}.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    S = study.load(a.study, track=False)
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    w, pb, uav0, base, info = study.setup(a.N, seed, S, calib)
    for arm in a.arms:
        for tr in GRID:
            k = f"{arm}/{key(tr)}"
            if k in res:
                continue
            t0 = time.time()
            ev, out = run_arm(arm, pb, w, uav0, {**base, "arm_over": {arm: tr}}, a.N)
            res[k] = dict(auprc=ev["auprc"], bytes=sum(out["bytes"].values()), seconds=time.time() - t0,
                          minutes=out["energy"]["minutes"], energy_j=out["energy"]["total_j"])
            OUT.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(res))
    return seed


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        for s in ex.map(one, a.seeds):
            print(f"tune_v3 seed {s} done", flush=True)
    R = [json.loads((OUT / f"seed_{s}.json").read_text()) for s in a.seeds]
    best, secs = {}, []
    for arm in a.arms:
        m = {key(tr): np.array([r[f"{arm}/{key(tr)}"]["auprc"] for r in R]) for tr in GRID}
        ok = {k: v for k, v in m.items() if np.all(np.isfinite(v))}
        k = max(ok, key=lambda x: ok[x].mean())
        best[arm] = dict(eta_l0=float(k.split("_")[0]), tau=int(k.split("_")[1]), val_auprc=float(ok[k].mean()),
                         worst=float(min(v.mean() for v in ok.values())), n_finite=len(ok))
        print(f"tuned {arm}: eta {best[arm]['eta_l0']} tau {best[arm]['tau']} val {best[arm]['val_auprc']:.4f} "
              f"(grid min {best[arm]['worst']:.4f}, finite {len(ok)}/{len(GRID)})", flush=True)
        secs += [r[f"{arm}/{key(tr)}"]["seconds"] for r in R for tr in GRID]
    print(f"run seconds: mean {np.mean(secs):.1f} max {np.max(secs):.1f} over {len(secs)} runs at N={a.N}", flush=True)
    (OUT / "best.json").write_text(json.dumps(dict(N=a.N, seeds=a.seeds, grid=GRID, best=best), indent=1))
    print("tuned_v3:", json.dumps({k: dict(eta_l0=v["eta_l0"], tau=v["tau"]) for k, v in best.items()}), flush=True)
