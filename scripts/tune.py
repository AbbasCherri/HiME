"""Phase 9: the 12 HiME-2 tuning trials on the tuning seeds (validation rows only), N from the study.
Trials: local step eta_l0 in {0.5, 1, 2} x local steps tau in {3, 5} x mixing eps in {0.05, 0.1}.
Baselines keep their published hyperparameters. Writes runs/tuned.json (best = highest mean AUPRC) and
prints it; committing it as configs/tuned.json makes study.setup use it.
Usage: uv run python scripts/tune.py [--N 100] [--workers 4]"""
import argparse
import itertools
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from hime import study
from hime.arms import run_arm

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
S = study.load()
TRIALS = [dict(eta_l0=e, tau=t, eps=p) for e, t, p in itertools.product((0.5, 1.0, 2.0), (3, 5), (0.05, 0.1))]


def one(seed):
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    w, pb, uav0, base, info = study.setup(a.N, seed, S, calib)
    base = {k: v for k, v in base.items() if k not in ("eta_l0", "tau", "eps")}
    return [run_arm("hime2", pb, w, uav0, {**base, **tr}, a.N)[0]["auprc"] for tr in TRIALS]


if __name__ == "__main__":
    assert not study.TUNED.exists(), "configs/tuned.json exists: tuning already done"
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        res = np.array(list(ex.map(one, S["seeds"]["tuning"])))     # seeds x trials
    mean = res.mean(0)
    k = int(np.argmax(mean))
    for tr, m, sd in zip(TRIALS, mean, res.std(0, ddof=1)):
        print(f"tuning trial {tr}: val AUPRC {m:.4f} ± {sd / np.sqrt(len(res)):.4f}", flush=True)
    print(f"tuning best: {TRIALS[k]} val AUPRC {mean[k]:.4f}", flush=True)
    from pathlib import Path
    Path("runs").mkdir(exist_ok=True)
    Path("runs/tuned.json").write_text(json.dumps(dict(best=TRIALS[k], trials=TRIALS, auprc=res.tolist(), N=a.N), indent=1))
    print("tuned json:", json.dumps(dict(best=TRIALS[k], N=a.N, mean_auprc=[round(float(m), 5) for m in mean])))
