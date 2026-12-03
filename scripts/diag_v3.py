"""G5/G6 regime diagnostics (docs/PREREGISTRATION_V3.md), development and tuning seeds only, validation rows only.
Each (regime, arm) pair is one diagnostic configuration; the preregistration caps all of them at 30.
Regimes where importance sampling should help (theory in docs/PREREGISTRATION_V3.md): sparse positives, a tight
per-round budget, intermittent availability; and the G6 imagery conditions. N = 100, seeds 1000-1004 and 2000-2004,
per-arm settings from runs/tune_v3/best.json.
Per-seed results: runs/diag_v3/<regime>/<seed>.json (resumable). Summary printed: gain of importance sampling
(hime3 - hime3_uniform), of label-aware placement (hime3_lap - hime3), of hime3 over the best tuned baseline, and
the fusion gain over the image expert (auprc - auprc_I).
Usage: uv run python scripts/diag_v3.py [--workers 3]"""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from hime import data as D
from hime import study
from hime.arms import run_arm

SEEDS = list(range(1000, 1005)) + list(range(2000, 2005))
REGIMES = {"default": {}, "sparse": {"pos_keep": 0.25}, "tight": {"m_mult": 0.4}, "intermittent": {"alpha_mult": 0.3},
           "img_missing": {"img_missing": 0.5}, "img_noise": {"img_noise": 1.0}}
IS_REGIMES = ("default", "sparse", "tight", "intermittent")
ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--tuned", default="runs/tune_v3/best.json")
ap.add_argument("--out", default="runs/diag_v3")
a = ap.parse_args()
OUT = Path(a.out)
assert all(D.seed_role(s) in ("development", "tuning") for s in SEEDS), "validation rows only"
T = json.loads(Path(a.tuned).read_text())["best"]
BASES = [k for k in T if k.startswith("B") and k != "B8_uavunbiased"]   # B8 is not budget-matched
BEST = max(BASES, key=lambda k: T[k]["val_auprc"])
OVER = {k: dict(eta_l0=v["eta_l0"], tau=v["tau"]) for k, v in T.items()}
for v in ("hime3_uniform", "hime3_lap", "hime3_static", "hime3_v1"):
    OVER[v] = OVER["hime3"]


def arms_of(reg):
    return ["hime3", "hime3_uniform", "hime3_lap", BEST] if reg in IS_REGIMES else ["hime3"]


def one(args):
    reg, seed = args
    f = OUT / reg / f"{seed}.json"
    if f.exists():
        return reg, seed
    S = study.load("configs/study_v3.json", track=False, arm_over=OVER, **REGIMES[reg])
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    w, pb, uav0, base, info = study.setup(100, seed, S, calib)
    res = {}
    for arm in arms_of(reg):
        ev, out = run_arm(arm, pb, w, uav0, base, 100)
        res[arm] = {k: ev[k] for k in ("auprc", "auprc_S", "auprc_I") if k in ev} | dict(bytes=sum(out["bytes"].values()))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    return reg, seed


def paired(x):
    x = np.asarray(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x))
    return m, stats.t.ppf(0.975, len(x) - 1) * se


if __name__ == "__main__":
    jobs = [(r, s) for r in REGIMES for s in SEEDS]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        list(ex.map(one, jobs))
    print(f"diag_v3: best tuned baseline {BEST}; configurations used: "
          f"{sum(len(arms_of(r)) for r in REGIMES)} (cap 30)", flush=True)
    for reg in REGIMES:
        R = [json.loads((OUT / reg / f"{s}.json").read_text()) for s in SEEDS]
        g = lambda f: [f(r) for r in R]
        line = f"{reg:13s} hime3 {np.mean(g(lambda r: r['hime3']['auprc'])):.4f}"
        if reg in IS_REGIMES:
            for lab, fn in (("IS gain", lambda r: r["hime3"]["auprc"] - r["hime3_uniform"]["auprc"]),
                            ("lap gain", lambda r: r["hime3_lap"]["auprc"] - r["hime3"]["auprc"]),
                            (f"vs {BEST}", lambda r: r["hime3"]["auprc"] - r[BEST]["auprc"])):
                m, h = paired(g(fn)); line += f" | {lab} {m:+.4f} +- {h:.4f}"
        m, h = paired(g(lambda r: r["hime3"]["auprc"] - r["hime3"]["auprc_I"]))
        line += f" | fusion-I {m:+.4f} +- {h:.4f}"
        print(line, flush=True)
