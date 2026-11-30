"""Phase 10 orchestrator: every arm x N x seed of one role, resumable, with provenance and a manifest.
Results: runs/grid/<role>/<N>/<seed>/<arm>.json (+ .rounds.json); manifest: runs/grid/<role>/manifest.json.
Confirmation and replication seeds read test rows through the TestVault, which needs the freeze tag.
Usage: uv run python scripts/orchestrate.py --role tuning [--Ns 100] [--arms hime2 B1_delta] [--workers 4]"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from hime import study
from hime.arms import ARMS, run_arm
from hime.provenance import config_hash, provenance

ap = argparse.ArgumentParser()
ap.add_argument("--role", required=True, choices=["development", "tuning", "confirmation", "replication"])
ap.add_argument("--Ns", type=int, nargs="+", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--arms", nargs="+", default=list(ARMS))
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--study", default=str(study.STUDY))
ap.add_argument("--out", default="runs/grid")
ap.add_argument("--set", nargs="*", default=[], help="study overrides key=value (sensitivity runs)")
a = ap.parse_args()


def overrides():
    o = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        o[k] = json.loads(v)
    return o


S = study.load(a.study, **overrides())
TAG = "" if not a.set else "_" + "_".join(kv.replace("=", "").replace(".", "p") for kv in a.set)
ROOT = Path(a.out) / (a.role + TAG)
SEEDS = a.seeds or (S["seeds"][a.role] if a.role in S["seeds"] else [1000, 1001, 1002, 1003, 1004])
NS = a.Ns or S["Ns"]


def job(N, seed):
    d = ROOT / str(N) / str(seed)
    todo = [arm for arm in a.arms if not (d / f"{arm}.json").exists()]
    if not todo:
        return N, seed, [], []
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    w, pb, uav0, base, info = study.setup(N, seed, S, calib)
    d.mkdir(parents=True, exist_ok=True)
    prov = dict(provenance(), study_hash=config_hash(S), study=S)
    done, failed = [], []
    for arm in todo:
        t0 = time.time()
        try:
            ev, out = run_arm(arm, pb, w, uav0, base, N)
            rec = dict(arm=arm, info=info, metrics=ev, bytes=out["bytes"], Tp=out["Tp"],
                       seconds=time.time() - t0, provenance=prov)
            (d / f"{arm}.rounds.json").write_text(json.dumps(out["history"], default=float))
            (d / f"{arm}.json").write_text(json.dumps(rec, indent=1, default=float))
            done.append(arm)
        except Exception:                                    # recorded, never silently skipped
            (d / f"{arm}.error.txt").write_text(traceback.format_exc())
            failed.append(arm)
    return N, seed, done, failed


def manifest():
    exp = [(N, s, arm) for N in NS for s in SEEDS for arm in a.arms]
    have = [x for x in exp if (ROOT / str(x[0]) / str(x[1]) / f"{x[2]}.json").exists()]
    err = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.error.txt"))
    m = dict(role=a.role, overrides=a.set, expected=len(exp), done=len(have),
             percent=100.0 * len(have) / max(len(exp), 1), errors=err, Ns=NS, seeds=SEEDS, arms=a.arms)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


if __name__ == "__main__":
    jobs = [(N, s) for N in NS for s in SEEDS]
    print(f"orchestrate {a.role}{TAG}: {len(jobs)} worlds x {len(a.arms)} arms, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as ex:
        futs = [ex.submit(job, N, s) for N, s in jobs]
        for f in as_completed(futs):
            try:
                N, s, done, failed = f.result()
                print(f"world N={N} seed={s}: {len(done)} arms done, failed {failed}", flush=True)
            except Exception as e:                           # setup failure: whole world missing
                print(f"world failed: {e!r}", flush=True)
    m = manifest()
    print(f"manifest {a.role}{TAG}: {m['done']}/{m['expected']} ({m['percent']:.1f}%), errors {len(m['errors'])}", flush=True)
    sys.exit(0 if m["done"] == m["expected"] else 1)
