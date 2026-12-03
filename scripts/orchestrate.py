"""Phase 10 orchestrator: every arm x N x seed of one role, resumable, with provenance and a manifest.
Results: runs/grid/<role>/<N>/<seed>/<arm>.json (+ .rounds.json); manifest: runs/grid/<role>/manifest.json.
Confirmation and replication seeds read test rows through the TestVault, which needs the freeze tag.
Usage: uv run python scripts/orchestrate.py --role tuning [--Ns 100] [--arms hime2 B1_delta] [--workers 4]"""
import argparse
import json
import multiprocessing as mp
import re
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
ap.add_argument("--role", required=True, choices=["development", "tuning", "confirmation", "replication",
                                                  "confirmation2", "replication2", "confirmation3", "replication3"])
ap.add_argument("--Ns", type=int, nargs="+", default=None)
ap.add_argument("--seeds", type=int, nargs="+", default=None)
ap.add_argument("--arms", nargs="+", default=None, help="default: the study's arm list (all arms if none)")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--study", default=str(study.STUDY))
ap.add_argument("--out", default="runs/grid")
ap.add_argument("--byte-ref", default=None, help="G2: stop every arm at the bytes this arm used in the same world "
                                                 "(its saved main run); results go to <role>_bytes_<arm>")
ap.add_argument("--set", nargs="*", default=[], help="study overrides key=value (sensitivity runs)")
a = ap.parse_args()


def overrides():
    o = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            o[k] = json.loads(v)
        except ValueError:                                   # bare string such as env=urban
            o[k] = v
    return o


S = study.load(a.study, **overrides())
STUDY_ARMS = S.get("arms", [k for k in ARMS if not k.startswith("hime3") and k != "central"])   # v1 study: its 19 arms
a.arms = a.arms or [x for x in STUDY_ARMS if not a.byte_ref or x not in ("central", a.byte_ref)]
TAG = "" if not a.set else "_" + "_".join(re.sub(r"[^A-Za-z0-9_-]", "", kv.replace("=", "").replace(".", "p")) for kv in a.set)
MAIN = Path(a.out) / (a.role + TAG)
ROOT = Path(a.out) / (a.role + TAG + (f"_bytes_{a.byte_ref}" if a.byte_ref else ""))
SEEDS = a.seeds or (S["seeds"][a.role] if a.role in S["seeds"] else [1000, 1001, 1002, 1003, 1004])
NS = a.Ns or S["Ns"]


def valid(d, arm):
    """A run counts only with finite metrics and round history; NaN is a failure, never a result."""
    f, h = d / f"{arm}.json", d / f"{arm}.rounds.json"
    if not (f.exists() and h.exists()):
        return False
    m = json.loads(f.read_text())["metrics"]
    txt = h.read_text()
    return "NaN" not in txt and "Infinity" not in txt and all(np.isfinite(m[k]) for k in ("auprc", "ece"))


def retire(d, arm):
    """Keep a non-finite run for the audit trail under a name no reader or manifest counts."""
    for f in (d / f"{arm}.json", d / f"{arm}.rounds.json"):
        if f.exists():
            f.rename(f.with_name(f.name + ".superseded"))


def finite(ev, out):
    return np.isfinite(ev["auprc"]) and np.isfinite(ev["ece"]) and all(
        np.all(np.isfinite(v)) for v in out["theta"].values())


def job(N, seed):
    d = ROOT / str(N) / str(seed)
    todo = [arm for arm in a.arms if not valid(d, arm)]
    if not todo:
        return N, seed, [], []
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    S_run = S
    if a.byte_ref:                                           # equal-bytes run: stop at the reference arm's total bytes
        ref = json.loads((MAIN / str(N) / str(seed) / f"{a.byte_ref}.json").read_text())
        S_run = dict(S, byte_budget=float(sum(ref["bytes"].values())), Tmax=S.get("Tmax", 400))
    w, pb, uav0, base, info = study.setup(N, seed, S_run, calib)
    d.mkdir(parents=True, exist_ok=True)
    prov = dict(provenance(), study_hash=config_hash(S), study=S_run)
    done, failed = [], []
    for arm in todo:
        t0 = time.time()
        try:
            ev, out = run_arm(arm, pb, w, uav0, base, N)
            if not finite(ev, out):
                raise FloatingPointError(f"{arm}: non-finite model or metrics")
            retire(d, arm)
            en = out.get("energy", {})
            rec = dict(arm=arm, info=info, metrics=ev, bytes=out["bytes"], Tp=out["Tp"], rounds=out.get("rounds"),
                       energy_j=en.get("total_j"), minutes=en.get("minutes"), energy=en,
                       seconds=time.time() - t0, provenance=prov)
            (d / f"{arm}.rounds.json").write_text(json.dumps(out["history"], default=float))
            (d / f"{arm}.json").write_text(json.dumps(rec, indent=1, default=float))
            err = d / f"{arm}.error.txt"
            if err.exists():                                 # an earlier failure, now resolved
                err.rename(d / f"{arm}.error.resolved.txt")
            done.append(arm)
        except Exception:                                    # recorded, never silently skipped
            (d / f"{arm}.error.txt").write_text(traceback.format_exc())
            failed.append(arm)
    return N, seed, done, failed


def manifest():
    """Always the role's whole preregistered grid (every arm, seed and N; sensitivity: the Ns given), so a
    partial call (one N, a few arms) can never report a partial grid as complete."""
    ns, seeds, arms = (NS if a.set else S["Ns"]), S["seeds"].get(a.role, SEEDS), (list(a.arms) if a.byte_ref else list(STUDY_ARMS))
    exp = [(N, s, arm) for N in ns for s in seeds for arm in arms]
    have = [x for x in exp if valid(ROOT / str(x[0]) / str(x[1]), x[2])]
    err = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.error.txt"))
    m = dict(role=a.role, overrides=a.set, expected=len(exp), done=len(have),
             percent=100.0 * len(have) / max(len(exp), 1), errors=err, Ns=ns, seeds=seeds, arms=arms)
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
    mine = all(valid(ROOT / str(N) / str(s), arm) for N in NS for s in SEEDS for arm in a.arms)
    sys.exit(0 if mine else 1)                               # this call's share of the grid is complete
