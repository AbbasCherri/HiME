"""Read-only sanity checks on saved v3 runs (no run is executed, no test row touched).
 1. Equal-bytes runs (`confirmation3_bytes_hime3`): rounds above 100, total bytes against HiME-3's in the same world, and whether the
    t <= 100 part of each round history equals the main run's (a continuation of it).
 2. kmax axes: is HiME-3's AUPRC at N = 100 identical to the default setting (an inert axis)?
Usage: uv run python scripts/check_v3_runs.py [--grid runs/grid_v3]"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid_v3")
G = Path(ap.parse_args().grid)


def load(p):
    return json.loads(Path(p).read_text())


for role in ("confirmation3", "replication3"):
    rows = []
    for f in sorted((G / f"{role}_bytes_hime3").glob("*/*/B3_fedau.json")):
        N, seed = f.parts[-3], f.parts[-2]
        main, ref = G / role / N / seed, G / role / N / seed / "hime3.json"
        b, r, h = load(f), load(main / "B3_fedau.json"), load(ref)
        hb = sum(h["bytes"].values())
        hi, hm = load(f.with_name("B3_fedau.rounds.json")), load(main / "B3_fedau.rounds.json")
        key = lambda x: json.dumps({k: v for k, v in x.items() if k in ("t", "available", "sampled", "reachable", "auprc", "cum_bytes")}, sort_keys=True)
        a = {x["t"]: key(x) for x in hi if x["t"] <= 100}
        c = {x["t"]: key(x) for x in hm if x["t"] <= 100}
        rows.append((b["rounds"], sum(b["bytes"].values()) / hb, r["rounds"], a == c, b["metrics"]["auprc"] - r["metrics"]["auprc"]))
    R = np.array(rows, float)
    print(f"{role} B3 equal-bytes runs: {len(R)}; rounds min {R[:, 0].min():.0f} median {np.median(R[:, 0]):.0f} max {R[:, 0].max():.0f} "
          f"(main-run rounds {R[:, 2].min():.0f}-{R[:, 2].max():.0f}); bytes/HiME-3 bytes min {R[:, 1].min():.4f} max {R[:, 1].max():.4f}; "
          f"t<=100 history identical to main in {R[:, 3].mean():.3f} of runs; mean AUPRC change vs main B3 {R[:, 4].mean():+.4f}", flush=True)
for ax in ("kmax20", "kmax60", "L117p0"):
    d = []
    for f in sorted((G / "confirmation3" / "100").glob("*/hime3.json")):
        p = G / f"confirmation3_{ax}" / "100" / f.parts[-2] / "hime3.json"
        if p.exists():
            d.append(load(p)["metrics"]["auprc"] - load(f)["metrics"]["auprc"])
    d = np.array(d)
    print(f"axis {ax}: hime3 AUPRC minus default over {len(d)} seeds: mean {d.mean():+.5f}, max abs {np.abs(d).max():.5f}, identical {bool(np.all(d == 0))}", flush=True)
