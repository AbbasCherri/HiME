"""Improvement diagnostics (docs/IMPROVE.md) on development and tuning seeds only, validation rows only.
Every config runs at N = 100 on seeds 1000-1004 and 2000-2004 with the frozen study settings; HiME-2 as frozen
is config a01. Per-seed metrics go to runs/diag/<config>/<seed>.json (resumable); runs/diag/summary.json holds
the paired comparison with a01 and the adoption rule (mean gain >= 0.01 and paired 95% CI above 0).
--combo runs one extra config x01 joining every adopted change when two or more qualify.
Usage: uv run python scripts/diag.py [--configs a01 a02 ...] [--combo]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from hime import data as D
from hime import study
from hime.engine import Config, central, evaluate, run
from hime.experts import logit
from hime.fusion import fit_stacker, stacker_logit
from hime.metrics import average_precision

SEEDS = list(range(1000, 1005)) + list(range(2000, 2005))
# federated configs: (engine overrides, world options, evaluate options)
FED = {
    "a01": ({}, {}, {}),                                          # HiME-2 as frozen (eta_l0 0.5, T 100)
    "a02": (dict(eta_l0=0.25), {}, {}),
    "a03": (dict(eta_l0=0.1), {}, {}),
    "a04": (dict(eta_l0=0.05), {}, {}),
    "a05": (dict(T=300), {}, {}),
    "a06": (dict(T=300, eta_l0=0.25), {}, {}),
    "a07": (dict(T=300, eta_l0=0.1), {}, {}),
    "a08": (dict(T=300, eta_l0=0.05), {}, {}),
    "a09": (dict(server_opt="momentum"), {}, {}),
    "a10": (dict(server_opt="momentum", eta_l0=0.1), {}, {}),
    "a11": (dict(server_opt="adam", server_lr=0.1), {}, {}),
    "a12": (dict(server_opt="adam", server_lr=0.1, eta_l0=0.1), {}, {}),
    "b01": (dict(edge_newton=True), {}, {}),
    "b02": (dict(edge_newton=True, T=30), {}, {}),
    "c05": ({}, dict(change=True), {}),
    "c06": ({}, {}, dict(flag_stacker=True)),
    "c07": ({}, dict(change=True), dict(flag_stacker=True)),
    "z01": (dict(eta_l0=0.25, use_alpha=False, use_chi=False, correction=False), {}, {}),   # removal check vs a02
}
# centralized ceilings: (world options, evaluate options or "mlp")
CEN = {"c01": ({}, {}), "c02": (dict(change=True), {}), "c03": ({}, dict(flag_stacker=True)), "c04": ({}, "mlp")}
CAP = 24

ap = argparse.ArgumentParser()
ap.add_argument("--configs", nargs="+", default=[c for c in list(FED) + list(CEN) if c != "z01"])
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--out", default="runs/diag")
ap.add_argument("--combo", action="store_true")
a = ap.parse_args()
OUT = Path(a.out)
assert all(D.seed_role(s) in ("development", "tuning") for s in SEEDS), "validation rows only"


def mlp_eval(pb, ts, seed):
    """Centralized MLP image head (64 units) fused with the central seismic expert by the same stacker."""
    from sklearn.neural_network import MLPClassifier
    rows, X, y, lp = np.concatenate(pb["client_rows"]), pb["X"]["I"], pb["y"], pb["logit_pi"]
    clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, early_stopping=True, max_iter=300,
                        random_state=seed).fit(X[rows], y[rows])
    gI = logit(np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)) - lp
    gS = pb["experts"]["S"].logit(ts["S"], pb["X"]["S"])
    rc, rt = pb["calib_rows"], pb["test_rows"]
    p = fit_stacker(gS[rc], gI[rc], y[rc], lp)
    return dict(auprc=average_precision(y[rt], stacker_logit(p, gS[rt], gI[rt], lp)),
                auprc_I=average_precision(y[rt], gI[rt]), prevalence=float(y[rt].mean()))


def run_configs(spec):
    S = study.load(str(study.STUDY))
    calib = json.loads(study.CALIB.read_text())
    for seed in SEEDS:
        todo = [c for c in spec if not (OUT / c / f"{seed}.json").exists()]
        if not todo:
            continue
        cache = {}

        def world(change):
            if change not in cache:
                w, pb, uav0, base, info = study.setup(a.N, seed, S, calib, change=change)
                cache[change] = (pb, uav0, base, central(pb))
            return cache[change]
        for c in todo:
            t0 = time.time()
            if c in CEN:
                wk, ek = CEN[c]
                pb, uav0, base, ts = world(wk.get("change", False))
                ev = mlp_eval(pb, ts, seed) if ek == "mlp" else evaluate(pb, ts, **ek)
                rec = dict(kind="central", metrics=ev)
            else:
                over, wk, ek = spec[c]
                pb, uav0, base, ts = world(wk.get("change", False))
                out = run(pb, Config(**{**base, **over}), uav0)
                ev = evaluate(pb, out["theta"], **ek)
                rec = dict(kind="federated", metrics=ev, bytes=out["bytes"],
                           dist={m: float(np.linalg.norm(out["theta"][m] - ts[m])) for m in ts})
            if not all(np.isfinite(ev[k]) for k in ("auprc", "auprc_I")):
                raise FloatingPointError(f"{c} seed {seed}: non-finite metrics")
            rec.update(config=c, seed=seed, seconds=time.time() - t0)
            (OUT / c).mkdir(parents=True, exist_ok=True)
            (OUT / c / f"{seed}.json").write_text(json.dumps(rec, indent=1, default=float))
            print(f"{c} seed {seed}: AUPRC {ev['auprc']:.4f} I {ev['auprc_I']:.4f} ({rec['seconds']:.0f}s)", flush=True)


def load(c):
    return np.array([json.loads((OUT / c / f"{s}.json").read_text())["metrics"]["auprc"] for s in SEEDS])


def summarize():
    base, rows = load("a01"), {}
    tq = stats.t.ppf(0.975, len(SEEDS) - 1)
    for c in sorted(p.name for p in OUT.iterdir() if p.is_dir()):
        if not all((OUT / c / f"{s}.json").exists() for s in SEEDS):
            continue
        x = load(c); d = x - base
        recs = [json.loads((OUT / c / f"{s}.json").read_text()) for s in SEEDS]
        ci = tq * d.std(ddof=1) / np.sqrt(len(d)) if c != "a01" else 0.0
        fed = recs[0]["kind"] == "federated"
        rows[c] = dict(kind=recs[0]["kind"], auprc=x.mean(), auprc_I=np.mean([r["metrics"]["auprc_I"] for r in recs]),
                       gain=d.mean(), ci95=ci, adopt=bool(fed and c != "a01" and d.mean() >= 0.01 and d.mean() - ci > 0),
                       mbytes=np.mean([sum(r["bytes"].values()) / 1e6 for r in recs]) if fed else None,
                       dist_I=np.mean([r["dist"]["I"] for r in recs]) if fed else None)
    (OUT / "summary.json").write_text(json.dumps(dict(seeds=SEEDS, rule="gain >= 0.01 and gain - ci95 > 0",
                                                      configs=rows), indent=1, default=float))
    print(f"{'config':6s} {'kind':9s} {'AUPRC':>7s} {'AUPRC_I':>7s} {'gain':>8s} {'ci95':>7s} {'MB':>6s} {'dist_I':>7s} adopt")
    for c, r in rows.items():
        mb = f"{r['mbytes']:6.2f}" if r["mbytes"] is not None else "     -"
        di = f"{r['dist_I']:7.2f}" if r["dist_I"] is not None else "      -"
        print(f"{c:6s} {r['kind']:9s} {r['auprc']:7.4f} {r['auprc_I']:7.4f} {r['gain']:+8.4f} {r['ci95']:7.4f} {mb} {di} {r['adopt']}")
    print(f"configs run: {len(rows)} of cap {CAP}; adopted: {[c for c, r in rows.items() if r['adopt']]}")
    if "z01" in rows and "a02" in rows:                      # correction removal check (docs/IMPROVE.md)
        d = load("z01") - load("a02")
        print(f"z01 - a02: {d.mean():+.4f} +- {tq * d.std(ddof=1) / np.sqrt(len(d)):.4f}")
    return rows


if __name__ == "__main__":
    spec = {c: FED[c] for c in a.configs if c in FED} | {c: CEN[c] for c in a.configs if c in CEN}
    run_configs(spec)
    rows = summarize()
    adopted = [c for c, r in rows.items() if r["adopt"]]
    if a.combo and len(adopted) >= 2 and "x01" not in rows:
        over, wk, ek = {}, {}, {}
        for c in adopted:
            o, w_, e_ = FED[c]; over |= o; wk |= w_; ek |= e_
        print(f"x01 joins {adopted}: {over} {wk} {ek}", flush=True)
        run_configs({"x01": (over, wk, ek)})
        summarize()
