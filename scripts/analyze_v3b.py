"""G10 understanding on the v3 default grids (exploratory, after the preregistered analysis; no claim rests on it).
 - the 10 worst worlds for HiME-3 against the best tuned baseline (most negative gain), with their covariates;
 - an OLS regression of the gain (hime3 - best baseline, per world) on world covariates with seed-clustered standard
   errors: prevalence, difficulty (centralized AUPRC), initial UAV coverage, image difficulty (centralized AUPRC on
   unflagged minus flagged chips) and N. Client heterogeneity and image coverage are not stored in saved runs, so
   these stand-ins are used and the limitation is stated in docs/STATUS.md.
Reads only saved runs. Usage: uv run python scripts/analyze_v3b.py [--grid runs/grid_v3] [--out runs/analysis_v3]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid_v3")
ap.add_argument("--out", default="runs/analysis_v3")
ap.add_argument("--design", default="configs/v3_design.json")
a = ap.parse_args()
G, OUT = Path(a.grid), Path(a.out)
BB = json.loads(Path(a.design).read_text())["best_baseline"]
ROLES = ("confirmation3", "replication3")


def load():
    rows = []
    for role in ROLES:
        for f in (G / role).glob("*/*/*.json"):
            if f.name.endswith(".rounds.json"):
                continue
            r = json.loads(f.read_text()); m = r["metrics"]
            rows.append(dict(role=role, N=int(f.parts[-3]), seed=int(f.parts[-2]), arm=r["arm"], auprc=m["auprc"],
                             prevalence=m["prevalence"], cov=r["info"]["coverage0"], fl=m.get("auprc_flagged", np.nan),
                             unfl=m.get("auprc_unflagged", np.nan)))
    return pd.DataFrame(rows)


def ols_cluster(X, y, cl):
    """OLS with cluster-robust (CR1) standard errors."""
    X = np.c_[np.ones(len(X)), X]; XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    meat = np.zeros((X.shape[1],) * 2)
    for c in np.unique(cl):
        s = X[cl == c].T @ e[cl == c]; meat += np.outer(s, s)
    G_, n, k = len(np.unique(cl)), len(y), X.shape[1]
    V = XtXi @ meat @ XtXi * (G_ / (G_ - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(V))


def main():
    d = load()
    p = d.pivot_table(index=["role", "N", "seed"], columns="arm", values="auprc")
    w = pd.DataFrame({"gain": p["hime3"] - p[BB], "central": p["central"]})
    cov = d[d.arm == "central"].set_index(["role", "N", "seed"])
    w["prevalence"], w["coverage"] = cov["prevalence"], d[d.arm == "hime3"].set_index(["role", "N", "seed"])["cov"]
    w["image_gap"] = cov["unfl"] - cov["fl"]
    w = w.reset_index()
    worst = w.sort_values("gain").head(10)
    worst.to_csv(OUT / "G10_worst_worlds.csv", index=False)
    print("== 10 worst worlds (hime3 - %s) ==" % BB); print(worst.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    z = w.dropna(subset=["gain", "central", "prevalence", "coverage", "image_gap"])
    names = ["prevalence", "difficulty (central AUPRC)", "UAV coverage", "image gap (unflagged - flagged)", "N (per 100)"]
    X = np.c_[z.prevalence, z.central, z.coverage, z.image_gap, z.N / 100.0]
    X = (X - X.mean(0)) / X.std(0)
    b, se = ols_cluster(X, z.gain.to_numpy(), (z.role + z.seed.astype(str)).to_numpy())
    t = pd.DataFrame(dict(term=["intercept (mean gain)"] + names, coef=b, se=se, t=b / se))
    t.to_csv(OUT / "G10_gain_regression.csv", index=False)
    print("\n== regression of gain on standardized covariates (seed-clustered SE), %d worlds ==" % len(z))
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
