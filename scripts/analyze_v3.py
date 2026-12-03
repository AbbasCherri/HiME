"""The preregistered v3 analysis (docs/PREREGISTRATION_V3.md), run exactly as written after the v3 grids finish.
Reads only saved runs (runs/grid_v3) and configs/v3_design.json; no test row is touched. Unit of replication: the
seed (the N worlds of a seed share its split and test rows), so every test is a paired t over seeds of per-seed
means, Holm-corrected within its family and role; bootstrap 95% CIs (10,000 resamples of seeds, seed 0).
  P1  HiME-3 against each of B1-B11 at the default budget (T = 100), default setting, per role.
  P2  G5: candidates {hime3, hime3_lap} against the best tuned baseline at matched bytes, in the default setting
      and each preregistered regime; G5 passes iff one (regime, candidate) cell is a Holm-significant win in both roles.
  P3  G6: fusion minus image expert (auprc - auprc_I of hime3) per preregistered imagery condition; passes iff the
      mean gain is >= 0.02 and Holm-significant in both roles in at least one condition.
  P4  G3: HiME-3 against the best baseline under each robustness axis (confirmation3).
  P5  G10 ablations: HiME-3 against its uniform sampler, static UAVs and design-v1 sampler.
  P6  G9: AUPRC per MB, per kJ and per minute by arm (descriptive).
Usage: uv run python scripts/analyze_v3.py [--grid runs/grid_v3] [--out runs/analysis_v3]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid_v3")
ap.add_argument("--out", default="runs/analysis_v3")
ap.add_argument("--design", default="configs/v3_design.json")
a = ap.parse_args()
G, OUT = Path(a.grid), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
DES = json.loads(Path(a.design).read_text())
ROLES = ("confirmation3", "replication3")
BASES = [f"B{k}_{n}" for k, n in ((1, "delta"), (2, "kvib"), (3, "fedau"), (4, "fedcbs"), (5, "hicsfl"), (6, "corrdebias"),
                                  (7, "mtgc"), (8, "uavunbiased"), (9, "khelf"), (10, "fedmultimodal"), (11, "pmcmfl"))]
NBOOT = 10_000


def tag(kv):                                                    # same naming as scripts/orchestrate.py
    return "_" + re.sub(r"[^A-Za-z0-9_-]", "", kv.replace("=", "").replace(".", "p"))


def load():
    rows = []
    for f in G.glob("*/*/*/*.json"):
        if f.name.endswith(".rounds.json") or f.name == "manifest.json":
            continue
        r = json.loads(f.read_text()); m = r["metrics"]
        rows.append(dict(setting=f.parts[-4], N=int(f.parts[-3]), seed=int(f.parts[-2]), arm=r["arm"], auprc=m["auprc"],
                         auprc_I=m.get("auprc_I", np.nan), mb=sum(r["bytes"].values()) / 1e6,
                         kj=(r.get("energy_j") or np.nan) / 1e3, minutes=r.get("minutes") or np.nan))
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj


def per_seed(df, setting, arm, col="auprc", Ns=None):
    g = df[(df.setting == setting) & (df.arm == arm)]
    if Ns is not None:
        g = g[g.N.isin(Ns)]
    return g.groupby("seed")[col].mean()


def compare(x, y, label, **extra):
    """Seed-level paired comparison x - y (Series indexed by seed)."""
    s = x.index.intersection(y.index)
    d = (x[s] - y[s]).to_numpy()
    if len(d) < 3:
        return None
    sd = d.std(ddof=1)
    rng = np.random.default_rng(0)
    bm = d[rng.integers(0, len(d), size=(NBOOT, len(d)))].mean(1)
    return dict(contrast=label, seeds=len(d), delta=d.mean(), boot_lo=np.quantile(bm, 0.025), boot_hi=np.quantile(bm, 0.975),
                d_z=d.mean() / sd if sd > 0 else np.nan, p=stats.ttest_1samp(d, 0.0).pvalue if sd > 0 else 1.0,
                win_rate=float((d > 0).mean()), **extra)


def family(rows):
    t = pd.DataFrame([r for r in rows if r])
    if len(t):
        t["p_holm"] = holm(t.p.to_numpy())
    return t


def save(t, name):
    t.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.md").write_text(t.to_markdown(index=False, floatfmt=".4f") if len(t) else "(empty)")
    print(f"\n== {name} ==\n" + (t.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(t) else "(empty)"), flush=True)


def main():
    df = load()
    assert len(df), f"no runs under {G}"
    BB = DES["best_baseline"]
    regs = DES["regimes"]                                       # name -> orchestrate --set string
    out = {}
    # P1
    t = pd.concat([family([dict(compare(per_seed(df, r, "hime3"), per_seed(df, r, b), f"hime3 - {b}", role=r) or {})
                           for b in BASES]).assign(role=r) for r in ROLES if (df.setting == r).any()])
    save(t, "P1_default_budget"); out["P1"] = t
    # P2
    cells = {}
    for r in ROLES:
        rows = []
        for name, kv in [("default", None)] + list(regs.items()):
            tg = "" if kv is None else tag(kv)
            Ns = None if kv is None else [100]
            for cand in ("hime3", "hime3_lap"):
                x = per_seed(df, r + tg, cand, Ns=Ns)
                y = per_seed(df, f"{r}{tg}_bytes_hime3", BB, Ns=Ns)          # best baseline stopped at HiME-3's bytes
                rows.append(compare(x, y, f"{cand} - {BB} @ hime3 bytes", role=r, regime=name, candidate=cand))
        cells[r] = family(rows)
    t = pd.concat(cells.values()); save(t, "P2_G5_matched_bytes"); out["P2"] = t
    win = lambda r: {(c.regime, c.candidate) for c in cells[r].itertuples() if c.delta > 0 and c.p_holm < 0.05}
    both = win(ROLES[0]) & win(ROLES[1]) if all(len(cells[r]) for r in ROLES) else set()
    sec = []
    for r in ROLES:                                             # secondary: candidates stopped at the best baseline's bytes
        rows = [compare(per_seed(df, f"{r}_bytes_{BB}", c), per_seed(df, r, BB), f"{c} - {BB} @ {BB} bytes", role=r,
                        regime="default", candidate=c) for c in ("hime3", "hime3_lap")]
        sec.append(family(rows))
    save(pd.concat(sec), "P2b_G5_at_best_baseline_bytes")
    print(f"\nG5: {'PASS' if both else 'FAIL'} (winning cells in both roles: {sorted(both)})")
    # P3
    conds = [("default", "")] + [(n, tag(kv)) for n, kv in DES["g6_conditions"].items()]
    rows3 = {}
    for r in ROLES:
        rows = []
        for n, tg in conds:
            Ns = None if tg == "" else [100]
            g = df[(df.setting == r + tg) & (df.arm == "hime3")]
            g = g if Ns is None else g[g.N.isin(Ns)]
            x = g.groupby("seed").apply(lambda q: (q.auprc - q.auprc_I).mean(), include_groups=False)
            rows.append(compare(x, x * 0, f"fusion - image expert [{n}]", role=r, condition=n))
        rows3[r] = family(rows)
    t = pd.concat(rows3.values()); save(t, "P3_G6_fusion"); out["P3"] = t
    ok6 = lambda r: {c.condition for c in rows3[r].itertuples() if c.delta >= 0.02 and c.p_holm < 0.05}
    g6 = ok6(ROLES[0]) & ok6(ROLES[1]) if all(len(rows3[r]) for r in ROLES) else set()
    print(f"\nG6: {'PASS' if g6 else 'FAIL: multimodal claim dropped'} (conditions meeting the rule in both roles: {sorted(g6)})")
    # P4
    rows = []
    for ax in DES["axes"]:
        s = "confirmation3" + tag(ax)
        if (df.setting == s).any():
            rows.append(compare(per_seed(df, s, "hime3"), per_seed(df, s, BB), f"hime3 - {BB} [{ax}]", axis=ax))
    save(family(rows), "P4_G3_robustness")
    # P5
    t = pd.concat([family([compare(per_seed(df, r, "hime3"), per_seed(df, r, v), f"hime3 - {v}")
                           for v in ("hime3_uniform", "hime3_static", "hime3_v1")]).assign(role=r)
                   for r in ROLES if (df.setting == r).any()])
    save(t, "P5_G10_ablations")
    # P6
    d0 = df[df.setting.isin(ROLES)].copy()
    for c, n in (("mb", "auprc_per_mb"), ("kj", "auprc_per_kj"), ("minutes", "auprc_per_min")):
        d0[n] = d0.auprc / d0[c]
    e = d0.groupby("arm")[["auprc", "mb", "kj", "minutes", "auprc_per_mb", "auprc_per_kj", "auprc_per_min"]].mean().reset_index()
    save(e.sort_values("auprc", ascending=False), "P6_G9_efficiency")
    framing = "method paper (G5 passed)" if both else "benchmark paper with the null reported (G5 failed)"
    (OUT / "framing.txt").write_text(f"G5 {'PASS' if both else 'FAIL'}; G6 {'PASS' if g6 else 'FAIL'}; framing: {framing}\n")
    print(f"\nFRAMING: {framing}")


if __name__ == "__main__":
    main()
