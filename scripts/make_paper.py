"""Phase 11-12: regenerate every paper table and figure from saved runs (runs/grid), nothing hand-edited.
Tables (CSV, Markdown, LaTeX) and figures go to runs/paper/. Statistics: mean and t-based 95% CI over
seeds; paired t-test and Wilcoxon signed-rank test of each arm against HiME-2 on the same seeds, Holm
correction across arms within each (role, N).
Rounds to target (added after the freeze, exploratory, not used for claims): per world, the first evaluated
round at which an arm's summed distance to the central optimum is at or below HiME-2's final distance; runs
that never reach it are censored and the share reaching it is reported. Joint-model arms (B10-B12) have a
different parameterisation, so it is not defined for them.
Usage: uv run python scripts/make_paper.py [--grid runs/grid] [--out runs/paper] [--ref hime2]
v2: uv run python scripts/make_paper.py --grid runs/grid_v2 --out runs/paper_v2 --ref hime3"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid")
ap.add_argument("--out", default="runs/paper")
ap.add_argument("--ref", default="hime2", help="reference arm for paired tests (v2: hime3)")
a = ap.parse_args()
REF = a.ref
MAIN = ("confirmation", "replication", "confirmation2", "replication2", "tuning", "development")
TEST = ("confirmation", "replication", "confirmation2", "replication2")
G, OUT = Path(a.grid), Path(a.out)
(OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(parents=True, exist_ok=True)


JOINT = {"B10_fedmultimodal", "B11_pmcmfl", "B12_fedloge"}


def curve(f):
    """(round, summed distance to the central optimum) at every evaluated round of one run."""
    h = f.with_name(f.name[:-len(".json")] + ".rounds.json")
    if not h.exists():
        return []
    return [(r["t"], sum(v for k, v in r.items() if k.startswith("dist_"))) for r in json.loads(h.read_text())
            if any(k.startswith("dist_") for k in r)]


def rounds_to_target(df, curves):
    """Adds rtt: first round reaching HiME-2's final distance in the same world (NaN: never, or undefined)."""
    target = {k[:3]: c[-1][1] for k, c in curves.items() if k[3] == REF and c}
    rtt = []
    for r in df.itertuples():
        key = (r.setting, r.N, r.seed)
        c = curves.get(key + (r.arm,), [])
        hit = [t for t, d in c if key in target and d <= target[key]] if r.arm not in JOINT else []
        rtt.append(hit[0] if hit else np.nan)
    df["rtt"] = rtt
    df["rtt_defined"] = ~df.arm.isin(JOINT)
    return df


def load():
    rows, curves = [], {}
    for f in G.glob("*/*/*/*.json"):
        if f.name.endswith(".rounds.json"):
            continue
        r = json.loads(f.read_text())
        curves[(f.parts[-4], int(f.parts[-3]), int(f.parts[-2]), r["arm"])] = curve(f)
        m, inf = r["metrics"], r["info"]
        rows.append(dict(setting=f.parts[-4], N=int(f.parts[-3]), seed=int(f.parts[-2]), arm=r["arm"],
                         auprc=m["auprc"], ece=m.get("ece", np.nan), prevalence=m["prevalence"],
                         auprc_flagged=m.get("auprc_flagged", np.nan), auprc_unflagged=m.get("auprc_unflagged", np.nan),
                         mbytes=sum(r["bytes"].values()) / 1e6, K=inf["K"], M=inf["M"], coverage0=inf["coverage0"],
                         commit=r["provenance"].get("commit", "")))
    return rounds_to_target(pd.DataFrame(rows), curves)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); adj[i] = run
    return adj


def main_table(df):
    out = []
    for (setting, N), g in df.groupby(["setting", "N"]):
        ref = g[g.arm == REF].set_index("seed")["auprc"]
        rows = []
        for arm, h in g.groupby("arm"):
            m, hw = ci(h.auprc); e, _ = ci(h.ece); b, _ = ci(h.mbytes)
            x = h.set_index("seed")["auprc"]
            common = x.index.intersection(ref.index)
            d = (x[common] - ref[common]).to_numpy()
            pt = stats.ttest_rel(x[common], ref[common]).pvalue if arm != REF and len(common) > 1 and d.std() > 0 else np.nan
            pw = stats.wilcoxon(d).pvalue if arm != REF and len(common) > 5 and np.any(d != 0) else np.nan
            reach = h.rtt.notna().mean() if h.rtt_defined.all() else np.nan
            rows.append(dict(setting=setting, N=N, arm=arm, seeds=len(h), auprc=m, ci95=hw, ece=e, mbytes=b,
                             rounds_to_target=h.rtt.mean(), target_reached=reach,
                             **{f"delta_vs_{REF}": d.mean() if len(d) else np.nan}, p_t=pt, p_wilcoxon=pw))
        t = pd.DataFrame(rows)
        msk = t.p_t.notna()
        t.loc[msk, "p_t_holm"] = holm(t.loc[msk, "p_t"])
        msk = t.p_wilcoxon.notna()
        t.loc[msk, "p_wilcoxon_holm"] = holm(t.loc[msk, "p_wilcoxon"])
        out.append(t.sort_values("auprc", ascending=False))
    return pd.concat(out) if out else pd.DataFrame()


def pooled_table(df):
    """Preregistered pooled test (v2): each arm minus the reference, paired over every (N, seed) of a role;
    mean and t-based 95% CI, paired t-test, Holm across arms within the role."""
    out = []
    for setting, g in df[df.setting.isin(TEST)].groupby("setting"):
        p = g.pivot_table(index=["N", "seed"], columns="arm", values="auprc")
        if REF not in p:
            continue
        rows = []
        for arm in [c for c in p.columns if c != REF]:
            d = (p[arm] - p[REF]).dropna().to_numpy()
            if len(d) < 2:
                continue
            m, h = ci(d)
            rows.append(dict(setting=setting, arm=arm, pairs=len(d), delta=m, ci95=h,     # paired t = one-sample t on d
                             p_t=stats.ttest_1samp(d, 0.0).pvalue if d.std() > 0 else np.nan))
        t = pd.DataFrame(rows)
        if len(t):
            msk = t.p_t.notna()
            t.loc[msk, "p_t_holm"] = holm(t.loc[msk, "p_t"])
            out.append(t.sort_values("delta", ascending=False))
    return pd.concat(out) if out else pd.DataFrame()


def flag_table(df):
    rows = []
    for (setting, N, arm), g in df.groupby(["setting", "N", "arm"]):
        f, fh = ci(g.auprc_flagged); u, uh = ci(g.auprc_unflagged)
        rows.append(dict(setting=setting, N=N, arm=arm, auprc_flagged=f, ci95_flagged=fh,
                         auprc_unflagged=u, ci95_unflagged=uh))
    return pd.DataFrame(rows)


def save(t, name):
    t.to_csv(OUT / "tables" / f"{name}.csv", index=False)
    (OUT / "tables" / f"{name}.md").write_text(t.to_markdown(index=False, floatfmt=".4f"))
    (OUT / "tables" / f"{name}.tex").write_text(t.to_latex(index=False, float_format="%.4f"))


def figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = [s for s in df.setting.unique() if s in MAIN]
    for setting in main:
        g = df[df.setting == setting]
        for N in sorted(g.N.unique()):
            h = g[g.N == N].groupby("arm").agg(auprc=("auprc", "mean"), mbytes=("mbytes", "mean"))
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(h.mbytes, h.auprc)
            for arm, r in h.iterrows():
                ax.annotate(arm, (r.mbytes, r.auprc), fontsize=6)
            ax.set_xscale("log"); ax.set_xlabel("total bytes (MB)"); ax.set_ylabel("AUPRC")
            ax.set_title(f"{setting}, N={N}: AUPRC vs communication")
            fig.tight_layout(); fig.savefig(OUT / "figures" / f"tradeoff_{setting}_N{N}.png", dpi=200); plt.close(fig)
            curves = {}
            for f in (G / setting / str(N)).glob("*/*.rounds.json"):
                arm = f.name[:-len(".rounds.json")]
                h2 = json.loads(f.read_text())
                pts = [(r["t"], sum(v for k, v in r.items() if k.startswith("dist_"))) for r in h2
                       if any(k.startswith("dist_") for k in r)]
                if pts:
                    curves.setdefault(arm, []).append(pts)
            if curves:
                fig, ax = plt.subplots(figsize=(6, 4))
                for arm, cs in sorted(curves.items()):
                    t = [p[0] for p in cs[0]]
                    ax.plot(t, np.mean([[p[1] for p in c] for c in cs if len(c) == len(t)], 0), label=arm, lw=1)
                ax.set_yscale("log"); ax.set_xlabel("round"); ax.set_ylabel("distance to central optimum")
                ax.legend(fontsize=5, ncol=2); ax.set_title(f"{setting}, N={N}: convergence")
                fig.tight_layout(); fig.savefig(OUT / "figures" / f"convergence_{setting}_N{N}.png", dpi=200); plt.close(fig)
            fl = g[g.N == N].groupby("arm")[["auprc_flagged", "auprc_unflagged"]].mean().dropna()
            if len(fl):
                ax = fl.plot.bar(figsize=(7, 4)); ax.set_ylabel("AUPRC"); ax.set_title(f"{setting}, N={N}: flagged vs unflagged chips")
                plt.tight_layout(); plt.savefig(OUT / "figures" / f"flagsplit_{setting}_N{N}.png", dpi=200); plt.close()
    placement_map(plt)
    cov = df.groupby("N")[["coverage0", "K", "M"]].mean()
    if len(cov):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(cov.index, cov.coverage0, marker="o"); ax.set_xlabel("N"); ax.set_ylabel("initial UAV coverage")
        fig.tight_layout(); fig.savefig(OUT / "figures" / "coverage_by_N.png", dpi=200); plt.close(fig)


def placement_map(plt, N=100, seed=1000):
    """Initial UAV placement and coverage for one development world (validation rows only, no test access),
    recomputed with the same study.setup as every run."""
    try:
        from hime import study
        S = study.load(str(study.STUDY))
        calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
        w, pb, uav0, base, info = study.setup(N, seed, S, calib)
    except Exception as e:                                   # no dataset here: say so, never fake it
        print(f"placement map skipped: {e!r}")
        return
    xy, rad = pb["client_xy"], info["radius_m"]
    d = np.hypot(xy[:, None, 0] - uav0[None, :, 0], xy[:, None, 1] - uav0[None, :, 1])
    cov = (d <= rad).any(1)
    fig, ax = plt.subplots(figsize=(6, 6))
    for sel, c, lab in ((pb["direct"], "tab:green", "direct (terrestrial)"), (~pb["direct"] & cov, "tab:blue", "UAV-covered"),
                        (~pb["direct"] & ~cov, "tab:gray", "uncovered")):
        ax.scatter(xy[sel, 0], xy[sel, 1], s=8, c=c, label=lab)
    for u in uav0:
        ax.add_patch(plt.Circle(u, rad, fill=False, lw=0.6, color="tab:red"))
    ax.scatter(uav0[:, 0], uav0[:, 1], marker="^", c="tab:red", s=25, label=f"UAV (K={info['K']})")
    ax.set_aspect("equal"); ax.legend(fontsize=6, loc="upper right")
    ax.set_title(f"N={N}, seed {seed}: initial placement, coverage {info['coverage0']:.2f}, r={rad:.0f} m")
    fig.tight_layout(); fig.savefig(OUT / "figures" / f"placement_N{N}_seed{seed}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    df = load()
    if df.empty:
        raise SystemExit(f"no runs under {G}")
    df.to_csv(OUT / "tables" / "all_runs.csv", index=False)
    mt = main_table(df)
    save(mt[~mt.arm.str.startswith(REF + "_")], "main")
    save(mt[mt.arm.str.startswith(REF)], "ablations")
    pt = pooled_table(df)
    if len(pt):
        save(pt, "pooled")
    save(flag_table(df), "flag_split")
    sens = mt[(~mt.setting.isin(MAIN))]
    if len(sens):
        save(sens, "sensitivity")
    figures(df)
    print(f"paper: {len(df)} runs, settings {sorted(df.setting.unique())}, commits {sorted(df.commit.unique())}")
    for setting in TEST:
        s = mt[(mt.setting == setting) & (mt.arm == REF)]
        for _, r in s.iterrows():
            print(f"paper {setting} N={r.N}: HiME-2 AUPRC {r.auprc:.4f} ± {r.ci95:.4f} over {r.seeds} seeds")
