"""Phase 11-12: regenerate every paper table and figure from saved runs (runs/grid), nothing hand-edited.
Tables (CSV, Markdown, LaTeX) and figures go to runs/paper/. Statistics: mean and t-based 95% CI over
seeds; paired t-test and Wilcoxon signed-rank test of each arm against HiME-2 on the same seeds, Holm
correction across arms within each (role, N).
Usage: uv run python scripts/make_paper.py [--grid runs/grid] [--out runs/paper]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid")
ap.add_argument("--out", default="runs/paper")
a = ap.parse_args()
G, OUT = Path(a.grid), Path(a.out)
(OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(parents=True, exist_ok=True)


def load():
    rows = []
    for f in G.glob("*/*/*/*.json"):
        if f.name.endswith(".rounds.json"):
            continue
        r = json.loads(f.read_text())
        m, inf = r["metrics"], r["info"]
        rows.append(dict(setting=f.parts[-4], N=int(f.parts[-3]), seed=int(f.parts[-2]), arm=r["arm"],
                         auprc=m["auprc"], ece=m.get("ece", np.nan), prevalence=m["prevalence"],
                         auprc_flagged=m.get("auprc_flagged", np.nan), auprc_unflagged=m.get("auprc_unflagged", np.nan),
                         mbytes=sum(r["bytes"].values()) / 1e6, K=inf["K"], M=inf["M"], coverage0=inf["coverage0"],
                         commit=r["provenance"].get("commit", "")))
    return pd.DataFrame(rows)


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
        ref = g[g.arm == "hime2"].set_index("seed")["auprc"]
        rows = []
        for arm, h in g.groupby("arm"):
            m, hw = ci(h.auprc); e, _ = ci(h.ece); b, _ = ci(h.mbytes)
            x = h.set_index("seed")["auprc"]
            common = x.index.intersection(ref.index)
            d = (x[common] - ref[common]).to_numpy()
            pt = stats.ttest_rel(x[common], ref[common]).pvalue if arm != "hime2" and len(common) > 1 and d.std() > 0 else np.nan
            pw = stats.wilcoxon(d).pvalue if arm != "hime2" and len(common) > 5 and np.any(d != 0) else np.nan
            rows.append(dict(setting=setting, N=N, arm=arm, seeds=len(h), auprc=m, ci95=hw, ece=e, mbytes=b,
                             delta_vs_hime2=d.mean() if len(d) else np.nan, p_t=pt, p_wilcoxon=pw))
        t = pd.DataFrame(rows)
        msk = t.p_t.notna()
        t.loc[msk, "p_t_holm"] = holm(t.loc[msk, "p_t"])
        msk = t.p_wilcoxon.notna()
        t.loc[msk, "p_wilcoxon_holm"] = holm(t.loc[msk, "p_wilcoxon"])
        out.append(t.sort_values("auprc", ascending=False))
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
    main = [s for s in df.setting.unique() if s in ("confirmation", "replication", "tuning", "development")]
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
    cov = df.groupby("N")[["coverage0", "K", "M"]].mean()
    if len(cov):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(cov.index, cov.coverage0, marker="o"); ax.set_xlabel("N"); ax.set_ylabel("initial UAV coverage")
        fig.tight_layout(); fig.savefig(OUT / "figures" / "coverage_by_N.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    df = load()
    if df.empty:
        raise SystemExit(f"no runs under {G}")
    df.to_csv(OUT / "tables" / "all_runs.csv", index=False)
    mt = main_table(df)
    save(mt[~mt.arm.str.startswith("hime2_")], "main")
    save(mt[mt.arm.str.startswith("hime2")], "ablations")
    save(flag_table(df), "flag_split")
    sens = mt[(~mt.setting.isin(["confirmation", "replication", "tuning", "development"]))]
    if len(sens):
        save(sens, "sensitivity")
    figures(df)
    print(f"paper: {len(df)} runs, settings {sorted(df.setting.unique())}, commits {sorted(df.commit.unique())}")
    for setting in ("confirmation", "replication"):
        s = mt[(mt.setting == setting) & (mt.arm == "hime2")]
        for _, r in s.iterrows():
            print(f"paper {setting} N={r.N}: HiME-2 AUPRC {r.auprc:.4f} ± {r.ci95:.4f} over {r.seeds} seeds")
