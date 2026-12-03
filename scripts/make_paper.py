"""Phase 11-12: regenerate every paper table and figure from saved runs (runs/grid), nothing hand-edited.
Tables (CSV, Markdown, LaTeX) and figures go to runs/paper/.
Statistics:
- main table: mean and t-based 95% CI over seeds per (role, N); paired t and Wilcoxon tests against the reference,
  Holm across arms within each (role, N).
- seed-level table (primary from v2 on, docs/STATUS.md): the worlds of one seed share its split and test rows, so
  the unit of replication is the seed. Each arm's difference from the reference is averaged over N within a seed;
  paired t-test over seeds, Holm across arms within the role, bootstrap 95% CI (10,000 resamples of seeds),
  effect size d_z, and the win rate over worlds. With every (N, seed) present this equals the intercept test of the
  mixed model d[N, s] = mu + gamma_N + b_s + e[N, s] with seed as a random effect; its variance components are
  reported as the intra-seed correlation (ICC). A row "combined" pools both test roles (descriptive).
- pooled table: the v2 preregistered pooled test over (N, seed), kept as a secondary result (it treats the N
  worlds of a seed as independent, which makes it anti-conservative).
Rounds to target: first evaluated round at which an arm's AUPRC reaches 95% of the centralized AUPRC of the same
world; an arm that never does counts as T and `target_reached` gives the share. Needs per-round AUPRC in the round
history (recorded from v3 on); undefined (NaN) for runs saved without it.
B12 (FedLoGe) realignment rescales a binary logit by a positive constant, so its AUPRC equals B10's in every world;
the two are merged into one baseline (B10) after checking equality run by run.
Usage: uv run python scripts/make_paper.py [--grid runs/grid] [--out runs/paper] [--ref hime2]
v2: uv run python scripts/make_paper.py --grid runs/grid_v2 --out runs/paper_v2r --ref hime3"""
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
MAIN = ("confirmation", "replication", "confirmation2", "replication2", "confirmation3", "replication3",
        "tuning", "development")
TEST = ("confirmation", "replication", "confirmation2", "replication2", "confirmation3", "replication3")
TARGET = 0.95                                                 # rounds to target: share of the centralized AUPRC
NBOOT = 10_000
G, OUT = Path(a.grid), Path(a.out)
(OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(parents=True, exist_ok=True)


JOINT = {"B10_fedmultimodal", "B11_pmcmfl", "B12_fedloge"}


def curve(f):
    """(round, AUPRC) at every evaluated round of one run that recorded it."""
    h = f.with_name(f.name[:-len(".json")] + ".rounds.json")
    if not h.exists():
        return []
    return [(r["t"], r["auprc"]) for r in json.loads(h.read_text()) if "auprc" in r]


def rounds_to_target(df, curves):
    """rtt: first round reaching TARGET x the centralized AUPRC of the same world; T if never; NaN if the run has
    no per-round AUPRC or the world has no centralized run."""
    cen = df[df.arm == "central"].set_index(["setting", "N", "seed"])["auprc"].to_dict()
    rtt, hit = [], []
    for r in df.itertuples():
        key = (r.setting, r.N, r.seed)
        c = curves.get(key + (r.arm,), [])
        if not c or key not in cen or r.arm == "central":
            rtt.append(np.nan); hit.append(np.nan)
            continue
        ok = [t for t, v in c if v >= TARGET * cen[key]]
        rtt.append(ok[0] if ok else r.T); hit.append(float(bool(ok)))
    df["rtt"], df["rtt_hit"] = rtt, hit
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
                         T=r["provenance"].get("study", {}).get("T", 100), energy_kj=(r.get("energy_j") or np.nan) / 1e3,
                         minutes=r.get("minutes") or np.nan, commit=r["provenance"].get("commit", "")))
    return rounds_to_target(merge_b12(pd.DataFrame(rows)), curves)


def merge_b12(df):
    """B12 = B10 in AUPRC by construction (module docstring); merge after checking every world."""
    if not {"B10_fedmultimodal", "B12_fedloge"} <= set(df.arm):
        return df
    k = ["setting", "N", "seed"]
    a = df[df.arm == "B10_fedmultimodal"].set_index(k)["auprc"]
    b = df[df.arm == "B12_fedloge"].set_index(k)["auprc"]
    common = a.index.intersection(b.index)
    if len(common) and np.allclose(a[common], b[common], rtol=0, atol=1e-12):
        print(f"B12 merged into B10: AUPRC identical in all {len(common)} worlds")
        return df[df.arm != "B12_fedloge"].reset_index(drop=True)
    print("warning: B12 differs from B10, both kept")
    return df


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
            rows.append(dict(setting=setting, N=N, arm=arm, seeds=len(h), auprc=m, ci95=hw, ece=e, mbytes=b,
                             rounds_to_target=h.rtt.mean(), target_reached=h.rtt_hit.mean(),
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


def boot_ci(x, rng):
    """Percentile bootstrap 95% CI of the mean over seeds."""
    m = x[rng.integers(0, len(x), size=(NBOOT, len(x)))].mean(1)
    return np.quantile(m, 0.025), np.quantile(m, 0.975)


def icc(D):
    """Share of the variance of D[N, seed] due to the seed (one-way random effects, ANOVA estimators)."""
    n, S = D.shape
    if n < 2 or S < 2:
        return np.nan
    msb = n * D.mean(0).var(ddof=1)
    msw = ((D - D.mean(0)) ** 2).sum() / (S * (n - 1))
    sb = max(0.0, (msb - msw) / n)
    return sb / (sb + msw) if sb + msw > 0 else np.nan


def seed_table(df):
    """Primary analysis (module docstring): seed-level paired test of each arm against the reference."""
    out = []
    groups = [(s, df[df.setting == s]) for s in TEST if s in set(df.setting)]
    suf = max((s[len(s.rstrip("0123456789")):] for s, _ in groups), default=None)   # newest study: "", "2", "3"
    both = [g for s, g in groups if s in ("confirmation" + (suf or ""), "replication" + (suf or ""))]
    if len(both) == 2:                                        # both test roles of the newest study pooled
        groups.append(("combined" + suf, pd.concat(both)))
    for setting, g in groups:
        p = g.pivot_table(index="N", columns=["seed", "arm"], values="auprc")
        if REF not in set(g.arm):
            continue
        rows = []
        for arm in sorted(set(g.arm) - {REF}):
            seeds = [s for s in sorted(set(g.seed)) if (s, arm) in p.columns and (s, REF) in p.columns]
            D = np.column_stack([p[(s, arm)] - p[(s, REF)] for s in seeds]) if seeds else np.zeros((0, 0))
            D = D[:, np.isfinite(D).all(0)] if D.size else D
            if D.size == 0 or D.shape[1] < 2:
                continue
            d = D.mean(0)
            m, h = ci(d)
            lo, hi = boot_ci(d, np.random.default_rng(0))
            sd = d.std(ddof=1)
            rows.append(dict(setting=setting, arm=arm, seeds=len(d), worlds=D.size, delta=m, ci95=h, boot_lo=lo,
                             boot_hi=hi, d_z=m / sd if sd > 0 else np.nan,
                             p_t=stats.ttest_1samp(d, 0.0).pvalue if sd > 0 else np.nan,
                             win_rate=float((D > 0).mean()), icc=icc(D)))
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
    import matplotlib.ticker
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
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=5))
            ax.set_title(f"{setting}, N={N}: AUPRC vs communication")
            fig.tight_layout(); fig.savefig(OUT / "figures" / f"tradeoff_{setting}_N{N}.png", dpi=200); plt.close(fig)
            pareto = {}                                           # AUPRC against cumulative bytes (tracked runs, v3)
            for f in (G / setting / str(N)).glob("*/*.rounds.json"):
                arm = f.name[:-len(".rounds.json")]
                pts = [(r["cum_bytes"] / 1e6, r["auprc"]) for r in json.loads(f.read_text()) if "auprc" in r and "cum_bytes" in r]
                if pts and arm != "central":
                    pareto.setdefault(arm, []).append(pts)
            if pareto:
                fig, ax = plt.subplots(figsize=(6.5, 4.5))
                for arm, cs in sorted(pareto.items()):
                    n = min(len(c) for c in cs)
                    ax.plot(np.mean([[c[i][0] for i in range(n)] for c in cs], 0),
                            np.mean([[c[i][1] for i in range(n)] for c in cs], 0), label=arm, lw=1, marker=".", ms=3)
                ax.set_xlabel("cumulative bytes (MB)"); ax.set_ylabel("test AUPRC (mean over seeds)")
                ax.set_title(f"{setting}, N={N}: AUPRC against bytes"); ax.legend(fontsize=5, ncol=2)
                fig.tight_layout(); fig.savefig(OUT / "figures" / f"pareto_{setting}_N{N}.png", dpi=200); plt.close(fig)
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
        ax.set_ylim(0, 1)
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
    st = seed_table(df)
    if len(st):
        save(st, "seed_level")
    save(flag_table(df), "flag_split")
    sens = mt[(~mt.setting.isin(MAIN))]
    if len(sens):
        save(sens, "sensitivity")
    figures(df)
    print(f"paper: {len(df)} runs, settings {sorted(df.setting.unique())}, commits {sorted(df.commit.unique())}")
    for setting in TEST:
        s = mt[(mt.setting == setting) & (mt.arm == REF)]
        for _, r in s.iterrows():
            print(f"paper {setting} N={r.N}: {REF} AUPRC {r.auprc:.4f} ± {r.ci95:.4f} over {r.seeds} seeds")
    if len(st):
        print(st[["setting", "arm", "seeds", "delta", "ci95", "p_t_holm", "win_rate", "icc"]].to_string(index=False))
