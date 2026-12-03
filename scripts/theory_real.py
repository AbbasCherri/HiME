"""Gate B on real data: every theory check that applies to the real release, run on a development world
(validation rows only, no test access) with the frozen study settings, plus the zero-sum check over every
saved HiME-2 study run. Checks that need a known ground truth or a constructed counterexample are listed
as not applicable, with the reason. Writes runs/theory_real.json; exits 1 if any applicable check fails.
Usage: uv run python scripts/theory_real.py [--N 100] [--seed 1000]"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from hime import data as D
from hime import study
from hime.engine import Config, central, run
from hime.experts import softplus
from hime.features import client_hist, fed_standardise_pca, hist_quantiles, ispline_basis, suff_stats
from hime.fusion import fit_stacker
from hime.participation import (allocate, ht_variance, importance, inclusion_probs, joint_inclusion,
                                multinomial_variance, sampford, sampford_design)
from hime.schedule import placement_period, u_fed
from hime.uav import (best_altitude, candidates, coverage, exact_opt, f_pairs, f_sel, greedy, local_search,
                      pathloss, place)

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=100)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--out", default="runs/theory_real.json")
ap.add_argument("--stability", action="store_true", help="G7: step-size stability threshold vs observed divergence")
ap.add_argument("--stability-seeds", type=int, nargs="+", default=[1000, 1001, 1002, 1003, 1004])
a = ap.parse_args()
assert D.seed_role(a.seed) in ("development", "tuning"), "theory checks use validation rows only"

RES, NA = {}, {
    "P1 log-likelihood-ratio recovery": "needs the true likelihood ratio, known only in the oracle world",
    "P2 oracle recovery, calibration per pattern, w_SI under violated (a)": "same: needs the true class-conditional densities",
    "P3' active bound": "needs an anti-informative expert, a constructed case",
    "NC4/NC5 biased selector and missing HT weights": "constructed counterexamples, not a property of data",
}


def check(name, ok, **ev):
    RES[name] = dict(passed=bool(ok), **ev)
    print(f"{'PASS' if ok else 'FAIL'} {name}: " + ", ".join(f"{k}={v}" for k, v in ev.items()), flush=True)


try:
    S = study.load(str(study.STUDY))
    calib = json.loads(study.CALIB.read_text()) if study.CALIB.exists() else None
    w, pb, uav0, base, info = study.setup(a.N, a.seed, S, calib)
except D.DataBlocked as e:
    raise SystemExit(f"Blocked: {e}")
E, names, rng = pb["experts"], list(pb["experts"]), np.random.default_rng(0)
rows = np.concatenate(pb["client_rows"])
cfg = Config(**base)

# P1: loss gradient on real design matrices (central finite differences).
for m, e in E.items():
    r = rows[rng.choice(len(rows), size=min(5000, len(rows)), replace=False)]
    X, y = pb["X"][m][r], pb["y"][r]
    th = rng.normal(scale=0.1, size=e.dim); g = e.grad(th, X, y)
    idx = rng.choice(e.dim, size=min(12, e.dim), replace=False); I = np.eye(e.dim)
    fd = np.array([(e.loss(th + 1e-6 * I[k], X, y) - e.loss(th - 1e-6 * I[k], X, y)) / 2e-6 for k in idx])
    err = float(np.abs(fd - g[idx]).max() / max(np.abs(g[idx]).max(), 1e-12))
    check(f"P1_gradient_{m}", err < 1e-4, rel_err=f"{err:.2e}", dim=e.dim)

# P3: exact federated statistics, I-spline range and monotonicity, histogram knots, central KKT.
Zs = [w["xI"][r] for r in pb["client_rows"] if len(r)]
Z = np.vstack(Zs)
mu, sd, _ = fed_standardise_pca([suff_stats(z) for z in Zs], 1)
ok = np.allclose(mu, Z.mean(0), rtol=1e-9, atol=1e-9) and np.allclose(sd, Z.std(0), rtol=1e-6)
check("P3_fed_standardisation_equals_pooled", ok, features=Z.shape[1], max_abs_mu_diff=f"{np.abs(mu - Z.mean(0)).max():.1e}")
mono, rng01, knots_ok = True, True, True
for f, t in enumerate(pb["knots"]):
    x = np.sort(w["xS"][:, f]); B = ispline_basis(x, t)
    rng01 &= bool(B.min() >= -1e-12 and B.max() <= 1 + 1e-12); mono &= bool((np.diff(B, axis=0) >= -1e-12).all())
    cols = [w["xS"][r, f] for r in pb["client_rows"] if len(r)]
    allx = np.concatenate(cols); lo, hi = allx.min(), allx.max()
    q = hist_quantiles(sum(client_hist(c, lo, hi) for c in cols), lo, hi)
    knots_ok &= bool(np.all(np.abs(q - np.quantile(allx, [.25, .5, .75])) <= (hi - lo) / 1000 + 1e-12))
check("P3_ispline_range_and_monotone", rng01 and mono, features=len(pb["knots"]))
check("P3_hist_quartiles_within_one_bin", knots_ok, features=len(pb["knots"]))
ts = central(pb)
for m, e in E.items():
    g = e.grad(ts[m], pb["X"][m][rows], pb["y"][rows]); free = ~e.nonneg | (ts[m] > 1e-8)
    kkt = float(max(np.abs(g[free]).max(), max(0.0, -g[~free].min()) if (~free).any() else 0.0))
    check(f"P3_central_kkt_{m}", kkt < 1e-4, kkt=f"{kkt:.1e}", active_bounds=int((~free).sum()))

# P3': stacker on real expert logits (calibration rows): unique optimum, never worse than the fixed fusions.
rc, lp = pb["calib_rows"], pb["logit_pi"]
gS, gI, yc = E["S"].logit(ts["S"], pb["X"]["S"][rc]), E["I"].logit(ts["I"], pb["X"]["I"][rc]), pb["y"][rc]
ps = [fit_stacker(gS, gI, yc, lp, p_init=np.array(p, float)) for p in ([0, 1, 1, 0], [2, 0, 3, -1], [-1, 2, 0, 1])]
spread = float(max(np.abs(ps[0] - p).max() for p in ps)); p = ps[0]; gam = 10 / len(yc)


def ll(z):
    return float(np.mean(softplus(z) - yc * z))


L = ll(lp + p[0] + p[1] * gS + p[2] * gI + p[3] * gS * gI)
ok = spread < 1e-4 and L <= ll(lp + gS + gI) + 1e-9 and L <= ll(lp + gS) + gam / 2 + 1e-9 and L <= ll(lp + gI) + gam / 2 + 1e-9
check("P3p_stacker_unique_and_bounds", ok, spread=f"{spread:.1e}", stacker=np.round(p, 3).tolist())

# P6 / T2 / P11 / L5 on the real initial edges, with real client gradients at the start model.
xy, rad = pb["client_xy"], info["radius_m"]
d = np.hypot(xy[:, None, 0] - uav0[None, :, 0], xy[:, None, 1] - uav0[None, :, 1]); cov = d <= rad
edge = np.where(cov.any(1), 1 + np.argmin(np.where(cov, d, np.inf), 1), -1); edge[pb["direct"]] = 0
n_i = np.array([len(r) for r in pb["client_rows"]], float); omega = n_i / n_i.sum(); alpha = pb["alpha"]
G = {m: np.array([E[m].grad(np.zeros(E[m].dim), pb["X"][m][r], pb["y"][r]) for r in pb["client_rows"]]) for m in names}
ghat = np.array([np.linalg.norm(G[m], axis=1) for m in names]); wt = np.tile(omega, (len(names), 1))
V_all = np.hstack([omega[:, None] * G[m] / alpha[:, None] for m in names])
groups = [np.flatnonzero(edge == j) for j in np.unique(edge[edge >= 0])]
bad = 0
for mem in groups:
    aj = importance(ghat[:, mem], wt[:, mem], alpha[mem])
    for s in range(len(mem) + 1):
        pi = inclusion_probs(aj, s); bad += not (abs(pi.sum() - s) < 1e-9 and (pi <= 1 + 1e-12).all() and (pi >= 0).all())
check("P6_inclusion_probs_valid", bad == 0, edges=len(groups), violations=bad)
unb, n_unc, viol, n_cap, n_p11 = 0.0, 0, 0, 0, 0
small = [mem for mem in groups if 3 <= len(mem) <= 9]
for mem in small:
    V = V_all[mem]; an = np.linalg.norm(V, axis=1)
    for s in range(1, len(mem)):
        pi = inclusion_probs(an, s); sets, pr = sampford_design(np.minimum(pi, 1 - 1e-12))
        P = joint_inclusion(sets, pr, len(mem)); pd = np.diag(P)
        est = sum(pk * (V[list(T)] / pd[list(T), None]).sum(0) for T, pk in zip(sets, pr))
        unb = max(unb, float(np.abs(est - V.sum(0)).max() / max(np.abs(V.sum(0)).max(), 1e-300)))
        if (inclusion_probs(an, s, eps=0.0) < 1 - 1e-12).all():
            n_unc += 1; viol += ht_variance(pd, P, V) > multinomial_variance(pi / s, s, V) * (1 + 1e-9)
        else:
            n_cap += 1
        if an.sum() > 0:
            q = rng.dirichlet(np.ones(len(mem)))
            n_p11 += multinomial_variance(an / an.sum(), s, V) > multinomial_variance(q, s, V) + 1e-12
check("P6_HT_unbiased_exact_design", unb < 1e-8, edges=len(small), max_rel_err=f"{unb:.1e}")
check("T2_sampford_dominates_multinomial_uncapped", viol == 0, uncapped=n_unc, violated=int(viol), capped_O5=n_cap)
check("P11_norm_proportional_optimal", n_p11 == 0, violated=int(n_p11))
big = max(groups, key=len)
if len(big) >= 4:
    an = np.linalg.norm(V_all[big], axis=1); s = min(3, len(big) - 1); pi = inclusion_probs(an, s)
    cnt = np.zeros(len(big)); R = 20_000
    for _ in range(R):
        cnt[sampford(pi, rng)] += 1
    z = float(np.max(np.abs(cnt / R - pi) / np.sqrt(pi * (1 - pi) / R + 1e-300)))
    check("P6_sampford_sampler_matches_pi", z <= 4.5, edge_size=len(big), max_z=f"{z:.2f}")
A_edge = np.array([importance(ghat[:, mem], wt[:, mem], alpha[mem]).sum() for mem in groups])
cap_edge = np.array([min(cfg.C, len(mem)) for mem in groups]); l5 = 0
for _ in range(50):
    J = rng.choice(len(groups), size=min(4, len(groups)), replace=False); A, cap = A_edge[J], cap_edge[J]
    M = int(rng.integers(1, cap.sum() + 1)); s = allocate(A, cap, M)
    if M >= (cap > 0).sum():
        best = min(sum(A[j] ** 2 / c[j] for j in range(len(J)) if cap[j] > 0)
                   for c in itertools.product(*[range(1 if cap[j] else 0, cap[j] + 1) for j in range(len(J))]) if sum(c) == M)
        l5 += not np.isclose(sum(A[j] ** 2 / s[j] for j in range(len(J)) if cap[j] > 0), best)
check("L5_allocation_equals_bruteforce", l5 == 0, trials=50, mismatches=l5)

# L7 / L8 / L9' / T1 / P9 on real client positions at the frozen path-loss limit.
h, r = best_altitude(L=S["L"]); dd = np.linspace(0, 3 * r, 300_001); scan = float(dd[pathloss(h, dd) <= S["L"]].max())
check("L7_radius_at_frozen_L", abs(scan - r) < 3 * r / 300_000 + 1e-3 and abs(r - rad) < 1e-6, L=S["L"], altitude_m=round(h, 1), radius_m=round(r, 1))
nd = np.flatnonzero(~pb["direct"]); Xn, wn = xy[nd], omega[nd]
o = uav0[0]; near = Xn[np.argsort(np.hypot(*(Xn - o).T))[:12]]
P = candidates(near, rad, o, cfg.dmax); cc = coverage(P, near, rad)
g = np.stack(np.meshgrid(np.linspace(o[0] - cfg.dmax, o[0] + cfg.dmax, 90), np.linspace(o[1] - cfg.dmax, o[1] + cfg.dmax, 90)), -1).reshape(-1, 2)
g = g[np.hypot(*(g - o).T) <= cfg.dmax]
miss = sum(not cc[:, row].all(1).any() for row in coverage(g, near, rad * (1 - 1e-6)))
check("L8_candidate_sufficiency", miss == 0, clients=12, grid_points=len(g), uncovered_patterns=miss)
Tp = placement_period(cfg.kappa); K3 = uav0[:3]
sub = np.argsort(np.min(np.hypot(Xn[:, None, 0] - K3[None, :, 0], Xn[:, None, 1] - K3[None, :, 1]), 1))[:40]
covs = [coverage(candidates(Xn[sub], rad, u, cfg.dmax), Xn[sub], rad) for u in K3]
opt, _ = exact_opt(covs, wn[sub], Tp); gsel = greedy(covs, wn[sub], Tp); gv = f_sel(gsel, covs, wn[sub], Tp)
lv = f_sel(local_search(gsel, covs, wn[sub], Tp), covs, wn[sub], Tp)
check("T1_greedy_at_least_half_opt", gv >= 0.5 * opt - 1e-12 and gv <= opt + 1e-9 and lv >= gv - 1e-12,
      ratio=round(gv / opt, 4) if opt > 0 else 1.0, local_search_ratio=round(lv / opt, 4) if opt > 0 else 1.0)
ground = [(j, c) for j in range(len(covs)) for c in range(len(covs[j]))]; sub_bad = 0
for _ in range(200):
    idx = rng.permutation(len(ground)); B = [ground[i] for i in idx[:6]]; A = B[:3]; e = ground[idx[6]]
    fa, fb = f_pairs(A, covs, wn[sub], Tp), f_pairs(B, covs, wn[sub], Tp)
    sub_bad += fb < fa - 1e-12 or f_pairs(A + [e], covs, wn[sub], Tp) - fa < f_pairs(B + [e], covs, wn[sub], Tp) - fb - 1e-9
check("L9p_monotone_submodular", sub_bad == 0, trials=200, violations=sub_bad)
pos, sel, pinfo = place(Xn, np.sqrt(len(names)) * wn, uav0, rad, cfg.dmax, Tp, rng)
best = max(pinfo["final_f"].values())
check("P9_place_dominates_starts_and_dmax", all(best >= v - 1e-12 for v in pinfo["start_f"].values())
      and bool((np.hypot(*(pos - uav0).T) <= cfg.dmax + 1e-6).all()), K=len(uav0), best_start=pinfo["best"])

# P4' / P6 bytes / P7 / P10 on a real HiME-2 run with the frozen configuration.
part = np.full(cfg.T, cfg.M)
mono = all(all(x >= y for x, y in zip(us, us[1:])) for us in
           ([u_fed(e.nbytes, part, len(uav0), cfg.T, k) for k in range(1, 20)] for e in E.values()))
check("P4p_routing_monotone", mono, payload_bytes=[e.nbytes for e in E.values()])
c20 = Config(**{**base, "T": 20})
o1, o2 = run(pb, c20, uav0, theta_star=ts), run(pb, c20, uav0, theta_star=ts)
check("P7_deterministic", all(np.array_equal(o1["theta"][m], o2["theta"][m]) for m in names) and o1["bytes"] == o2["bytes"])
Pm = {m: e.nbytes for m, e in E.items()}
exp = sum(Pm[m] * rr[f"kact_{m}"] * (3 if c20.correction else 2) for rr in o1["history"] for m in Pm if f"kact_{m}" in rr)
check("P6_backhaul_bytes_exact", o1["bytes"]["backhaul"] == exp, backhaul=o1["bytes"]["backhaul"])
wy = max((rr.get(f"wy_{m}", 0.0) for rr in o1["history"] for m in names), default=0.0)
check("P10_zero_sum_real_run", wy < 1e-8, max_abs_sum_Wy=f"{wy:.1e}", kappa=list(c20.kappa))

# Saved study runs: zero-sum correction and convergence of HiME-2 (corrected arms only for zero-sum).
files = sorted(Path("runs/grid").glob("*/*/*/hime2.rounds.json"))
if files:
    wys, fell = [], []
    for f in files:
        hist = json.loads(f.read_text())
        wys += [v for rr in hist for k, v in rr.items() if k.startswith("wy_")]
        dist = [sum(v for k, v in rr.items() if k.startswith("dist_")) for rr in hist if any(k.startswith("dist_") for k in rr)]
        if len(dist) > 1:
            fell.append(dist[-1] < dist[0])
    check("P10_zero_sum_saved_hime2_runs", max(wys, default=0.0) < 1e-8, runs=len(files), max_abs_sum_Wy=f"{max(wys, default=0.0):.1e}")
    RES["evidence_hime2_distance_falls"] = dict(passed=None, share=float(np.mean(fell)), runs=len(fell))
    print(f"EVIDENCE HiME-2 final distance below first evaluation in {np.mean(fell):.3f} of {len(fell)} saved runs")

# G7: step-size stability threshold. Local GD on a client loss of smoothness L_i is stable for lr < 2 / L_i. The largest
# local step of a run is eta_l0 (round 1, then it decays), so the derived threshold is eta* = 2 / max_i lambda_max(H_i(0)),
# the largest client Hessian eigenvalue at theta = 0, per expert; the world's threshold is the smaller of the two.
# Prediction under test: a run with eta_l0 > eta* diverges (its summed distance to the central optimum fails to fall).
# Evidence only; the result is recorded whether it matches or not (docs/STATUS.md).
if a.stability:
    from scipy import stats
    rec = []
    for sd in a.stability_seeds:
        assert D.seed_role(sd) in ("development", "tuning")
        w2, pb2, u2, b2, _ = study.setup(a.N, sd, S, calib)
        E2 = pb2["experts"]
        Lm = {m: max(float(np.linalg.eigvalsh(E2[m].hess(np.zeros(E2[m].dim), pb2["X"][m][r], pb2["y"][r]))[-1])
                     for r in pb2["client_rows"] if len(r)) for m in E2}
        eta_star = 2.0 / max(Lm.values())
        ts = central(pb2)
        for eta in (0.5, 0.25, 0.1):
            o = run(pb2, Config(**{**b2, "eta_l0": eta, "tau": 5}), u2, theta_star=ts)
            h = [r for r in o["history"] if any(k.startswith("dist_") for k in r)]
            dd = [sum(v for k, v in r.items() if k.startswith("dist_")) for r in h]
            ratio = dd[-1] / dd[0] if np.all(np.isfinite(dd)) else np.inf
            rec.append(dict(seed=sd, eta=eta, eta_star=eta_star, L=Lm, ratio=ratio, diverged=bool(ratio >= 1.0)))
            print(f"stability seed {sd} eta {eta}: eta* {eta_star:.3f} L {Lm['S']:.2f}/{Lm['I']:.2f} dist ratio {ratio:.3f}", flush=True)
    pred = np.array([r["eta"] > r["eta_star"] for r in rec]); obs = np.array([r["diverged"] for r in rec])
    lr = np.log([r["eta"] / r["eta_star"] for r in rec]); lo = np.log(np.minimum([r["ratio"] for r in rec], 1e6))
    rho = stats.spearmanr(lr, lo)
    RES["evidence_G7_step_size_threshold"] = dict(passed=None, runs=len(rec), accuracy=float((pred == obs).mean()),
                                                 predicted_unstable=int(pred.sum()), observed_diverged=int(obs.sum()),
                                                 spearman=float(rho.statistic), rows=rec)
    print(f"EVIDENCE G7 threshold: accuracy {(pred == obs).mean():.2f} over {len(rec)} runs (predicted unstable {pred.sum()}, "
          f"observed diverged {obs.sum()}), Spearman(log eta/eta*, log dist ratio) {rho.statistic:.2f}")
for k, v in NA.items():
    print(f"N/A {k}: {v}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(dict(N=a.N, seed=a.seed, info=info, checks=RES, not_applicable=NA), indent=1, default=float))
failed = [k for k, v in RES.items() if v["passed"] is False]
print(f"theory_real: {sum(v['passed'] is True for v in RES.values())} passed, {len(failed)} failed {failed}, {len(NA)} not applicable")
raise SystemExit(1 if failed else 0)
