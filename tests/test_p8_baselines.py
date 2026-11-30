"""Phase 8 baselines: defining properties and the published toy results they must reproduce."""
import numpy as np

from hime.baselines import Delta, KVib
from hime.engine import Config, evaluate, run
from hime.participation import inclusion_probs


def _mc_total(sampler, mem, s, x, reps=40000, seed=0):
    rng = np.random.default_rng(seed)
    tot = np.empty(reps)
    for r in range(reps):
        d, w = sampler.draw(mem, s, rng)
        tot[r] = (w * x[mem[d]]).sum()
    return tot.mean(), tot.std() / np.sqrt(reps)


def test_B1_delta_estimator_unbiased_and_mass_kept():
    rng = np.random.default_rng(1)
    smp = Delta(20, 50); smp.z = rng.uniform(0.2, 3.0, 20)
    mem, x = np.arange(3, 15), rng.normal(size=20)
    est, se = _mc_total(smp, mem, 4, x)
    assert abs(est - x[mem].sum()) < 4 * se, (est, x[mem].sum(), se)
    before = smp.z.sum()
    smp.update(np.array([3, 5, 9]), [rng.normal(size=6) for _ in range(3)], [0.1] * 3)
    assert np.isclose(smp.z.sum(), before)                     # eq (16): unsampled mass unchanged


def test_B1_delta_reproduces_toy_example():
    """Appendix B.1: grads (2,2), (4,1), (6,-3); DELTA picks clients 1 and 3 (largest diversity)."""
    smp = Delta(3, 10)
    smp.update(np.arange(3), [np.array([2.0, 2]), np.array([4.0, 1]), np.array([6.0, -3])], [1 / 3] * 3)
    assert set(np.argsort(-smp.z)[:2]) == {0, 2}
    print("DELTA toy example: scores", smp.z.round(3), "-> picks clients 1 and 3 as in the paper")


def test_B2_kvib_reproduces_example_3_2_and_lemma_2_1():
    """Example 3.2: weights [1,3,6], K=2 -> ISP optimum p* = [0.25, 0.75, 1]; Lemma 2.1: ISP <= RSP."""
    a = np.array([1.0, 3, 6])
    p = inclusion_probs(a, 2, eps=0.0)
    assert np.allclose(p, [0.25, 0.75, 1.0])
    isp = ((1 - p) * a ** 2 / p).sum()
    q = 2 * a / a.sum()
    rsp = (3 - 2) / (3 - 1) * (a ** 2 / q).sum()
    assert isp <= rsp
    print(f"K-Vib example 3.2: p* {p} (paper [0.25, 0.75, 1]); ISP variance {isp:.3f} <= RSP {rsp:.3f}")


def test_B2_kvib_unbiased_expected_size_and_floor():
    rng = np.random.default_rng(2)
    smp = KVib(30, 100); smp.update(np.arange(30), [rng.normal(size=4) * rng.uniform(0.1, 5) for _ in range(30)], [0.5] * 30)
    mem, x, s = np.arange(30), rng.normal(size=30), 6
    est, se = _mc_total(smp, mem, s, x)
    assert abs(est - x.sum()) < 4 * se
    theta = min(1.0, (30 / (100 * s)) ** (1 / 3))
    pi = inclusion_probs(np.sqrt(smp.w + smp.G ** 2 * 30 / (s * theta)), s, theta)
    assert np.isclose(pi.sum(), s) and pi.max() <= 1 + 1e-12 and pi.min() >= theta * s / 30 - 1e-12


def test_B1_B2_run_in_engine(small):
    w, pb, uav = small
    for sm in ("delta", "kvib"):
        out = run(pb, Config(T=40, M=10, seed=1004, sampler=sm), uav)
        ev = evaluate(pb, out["theta"])
        print(f"engine with {sm}: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
        assert ev["auprc"] > 2 * ev["prevalence"]


def test_B3_fedau_weight_recovers_inverse_participation():
    """Section 3: the average (cutoff) participation interval estimates 1/p_n; periodic -> exact period."""
    from hime.baselines import FedAU
    rng = np.random.default_rng(3)
    p, T, K = np.array([0.5, 0.2, 0.1]), 100000, 50
    fa = FedAU(3, K)
    part = rng.random((T, 3)) < p
    for t in range(1, T):
        w = fa.step(part[t - 1])
    target = (1 - (1 - p) ** K) / p                           # mean of min(Geometric(p), K)
    se = np.sqrt((1 - p) / p ** 2 / (T * p))                  # sd of an interval / sqrt(#intervals)
    assert np.all(np.abs(w - target) < 4 * se), (w, target, se)
    fb = FedAU(1)
    for t in range(1, 400):
        v = fb.step(np.array([t % 4 == 1]))
    assert abs(v[0] - 4) < 0.05
    print("FedAU interval weights:", w.round(2), "target (cutoff mean, about 1/p):", target.round(2))


def test_B4_fedcbs_lowers_class_imbalance():
    """Table 3: selected sets are more class-balanced (lower QCID) than uniformly sampled ones."""
    from hime.baselines import FedCBS, Uniform
    rng = np.random.default_rng(4)
    N = 40
    y = np.concatenate([(rng.random(50) < rng.beta(0.3, 3)).astype(float) for _ in range(N)])
    pb = {"client_rows": [np.arange(50 * i, 50 * (i + 1)) for i in range(N)], "y": y}
    cbs, uni = FedCBS(N, 100, pb), Uniform(N, 100, pb)
    mem = np.arange(N)

    def qcid(S):
        share = y[np.concatenate([pb["client_rows"][i] for i in S])].mean()
        return (share - 0.5) ** 2 + (0.5 - share) ** 2

    qc = np.mean([qcid(mem[cbs.draw(mem, 5, rng)[0]]) for _ in range(300)])
    qu = np.mean([qcid(mem[uni.draw(mem, 5, rng)[0]]) for _ in range(300)])
    assert qc < qu, (qc, qu)
    print(f"Fed-CBS mean QCID {qc:.4f} vs uniform {qu:.4f}")


def test_B3_B4_run_in_engine(small):
    w, pb, uav = small
    for kw in (dict(sampler="uniform_b", avail_weight="fedau"), dict(sampler="fedcbs", use_alpha=False)):
        out = run(pb, Config(T=40, M=10, seed=1004, **kw), uav)
        ev = evaluate(pb, out["theta"])
        print(f"engine with {kw}: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
        assert ev["auprc"] > 2 * ev["prevalence"]


def test_B5_hicsfl_entropy_ranks_balance_and_prefers_balanced():
    """Theorem 3.3: balanced clients get higher estimated entropy; gamma_t > 0 favours their cluster."""
    from hime.baselines import HiCS
    from hime.experts import LinearExpert
    rng = np.random.default_rng(5)
    N, n = 12, 200
    share = np.r_[np.full(6, 0.5), np.full(6, 0.03)]
    y = np.concatenate([(rng.random(n) < p).astype(float) for p in share])
    X = np.c_[np.ones(N * n), rng.normal(size=(N * n, 3))]
    rows = [np.arange(n * i, n * (i + 1)) for i in range(N)]
    e = LinearExpert(4, 0.0)
    pb = {"client_rows": rows, "y": y, "experts": {"S": e}}
    h = HiCS(N, 100, pb)
    ups = [e.local_steps(np.zeros(4), X[r], y[r], 5, 0.002) for r in rows]   # small steps: unsaturated
    h.update(np.arange(N), ups, [1.0] * N)
    H = h._entropy(h.db)
    assert H[:6].min() > H[6:].max(), H
    picks = np.concatenate([h.draw(np.arange(N), 2, rng, t=0)[0] for _ in range(300)])
    assert (picks < 6).mean() > 0.6, (picks < 6).mean()
    print(f"HiCS-FL entropy balanced {H[:6].mean():.3f} vs imbalanced {H[6:].mean():.3f}; "
          f"balanced share of picks {(picks < 6).mean():.2f}")


def test_B5_run_in_engine(small):
    w, pb, uav = small
    out = run(pb, Config(T=40, M=10, seed=1004, sampler="hicsfl", use_alpha=False), uav)
    ev = evaluate(pb, out["theta"])
    print(f"engine with hicsfl: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
    assert ev["auprc"] > 2 * ev["prevalence"]


def test_B6_corrdebias_equalises_effective_weight():
    """Algorithm 1: participation frequency x step scale nu_i = B/N for every client, however skewed."""
    from hime.baselines import CorrDebias
    rng = np.random.default_rng(6)
    N, B = 20, 4
    c = CorrDebias(N, 500, None, B=B)
    reach = np.linspace(0.2, 1.0, N)                         # skewed, unknown participation process
    for t in range(1, 2001):
        mem = np.flatnonzero(rng.random(N) < reach)
        if len(mem) >= B:
            c.draw(mem, B, rng, t)
    eff = np.array([c.cnt[i] / c.t * c.lr_scale(i) for i in range(N) if c.cnt[i]])
    assert np.allclose(eff, B / N), eff
    freq = c.cnt / c.t
    print(f"CorrDebias: selection frequency ranges {freq.min():.3f}-{freq.max():.3f}, effective weight {eff.mean():.3f} = B/N")


def test_B6_run_in_engine(small):
    w, pb, uav = small
    out = run(pb, Config(T=40, M=10, seed=1004, sampler="corrdebias", use_alpha=False), uav)
    ev = evaluate(pb, out["theta"])
    print(f"engine with corrdebias: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
    assert ev["auprc"] > 2 * ev["prevalence"]


def test_B7_mtgc_client_correction_removes_drift(small):
    """MTGC (Section 3): with full participation and many local steps, the client-group correction moves
    the fixed point to the global optimum; without it local drift remains."""
    from hime.engine import central
    from hime.experts import LinearExpert
    w, pb, uav = small
    N = len(pb["client_rows"])
    pc = dict(pb); pc["direct"] = np.ones(N, bool); pc["alpha"] = np.ones(N)
    pc["experts"] = {m: LinearExpert(e.dim, e.lp, e.lam) for m, e in pb["experts"].items()}
    ts = central(pc)
    d = {}
    for cc in (True, False):
        out = run(pc, Config(T=60, M=N, C=N, tau=20, seed=1005, sampler="uniform_b", placement="static",
                             use_chi=False, use_alpha=False, client_corr=cc), uav, theta_star=ts)
        d[cc] = sum(np.linalg.norm(out["theta"][m] - ts[m]) for m in ts)
    print(f"MTGC distance to central optimum with/without client correction: {d[True]:.4f} / {d[False]:.4f}")
    assert d[True] < d[False]


def test_B8_success_probability_weighting_is_unbiased():
    """Eq. (14): dividing each received update by its success probability makes the UAV aggregate unbiased."""
    rng = np.random.default_rng(8)
    P = rng.uniform(0.2, 0.95, 25); x = rng.normal(size=25)
    est = np.array([((rng.random(25) < P) / P * x).sum() for _ in range(40000)])
    se = est.std() / np.sqrt(len(est))
    assert abs(est.mean() - x.sum()) < 4 * se
    print(f"B8 success-probability weighting: mean {est.mean():.3f} vs total {x.sum():.3f} (se {se:.3f})")


def test_B9_selects_most_data_and_fixed_altitude():
    from hime.baselines import DataTop
    from hime.uav import best_altitude, radius
    pb = {"client_rows": [np.arange(n) for n in (5, 50, 20, 80, 10)]}
    S, _ = DataTop(5, 10, pb).draw(np.arange(5), 2, None)
    assert set(S) == {1, 3}
    h, r = best_altitude(10, 150, L=123.0)
    assert radius(100.0, L=123.0) <= r + 1e-9                # fixed 100 m never beats the best altitude
    print(f"B9 radius at 100 m {radius(100.0, L=123.0):.0f} m vs best altitude {h:.0f} m: {r:.0f} m")


def test_B8_B9_run_in_engine(small):
    w, pb, uav = small
    for kw in (dict(sampler="full", avail_weight="oracle", placement="static", M=30, C=30),
               dict(sampler="datatop", use_alpha=False, placement="static", altitude=100.0, M=10)):
        out = run(pb, Config(T=40, seed=1004, **kw), uav)
        ev = evaluate(pb, out["theta"])
        print(f"engine with {kw['sampler']}: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
        assert ev["auprc"] > 2 * ev["prevalence"]


def test_B10_B11_B12_multimodal(small):
    from hime.metrics import average_precision
    from hime.multimodal import fedloge_realign, joint_problem, prototypes
    w, pb, uav = small
    j = joint_problem(pb)
    assert j["X"]["J"].shape[1] == pb["X"]["S"].shape[1] + pb["X"]["I"].shape[1] - 1
    assert j["experts"]["J"].nonneg.sum() == pb["experts"]["S"].nonneg.sum()
    # B11: federated prototypes equal pooled class means; masked rows filled as Algorithm 1 prescribes
    rng = np.random.default_rng(11)
    miss = rng.random(len(pb["y"])) < 0.3
    j11 = joint_problem(pb, missing_I=miss)
    y, BI = pb["y"], pb["X"]["I"][:, 1:]
    train = np.concatenate(pb["client_rows"])
    ok = np.zeros(len(y), bool); ok[train] = True; ok &= ~miss
    P = prototypes(BI, y, [r[ok[r]] for r in pb["client_rows"]])
    assert np.allclose(P[1], BI[ok & (y == 1)].mean(0))
    r1 = train[miss[train] & (y[train] == 1)]
    assert np.allclose(j11["X"]["J"][r1, pb["X"]["S"].shape[1]:], P[1])
    # B12: realignment equalises class-vector norms and leaves the ranking (AUPRC) unchanged
    th = rng.normal(size=j["X"]["J"].shape[1])
    g0, g1 = j["X"]["J"] @ th, j["X"]["J"] @ fedloge_realign(th)
    rt = pb["test_rows"]
    assert np.isclose(average_precision(y[rt], g0[rt]), average_precision(y[rt], g1[rt]))
    for name, prob in (("B10", j), ("B11", j11)):
        out = run(prob, Config(T=40, M=10, seed=1004, sampler="uniform_b", kappa=(1,), use_alpha=False), uav)
        ev = evaluate(prob, out["theta"])
        print(f"engine with {name} joint model: AUPRC {ev['auprc']:.3f} prevalence {ev['prevalence']:.3f}")
        assert ev["auprc"] > 2 * ev["prevalence"]


def test_zero_data_clients_keep_every_baseline_finite(small):
    """Clients holding no training rows (wt = 0) once made equal-weight and data-weighted aggregation
    0 * inf = NaN, and made HiCS-FL draw from a zero-mass cluster. Every sampler must stay finite."""
    w, pb, uav = small
    rows = [r if i % 3 == 0 else r[:0] for i, r in enumerate(pb["client_rows"])]
    pz = dict(pb, client_rows=rows)
    for sampler in ("hicsfl", "corrdebias", "fedcbs", "datatop", "uniform_b", "delta", "kvib"):
        out = run(pz, Config(T=40, M=10, seed=1004, sampler=sampler, use_alpha=False), uav)
        th = np.concatenate(list(out["theta"].values()))
        ev = evaluate(pz, out["theta"])
        assert np.all(np.isfinite(th)) and np.isfinite(ev["auprc"]), sampler
        print(f"zero-data clients, {sampler}: AUPRC {ev['auprc']:.3f}")
