"""Improvement study (docs/IMPROVE.md): server optimizers, edge Newton step, flag-aware stacker, change features."""
import numpy as np

from hime.engine import Config, central, evaluate, run
from hime.experts import LinearExpert, logit


def test_hessian_matches_finite_differences_of_gradient():
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(80), rng.normal(size=(80, 4))]; y = (rng.random(80) < 0.2).astype(float)
    e = LinearExpert(5, logit(0.2), lam=0.05); th = rng.normal(scale=0.3, size=5)
    fd = np.array([(e.grad(th + h, X, y) - e.grad(th - h, X, y)) / 2e-6 for h in np.eye(5) * 1e-6]).T
    assert np.allclose(fd, e.hess(th, X, y), atol=1e-6)
    assert np.allclose(e.hess(th, X[:0], y[:0]), np.diag([0.0] + [0.05] * 4))     # empty client: ridge only


def test_edge_newton_converges_fast_with_exact_gradients(small):
    """Defining property: with full participation on one edge (exact gradient and Hessian), the damped Newton
    step gets closer to the central optimum than plain local steps. Under sampling noise it need not win;
    that regime is what the diagnostics measure."""
    w, pb, uav = small
    N = len(pb["client_rows"])
    pz = dict(pb, alpha=np.ones(N), direct=np.ones(N, bool))   # every client available, all on the direct edge
    ts = central(pz)
    dist = {}
    for newton in (False, True):
        out = run(pz, Config(T=8, M=N, C=N, kappa=(1, 1), use_alpha=False, seed=1005, edge_newton=newton), uav)
        assert all(np.all(np.isfinite(v)) for v in out["theta"].values())
        dist[newton] = sum(np.linalg.norm(out["theta"][m] - ts[m]) for m in ts)
    print(f"edge Newton distance to central {dist[True]:.3f} vs plain {dist[False]:.3f} (full participation)")
    assert dist[True] < 0.9 * dist[False]


def test_server_momentum_with_zero_beta_is_plain_and_adam_is_finite(small):
    w, pb, uav = small
    plain = run(pb, Config(T=10, M=8, seed=1006), uav)
    mom0 = run(pb, Config(T=10, M=8, seed=1006, server_opt="momentum", server_beta=0.0), uav)
    assert all(np.allclose(plain["theta"][m], mom0["theta"][m], atol=1e-12) for m in plain["theta"])
    for opt in ("momentum", "adam"):
        out = run(pb, Config(T=10, M=8, seed=1006, server_opt=opt, server_lr=0.1 if opt == "adam" else 1.0), uav)
        ev = evaluate(pb, out["theta"])
        assert np.isfinite(ev["auprc"]), opt


def test_flag_stacker_equals_pooled_without_flagged_rows_and_runs_with_them(small):
    w, pb, uav = small
    th = central(pb)
    p0 = dict(pb, flag=np.zeros(len(pb["y"])))
    assert evaluate(p0, th)["auprc"] == evaluate(p0, th, flag_stacker=True)["auprc"]
    p1 = dict(pb, flag=(np.random.default_rng(1).random(len(pb["y"])) < 0.3).astype(float))
    ev = evaluate(p1, th, flag_stacker=True, min_pos=1)
    assert np.isfinite(ev["auprc"])


def test_change_features_difference_and_indicator(tmp_path):
    from hime.data import change_features
    for layer, ids, E in (("seamlessphoto", [1, 2, 3], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
                          ("nendophoto2022", [1, 3], [[0.5, 0.5], [1.0, 1.0]])):
        d = tmp_path / layer / "dinov2_vits14"; d.mkdir(parents=True)
        np.save(d / "ids.npy", np.array(ids)); np.save(d / "chip_cls_none.npy", np.array(E, np.float32))
    f = change_features(np.array([1, 2, 3, 4]), audit=tmp_path)
    assert np.allclose(f, [[0.5, 1.5, 1], [0, 0, 0], [4, 5, 1], [0, 0, 0]])


def test_vault_retires_v1_v2_test_seeds_and_needs_freeze_v3(monkeypatch):
    import pytest
    from hime import data as D
    v = D.TestVault([1, 2])
    assert v.tag == ("freeze-v3",)
    monkeypatch.setattr(D.TestVault, "frozen", lambda self: True)
    for s in (3000, 4019, 5000, 6019):
        with pytest.raises(PermissionError):
            v.rows(s)                                         # retired even at a freeze tag
    assert list(v.rows(7000)) == [1, 2] and list(v.rows(8019)) == [1, 2]
    monkeypatch.setattr(D.TestVault, "frozen", lambda self: False)
    with pytest.raises(PermissionError):
        v.rows(8000)                                          # v3 seeds only at freeze-v3


def test_hime3_and_central_arms(small):
    from hime.arms import ARMS, run_arm
    w, pb, uav = small
    assert ARMS["hime3"] == dict(eta_l0=0.25, use_alpha=False, use_chi=False, correction=False)
    base = dict(T=6, M=10, C=None, kappa=(1, 1), seed=1004, eval_every=10)
    ev, out = run_arm("central", pb, w, uav, base, len(pb["client_rows"]))
    assert ev["auprc"] == evaluate(pb, central(pb))["auprc"] and sum(out["bytes"].values()) == 0
    ev3, out3 = run_arm("hime3", pb, w, uav, base, len(pb["client_rows"]))
    evc, outc = run_arm("hime3_corr", pb, w, uav, base, len(pb["client_rows"]))
    assert np.isfinite(ev3["auprc"]) and out3["bytes"]["backhaul"] < outc["bytes"]["backhaul"]   # no correction downlink
