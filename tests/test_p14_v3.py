"""v3 features (docs/PREREGISTRATION_V3.md): byte budget, energy model, dropout, stragglers, label-aware placement,
degraded imagery, sparse positives, per-arm tuned settings, vault v3 rules."""
import numpy as np
import pytest

from hime import data as D
from hime import energy
from hime.arms import config
from hime.engine import Config, run


def _eq(a, b):
    return all(np.array_equal(a["theta"][m], b["theta"][m]) for m in a["theta"])


def test_byte_budget_stops_at_first_round_reaching_it(small):
    w, pb, uav = small
    full = run(pb, Config(T=40, M=8, seed=1100), uav)
    total = sum(full["bytes"].values())
    out = run(pb, Config(T=40, M=8, seed=1100, byte_budget=total / 2), uav)
    assert out["rounds"] < 40 and len(out["history"]) == out["rounds"]
    got = sum(out["bytes"].values())
    assert got >= total / 2                                       # reached
    per_round = total / 40
    assert got - total / 2 < 3 * per_round                       # overshoot is at most about one round
    assert run(pb, Config(T=40, M=8, seed=1100, byte_budget=1e18), uav)["rounds"] == 40   # never reached: runs to T


def test_tracking_is_rng_neutral_and_records_curve(small):
    w, pb, uav = small
    a = run(pb, Config(T=20, M=8, seed=1101), uav)
    b = run(pb, Config(T=20, M=8, seed=1101, track=True, eval_every=5), uav)
    assert _eq(a, b)
    pts = [(r["cum_bytes"], r["auprc"]) for r in b["history"] if "auprc" in r]
    assert [r["t"] for r in b["history"] if "auprc" in r] == [5, 10, 15, 20]
    assert all(np.isfinite(v) for _, v in pts) and all(x < y for (x, _), (y, _) in zip(pts, pts[1:]))


def test_propulsion_power_matches_literature_values():
    assert energy.HOVER_W == pytest.approx(energy.P0 + energy.PI)           # 168.5 W (Zeng et al. 2019)
    assert 168 < energy.HOVER_W < 169
    assert energy.propulsion_power(10.0) < energy.HOVER_W < energy.propulsion_power(40.0)   # U-shaped in speed


def test_meter_accounts_flight_hover_and_radio():
    m = energy.Meter(K=2, L=123.0)
    d0 = m.round(None, [0, 1e6, 1e6], [0, 1e5, 1e5], [1e5, 1e5])
    assert d0 > energy.T_COMP and m.fly_j == 0 and m.comm_j > 0
    hover = m.hover_j
    assert hover == pytest.approx(energy.HOVER_W * d0 * 2)
    d1 = m.round([600.0, 0.0], [0, 0, 0], [0, 0, 0], [0, 0])               # one UAV relocates 600 m = 30 s
    assert d1 == pytest.approx(energy.T_COMP + 30.0)
    assert m.fly_j == pytest.approx((m.fly_w - energy.HOVER_W) * 30.0)
    t = m.totals()
    assert t["total_j"] == pytest.approx(t["hover_j"] + t["fly_j"] + t["comm_j"])
    assert t["minutes"] == pytest.approx((d0 + d1) / 60)


def test_engine_reports_energy_and_more_rounds_cost_more(small):
    w, pb, uav = small
    a = run(pb, Config(T=10, M=8, seed=1102), uav)["energy"]
    b = run(pb, Config(T=20, M=8, seed=1102), uav)["energy"]
    assert 0 < a["total_j"] < b["total_j"] and a["minutes"] < b["minutes"]
    assert a["hover_j"] == pytest.approx(energy.HOVER_W * a["minutes"] * 60 * len(uav))


def test_dropout_zero_is_identical_and_total_dropout_freezes_the_model(small):
    w, pb, uav = small
    base = run(pb, Config(T=10, M=8, seed=1103), uav)
    assert _eq(base, run(pb, Config(T=10, M=8, seed=1103, dropout=0.0), uav))
    some = run(pb, Config(T=10, M=8, seed=1103, dropout=0.5), uav)
    assert not _eq(base, some) and all(np.all(np.isfinite(v)) for v in some["theta"].values())
    assert some["bytes"]["access_up"] < base["bytes"]["access_up"]
    allgone = run(pb, Config(T=10, M=8, seed=1103, dropout=1.0), uav)
    assert all(np.allclose(v, 0) for v in allgone["theta"].values())


def test_stragglers_run_fewer_local_steps(small):
    w, pb, uav = small
    base = run(pb, Config(T=10, M=8, seed=1104, tau=5), uav)
    assert _eq(base, run(pb, Config(T=10, M=8, seed=1104, tau=5, straggler=0.0), uav))
    slow = run(pb, Config(T=10, M=8, seed=1104, tau=5, straggler=1.0, straggler_steps=0.4), uav)
    ref = run(pb, Config(T=10, M=8, seed=1104, tau=2), uav)                 # every client does round(5 x 0.4) = 2 steps
    assert _eq(slow, ref) and not _eq(base, slow)


def test_label_aware_placement_costs_eight_bytes_per_client_and_changes_weights(small):
    w, pb, uav = small
    N = len(pb["client_rows"])
    st = dict(placement="static", T=6, M=8, seed=1105)
    a, b = run(pb, Config(**st), uav), run(pb, Config(**st, label_aware=1.0), uav)
    assert _eq(a, b) and b["bytes"]["access_up"] - a["bytes"]["access_up"] == 8 * N     # static: weights unused
    h = dict(T=12, M=8, seed=1105)
    p0, p1 = run(pb, Config(**h), uav), run(pb, Config(**h, label_aware=5.0), uav)
    assert all(np.all(np.isfinite(v)) for v in p1["theta"].values())
    assert [x["final_f"] for x in p0["placements"]] != [x["final_f"] for x in p1["placements"]]


def test_degraded_imagery_noise_and_missing_rows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 6)) + 3.0
    member = np.arange(400) < 300
    assert D.degrade_images(x, member, 7, 100) is x                         # nothing requested: untouched
    miss = D.degrade_images(x, member, 7, 100, missing=0.5)
    gone = np.all(miss == x[member].mean(0), axis=1)
    assert 0.4 < gone.mean() < 0.6 and np.array_equal(miss[~gone], x[~gone])
    noisy = D.degrade_images(x, member, 7, 100, noise=1.0)
    assert 0.8 < (noisy - x).std() / x[member].std(0).mean() < 1.2
    assert np.array_equal(noisy, D.degrade_images(x, member, 7, 100, noise=1.0))   # deterministic per seed and N
    assert not np.array_equal(noisy, D.degrade_images(x, member, 8, 100, noise=1.0))


def test_drop_positives_only_touches_training_positives(small):
    w, pb, uav = small
    keep = D.drop_positives(w, 0.3, 11, 30)
    lost = (w["client"] >= 0) & (keep < 0)
    assert lost.any() and (w["y"][lost] > 0).all() and not w["calib"][lost].any()
    tr = (w["client"] >= 0) & ~w["calib"] & (w["y"] > 0)
    assert 0.55 < lost.sum() / tr.sum() < 0.85
    assert np.array_equal(D.drop_positives(w, 1.0, 11, 30), w["client"])


def test_per_arm_tuned_settings_override_only_their_arm():
    base = dict(M=5, C=2, T=10, seed=0, arm_over={"hime3": dict(eta_l0=0.1, tau=2)})
    assert config("hime3", base, 10).eta_l0 == 0.1 and config("hime3", base, 10).tau == 2
    assert config("B1_delta", base, 10).eta_l0 == Config().eta_l0
    assert config("hime3_lap", base, 10).label_aware == 1.0 and config("hime3", base, 10).label_aware == 0.0


def test_vault_v3_seed_roles_and_tag(monkeypatch):
    assert D.SEED_ROLES["confirmation3"] == range(7000, 7020) and D.SEED_ROLES["replication3"] == range(8000, 8020)
    assert {"confirmation3", "replication3"} <= D.TEST_ROLES and not ({"confirmation3", "replication3"} & D.RETIRED)
    assert D.TestVault([0]).tag == ("freeze-v3",)
    monkeypatch.setattr(D.TestVault, "frozen", lambda self: False)
    with pytest.raises(PermissionError):
        D.TestVault([0]).rows(7000)                                          # v3 rows need the freeze-v3 tag
    monkeypatch.setattr(D.TestVault, "frozen", lambda self: True)
    assert list(D.TestVault([3]).rows(8019)) == [3]
