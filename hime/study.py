"""Shared study setup: one (N, seed) world, its federated problem, UAV start and base engine config."""
import json
import math
from pathlib import Path

import numpy as np

from . import data as D
from .pipeline import prepare
from .rng import stream
from .schedule import kappas
from .uav import best_altitude, calibrate_K, kmeans

STUDY = Path("configs/study.json")
CALIB = Path("configs/calibration.json")
TUNED = Path("configs/tuned.json")
V0 = Path("configs/v0.json")                                  # leave-fold-out V0 picks per test fold


def test_fold(seed):
    b = D.buildings()[["building_id", "fold"]].merge(D.split(seed), on="building_id")
    return int(b.loc[b.split_role == "test", "fold"].iloc[0])


def v0_for(seed, S):
    """(cell, r, lam_I) chosen without the seed's test fold; falls back to the study defaults."""
    if not V0.exists():
        return S["cell"], S["r"], S["lam_I"]
    p = json.loads(V0.read_text())["picks"][str(test_fold(seed))]
    return p["cell"], p["r"], p["lam"]


def load(path=STUDY, **over):
    S = json.loads(Path(path).read_text()); S.update(over)
    return S


def eval_role(seed):
    return "test" if D.seed_role(seed) in D.TEST_ROLES else "val"


def setup(N, seed, S, calib=None, **world_kw):
    """Returns (world, problem, uav0, base config dict, info). Test-role seeds go through the TestVault.
    `world_kw` passes options such as change=True to data.world."""
    cell, r, lam_I = v0_for(seed, S)
    w = D.world(N, seed, eval_role=eval_role(seed), encoder=cell, emb_root=S["emb_root"],
                img_missing=S.get("img_missing", 0.0), img_noise=S.get("img_noise", 0.0), **world_kw)
    if S.get("pos_keep", 1.0) < 1.0:                          # sparse positives (G5): drop training positives
        w["client"] = D.drop_positives(w, S["pos_keep"], seed, N)
    full = w["xI"].shape[1]
    pb = prepare(w, r=None if not r or r >= full else r, lam=S["lam_S"])
    pb["experts"]["I"].lam = lam_I
    if S.get("alpha_mult", 1.0) != 1.0:                       # availability sensitivity
        pb["alpha"] = np.clip(pb["alpha"] * S["alpha_mult"], 0.01, 1.0)
    h, rad = best_altitude(L=S["L"], env=S.get("env", "suburban"))   # channel sweep: suburban | urban (Al-Hourani)
    nd = ~pb["direct"]
    cal = (calib or {}).get(str(N))
    K = cal["K"] if cal else calibrate_K(pb["client_xy"][nd], rad, Ks=range(4, S["kmax"] + 1, 2))
    if S.get("k_mult", 1.0) != 1.0:                           # UAV count: half, default, double (G3)
        K = max(2, round(K * S["k_mult"]))
    uav0 = kmeans(pb["client_xy"][nd], K, np.ones(nd.sum()), stream(seed, "kmeans"))
    d = np.hypot(pb["client_xy"][:, None, 0] - uav0[None, :, 0], pb["client_xy"][:, None, 1] - uav0[None, :, 1])
    cov = (d <= rad).any(1) | pb["direct"]
    M = cal["M"] if cal else max(1, round(S["m_frac"] * float(pb["alpha"][cov].sum())))
    if S.get("m_mult", 1.0) != 1.0:                           # tight byte budget per round (G5)
        M = max(1, round(M * S["m_mult"]))
    C = math.ceil(1.5 * M / K) if (cal is None or S.get("k_mult", 1.0) != 1.0 or S.get("m_mult", 1.0) != 1.0) else cal["C"]
    P = np.array([e.nbytes for e in pb["experts"].values()], float)
    kap = kappas(P, np.ones(len(P)), K, budget=S["bh_frac"] * 2 * M * P.sum())
    base = dict(T=S["T"], M=M, C=C, kappa=tuple(int(k) for k in kap), L=S["L"], seed=seed)
    if TUNED.exists():                                        # Phase 9 tuning result (HiME-2 hyperparameters)
        base.update(json.loads(TUNED.read_text())["best"])
    base.update(S.get("base_over", {}))                       # study-wide overrides (v2: shared step size)
    for k in ("dropout", "straggler", "track", "eval_every", "byte_budget", "env"):   # engine options set by the study
        if k in S:
            base[k] = S[k]
    if S.get("Tmax") and S.get("byte_budget"):
        base["T"] = S["Tmax"]
    if S.get("arm_over"):                                     # per-arm tuned settings (v3); hime.arms.config pops them
        base["arm_over"] = S["arm_over"]
    info = dict(N=N, seed=seed, role=D.seed_role(seed), cell=cell, r=r, lam_I=lam_I, K=K, M=M, C=C, kappa=list(base["kappa"]),
                radius_m=rad, altitude_m=h, coverage0=float(cov.mean()), clients=int(w["N"]))
    return w, pb, uav0, base, info
