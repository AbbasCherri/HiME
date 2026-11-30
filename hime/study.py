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


def load(path=STUDY, **over):
    S = json.loads(Path(path).read_text()); S.update(over)
    return S


def eval_role(seed):
    return "test" if D.seed_role(seed) in ("confirmation", "replication") else "val"


def setup(N, seed, S, calib=None):
    """Returns (world, problem, uav0, base config dict, info). Test-role seeds go through the TestVault."""
    w = D.world(N, seed, eval_role=eval_role(seed), encoder=S["cell"], emb_root=S["emb_root"])
    pb = prepare(w, r=S["r"] or None, lam=S["lam_S"])
    pb["experts"]["I"].lam = S["lam_I"]
    if S.get("alpha_mult", 1.0) != 1.0:                       # availability sensitivity
        pb["alpha"] = np.clip(pb["alpha"] * S["alpha_mult"], 0.01, 1.0)
    h, rad = best_altitude(L=S["L"])
    nd = ~pb["direct"]
    cal = (calib or {}).get(str(N))
    K = cal["K"] if cal else calibrate_K(pb["client_xy"][nd], rad, Ks=range(4, S["kmax"] + 1, 2))
    uav0 = kmeans(pb["client_xy"][nd], K, np.ones(nd.sum()), stream(seed, "kmeans"))
    d = np.hypot(pb["client_xy"][:, None, 0] - uav0[None, :, 0], pb["client_xy"][:, None, 1] - uav0[None, :, 1])
    cov = (d <= rad).any(1) | pb["direct"]
    M = cal["M"] if cal else max(1, round(S["m_frac"] * float(pb["alpha"][cov].sum())))
    C = cal["C"] if cal else math.ceil(1.5 * M / K)
    P = np.array([e.nbytes for e in pb["experts"].values()], float)
    kap = kappas(P, np.ones(len(P)), K, budget=S["bh_frac"] * 2 * M * P.sum())
    base = dict(T=S["T"], M=M, C=C, kappa=tuple(int(k) for k in kap), L=S["L"], seed=seed)
    if TUNED.exists():                                        # Phase 9 tuning result (HiME-2 hyperparameters)
        base.update(json.loads(TUNED.read_text())["best"])
    info = dict(N=N, seed=seed, role=D.seed_role(seed), K=K, M=M, C=C, kappa=list(base["kappa"]),
                radius_m=rad, altitude_m=h, coverage0=float(cov.mean()), clients=int(w["N"]))
    return w, pb, uav0, base, info
