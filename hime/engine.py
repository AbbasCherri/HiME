"""Hierarchical FL engine for HiME-2 and its controls (plan 2.5-2.8, 2.11)."""
import math
from dataclasses import dataclass

import numpy as np

from .baselines import SAMPLERS, FedAU
from .fusion import fit_stacker, stacker_logit
from .metrics import average_precision, ece
from .participation import allocate, ema_floor, importance, inclusion_probs, sampford
from .rng import stream
from .schedule import placement_period
from .uav import best_altitude, place, radius


@dataclass
class Config:
    T: int = 100
    M: int = 10
    C: int | None = None
    tau: int = 5
    eta_l0: float = 1.0
    eta_e: float = 1.0
    eps: float = 0.1
    kappa: tuple = (1, 1)            # per expert, in order of pb["experts"]
    Tp: int | None = None
    correction: bool = True
    client_corr: bool = False        # B7 MTGC client-group correction z_i inside local steps
    L: float = 123.0                 # path-loss limit chosen by the coverage sweep (plan: 117)
    env: str = "suburban"
    hmin: float = 10.0
    hmax: float = 150.0
    dmax: float = 6000.0             # 20 m/s x 300 s
    sampler: str = "sampford"        # sampford | v1 | uniform | delta (B1) | kvib (B2)
    placement: str = "hime"          # hime | static
    use_alpha: bool = True
    avail_weight: str = "ema"        # ema (HiME alpha_hat) | fedau (B3) | oracle (B8: true alpha known)
    altitude: float | None = None    # fixed UAV altitude (B9: 100 m); None = best altitude
    use_chi: bool = True
    seed: int = 0
    eval_every: int = 10
    server_opt: str = "plain"        # plain | momentum | adam: server step on the global pseudo-gradient
    server_lr: float = 1.0
    server_beta: float = 0.9
    edge_newton: bool = False        # HiME edges: quasi-Newton step from client gradients and running Hessian
    newton_cap: float = 5.0          # trust region on the Newton step norm


def _draw(cfg, a, s, rng):
    """Returns (local indices, HT weight per draw)."""
    if s == 0:
        return np.array([], int), np.array([])
    if cfg.sampler == "uniform":
        pi = np.full(len(a), s / len(a))
    else:
        pi = inclusion_probs(a, s, cfg.eps)
    if cfg.sampler == "v1":                                   # design v1: multinomial with replacement
        p = pi / s
        d = rng.choice(len(a), size=s, p=p)
        return d, 1.0 / (s * p[d])
    S = sampford(pi, rng)
    return S, 1.0 / pi[S]


def run(pb, cfg: Config, uav_xy0, theta_star=None):
    E = pb["experts"]; names = list(E); N = len(pb["client_rows"]); K = len(uav_xy0)
    kap = dict(zip(names, cfg.kappa))
    Tp = cfg.Tp or placement_period(cfg.kappa)
    assert all(Tp % k == 0 for k in cfg.kappa), "T_p must be a multiple of every kappa"
    r_av, r_sm, r_pl = (stream(cfg.seed, k) for k in ("availability", "sampling", "placement"))
    avail = r_av.random((cfg.T, N)) < pb["alpha"][None]      # common random numbers across arms
    Xc = {m: [pb["X"][m][r] for r in pb["client_rows"]] for m in names}
    yc = [pb["y"][r] for r in pb["client_rows"]]
    n_i = np.array([len(r) for r in pb["client_rows"]], float)
    omega = n_i / n_i.sum()
    alpha_hat, chi = np.full(N, 0.5), np.ones(N)
    a_pred = np.sqrt(len(names)) * omega
    if cfg.altitude is None:
        h, rad = best_altitude(cfg.hmin, cfg.hmax, L=cfg.L, env=cfg.env)
    else:
        h, rad = cfg.altitude, radius(cfg.altitude, L=cfg.L, env=cfg.env)
    C = cfg.C or math.ceil(1.5 * cfg.M / K)
    Pm = {m: E[m].nbytes for m in names}
    theta = {m: np.zeros(E[m].dim) for m in names}
    last = {m: theta[m].copy() for m in names}; H = {m: 0.0 for m in names}
    zc = {m: np.zeros((N, E[m].dim)) for m in names} if cfg.client_corr else None
    zok = {m: np.zeros(N, bool) for m in names} if cfg.client_corr else None   # z_i set this global round
    uav = np.array(uav_xy0, float); edge = np.full(N, -1); moved = np.zeros(K, bool)
    B = dict(access_down=0, access_up=0, backhaul=0)
    samp = SAMPLERS[cfg.sampler](N, cfg.T, pb) if cfg.sampler in SAMPLERS else None   # baselines: no probe
    if samp is not None and hasattr(samp, "B"):
        samp.B = cfg.M
    fau, prev_resp = (FedAU(N), None) if cfg.avail_weight == "fedau" else (None, None)
    hist, placements = [], []
    vel = {m: np.zeros(E[m].dim) for m in names}              # server momentum / Adam first moment
    sec = {m: np.zeros(E[m].dim) for m in names}              # Adam second moment
    newton = cfg.edge_newton and samp is None
    hbar = {m: np.zeros((K + 1, E[m].dim, E[m].dim)) for m in names} if newton else None  # edge curvature EMA
    hset = {m: np.zeros(K + 1, bool) for m in names} if newton else None
    for t in range(1, cfg.T + 1):
        if (t - 1) % Tp == 0:                                 # placement epoch
            nd = np.flatnonzero(~pb["direct"])
            if cfg.placement == "hime" and len(nd):
                uav, sel, info = place(pb["client_xy"][nd], a_pred[nd], uav, rad, cfg.dmax, Tp, r_pl)
                moved = sel != 0
                placements.append(dict(t=t, best=info["best"], start_f=info["start_f"], final_f=info["final_f"]))
            else:
                moved = np.zeros(K, bool)
            d = np.hypot(pb["client_xy"][:, None, 0] - uav[None, :, 0], pb["client_xy"][:, None, 1] - uav[None, :, 1])
            cov = d <= rad * (1 + 1e-9)
            edge = np.where(cov.any(1), 1 + np.argmin(np.where(cov, d, np.inf), 1), -1)
            edge[pb["direct"]] = 0
            if cfg.use_chi:
                chi = ema_floor(chi, (edge >= 0).astype(float), 0.2, 0.2)
            wt = np.tile(omega / chi, (len(names), 1))
            on = edge >= 0
            W = {m: np.bincount(edge[on], weights=wt[k][on], minlength=K + 1) for k, m in enumerate(names)}
            th_e = {m: np.tile(theta[m], (K + 1, 1)) for m in names}
            yv = {m: np.zeros((K + 1, E[m].dim)) for m in names}
            t0 = t
        reach = edge >= 0
        if t == t0:                                           # a UAV that moved serves nobody this round
            reach &= ~((edge >= 1) & moved[np.maximum(edge - 1, 0)])
        resp = reach & avail[t - 1]
        if cfg.use_alpha:
            alpha_hat[reach] = ema_floor(alpha_hat[reach], resp[reach].astype(float), 0.1, 0.2)
        ah = alpha_hat if cfg.use_alpha else np.ones(N)
        if cfg.avail_weight == "oracle":                      # B8: success probability known
            ah = pb["alpha"]
        if fau is not None:                                   # FedAU: 1/omega replaces alpha_hat
            ah = 1.0 / (fau.step(prev_resp) if prev_resp is not None else fau.w)
            prev_resp = resp.copy()
        U = np.flatnonzero(resp)
        if samp is None:
            ghat = np.array([[np.linalg.norm(E[m].grad(th_e[m][edge[i]], Xc[m][i], yc[i])) for i in U] for m in names]).reshape(len(names), len(U))
            a = importance(ghat, wt[:, U], ah[U]) if len(U) else np.zeros(0)
            a_pred[U] = a
        else:
            a = np.ones(len(U))                               # baselines: budget split by client count
        eta_l = cfg.eta_l0 * (1 + t / 10) ** -0.5
        eU = edge[U]
        A = np.bincount(eU, weights=a, minlength=K + 1)
        size = np.bincount(eU, minlength=K + 1)
        s = size.copy() if getattr(samp, "full", False) else allocate(A, np.minimum(C, size), cfg.M)
        for j in range(K + 1):
            mem = U[eU == j]
            if not s[j]:
                S, hw = np.array([], int), np.array([])
            elif samp is None:
                S, hw = _draw(cfg, a[eU == j], int(s[j]), r_sm)
            else:
                S, hw = samp.draw(mem, int(s[j]), r_sm, t)
            upd = {}
            for k, m in enumerate(names):
                if W[m][j] <= 0:
                    continue
                base = th_e[m][j]
                acc = np.zeros_like(base)
                hac = np.zeros((len(base), len(base))) if newton else None
                cache = {}
                if zc is not None and len(S):                             # MTGC line 3 on the participants
                    part = np.unique(mem[S])
                    gr = {i: E[m].grad(base, Xc[m][i], yc[i]) for i in part}
                    gbar = np.mean([gr[i] for i in part], 0)
                    for i in part:
                        if not zok[m][i]:
                            zc[m][i] = gbar - gr[i]; zok[m][i] = True
                with np.errstate(divide="ignore"):                   # zero-weight clients handled below
                    if samp is not None and samp.equal and len(S):       # unweighted mean of the selected
                        hw = W[m][j] / (len(S) * wt[k, mem[S]])
                    elif samp is not None and samp.biased and len(S):    # data-size-weighted average
                        hw = np.full(len(S), W[m][j] / wt[k, mem[S]].sum())
                for li, c in zip(S, hw):
                    i = mem[li]
                    if newton:                                # gradient and Hessian at the edge model
                        if i not in cache:
                            cache[i] = (E[m].grad(base, Xc[m][i], yc[i]), E[m].hess(base, Xc[m][i], yc[i]))
                        coef = wt[k, i] * c if wt[k, i] > 0 else 0.0
                        acc += coef / ah[i] * cache[i][0]; hac += coef / ah[i] * cache[i][1]
                        continue
                    if i not in cache:
                        lr = eta_l * (samp.lr_scale(i) if hasattr(samp, "lr_scale") else 1.0)
                        cache[i] = E[m].local_steps(base, Xc[m][i], yc[i], cfg.tau, lr,
                                                    None if zc is None else zc[m][i]) - base
                    # A client without training rows has wt = 0. Equal-weight samplers still give it its
                    # 1/|S| share (wt cancels); weighted rules give it none. wt * c was 0 * inf = NaN here.
                    if wt[k, i] > 0:
                        coef = wt[k, i] * c
                    else:
                        coef = W[m][j] / len(S) if samp is not None and samp.equal else 0.0
                    acc += coef / ah[i] * cache[i]
                if newton:
                    if cache:                                 # quasi-Newton: running curvature, light damping,
                        Hn = hac / W[m][j]                    # decaying step (1 + t/10)^-1/2, trust region
                        hbar[m][j] = Hn if not hset[m][j] else 0.5 * hbar[m][j] + 0.5 * Hn
                        hset[m][j] = True
                        Hd = hbar[m][j] + (1e-3 * np.trace(hbar[m][j]) / len(base) + 1e-8) * np.eye(len(base))
                        step = -((1 + t / 10) ** -0.5) * np.linalg.solve(Hd, acc / W[m][j])
                        step *= min(1.0, cfg.newton_cap / max(np.linalg.norm(step), 1e-300))
                    else:
                        step = np.zeros_like(base)
                    th_e[m][j] = E[m].project(base + cfg.eta_e * (step + yv[m][j]))
                    continue
                for i, v in cache.items():
                    upd.setdefault(i, []).append(v)
                th_e[m][j] = E[m].project(base + cfg.eta_e * (acc / W[m][j] + yv[m][j]))
                if zc is not None:                            # MTGC line 9: z_i += (x_i,H - x_j) / (H gamma)
                    for i, v in cache.items():
                        zc[m][i] += (base + v - th_e[m][j]) / (cfg.tau * eta_l)
            if samp is not None and upd:
                ids = list(upd)
                pid = {mem[li]: 1.0 / c for li, c in zip(S, hw)}  # draw prob (with-replacement: s p_i)
                samp.update(np.array(ids), [np.concatenate(upd[i]) for i in ids], [pid[i] for i in ids], wt[0, ids])
            B["access_up"] += len(set(mem[S].tolist())) * sum(Pm.values())
            if newton:                                        # upper triangle of each client Hessian
                B["access_up"] += len(set(mem[S].tolist())) * sum(4 * E[m].dim * (E[m].dim + 1) // 2 for m in names)
        if samp is None:
            B["access_up"] += 4 * len(names) * len(U)           # gradient-norm probe (HiME-2 only)
        B["access_down"] += sum(Pm.values()) * len(np.unique(edge[reach]))
        rec = dict(t=t, available=len(U), sampled=int(s.sum()), reachable=int(reach.sum()))
        for m in names:
            H[m] += cfg.eta_e
            if t % kap[m] == 0:
                act = W[m] > 0
                Wa = W[m][act]
                new = (Wa[:, None] * th_e[m][act]).sum(0) / Wa.sum()
                if cfg.correction:
                    D = th_e[m] - last[m]
                    Db = (Wa[:, None] * D[act]).sum(0) / Wa.sum()
                    yv[m][act] += (Db - D[act]) / H[m]
                    rec[f"wy_{m}"] = float(np.abs((W[m][:, None] * yv[m]).sum(0)).max())
                if cfg.server_opt == "momentum":
                    vel[m] = cfg.server_beta * vel[m] + (new - theta[m])
                    new = E[m].project(theta[m] + cfg.server_lr * vel[m])
                elif cfg.server_opt == "adam":
                    dlt = new - theta[m]
                    vel[m] = cfg.server_beta * vel[m] + (1 - cfg.server_beta) * dlt
                    sec[m] = 0.99 * sec[m] + 0.01 * dlt ** 2
                    new = E[m].project(theta[m] + cfg.server_lr * vel[m] / (np.sqrt(sec[m]) + 1e-3))
                theta[m] = new; th_e[m][:] = new; last[m] = new.copy(); H[m] = 0.0
                if zc is not None:
                    zok[m][:] = False                         # line 3 again in the next global round
                rec[f"kact_{m}"] = int(act[1:].sum())
                B["backhaul"] += Pm[m] * rec[f"kact_{m}"] * (3 if cfg.correction else 2)
        if theta_star is not None and t % cfg.eval_every == 0:
            for m in names:
                rec[f"dist_{m}"] = float(np.linalg.norm(theta[m] - theta_star[m]))
        hist.append(rec)
    # virtual cloud average of the edge models
    final = {}
    for m in names:
        act = W[m] > 0
        final[m] = (W[m][act, None] * th_e[m][act]).sum(0) / W[m][act].sum()
    return dict(theta=final, history=hist, placements=placements, bytes=B, Tp=Tp, altitude=h, radius=rad)


def evaluate(pb, theta, rows_cal=None, rows_test=None, flag_stacker=False, min_pos=5):
    """flag_stacker: separate stacker weights for flagged and unflagged chips (pooled fit where a group has
    fewer than `min_pos` positives or negatives among the calibration rows)."""
    E, X, y, lp = pb["experts"], pb["X"], pb["y"], pb["logit_pi"]
    rc = pb["calib_rows"] if rows_cal is None else rows_cal
    rt = pb["test_rows"] if rows_test is None else rows_test
    g = {m: E[m].logit(theta[m], X[m]) for m in E}
    if set(E) == {"J"}:                                       # joint-model baselines (B10-B12): no stacker
        z, out = g["J"][rt] + lp, {}
    else:
        p = fit_stacker(g["S"][rc], g["I"][rc], y[rc], lp)
        z = stacker_logit(p, g["S"][rt], g["I"][rt], lp)
        out = dict(stacker=p.tolist(), auprc_S=average_precision(y[rt], g["S"][rt]),
                   auprc_I=average_precision(y[rt], g["I"][rt]))
        fl = pb.get("flag")
        if flag_stacker and fl is not None:
            for grp in (True, False):
                c, te = rc[(fl[rc] > 0) == grp], rt[(fl[rt] > 0) == grp]
                if len(te) and min_pos <= y[c].sum() <= len(c) - min_pos:
                    pg = fit_stacker(g["S"][c], g["I"][c], y[c], lp)
                    z[(fl[rt] > 0) == grp] = stacker_logit(pg, g["S"][te], g["I"][te], lp)
    yt = y[rt]
    out.update(auprc=average_precision(yt, z), ece=ece(yt, 1 / (1 + np.exp(-z))), prevalence=float(yt.mean()))
    fl = pb.get("flag")
    if fl is not None:                                        # imagery-audit split of the evaluation rows
        for k, sel in (("flagged", fl[rt] > 0), ("unflagged", fl[rt] == 0)):
            if 0 < yt[sel].sum() < sel.sum():
                out[f"auprc_{k}"] = average_precision(yt[sel], z[sel])
                out[f"prevalence_{k}"] = float(yt[sel].mean())
    return out


def central(pb):
    th = {}
    for m, e in pb["experts"].items():
        rows = np.concatenate(pb["client_rows"])
        th[m] = e.fit_central(pb["X"][m][rows], pb["y"][rows])
    return th
