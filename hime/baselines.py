"""Client-sampling baselines (Phase 8) as drop-in within-edge samplers for the hierarchical engine.

Each sampler sees only what its paper allows: the candidates of one edge in one round, the budget s, and
feedback from clients it sampled before (no current-round probe). `draw` returns (local indices into the
candidate list, HT weight per draw); `update` receives, for every distinct sampled client, its raw local
update vector (all experts concatenated), the probability it was drawn with, and its objective weight lam.
`biased` samplers get plain data-size-weighted averaging, `equal` ones an unweighted mean of the selected.

B1 DELTA (Wang et al., NeurIPS 2023), practical version FedPracDELTA, eqs (13) and (16): multinomial
   sampling with replacement, p_i proportional to sqrt(a1 zeta_i^2 + a2 sigma_i^2). Full-batch local steps
   give sigma_L = 0, so p_i is proportional to the gradient diversity zeta_i = ||g_i - mean_S g||. Scores of
   sampled clients are renormalised to keep the mass of the unsampled ones (eq 16). Estimator weight
   1/(s p_i) per draw (Algorithm 1, line 12).
B2 K-Vib (Zeng et al., arXiv 2310.02698v3), Algorithm 2: independent (Poisson) sampling with
   p_i proportional to sqrt(omega_i + gamma), capped at 1 with sum s (Lemma 5.1), mixed with the uniform
   s/n by theta = (n/(T s))^(1/3) (eq 12); feedback pi_t(i) = ||lambda_i g_i|| and
   omega_i += pi_t(i)^2 / p_i for sampled clients; gamma = G^2 n/(s theta) with G the mean first-round
   feedback (Section 6). Estimator weight 1/p_i (Definition 2.1).
B3 FedAU (Wang & Ji, ICLR 2024), Algorithms 1-2: no sampler of its own; each participating client's update
   is weighted by its online average participation interval with cutoff K = 50 (the value used in all its
   experiments). In the engine this replaces the HiME availability correction 1/alpha_hat (see FedAU below);
   clients are drawn uniformly.
B4 Fed-CBS (Zhang et al., ICML 2023), Section 3.3 and Algorithm 1: sequential sampling without replacement,
   P(C_1 = c) ~ QCID({c})^-beta_1 + lambda sqrt(3 ln k / (2 T_c)), P(C_m = c | ...) ~ QCID(M_m)^-beta_m,
   beta_m = m, lambda = 10, QCID floored at 1e-20 (Section 5 settings), target the uniform label
   distribution even when the global one is imbalanced (Section 5.2). Biased: plain data-size-weighted
   averaging of the selected clients (`biased = True`), no inverse-probability weights.
B5 HiCS-FL (Chen & Vikalo, NeurIPS 2024), Algorithm 1 and Section 3.4 / A.1: until every client has been
   seen, sample unseen clients uniformly; then cluster the candidates by Ward linkage on
   arccos(cos(db_u, db_k)) + lambda |H_u - H_k| with lambda = 10, H = entropy of softmax(db / T),
   T = 0.0025 (FMNIST setting), as many clusters as clients to select; pick a cluster with probability
   softmax(gamma_t mean H), gamma_t = 4 (1 - t / T_rounds), then a client in it by data size, until s distinct
   clients. db = output-layer bias update = the intercept update of each expert. Unweighted mean of the
   selected clients (line 17, `equal = True`).
B6 Sun et al. (ICLR 2025), Algorithm 1: each selected client counts its participations t_i, sets
   lambda_i = t_i / ((t+1) B) and scales its local step size by nu_i = 1 / (lambda_i N); the server takes
   the unweighted mean of the selected models. B is the per-round batch (M); selection is uniform here
   (the paper treats it as an external, possibly correlated process).
B7 MTGC (Fang et al., NeurIPS 2024), Algorithm 1: engine options `correction` (group-global y_j, already
   HiME's) plus `client_corr` (client-group z_i added to every local gradient, z_i += (x_i,H - x_j)/(H gamma)).
   Line 3 (z_i = group mean gradient - client gradient at the global model) is applied at a client's first
   participation in each global round, with the group mean taken over that round's participants; under
   full participation this is exactly MTGC.
B8 Zhagypar et al. (IEEE TMLCN 2025), Algorithm 1, eqs (14)-(15): every device associated with a UAV
   transmits (`Full`), and its update is divided by its known success probability (engine option
   avail_weight="oracle": the true availability alpha); UAVs fixed, nearest-UAV association.
B9 Khelf et al. (IEEE PIMRC 2023), Section IV: K-means UAV placement at fixed altitude 100 m (Table I),
   then greedy user selection by lowest (compute + upload delay) / data. The simulation has no delay model,
   so with equal per-client delay the rule picks the clients with the most data first (`DataTop`), followed
   by plain data-size-weighted FedAvg.
"""
import numpy as np

from .participation import inclusion_probs


class Delta:
    name = "delta"
    biased = equal = False

    def __init__(self, N, T, pb=None):
        self.z = np.ones(N)                                  # unnormalised sampling score per client

    def draw(self, mem, s, rng, t=None):
        p = self.z[mem] / self.z[mem].sum()
        d = rng.choice(len(mem), size=s, p=p)
        return d, 1.0 / (s * p[d])

    def update(self, ids, vecs, probs, lam=None):
        if len(ids) < 2:
            return
        V = np.stack(vecs)
        zeta = np.linalg.norm(V - V.mean(0), axis=1)
        if zeta.sum() <= 0:
            return
        mass = self.z[ids].sum()                             # eq (16): keep the unsampled clients' mass
        self.z[ids] = np.maximum(zeta / zeta.sum() * mass, 1e-12 * mass)


class KVib:
    name = "kvib"
    biased = equal = False

    def __init__(self, N, T, pb=None):
        self.w = np.zeros(N); self.T = T; self.G = None

    def draw(self, mem, s, rng, t=None):
        n = len(mem)
        theta = min(1.0, (n / (self.T * s)) ** (1 / 3))
        G2 = self.G ** 2 if self.G is not None else 0.0
        gamma = G2 * n / (s * theta) if G2 > 0 else 1.0     # before any feedback: uniform scores
        pi = inclusion_probs(np.sqrt(self.w[mem] + gamma), s, theta)
        S = np.flatnonzero(rng.random(n) < pi)
        return S, 1.0 / pi[S]

    def update(self, ids, vecs, probs, lam=None):
        lam = np.ones(len(vecs)) if lam is None else np.asarray(lam)
        fb = lam * np.array([np.linalg.norm(v) for v in vecs])     # pi_t(i) = ||lambda_i g_i||
        if self.G is None and len(fb):
            self.G = float(fb.mean())                        # Section 6: mean first-round feedback
        self.w[ids] += fb ** 2 / np.asarray(probs)


class Uniform:
    """Simple random sampling without replacement within the edge (FedAvg-style), HT weight n/s."""
    name = "uniform"
    biased = equal = False

    def __init__(self, N, T, pb=None):
        pass

    def draw(self, mem, s, rng, t=None):
        S = rng.choice(len(mem), size=s, replace=False)
        return S, np.full(s, len(mem) / s)

    def update(self, ids, vecs, probs, lam=None):
        pass


class FedCBS:
    name = "fedcbs"
    biased, equal = True, False

    def __init__(self, N, T, pb, lam=10.0, lb=1e-20):
        rows = pb["client_rows"]
        self.q = np.array([len(r) for r in rows], float)            # client data size q_n
        self.pos = np.array([pb["y"][r].mean() if len(r) else 0.0 for r in rows])  # alpha(n, 1)
        self.T = np.ones(N); self.k = 0; self.lam, self.lb = lam, lb

    def _qcid(self, qsum, psum):
        share = psum / np.maximum(qsum, 1e-300)                     # positive share of the grouped data
        return np.maximum((share - 0.5) ** 2 + ((1 - share) - 0.5) ** 2, self.lb)

    def draw(self, mem, s, rng, t=None):
        self.k += 1
        q, p = self.q[mem], self.q[mem] * self.pos[mem]
        left = np.ones(len(mem), bool); qs = ps = 0.0; S = []
        for m in range(1, s + 1):
            logit = -m * np.log(self._qcid(qs + q, ps + p))
            if m == 1:                                              # exploration bonus on the first pick
                bonus = self.lam * np.sqrt(3 * np.log(max(self.k, 2)) / (2 * self.T[mem]))
                w = np.exp(logit) + bonus                           # QCID >= 1e-20 keeps 1/QCID finite
            else:
                w = np.exp(logit - logit[left].max())
            w = np.where(left, w, 0.0)
            c = rng.choice(len(mem), p=w / w.sum())
            S.append(c); left[c] = False; qs += q[c]; ps += p[c]
        S = np.array(S, int)
        self.T[mem[S]] += 1
        return S, np.ones(s)                                        # weights set by the engine (biased)

    def update(self, ids, vecs, probs, lam=None):
        pass


class HiCS:
    name = "hicsfl"
    biased = equal = True

    def __init__(self, N, T, pb, lam=10.0, temp=0.0025, gamma0=4.0):
        dims = [e.dim for e in pb["experts"].values()]
        self.bias_at = np.cumsum([0] + dims[:-1])                   # intercept index of each expert block
        self.db = np.zeros((N, len(dims))); self.seen = np.zeros(N, bool)
        self.q = np.array([len(r) for r in pb["client_rows"]], float)
        self.Tr, self.lam, self.temp, self.g0 = T, lam, temp, gamma0

    def _entropy(self, db):
        z = np.concatenate([db, -db], 1) / self.temp                # binary output: logits (b, -b) per expert
        z = z - z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return -(p * np.log(np.maximum(p, 1e-300))).sum(1)

    def draw(self, mem, s, rng, t=None):
        new = np.flatnonzero(~self.seen[mem])
        if len(new):                                                # exploration rounds (lines 3-4)
            S = rng.choice(new, size=min(s, len(new)), replace=False)
            if len(S) < s:
                rest = np.setdiff1d(np.arange(len(mem)), S)
                S = np.concatenate([S, rng.choice(rest, size=s - len(S), replace=False)])
            return S, np.ones(s)
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        db, H = self.db[mem], self._entropy(self.db[mem])
        nrm = np.linalg.norm(db, axis=1)
        cos = (db @ db.T) / np.maximum(np.outer(nrm, nrm), 1e-300)
        D = np.arccos(np.clip(cos, -1, 1)) + self.lam * np.abs(H[:, None] - H[None])
        np.fill_diagonal(D, 0.0)
        g = fcluster(linkage(squareform((D + D.T) / 2, checks=False), "ward"), t=s, criterion="maxclust") \
            if len(mem) > 1 else np.ones(1, int)
        gamma = self.g0 * (1 - (t or 0) / self.Tr)
        left = np.ones(len(mem), bool); S = []
        while len(S) < s:
            cl = np.unique(g[left])
            hb = np.array([H[(g == c) & left].mean() for c in cl])
            pc = np.exp(gamma * (hb - hb.max())); pc /= pc.sum()
            c = cl[rng.choice(len(cl), p=pc)]
            idx = np.flatnonzero((g == c) & left)
            q = self.q[mem[idx]]                                    # data size; a cluster may hold none
            k = idx[rng.choice(len(idx), p=q / q.sum())] if q.sum() > 0 else idx[rng.choice(len(idx))]
            S.append(k); left[k] = False
        return np.array(S, int), np.ones(s)

    def update(self, ids, vecs, probs, lam=None):
        for i, v in zip(ids, vecs):
            self.db[i] = v[self.bias_at]; self.seen[i] = True


class CorrDebias:
    name = "corrdebias"
    biased = equal = True

    def __init__(self, N, T, pb, B=None):
        self.cnt = np.zeros(N); self.N = N; self.B = B; self.t = 0

    def draw(self, mem, s, rng, t=None):
        S = rng.choice(len(mem), size=s, replace=False)
        self.cnt[mem[S]] += 1                                       # line 5: t_i <- t_i + 1
        self.t = t or self.t
        return S, np.ones(s)

    def lr_scale(self, i):
        lam = self.cnt[i] / (max(self.t, 1) * self.B)               # lambda_i = t_i / ((t+1) B), t from 1
        return 1.0 / (lam * self.N)

    def update(self, ids, vecs, probs, lam=None):
        pass


class Full:
    """B8: every candidate participates; HT weight 1 (the engine gives it the whole edge as budget)."""
    name = "full"
    biased = equal = False
    full = True

    def __init__(self, N, T, pb=None):
        pass

    def draw(self, mem, s, rng, t=None):
        return np.arange(len(mem)), np.ones(len(mem))

    def update(self, ids, vecs, probs, lam=None):
        pass


class DataTop:
    """B9: the s candidates with the most data (lowest delay per sample at equal delay), plain FedAvg."""
    name = "datatop"
    biased, equal = True, False

    def __init__(self, N, T, pb):
        self.q = np.array([len(r) for r in pb["client_rows"]], float)

    def draw(self, mem, s, rng, t=None):
        return np.argsort(-self.q[mem], kind="stable")[:s], np.ones(s)

    def update(self, ids, vecs, probs, lam=None):
        pass


SAMPLERS = {"delta": Delta, "kvib": KVib, "uniform_b": Uniform, "fedcbs": FedCBS, "hicsfl": HiCS,
            "corrdebias": CorrDebias, "full": Full, "datatop": DataTop}


class FedAU:
    """Algorithm 2: per-client online average of (cutoff) participation intervals; omega_0 = 1."""

    def __init__(self, N, K=50):
        self.M = np.zeros(N); self.Sd = np.zeros(N); self.w = np.ones(N); self.K = K

    def step(self, part_prev):
        """Call once per round t >= 1 with the participation indicator of round t-1; returns omega_t."""
        self.Sd += 1
        done = part_prev.astype(bool) | (self.Sd == self.K)
        Sn = self.Sd[done]
        self.w[done] = np.where(self.M[done] == 0, Sn, (self.M[done] * self.w[done] + Sn) / (self.M[done] + 1))
        self.M[done] += 1; self.Sd[done] = 0
        return self.w
