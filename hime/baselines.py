"""Client-sampling baselines (Phase 8) as drop-in within-edge samplers for the hierarchical engine.

Each sampler sees only what its paper allows: the candidates of one edge in one round, the budget s, and
feedback from clients it sampled before (no current-round probe). `draw` returns (local indices into the
candidate list, HT weight per draw); `update` receives, for every distinct sampled client, its weighted
local update vector (all experts concatenated) and the probability it was drawn with.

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
"""
import numpy as np

from .participation import inclusion_probs


class Delta:
    name = "delta"
    biased = False

    def __init__(self, N, T, pb=None):
        self.z = np.ones(N)                                  # unnormalised sampling score per client

    def draw(self, mem, s, rng):
        p = self.z[mem] / self.z[mem].sum()
        d = rng.choice(len(mem), size=s, p=p)
        return d, 1.0 / (s * p[d])

    def update(self, ids, vecs, probs):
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
    biased = False

    def __init__(self, N, T, pb=None):
        self.w = np.zeros(N); self.T = T; self.G = None

    def draw(self, mem, s, rng):
        n = len(mem)
        theta = min(1.0, (n / (self.T * s)) ** (1 / 3))
        G2 = self.G ** 2 if self.G is not None else 0.0
        gamma = G2 * n / (s * theta) if G2 > 0 else 1.0     # before any feedback: uniform scores
        pi = inclusion_probs(np.sqrt(self.w[mem] + gamma), s, theta)
        S = np.flatnonzero(rng.random(n) < pi)
        return S, 1.0 / pi[S]

    def update(self, ids, vecs, probs):
        fb = np.array([np.linalg.norm(v) for v in vecs])
        if self.G is None and len(fb):
            self.G = float(fb.mean())                        # Section 6: mean first-round feedback
        self.w[ids] += fb ** 2 / np.asarray(probs)


class Uniform:
    """Simple random sampling without replacement within the edge (FedAvg-style), HT weight n/s."""
    name = "uniform"
    biased = False

    def __init__(self, N, T, pb=None):
        pass

    def draw(self, mem, s, rng):
        S = rng.choice(len(mem), size=s, replace=False)
        return S, np.full(s, len(mem) / s)

    def update(self, ids, vecs, probs):
        pass


class FedCBS:
    name = "fedcbs"
    biased = True

    def __init__(self, N, T, pb, lam=10.0, lb=1e-20):
        rows = pb["client_rows"]
        self.q = np.array([len(r) for r in rows], float)            # client data size q_n
        self.pos = np.array([pb["y"][r].mean() if len(r) else 0.0 for r in rows])  # alpha(n, 1)
        self.T = np.ones(N); self.k = 0; self.lam, self.lb = lam, lb

    def _qcid(self, qsum, psum):
        share = psum / np.maximum(qsum, 1e-300)                     # positive share of the grouped data
        return np.maximum((share - 0.5) ** 2 + ((1 - share) - 0.5) ** 2, self.lb)

    def draw(self, mem, s, rng):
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

    def update(self, ids, vecs, probs):
        pass


SAMPLERS = {"delta": Delta, "kvib": KVib, "uniform_b": Uniform, "fedcbs": FedCBS}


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
