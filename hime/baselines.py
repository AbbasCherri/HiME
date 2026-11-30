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
"""
import numpy as np

from .participation import inclusion_probs


class Delta:
    name = "delta"

    def __init__(self, N, T):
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

    def __init__(self, N, T):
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


SAMPLERS = {"delta": Delta, "kvib": KVib}
