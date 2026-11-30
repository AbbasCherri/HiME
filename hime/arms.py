"""Every arm of the study: HiME-2, its ablations and baselines B1-B12, as engine overrides.

Baselines run inside the same hierarchy as HiME-2 with static k-means UAVs (none of them moves UAVs),
without HiME's availability correction unless the method has its own (B3 FedAU, B8 known success
probability), and without the group-global correction except MTGC (B7), which is that correction.
"""
from .engine import Config, central, evaluate, run
from .multimodal import fedloge_realign, joint_problem

B = dict(placement="static", use_alpha=False, correction=False)
ARMS = {
    "hime2": {},
    "hime2_uniform": dict(sampler="uniform"),
    "hime2_v1": dict(sampler="v1"),
    "hime2_static": dict(placement="static"),
    "hime2_nocorr": dict(correction=False),
    "hime2_noalpha": dict(use_alpha=False),
    "hime2_nochi": dict(use_chi=False),
    "B1_delta": B | dict(sampler="delta"),
    "B2_kvib": B | dict(sampler="kvib"),
    "B3_fedau": B | dict(sampler="uniform_b", avail_weight="fedau"),
    "B4_fedcbs": B | dict(sampler="fedcbs"),
    "B5_hicsfl": B | dict(sampler="hicsfl"),
    "B6_corrdebias": B | dict(sampler="corrdebias"),
    "B7_mtgc": B | dict(sampler="uniform_b", correction=True, client_corr=True, use_chi=False),
    "B8_uavunbiased": B | dict(sampler="full", avail_weight="oracle"),
    "B9_khelf": B | dict(sampler="datatop", altitude=100.0),
    "B10_fedmultimodal": B | dict(sampler="uniform_b"),
    "B11_pmcmfl": B | dict(sampler="uniform_b"),
    "B12_fedloge": B | dict(sampler="uniform_b"),
}
JOINT = {"B10_fedmultimodal", "B11_pmcmfl", "B12_fedloge"}


def problem(arm, pb, w):
    if arm not in JOINT:
        return pb
    miss = (w["flag"] > 0) if arm == "B11_pmcmfl" and w.get("flag") is not None else None
    return joint_problem(pb, missing_I=miss)


def config(arm, base, N):
    kw = {**base, **ARMS[arm]}
    if arm in JOINT:
        kw["kappa"] = (1,)
    if arm == "B8_uavunbiased":                              # every associated device transmits
        kw["M"] = kw["C"] = N
    return Config(**kw)


def run_arm(arm, pb, w, uav0, base, N):
    prob = problem(arm, pb, w)
    out = run(prob, config(arm, base, N), uav0, theta_star=central(prob))   # distance curves for figures
    th = dict(out["theta"])
    if arm == "B12_fedloge":
        th["J"] = fedloge_realign(th["J"])
    return evaluate(prob, th), out
