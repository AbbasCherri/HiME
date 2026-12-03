"""Every arm of the studies: HiME-2, HiME-3 (v2), their ablations, baselines B1-B12 and a centralized reference.

Baselines run inside the same hierarchy as HiME-2 with static k-means UAVs (none of them moves UAVs),
without HiME's availability correction unless the method has its own (B3 FedAU, B8 known success
probability), and without the group-global correction except MTGC (B7), which is that correction.
"""
from .engine import Config, central, evaluate, run
from .multimodal import fedloge_realign, joint_problem

B = dict(placement="static", use_alpha=False, correction=False)
# HiME-3 (docs/IMPROVE.md): HiME-2 with local step 0.25 and without the availability, coverage and group corrections
H3 = dict(eta_l0=0.25, use_alpha=False, use_chi=False, correction=False)
ARMS = {
    "hime2": dict(eta_l0=0.5),                                   # the frozen HiME-2 step, explicit for v2
    "hime3": H3,
    "hime3_uniform": H3 | dict(sampler="uniform"),
    "hime3_v1": H3 | dict(sampler="v1"),
    "hime3_static": H3 | dict(placement="static"),
    "hime3_eta05": H3 | dict(eta_l0=0.5),
    "hime3_corr": H3 | dict(use_alpha=True, use_chi=True, correction=True),
    "hime3_lap": H3 | dict(label_aware=1.0),                    # Option B: label-aware UAV placement (G5)
    "central": {},                                               # centralized reference (not federated)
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
    base = dict(base); ov = base.pop("arm_over", {}).get(arm, {})
    kw = {**base, **ARMS[arm], **ov}
    if arm in JOINT:
        kw["kappa"] = (1,)
    if arm == "B8_uavunbiased":                              # every associated device transmits
        kw["M"] = kw["C"] = N
    return Config(**kw)


def run_arm(arm, pb, w, uav0, base, N):
    if arm == "central":                                         # pooled training rows, same stacker and test rows
        th = central(pb)
        return evaluate(pb, th), dict(theta=th, history=[], bytes=dict(access_down=0, access_up=0, backhaul=0), Tp=0)
    prob = problem(arm, pb, w)
    out = run(prob, config(arm, base, N), uav0, theta_star=central(prob))   # distance curves for figures
    th = dict(out["theta"])
    if arm == "B12_fedloge":
        th["J"] = fedloge_realign(th["J"])
    return evaluate(prob, th), out
