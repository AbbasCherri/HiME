"""Every study arm runs end to end on the oracle world and returns its metrics."""
import numpy as np

from hime.arms import ARMS, run_arm


def test_every_arm_runs(small):
    w, pb, uav = small
    base = dict(T=6, M=10, C=None, kappa=(1, 1), seed=1004, eval_every=10)
    bad = {}
    for arm in ARMS:
        ev, out = run_arm(arm, pb, w, uav, base, len(pb["client_rows"]))
        if not np.isfinite(ev["auprc"]):
            bad[arm] = ev
        print(f"arm {arm}: AUPRC {ev['auprc']:.3f} ECE {ev['ece']:.3f} bytes {sum(out['bytes'].values()):.0f}")
    assert not bad, bad
