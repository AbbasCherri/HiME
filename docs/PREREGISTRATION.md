# Preregistration

This file is committed before the `freeze-v1` tag. After the tag, the method, its settings and the analysis code don't change. Test rows are read only through the TestVault, which hands them out only at the tagged commit on a clean tree.

## Frozen inputs
The values live in committed files, not in this text:
- `configs/study.json`: image features (encoder, pooling, flips and rotations, context), PCA size, λ, 123 dB path-loss limit, UAV cap, M and backhaul fractions, T, the N values and every seed list.
- `configs/calibration.json`: K, M and C per N, from `scripts/calibrate.py` on the tuning seeds.
- `configs/tuned.json`: HiME-2's step size, local steps and mixing, from the 12 trials of `scripts/tune.py` on the tuning seeds.
- `hime/arms.py`: every arm (HiME-2, its six ablations, baselines B1–B12) and how each runs.
- `scripts/make_paper.py`: every statistic and table.

## Hypotheses
- **H1:** HiME-2's test AUPRC is higher than each baseline's (B1–B12) at every N, on the confirmation seeds 3000–3019.
- **H2:** Each HiME-2 component helps. Removing HiME's sampler (uniform or design v1), UAV placement (static), group correction, availability correction or coverage correction lowers test AUPRC.
- **H3:** HiME-2 reaches its AUPRC with no more total bytes than the baselines run at the same per-round budget M. B8 sends every associated device, so it's reported but not budget-matched.
- **H4:** The image expert is weaker on chips the imagery audit flags than on unflagged ones. This is reported for every arm.
- **Replication:** H1–H3 are re-tested unchanged on the replication seeds 4000–4019.

## Analysis
- **Primary metric:** test AUPRC per (arm, N, seed). Secondary metrics: ECE, total bytes, AUPRC on flagged and unflagged rows, and distance to the central optimum by round.
- **Estimates:** mean over seeds with a t-based 95% confidence interval.
- **Tests:** each arm against HiME-2 on the same seeds, with a paired t-test (primary) and a Wilcoxon signed-rank test (robustness check). Holm correction across arms within each (role, N), at α = 0.05.
- **Claims:** a hypothesis counts as supported only where the Holm-adjusted paired t-test rejects in the stated direction on confirmation and the effect has the same sign on replication.
- **Sensitivity:** on confirmation seeds at N = 100, varying one setting at a time:
  - path-loss limit 117 and 126 dB;
  - UAV cap 20 and 60;
  - availability scaled by 0.6;
  - backhaul budget fraction 0.1 and 1.0.
  These are reported, not tested for claims.

## Deviations already made (justified in docs/STATUS.md)
- Path-loss limit 123 dB instead of 117 dB.
- V0 grids extended (PCA 16 and 32; λ 0.1 and 1).
- Paired standard error in the V0 one-standard-error rule.
- Flagged chips kept, with a 0/1 feature in the image expert.
- Baselines adapted to the hierarchy as stated in `hime/baselines.py`, `hime/multimodal.py` and `hime/arms.py`.

## Deviations after the freeze
- `freeze-v1.1` fixes non-finite results in baseline code paths (B4, B5, B6, B9 in a few worlds) and adds two
  exploratory outputs (rounds to target, a placement map). Hypotheses, arms, seeds, settings and the
  preregistered statistics are unchanged. Details and evidence: docs/STATUS.md.
