# Preregistration v2 (HiME-3)

Committed before the `freeze-v2` tag. After the tag, the method, its settings and the analysis code don't change.
Test rows are read only through the TestVault, which hands them out only for the v2 test seeds at the tagged
commit on a clean tree. The v1 test seeds (3000-4019) are retired and refused.

## Why v2
The v1 study (`freeze-v1.1`) found HiME-2 tied with the strongest baselines. Diagnostics on development and tuning
seeds only (docs/IMPROVE.md) found that HiME-2's local step size (0.5) makes training diverge in some worlds, and
that the availability, coverage and group corrections add nothing. HiME-3 is the one change that met the fixed
adoption rule (step size 0.25), with those corrections removed.

## Frozen inputs
- `configs/study_v2.json`: the v1 settings (image features, PCA size, lambda, 123 dB, UAV cap, M and backhaul
  fractions, T = 100, N = 50, 100, 200), the v2 seeds and arms, and `base_over` (step size 0.25 for every
  federated arm; the HiME-2 arm keeps its frozen 0.5).
- `configs/calibration.json`, `configs/tuned.json`, `configs/v0.json`: unchanged from v1.
- `hime/arms.py`: HiME-3 = HiME-2 with eta_l0 0.25, `use_alpha`, `use_chi` and `correction` off.
- `scripts/make_paper.py --grid runs/grid_v2 --out runs/paper_v2 --ref hime3`: every statistic and table.
- `scripts/study_all_v2.sh`: the one command that runs the grid and the paper.
- `scripts/data_v2.sh`: the v2 seeds' splits and client partitions, made by the dataset's own tool into an overlay
  (`runs/data_v2`) that links to the untouched release; their sha256 are locked in `runs/data_v2/v2_lock.sha256`
  and checked before the grid runs.

## Arms and seeds
- Arms: HiME-3; its ablations (uniform sampler, design v1 sampler, static UAVs, step 0.5, corrections back on);
  HiME-2 as frozen; baselines B1-B12; a centralized reference (pooled training rows, same stacker and test rows).
- Seeds: confirmation2 5000-5019 and replication2 6000-6019, at N = 50, 100 and 200 (20 arms x 3 N x 20 seeds per role).

## Hypotheses
- **H1:** HiME-3's test AUPRC is higher than HiME-2's.
- **H2:** For each baseline B1-B12, HiME-3's test AUPRC differs from it. The direction is reported, and HiME-3 is
  called better only where it is higher.
- **H3:** Each kept HiME-3 component helps: the uniform sampler, the design v1 sampler, static UAVs and step size 0.5
  each lower test AUPRC. Putting the corrections back does not raise it.
- **H4 (reported, no claim):** the gap between HiME-3 and the centralized reference.
- **H5 (reported, no claim):** AUPRC on flagged vs unflagged chips, for every arm.

## Analysis
- **Primary metric:** test AUPRC per (arm, N, seed).
- **Primary test for H1-H3 (pooled):** each arm minus HiME-3, paired over all 60 (N, seed) pairs of a role; t-based
  95% CI and paired t-test, with Holm correction across arms within the role (`pooled` table).
- **Per-cell tables:** mean and t-based 95% CI per (role, N), paired t-test and Wilcoxon signed-rank test against
  HiME-3, Holm across arms within each (role, N); ECE, bytes and rounds to target as secondary metrics.
- **Claim rule:** a hypothesis is supported only where the Holm-adjusted pooled test rejects in the stated direction
  on confirmation2 and the pooled effect has the same sign on replication2.

## Deviations from v1, and why
- Step size 0.25 for every federated arm except HiME-2, so HiME-3 gains nothing from a step size the baselines don't
  get. HiME-2 keeps 0.5 as the method frozen in v1.
- HiME's availability, coverage and group corrections are removed (no benefit in v1 or in the diagnostics).
- The v1 test seeds are retired; v2 uses fresh seeds and a pooled primary test (the per-cell tests were underpowered
  in v1).
- The centralized reference is a preregistered arm, not an exploratory add-on.
