# Improvement study (HiME-3)

Started 1 Dec 2026 after the `freeze-v1.1` study found HiME-2 tied with the strongest baselines and 0.048 AUPRC
below a centralized model (exploratory reference, confirmation N = 100). This file fixes the plan and the
adoption rule **before** any diagnostic is run.

## Data rules
- Diagnostics use development and tuning seeds only (1000-1004, 2000-2004) and their validation rows.
- Test rows of seeds 3000-4019 are never read again. A fresh test runs on new seeds (5000-5019 confirmation,
  6000-6019 replication) only after a v2 preregistration and the `freeze-v2` tag.

## Diagnostic configurations (`scripts/diag.py`, N = 100, 10 seeds, at most 24)
| Config | What changes from HiME-2 as frozen (a01) |
|---|---|
| a01 | nothing (eta_l0 0.5, T 100, plain server averaging) |
| a02-a04 | local step size eta_l0 0.25, 0.1, 0.05 |
| a05-a08 | T 300 with eta_l0 0.5, 0.25, 0.1, 0.05 |
| a09-a10 | server momentum (beta 0.9, lr 1) at eta_l0 0.5 and 0.1 |
| a11-a12 | adaptive server step (Adam-style, lr 0.1, beta 0.9) at eta_l0 0.5 and 0.1 |
| b01-b02 | edge-level quasi-Newton step (running average of sampled clients' Hessians, damping 1e-3 x mean curvature, step (1 + t/10)^-1/2, trust region 5), at T 100 and T 30 |
| c05 | post-minus-pre-event embedding features (DINOv2-S, nendophoto2022) appended to the image block |
| c06 | flag-aware stacker (separate fusion weights for flagged and unflagged chips) |
| c07 | c05 + c06 |
| c01-c04 | centralized ceilings: current features, + change features, + flag-aware stacker, MLP image head |
| x01 | only if two or more federated changes qualify: all of them together |

## Adoption rule (fixed now)
A federated change is adopted if its mean validation AUPRC over the 10 seeds exceeds a01 by at least 0.01 and
the paired 95% t-interval of the per-seed difference lies above 0. Centralized ceilings are diagnostics and
cannot be adopted. If two or more qualify, x01 joins them and is adopted only if it meets the same rule;
otherwise the single change with the largest gain is adopted. If nothing qualifies, the decision is no-go:
no v2 study is run and the outcome is reported as such.

## Changes before the diagnostic run
- The first edge Newton form (damping 1e-6) moved further from the central optimum than plain averaging in the
  oracle-world test (distance 4.02 vs 1.89, `runs/logs/p13_tests.log`): each edge sees one or two sampled clients
  a round and, with rare positives, nearly flat curvature, so the undamped step hit the trust region every round.
  Levenberg-Marquardt damping 1/(eta_l tau) then removed the oscillation but also the Newton effect: with full
  participation and exact gradients it matched plain averaging (1.929 vs 1.920), because that damping swamps the
  small curvature of a rare-positive logistic loss. The final form keeps a running average of each edge's
  curvature, damps lightly and decays the step. All three forms were judged on the oracle-world test alone,
  before any validation row was used.

## Results (1 Dec 2026, WSL, `runs/diag/summary.json`, log `runs/logs/diag.log`)
Validation AUPRC, mean over the 10 seeds; gain is the paired difference from a01 with its 95% t-interval.

| Config | Kind | AUPRC | AUPRC (image expert) | Gain vs a01 | 95% CI | MB | Image-expert distance to central | Adopted |
|---|---|---|---|---|---|---|---|---|
| a01 HiME-2 (eta 0.5, T 100) | fed | 0.278 | 0.245 | - | - | 2.03 | 1.15 | - |
| a02 eta 0.25 | fed | 0.328 | 0.315 | +0.050 | 0.040 | 2.03 | 0.50 | **yes** |
| a03 eta 0.1 | fed | 0.369 | 0.362 | +0.091 | 0.111 | 2.03 | 0.87 | no (CI crosses 0) |
| a04 eta 0.05 | fed | 0.371 | 0.365 | +0.093 | 0.112 | 2.03 | 0.96 | no (CI crosses 0) |
| a05 T 300, eta 0.5 | fed | 0.316 | 0.296 | +0.038 | 0.112 | 6.12 | 1.21 | no |
| a06 T 300, eta 0.25 | fed | 0.353 | 0.343 | +0.075 | 0.086 | 6.12 | 0.36 | no |
| a07 T 300, eta 0.1 | fed | 0.368 | 0.360 | +0.090 | 0.108 | 6.12 | 0.70 | no |
| a08 T 300, eta 0.05 | fed | 0.372 | 0.366 | +0.094 | 0.109 | 6.12 | 0.86 | no |
| a09 momentum, eta 0.5 | fed | 0.189 | 0.179 | -0.089 | 0.068 | 2.03 | 10.35 | no |
| a10 momentum, eta 0.1 | fed | 0.314 | 0.305 | +0.037 | 0.114 | 2.03 | 0.29 | no |
| a11 adaptive, eta 0.5 | fed | 0.253 | 0.221 | -0.025 | 0.154 | 2.03 | 1.16 | no |
| a12 adaptive, eta 0.1 | fed | 0.286 | 0.270 | +0.009 | 0.023 | 2.03 | 0.63 | no |
| b01 edge quasi-Newton, T 100 | fed | 0.344 | 0.343 | +0.067 | 0.122 | 22.27 | 0.33 | no |
| b02 edge quasi-Newton, T 30 | fed | 0.309 | 0.299 | +0.031 | 0.050 | 6.57 | 0.33 | no |
| c05 change features | fed | 0.293 | 0.289 | +0.015 | 0.117 | 2.03 | 0.97 | no |
| c06 flag-aware stacker | fed | 0.275 | 0.245 | -0.003 | 0.004 | 2.03 | 1.15 | no |
| c07 c05 + c06 | fed | 0.290 | 0.289 | +0.012 | 0.118 | 2.03 | 0.97 | no |
| c01 central, current features | central | 0.366 | 0.361 | (+0.088) | - | - | - | ceiling |
| c02 central + change features | central | 0.357 | 0.352 | (+0.080) | - | - | - | ceiling |
| c03 central + flag-aware stacker | central | 0.364 | 0.361 | (+0.086) | - | - | - | ceiling |
| c04 central MLP image head | central | 0.313 | 0.303 | (+0.036) | - | - | - | ceiling |

What this shows:
- The frozen local step size (0.5) is too large: in some worlds HiME-2 diverges (seed 2004: 0.16 at eta 0.5, 0.68 at
  eta 0.05; seed 1004: 0.52 vs 0.68). Smaller steps bring the federated model to the centralized ceiling (0.37 vs 0.366).
- eta 0.1 and 0.05 have the largest mean gains but wider intervals, because eta 0.25 still fails in a few worlds where
  they succeed and vice versa; under the fixed rule only eta 0.25 qualifies.
- Server momentum and the adaptive server step do not help. The edge quasi-Newton step helps on average but costs
  3-11x the bytes and its interval crosses 0.
- Neither the change-detection features nor an MLP head raises even the centralized ceiling; the flag-aware stacker
  changes nothing. The image features are not the bottleneck; optimisation is.

## Decision: go
Adopted: a02 (eta_l0 0.25). Only one change qualifies, so x01 is not run. HiME-3 = HiME-2 with eta_l0 = 0.25.

## Removal of corrections (rule fixed before its check)
The v1 study found no benefit from the availability, coverage and group corrections (pooled exploratory ablations:
+0.006, -0.003, +0.004, each CI covering 0). Check z01 = a02 without all three (`use_alpha`, `use_chi`, `correction`
off) on the same 10 seeds: they are removed unless z01 is worse than a02 with a paired 95% CI below 0. UAV placement
is kept (it is HiME's design, not a correction). z01 is configuration 22 of the 24 allowed.


z01 result (`runs/logs/diag_z01.log`): 0.353 validation AUPRC, z01 - a02 = +0.025 +- 0.067, so z01 is not worse and
the three corrections are removed. 22 of the 24 allowed configurations were used.

## HiME-3 and the v2 study
- HiME-3 = HiME-2 with eta_l0 0.25 and `use_alpha`, `use_chi`, `correction` off (`hime/arms.py`).
- v2 preregistration: `docs/PREREGISTRATION_V2.md`. Every federated baseline gets the same step size 0.25; HiME-2
  keeps its frozen 0.5.
- The release has splits and client partitions only for the v1 seeds. `scripts/data_v2.sh` made them for the v2 seeds
  with the dataset's own tool into an overlay (`runs/data_v2`, 280 files, sha256 in `v2_lock.sha256`); the release is
  unchanged (100 split and 450 client files before and after, `runs/logs/data_v2.log`).
- All 15 test-runner steps pass at the v2 commit (`runs/test_logs/20261201-150747`); `freeze-v2` is set on it
  (`38c7d14`) on a clean tree.
