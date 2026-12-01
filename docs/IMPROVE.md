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

## Results
Pending the WSL run.
