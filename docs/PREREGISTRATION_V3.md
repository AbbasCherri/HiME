# Preregistration v3 (frozen at tag `freeze-v3`)

Written 3 Dec 2026 before any v3 test seed was read. After the tag, hypotheses, pass rules, the arm list, the
regimes and the framing rule are fixed; a change is logged as a deviation in `docs/STATUS.md`, never decided after
seeing test results. The analysis is `scripts/analyze_v3.py` (run as written); the design lists are
`configs/v3_design.json`; per-arm settings are `configs/tuned_v3.json` (also inside `configs/study_v3.json`).

## 1. Why v3
v2 left HiME-3 tied with B1, B2, B5, B8; its gain over HiME-2 was a step-size fix; baselines shared one step size;
the pooled test treated the N worlds of a seed as independent. v3 gives every arm its own tuned setting, compares at
equal bytes, makes the seed the unit of replication, adds robustness axes and a UAV energy model, and states in
advance what would count as a method contribution.

## 2. Data and seeds
Development 1000-1004 and tuning 2000-2004 (validation rows only) are used for tuning, diagnostics and regime
selection. Test seeds: confirmation3 = 7000-7019, replication3 = 8000-8019, read only through the TestVault at
`freeze-v3` on a clean tree. v1 and v2 test seeds (3000-4019, 5000-6019) are retired. Their splits and client
partitions are an overlay (`scripts/data_v3.sh`, `runs/data_v3`, locked by `v3_lock.sha256`); the release is untouched.
The release has no distance-to-fault or site-amplification column (`G` is a string), so no seismic-feature extension
is built; the seismic expert keeps its six ground-motion features.

## 3. Arms and tuned settings
Federated arms: HiME-3 and B1-B11 (B12 is merged into B10: its AUPRC is identical in every world); HiME-3 variants
`hime3_lap` (Option B: label-aware UAV placement, weight a_i (1 + lift_i), one 8-byte positive count per client),
`hime3_uniform`, `hime3_static`, `hime3_v1`; and `central`. Tuning (G2): one grid for every federated arm, local step
size {0.5, 0.25, 0.1, 0.05} x local steps {1, 2, 5}, N = 100, tuning seeds, validation AUPRC, each arm keeps its own
best (log `runs/logs/tune_v3.log`; grid ran 720 runs, 0 non-finite):

| Arm | step | steps | val AUPRC |
|---|---|---|---|
| HiME-3 (variants inherit) | 0.1 | 1 | 0.3735 |
| B1 DELTA | 0.1 | 1 | 0.3652 |
| B2 K-Vib | 0.25 | 2 | 0.3674 |
| B3 FedAU | 0.1 | 2 | 0.3679 |
| B4 Fed-CBS | 0.05 | 2 | 0.3631 |
| B5 HiCS-FL | 0.05 | 1 | 0.3671 |
| B6 Sun et al. | 0.05 | 1 | 0.3319 |
| B7 MTGC | 0.25 | 5 | 0.3540 |
| B8 Zhagypar et al. | 0.05 | 5 | 0.3689 |
| B9 Khelf et al. | 0.25 | 2 | 0.3503 |
| B10 FedMultimodal | 0.1 | 1 | 0.3660 |
| B11 PmcmFL | 0.1 | 1 | 0.2746 |

**Best tuned baseline: B3 FedAU** (highest validation AUPRC among budget-matched baselines; B8 lets every associated
device transmit and is not budget-matched, as in v1 and v2, so it cannot be the matched-bytes comparator).
The 12-setting grid is part of the study, not a diagnostic; the 30-configuration cap applies to the diagnostics of the
regime and imagery choices (18 used, below).

## 4. Equal bytes and efficiency (G2, G9)
`byte_budget` stops a run after the first round at which its total bytes reach the budget (overshoot at most one
round, T up to 400). Equal-bytes comparisons: every arm stopped at HiME-3's bytes in the same world (primary) and at
B3's bytes (secondary). Each run also stores per-round AUPRC against cumulative bytes (every 5 rounds; AUPRC-bytes
Pareto curves), UAV energy in joules and campaign minutes (`docs/ENERGY.md`: Zeng et al. 2019 propulsion model plus
assumed radio parameters). AUPRC per MB, per kJ and per minute are reported descriptively. Rounds to target is the
first round reaching 95% of the centralized AUPRC (never = T).

## 5. Robustness axes (G3), confirmation3, N = 100 (the seven v1 axes also at N = 200)
v1: path-loss limit 117 and 126 dB, kmax 20 and 60, availability x0.6, backhaul fraction 0.1 and 1.0. New: client
dropout 0.2 and 0.4 (a selected client's update is lost), stragglers 0.3 (a selected client completes 40% of its local
steps), UAV count x0.5 and x2, channel environment urban (Al-Hourani) against suburban. Reported as HiME-3 minus B3
per axis, Holm across axes.

## 6. Regimes (G5) and imagery conditions (G6), chosen from development and tuning seeds
Theory: importance sampling pays when gradient norms are heterogeneous and few clients can be sampled: sparse
positives (a few clients carry the signal), a tight per-round budget (sampling matters when M << N), intermittent
availability. Diagnostics (N = 100, 10 seeds, validation rows, `runs/logs/diag_v3.log`, 18 configurations; gain of
importance sampling = hime3 - hime3_uniform): default +0.016 +- 0.024; sparse positives (25% of training positives kept)
+0.060 +- 0.118; tight budget (M x 0.4) -0.008 +- 0.016; intermittent availability (alpha x 0.3) -0.000 +- 0.004.
Chosen regimes: **sparse positives (`pos_keep=0.25`)** and **tight budget (`m_mult=0.4`)** (the latter because label-aware
placement was nominally positive there, +0.005; intermittent availability was dropped). Imagery diagnostics: fusion minus
image expert +0.008 (default), +0.026 +- 0.011 (50% of embeddings missing), +0.010 (noise of 1 sd). Conditions:
**`img_missing=0.5`** and **`img_noise=1.0`**.

## 7. Hypotheses and analysis (seed-level, per role, Holm within family; bootstrap 95% CI, d_z, world win rate)
- **P1** HiME-3 against each of B1-B11 at the default budget (T = 100), default setting, Holm over 11.
- **P2 (G5)** candidates {hime3, hime3_lap} against B3 at matched bytes (B3 stopped at HiME-3's bytes) in the default
  setting and each regime; Holm across the (regime, candidate) cells within a role.
  **G5 passes iff at least one (regime, candidate) cell is a seed-level win (delta > 0, Holm p < 0.05) in both
  confirmation3 and replication3.** B3 at its own bytes (candidates stopped at B3's bytes) is reported as P2b.
- **P3 (G6)** fusion minus image expert (AUPRC minus AUPRC of the image expert alone, HiME-3 runs) in the default
  setting, `img_missing`, `img_noise`, Holm across conditions. **G6 passes iff the mean gain is >= 0.02 and
  Holm-significant (p < 0.05) in both roles in at least one preregistered condition; otherwise the multimodal claim is
  dropped.**
- **P4 (G3)** HiME-3 against B3 under each robustness axis (descriptive, Holm across axes).
- **P5 (G10)** HiME-3 against its uniform sampler, static UAVs and design-v1 sampler, Holm over 3.
- **P6 (G9)** efficiency per byte, joule and minute (descriptive).
The v2-style pooled test over (N, seed) is not used for any claim.

## 8. Framing rule
G5 passes -> method paper. G5 fails -> benchmark paper with the null reported (HiME-3 and `hime3_lap` as
reference methods, the byte-matched, tuned and robustness comparison as the contribution). Recorded in
`docs/STATUS.md` straight from `runs/analysis_v3/framing.txt`, without reinterpretation. Gate D is never self-awarded.

## 9. Compute check
Tuning grid: mean 1.6 s per run at N = 100 (max 9.2 s, 720 runs). The full v3 grid is about 18,000 runs plus about
1,000 world loads, well under two days on the WSL machine, so none of the preregistered trims (N = 200 sensitivity axes,
channel sweep, stragglers) is applied. N = 200 worlds run with one worker (memory).

## 10. Deviations and discipline
Test rows of seeds 3000-4019 and 5000-6019 are never read again (TestVault refuses them). No v3 test row is read
before the tag. Non-finite runs are retired and rerun; `scripts/verify_v3.py` must show every manifest at 100% with no
errors and every run at the `freeze-v3` commit with an empty diff.
