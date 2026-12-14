# HiME-2 implementation status (plan v2, 20 Nov 2026)

Written on a dev machine; executed on the WSL machine. Every test layer, the smoke run, the real-data sanity
run and the real-data theory checks pass there at `freeze-v1.1` (1 Dec 2026, runner log
`runs/test_logs/20261201-132508`). The full post-freeze grid is complete (results below).

## Run on the execution machine
```
bash scripts/setup_wsl.sh      # once: apt packages, uv, clone, Python 3.12, deps
bash scripts/run_tests.sh      # all test layers + smoke; logs in runs/test_logs/
```
Set `HIME_DATA=/path/to/release` to enable the real-data tests.

## Gates
| Gate | Status | Note |
|---|---|---|
| A engineering | Passed | All 14 runner steps pass on WSL at `freeze-v1.1`, real-data layer included (`runs/test_logs/20261201-132508/summary.txt`) |
| B fidelity | Passed | Applicable checks pass, non-applicable ones stated (GOAL.md section 5). Oracle-world tests for Props 1, 2, 3', 4', 9, 10, 11, Lemma 1', 7', 8, 9', Theorem 1, Theorem 2 (uncapped) pass; on real data `scripts/theory_real.py` passes 24 of 24 applicable checks, 4 stated not applicable (`runs/theory_real.json`) |
| C reproduction | Passed | B1-B12 implemented from docs/papers, each with a passing defining-property test and a reproduced published result (`docs/BASELINES.md`); all run on the same worlds, budgets, bytes and CRN as HiME-2; every manifest 100% |
| D independent | Not attempted | Reviewer package ready (`docs/REVIEWER.md`); passes only when someone else reproduces the main table. Never self-awarded |

## Phases
| Phase | Status |
|---|---|
| 0 Scaffold, RNG, provenance | Written. Claim/ambiguity/source ledgers folded into this file |
| 1 Data layer, imagery audit | Contracts Passed on WSL. Imagery audit and its validation check run (26-30 Nov 2026); flagged chips kept with a feature |
| 2 Oracle world | Written (`hime/oracle.py`) |
| 3 Features, experts | Written |
| 4 Fusion | Written. D7 missing-chip offset not attempted |
| 5 Placement | Written, incl. exact MILP and H6 ratio dump to `runs/` |
| 6 Participation | Written. O5 capped-case evidence printed by test |
| 7 Engine, hierarchy, bytes | Written. Smoke script in `scripts/smoke.py` |
| 8 Baselines B1-B12 | Done. Implemented from docs/papers; property and published-result tests pass on WSL (`docs/BASELINES.md`) |
| 9 V0 grid, calibration, tuning, freeze | Done. V0 by the paired-SE rule (`configs/v0.json`), K/M/C at 123 dB, 12 tuning trials, preregistration committed, `freeze-v1` set on a clean tree; `freeze-v1.1` adds the logged non-finite fix |
| 10 Orchestration | Done. Resumable, provenance per run, manifests count only finite runs over the full grid |
| 11 Confirmation, replication, sensitivity | Done. 4,940 runs; every manifest 100%, 0 errors, 0 non-finite (1 Dec 2026) |
| 12 Release | Done. `scripts/make_paper.py` regenerated every table and figure from the saved runs; `docs/REVIEWER.md` for Gate D |

## Assumptions made where the plan or design v1 was not available (AMBIGUITY_LOG)
1. Design v1 Proposition 7 is not in hand. `schedule.kappas` minimises sum drift_m kappa_m^p subject to
   per-round backhaul sum 2 K P_m / kappa_m <= B_bh, then rounds up. Replace with the real form.
2. Design v1 section 9 step 1 (client-to-edge assignment) is not in hand. Clients go to the nearest covering UAV;
   capacity is enforced only through s_j <= C_j.
3. Al-Hourani suburban/urban constants are the commonly quoted ones; check against the full text.
4. Proposition 10 (kappa = 1 equals flat FL with correction) holds only when the edge projection is inactive.
   With the beta >= 0 projection on E_S, the average of projected edge models differs from the correction-free
   run. The test uses unconstrained experts; the plan should state this scope.
5. Byte model: fp32 payloads; probes 4 B per expert per available client; one model broadcast per active edge per
   round; backhaul per sync = up + down (+ correction down) per active UAV edge. Direct edge 0 is terrestrial
   and not counted on UAV backhaul. Check against design v1 Proposition 6.
6. Predicted importance for placement is the last probed a_i (staleness rule of design v1 section 10 not in hand).
7. E_S spline columns are standardised with exact federated statistics. Monotonicity is unchanged
   (positive rescaling); the ridge now acts on rescaled coefficients.
8. MMI_shape is undefined in every source the release checked, so E_S uses six features, all monotone.
9. Imagery audit compares against every dated 2024 layer (latest wins), not only the 17 Jan layers.
10. Initial UAV positions are k-means centroids of non-direct client medoids.
11. The oracle's seismic features are Gaussian, not ShakeMap values; monotone constraints apply to blocks 0-5.

## Evidence from the first WSL run (24 Nov 2026, oracle world only)
| Check | Result |
|---|---|
| Theorem 2 when units are capped (O5) | 157 capped instances, dominance never violated |
| Greedy / exact optimum (H6, 200 instances) | min 0.73, mean 0.97; bound 0.5 holds |
| Stacker w_SI with assumption (a) violated | 0.64 (0 expected when (a) holds) |
| Drift correction at kappa = 4 (H10) | distance 2.919 vs 2.935 without: small here |
| Controlled convergence | Objective gap closed: E_S 96.5%, E_I 99.95% in 80 rounds; distance falls every evaluation |
| Seismic column standardisation | E_S start distance 9.61 to 1.24; gap ratio 0.23 to 0.035 |

## First real-data run (24 Nov 2026, seed 1000, N = 100, validation fold)
| Check | Result |
|---|---|
| Contracts | Counts, has_pre = 0, buffer, folds, embeddings, 63/100 single-class clients reproduced; all post chips `ok`; no non-positive intensities |
| Val AUPRC (prevalence 0.027) | HiME-2 0.267; central ensemble 0.285; central E_I 0.292; central E_S 0.048 |
| Placement | r = 1,397 m; K hit the cap of 30 with 38% coverage, so the 70% rule cannot be met at L_max 120 dB |
| Embedding throughput (A4500) | DINOv2 ViT-S 1,272 img/s; ViT-B 228 img/s; DINOv3 blocked by gated weights |
| Imagery audit | Blocked: dated 2024 and 2022 chips absent on WSL |

## V0 selection, final (30 Nov 2026, seeds 1000-1004, paired-SE rule, extended grids, image flag feature)
Committed as `configs/v0.json`; each seed uses the pick made without its test fold.

| Test fold | Chosen cell | r | lambda | val AUPRC |
|---|---|---|---|---|
| 0 | dinov3_vitb16 cls+mean d8 chip | 32 | 0.01 | 0.266 |
| 1 | dinov3_vitb16 cls+mean d8 chip | 32 | 0.01 | 0.433 |
| 2 | dinov3_vitb16 cls+mean d8 chip | 32 | 0.1 | 0.441 |
| 3 | dinov3_vitb16 cls+mean d8 chip | 128 | 0.1 | 0.400 |
| 4 | dinov3_vitb16 cls+mean d8 chip + context | 64 | 0.1 | 0.291 |

- With the paired SE the picks no longer sit at the smallest r; best mean over all folds is r = 128 (0.366).
- lambda 0.1 now wins in three folds; lambda 1 never does, so the extended lambda grid brackets the optimum.

## Imagery audit (26 Nov 2026)
43,551 buildings and 171 blocks flagged: their seamlessphoto chip is closer to nendophoto2022 than to their latest dated 2024 chip. Not yet acted on; `world(exclude_blocks=...)` exists for excluding them.

## UAV coverage sweep (26 Nov 2026, N = 100, seeds 1000-1004, validation fold)
Coverage is that of the initial k-means placement. Gap = HiME-2 minus central AUPRC.

| Path loss (dB) | UAV cap | Mean K | Mean coverage | HiME-2 AUPRC | Mean gap | Worst gap |
|---|---|---|---|---|---|---|
| 117 | 30 | 30 | 0.44 | 0.267 | -0.018 | -0.034 |
| 117 | 40 | 37 | 0.52 | 0.257 | -0.028 | -0.120 |
| 117 | 60 | 38 | 0.53 | 0.258 | -0.027 | -0.120 |
| 120 | 30 | 30 | 0.49 | 0.270 | -0.014 | -0.050 |
| 120 | 60 | 32 | 0.51 | 0.291 | +0.006 | -0.019 |
| 123 | 30 | 23 | 0.47 | 0.294 | +0.010 | -0.017 |
| 126 | 30 | 19 | 0.52 | 0.290 | +0.006 | -0.010 |

- No setting reaches 70% coverage at the initial placement.
- From 120 dB with 60 UAVs upwards, HiME-2 matches central within seed noise, with fewer UAVs as the path-loss limit rises. Five seeds cannot separate those settings.

## Deviations from the plan (decided 26 Nov 2026)
- Path-loss limit 123 dB instead of 117 dB (120 dB minus 3 dB margin), chosen from the coverage sweep above.
- V0 grids extended: PCA r adds 16 and 32; lambda adds 0.1 and 1, because r = 64 and lambda = 0.01 sat at the grid edges.
- V0 1-SE rule uses a paired SE (per-seed differences from the best cell) instead of the across-seed SE, which mostly measured fold difficulty.
- Chips the imagery audit flags (pre-event-looking) are kept; a 0/1 flag is added as a feature of the image expert and results will be reported split by flag.

## Fix: clients without training rows (30 Nov 2026)
Some clients hold labelled rows only in calibration. Their gradient was 0/0 = NaN, which could reach the
HiME-2 probe and sampling. `LinearExpert` now gives such clients the ridge term only. Engine numbers recorded
before this fix (first real-data run, UAV sweep, first tuning pass) are superseded by reruns; V0 selection
used pooled central fits and is unaffected.

## Calibration and tuning (30 Nov 2026)
- K/M/C per N (median over tuning seeds, 123 dB): N=50 K=22 M=9 C=1; N=100 K=26 M=17 C=1; N=200 K=28 M=34 C=2
  (`configs/calibration.json`).
- 12 tuning trials (`configs/tuned.json`): best eta_l0 = 0.5, tau = 5, eps = 0.05 at val AUPRC 0.334. eta_l0 = 0.5 is
  the smallest value tried; the trial spread (0.14-0.33) shows HiME-2 is sensitive to the local step size.
- The UAV path-loss choice is re-examined by the preregistered sensitivity runs (117 and 126 dB) rather than by
  re-running the superseded sweep.

## Deviation after the freeze: non-finite baseline runs (30 Nov 2026, tag `freeze-v1.1`)
The first pass of the post-freeze grid at `freeze-v1` found two problems, both in baseline code paths:
- **Silent NaN.** A client with labelled rows only in calibration has data weight 0. The equal-weight samplers
  (B5 HiCS-FL, B6 Sun et al.) divided the edge weight by it and multiplied back, 0 x inf = NaN; the data-weighted
  ones (B4 Fed-CBS, B9 Khelf) did the same when every selected client of an edge had weight 0. The run then
  wrote an AUPRC computed from NaN scores. 29 of 4,347 saved runs (B4, B6, B9 in confirmation 100/3018 and every
  sensitivity grid there, 200/3001, 200/3002, 200/3004, replication 200/4002) carried NaN in their round history;
  with the N = 200 worlds filled in, 76 runs in all were non-finite or crashed, all in these baseline arms.
- **Crash.** In the same worlds HiCS-FL picked a cluster holding only such clients and drew with
  probabilities 0/0 (`ValueError: Probabilities contain NaN`).

Fix (`hime/engine.py`, `hime/baselines.py`): a zero-weight client keeps its 1/|S| share under an equal-weight
rule and gets none under a data-weighted rule; HiCS-FL draws uniformly inside a zero-mass cluster. Both branches
run only where the old code produced NaN or crashed; every other operation, and its order, is unchanged, so
every finite run is bit-identical: re-running confirmation N = 50 seed 3000 at `freeze-v1.1` for HiME-2, B3, B4,
B5, B6 and B9 reproduced the `freeze-v1` metrics and round histories exactly (`runs/logs/identity_v11.log`).
The orchestrator now counts a run only if its metrics and round history are finite, renames non-finite runs to
`*.superseded` (kept for audit) and resolved error files to `*.error.resolved.txt`, and reruns them.
HiME-2 and its ablations never hit this path (no NaN in any of their runs); the method, settings and
preregistered analysis are unchanged. `freeze-v1` stays where it was; `freeze-v1.1` adds only this fix, the
items below, and the TestVault accepting either tag.

Also added after the freeze, exploratory and not used for claims:
- `rounds_to_target` in the main table: first evaluated round at which an arm's summed distance to the central
  optimum reaches HiME-2's final distance in the same world (censored runs excluded from the mean,
  `target_reached` gives the share). Not defined for the joint-model arms B10-B12.
- A UAV placement and coverage map (`placement_N100_seed1000.png`, development world, validation rows only).
- `scripts/theory_real.py`: the Gate B checks that apply to real data (log in the test runner).

## Out of memory at N = 200 (30 Nov 2026)
With 4 workers the N = 200 worlds exceeded the 20 GB WSL memory (kernel log: python killed at 13.2 GB resident),
which broke the process pool: only 6 confirmation and 7 replication N = 200 worlds were written, the rest left
no file. The orchestrator now reports this through the manifest; N = 200 is run with one worker
(`--Ns 200 --workers 1`, logs in `runs/logs/`).

## Results at freeze-v1.1 (1 Dec 2026, WSL)
Run with `bash scripts/study_all.sh 4` at `freeze-v1.1`, exit 0 (`runs/logs/study_all_v11.log`).
- **Completeness:** confirmation 1,140/1,140 and replication 1,140/1,140 runs (19 arms x 3 N x 20 seeds); seven
  sensitivity grids 380/380 each; 0 errors; no NaN or Infinity in any round history. Provenance names `58a2b4c`
  (freeze-v1) or `8adc25b` (freeze-v1.1). Test rows were read only through the TestVault at a freeze tag: every one
  of the 4,940 runs records a tagged commit with an empty diff (`e3b0c442`) and no untracked files (3,731
  confirmation and 1,101 replication runs at `58a2b4c`; 69 and 39 at `8adc25b`).
- **Verification log:** `runs/logs/verify_v11.log` (1 Dec 2026): test summary, manifests, provenance, a standalone
  `uv run python scripts/make_paper.py` over the 4,940 runs (same numbers as below) and the identity check.
- **Paper:** `scripts/make_paper.py` regenerated `runs/paper/tables/{main,ablations,sensitivity,flag_split,all_runs}`
  (CSV, Markdown, LaTeX) and the convergence, trade-off, flag-split, coverage and placement figures from 4,940 runs.
- **Data:** `~/HiME-dataset/MANIFEST.sha256` is identical to the Hugging Face copy; 364 of 365 entries verify with 0
  mismatches (`runs/logs/data_manifest_check.log`). Embeddings for all four encoders cover all 140,208 buildings,
  with sha256 locks in `runs/embeddings/data_lock.json`.

HiME-2 test AUPRC (mean +- 95% CI, 20 seeds):

| Role | N = 50 | N = 100 | N = 200 |
|---|---|---|---|
| Confirmation | 0.320 +- 0.088 | 0.319 +- 0.087 | 0.324 +- 0.082 |
| Replication | 0.330 +- 0.084 | 0.313 +- 0.082 | 0.314 +- 0.087 |

Preregistered hypotheses (Holm-adjusted paired t-test on confirmation, same sign on replication;
`runs/logs/headline_v11.log`):
- **H1 not supported in general.** HiME-2 is significantly better than B6 (Sun et al.) and B11 (PmcmFL) at every N
  in both roles, and than B10 and B12 at confirmation N = 50 only. It is not significantly better than B1-B5, B7-B9,
  and never significantly worse than any baseline; B5 (HiCS-FL) and B8 are numerically ahead in some cells.
- **H2 not supported.** No ablation is significantly worse than HiME-2 except the uniform sampler at confirmation
  N = 200, which replication does not confirm.
- **H3:** bytes and rounds to target are in the main table; B8 is not budget-matched, as preregistered.
- **H4 supported descriptively:** HiME-2 AUPRC on flagged chips is about 0.20 against 0.31-0.34 on unflagged chips
  in every role and N (reported, not tested).

## Known limitations
- The study's main claim (H1) holds only against B6 and B11; HiME-2 is statistically tied with most baselines.
- Pre-event-looking imagery: 43,551 buildings in 171 blocks are flagged by the audit; they are kept with a flag
  feature, and every arm is weaker on them.
- No placement reaches the 70% coverage target at 123 dB; coverage is reported per run.
- HiME-2 is sensitive to the local step size (tuning spread 0.14-0.33); eta_l0 = 0.5 is the smallest value tried.
- The eleven assumptions above (design v1 Propositions 6, 7, section 9 and 10 not in hand) remain open.
- Rounds to target, the placement map and the real-data theory checks were added after the freeze and are
  exploratory; rounds to target is undefined for the joint-model arms B10-B12.
- The dataset manifest's `chips/seamlessphoto/@tree` entry is a directory digest that `sha256sum` cannot check;
  the chip index it covers verifies.
- DINOv3 weights are gated on Hugging Face; a reviewer needs licence access (docs/REVIEWER.md).

## v2 study: HiME-3 (1 Dec 2026, `freeze-v2` = `38c7d14`)
Plan, diagnostics, adoption rule and full results: `docs/IMPROVE.md`; preregistration: `docs/PREREGISTRATION_V2.md`.
- **Diagnostics** (development and tuning seeds, validation rows only, 22 of 24 configurations): HiME-2's step size
  0.5 makes training diverge in some worlds; step 0.25 was the one change meeting the fixed rule (+0.050 +- 0.040);
  the availability, coverage and group corrections were removed (z01: +0.025 +- 0.067). Server momentum and Adam,
  an edge quasi-Newton step, change-detection features, a flag-aware stacker and an MLP head did not qualify.
- **Grid:** confirmation2 and replication2, 20 arms x 3 N x 20 seeds each, 2,400 runs, manifests 100%, 0 errors,
  0 non-finite; every run at `38c7d14` with an empty diff (`runs/logs/verify_v2.log`). Paper: `runs/paper_v2`.
- **Outcome under the preregistered claim rule:**
  - H1 supported: HiME-3 beats HiME-2 by 0.042 (confirmation2, Holm p = 0.0002) and 0.036 (replication2).
  - H2 (pooled test; see the seed-level correction below): HiME-3 is better than B3, B4, B5, B6, B7, B9, B10, B11 and B12; not supported against B1, B2 (ties on
    confirmation2, p = 0.056; significant on replication2 only) and B8 (tie, p = 0.69).
  - H3: supported for UAV placement (static -0.011, p = 0.0004) and the step size (0.5: -0.023, p = 0.0001); not
    supported for the importance sampler (uniform -0.000, design v1 +0.004, both ties); adding the corrections back
    gives no increase.
  - H4: HiME-3 is 0.011-0.012 below the centralized reference (v1 HiME-2: 0.048).
  - H5: flagged chips 0.22-0.23 vs unflagged 0.35-0.36.

### Deviations in v2
- The edge Newton step was redesigned twice on the oracle-world test before any validation row was used
  (docs/IMPROVE.md); it was not adopted.
- Removing the corrections leaned on the v1 pooled ablations (test data, exploratory) as well as the z01 check on
  validation rows; the v2 confirmation on fresh seeds is what tests it.
- The release has splits and client partitions only for the v1 seeds; the v2 seeds' files were made by the dataset's
  own tool into a locked overlay (`runs/data_v2`, `scripts/data_v2.sh`), the release untouched.
- Every federated baseline uses step size 0.25 in v2 (v1: 0.5), so HiME-3 gains nothing from the step size alone.
- `make_paper.py` prints "HiME-2 AUPRC" in its summary line for whichever reference arm is set; the v2 values are
  HiME-3's. The tables name arms correctly. Left unchanged after the freeze.

### v2 limitations
- HiME-3's gain over HiME-2 is a step-size fix plus removing three corrections; its importance sampler shows no
  benefit on fresh seeds, and it ties with B1, B2 and B8.
- HiME-3 still sends 1.2-1.4x the bytes of B1 and B5 at N = 50 and 100 (gradient-norm probes); fewer than HiME-2.
- The step size was chosen on 10 development and tuning seeds; per-cell (20-seed) tests remain underpowered, so the
  pooled test carries the claims.
- Flagged (pre-event-looking) chips remain much harder; the seismic expert adds little; the eleven design-v1
  assumptions and the 70% coverage gap stand as in v1.
- Gate D for v2 is not attempted and not self-awarded; `docs/REVIEWER.md` has the v2 steps.

### Seed-level reanalysis of v2 (3 Dec 2026, deviation)
The seed is the unit of replication, so the primary v2 analysis is now the seed-level paired test (Holm within role,
bootstrap CIs, ICC); the preregistered pooled test is kept as a secondary result. Details: `docs/IMPROVE.md`.
- **B5 (HiCS-FL) is a tie on confirmation2** (-0.014, Holm p = 0.066), not a win; it is beaten on replication2 (p = 0.010).
  B1, B2 and B8 are ties on confirmation2 as well; the pooled claim "HiME-3 better than B5" is withdrawn.
- On replication2 the static-UAV H3 effect is no longer significant (p = 0.182); the step-size effect is.
- B12 is merged into B10 (identical AUPRC in every world, binary-head realignment is a no-op). Rounds to target now
  means the first round at which AUPRC reaches 95% of the centralized AUPRC (never = T); it is undefined for v2 because
  no per-round AUPRC was saved.
- The `make_paper.py` summary line now prints the reference arm's name (post-freeze label fix, no number changed).
- Decision recorded before v3 results: the prescribed step-6 tuning grid (12 settings x 12 federated arms) is part of
  the study, not a diagnostic; the 30-config cap covers the exploratory diagnostics of steps 6 (extra probing), 10, 11.

## v3 study: build and preregistration (3 Dec 2026)
Preregistration: `docs/PREREGISTRATION_V3.md`; design lists `configs/v3_design.json`; tuned settings `configs/tuned_v3.json`.
| Step | Status |
|---|---|
| G1 seed-level statistics (v2 reanalysis) | Done (`scripts/regen_v2.sh`). Rounds to target: definition done, undefined for v2 (no per-round AUPRC saved), defined from v3 |
| G2 fair tuning | Done: 12-setting grid for HiME-3 and B1-B11, 720 runs on tuning seeds (`runs/logs/tune_v3.log`) |
| G2 byte matching | Done: `byte_budget`, per-round AUPRC/bytes curves, `--byte-ref` equal-bytes runs |
| G3 robustness axes | Built: v1 seven axes, dropout 0.2/0.4, stragglers, UAV count x0.5/x2, urban channel |
| G9 energy model | Done: `hime/energy.py`, `docs/ENERGY.md` (propulsion from Zeng et al. 2019; radio parameters assumed) |
| G5 regimes and Option B | Done: regimes sparse positives and tight budget, `hime3_lap` (18 of 30 diagnostic configurations used) |
| G6 multimodal | Seismic extension not available (release has no distance-to-fault or site-amplification column); imagery conditions img_missing and img_noise built, pass rule fixed in the preregistration |
| Overlay for 7000-7019 and 8000-8019 | Done on WSL (`runs/data_v3`, `v3_lock.sha256`); release untouched |
| Compute check | Done: about 18,000 runs, under two days; no trims |
- Tests at the v3 commit (WSL, 3 Dec 2026): all 15 runner steps pass, including `p14_v3` (byte budget, tracking, energy
  model, dropout, stragglers, label-aware placement, degraded imagery, sparse positives, per-arm settings, vault v3
  rules); `theory_real` first failed on an `arm_over` key leaking into a plain config (fixed, rerun 24 passed, 4 not
  applicable, `runs/logs/theory_real_v3.log`). Defaults are unchanged by construction (tracking is RNG-neutral and
  dropout 0, straggler 0 and label_aware 0 reproduce the old runs exactly, tested).
- `freeze-v3` is set on the commit that carries this line; every v3 test row is read only after it.

## v3 run in progress (3 Dec 2026)
`bash scripts/study_all_v3.sh 4` started on WSL at `freeze-v3` (log `runs/logs/study_all_v3.log`; resumable, rerun it to continue).
The WSL tree must stay at `freeze-v3` until it finishes. Afterwards: `scripts/verify_v3.py`, `scripts/analyze_v3.py` (outcomes
copied here without reinterpretation), `scripts/analyze_v3b.py`, `scripts/theory_real.py --stability` (from `main`), the
figure check in `docs/REVIEWER.md`, the clean-clone rerun and the Hugging Face / DOI preparation.

## v3 results at freeze-v3 (3 Dec 2026, WSL; `runs/logs/study_all_v3.log`, `runs/analysis_v3/`)
Run with `bash scripts/study_all_v3.sh 4` at `freeze-v3` (`cf80f42`), exit 0. Verifier: 35 manifest directories, 17,560 runs, every
run at `cf80f42` with an empty diff, every manifest 100%, 0 errors. (The seven v1 robustness axes have N = 100 and N = 200
runs in one directory; the manifest file keeps the last orchestrator call, N = 200; both N = 100 and N = 200 manifests read 340/340
when written.) Preregistered analysis (`scripts/analyze_v3.py`, as written, run once), seed level, Holm within family, 20 seeds per role:
- **P1, default budget (hime3 minus baseline):** better than B1-B9 and B11 in both roles (Holm p <= 0.0021); B10 is a tie
  (confirmation3 +0.0033, p = 0.25; replication3 +0.0047, p = 0.051). Largest deltas: B11 +0.09, B9 +0.07-0.08, B7 +0.04-0.05, B6 +0.04.
  Against B3: +0.0146 and +0.0162; B2 +0.033 and +0.036; B1 +0.010 and +0.010; B8 +0.009 and +0.005.
- **P2, G5 (candidate minus B3 stopped at HiME-3's bytes):** delta (Holm p) confirmation3 / replication3 -
  default hime3 +0.0182 (<0.0001) / +0.0180 (0.0046); default hime3_lap +0.0174 / +0.0173; tight budget hime3 +0.0301 (0.0008) /
  +0.0373 (0.0362); tight hime3_lap +0.0288 (0.0013) / +0.0357 (0.0362); sparse positives hime3 +0.0116 (0.288) / +0.0312 (0.057),
  hime3_lap +0.0122 (0.288) / +0.0301 (0.057). **G5 PASS** under the preregistered rule: winning cells in both roles are
  (default, hime3), (default, hime3_lap), (tight, hime3), (tight, hime3_lap).
- **P3, G6 (fusion minus image expert):** default +0.0035 / +0.0047 (p 0.75 / 0.30); img_noise +0.0023 / +0.0056; img_missing
  +0.0191 (0.039) / +0.0217 (0.014). The rule needs >= 0.02 and p < 0.05 in both roles: **G6 FAIL, the multimodal claim is dropped**
  (img_missing misses 0.02 on confirmation3 by 0.0009).
- **P5, component ablation (hime3 minus variant):** uniform sampler +0.0027 (p 0.016) / +0.0013 (0.50); static UAVs +0.0085 (0.0002) /
  +0.0045 (0.0008); design-v1 sampler +0.0002 / +0.0006 (ties).
- **Framing (preregistered rule, no reinterpretation): method paper (G5 passed)** (`runs/analysis_v3/framing.txt`).
Caveats stated, not used to change the outcome: the G5 rule compares HiME-3 with the best tuned baseline, so the passing cells also
hold in the default setting where P5 shows the importance sampler itself adds at most 0.003 (significant in one role); the UAV
placement carries the clearest component effect.

## G10 understanding and G7 stability check (3 Dec 2026, WSL, from `main`; exploratory, no claim rests on them)
- **Worst worlds** (`runs/logs/analyze_v3b.log`): HiME-3 trails B3 in 10 of the 120 default worlds, by 0.0025 to 0.0230 AUPRC (worst:
  confirmation3 N = 50 seed 7004, -0.023; the worst ten have prevalence 0.0255-0.0274 except one at 0.062, and initial UAV coverage 0.46-0.60).
- **Regression of the gain (HiME-3 minus B3) on standardized covariates**, seed-clustered SE, 120 worlds: mean gain +0.0154 (t 10.9);
  prevalence -0.048 (t -2.8); image gap (unflagged minus flagged centralized AUPRC) +0.068 (t 2.5); difficulty (centralized AUPRC)
  -0.022 (t -2.0); UAV coverage -0.003 (t -1.8); N -0.0015 (t -1.0). Client heterogeneity and image coverage are not stored in saved runs;
  the image gap and UAV coverage stand in for them.
- **G7 step-size threshold does not match** (`runs/logs/theory_stability.log`, development seeds 1000-1004, N = 100, eta_l0 in {0.5, 0.25, 0.1}):
  the derived eta* = 2 / max_i lambda_max(H_i(0)) is 0.036-0.079 (largest client Hessian eigenvalue 20-56), so it predicts all 15 runs
  unstable; one diverged (seed 1004, eta 0.5, distance ratio 1.19, the world with the smallest eta* = 0.036). Prediction accuracy
  0.07, Spearman between log(eta/eta*) and log distance ratio -0.17. The bound is far too conservative: the local step decays as
  (1 + t/10)^-1/2, the edge average damps client updates, and H(0) overstates curvature at the data's operating point. The divergence of
  HiME-2 at eta 0.5 is not predicted by this threshold; it is left as an unexplained observation, and `docs/THEORY_V3.md` records the test.

## Phase 4 reproducibility (3 Dec 2026)
- Figure check logged in `docs/REVIEWER.md` (fixes: coverage axis, tradeoff ticks, missing Pareto figure added; make_paper also crashed on
  the `central` runs' empty energy field, fixed; these are changes to the analysis script after the freeze, no run or number changed).
- The seed-level v2 and v3 steps are in `docs/REVIEWER.md`. A stray `~` typed without encoding stranded one WSL shell; the tab was closed
  and a new one opened with history off.
- Clean-clone rerun (WSL, `git clone` of the local checkout `~/HiME` at `7124de4`, run with that checkout's `.venv`; `uv.lock` is gitignored so the environment is not pinned by the clone): `scripts/make_paper.py --grid runs/grid_v3` wrote 19 table files,
  `diff -r` against `runs/paper_v3/tables` reported them bit-identical; the clone was deleted.
- Upload package prepared and listed in `docs/UPLOAD_PENDING.md` (v2 and v3 overlays with lock hashes, results archives); nothing uploaded.
  Gate D: awaiting an external reproducer.

## Goal v3 step ledger (3 Dec 2026)
All of steps 1-22 are Done except: step 11 seismic features **not available** in the release (no distance-to-fault or
site-amplification column; the missing/degraded-imagery condition is built and tested); step 13 needed no trims. No step is Blocked.
Outcomes: G5 pass, G6 fail, framing **method paper** (preregistered rule). Pending user actions: the upload, Gate D.

### Checks added after the review (3 Dec 2026, `scripts/check_v3_runs.py`, read-only, `runs/logs/`)
- **Equal-bytes runs are valid continuations of the main runs.** B3 at HiME-3's bytes (60 runs per role): rounds 104-164 (median 118-119),
  total bytes 1.0001-1.0146 times HiME-3's, and the round history for t <= 100 is identical to B3's main run in 100% of runs. B3 therefore
  keeps training past round 100 and ends below its T = 100 value, which is why P2 (+0.018) exceeds P1 against B3 (+0.015/+0.016).
- **The `kmax` axes are inert.** `study.setup` uses the calibrated K whenever `configs/calibration.json` exists, so `kmax` only feeds the
  fallback path: HiME-3's AUPRC under `kmax=20` and `kmax=60` is identical to the default in all 20 seeds. Those two P4 rows test nothing;
  the L=117/126, availability, backhaul, dropout, straggler, UAV-count and channel axes do change results.
- **Manifests of the seven v1 axes** now cover N = 100 and N = 200 (680/680, 0 errors each): each orchestrator call was repeated with
  `--Ns 100 200`; every run was already valid, so nothing executed and no run changed.
- The WSL shell stranded at a `>` prompt once (an unencoded `~`); the tab was closed. Review windows and a stray copy of a figure were removed.

## Deviations and limitations ledger for goal v3 (3 Dec 2026, final)
- **Step 11, seismic features: logged deviation, not built.** The goal asks for them "if the data has them". Checked on WSL:
  `derived/buildings.parquet` columns are building_id, lat, lon, x_m, y_m, MMI_original, MMI_shape, PGA, PGV, SA_0_3, SA_1_0, SA_3_0, label
  fields, y_collapse, has_pre, G (a string, not numeric), chip fields and block/fold ids. Ground-motion intensity is already the seismic
  expert's input; there is no distance-to-fault and no site-amplification column, and none was invented. The imagery-degradation half of
  step 11 is built, tested and preregistered. Status: Done with this deviation.
- **Two inert robustness axes (`kmax=20`, `kmax=60`):** they feed only the fallback K calibration, so their P4 rows are identical to the default
  (verified, `scripts/check_v3_runs.py`). They stay in the preregistered list and the record as run; no claim uses them. Status: limitation, no fix
  (the other eleven axes are informative).
- **Step 21, clean-clone rerun: Done with a limitation.** The clone came from the local checkout `~/HiME` and used its `.venv`, not a fresh
  clone of the remote with `uv sync`; `uv.lock` is gitignored, so the environment is not pinned by the repository. A reviewer should run
  `uv sync` from the tag and compare against `runs/analysis_v3/*.md`; the saved tables regenerate bit-identical from the saved runs in the
  existing environment. Committing `uv.lock` is left to the user (it would change the tree after `freeze-v3` and cannot be made on WSL).
- **Pending, by design:** the Hugging Face / Zenodo upload (needs the user's yes for the exact list in `docs/UPLOAD_PENDING.md`) and Gate D.
- **Step 21 follow-up blocked (14 Dec 2026):** the redo of the clean-clone rerun from the remote with `uv sync` needs a new WSL
  shell; HPZ4-04 was on the Windows lock screen asking for the account password, which the agent never enters. Nothing was run. Step 21 stays
  "Done with a limitation" (see the ledger above); the redo is a user-side action: from a fresh clone at `freeze-v3`, run `uv sync`, then
  `uv run python scripts/make_paper.py --grid <saved runs/grid_v3> --out <new dir> --ref hime3` and `diff -r` the tables against `runs/paper_v3/tables`.

### Final step status (14 Dec 2026)
- **Step 21a, bit-identical regeneration of the v3 tables from saved runs (clone of the local checkout): Done.**
- **Step 21b, the same from a fresh clone of the remote with its own `uv sync`: Blocked.** Reason: HPZ4-04 is locked and asks for the account
  password, which the agent must not enter (log: this session, 14 Dec 2026). Tried: reopened the Chrome Remote Desktop session; the sign-in
  screen is the only thing reachable. Unblocks when the user unlocks the machine (then the agent reruns it) or runs the commands listed above.
- All other steps 1-22: Done (step 11 with the data-availability deviation fixed in the preregistration). Framing: method paper (G5 pass, G6 fail).

### Step 21b: Done (14 Dec 2026, WSL after the user unlocked it)
Fresh `git clone https://github.com/AbbasCherri/HiME.git` (at `66de563`), its own `uv sync` (numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
matplotlib 3.11.2; `uv.lock` is not in the repository, so these resolved fresh), then `scripts/make_paper.py --grid runs/grid_v3 --ref hime3`:
exit 0, 19 table files, `diff -r` against `runs/paper_v3/tables` empty: **bit-identical**. The first attempt failed and found a real defect:
`make_paper.py` writes LaTeX tables through pandas, which needs `jinja2`, and `pyproject.toml` did not declare it (the older venv had it only
through the torch extras). Fixed by adding `jinja2>=3.1` to the dependencies (`66de563`; no run or number changed). The temporary clone was
deleted and the terminal tab closed. The environment is still not pinned by a committed lock file (user's call).
This supersedes the "Blocked" entries for step 21b above. All steps 1-22 are now Done; pending: the upload and Gate D.

### Post-freeze change ledger (deviations from the frozen tree `freeze-v3` = `cf80f42`; none touches a run, a setting or a preregistered rule)
| Commit | Change | Why | Effect on results |
|---|---|---|---|
| `3020cc1` | `scripts/make_paper.py`: central runs with an empty energy field | the loader crashed on `None` | none (tables only) |
| `c75d362`, `7124de4` | `make_paper.py`: Pareto figure added, coverage axis 0-1, linear bytes axis in the tradeoff figure | figure review (docs/REVIEWER.md) | none (figures only) |
| `66de563` | `pyproject.toml`: `jinja2>=3.1` added to dependencies | a fresh `uv sync` could not write the LaTeX tables | none (the same code, one declared dependency) |
| later docs and analysis scripts | `analyze_v3b.py`, `contact_sheet.py`, `check_v3_runs.py`, `theory_real.py --stability`, `docs/*` | post-run analysis, G7, reviewer package | none (read saved runs only) |
Runs, settings, arm list, hypotheses, pass rules and the framing rule are those of `freeze-v3`; every v3 run records commit `cf80f42` with an empty diff.

### Status labels, final (14 Dec 2026)
- Step 11, seismic features (distance to fault, site amplification): **Blocked** - the release does not contain those columns (see the step 11 entry); the imagery-degradation part of step 11 is Done.
- Step 8, `kmax` axes: **Done, inert** - run and recorded; they cannot change results because calibrated K is used.
- Step 21, environment pin: **Done, not pinned** - regeneration verified bit-identical from a fresh clone; a committed `uv.lock` is a user decision.
- Steps 1-10, 12-20, 21, 22: **Done**. Pending user actions: upload (destination and file list), Gate D (external reproducer).

### Upload and Gate D (14 Dec 2026)
- The user approved the destination chosen by the agent. The v2 and v3 seed overlays are uploaded to `AbbasABC/HiME-dataset` under `overlays/v2` and `overlays/v3`
  (281 files each, lock-verified before upload, commits `e7c1f776...`, `8e1204a1...`); the release files were not touched. The Zenodo archives and `SHA256SUMS`
  are prepared on WSL (`~/HiME/runs/zenodo`), publishing is the user's action. Details in `docs/UPLOAD_PENDING.md`.
- **Gate D: skipped by the user's decision** (no second machine or independent person). It is not awarded and not attempted; the reviewer package remains available.
