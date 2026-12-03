# Goal v3: make HiME publishable as the strongest paper the evidence supports

Complete G1-G7, G9 and G10, then record whether the paper is a method paper or a benchmark paper using the
preregistered rule. Out of scope: a second disaster event (G8) and the manuscript (G11).

## Working rules
- Run every HiME step on WSL (HPZ4-04) myself, through Chrome Remote Desktop with the typing workaround. Read results from the logs myself; never wait for the user to paste output.
- Never install or run HiME code on the dev machine. Never treat local dataset copies as current.
- No Claude traces on WSL: history off (unset HISTFILE; set +o history), python -B, no commits made on WSL, no files except intended run outputs, close the terminal tab when done.
- Commit in small steps, messages of 10 words or fewer, no co-author trailer. Pushing to the repo remote is allowed.
- Test-row discipline: never read test rows of seeds 3000-4019 or 5000-6019 again (retire 5000-6019 in TestVault first); never read v3 test seeds before the freeze-v3 tag exists; all tuning, diagnostics and regime selection use development/tuning seeds (1000s, 2000s) and validation rows only.
- No goalpost moving. After freeze-v3, hypotheses, pass rules, the arm list and the framing decision rule are fixed. Any change is logged as a deviation in docs/STATUS.md and never decided after seeing test results.
- Never self-award Gate D. Never upload to Hugging Face, Zenodo or any external service without a yes from the user in chat.

## Phase 0: G1 statistics (v2 data, analysis only, no new runs)
1. Make the primary analysis seed-level: a paired test over seeds per role, plus a mixed model with seed as a random effect over N. Report effect sizes, bootstrap 95% CIs and per-world win rates. Keep the preregistered pooled test as a secondary result, labeled as a deviation.
2. Merge B10 and B12 into one baseline, documenting why they are identical (the realignment is a no-op for a binary head).
3. Redefine rounds-to-target as the first round reaching 95% of the centralized AUPRC; "never" counts as T.
4. Fix the "HiME-2 AUPRC" label in the summary print of scripts/make_paper.py.
5. Regenerate the v2 paper outputs. Correct STATUS.md and IMPROVE.md: B5 is a tie on confirmation2, not a win.
Done when one command regenerates all v2 tables with the new analysis and the corrected claims are committed.

## Phase 1: build and preregister v3 (development/tuning seeds only)
6. G2 fair tuning: one grid for every federated arm (HiME-3 and B1-B11) over step size {0.5, 0.25, 0.1, 0.05} x local steps {1, 2, 5}, at N=100, scored on validation AUPRC. Each arm keeps its own best setting.
7. G2 byte matching: a byte-budget mode that stops any arm when it reaches a given total of bytes; an AUPRC-against-bytes Pareto curve per arm; an equal-bytes comparison at HiME-3's budget and at the best baseline's budget.
8. G3 robustness axes: v1's seven sensitivity axes; client dropout {0, 0.2, 0.4}; stragglers; UAV count {half, default, double}; one channel/link parameter sweep.
9. G9 systems realism: a UAV energy and flight-time model (propulsion plus communication), with parameters from cited literature recorded in docs; report AUPRC per joule and per minute alongside AUPRC per byte.
10. G5 contribution: use theory and development-seed diagnostics to choose at most 3 candidate regimes where importance sampling should help (sparse positives, high heterogeneity, intermittent availability, tight byte budgets). Also build Option B, label-aware UAV placement, as a candidate arm. Choose the regimes and arm versions before freezing.
11. G6 multimodal: add seismic features (ground-motion intensity, distance to fault, site amplification) if the data has them, and a missing/degraded-imagery condition. The pass rule is fixed now: fusion beats the image expert by 0.02 or more in a preregistered regime, otherwise the multimodal claim is dropped.
12. Add seed roles confirmation3 = 7000-7019 and replication3 = 8000-8019 to TestVault. Generate their split overlay (same method as data_v2.sh, with a lock file); the release stays untouched.
13. Compute check: time a sample of runs and estimate the wall time of the full v3 grid. If it exceeds 10 days, trim in this order until it fits: the N=200 sensitivity axes, then the channel sweep, then the stragglers axis. Record the trims in the preregistration.
14. Write docs/PREREGISTRATION_V3.md: hypotheses; the arm list with tuned settings; the seed-level primary analysis with Holm correction; the G5 pass rule (seed-level win over the best tuned baseline at matched bytes, Holm-significant in both roles); the G6 rule; the framing rule (G5 pass -> method paper, G5 fail -> benchmark paper with the null reported).
15. Write tests for every new feature (byte budget, energy model, dropout, label-aware placement, new seismic features, vault v3 rules). All tests must pass on WSL. Then tag freeze-v3 and push.

## Phase 2: run v3
16. Run the full v3 grid and the robustness axes at freeze-v3 through the orchestrator. Valid runs only; retire non-finite runs; the manifest must show no gaps.

## Phase 3: analysis and understanding
17. Run the preregistered analysis exactly as written. Record the G5 and G6 outcomes and the resulting framing in STATUS.md, with no reinterpretation.
18. G10 understanding: seed-level ablation of each component; analysis of the 10 worst worlds; a regression of HiME's gain over the best baseline on world covariates (prevalence, heterogeneity, image coverage, difficulty).
19. G7 theory: settle each of the 11 open assumptions as proven, replaced by a weaker proven statement, or labeled a conjecture. Test whether a derived step-size stability threshold predicts the HiME-2 divergence, using scripts/theory_real.py, and record the result whether it matches or not.

## Phase 4: G4 reproducibility
20. Inspect every v3 figure by eye on WSL and log the check (pass, or the fix made) in REVIEWER.md.
21. Update REVIEWER.md with the v3 steps. Do a clean-clone rerun on WSL of the standalone paper regeneration and confirm bit-identical tables.
22. Prepare the v2/v3 seed overlay and lock files for the Hugging Face release and a DOI deposit, and list the exact upload as a pending user action. Mark Gate D as awaiting an external reproducer.

## Anti-loop and blocker rules
- At most 2 fix attempts per failing step. After that, record the blocker in STATUS.md (what failed, the log path, what was tried), mark the step Blocked, and continue with steps that don't depend on it.
- Diagnostics are capped at 30 development-seed configs in total for steps 6, 10 and 11 combined. No extra diagnostic rounds beyond that.
- Never re-run a confirmatory analysis to get a different answer. A failed hypothesis is a result.
- If the remote desktop or WSL is unreachable after 3 attempts spaced 10+ minutes apart, stop and report.
- The goal is complete when every step is Done or Blocked with a recorded reason, the framing decision is recorded, and everything is committed and pushed. Then stop and give the user a summary: G5/G6 outcomes, the framing, blocked items, and pending user actions (upload, Gate D).
