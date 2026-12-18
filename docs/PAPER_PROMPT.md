Run /paper-orchestra to write the HiME paper from this repository (cwd: /home/ody/Projects/HiME, branch main). Read docs/STATUS.md, docs/PREREGISTRATION_V3.md and docs/GOAL_V3.md first; they are the source of truth.

## Inputs you must build first (the skill needs them)
- `paper/idea_sparse.md`: the idea, written from docs/IMPROVE.md, docs/PREREGISTRATION_V3.md, docs/BASELINES.md, docs/ENERGY.md and the code (hime/engine.py, arms.py, uav.py, participation.py, experts.py, fusion.py, schedule.py, energy.py, baselines.py).
- `paper/experimental_log.md`: every number, taken only from the saved results (below) and docs/STATUS.md. Cite the file each number came from.
- Results: the user will copy `paper_v3.tgz`, `analysis_v3.tgz` and `paper_v2r.tgz` from the WSL machine into `paper/results/` (untracked). Extract them there. They hold the tables (`tables/*.csv|md|tex`), the preregistered analysis (`P1_default_budget`, `P2_G5_matched_bytes`, `P2b_G5_at_best_baseline_bytes`, `P3_G6_fusion`, `P4_G3_robustness`, `P5_G10_ablations`, `P6_G9_efficiency`, `framing.txt`) and 26 figures. If they are missing, stop and tell the user; do not invent numbers.

## Rules (hard)
- Do not install or run HiME code on this machine, and do not touch the WSL machine. You only read files and write text, LaTeX and figures from the saved tables. Compiling LaTeX locally is fine.
- State the method from the code and tests, and cite results only as tested. The original design document with the formal propositions is not available, so do not claim theorems or proofs. Describe the algorithm, and say which properties are covered by tests (see tests/ and docs/THEORY_V3.md for what is proven, replaced by a weaker statement, or a conjecture).
- Every number, CI and p-value must appear in the saved results or docs/STATUS.md. No new analysis. Report effect sizes with bootstrap CIs, Holm-adjusted p-values and win rates as in the tables. Keep the preregistered outcomes exactly: G5 passed (HiME-3 vs the best tuned baseline, B3 FedAU, at equal bytes, in the default and tight-budget settings in both test roles; not significant under sparse positives after correction), G6 failed (img_missing +0.0191 on confirmation3, below the 0.02 rule), so the multimodal claim is dropped. Framing: method paper, per the preregistered rule.
- Do not overclaim. HiME-3 beats B1-B9 and B11 at the default budget and ties B10; vs B3 the gain is about +0.015 to +0.018 AUPRC. The importance sampler alone adds at most +0.003; the UAV placement gives the clearer effect (static UAVs -0.0085 and -0.0045). B8 is not budget-matched. Say plainly that the gain is modest.
- Citations: use only works in docs/papers/ (B1-B12 baselines, Al-Hourani 2014) plus Zeng, Xu and Zhang 2019 (UAV propulsion power) as cited in docs/ENERGY.md. Build the BibTeX yourself from each PDF's first page. Run the citation-fidelity check on every cited claim. Do not add references you cannot verify from a file.
- Name things as in the repo: HiME-2 (v1 method), HiME-3 (the v3 method), `hime3_lap` (label-aware placement, Option B), `central` (centralized reference). B12 is merged into B10 (identical AUPRC for a binary head).

## Paper format
- IEEE: `\documentclass[conference]{IEEEtran}` with IEEEtran.bst, two columns, `\IEEEauthorblockN`/`\IEEEauthorblockA`. The skill ships CVPR and ICLR templates only, so create the IEEEtran skeleton yourself and adapt the formatting step. Keep it easy to switch to `[journal]`. Target 8 pages plus references; ask the user if a limit is given.
- Author: Abbas Cherri; affiliation and email as `\textbf{TODO}` placeholders.
- Title: write a short title that does not overclaim (the user will approve it).
- Figures: redraw from the saved tables for the paper: larger legends, merged panels, IEEE column widths, no unreadable labels. Needed: AUPRC against bytes (Pareto), equal-bytes comparison, robustness axes, UAV placement map, ablation bars. Check each rendered PDF by eye.

## Content plan
Abstract; Introduction; Related work (federated sampling, UAV-assisted hierarchical FL, multimodal FL, from the baseline papers); Problem and data (2024 Noto earthquake building damage, seeds, splits, preregistration); Method (hierarchy, experts and stacker, importance-weighted sampling, UAV placement, byte and energy accounting); Experimental design (tuned baselines, equal-bytes protocol, robustness axes, preregistered analysis); Results (P1-P6); Ablations and analysis (worst worlds, covariates, rounds to target, efficiency per byte, joule and minute); Limitations; Conclusion.

## Limitations to state (and nothing about reproducibility gates, environment pinning or imagery flagging)
- One disaster event only, so generalization is untested.
- The UAV energy model's radio parameters are assumed (propulsion follows Zeng et al.); energy results depend on them.
- The multimodal fusion claim was not supported (G6 failed).
- The importance sampler alone contributes little; the gain comes mostly from tuning, byte matching and placement.
- The theoretical step-size threshold did not predict divergence (G7); two robustness axes (kmax) are inert.
- Effects are modest and measured on 40 test seeds.

## Data and code availability (no DOI yet)
Code: GitHub `AbbasCherri/HiME`, tag `freeze-v3` (commit cf80f42). Data and seed overlays: Hugging Face dataset `AbbasABC/HiME-dataset` (folders `overlays/v2` and `overlays/v3`). Preregistration: `docs/PREREGISTRATION_V3.md` at the tag.

## Process
Follow the skill's pipeline (outline, literature review, plotting, section writing, reviewer-driven refinement, formatting). After each stage list the numbers and citations you used so the user can audit them. At the end report: files written, any claim you softened, any number you could not source, and what the user must fill in (affiliation, email, title approval).
