# Reviewer package (Gate D)

This package lets someone outside the project rebuild the main table from scratch. Gate D passes only when such a reviewer reports that the numbers match. Nobody on the project can award it.

## What you need
- A Linux machine (WSL Ubuntu works) with an NVIDIA GPU and about 60 GB of free disk.
- The dataset from https://huggingface.co/datasets/AbbasABC/HiME-dataset at `~/HiME-dataset`. Set `HIME_DATA` if it's elsewhere.
- Licence access to `facebook/dinov3-vitb16-pretrain-lvd1689m` on Hugging Face, plus `uv run hf auth login`.

## Steps
```
git clone https://github.com/AbbasCherri/HiME.git ~/HiME && cd ~/HiME
bash scripts/setup_wsl.sh
git checkout freeze-v1.1                         # freeze-v1 plus the logged non-finite fix
bash scripts/run_tests.sh                        # every test layer must pass
uv run python scripts/embed_v0.py --encoders dinov3_vitb16
uv run python scripts/audit_imagery.py           # imagery flags used by the image expert
bash scripts/study_all.sh 4                      # confirmation, replication, sensitivity, paper
```

## What to compare
- **Tables:** `runs/paper/tables/main.md` against the published main table. Each test AUPRC should agree within its 95% CI. GPU float arithmetic can move the last digits; nothing else may differ.
- **Completeness:** every `runs/grid/*/manifest.json` should show 100%.
- **Provenance:** every run JSON should name the `freeze-v1` or `freeze-v1.1` commit; the two give identical
  results wherever `freeze-v1` produced a finite run (docs/STATUS.md).

## v2 (HiME-3)
```
git checkout freeze-v2
bash scripts/run_tests.sh                        # every test layer must pass
bash scripts/data_v2.sh                          # v2 seeds' splits and partitions into runs/data_v2 (locked)
bash scripts/study_all_v2.sh 4                   # confirmation2, replication2, then runs/paper_v2
```
Compare `runs/paper_v2/tables/pooled.md` and `main.md` with the published v2 tables; every run JSON should name the
`freeze-v2` commit and every `runs/grid_v2/*/manifest.json` should show 100%.

The v2 seed-level reanalysis (primary from v3 on; the pooled test is secondary) is regenerated from the saved v2 runs with
`bash scripts/regen_v2.sh` (`runs/paper_v2r/tables/seed_level.md`); it reads no test rows.

## v3 (tuned baselines, equal bytes, robustness, energy)
Prerequisites from the v1 steps above: `setup_wsl.sh`, the dataset, DINOv3 access, `embed_v0.py --encoders dinov3_vitb16` (writes `runs/embeddings`)
and `audit_imagery.py` (imagery flags). Expect about 10 hours of wall time for `study_all_v3.sh 4`; the N = 200 worlds need about 13 GB of RAM each.
```
git checkout freeze-v3
bash scripts/run_tests.sh                        # every layer, including p14_v3, must pass
bash scripts/data_v3.sh                          # seeds 7000-7019 and 8000-8019 into runs/data_v3 (locked by v3_lock.sha256)
bash scripts/study_all_v3.sh 4                   # main grids, equal-bytes runs, regimes, imagery conditions, robustness axes,
                                                 # then scripts/verify_v3.py, runs/paper_v3 and the preregistered analysis
```
Settings that matter: `configs/study_v3.json` (per-arm tuned settings), `configs/v3_design.json` (best baseline B3, regimes,
imagery conditions, axes), `docs/PREREGISTRATION_V3.md` (rules fixed before the tag), `docs/ENERGY.md` (energy model).
Tuning and diagnostics, which read validation rows only, are `scripts/tune_v3.py` and `scripts/diag_v3.py` (logs in docs/STATUS.md).
- **Analysis:** `runs/analysis_v3/*.md` (P1-P6) and `framing.txt`; the expected outcome is G5 pass, G6 fail, "method paper".
- **Completeness:** `scripts/verify_v3.py` prints every manifest at 100%, 0 errors, 17,560 runs, all at the `freeze-v3` commit
  with an empty diff. (The seven v1 axes share one directory for N = 100 and N = 200; the manifest file keeps the last call.)
- **Understanding and theory:** `scripts/analyze_v3b.py` (worst worlds, covariate regression), `scripts/theory_real.py --stability`
  (step-size threshold; it does not predict the HiME-2 divergence), `docs/THEORY_V3.md`.
- Gate D for v3 is not attempted and not self-awarded; it passes only when an independent reproducer matches the main table.

### v3 figure check (3 Dec 2026, by eye on WSL, `scripts/contact_sheet.py` and single images)
| Figures | Result |
|---|---|
| `convergence_*` (6), `flagsplit_*` (6), `placement_N100_seed1000` | Pass: axes, titles and legends present and readable (legends small) |
| `coverage_by_N` | Fixed: the y axis ran 0.524-0.545 and exaggerated a 0.02 change; now 0-1. Pass |
| `tradeoff_*` (6) | Fixed twice: crowded log-axis tick labels, then the labels vanished; now a linear bytes axis. All six re-opened from freshly named sheets (`sheetr2_*`; the image viewer caches by file name): pass (a few labels in the top cluster overlap; `central` plots at 0 MB by design) |
| `pareto_*` (6) | Added (the AUPRC-against-bytes curve per arm was missing). All six opened from fresh sheets: pass (axes labelled, curves readable, legends small) |

Fresh-clone check (14 Dec 2026): a new `git clone` of the remote plus `uv sync` regenerated all 19 v3 tables bit-identical from the saved runs
(`uv run python scripts/make_paper.py --grid runs/grid_v3 --out <dir> --ref hime3`, then `diff -r <dir>/tables runs/paper_v3/tables`). It needs `jinja2`, now declared in `pyproject.toml`.
