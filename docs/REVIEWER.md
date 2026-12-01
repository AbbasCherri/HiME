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
