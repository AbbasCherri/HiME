# Zenodo deposit: everything to paste

Files are on the WSL machine in `~/HiME/runs/zenodo/` (not in git). Open that folder in Windows Explorer: in an Ubuntu terminal run
`cd ~/HiME/runs/zenodo && explorer.exe .` (a window opens with the files; drag them into the browser upload box).

## Files to upload (9)
`grid_v3.tgz` (26 MB), `grid_v2.tgz` (3 MB), `paper_v3.tgz` (8 MB), `paper_v2r.tgz` (3 MB), `analysis_v3.tgz` (1 MB),
`hime_freeze-v3_source.tgz`, `hime_main_source.tgz`, `SHA256SUMS`. (Eight files; `SHA256SUMS` lists the seven archives.) About 43 MB in total, under Zenodo's 50 GB limit.

## Steps
1. Go to https://zenodo.org, log in, click **New upload**.
2. Drag in the eight files.
3. Fill the form with the values below, then click **Save**, check the preview, and click **Publish** (permanent: files and DOI cannot be deleted afterwards; new versions can be added).

## Form values
| Field | Value |
|---|---|
| Resource type | Dataset |
| Title | HiME v3: results, analysis outputs and code for hierarchical multimodal-expert federated learning on the 2024 Noto earthquake building-damage data |
| Publication date | the day you publish |
| Authors | Cherri, Abbas (add your affiliation and ORCID if you have them; add co-authors if any) |
| Version | v3 (git tag `freeze-v3`, commit `cf80f42`; docs at `main`) |
| Language | English |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0). This is a suggestion; choose another if the dataset's licence requires it, and add a code licence to the GitHub repo separately |
| Keywords | federated learning; UAV; multimodal; building damage; earthquake; reproducibility; preregistration; importance sampling |

**Description** (paste as is):

> Results and code for the HiME v3 study of hierarchical, UAV-assisted federated learning with importance-weighted client sampling on the building-damage labels of the 2024 Noto Peninsula earthquake. The study was preregistered and frozen at git tag `freeze-v3` before any v3 test seed was read (docs/PREREGISTRATION_V3.md). It compares HiME-3 with eleven tuned federated baselines at equal communication bytes, over 17,560 runs on 40 test seeds (7000-7019, 8000-8019), with robustness axes (client dropout, stragglers, UAV count, channel, path loss, availability, backhaul), a UAV energy model, sparse-positive and tight-budget regimes, and degraded-imagery conditions. Preregistered outcomes: the equal-bytes advantage over the best tuned baseline holds in the default and tight-budget settings in both test roles (criterion G5, passed), while fusion beats the image expert by 0.02 or more in no preregistered imagery condition in both roles (criterion G6, failed); the framing rule therefore gives a method paper. Contents: run records with provenance and manifests (grid_v3, grid_v2), paper tables and figures (paper_v3, paper_v2r), the preregistered analysis tables (analysis_v3), and the source code at the freeze tag and at the final commit, with SHA256SUMS. The seed overlays (splits and client partitions for seeds 5000-6019 and 7000-8019) are published separately in the Hugging Face dataset repository AbbasABC/HiME-dataset under overlays/. Re-running the study requires the dataset, GPU embeddings and access to the gated DINOv3 weights; see docs/REVIEWER.md. Independent reproduction (Gate D) has not been performed.

**Related identifiers** (Related works section):
| Relation | Identifier |
|---|---|
| Is supplement to / Is documented by | https://github.com/AbbasCherri/HiME (URL) |
| Is supplemented by | https://huggingface.co/datasets/AbbasABC/HiME-dataset (URL) |

**Notes field** (optional): "Gate D (independent reproduction) not performed. Environment is not pinned by a lock file; a fresh install of the source reproduced all 19 paper tables bit-identically from the saved runs."

## After publishing
Send the DOI to the agent; it will be added to `docs/STATUS.md`, `README.md` and `docs/REVIEWER.md`. Verify the upload by comparing `sha256sum` of a downloaded file with `SHA256SUMS`.
