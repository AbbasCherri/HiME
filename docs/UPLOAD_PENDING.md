# Hugging Face overlays (uploaded 14 Dec 2026) and DOI deposit (archives ready, user publishes)

**Status 14 Dec 2026:** the user approved section 1 and the agent uploaded it to `AbbasABC/HiME-dataset` (see below). Section 2 is prepared on WSL; publishing it
(Zenodo account, DOI) is the user's action. Original note: each item needed an explicit yes for this exact upload. Prepared 3 Dec 2026 on the WSL machine (HPZ4-04).

## 1. Seed overlays (for the existing Hugging Face dataset repo, as an additive `overlays/` folder; the release files stay untouched)
| Overlay | Content | Lock file (sha256 of the lock file itself) |
|---|---|---|
| v2 seeds 5000-5019, 6000-6019 | 40 split files + 240 client files (N = 50, 100, 200; clients and meta) = 280 files, made by `scripts/data_v2.sh` | `runs/data_v2/v2_lock.sha256`: `7993b94ea9528fb077558f089ab6cd17462c4500662e5e9682060ccc2f7d3241` |
| v3 seeds 7000-7019, 8000-8019 | the same layout, 280 files, made by `scripts/data_v3.sh` | `runs/data_v3/v3_lock.sha256`: `2983a6319211b3320be46b7858befda2317df65fc2af8d587572228f5d19dcaa` |
Size: about 70 MB per overlay (28 MB client files, 42 MB splits). Upload only the files named in each lock file (`derived/splits/seed_*.parquet`, `derived/clients/N*_seed_*.parquet`, `*_meta.parquet`)
plus the lock file; the rest of `runs/data_v2` and `runs/data_v3` are links to the release.

## 2. Results for a DOI deposit (Zenodo, one record)
- `runs/grid_v3` (273 MB; 17,560 runs with provenance, rounds files and manifests) and `runs/grid_v2` (29 MB) as tar archives with sha256 files.
- `runs/paper_v3` (tables and figures, 11 MB), `runs/analysis_v3` (P1-P6, framing), `runs/paper_v2r` (v2 seed-level tables).
- The repository at tag `freeze-v3` (`cf80f42`) as a source archive; `docs/PREREGISTRATION_V3.md`, `docs/STATUS.md`, `docs/REVIEWER.md`.
- Not included: DINOv3 weights (gated, licence access needed) and the dataset release itself (already on Hugging Face).

## 3. Gate D
Not attempted and not self-awarded. It passes only when an independent reproducer follows `docs/REVIEWER.md` and matches the main tables.
Status: awaiting an external reproducer.

Paste-ready metadata and the steps: `docs/ZENODO_METADATA.md`.

## Done on 14 Dec 2026
- **Section 1 uploaded** to `https://huggingface.co/datasets/AbbasABC/HiME-dataset`: `overlays/v2/` and `overlays/v3/`, each 281 files (280 data files + the lock file), 69 MB,
  staged from exactly the files named in the lock and verified with `sha256sum -c` before upload. Commits `e7c1f7760cb5f58e...` (v2) and `8e1204a1cbf04f79...` (v3).
  Layout: `overlays/vN/derived/{splits,clients}/...` and `overlays/vN/vN_lock.sha256`.
- **Section 2 prepared, not published:** on WSL in `~/HiME/runs/zenodo/` (not in git): `grid_v3.tgz` (26 MB), `grid_v2.tgz` (3 MB), `paper_v3.tgz` (8 MB), `paper_v2r.tgz` (3 MB),
  `analysis_v3.tgz` (1 MB), `hime_freeze-v3_source.tgz` (source at tag `freeze-v3`), `hime_main_source.tgz` (source at `main`, commit `dcce351`), and `SHA256SUMS`.
  To publish: copy that folder from the WSL machine, create a Zenodo record, upload the files, add the metadata (title "HiME v3 results and code", licence of your choice), publish.
- **Gate D:** skipped by the user (no second machine or independent person available). Not awarded; the reviewer package stays in `docs/REVIEWER.md`.
