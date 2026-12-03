"""G4 figure review: tile every figure of a paper directory into 2x2 sheets (runs/<paper>/review/sheet_N.png), file names on
each panel, so each can be inspected by eye. Usage: uv run python scripts/contact_sheet.py [--paper runs/paper_v3]"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--paper", default="runs/paper_v3")
ap.add_argument("--tag", default="", help="file name suffix; the image viewer caches by name")
a = ap.parse_args()
figs = sorted((Path(a.paper) / "figures").glob("*.png"))
out = Path(a.paper) / "review"
out.mkdir(exist_ok=True)
for k in range(0, len(figs), 4):
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), figs[k:k + 4]):
        ax.imshow(mpimg.imread(f)); ax.set_title(f.name, fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"sheet{a.tag}_{k // 4 + 1}.png", dpi=110); plt.close(fig)
print(f"{len(figs)} figures, {(len(figs) + 3) // 4} sheets in {out}")
for f in figs:
    print(f.name)
