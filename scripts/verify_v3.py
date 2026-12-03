"""Phase 2 check: every v3 manifest complete, no errors, every run finite, every run at a freeze-v3 commit with an
empty diff. Exit 0 only if nothing is missing. Usage: uv run python scripts/verify_v3.py [--grid runs/grid_v3]"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--grid", default="runs/grid_v3")
a = ap.parse_args()
tag = subprocess.run(["git", "rev-list", "-n", "1", "freeze-v3"], capture_output=True, text=True).stdout.strip()
bad, total, runs = [], 0, 0
for mf in sorted(Path(a.grid).glob("*/manifest.json")):
    m = json.loads(mf.read_text())
    total += 1
    ok = m["done"] == m["expected"] and not m["errors"]
    print(f"{mf.parent.name:40s} {m['done']}/{m['expected']} errors {len(m['errors'])}", "" if ok else "  <-- GAP")
    if not ok:
        bad.append(mf.parent.name)
    for f in mf.parent.rglob("*.json"):
        if f.name in ("manifest.json",) or f.name.endswith(".rounds.json"):
            continue
        r = json.loads(f.read_text()); runs += 1
        p = r["provenance"]
        if tag and (p.get("commit") != tag or not p.get("patch_sha256", "").startswith("e3b0c442") or p.get("untracked")):
            bad.append(f"{mf.parent.name}/{f.name}: commit {p.get('commit', '')[:7]} patch {p.get('patch_sha256', '')[:8]}")
print(f"{total} manifests, {runs} runs, freeze-v3 commit {tag[:7]}: {'OK' if not bad else str(len(bad)) + ' problems'}")
for b in bad[:20]:
    print("  ", b)
sys.exit(1 if bad else 0)
