"""Build a slim per-family **Hafnia** trainer package (< 2 GB) — one model family's weights, NO dataset.

Hafnia MOUNTS the dataset itself, so it must NOT be bundled (that would blow the 2 GB upload cap —
that's what the big self-contained SHARE zip is for, on local/HPC). This script:
  1. stages a slim `pretrained_models/` with just the chosen family's weights,
  2. swaps in a `.hafniaignore` that EXCLUDES `.data/` (+ venv/caches/private artifacts),
  3. runs `hafnia trainer create-zip`,
  4. ALWAYS restores the full `pretrained_models/` and the original `.hafniaignore`.

On Hafnia teammates fine-tune from the bundled COCO weights, then swap in their own trained
checkpoint via the launch form's `weights` field (see README "Replacing the pretrained weights").

Usage (from the package root, with the trainer venv active):
    python scripts/build_hafnia_package.py --family lwdetr
    python scripts/build_hafnia_package.py --family lwdetr --variants LWDETRLarge.zip
    python scripts/build_hafnia_package.py --family rfdetr --out ../VisionOps_hafnia_rfdetr.zip
    python scripts/build_hafnia_package.py --all           # build one zip per family
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "pretrained_models"
BACKUP = ROOT / "pretrained_models__hafnia_backup"
HAFNIAIGNORE = ROOT / ".hafniaignore"
HAFNIAIGNORE_BACKUP = ROOT / ".hafniaignore__hafnia_backup"

FAMILY_PATTERN = {
    "dfine":  ["dfine-*"],
    "yolo":   ["yolo*.pt"],
    "rfdetr": ["RFDETR*.zip"],
    "lwdetr": ["LWDETR*.zip"],
}

# Hafnia packaging ignore: exclude the mounted dataset + venv/caches/private artifacts. Keeps the zip
# small (< 2 GB) and never leaks the hidden test labels.
HAFNIA_IGNORE = """\
.venv
.git
.vscode
.github
.gitattributes
.claude/
*_cache/
__pycache__
*.py[cod]
**.egg-info/
dist/
mlruns/
mlflow.db
state.json
requirements_linux.txt
# The dataset is MOUNTED on Hafnia — never bundle it (also keeps the zip < 2 GB):
.data/
# PRIVATE eval artifacts — never ship:
*_test_gt.json
*_name_map.csv
# don't nest other build zips:
trainer.zip
VisionOps_Object-Detection_*.zip
VisionOps_Ensemble.zip
# this script's own temporary backups (the full weights are moved aside here during the build):
pretrained_models__hafnia_backup/
pretrained_models__training_backup/
.hafniaignore__hafnia_backup
"""

WEIGHTS_BUDGET_MB = 1800  # ~200 MB headroom under the 2 GB cap for code + zip overhead


def _size_mb(p: Path) -> float:
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def _build_one(family: str, variants: list[str] | None, out: Path, hafnia: str) -> None:
    patterns = FAMILY_PATTERN[family]
    if variants:
        wanted = [PRETRAINED / v for v in variants]
    else:
        wanted = [p for pat in patterns for p in sorted(PRETRAINED.glob(pat))]
    wanted = [p for p in wanted if p.exists()]
    if not wanted:
        sys.exit(f"No weights found for '{family}' (patterns {patterns}, variants {variants}).")

    total = sum(_size_mb(p) for p in wanted)
    print(f"\n=== {family}: staging {len(wanted)} weight(s) ~{total:.0f} MB: {[p.name for p in wanted]} ===")
    if total > WEIGHTS_BUDGET_MB:
        print(f"[warn] {family}: weights ~{total:.0f} MB — near/over the 2 GB cap. Pass --variants to include "
              f"fewer (e.g. just the one you train).")

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        shutil.move(str(PRETRAINED), str(BACKUP))
        PRETRAINED.mkdir()
        for p in wanted:
            src = BACKUP / p.name
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, PRETRAINED / p.name)
        if HAFNIAIGNORE.exists():
            shutil.move(str(HAFNIAIGNORE), str(HAFNIAIGNORE_BACKUP))
        HAFNIAIGNORE.write_text(HAFNIA_IGNORE)
        subprocess.run([hafnia, "trainer", "create-zip", ".", "--output", str(out)],
                       cwd=ROOT, env=env, check=False)
    finally:
        if PRETRAINED.exists():
            shutil.rmtree(PRETRAINED)
        if BACKUP.exists():
            shutil.move(str(BACKUP), str(PRETRAINED))
        if HAFNIAIGNORE_BACKUP.exists():
            if HAFNIAIGNORE.exists():
                HAFNIAIGNORE.unlink()
            shutil.move(str(HAFNIAIGNORE_BACKUP), str(HAFNIAIGNORE))
        print("restored pretrained_models/ and .hafniaignore")

    if out.exists():
        print(f"wrote {out}  ({_size_mb(out) / 1024:.2f} GB)")
    else:
        print(f"[warn] {family}: no zip produced (create-zip may have failed / over cap).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=list(FAMILY_PATTERN), help="Model family to package.")
    ap.add_argument("--variants", nargs="*", help="Specific weight file/dir names (default: all of the family's).")
    ap.add_argument("--out", type=Path, help="Output zip (default ../VisionOps_Object-Detection_hafnia_<family>.zip)")
    ap.add_argument("--all", action="store_true", help="Build one zip per family.")
    args = ap.parse_args()

    if BACKUP.exists() or HAFNIAIGNORE_BACKUP.exists():
        sys.exit(f"A previous run left a backup ({BACKUP.name} / {HAFNIAIGNORE_BACKUP.name}); "
                 "restore pretrained_models/ and .hafniaignore first.")

    hafnia = shutil.which("hafnia") or "hafnia"
    if not (args.all or args.family):
        sys.exit("Pass --family <name> or --all.")

    families = list(FAMILY_PATTERN) if args.all else [args.family]
    for fam in families:
        out = args.out if (args.out and not args.all) else \
            ROOT.parent / f"VisionOps_Object-Detection_hafnia_{fam}.zip"
        _build_one(fam, args.variants if not args.all else None, out, hafnia)


if __name__ == "__main__":
    main()
