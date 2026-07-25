"""Build the trainer zips — `VisionOps_Object-Detection_<family>.zip` for rfdetr / dfine / yolo /
lwdetr (each bundling ONLY its family's full weight set, so every teammate focuses on one model) plus
`VisionOps_Object-Detection_mstr.zip` (the MASTER: all families' weights in one zip).

Same codebase in every zip; only `pretrained_models/` differs. NO weights are auto-dropped — every
variant of a family is included. A family/master whose total exceeds the Hafnia 2 GB cap is still
attempted (a warning is printed); if create-zip rejects it, prune a variant from the family and
rerun. The full `pretrained_models/` is moved aside during the build and ALWAYS restored.

Usage (from the trainer root, in the venv):
    python scripts/build_per_model_packages.py
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "pretrained_models"
BACKUP = ROOT / "pretrained_models__training_backup"
OUT_DIR = ROOT.parent / "VisionOps_aicity2026Track6"  # ship all packages from one folder
WEIGHTS_BUDGET_MB = 1850  # leaves ~200 MB headroom under 2 GB for code + zip overhead
FAMILY_PATTERN = {
    "rfdetr": "RFDETR*.zip",
    "dfine": "dfine-*-coco",
    "yolo": "yolo*.pt",
    "lwdetr": "LWDETR*.zip",
    "mstr": "*",  # master: ALL families' weights in one zip (~3.7 GB — over the 2 GB cap; prune to ship)
}


def _mb(p: Path) -> float:
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def main() -> None:
    if BACKUP.exists():
        raise SystemExit(f"{BACKUP} already exists (a previous run failed); restore pretrained_models/ first.")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for script in ("scripts/train.py", "scripts/ensemble_eval.py"):  # refresh schemas
        subprocess.run([sys.executable, script, "--help"], cwd=ROOT, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    hafnia = ROOT / ".venv" / ("Scripts/hafnia.exe" if os.name == "nt" else "bin/hafnia")

    results = {}
    try:
        PRETRAINED.rename(BACKUP)  # instant move-aside (same volume)
        for family, pattern in FAMILY_PATTERN.items():
            chosen = sorted(BACKUP.glob(pattern), key=_mb)  # ALL variants of the family — never auto-dropped
            total = sum(_mb(i) for i in chosen)
            if total > WEIGHTS_BUDGET_MB:  # warn only; the user prunes manually to fit the 2 GB cap
                print(f"[warn] {family}: weights total ~{round(total)} MB — over the ~{WEIGHTS_BUDGET_MB} MB "
                      f"safe budget; create-zip may exceed the 2 GB cap. Drop a variant if it fails.")
            PRETRAINED.mkdir()
            for item in chosen:
                dst = PRETRAINED / item.name
                shutil.copytree(item, dst) if item.is_dir() else shutil.copy2(item, dst)
            subprocess.run([str(hafnia), "trainer", "create-zip", "."], cwd=ROOT, env=env)  # may emoji-warn; zip still written
            produced = ROOT / "trainer.zip"
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            out = OUT_DIR / f"VisionOps_Object-Detection_{family}.zip"
            mb = round(out.stat().st_size / 1e6) if produced.exists() else None
            if produced.exists():
                out.unlink(missing_ok=True)
                produced.rename(out)
            else:
                print(f"[warn] {family}: create-zip produced no trainer.zip (likely over the 2 GB cap).")
            results[family] = (mb, [c.name for c in chosen])
            shutil.rmtree(PRETRAINED)
    finally:
        if BACKUP.exists():
            if PRETRAINED.exists():
                shutil.rmtree(PRETRAINED)
            BACKUP.rename(PRETRAINED)
            print("restored pretrained_models/")

    print("\n=== per-model trainer packages ===")
    for family, (mb, inc) in results.items():
        print(f"VisionOps_Object-Detection_{family}.zip  {mb} MB  | weights: {inc}")


if __name__ == "__main__":
    main()
