"""Package a finished training run into the SAME two artifacts the Hafnia platform serves, so a
local/HPC teammate submits exactly what a Hafnia-trained teammate would:

    outputs-<name>.tar.gz   the TEST-split predictions   (annotations.parquet + metadata)  -> scored
    model-<name>.tar.gz     the trained weights          (per-family native format)        -> best-of pkg

A run writes `.data/experiments/<TIMESTAMP>/{data,model,checkpoints}/`; this tars `data/` and `model/`
with their files at the archive root (matching Hafnia's layout). Submit BOTH tarballs.

Usage (from the trainer root, venv active):
    python scripts/collect_submission.py --name lwdetr-large                 # newest run
    python scripts/collect_submission.py --name dfine-large --run .data/experiments/2026-07-04T22-46-03
    python scripts/collect_submission.py --name yolo26x --out-dir ..\\to_submit
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

EXPERIMENTS = Path(".data/experiments")


def _tar_contents(src_dir: Path, out_tar: Path) -> int:
    """Tar the CONTENTS of src_dir at the archive root (Hafnia outputs-/model- layout). Returns file count."""
    items = [p for p in sorted(src_dir.iterdir()) if p.name != "HOW_TO_STORE_YOUR_MODEL.txt"]
    with tarfile.open(out_tar, "w:gz") as t:
        for p in items:
            t.add(p, arcname=p.name)
    return len(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="Submission name, e.g. lwdetr-large (your model + variant)")
    ap.add_argument("--run", type=Path, help="Run folder (default: newest under .data/experiments/)")
    ap.add_argument("--out-dir", type=Path, default=Path("."), help="Where to write the tarballs (default: cwd)")
    args = ap.parse_args()

    run = args.run
    if run is None:
        runs = sorted((p for p in EXPERIMENTS.glob("*") if (p / "data").is_dir()), key=lambda p: p.stat().st_mtime)
        if not runs:
            raise SystemExit(f"No runs with a data/ folder under {EXPERIMENTS}. Did training finish?")
        run = runs[-1]
    data_dir, model_dir = run / "data", run / "model"
    if not (data_dir / "annotations.parquet").exists():
        raise SystemExit(f"{data_dir}/annotations.parquet missing — the run didn't finish (no predictions).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_preds = args.out_dir / f"outputs-{args.name}.tar.gz"
    n = _tar_contents(data_dir, out_preds)
    print(f"predictions -> {out_preds}  ({n} files)")

    if model_dir.is_dir() and any(p.name != "HOW_TO_STORE_YOUR_MODEL.txt" for p in model_dir.iterdir()):
        out_model = args.out_dir / f"model-{args.name}.tar.gz"
        m = _tar_contents(model_dir, out_model)
        print(f"weights     -> {out_model}  ({m} files)")
    else:
        print(f"weights     -> (no model/ artifact in {run}; submit predictions only)")
    print(f"\nSubmit the tarball(s) above (from run {run.name}).")


if __name__ == "__main__":
    main()
