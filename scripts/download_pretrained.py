"""Download pretrained weights for the supported model variants into ``pretrained_models/``.

Per family:
  * ``dfine``  - HuggingFace model directories (``ustc-community/dfine-<size>-coco``), used as-is.
  * ``yolo``   - Ultralytics ``.pt`` checkpoints (GitHub release assets), used as-is.
  * ``rfdetr`` - RF-DETR base weights (downloaded by the ``rfdetr`` library), wrapped into a Hafnia
                 ``.zip`` whose ``name`` selects the architecture.
  * ``lwdetr`` - LW-DETR COCO-finetuned ``.pth`` (HF ``xbsu/LW-DETR``), wrapped into a Hafnia ``.zip``.

The wrapped rfdetr/lwdetr archives reuse the class space from an existing bundled archive
(``RFDETRMedium.zip`` / ``LWDETRMedium.zip``). The detection head is reinitialized to the training
dataset's class count at train time, so those carried class names are only placeholders.

These are *starting* weights for fine-tuning; you will replace them with your own trained
checkpoints. Nothing here is hardcoded as a default - select any of them at run time with
``--weights`` (e.g. ``--weights pretrained_models/LWDETRLarge.zip``).

NOTE on the 2 GB Hafnia package limit: bundling every variant exceeds it. Download what you need;
prune ``pretrained_models/`` before ``hafnia trainer create-zip .``, or keep big weights outside the
package and pass an absolute ``--weights`` path.

Usage (from the trainer root, in the venv):
    python scripts/download_pretrained.py --list                 # show the manifest + skip status
    python scripts/download_pretrained.py                        # download everything missing
    python scripts/download_pretrained.py --only lwdetr          # one family
    python scripts/download_pretrained.py --only lwdetr:large rfdetr:medium
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = ROOT / "pretrained_models"
sys.path.insert(0, str(ROOT / "src"))

# --- manifest -----------------------------------------------------------------------------------
# Pruned to the variants this trainer ships: dfine M/L, yolo26 L/X, rfdetr M/L, lwdetr M/L/XL.
# dfine: HF repo id -> local dir name
DFINE = {
    "medium": "ustc-community/dfine-medium-coco",
    "large": "ustc-community/dfine-large-coco",
}
# yolo: filename -> GitHub release asset URL (YOLO26 L/X only)
_YOLO26 = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
YOLO = {f"yolo26{s}.pt": f"{_YOLO26}/yolo26{s}.pt" for s in "lx"}
# rfdetr: archive name -> rfdetr config class (Medium/Large, all Apache 2.0)
RFDETR = {
    "RFDETRMedium": "RFDETRMediumConfig",
    "RFDETRLarge": "RFDETRLargeConfig",
}
# lwdetr: archive name -> HF file (COCO-finetuned checkpoint on xbsu/LW-DETR)
LWDETR = {
    "LWDETRMedium": "LWDETR_medium_60e_coco.pth",
    "LWDETRLarge": "LWDETR_large_60e_coco.pth",
    "LWDETRXLarge": "LWDETR_xlarge_60e_coco.pth",
}
LWDETR_REPO = "xbsu/LW-DETR"


def _mb(path: Path) -> float:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6 if path.exists() else 0.0


def _task_from_archive(archive: Path):
    """Load the serialized ``task`` (class space) from an existing Hafnia model archive."""
    with zipfile.ZipFile(archive) as z:
        return json.loads(z.read("model_config.json"))["task"]


# --- per-family downloaders ---------------------------------------------------------------------
def dl_dfine(size: str) -> Path:
    from huggingface_hub import snapshot_download

    out = PRETRAINED / f"dfine-{size}-coco"
    if out.exists():
        return out
    snapshot_download(repo_id=DFINE[size], local_dir=out)
    return out


def dl_yolo(fname: str) -> Path:
    import urllib.request

    out = PRETRAINED / fname
    if out.exists():
        return out
    urllib.request.urlretrieve(YOLO[fname], out)
    return out


def _rfdetr_task():
    """Class-space template for the wrapped archive (head is reinit at train time, so it's a
    placeholder). Reuse any existing RFDETR*.zip in pretrained_models/."""
    src = next(iter(sorted(PRETRAINED.glob("RFDETR*.zip"))), None)
    if src is None:
        raise SystemExit("Need an existing RFDETR*.zip in pretrained_models/ for the task template.")
    return _task_from_archive(src)


def dl_rfdetr(name: str) -> Path:
    import rfdetr.config as cfgmod
    from rfdetr.assets.model_weights import download_pretrain_weights

    from trainer_object_detection.wrapped_model import InitModelConfig

    out = PRETRAINED / f"{name}.zip"
    if out.exists():
        return out
    cfg = getattr(cfgmod, RFDETR[name])()
    weights = Path(cfg.pretrain_weights)
    downloaded_here = not weights.exists()
    if downloaded_here:
        download_pretrain_weights(str(weights))  # library downloads the base checkpoint to the CWD
    InitModelConfig(name=name, task=_rfdetr_task(), model_weight_path=str(weights)).save_model(out)
    # The raw base .pth is now inside the .zip; drop the loose copy (downloaded to the package root).
    if downloaded_here and weights.exists():
        weights.unlink()
    return out


def dl_lwdetr(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    from trainer_lwdetr.wrapped_model import InitModelConfig

    out = PRETRAINED / f"{name}.zip"
    if out.exists():
        return out
    pth = hf_hub_download(repo_id=LWDETR_REPO, filename=f"pretrain_weights/{LWDETR[name]}")
    task = _task_from_archive(PRETRAINED / "LWDETRMedium.zip")
    InitModelConfig(name=name, task=task, model_weight_path=pth).save_model(out)
    return out


FAMILIES = {
    "dfine": (DFINE, dl_dfine, lambda k: PRETRAINED / f"dfine-{k}-coco"),
    "yolo": (YOLO, dl_yolo, lambda k: PRETRAINED / k),
    "rfdetr": (RFDETR, dl_rfdetr, lambda k: PRETRAINED / f"{k}.zip"),
    "lwdetr": (LWDETR, dl_lwdetr, lambda k: PRETRAINED / f"{k}.zip"),
}


def _selected(only: list[str]) -> list[tuple[str, str]]:
    """Resolve the --only filter into a flat list of (family, key) pairs."""
    jobs: list[tuple[str, str]] = []
    if not only:
        for fam, (items, _dl, _path) in FAMILIES.items():
            jobs += [(fam, k) for k in items]
        return jobs
    for token in only:
        fam, _, key = token.partition(":")
        if fam not in FAMILIES:
            raise SystemExit(f"Unknown family '{fam}'. Choose from {list(FAMILIES)}.")
        items = FAMILIES[fam][0]
        if not key:
            jobs += [(fam, k) for k in items]
            continue
        match = next((k for k in items if key.lower() in k.lower()), None)
        if match is None:
            raise SystemExit(f"No '{fam}' variant matching '{key}'. Options: {list(items)}")
        jobs.append((fam, match))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description="Download pretrained weights into pretrained_models/.")
    ap.add_argument("--only", nargs="+", default=[], help="Limit to families/variants, e.g. 'lwdetr' or 'lwdetr:large rfdetr:small'")
    ap.add_argument("--list", action="store_true", help="Show the manifest + skip status and exit (no download)")
    args = ap.parse_args()

    PRETRAINED.mkdir(parents=True, exist_ok=True)
    jobs = _selected(args.only)

    if args.list:
        print(f"{'family':8} {'variant':16} {'present?':9} {'size':>8}")
        for fam, key in jobs:
            path = FAMILIES[fam][2](key)
            present = "yes" if path.exists() else "no"
            print(f"{fam:8} {key:16} {present:9} {_mb(path):7.0f}M" if path.exists() else f"{fam:8} {key:16} {present:9}        -")
        return

    total = 0.0
    for fam, key in jobs:
        _items, dl, path_of = FAMILIES[fam]
        target = path_of(key)
        if target.exists():
            print(f"  [skip] {fam}:{key} already present ({_mb(target):.0f} MB)")
            total += _mb(target)
            continue
        print(f"  [get ] {fam}:{key} ...")
        out = dl(key)
        sz = _mb(out)
        total += sz
        print(f"  [done] {fam}:{key} -> {out.relative_to(ROOT)} ({sz:.0f} MB)")
    print(f"\npretrained_models total for selected: {total / 1000:.2f} GB")
    if total / 1000 > 2.0:
        print("WARNING: exceeds the 2 GB Hafnia package limit - prune before `hafnia trainer create-zip .`.")


if __name__ == "__main__":
    main()
