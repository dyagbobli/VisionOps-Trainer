"""Canonical data preparation for the multi-model trainer.

The `HafniaDataset` is the single source of truth (bbox-only, structurally identical to the
Hafnia cloud's `eccv-cross-city`). Each model family needs a different on-disk export:

    family    trainer                     on-disk format            producer
    --------  --------------------------  ------------------------  --------------------------
    rfdetr    rfdetr package              Roboflow-COCO             hafnia.to_coco_format
    dfine     HF Transformers             Roboflow-COCO             hafnia.to_coco_format
    lwdetr    original LW-DETR repo       standard COCO 2017        adapter (roboflow -> std)
    yolo      Ultralytics (YOLO11/26)     images/ labels/ data.yaml adapter (hafnia yolo -> ul)

The exporters are *source-agnostic*: `get_source_dataset()` is the only place the data origin
matters (local custom COCO, the local `eccv-cross-city`, or the Hafnia cloud hidden dataset).

Gotchas handled here (all discovered empirically):
  * Hafnia `from_coco_format` is segmentation-only and crashes on detection COCO
    (`segmentation: []`); we build Sample/Bbox/DatasetInfo directly via `from_samples_list`.
  * Each Bbox MUST carry `task_name`, else exporters emit empty (None) boxes.
  * Background (`_bg`) images get a placeholder COCO annotation with bbox=[None,...]; the
    standard-COCO adapter drops these so the image acts as a true negative.
  * SplitName.VAL == "validation"; COCO/YOLO conventions use "val" -> remapped in adapters.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

from hafnia.dataset.dataset_names import SplitName
from hafnia.dataset.hafnia_dataset import HafniaDataset, Sample
from hafnia.dataset.hafnia_dataset_types import DatasetInfo, TaskInfo
from hafnia.dataset.primitives import Bbox

# --- defaults / naming -----------------------------------------------------
DEFAULT_PATH_CUSTOM_COCO = Path(".data/_custom_format_train_no_hafnia_1k/coco")
DEFAULT_PATH_ECCV = Path(".data/datasets/eccv-cross-city")
DEFAULT_PATH_PREPARED = Path(".data/prepared")
DEFAULT_DATASET_NAME = "visionops-aicity-1k"
TASK_NAME = "object_detection"  # must match eccv-cross-city's task name

# COCO json stem -> (image subdir under the custom COCO root, Hafnia split label)
SOURCE_SPLITS = {
    "train": ("train2017", SplitName.TRAIN),
    "val": ("val2017", SplitName.VAL),
    "test": ("test2017", SplitName.TEST),
}
# Hafnia split label -> conventional COCO/YOLO split name
SPLIT_TO_CONVENTIONAL = {SplitName.TRAIN: "train", SplitName.VAL: "val", SplitName.TEST: "test"}

# model family -> export format key.
# NOTE: lwdetr uses coco_roboflow because the vendored LW-DETR is bridged (install_dataset_bridge)
# to read the roboflow per-split layout — NOT the raw upstream train2017/ standard layout. The
# `coco_standard` exporter remains available for the unmodified upstream LW-DETR repo if ever needed.
FAMILY_TO_FORMAT = {
    "rfdetr": "coco_roboflow",
    "dfine": "coco_roboflow",
    "lwdetr": "coco_roboflow",
    "yolo": "yolo_ultralytics",
}


# ===========================================================================
# name harmonization (custom underscores -> Hafnia spaces, for benchmarking)
# ===========================================================================
def harmonize_name(name: str) -> str:
    """Map a custom class name to the Hafnia convention (underscores -> spaces).

    e.g. 'Vehicle.Pickup_Truck' -> 'Vehicle.Pickup Truck'. 'Person' is unchanged.
    Use when benchmarking a custom-trained model against Hafnia/eccv data so class
    names line up for metric aggregation.
    """
    return name.replace("_", " ")


# ===========================================================================
# canonical builder: custom COCO -> HafniaDataset (faithful, bbox-only)
# ===========================================================================
def _class_names(coco: dict, harmonize: bool) -> list[str]:
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    return [harmonize_name(c["name"]) if harmonize else c["name"] for c in cats]


def _samples_for_split(
    coco: dict, image_dir: Path, split_label: str, class_names: list[str], harmonize: bool
) -> list[Sample]:
    cat_id_to_name = {c["id"]: (harmonize_name(c["name"]) if harmonize else c["name"]) for c in coco["categories"]}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    samples: list[Sample] = []
    for img in coco["images"]:
        h, w = img["height"], img["width"]
        bboxes: list[Bbox] = []
        for ann in anns_by_image.get(img["id"], []):
            name = cat_id_to_name[ann["category_id"]]
            bbox = Bbox.from_coco(bbox=ann["bbox"], height=h, width=w)
            bbox.class_name = name
            bbox.class_idx = class_names.index(name)
            bbox.object_id = str(ann["id"])
            bbox.ground_truth = True
            bbox.task_name = TASK_NAME  # REQUIRED: exporters key boxes to the task by this name
            bboxes.append(bbox)
        samples.append(
            Sample(file_path=str((image_dir / img["file_name"]).resolve()), height=h, width=w,
                   split=split_label, bboxes=bboxes)
        )
    return samples


def build_custom_dataset(
    path_coco: Path = DEFAULT_PATH_CUSTOM_COCO,
    dataset_name: str = DEFAULT_DATASET_NAME,
    harmonize_names: bool = False,
) -> HafniaDataset:
    """Build the canonical HafniaDataset from a local standard-COCO folder."""
    all_samples: list[Sample] = []
    class_names: Optional[list[str]] = None
    for stem, (img_subdir, split_label) in SOURCE_SPLITS.items():
        coco = json.loads((path_coco / "annotations" / f"instances_{stem}2017.json").read_text())
        class_names = class_names or _class_names(coco, harmonize_names)
        all_samples.extend(_samples_for_split(coco, path_coco / img_subdir, split_label, class_names, harmonize_names))
    assert class_names is not None
    task = TaskInfo.from_class_names(primitive=Bbox, class_names=class_names, name=TASK_NAME)
    return HafniaDataset.from_samples_list(all_samples, DatasetInfo(dataset_name=dataset_name, tasks=[task]))


def get_source_dataset(
    source: str,
    path_custom_coco: Path = DEFAULT_PATH_CUSTOM_COCO,
    path_eccv: Path = DEFAULT_PATH_ECCV,
    harmonize_names: bool = False,
) -> HafniaDataset:
    """Return the canonical HafniaDataset for the chosen source.

    custom : build from the local custom COCO folder (your 1k set)
    eccv   : the local native Hafnia dataset `eccv-cross-city`
    cloud  : the hidden dataset, when running on the Hafnia platform
    """
    if source == "custom":
        return build_custom_dataset(path_custom_coco, harmonize_names=harmonize_names)
    if source == "eccv":
        return HafniaDataset.from_path(path_eccv)  # already Hafnia-named
    if source == "cloud":
        from hafnia import utils as hafnia_utils  # platform-only import

        return HafniaDataset.from_path(hafnia_utils.get_dataset_path_in_hafnia_cloud())
    raise ValueError(f"Unknown source: {source!r}")


# ===========================================================================
# helpers
# ===========================================================================
def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # hardlink: instant, no extra disk
    except OSError:
        shutil.copy2(src, dst)


def _reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ===========================================================================
# exporters (one per format)
# ===========================================================================
def export_coco_roboflow(ds: HafniaDataset, out: Path) -> Path:
    """RF-DETR & D-FINE: per-split folder with `_annotations.coco.json` + images."""
    _reset_dir(out)
    ds.to_coco_format(out, task_name=TASK_NAME)
    return out


def export_coco_standard(ds: HafniaDataset, out: Path) -> Path:
    """LW-DETR: standard COCO-2017 layout; drops `_bg` placeholder boxes."""
    _reset_dir(out)
    tmp = _reset_dir(out / "_tmp_roboflow")
    split_paths = ds.to_coco_format(tmp, task_name=TASK_NAME)

    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for sp in split_paths:
        conv = SPLIT_TO_CONVENTIONAL[sp.split]
        img_dir = _reset_dir(out / f"{conv}2017")
        coco = json.loads(Path(sp.path_instances_json).read_text())
        coco["annotations"] = [a for a in coco["annotations"] if a.get("bbox") and a["bbox"][0] is not None]
        for i, a in enumerate(coco["annotations"]):
            a["id"] = i
        for img in coco["images"]:
            _link_or_copy(Path(sp.path_images) / img["file_name"], img_dir / img["file_name"])
        (out / "annotations" / f"instances_{conv}2017.json").write_text(json.dumps(coco))

    shutil.rmtree(tmp)
    return out


def export_yolo_ultralytics(ds: HafniaDataset, out: Path) -> Path:
    """YOLO11/26 (Ultralytics): images/{split}/, labels/{split}/, data.yaml."""
    _reset_dir(out)
    tmp = _reset_dir(out / "_tmp_yolo")
    split_paths = ds.to_yolo_format(tmp)

    class_names = [c.name for c in ds.info.get_task_by_name(TASK_NAME).classes]
    for sp in split_paths:
        conv = SPLIT_TO_CONVENTIONAL[sp.split]
        img_dst = out / "images" / conv
        lbl_dst = out / "labels" / conv
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        for f in (Path(sp.path_root) / "data").iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                _link_or_copy(f, img_dst / f.name)
            elif f.suffix.lower() == ".txt":
                _link_or_copy(f, lbl_dst / f.name)

    names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    (out / "data.yaml").write_text(
        "# Ultralytics YOLO dataset (generated from HafniaDataset)\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(class_names)}\nnames:\n{names_block}\n"
    )
    shutil.rmtree(tmp)
    return out


FORMAT_EXPORTERS: dict[str, Callable[[HafniaDataset, Path], Path]] = {
    "coco_roboflow": export_coco_roboflow,
    "coco_standard": export_coco_standard,
    "yolo_ultralytics": export_yolo_ultralytics,
}


def export_for_family(ds: HafniaDataset, family: str, prepared_root: Path = DEFAULT_PATH_PREPARED) -> Path:
    """Export `ds` into `<prepared_root>/<family>` in the format that family's trainer needs."""
    fmt = FAMILY_TO_FORMAT[family]
    out = prepared_root / family
    return FORMAT_EXPORTERS[fmt](ds, out)
