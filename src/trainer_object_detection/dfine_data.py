"""D-FINE data layer: a COCO-detection Dataset + collator wired through AutoImageProcessor.

Reads the Roboflow-COCO export produced by `data_prep.export_for_family(ds, "dfine")`
(`.data/prepared/dfine/{train,valid,test}/_annotations.coco.json` + images) and turns each
image into model-ready tensors:

  * the HF image processor resizes/normalizes the image and converts boxes to the format the
    DETR-family model expects (normalized cx,cy,w,h);
  * background `_bg` images (placeholder annotation with bbox=[None,...]) are dropped to empty
    annotation lists, so they train as true negatives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset

# Prefer a locally-vendored copy (pretrained_models/dfine-medium-coco) so the trainer runs offline
# / in the container without hitting HuggingFace; fall back to the hub id otherwise.
_LOCAL_DFINE = Path("pretrained_models/dfine-medium-coco")
DFINE_CHECKPOINT = str(_LOCAL_DFINE) if _LOCAL_DFINE.exists() else "ustc-community/dfine-medium-coco"

# Roboflow split folder names (hafnia to_coco_format uses "valid" for the validation split)
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


class CocoDetectionDataset(Dataset):
    """Minimal COCO detection dataset returning (PIL image, target) for the HF processor."""

    def __init__(self, prepared_dfine_dir: Path, split: str):
        split_dir = Path(prepared_dfine_dir) / SPLIT_DIRS[split]
        self.images_dir = split_dir
        self.coco = COCO(str(split_dir / "_annotations.coco.json"))
        self.image_ids = sorted(self.coco.imgs.keys())

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        info = self.coco.loadImgs(image_id)[0]
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=image_id))
        # Drop placeholder annotations from background images (bbox=[None, ...]).
        anns = [a for a in anns if a.get("bbox") and a["bbox"][0] is not None]
        image = Image.open(self.images_dir / info["file_name"]).convert("RGB")
        target = {"image_id": image_id, "annotations": anns}
        return image, target


def class_names(prepared_dfine_dir: Path, split: str = "train") -> list[str]:
    """Class names in category-id order (index == model label)."""
    coco = COCO(str(Path(prepared_dfine_dir) / SPLIT_DIRS[split] / "_annotations.coco.json"))
    cats = coco.loadCats(coco.getCatIds())
    return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]


def make_collate_fn(processor):
    """Collator: run the image processor over a batch -> pixel_values, pixel_mask, labels."""

    def collate(batch):
        images = [b[0] for b in batch]
        targets = [b[1] for b in batch]
        encoding = processor(images=images, annotations=targets, return_tensors="pt")
        return {
            "pixel_values": encoding["pixel_values"],
            "pixel_mask": encoding.get("pixel_mask"),
            "labels": encoding["labels"],
        }

    return collate


def build_dataloader(
    prepared_dfine_dir: Path,
    split: str,
    processor,
    batch_size: int = 4,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
) -> DataLoader:
    dataset = CocoDetectionDataset(prepared_dfine_dir, split)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=make_collate_fn(processor),
    )
